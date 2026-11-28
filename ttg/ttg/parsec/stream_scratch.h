// SPDX-License-Identifier: BSD-3-Clause
#ifndef TTG_PARSEC_STREAM_SCRATCH_H
#define TTG_PARSEC_STREAM_SCRATCH_H

/**
 * PaRSEC backend of ttg::device::scratch() (see ttg/device/scratch.h): one device
 * region per (device, execution stream), grown at the start of a submission on
 * that stream when a larger size was reserved.
 *
 * Regions come from the device's zone (PaRSEC's device memory) when it has room,
 * otherwise from the CUDA/HIP stream-ordered allocator outside the zone. The zone
 * is usually full of cached data; it cannot be emptied from here, because
 * evicting a device-owned copy needs a write-back that only PaRSEC's stage-in
 * path performs. A replaced region is released in stream order (zone memory by a
 * host function queued on the stream, the rest by cudaFreeAsync/hipFreeAsync), so
 * work already queued on the stream keeps using it safely.
 *
 * Only the thread submitting to a stream touches that stream's region (PaRSEC
 * submits to one device from one manager thread at a time), so the regions need
 * no locking; reservations are atomics.
 */

#include <atomic>
#include <cstdio>
#include <memory>
#include <cstdlib>
#include <mutex>
#include <string>

#include "ttg/device/scratch.h"
#include "ttg/parsec/device.h"

#include <parsec/mca/device/device_gpu.h>
#include <parsec/utils/zone_malloc.h>

namespace ttg_parsec {

  namespace detail {

    struct stream_scratch_region_t {
      void* ptr = nullptr;
      std::size_t capacity = 0;
      bool from_zone = false;
      ttg::device::ScratchAllocator alloc;
    };

    struct device_scratch_t {
      std::atomic<std::size_t> reserved{0};
      stream_scratch_region_t streams[PARSEC_GPU_MAX_STREAMS];
    };

    struct stream_scratch_table_t {
      std::unique_ptr<device_scratch_t[]> devices;
      int num_devices = 0;
      std::atomic<std::size_t> zone_bytes{0};    // held in the zone, all devices and streams
      std::atomic<std::size_t> malloc_bytes{0};  // held outside the zone
      std::atomic<std::size_t> grows{0};
      std::atomic<std::size_t> failures{0};
    };

    inline stream_scratch_table_t& stream_scratch_table() {
      static stream_scratch_table_t table;
      return table;
    }

    inline std::once_flag& stream_scratch_init_flag() {
      static std::once_flag flag;
      return flag;
    }

    /* sized on first use; num_devices() is only known once PaRSEC initialized the devices */
    inline device_scratch_t* stream_scratch_device(int device) {
      auto& t = stream_scratch_table();
      std::call_once(stream_scratch_init_flag(), [&t] {
        int n = (first_device_id < 0) ? 0 : ttg_parsec::num_devices();
        if (n > 0) {
          t.devices = std::make_unique<device_scratch_t[]>(n);
          t.num_devices = n;
        }
      });
      if (device < 0 || device >= t.num_devices) return nullptr;
      return &t.devices[device];
    }

    inline bool stream_scratch_verbose() {
      static const bool verbose = [] {
        const char* v = std::getenv("TTG_DEVICE_SCRATCH_VERBOSE");
        return v != nullptr && std::string(v) != "0";
      }();
      return verbose;
    }

#if (defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(TTG_HAVE_CUDA)) || \
    (defined(PARSEC_HAVE_DEV_HIP_SUPPORT) && defined(TTG_HAVE_HIP))
#define TTG_PARSEC_HAVE_STREAM_SCRATCH 1
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(TTG_HAVE_CUDA)
    using scratch_native_stream_t = cudaStream_t;
#else
    using scratch_native_stream_t = hipStream_t;
#endif

    struct scratch_zone_free_t {
      zone_malloc_t* zone;
      void* ptr;
    };

    /* host function queued on the stream: runs once the work queued before it completed */
    inline void scratch_zone_free_cb(void* data) {
      auto* f = static_cast<scratch_zone_free_t*>(data);
      zone_free(f->zone, f->ptr);
      delete f;
    }

    /* releases `r`'s memory once the work queued on `stream` so far completed */
    inline void stream_scratch_release(parsec_device_gpu_module_t* gpu_device, stream_scratch_region_t& r,
                                       scratch_native_stream_t stream) {
      if (r.ptr == nullptr) return;
      auto& t = stream_scratch_table();
      if (r.from_zone) {
        auto* f = new scratch_zone_free_t{gpu_device->memory, r.ptr};
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(TTG_HAVE_CUDA)
        cudaError_t err = cudaLaunchHostFunc(stream, &scratch_zone_free_cb, f);
        if (err != cudaSuccess) { (void)cudaGetLastError(); cudaStreamSynchronize(stream); scratch_zone_free_cb(f); }
#else
        hipError_t err = hipLaunchHostFunc(stream, &scratch_zone_free_cb, f);
        if (err != hipSuccess) { (void)hipGetLastError(); hipStreamSynchronize(stream); scratch_zone_free_cb(f); }
#endif
        t.zone_bytes -= r.capacity;
      } else {
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(TTG_HAVE_CUDA)
        cudaFreeAsync(r.ptr, stream);
#else
        hipFreeAsync(r.ptr, stream);
#endif
        t.malloc_bytes -= r.capacity;
      }
      r.ptr = nullptr;
      r.capacity = 0;
      r.from_zone = false;
      r.alloc = ttg::device::ScratchAllocator{};
    }

    /* (re)allocates `r` with `bytes`; keeps the old region if that fails */
    inline void stream_scratch_grow(parsec_device_gpu_module_t* gpu_device, int device, stream_scratch_region_t& r,
                                    std::size_t bytes, scratch_native_stream_t stream) {
      auto& t = stream_scratch_table();
      void* p = zone_malloc(gpu_device->memory, bytes);
      bool from_zone = (p != nullptr);
      if (!from_zone) {
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(TTG_HAVE_CUDA)
        if (cudaMallocAsync(&p, bytes, stream) != cudaSuccess) { (void)cudaGetLastError(); p = nullptr; }
#else
        if (hipMallocAsync(&p, bytes, stream) != hipSuccess) { (void)hipGetLastError(); p = nullptr; }
#endif
      }
      if (p == nullptr) {
        t.failures++;
        std::fprintf(stderr, "TTG device scratch: failed to allocate %.1f MB on device %d (zone and %s), "
                     "keeping %.1f MB\n", bytes / 1048576.0, device,
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(TTG_HAVE_CUDA)
                     "cudaMallocAsync",
#else
                     "hipMallocAsync",
#endif
                     r.capacity / 1048576.0);
        return;
      }
      if (stream_scratch_verbose()) {
        std::fprintf(stderr, "TTG device scratch: device %d stream %p: %.1f -> %.1f MB (%s)\n", device,
                     (void*)stream, r.capacity / 1048576.0, bytes / 1048576.0, from_zone ? "zone" : "outside zone");
      }
      if (r.ptr != nullptr) t.grows++;
      stream_scratch_release(gpu_device, r, stream);
      r.ptr = p;
      r.capacity = bytes;
      r.from_zone = from_zone;
      (from_zone ? t.zone_bytes : t.malloc_bytes) += bytes;
    }

    /**
     * Called by the device-task hook when it starts submitting on `gpu_stream`: grows the
     * stream's region to the reservation, resets it and makes it ttg::device::scratch().
     */
    inline void stream_scratch_enter(parsec_device_gpu_module_t* gpu_device, parsec_gpu_exec_stream_t* gpu_stream,
                                     int device, scratch_native_stream_t stream) {
      ttg::device::detail::current_scratch_ts = nullptr;
      device_scratch_t* d = stream_scratch_device(device);
      if (d == nullptr) return;
      const std::size_t reserved = d->reserved.load(std::memory_order_acquire);
      if (reserved == 0) return;
      int idx = -1;
      for (int i = 0; i < gpu_device->num_exec_streams && i < PARSEC_GPU_MAX_STREAMS; ++i) {
        if (gpu_device->exec_stream[i] == gpu_stream) { idx = i; break; }
      }
      if (idx < 0) return;
      stream_scratch_region_t& r = d->streams[idx];
      if (reserved > r.capacity) {
        stream_scratch_grow(gpu_device, device, r, reserved, stream);
      }
      r.alloc = ttg::device::ScratchAllocator(r.ptr, r.capacity);
      ttg::device::detail::current_scratch_ts = &r.alloc;
    }

    inline void stream_scratch_exit() { ttg::device::detail::current_scratch_ts = nullptr; }

    /* parsec_context_at_fini callback: no device work is pending any more */
    inline void stream_scratch_fini(void*) {
      auto& t = stream_scratch_table();
      if (stream_scratch_verbose() || t.failures > 0) {
        std::fprintf(stderr, "TTG device scratch: %.1f MB in the zone, %.1f MB outside, %zu grows, %zu failures\n",
                     t.zone_bytes.load() / 1048576.0, t.malloc_bytes.load() / 1048576.0, t.grows.load(),
                     t.failures.load());
      }
      for (int dev = 0; dev < t.num_devices; ++dev) {
        auto* gpu_device = (parsec_device_gpu_module_t*)parsec_mca_device_get(
            ttg_device_to_parsec_device(ttg::device::Device(dev, ttg::device::available_execution_space)));
        for (auto& r : t.devices[dev].streams) {
          if (r.ptr == nullptr) continue;
          if (r.from_zone) {
            zone_free(gpu_device->memory, r.ptr);
          } else {
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(TTG_HAVE_CUDA)
            cudaFree(r.ptr);
#else
            (void)hipFree(r.ptr);
#endif
          }
          r = stream_scratch_region_t{};
        }
        t.devices[dev].reserved = 0;
      }
      t.zone_bytes = 0;
      t.malloc_bytes = 0;
    }
#endif  // CUDA or HIP

  }  // namespace detail

  inline void reserve_scratch(int device, std::size_t bytes) {
#if defined(TTG_PARSEC_HAVE_STREAM_SCRATCH)
    auto raise = [bytes](detail::device_scratch_t* d) {
      if (d == nullptr) return;
      std::size_t cur = d->reserved.load(std::memory_order_relaxed);
      while (cur < bytes && !d->reserved.compare_exchange_weak(cur, bytes, std::memory_order_release,
                                                               std::memory_order_relaxed)) {
      }
    };
    if (device < 0) {
      for (int dev = 0; dev < ttg_parsec::num_devices(); ++dev) raise(detail::stream_scratch_device(dev));
    } else {
      raise(detail::stream_scratch_device(device));
    }
#else
    (void)device;
    (void)bytes;
#endif
  }

}  // namespace ttg_parsec

#endif  // TTG_PARSEC_STREAM_SCRATCH_H
