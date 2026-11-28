// SPDX-License-Identifier: BSD-3-Clause
#ifndef TTG_DEVICE_SCRATCH_H
#define TTG_DEVICE_SCRATCH_H

#include <cstddef>
#include <cstdint>

#include "ttg/impl_selector.h"

/**
 * Per-stream device scratch memory.
 *
 * Device work queued on one stream runs in submission order, so at most one
 * submission's temporaries are live on a stream at a time. Instead of every
 * batch or kernel family keeping its own device scratch, the backend keeps one
 * region per (device, execution stream) and hands it out, as a bump allocator,
 * to the device tasks it submits on that stream:
 *
 *   auto& s = ttg::device::scratch();
 *   double* tmp = s.allocate<double>(n);   // nullptr if the region is too small
 *
 * The allocator is reset every time the backend enters a submission on the
 * stream, so memory it returns may only be used by device work queued on
 * ttg::device::current_stream() before the task next suspends (co_await).
 * Everything queued later on that stream, by any task, may reuse it.
 *
 * The regions are sized by ttg::device::reserve_scratch(device, bytes), which
 * may be called from any thread at any time (it keeps the largest request).
 * A larger reservation takes effect at the next submission on each stream; the
 * old region is released in stream order. allocate() never allocates device
 * memory itself: when a request does not fit it returns nullptr, and a caller
 * can fall back to memory of its own and reserve what it needed for next time.
 *
 * Outside a device task (or without device support), scratch() returns an
 * empty allocator whose allocate() always returns nullptr.
 */
namespace ttg::device {

  class ScratchAllocator {
   public:
    /* alignment of every allocation, enough for any vector type */
    static constexpr std::size_t alignment = 256;

    ScratchAllocator() = default;
    ScratchAllocator(void* base, std::size_t capacity)
    : m_base(static_cast<unsigned char*>(base)), m_capacity(base ? capacity : 0) {}

    /** Returns `bytes` of device memory, or nullptr if they don't fit. */
    void* allocate_bytes(std::size_t bytes) {
      const std::size_t off = (m_used + alignment - 1) & ~(alignment - 1);
      m_requested = off + bytes;
      if (m_base == nullptr || off + bytes > m_capacity) return nullptr;
      m_used = off + bytes;
      return m_base + off;
    }

    template <typename T>
    T* allocate(std::size_t n) {
      static_assert(alignof(T) <= alignment);
      return static_cast<T*>(allocate_bytes(n * sizeof(T)));
    }

    /** Releases everything allocated so far (the backend does this on each submission). */
    void reset() { m_used = 0; m_requested = 0; }

    std::size_t capacity() const { return m_capacity; }
    std::size_t used() const { return m_used; }
    /** Bytes the last allocate() call would have needed in total, including what was
     *  allocated before it; what to reserve so that the same sequence fits next time. */
    std::size_t requested() const { return m_requested; }
    explicit operator bool() const { return m_base != nullptr; }

   private:
    unsigned char* m_base = nullptr;
    std::size_t m_capacity = 0;
    std::size_t m_used = 0;
    std::size_t m_requested = 0;
  };

  namespace detail {
    /* set by the backend while it submits a device task, nullptr otherwise */
    inline thread_local ScratchAllocator* current_scratch_ts = nullptr;
    inline thread_local ScratchAllocator empty_scratch_ts;
  }  // namespace detail

  /** The scratch allocator of the stream the calling device task submits to. */
  inline ScratchAllocator& scratch() {
    if (detail::current_scratch_ts != nullptr) return *detail::current_scratch_ts;
    detail::empty_scratch_ts = ScratchAllocator{};
    return detail::empty_scratch_ts;
  }

  /**
   * Makes the scratch region of every execution stream of device `device` (TTG
   * numbering, 0-based) at least `bytes`, from the next submission on that stream.
   * Thread-safe; requests never shrink the regions.
   */
  inline void reserve_scratch(int device, std::size_t bytes) {
    TTG_IMPL_NS::reserve_scratch(device, bytes);
  }

  /** reserve_scratch on every device. */
  inline void reserve_scratch(std::size_t bytes) {
    TTG_IMPL_NS::reserve_scratch(-1, bytes);
  }

}  // namespace ttg::device

#endif  // TTG_DEVICE_SCRATCH_H
