// SPDX-License-Identifier: BSD-3-Clause
#include <catch2/catch_all.hpp>

#include <cstdint>

#include "ttg.h"

#include "ttg/serialization.h"

#include "cuda_kernel.h"

namespace {
  struct scratch_value_t {
    ttg::Buffer<double> db;
    scratch_value_t() = default;
    explicit scratch_value_t(std::size_t n) : db(n) {}

    template <typename Archive>
    void serialize(Archive& ar, const unsigned int) { ar& db; }
    template <typename Archive>
    void serialize(Archive& ar) { ar& db; }
  };
}  // namespace

TEST_CASE("DeviceStreamScratch", "[device][scratch]") {
  using ttg::device::ScratchAllocator;

  SECTION("allocator") {
    alignas(ScratchAllocator::alignment) static unsigned char region[4096];
    ScratchAllocator s(region, sizeof(region));
    CHECK(s);
    CHECK(s.capacity() == sizeof(region));
    CHECK(s.used() == 0);

    /* allocations are aligned and don't overlap */
    auto* a = static_cast<unsigned char*>(s.allocate_bytes(10));
    auto* b = s.allocate<double>(3);
    REQUIRE(a == region);
    REQUIRE(b != nullptr);
    CHECK(reinterpret_cast<std::uintptr_t>(b) % ScratchAllocator::alignment == 0);
    CHECK(reinterpret_cast<unsigned char*>(b) >= a + 10);
    CHECK(s.used() == ScratchAllocator::alignment + 3 * sizeof(double));

    /* a request that does not fit fails, keeps what was allocated and reports what it needed */
    const std::size_t used = s.used();
    CHECK(s.allocate_bytes(sizeof(region)) == nullptr);
    CHECK(s.used() == used);
    CHECK(s.requested() == 2 * ScratchAllocator::alignment + sizeof(region));

    /* an exact fit succeeds */
    s.reset();
    CHECK(s.used() == 0);
    CHECK(s.requested() == 0);
    CHECK(s.allocate_bytes(sizeof(region)) == region);
    CHECK(s.used() == sizeof(region));
    CHECK(s.allocate_bytes(1) == nullptr);

    /* an empty allocator hands out nothing */
    ScratchAllocator empty;
    CHECK(!empty);
    CHECK(empty.capacity() == 0);
    CHECK(empty.allocate<double>(1) == nullptr);
    CHECK(empty.requested() == sizeof(double));
    ScratchAllocator null_base(nullptr, 1024);
    CHECK(!null_base);
    CHECK(null_base.capacity() == 0);
  }

  SECTION("outside-task") {
    /* no device task is being submitted on this thread */
    CHECK(!ttg::device::scratch());
    CHECK(ttg::device::scratch().allocate<double>(1) == nullptr);
  }

#if defined(TTG_IMPL_DEVICE_SUPPORT) && defined(TTG_HAVE_CUDA) && defined(TTG_PARSEC_HAVE_STREAM_SCRATCH)
  SECTION("device-task") {
    if (ttg::device::num_devices() == 0) {
      SKIP("no devices");
    }

    constexpr std::size_t N = 128;
    constexpr int ntasks = 20;
    constexpr std::size_t small = 1 << 20;
    constexpr std::size_t large = 4 << 20;

    /* per device first; later the all-devices overload grows them mid-run */
    for (int dev = 0; dev < ttg::device::num_devices(); ++dev) {
      ttg::device::reserve_scratch(dev, small);
    }

    ttg::Edge<int, scratch_value_t> edge;
    auto fn = [&](const int& key, scratch_value_t&& val) -> ttg::device::Task {
      co_await ttg::device::select(val.db);

      /* the scratch of the stream we submit to, reset at each submission */
      auto& s = ttg::device::scratch();
      CHECK(s);
      CHECK(s.used() == 0);
      /* a reservation takes effect at the next submission: tasks after key ntasks/2 see it */
      CHECK(s.capacity() >= (key > ntasks / 2 ? large : small));

      double* a = s.allocate<double>(N);
      double* b = s.allocate<double>(N);
      REQUIRE(a != nullptr);
      REQUIRE(b != nullptr);
      CHECK(reinterpret_cast<std::uintptr_t>(a) % ttg::device::ScratchAllocator::alignment == 0);
      CHECK(reinterpret_cast<std::uintptr_t>(b) % ttg::device::ScratchAllocator::alignment == 0);
      CHECK(b >= a + N);
      CHECK(s.allocate_bytes(s.capacity()) == nullptr);
      CHECK(s.requested() > s.capacity());

      /* buffer -> a (+1) -> b -> buffer, all on the task's stream */
      scratch_roundtrip(val.db.current_device_ptr(), N, a, b, ttg::device::current_stream());

      if (key == ntasks / 2) ttg::device::reserve_scratch(large);

      co_await ttg::device::wait(val.db);

      /* every task added 1 to every element */
      bool all = true;
      for (std::size_t i = 0; i < N; ++i) all = all && (val.db.host_ptr()[i] == key + 1);
      CHECK(all);

      if (key < ntasks) {
        co_await ttg::device::forward(ttg::device::send<0>(key + 1, std::move(val)));
      }
    };

    auto tt = ttg::make_tt<ttg::ExecutionSpace::CUDA>(fn, ttg::edges(edge), ttg::edges(edge), "scratch_task",
                                                      {"edge_in"}, {"edge_out"});
    ttg::make_graph_executable(tt);
    if (ttg::default_execution_context().rank() == 0) {
      scratch_value_t v(N);
      for (std::size_t i = 0; i < N; ++i) v.db.host_ptr()[i] = 0.0;
      tt->invoke(0, std::move(v));
    }
    ttg::ttg_fence(ttg::default_execution_context());
  }
#endif  // TTG_IMPL_DEVICE_SUPPORT && TTG_HAVE_CUDA && TTG_PARSEC_HAVE_STREAM_SCRATCH
}
