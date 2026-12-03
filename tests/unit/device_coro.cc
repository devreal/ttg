// SPDX-License-Identifier: BSD-3-Clause
#include <catch2/catch_all.hpp>

#include "ttg.h"
#include "ttg/device/portable.h"

#include "ttg/serialization.h"

#include "cuda_kernel.h"

struct value_t {
  ttg::Buffer<double> db; // TODO: rename
  int quark;

  template<typename Archive>
  void serialize(Archive& ar, const unsigned int version) {
    serialize(ar);
  }

  template<typename Archive>
  void serialize(Archive& ar) {
    ar& quark;
    ar& db;
  }
};

struct nested_value_t {
  value_t v;
  ttg::Buffer<int> db;

  template<typename Archive>
  void serialize(Archive& ar, const unsigned int version) {
    serialize(ar);
  }

  template<typename Archive>
  void serialize(Archive& ar) {
    ar& v;
    ar& db;
  }
};

struct derived_value_t {
  nested_value_t v;
};

#if defined(TTG_SERIALIZATION_SUPPORTS_MADNESS) && defined(TTG_IMPL_DEVICE_SUPPORT) && defined(TTG_HAVE_CUDA)
namespace madness {
  namespace archive {

    template <class Archive>
    struct ArchiveLoadImpl<Archive, derived_value_t> {
      static inline void load(const Archive& ar, derived_value_t& v) {
        ar& v.v;
      }
    };

    template <class Archive>
    struct ArchiveStoreImpl<Archive, derived_value_t> {
      static inline void store(const Archive& ar, const derived_value_t& v) {
        ar& v.v;
      }
    };
  }  // namespace archive
}  // namespace madness

static_assert(madness::is_serializable_v<madness::archive::BufferVisitorArchive<ttg::detail::buffer_apply_dummy_fn>, derived_value_t>);
static_assert(ttg::detail::has_buffer_apply_v<nested_value_t>);


#if defined(TTG_DEVICE_USE_FIBERS)
/* compiled a second time as fibers, see device_coro_fiber.cc */
TEST_CASE("Device-fiber", "[device][fiber]") {
#else
TEST_CASE("Device", "coro") {
#endif
  SECTION("buffer-inspection") {
    value_t v1;
    std::size_t i = 0;
    ttg::detail::buffer_apply(v1, [&](const ttg::Buffer<double>& b){ i++; });
    CHECK(i == 1);

    nested_value_t v2;
    i = 0;
    ttg::detail::buffer_apply(v2, [&]<typename T>(const ttg::Buffer<T>& b){ i++; });
  }

  SECTION("devicebuf") {

    ttg::Edge<int, value_t> edge;
    auto fn = [&](const int& key, value_t&& val) -> TTG_DEVICE_TASK {
      //ttg::print("device_task key ", key);

      /* wait for the view to be available on the device */
      TTG_DEVICE_AWAIT(ttg::device::select(val.db));
      /* once we're back here the data has been transferred */
      CHECK(val.db.current_device_ptr() != nullptr);

      /* NO KERNEL */

      /* here we suspend to wait for a kernel to complete */
      TTG_DEVICE_AWAIT(ttg::device::wait());

      /* we're back, the kernel executed and we can send */
      if (key < 10) {
        /* TODO: should we move the view in here if we want to get the device side data */
        //ttg::send<0>(key+1, std::move(val));
        TTG_DEVICE_AWAIT(ttg::device::forward(ttg::device::send<0>(key+1, std::move(val))));
      }
    };

    //ptr.get_view<ttg::ExecutionSpace::CUDA>(device_id);

    auto tt = ttg::make_tt<ttg::ExecutionSpace::CUDA>(fn, ttg::edges(edge), ttg::edges(edge),
                                                      "device_task", {"edge_in"}, {"edge_out"});
    ttg::make_graph_executable(tt);
    if (ttg::default_execution_context().rank() == 0) tt->invoke(0, value_t{});
    std::cout << "Entering fence" << std::endl;
    ttg::ttg_fence(ttg::default_execution_context());
  }

  SECTION("devicebuf-inc") {

    ttg::Edge<int, value_t> edge;
    auto fn = [&](const int& key, value_t&& val) -> TTG_DEVICE_TASK {
      //ttg::print("device_task key ", key);

      /* wait for the view to be available on the device */
      TTG_DEVICE_AWAIT(ttg::device::select(val.db));
      /* once we're back here the data has been transferred */
      CHECK(val.db.current_device_ptr() != nullptr);

      std::cout << "KEY " << key << " VAL IN DEV " << *val.db.current_device_ptr() << " VAL IN HOST " << *val.db.host_ptr() << std::endl;

      /* call a kernel */
#ifdef TTG_HAVE_CUDA
      increment_buffer(val.db.current_device_ptr(), val.db.size(), nullptr, 0);
#endif // TTG_HAVE_CUDA

      /* here we suspend to wait for a kernel to complete */
      TTG_DEVICE_AWAIT(ttg::device::wait(val.db));

      std::cout << "KEY " << key << " VAL OUT DEV " << *val.db.current_device_ptr() << " VAL OUT HOST " << *val.db.host_ptr() << std::endl;

#ifdef TTG_HAVE_CUDA
      /* buffer is increment once per task, so it should be the same as key */
      CHECK(static_cast<int>(*val.db.host_ptr()) == key+1);
#endif // TTG_HAVE_CUDA

      /* we're back, the kernel executed and we can send */
      if (key < 10) {
        /* TODO: should we move the view in here if we want to get the device side data */
        //ttg::send<0>(key+1, std::move(val));
        TTG_DEVICE_AWAIT(ttg::device::forward(ttg::device::send<0>(key+1, std::move(val))));
      }
    };

    //ptr.get_view<ttg::ExecutionSpace::CUDA>(device_id);

    auto tt = ttg::make_tt<ttg::ExecutionSpace::CUDA>(fn, ttg::edges(edge), ttg::edges(edge),
                                                      "device_task", {"edge_in"}, {"edge_out"});
    ttg::make_graph_executable(tt);
    value_t v;
    *v.db.host_ptr() = 2.0; // start from non-zero value
    if (ttg::default_execution_context().rank() == 0) tt->invoke(2, std::move(v));
    std::cout << "Entering fence" << std::endl;
    ttg::ttg_fence(ttg::default_execution_context());
  }

  SECTION("scratch") {

    ttg::Edge<int, value_t> edge;
    auto fn = [&](const int& key, value_t&& val) -> TTG_DEVICE_TASK {
      double scratch = 0.0;
      ttg::devicescratch<double> ds = ttg::make_scratch(&scratch, ttg::scope::Allocate);

      /* wait for the view to be available on the device */
      TTG_DEVICE_AWAIT(ttg::device::select(ds, val.db));
      /* once we're back here the data has been transferred */
      CHECK(ds.device_ptr()  != nullptr);

      /* call a kernel */
#ifdef TTG_HAVE_CUDA
      increment_buffer(val.db.current_device_ptr(), val.db.size(), ds.device_ptr(), ds.size());
#endif // TTG_HAVE_CUDA

      /* here we suspend to wait for a kernel to complete */
      TTG_DEVICE_AWAIT(ttg::device::wait(ds));

#ifdef TTG_HAVE_CUDA
      /* the scratch is allocated but no data is transferred in; it's incremented once */
      CHECK((static_cast<int>(scratch)-1) == 0);
#endif // 0

      /* we're back, the kernel executed and we can send */
      if (key < 10) {
        /* TODO: should we move the view in here if we want to get the device side data */
        //ttg::send<0>(key+1, std::move(val));
        /* NOTE: we use co_await here instead of co_return because co_return destroys all local variables first;
         *       we will not return from this co_await!*/
        TTG_DEVICE_AWAIT(ttg::device::forward(ttg::device::send<0>(key+1, std::move(val))));
      }
    };

    auto tt = ttg::make_tt<ttg::ExecutionSpace::CUDA>(fn, ttg::edges(edge), ttg::edges(edge),
                                                      "device_task", {"edge_in"}, {"edge_out"});
    ttg::make_graph_executable(tt);
    if (ttg::default_execution_context().rank() == 0) tt->invoke(0, value_t{});
    ttg::ttg_fence(ttg::default_execution_context());
  }

  SECTION("scratch-syncin") {

    ttg::Edge<int, value_t> edge;
    auto fn = [&](const int& key, value_t&& val) -> TTG_DEVICE_TASK {
      double scratch = key;
      ttg::devicescratch<double> ds = ttg::make_scratch(&scratch, ttg::scope::SyncIn);

      /* wait for the view to be available on the device */
      TTG_DEVICE_AWAIT(ttg::device::select(ds, val.db));
      /* once we're back here the data has been transferred */
      CHECK(ds.device_ptr()  != nullptr);

      /* call a kernel */
#ifdef TTG_HAVE_CUDA
      increment_buffer(val.db.current_device_ptr(), val.db.size(), ds.device_ptr(), ds.size());
#endif // TTG_HAVE_CUDA

      /* here we suspend to wait for a kernel to complete */
      TTG_DEVICE_AWAIT(ttg::device::wait(ds));

#ifdef TTG_HAVE_CUDA
      /* scratch is increment once per task, so it should be the same as key */
      CHECK((static_cast<int>(scratch))-1 == key);
#endif // 0

      /* we're back, the kernel executed and we can send */
      if (key < 10) {
        /* TODO: should we move the view in here if we want to get the device side data */
        //ttg::send<0>(key+1, std::move(val));
        /* NOTE: we use co_await here instead of co_return because co_return destroys all local variables first;
         *       we will not return from this co_await!*/
        TTG_DEVICE_AWAIT(ttg::device::forward(ttg::device::send<0>(key+1, std::move(val))));
      }
    };

    auto tt = ttg::make_tt<ttg::ExecutionSpace::CUDA>(fn, ttg::edges(edge), ttg::edges(edge),
                                                      "device_task", {"edge_in"}, {"edge_out"});
    ttg::make_graph_executable(tt);
    if (ttg::default_execution_context().rank() == 0) tt->invoke(0, value_t{});
    ttg::ttg_fence(ttg::default_execution_context());
  }

  SECTION("scratch-value-out") {

    ttg::Edge<int, value_t> edge;
    auto fn = [&](const int& key, value_t&& val) -> TTG_DEVICE_TASK {
      double scratch = 0.0;
      ttg::devicescratch<double> ds = ttg::make_scratch(&scratch, ttg::scope::Allocate);

      /* wait for the view to be available on the device */
      TTG_DEVICE_AWAIT(ttg::device::select(ds, val.db));
      /* once we're back here the data has been transferred */
      CHECK(ds.device_ptr()  != nullptr);

      /* call a kernel */
#ifdef TTG_HAVE_CUDA
      increment_buffer(val.db.current_device_ptr(), val.db.size(), ds.device_ptr(), ds.size());
#endif // TTG_HAVE_CUDA

      /* here we suspend to wait for a kernel to complete */
      TTG_DEVICE_AWAIT(ttg::device::wait(ds, val.db));

#ifdef TTG_HAVE_CUDA
      /* buffer is increment once per task, so it should be 1 */
      CHECK((static_cast<int>(scratch)-1) == 0);
#endif // 0

      /* we're back, the kernel executed and we can send */
      if (key < 10) {
        /* TODO: should we move the view in here if we want to get the device side data */
        //ttg::send<0>(key+1, std::move(val));
        /* NOTE: we use co_await here instead of co_return because co_return destroys all local variables first;
         *       we will not return from this co_await!*/
        TTG_DEVICE_AWAIT(ttg::device::forward(ttg::device::send<0>(key+1, std::move(val))));
      }
    };

    auto tt = ttg::make_tt<ttg::ExecutionSpace::CUDA>(fn, ttg::edges(edge), ttg::edges(edge),
                                                      "device_task", {"edge_in"}, {"edge_out"});
    ttg::make_graph_executable(tt);
    if (ttg::default_execution_context().rank() == 0) tt->invoke(0, value_t{});
    ttg::ttg_fence(ttg::default_execution_context());
  }

  SECTION("ptr") {

    ttg::Edge<int, value_t> edge;
    ttg::Ptr<value_t> ptr;
    int last_key = 0;
    constexpr const int num_iter = 10;
    auto fn = [&](const int& key, value_t&& val) -> TTG_DEVICE_TASK {
      double scratch = key;
      ttg::devicescratch<double> ds = ttg::make_scratch(&scratch, ttg::scope::SyncIn);

      /* wait for the view to be available on the device */
      TTG_DEVICE_AWAIT(ttg::device::select(ds, val.db));
      /* once we're back here the data has been transferred */
      CHECK(ds.device_ptr()  != nullptr);

      /* KERNEL */
#ifdef TTG_HAVE_CUDA
      increment_buffer(val.db.current_device_ptr(), val.db.size(), ds.device_ptr(), ds.size());
#endif // TTG_HAVE_CUDA

      /* here we suspend to wait for a kernel and the out-transfer to complete */
      TTG_DEVICE_AWAIT(ttg::device::wait(val.db, ds));

#ifdef TTG_HAVE_CUDA
      /* buffer is increment once per task, so it should be the same as key */
      CHECK(static_cast<int>(scratch) == key+1);
      CHECK(static_cast<int>(*val.db.host_ptr()) == key+1);
#endif // TTG_HAVE_CUDA

      /* we're back, the kernel executed and we can send */
      if (key < num_iter) {
        //ttg::send<0>(key+1, std::move(val));
        TTG_DEVICE_AWAIT(ttg::device::forward(ttg::device::send<0>(key+1, std::move(val))));
      } else {
        /* exfiltrate the value */
        /* TODO: what consistency do we expect from get_ptr? */
        ptr = ttg::get_ptr(val);
        last_key = key;
      }
    };

    //ptr.get_view<ttg::ExecutionSpace::CUDA>(device_id);

    auto tt = ttg::make_tt<ttg::ExecutionSpace::CUDA>(fn, ttg::edges(edge), ttg::edges(edge),
                                                      "device_task", {"edge_in"}, {"edge_out"});
    ttg::make_graph_executable(tt);
    if (ttg::default_execution_context().rank() == 0) tt->invoke(0, value_t{});
    ttg::ttg_fence(ttg::default_execution_context());
    if (num_iter == last_key) {
      CHECK(ptr.is_valid());
      assert(ptr.is_valid());
    }

    /* feed the ptr back into a graph */
    if (ttg::default_execution_context().rank() == 0) tt->invoke(last_key+1, ptr);
    ttg::ttg_fence(ttg::default_execution_context());

    ptr.reset();
  }

  /* TODO: enabel this test once we control the PaRSEC state machine! */
  SECTION("device-host-tasks") {

    ttg::Edge<int, value_t> h2d, d2h;

    auto host_fn = [&](const int& key, value_t&& val) {
      /* check that the data has been synced back */
#ifdef TTG_HAVE_CUDA
      CHECK(static_cast<int>(*val.db.host_ptr()) == key);
#endif // TTG_HAVE_CUDA

      /* modify the data */
      *val.db.host_ptr() += 1.0;
#ifdef TTG_HAVE_CUDA
      CHECK(static_cast<int>(*val.db.host_ptr()) == key+1);
#endif // TTG_HAVE_CUDA

      /* send back to the device */
      ttg::send<0>(key+1, std::move(val));
    };
    auto htt = ttg::make_tt(host_fn, ttg::edges(d2h), ttg::edges(h2d),
                            "host_task", {"d2h"}, {"h2d"});

    auto device_fn = [&](const int& key, value_t&& val) -> TTG_DEVICE_TASK {

      /* wait for the view to be available on the device */
      TTG_DEVICE_AWAIT(ttg::device::select(val.db));

      /* call a kernel */
#ifdef TTG_HAVE_CUDA
      increment_buffer(val.db.current_device_ptr(), val.db.size(), nullptr, 0);
#endif // TTG_HAVE_CUDA

      /* here we suspend to wait for a kernel to complete */
      //co_await ttg::device::wait(val.db);
      TTG_DEVICE_AWAIT(ttg::device::wait());

      /* we're back, the kernel executed and we can send */
      if (key < 10) {
        /* TODO: should we move the view in here if we want to get the device side data */
        std::cout << "Sending to host key " << key+1 <<std::endl;
        TTG_DEVICE_AWAIT(ttg::device::forward(ttg::device::send<0>(key+1, std::move(val))));
      }
    };

    auto dtt = ttg::make_tt<ttg::ExecutionSpace::CUDA>(device_fn, ttg::edges(h2d), ttg::edges(d2h),
                                                      "device_task", {"h2d"}, {"d2h"});
    ttg::make_graph_executable(dtt);
    if (ttg::default_execution_context().rank() == 0) htt->invoke(0, value_t{});
    ttg::ttg_fence(ttg::default_execution_context());
  }

  SECTION("loop") {

    ttg::Edge<int, value_t> edge;
    auto fn = [&](int key, value_t&& val) -> TTG_DEVICE_TASK {
      double scratch = 1.0;
      ttg::devicescratch<double> ds = ttg::make_scratch(&scratch, ttg::scope::Allocate);

      /* wait for the view to be available on the device */
      TTG_DEVICE_AWAIT(ttg::device::select(ds, val.db));
      /* once we're back here the data has been transferred */
      CHECK(ds.device_ptr()  != nullptr);

      for (int i = 0; i < 10; ++i) {

        CHECK(ds.device_ptr() != nullptr);
        CHECK(val.db.current_device_ptr() != nullptr);

        /* KERNEL */
#ifdef TTG_HAVE_CUDA
        increment_buffer(val.db.current_device_ptr(), val.db.size(), ds.device_ptr(), ds.size());
        //increment_buffer(val.db.current_device_ptr(), val.db.size(), 0, 0);
#endif // TTG_HAVE_CUDA

        /* here we suspend to wait for a kernel and the out-transfer to complete */
        TTG_DEVICE_AWAIT(ttg::device::wait(val.db));

#ifdef TTG_HAVE_CUDA
        /* buffer is increment once per task, so it should be the same as key */
        //CHECK(static_cast<int>(scratch) == i);
        CHECK(static_cast<int>(*val.db.host_ptr()) == i+1);
#endif // TTG_HAVE_CUDA
      }
    };

    auto tt = ttg::make_tt<ttg::ExecutionSpace::CUDA>(fn, ttg::edges(edge), ttg::edges(edge),
                                                      "device_task", {"edge_in"}, {"edge_out"});
    ttg::make_graph_executable(tt);
    if (ttg::default_execution_context().rank() == 0) tt->invoke(0, value_t{});
    ttg::ttg_fence(ttg::default_execution_context());
  }

  SECTION("loop-scratchout") {

    ttg::Edge<int, value_t> edge;
    auto fn = [&](int key, value_t&& val) -> TTG_DEVICE_TASK {
      double scratch = -10.0;
      ttg::devicescratch<double> ds = ttg::make_scratch(&scratch, ttg::scope::SyncIn);

      /* wait for the view to be available on the device */
      TTG_DEVICE_AWAIT(ttg::device::select(ds, val.db));
      /* once we're back here the data has been transferred */
      CHECK(ds.device_ptr()  != nullptr);

      for (int i = 0; i < 10; ++i) {

        CHECK(ds.device_ptr() != nullptr);
        CHECK(val.db.current_device_ptr() != nullptr);

        /* KERNEL */
#ifdef TTG_HAVE_CUDA
        increment_buffer(val.db.current_device_ptr(), val.db.size(), ds.device_ptr(), ds.size());
        //increment_buffer(val.db.current_device_ptr(), val.db.size(), 0, 0);
#endif // TTG_HAVE_CUDA

        /* here we suspend to wait for a kernel and the out-transfer to complete */
        TTG_DEVICE_AWAIT(ttg::device::wait(val.db, ds));

#ifdef TTG_HAVE_CUDA
        /* buffer is increment once per task, so it should be the same as key */
        CHECK(static_cast<int>(scratch) == (-10+i+1));
        CHECK(static_cast<int>(*val.db.host_ptr()) == i+1);
#endif // TTG_HAVE_CUDA
      }
    };
    auto tt = ttg::make_tt<ttg::ExecutionSpace::CUDA>(fn, ttg::edges(edge), ttg::edges(edge),
                                                      "device_task", {"edge_in"}, {"edge_out"});
    ttg::make_graph_executable(tt);
    if (ttg::default_execution_context().rank() == 0) tt->invoke(0, value_t{});
    ttg::ttg_fence(ttg::default_execution_context());
  }

#if defined(TTG_DEVICE_USE_FIBERS)
  SECTION("mixed-coroutine-fiber") {
    /* a coroutine and a fiber device task incrementing a buffer in turns, in one graph */
    ttg::Edge<int, value_t> c2f, f2c;
    auto coro_fn = [&](const int& key, value_t&& val) -> ttg::device::Task {
      co_await ttg::device::select(val.db);
#ifdef TTG_HAVE_CUDA
      increment_buffer(val.db.current_device_ptr(), val.db.size(), nullptr, 0);
#endif // TTG_HAVE_CUDA
      co_await ttg::device::wait(val.db);
#ifdef TTG_HAVE_CUDA
      CHECK(static_cast<int>(*val.db.host_ptr()) == key+1);
#endif // TTG_HAVE_CUDA
      if (key < 10) {
        co_await ttg::device::forward(ttg::device::send<0>(key+1, std::move(val)));
      }
    };
    auto fiber_fn = [&](const int& key, value_t&& val) {
      ttg::device::await(ttg::device::select(val.db));
#ifdef TTG_HAVE_CUDA
      increment_buffer(val.db.current_device_ptr(), val.db.size(), nullptr, 0);
#endif // TTG_HAVE_CUDA
      ttg::device::await(ttg::device::wait(val.db));
#ifdef TTG_HAVE_CUDA
      CHECK(static_cast<int>(*val.db.host_ptr()) == key+1);
#endif // TTG_HAVE_CUDA
      if (key < 10) {
        ttg::device::await(ttg::device::forward(ttg::device::send<0>(key+1, std::move(val))));
      }
    };
    auto tc = ttg::make_tt<ttg::ExecutionSpace::CUDA>(coro_fn, ttg::edges(f2c), ttg::edges(c2f),
                                                      "coro_task", {"f2c"}, {"c2f"});
    auto tf = ttg::make_tt<ttg::ExecutionSpace::CUDA>(fiber_fn, ttg::edges(c2f), ttg::edges(f2c),
                                                      "fiber_task", {"c2f"}, {"f2c"});
    ttg::make_graph_executable(tc);
    value_t v;
    *v.db.host_ptr() = 0.0;
    if (ttg::default_execution_context().rank() == 0) tc->invoke(0, std::move(v));
    ttg::ttg_fence(ttg::default_execution_context());
  }
#endif // defined(TTG_DEVICE_USE_FIBERS)

  SECTION("empty-select") {
    ttg::Edge<void, void> edge;
    auto fn = []() -> TTG_DEVICE_TASK {
      TTG_DEVICE_AWAIT(ttg::device::select());
      /* nothing else to do */
    };
    auto tt = ttg::make_tt<ttg::ExecutionSpace::CUDA>(fn, ttg::edges(edge), ttg::edges(),
                                                      "device_task", {"edge_in"}, {"edge_out"});
    ttg::make_graph_executable(tt);
    tt->invoke();
    ttg::ttg_fence(ttg::default_execution_context());
  };

}

#endif // TTG_SERIALIZATION_SUPPORTS_MADNESS
