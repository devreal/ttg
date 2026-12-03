// SPDX-License-Identifier: BSD-3-Clause
#include <catch2/catch_all.hpp>

#include <stdexcept>
#include <thread>
#include <vector>

#include "ttg.h"

#if defined(TTG_HAVE_COROUTINE) && defined(TTG_HAVE_DEVICE_FIBERS)

// Host-only tests of the mechanics of device tasks run as fibers (ttg/device/fiber.h):
// suspension and resumption, the state of the device task, releasing a task at its final
// send or while it is suspended, exceptions, and resumption on another thread. The fibers
// are driven directly, the way the backend does, without a device: they only use the
// suspension points that do not involve device data (suspend() and an empty forward()).

namespace {

  using ttg::device::detail::device_fiber;
  using state_t = ttg::device::detail::ttg_device_coro_state;

  struct counters {
    int constructed = 0;
    int destroyed = 0;
    int stage = 0;
    bool after_final_send = false;
  };

  struct tracked {
    counters& c;
    explicit tracked(counters& c) : c(c) { ++c.constructed; }
    ~tracked() { ++c.destroyed; }
  };

  /* the canonical device task: suspend twice, then hand over (no) sends */
  void body_full(void* arg) {
    auto& c = *static_cast<counters*>(arg);
    tracked t(c);
    c.stage = 1;
    ttg::device::await(ttg::device::suspend());
    c.stage = 2;
    ttg::device::await(ttg::device::suspend());
    c.stage = 3;
    ttg::device::await(ttg::device::forward());
    c.after_final_send = true;
  }

  void nested_suspend(counters& c) {
    ++c.stage;
    ttg::device::await(ttg::device::suspend());
    ++c.stage;
  }

  /* suspends from nested calls, which a coroutine cannot do */
  void body_nested(void* arg) {
    auto& c = *static_cast<counters*>(arg);
    tracked t(c);
    nested_suspend(c);
    nested_suspend(c);
  }

  void body_throw(void* arg) {
    auto& c = *static_cast<counters*>(arg);
    tracked t(c);
    ttg::device::await(ttg::device::suspend());
    throw std::runtime_error("device fiber test");
  }

}  // namespace

TEST_CASE("device-fiber", "[device][fiber]") {
  SECTION("life cycle, released at the final send") {
    counters c;
    auto* f = device_fiber::create(&body_full, &c);
    CHECK(c.constructed == 0);  // nothing runs before the first resume
    f->resume();
    CHECK(c.stage == 1);
    CHECK(f->state().state() == state_t::TTG_DEVICE_CORO_SUSPENDED);
    f->resume();
    CHECK(c.stage == 2);
    CHECK(f->state().state() == state_t::TTG_DEVICE_CORO_SUSPENDED);
    f->resume();
    CHECK(c.stage == 3);
    CHECK(f->state().state() == state_t::TTG_DEVICE_CORO_SENDOUT);
    CHECK(!f->completed());
    f->state().do_sends();
    f->destroy();
    /* a fiber returns from its body when released at its final send */
    CHECK(c.after_final_send);
    CHECK(c.destroyed == 1);
  }

  SECTION("released while suspended: unwound") {
    counters c;
    auto* f = device_fiber::create(&body_full, &c);
    f->resume();
    CHECK(c.stage == 1);
    f->destroy();
    CHECK(c.stage == 1);  // no code after the pending await ran
    CHECK(c.constructed == 1);
    CHECK(c.destroyed == 1);
  }

  SECTION("suspend restores the previous state") {
    counters c;
    auto* f = device_fiber::create(&body_nested, &c);
    f->resume();
    CHECK(f->state().state() == state_t::TTG_DEVICE_CORO_SUSPENDED);
    f->resume();
    CHECK(f->state().state() == state_t::TTG_DEVICE_CORO_SUSPENDED);
    f->resume();
    /* returned without a final send */
    CHECK(c.stage == 4);
    CHECK(f->completed());
    CHECK(f->state().complete());
    CHECK(c.destroyed == 1);
    f->destroy();
  }

  SECTION("exceptions propagate to the resumer") {
    counters c;
    auto* f = device_fiber::create(&body_throw, &c);
    f->resume();
    CHECK_THROWS_AS(f->resume(), std::runtime_error);
    CHECK(f->completed());
    CHECK(c.destroyed == 1);
    f->destroy();
  }

  SECTION("resumed on other threads") {
    constexpr int N = 256;
    std::vector<counters> cs(N);
    std::vector<device_fiber*> fs(N);
    for (int i = 0; i < N; ++i) {
      fs[i] = device_fiber::create(&body_full, &cs[i]);
      fs[i]->resume();
    }
    std::thread t1([&] {
      for (auto* f : fs) f->resume();
    });
    t1.join();
    std::thread t2([&] {
      for (auto* f : fs) f->resume();
    });
    t2.join();
    for (int i = 0; i < N; ++i) {
      CHECK(fs[i]->state().state() == state_t::TTG_DEVICE_CORO_SENDOUT);
      fs[i]->destroy();
      CHECK(cs[i].after_final_send);
      CHECK(cs[i].destroyed == 1);
    }
  }

  SECTION("await outside of a fiber") {
    CHECK_THROWS_AS(ttg::device::await(ttg::device::suspend()), std::logic_error);
  }
}

#endif  // defined(TTG_HAVE_COROUTINE) && defined(TTG_HAVE_DEVICE_FIBERS)
