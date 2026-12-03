// SPDX-License-Identifier: BSD-3-Clause
//
// Microbenchmark: the cost of the suspension mechanism of device tasks, C++20 coroutines
// versus stackful fibers (user-level threads), without a GPU or a TTG runtime.
//
// Every simulated task goes through the life cycle of a TTG device task:
//   create + run to select()  ->  resume to wait()  ->  resume to the final send  ->  destroy
// i.e., three suspensions and two resumptions plus creation/destruction, using the same
// building blocks as TTG: coroutine frames from ttg::detail::coro_frame_pool (see
// ttg/util/coro_frame_pool.h), fiber control blocks from the same pool and fiber stacks
// from ttg::detail::ult::stack_pool (see ttg/util/ult_stack.h).
//
// Scenarios:
//   seq       one task at a time on one thread (pure latency, everything stays in cache)
//   inflight  K tasks advanced stage by stage on one thread (K suspended tasks at a time:
//             models a device with many tasks in flight; exposes the memory footprint)
//   xthread   like inflight, but every stage runs on a different thread than the previous
//             one (create on A, resume on B, destroy on A), as in TTG where tasks are
//             created by workers and resumed by the thread managing the device
//
// Usage: device-switch-bench [num_tasks=1000000] [inflight=1024] [body_bytes=256]
//   body_bytes: size of a local array the task body keeps alive across its suspensions
//               (lives in the coroutine frame resp. on the fiber stack)
// Fiber stacks are tuned with TTG_ULT_STACK_SIZE / TTG_ULT_STACK_GUARD (see ult_stack.h).

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#include <sys/resource.h>

#include "ttg/config.h"
#include TTG_CXX_COROUTINE_HEADER

#include "ttg/util/coro_frame_pool.h"
#include "ttg/util/ult_stack.h"
#if defined(TTG_BENCH_HAVE_BOOST_CONTEXT)
#include "ttg/util/ult_boost.h"
#endif
#if defined(TTG_BENCH_HAVE_UCONTEXT)
#include "ttg/util/ult_ucontext.h"
#endif

namespace coro = TTG_CXX_COROUTINE_NAMESPACE;

namespace {

  enum class state_t { init, wait_transfer, wait_kernel, sendout, complete };

  /* what the task body does at each stage: touch its locals so they cannot be optimized away */
  std::atomic<std::size_t> g_sink{0};

  template <std::size_t N>
  struct body_locals {
    volatile unsigned char data[N];
    void touch(std::size_t stage) {
      for (std::size_t i = 0; i < N; i += 64) data[i] = static_cast<unsigned char>(stage + i);
    }
    std::size_t sum() const {
      std::size_t s = 0;
      for (std::size_t i = 0; i < N; i += 64) s += data[i];
      return s;
    }
  };

  /*************************************************************
   * Coroutine implementation, modeled on ttg::device::Task
   *************************************************************/

  struct select_t {};
  struct wait_t {};
  struct send_t {};

  struct coro_promise;
  using coro_handle = coro::coroutine_handle<coro_promise>;

  struct coro_task : coro_handle {
    using promise_type = coro_promise;
    coro_task(coro_handle h) : coro_handle(h) {}
  };

  struct coro_promise : ttg::detail::pooled_coro_frame {
    state_t state = state_t::init;
    coro::suspend_never initial_suspend() noexcept { return {}; }
    coro::suspend_always final_suspend() noexcept {
      state = state_t::complete;
      return {};
    }
    coro::suspend_always await_transform(select_t) {
      state = state_t::wait_transfer;
      return {};
    }
    coro::suspend_always await_transform(wait_t) {
      state = state_t::wait_kernel;
      return {};
    }
    coro::suspend_always await_transform(send_t) {
      state = state_t::sendout;
      return {};
    }
    void return_void() { state = state_t::complete; }
    void unhandled_exception() { std::abort(); }
    coro_task get_return_object() { return coro_task{coro_handle::from_promise(*this)}; }
  };

  template <std::size_t N>
  coro_task coro_body(int key) {
    body_locals<N> locals;
    locals.touch(key);
    co_await select_t{};
    locals.touch(key + 1);
    co_await wait_t{};
    locals.touch(key + 2);
    g_sink.fetch_add(locals.sum(), std::memory_order_relaxed);
    co_await send_t{};
  }

  struct coro_impl {
    using handle_t = coro_handle;
    static constexpr const char* name() { return "coroutine"; }
    template <std::size_t N>
    static handle_t create_and_run(int key) {
      return coro_body<N>(key);
    }
    static void resume(handle_t h) { h.resume(); }
    static state_t state(handle_t h) { return h.promise().state; }
    static void destroy(handle_t h) { h.destroy(); }
  };

  /*************************************************************
   * Fiber implementation, modeled on ttg::device::detail::device_fiber
   *************************************************************/

  template <typename Context>
  struct fiber : ttg::detail::pooled_coro_frame {
    Context ctx;
    ttg::detail::ult::stack stack;
    state_t state = state_t::init;
    void (*fn)(fiber*, int);
    int key;
    bool finishing = false;

    static thread_local fiber* current;

    fiber(void (*f)(fiber*, int), int k) : fn(f), key(k) {
      stack = ttg::detail::ult::stack_pool::instance().allocate();
      ctx.start(stack, &trampoline, this);
    }
    ~fiber() {
      ttg::detail::ult::stack_pool::instance().deallocate(stack);
    }

    static void trampoline(void* arg) {
      auto* self = static_cast<fiber*>(arg);
      self->fn(self, self->key);
      self->state = state_t::complete;
    }

    void resume() {
      fiber* prev = current;
      current = this;
      ctx.resume();
      current = prev;
    }

    __attribute__((noinline)) void yield(state_t s) {
      state = s;
      if (finishing) return;  // released at the final send: run to the end
      ctx.yield();
    }
  };
  template <typename Context>
  thread_local fiber<Context>* fiber<Context>::current = nullptr;

  template <typename Context, std::size_t N>
  void fiber_body(fiber<Context>* f, int key) {
    body_locals<N> locals;
    locals.touch(key);
    f->yield(state_t::wait_transfer);  // select
    locals.touch(key + 1);
    f->yield(state_t::wait_kernel);  // wait
    locals.touch(key + 2);
    g_sink.fetch_add(locals.sum(), std::memory_order_relaxed);
    f->yield(state_t::sendout);  // final send
  }

  template <typename Context>
  struct fiber_impl {
    using handle_t = fiber<Context>*;
    static constexpr const char* name() { return Context::name(); }
    template <std::size_t N>
    static handle_t create_and_run(int key) {
      auto* f = new fiber<Context>(&fiber_body<Context, N>, key);
      f->resume();
      return f;
    }
    static void resume(handle_t f) { f->resume(); }
    static state_t state(handle_t f) { return f->state; }
    static void destroy(handle_t f) {
      /* like device_fiber::destroy: a fiber at its final send returns from its body */
      if (!f->ctx.finished()) {
        f->finishing = true;
        f->resume();
      }
      delete f;
    }
  };

  /*************************************************************
   * Scenarios
   *************************************************************/

  using clk = std::chrono::steady_clock;

  long max_rss_kb() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#if defined(__APPLE__)
    return ru.ru_maxrss / 1024;  // bytes on macOS
#else
    return ru.ru_maxrss;  // kilobytes on Linux
#endif
  }

  void report(const char* impl, const char* scenario, std::size_t ntasks, double secs, long rss_before) {
    const double ns_task = secs * 1e9 / static_cast<double>(ntasks);
    /* per task: 3 suspensions + 3 resumptions (incl. the first run and the final one in destroy) */
    std::printf("%-14s %-9s tasks=%-9zu %9.1f ns/task %8.1f ns/switch-pair  maxrss+=%ld KiB\n", impl, scenario,
                ntasks, ns_task, ns_task / 3.0, max_rss_kb() - rss_before);
  }

  template <typename Impl, std::size_t N>
  void bench_seq(std::size_t ntasks) {
    long rss = max_rss_kb();
    auto t0 = clk::now();
    for (std::size_t i = 0; i < ntasks; ++i) {
      auto h = Impl::template create_and_run<N>(static_cast<int>(i));
      Impl::resume(h);
      Impl::resume(h);
      if (Impl::state(h) != state_t::sendout) std::abort();
      Impl::destroy(h);
    }
    auto t1 = clk::now();
    report(Impl::name(), "seq", ntasks, std::chrono::duration<double>(t1 - t0).count(), rss);
  }

  template <typename Impl, std::size_t N>
  void bench_inflight(std::size_t ntasks, std::size_t inflight) {
    long rss = max_rss_kb();
    std::vector<typename Impl::handle_t> handles(inflight);
    auto t0 = clk::now();
    for (std::size_t done = 0; done < ntasks; done += inflight) {
      const std::size_t k = std::min(inflight, ntasks - done);
      for (std::size_t i = 0; i < k; ++i) handles[i] = Impl::template create_and_run<N>(static_cast<int>(done + i));
      for (std::size_t i = 0; i < k; ++i) Impl::resume(handles[i]);
      for (std::size_t i = 0; i < k; ++i) Impl::resume(handles[i]);
      for (std::size_t i = 0; i < k; ++i) Impl::destroy(handles[i]);
    }
    auto t1 = clk::now();
    report(Impl::name(), "inflight", ntasks, std::chrono::duration<double>(t1 - t0).count(), rss);
  }

  /* runs each stage of a batch on alternating threads, handing over via a sense-reversing flag */
  template <typename Impl, std::size_t N>
  void bench_xthread(std::size_t ntasks, std::size_t inflight) {
    long rss = max_rss_kb();
    std::vector<typename Impl::handle_t> handles(inflight);
    std::atomic<int> turn{0};  // 0: thread A, 1: thread B
    std::atomic<bool> stop{false};
    std::size_t batch_k = 0;

    auto wait_turn = [&](int me) {
      while (turn.load(std::memory_order_acquire) != me) {
        if (stop.load(std::memory_order_relaxed)) return false;
      }
      return true;
    };

    std::thread b([&] {
      while (wait_turn(1)) {
        for (std::size_t i = 0; i < batch_k; ++i) Impl::resume(handles[i]);  // to wait()
        for (std::size_t i = 0; i < batch_k; ++i) Impl::resume(handles[i]);  // to the final send
        turn.store(0, std::memory_order_release);
      }
    });

    auto t0 = clk::now();
    for (std::size_t done = 0; done < ntasks; done += inflight) {
      batch_k = std::min(inflight, ntasks - done);
      for (std::size_t i = 0; i < batch_k; ++i) handles[i] = Impl::template create_and_run<N>(static_cast<int>(done + i));
      turn.store(1, std::memory_order_release);
      wait_turn(0);
      for (std::size_t i = 0; i < batch_k; ++i) Impl::destroy(handles[i]);
    }
    auto t1 = clk::now();
    stop.store(true);
    b.join();
    report(Impl::name(), "xthread", ntasks, std::chrono::duration<double>(t1 - t0).count(), rss);
  }

  template <typename Impl, std::size_t N>
  void run_all(std::size_t ntasks, std::size_t inflight) {
    /* warm up the pools */
    bench_inflight<Impl, N>(std::min<std::size_t>(ntasks, 4 * inflight), inflight);
    bench_seq<Impl, N>(ntasks);
    bench_inflight<Impl, N>(ntasks, inflight);
    bench_xthread<Impl, N>(ntasks, inflight);
  }

  template <std::size_t N>
  void run_impls(std::size_t ntasks, std::size_t inflight) {
    run_all<coro_impl, N>(ntasks, inflight);
#if defined(TTG_BENCH_HAVE_BOOST_CONTEXT)
    run_all<fiber_impl<ttg::detail::ult::boost_context>, N>(ntasks, inflight);
#endif
#if defined(TTG_BENCH_HAVE_UCONTEXT)
    /* ucontext is much slower, use fewer tasks */
    run_all<fiber_impl<ttg::detail::ult::ucontext_context>, N>(std::max<std::size_t>(ntasks / 10, inflight), inflight);
#endif
  }

}  // namespace

int main(int argc, char* argv[]) {
  std::size_t ntasks = (argc > 1) ? std::strtoull(argv[1], nullptr, 10) : 1000000;
  std::size_t inflight = (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 1024;
  std::size_t body = (argc > 3) ? std::strtoull(argv[3], nullptr, 10) : 256;
  if (inflight == 0) inflight = 1;

  std::printf("# tasks=%zu inflight=%zu body_bytes=%zu fiber_stack=%zu guard=%d\n", ntasks, inflight, body,
              ttg::detail::ult::stack_pool::instance().stack_size(),
              (int)ttg::detail::ult::stack_pool::instance().config().guard_page);
  if (body <= 64) {
    run_impls<64>(ntasks, inflight);
  } else if (body <= 256) {
    run_impls<256>(ntasks, inflight);
  } else if (body <= 4096) {
    run_impls<4096>(ntasks, inflight);
  } else {
    run_impls<32768>(ntasks, inflight);
  }
  std::printf("# sink=%zu\n", g_sink.load());
  return 0;
}
