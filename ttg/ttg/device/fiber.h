// SPDX-License-Identifier: BSD-3-Clause
//
// Device tasks as stackful fibers (user-level threads), an alternative to the C++20
// coroutine implementation (ttg::device::Task, see ttg/device/task.h).
//
// A device task is run as a fiber if its body returns void (instead of ttg::device::Task)
// and TTG was configured with TTG_ENABLE_DEVICE_FIBERS. The body then suspends by calling
// ttg::device::await(x) wherever a coroutine would `co_await x`, for the same x:
//
//   ttg::make_tt<ttg::ExecutionSpace::CUDA>([](const int& key, Value&& v) {
//     ttg::device::await(ttg::device::select(v.buffer));
//     launch_kernel(v.buffer.current_device_ptr(), ttg::device::current_stream());
//     ttg::device::await(ttg::device::wait(v.buffer));
//     ttg::device::await(ttg::device::forward(ttg::device::send<0>(key, std::move(v))));
//   }, ...);
//
// Both implementations share the state machine of device tasks (device_task_state), so they
// behave identically, including batching (ttg::device::coop, which returns the batch_view
// from await()) and ttg::device::suspend(). Unlike a coroutine, ttg::device::await may be
// called from functions called by the task body, at any depth. ttg/device/portable.h
// provides macros to write task bodies that compile as either implementation.
//
// The fiber's context comes from ttg/util/ult.h (TTG_ULT_BACKEND: Boost.Context or ucontext).
//
// Differences to the coroutine implementation:
//  - the task body runs on a stack drawn from a pool (see ttg/util/ult_stack.h,
//    TTG_ULT_STACK_SIZE): deep recursion in the task body may overflow it;
//  - code following the final await on the task's sends runs once the sends have been
//    executed, when the task is released (a coroutine is destroyed there instead, so the
//    code never runs). It should not do anything but return; device operations (any
//    further ttg::device::await) there unwind the task body by throwing an exception;
//  - a task released before reaching its final send is unwound by throwing an exception
//    (ttg::device::detail::fiber_unwind) from its pending await(), which must not be
//    swallowed by a catch(...) in the task body;
//  - a fiber may be resumed on another OS thread than the one it suspended on (e.g., created
//    by a worker, resumed by the thread managing the device), which compilers do not expect:
//    within one function, they may reuse the address of a thread_local variable (or the
//    thread pointer) computed before a call to await() after it returns (GCC PR 26461; same
//    for LLVM outside of coroutines). ttg::device::await() and its post-resume parts are
//    separate, non-inlined functions for this reason. The task body itself should not access
//    thread_local variables (directly or through inlined functions, e.g. those returning the
//    current stream or device) both before and after an await() if it may be resumed on
//    another thread; x86-64 is less exposed (most TLS accesses are
//    %fs-relative loads) but not immune; on aarch64 the thread pointer is read into a register.

#ifndef TTG_DEVICE_FIBER_H
#define TTG_DEVICE_FIBER_H

#include "ttg/config.h"

#if defined(TTG_HAVE_COROUTINE) && defined(TTG_HAVE_DEVICE_FIBERS)

#include <cassert>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "ttg/device/task.h"
#include "ttg/util/coro_frame_pool.h"
#include "ttg/util/ult.h"

#if defined(_MSC_VER)
#define TTG_DEVICE_FIBER_NOINLINE __declspec(noinline)
#else
#define TTG_DEVICE_FIBER_NOINLINE __attribute__((noinline))
#endif

namespace ttg::device {

  namespace detail {

    /// thrown from ttg::device::await() into a fiber's task body to unwind it, see device_fiber::destroy
    struct fiber_unwind {};

    /**
     * The control block of a device task run as a fiber: the fiber's context and stack, and
     * the state of the device task (the equivalent of a coroutine's promise). Allocated from
     * the same pool as coroutine frames, so the comparison of the two implementations is not
     * skewed by the allocator.
     */
    class device_fiber : public ttg::detail::pooled_coro_frame {
     public:
      using entry_fn = void (*)(void*);

      /// create a fiber that will invoke fn(arg) once resumed for the first time
      static device_fiber* create(entry_fn fn, void* arg) { return new device_fiber(fn, arg); }

      static device_fiber* from_address(void* address) { return static_cast<device_fiber*>(address); }
      void* address() { return this; }

      /// the state of the device task, see device_task_state
      device_task_state& state() { return m_st; }
      const device_task_state& state() const { return m_st; }

      /// @return true once the task body returned (or was unwound)
      bool completed() const { return m_ctx.finished(); }

      /**
       * Runtime side: run the task until it suspends in ttg::device::await() or returns.
       * Rethrows an exception escaping the task body, like resuming a coroutine does.
       */
      void resume() {
        device_fiber*& cur = current_ref();
        device_fiber* prev = cur;
        cur = this;
        m_ctx.resume();
        /* we are back on the resumer's own stack, i.e., on the same thread as before */
        cur = prev;
        if (m_exception) {
          std::exception_ptr e = std::move(m_exception);
          m_exception = nullptr;
          std::rethrow_exception(e);
        }
      }

      /**
       * Runtime side: release the fiber. A task suspended at its final send (SENDOUT) is
       * resumed to return from its task body. A task suspended elsewhere is unwound: its
       * pending ttg::device::await() throws fiber_unwind. Either way the destructors of the
       * task body's local variables run, as they do when a coroutine is destroyed.
       */
      void destroy() {
        if (!m_ctx.finished()) {
          if (m_st.state() == TTG_DEVICE_CORO_SENDOUT) {
            m_finishing = true;
          } else {
            m_unwinding = true;
          }
          try {
            resume();
          } catch (const std::exception& e) {
            std::cerr << "Device fiber: exception while releasing the task: " << e.what() << std::endl;
          } catch (...) {
            std::cerr << "Device fiber: unknown exception while releasing the task" << std::endl;
          }
          assert(m_ctx.finished());
        }
        delete this;
      }

      /**
       * Fiber side: switch back to the runtime. Throws fiber_unwind if the task is
       * released while suspended or if it tries to suspend while being released.
       */
      TTG_DEVICE_FIBER_NOINLINE void yield() {
        if (m_finishing || m_unwinding) throw fiber_unwind{};
        m_ctx.yield();
        if (m_unwinding) throw fiber_unwind{};
      }

      /// Fiber side: the fiber running on the calling thread, or nullptr
      TTG_DEVICE_FIBER_NOINLINE static device_fiber* current() { return current_ref(); }

      /// Fiber side: the fiber running on the calling thread; throws if there is none
      static device_fiber* current_checked() {
        device_fiber* f = current();
        if (nullptr == f) {
          throw std::logic_error(
              "ttg::device::await() called outside of a device task run as a fiber "
              "(device task bodies returning ttg::device::Task must use co_await instead)");
        }
        return f;
      }

     private:
      device_fiber(entry_fn fn, void* arg)
          : m_stack(ttg::detail::ult::stack_pool::instance().allocate()), m_fn(fn), m_arg(arg) {
        m_ctx.start(m_stack, &trampoline, this);
      }

      ~device_fiber() { ttg::detail::ult::stack_pool::instance().deallocate(m_stack); }

      static device_fiber*& current_ref() {
        static thread_local device_fiber* cur = nullptr;
        return cur;
      }

      static void trampoline(void* arg) {
        auto* self = static_cast<device_fiber*>(arg);
        self->m_st.set_state(TTG_DEVICE_CORO_INIT);
        /* no exception may escape the fiber: hand it to the resumer instead */
        try {
          self->m_fn(self->m_arg);
        } catch (const fiber_unwind&) {
          /* released while suspended */
        } catch (const std::exception& e) {
          std::cerr << "Task fiber caught an unhandled exception: " << e.what() << std::endl;
          self->m_exception = std::current_exception();
        } catch (...) {
          std::cerr << "Task fiber caught an unhandled exception!" << std::endl;
          self->m_exception = std::current_exception();
        }
        self->m_st.set_state(TTG_DEVICE_CORO_COMPLETE);
      }

      ttg::detail::ult::context m_ctx;
      ttg::detail::ult::stack m_stack;
      device_task_state m_st;
      entry_fn m_fn;
      void* m_arg;
      std::exception_ptr m_exception;
      bool m_finishing = false;  // released at SENDOUT: run to the end of the task body
      bool m_unwinding = false;  // released elsewhere: unwind the task body
    };

  }  // namespace detail

  namespace detail {
    /* The parts of ttg::device::await that run after the fiber was resumed, possibly on
     * another thread than the one it suspended on. They read thread-local variables of the
     * runtime (e.g., the current task), so they must not share a function frame with code
     * that read thread-local variables before suspending: compilers may reuse the address
     * computed before the switch (they assume a function runs on one thread). Hence every
     * await() and every post-resume part is a separate, non-inlined function. */
    template <typename... Ts>
    TTG_DEVICE_FIBER_NOINLINE void fiber_resume_wait(wait_kernel_t<Ts...>& a) {
      a.await_resume();
    }

    template <typename Key, typename... Args>
    TTG_DEVICE_FIBER_NOINLINE ttg::device::batch_view<Key, Args...> fiber_resume_coop() {
      return TTG_IMPL_NS::detail::make_batch_view<Key, Args...>();
    }
  }  // namespace detail

  /**
   * \defgroup device_fiber_await Suspension points of device tasks run as fibers
   * The equivalent of `co_await x` in a device task run as a fiber (a device task whose
   * body returns void, see ttg/device/fiber.h). Block the task body until the runtime
   * resumes it, with the same semantics as the coroutine's `co_await`. Not inlined, so that
   * thread-local variables the runtime reads before suspending are not cached in the task
   * body's frame (see detail::fiber_resume_wait).
   * @{
   */

  /// \sa ttg::device::select
  template <typename... Ts>
  TTG_DEVICE_FIBER_NOINLINE void await(detail::to_device_t<Ts...>&& a) {
    auto* f = detail::device_fiber::current_checked();
    f->state().enter_select(a);
    f->yield();
  }

  /// \sa ttg::device::wait
  template <typename... Ts>
  TTG_DEVICE_FIBER_NOINLINE void await(detail::wait_kernel_t<Ts...>&& a) {
    auto* f = detail::device_fiber::current_checked();
    f->state().enter_wait(a);
    f->yield();
    detail::fiber_resume_wait(a);
  }

  /// \sa ttg::device::wait_final
  template <typename... Ts>
  TTG_DEVICE_FIBER_NOINLINE void await(detail::wait_final_t<Ts...>&& a) {
    auto* f = detail::device_fiber::current_checked();
    f->state().enter_wait_final(a);
    f->yield();
    /* nothing to do after resuming, see wait_final_t::await_resume */
  }

  /// \sa ttg::device::forward
  TTG_DEVICE_FIBER_NOINLINE inline void await(detail::send_list&& sends) {
    auto* f = detail::device_fiber::current_checked();
    f->state().enter_sendout(std::move(sends));
    f->yield();
  }

  TTG_DEVICE_FIBER_NOINLINE inline void await(std::vector<detail::send_t>&& sends) {
    auto* f = detail::device_fiber::current_checked();
    f->state().enter_sendout(std::move(sends));
    f->yield();
  }

  /// \sa ttg::device::send, ttg::device::broadcast
  TTG_DEVICE_FIBER_NOINLINE inline void await(detail::send_t&& send) {
    auto* f = detail::device_fiber::current_checked();
    f->state().enter_sendout(std::move(send));
    f->yield();
  }

  /// \sa ttg::device::suspend
  TTG_DEVICE_FIBER_NOINLINE inline void await(detail::suspend_t&&) {
    auto* f = detail::device_fiber::current_checked();
    auto resume_state = f->state().enter_suspend();
    f->yield();
    f->state().set_state(resume_state);
  }

  /// \sa ttg::device::coop
  template <typename Key, typename... Args>
  TTG_DEVICE_FIBER_NOINLINE ttg::device::batch_view<Key, Args...> await(detail::coop_t<Key, Args...>&& a) {
    auto* f = detail::device_fiber::current_checked();
    f->state().check_coop();
    /* lives on the fiber's stack across the suspension, like coop_awaiter in a coroutine frame */
    std::tuple<Args&...> args = a.args;
    f->state().set_batch_args(static_cast<void*>(&args), &detail::coop_type_tag<Key, Args...>);
    f->yield();
    return detail::fiber_resume_coop<Key, Args...>();
  }

  /** @} */

}  // namespace ttg::device

#endif  // defined(TTG_HAVE_COROUTINE) && defined(TTG_HAVE_DEVICE_FIBERS)

#endif  // TTG_DEVICE_FIBER_H
