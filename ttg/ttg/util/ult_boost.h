// SPDX-License-Identifier: BSD-3-Clause
//
// User-level thread context on top of Boost.Context (boost::context::fiber), see ttg/util/ult.h.

#ifndef TTG_UTIL_ULT_BOOST_H
#define TTG_UTIL_ULT_BOOST_H

#include <cassert>
#include <cstddef>
#include <memory>
#include <utility>

#include <boost/context/fiber.hpp>
#include <boost/context/preallocated.hpp>
#include <boost/context/stack_context.hpp>

#include "ttg/util/ult_stack.h"

namespace ttg::detail::ult {

  /**
   * An asymmetric user-level thread context implemented with boost::context::fiber
   * (fcontext: hand-written assembly context switches for x86_64, aarch64, ppc64le, ...).
   *
   * The thread calling resume() switches into the context, which runs until it calls
   * yield() or its entry function returns; resume() then returns. A suspended context may
   * be resumed by any OS thread.
   *
   * The context does not own its stack: Boost places its control record at the top of the
   * provided stack and is told not to free it (the stack is returned to its pool by the owner
   * of the context once finished() holds).
   */
  class boost_context {
   public:
    using entry_fn = void (*)(void*);

    boost_context() = default;
    boost_context(const boost_context&) = delete;
    boost_context& operator=(const boost_context&) = delete;

    ~boost_context() {
      /* a non-empty boost fiber would be unwound by its destructor; we require the
       * context to have run to completion (see device_fiber::destroy) */
      assert(!m_fiber && "boost_context destroyed while suspended");
    }

    /// prepare the context to run fn(arg) on stack s, without running it yet
    void start(stack s, entry_fn fn, void* arg) {
      m_fn = fn;
      m_arg = arg;
      m_finished = false;
      boost::context::stack_context sctx;
      sctx.size = s.size;
      sctx.sp = s.top();
      /* Boost places the fiber's control record below sp */
      m_fiber = boost::context::fiber{std::allocator_arg, boost::context::preallocated(sctx.sp, sctx.size, sctx),
                                      noop_stack_allocator{}, [this](boost::context::fiber&& caller) {
                                        m_caller = std::move(caller);
                                        m_fn(m_arg);
                                        m_finished = true;
                                        return std::move(m_caller);
                                      }};
    }

    /// switch into the context; returns once it yields or finishes
    void resume() {
      assert(m_fiber && !m_finished);
      m_fiber = std::move(m_fiber).resume();
    }

    /// switch back to the thread that resumed this context (call from inside the context only)
    void yield() { m_caller = std::move(m_caller).resume(); }

    /// @return true once the entry function returned
    bool finished() const { return m_finished; }

    static constexpr const char* name() { return "boost.context"; }

   private:
    /* the stack is owned by the caller of start() */
    struct noop_stack_allocator {
      boost::context::stack_context allocate() { return {}; }
      void deallocate(boost::context::stack_context&) noexcept {}
    };

    boost::context::fiber m_fiber;   // the suspended context, while not running
    boost::context::fiber m_caller;  // the suspended resumer, while the context runs
    entry_fn m_fn = nullptr;
    void* m_arg = nullptr;
    bool m_finished = true;
  };

}  // namespace ttg::detail::ult

#endif  // TTG_UTIL_ULT_BOOST_H
