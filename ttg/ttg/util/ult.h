// SPDX-License-Identifier: BSD-3-Clause
//
// Minimal, portable user-level thread (ULT) contexts for running TTG device tasks as
// stackful fibers instead of C++20 coroutines (see ttg/device/fiber.h).
//
// This is deliberately a context-switch layer, not a ULT runtime: PaRSEC owns scheduling
// and needs to resume one specific task, synchronously, from whatever thread it is running
// on (a worker or the thread managing a device), until the task reaches its next suspension
// point. That is asymmetric resume/yield, which is exactly what a coroutine handle provides.
// ULT runtimes such as qthreads or Argobots only let their own scheduler (running on their
// own shepherds/execution streams) run or resume a ULT, so they do not fit here.
//
// Backends (selected at configure time, TTG_ULT_BACKEND):
//  - boost_context: Boost.Context fibers (fcontext), the fast and portable default;
//  - ucontext: POSIX makecontext/swapcontext, dependency-free but slow (sigprocmask per switch).
//
// A context provides
//   void start(ult::stack, void (*fn)(void*), void* arg);  // prepare to run fn(arg) on the stack
//   void resume();    // switch in; returns once the context yields or fn returns
//   void yield();     // from inside the context: switch back to the resumer
//   bool finished() const;
// A suspended context may be resumed by any OS thread.

#ifndef TTG_UTIL_ULT_H
#define TTG_UTIL_ULT_H

#include "ttg/config.h"

#include "ttg/util/ult_stack.h"

#if defined(TTG_ULT_USE_BOOST_CONTEXT)
#include "ttg/util/ult_boost.h"
namespace ttg::detail::ult {
  using context = boost_context;
}
#elif defined(TTG_ULT_USE_UCONTEXT)
#include "ttg/util/ult_ucontext.h"
namespace ttg::detail::ult {
  using context = ucontext_context;
}
#else
#error "ttg/util/ult.h: no user-level thread backend configured (TTG_ULT_USE_BOOST_CONTEXT or TTG_ULT_USE_UCONTEXT)"
#endif

#endif  // TTG_UTIL_ULT_H
