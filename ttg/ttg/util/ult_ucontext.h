// SPDX-License-Identifier: BSD-3-Clause
//
// User-level thread context on top of POSIX ucontext (makecontext/swapcontext), see ttg/util/ult.h.
//
// Dependency-free fallback to Boost.Context. Expect it to be considerably slower: glibc's
// swapcontext saves and restores the signal mask, i.e., makes a system call on every switch.
// On macOS the ucontext routines are deprecated and only declared if _XOPEN_SOURCE is
// defined before any system header is included (TTG's CMake does so for this backend).

#ifndef TTG_UTIL_ULT_UCONTEXT_H
#define TTG_UTIL_ULT_UCONTEXT_H

#include <cassert>
#include <cstdint>
#include <cstdlib>

#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#error "ttg/util/ult_ucontext.h: define _XOPEN_SOURCE (e.g., -D_XOPEN_SOURCE=600 -D_DARWIN_C_SOURCE) on macOS"
#endif
#include <ucontext.h>

#include "ttg/util/ult_stack.h"

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define TTG_ULT_ASAN 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#define TTG_ULT_ASAN 1
#endif
#if defined(TTG_ULT_ASAN)
#include <sanitizer/common_interface_defs.h>
#endif

#if defined(__APPLE__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif

namespace ttg::detail::ult {

  /**
   * An asymmetric user-level thread context implemented with POSIX ucontext.
   * Same interface and semantics as boost_context (see ttg/util/ult_boost.h).
   */
  class ucontext_context {
   public:
    using entry_fn = void (*)(void*);

    ucontext_context() = default;
    ucontext_context(const ucontext_context&) = delete;
    ucontext_context& operator=(const ucontext_context&) = delete;

    void start(stack s, entry_fn fn, void* arg) {
      m_fn = fn;
      m_arg = arg;
      m_finished = false;
      m_stack = s;
      if (::getcontext(&m_ctx) != 0) std::abort();
      m_ctx.uc_stack.ss_sp = s.base;
      m_ctx.uc_stack.ss_size = s.size;
      m_ctx.uc_link = nullptr;  // the trampoline never returns, see below
      /* makecontext only portably passes int arguments: split the pointer */
      const auto self = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(this));
      ::makecontext(&m_ctx, reinterpret_cast<void (*)()>(&trampoline), 2, static_cast<unsigned>(self >> 32),
                    static_cast<unsigned>(self & 0xffffffffu));
    }

    void resume() {
      assert(!m_finished);
#if defined(TTG_ULT_ASAN)
      void* fake_stack = nullptr;
      __sanitizer_start_switch_fiber(&fake_stack, m_stack.base, m_stack.size);
#endif
      ::swapcontext(&m_caller, &m_ctx);
#if defined(TTG_ULT_ASAN)
      __sanitizer_finish_switch_fiber(fake_stack, nullptr, nullptr);
#endif
    }

    void yield() {
#if defined(TTG_ULT_ASAN)
      void* fake_stack = nullptr;
      __sanitizer_start_switch_fiber(&fake_stack, m_caller_stack_bottom, m_caller_stack_size);
#endif
      ::swapcontext(&m_ctx, &m_caller);
#if defined(TTG_ULT_ASAN)
      __sanitizer_finish_switch_fiber(fake_stack, &m_caller_stack_bottom, &m_caller_stack_size);
#endif
    }

    bool finished() const { return m_finished; }

    static constexpr const char* name() { return "ucontext"; }

   private:
    static void trampoline(unsigned hi, unsigned lo) {
      auto* self = reinterpret_cast<ucontext_context*>(
          static_cast<std::uintptr_t>((static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo)));
#if defined(TTG_ULT_ASAN)
      __sanitizer_finish_switch_fiber(nullptr, &self->m_caller_stack_bottom, &self->m_caller_stack_size);
#endif
      self->m_fn(self->m_arg);
      self->m_finished = true;
      /* switch back for good; the stack is released by the owner of the context */
#if defined(TTG_ULT_ASAN)
      __sanitizer_start_switch_fiber(nullptr, self->m_caller_stack_bottom, self->m_caller_stack_size);
#endif
      ::setcontext(&self->m_caller);
      std::abort();  // not reached
    }

    ucontext_t m_ctx;
    ucontext_t m_caller;
    stack m_stack;
    entry_fn m_fn = nullptr;
    void* m_arg = nullptr;
    bool m_finished = true;
#if defined(TTG_ULT_ASAN)
    const void* m_caller_stack_bottom = nullptr;
    std::size_t m_caller_stack_size = 0;
#endif
  };

}  // namespace ttg::detail::ult

#if defined(__APPLE__)
#pragma clang diagnostic pop
#endif

#endif  // TTG_UTIL_ULT_UCONTEXT_H
