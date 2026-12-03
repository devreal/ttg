// SPDX-License-Identifier: BSD-3-Clause
//
// Pooled stacks for user-level threads (see ttg/util/ult.h).
//
// A ULT stack is a fixed-size region of mmap'd memory, optionally with a PROT_NONE guard
// page below it so that an overflow faults instead of silently corrupting the neighboring
// stack. Stacks are recycled through per-thread caches backed by a central free list: a
// device task's stack is typically allocated by a worker (when the task first runs) and
// released by another thread (when the task completes), so stacks migrate between
// threads, just like coroutine frames do (see ttg/util/coro_frame_pool.h).
//
// Tunable via environment variables (read once, at first use):
//   TTG_ULT_STACK_SIZE            usable stack size in bytes, K/M suffixes accepted (default 128K)
//   TTG_ULT_STACK_GUARD           1 to place a guard page below every stack, 0 to omit it (default 1)
//   TTG_ULT_POOL_THREAD_CACHE     max. number of stacks cached per thread (default 64)
//   TTG_ULT_POOL_CENTRAL_KEEP     max. number of stacks kept on the central free list (default 4096)

#ifndef TTG_UTIL_ULT_STACK_H
#define TTG_UTIL_ULT_STACK_H

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#define TTG_ULT_STACK_HAVE_MMAP 1
#endif

namespace ttg::detail::ult {

  /// a stack of a user-level thread: the usable region is [base, base + size)
  struct stack {
    void* base = nullptr;
    std::size_t size = 0;

    /// @return the highest address of the usable region (stacks grow down on all supported platforms)
    void* top() const { return static_cast<char*>(base) + size; }
    explicit operator bool() const { return base != nullptr; }
  };

  struct stack_pool_config {
    std::size_t stack_size = std::size_t{128} << 10;
    bool guard_page = true;
    std::size_t thread_cache = 64;
    std::size_t central_keep = 4096;

    static std::size_t parse_size(const char* str, std::size_t dflt) {
      if (str == nullptr || *str == '\0') return dflt;
      char* end = nullptr;
      unsigned long long val = std::strtoull(str, &end, 10);
      if (end == str) return dflt;
      switch (*end) {
        case 'k': case 'K': val <<= 10; break;
        case 'm': case 'M': val <<= 20; break;
        case 'g': case 'G': val <<= 30; break;
        default: break;
      }
      return static_cast<std::size_t>(val);
    }

    static stack_pool_config from_env() {
      stack_pool_config cfg;
      cfg.stack_size = parse_size(std::getenv("TTG_ULT_STACK_SIZE"), cfg.stack_size);
      if (const char* g = std::getenv("TTG_ULT_STACK_GUARD")) cfg.guard_page = (std::atoi(g) != 0);
      cfg.thread_cache = parse_size(std::getenv("TTG_ULT_POOL_THREAD_CACHE"), cfg.thread_cache);
      cfg.central_keep = parse_size(std::getenv("TTG_ULT_POOL_CENTRAL_KEEP"), cfg.central_keep);
      return cfg;
    }
  };

  /**
   * Process-wide pool of equally-sized ULT stacks with per-thread caches.
   * @note intentionally never destroyed (see instance()), so that thread caches flushed at
   *       thread exit, including after main() returns, always find a live pool
   */
  class stack_pool {
   public:
    static stack_pool& instance() {
      static stack_pool* pool = new stack_pool(stack_pool_config::from_env());
      return *pool;
    }

    explicit stack_pool(const stack_pool_config& cfg) : m_cfg(cfg) {
      m_page = page_size();
      /* round the usable size up to whole pages, at least two of them */
      m_cfg.stack_size = std::max<std::size_t>(2 * m_page, (m_cfg.stack_size + m_page - 1) / m_page * m_page);
    }

    std::size_t stack_size() const { return m_cfg.stack_size; }
    const stack_pool_config& config() const { return m_cfg; }

    stack allocate() {
      auto& tc = thread_cache();
      if (!tc.stacks.empty()) {
        stack s = tc.stacks.back();
        tc.stacks.pop_back();
        return s;
      }
      /* refill half of the thread cache from the central list in one go */
      {
        std::lock_guard<std::mutex> lock(m_mtx);
        if (!m_central.empty()) {
          std::size_t n = std::min(m_central.size(), std::max<std::size_t>(1, m_cfg.thread_cache / 2));
          for (std::size_t i = 0; i + 1 < n; ++i) {
            tc.stacks.push_back(m_central.back());
            m_central.pop_back();
          }
          stack s = m_central.back();
          m_central.pop_back();
          return s;
        }
      }
      return map_stack();
    }

    void deallocate(stack s) {
      if (!s) return;
      auto& tc = thread_cache();
      if (tc.stacks.size() < m_cfg.thread_cache) {
        tc.stacks.push_back(s);
        return;
      }
      /* thread cache full: hand half of it to the central list */
      flush(tc.stacks, tc.stacks.size() / 2);
      tc.stacks.push_back(s);
    }

   private:
    struct cache_t {
      std::vector<stack> stacks;
      ~cache_t() { stack_pool::instance().flush(stacks, stacks.size()); }
    };

    static cache_t& thread_cache() {
      static thread_local cache_t cache;
      return cache;
    }

    /* move the last n stacks of v to the central list, unmapping those that do not fit */
    void flush(std::vector<stack>& v, std::size_t n) {
      std::vector<stack> excess;
      {
        std::lock_guard<std::mutex> lock(m_mtx);
        for (std::size_t i = 0; i < n; ++i) {
          stack s = v.back();
          v.pop_back();
          if (m_central.size() < m_cfg.central_keep) {
            m_central.push_back(s);
          } else {
            excess.push_back(s);
          }
        }
      }
      for (auto& s : excess) unmap_stack(s);
    }

    static std::size_t page_size() {
#if defined(TTG_ULT_STACK_HAVE_MMAP)
      return static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
#else
      return 4096;
#endif
    }

    std::size_t guard_size() const { return m_cfg.guard_page ? m_page : 0; }

    stack map_stack() {
      const std::size_t total = m_cfg.stack_size + guard_size();
#if defined(TTG_ULT_STACK_HAVE_MMAP)
      void* mem = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
      if (mem == MAP_FAILED) throw std::bad_alloc{};
      if (guard_size() > 0) {
        /* stacks grow down: the guard page is the lowest page */
        ::mprotect(mem, guard_size(), PROT_NONE);
      }
#else
      void* mem = std::aligned_alloc(m_page, total);
      if (mem == nullptr) throw std::bad_alloc{};
#endif
      return stack{static_cast<char*>(mem) + guard_size(), m_cfg.stack_size};
    }

    void unmap_stack(stack s) {
      void* mem = static_cast<char*>(s.base) - guard_size();
#if defined(TTG_ULT_STACK_HAVE_MMAP)
      ::munmap(mem, s.size + guard_size());
#else
      std::free(mem);
#endif
    }

    stack_pool_config m_cfg;
    std::size_t m_page = 4096;
    std::mutex m_mtx;
    std::vector<stack> m_central;
  };

}  // namespace ttg::detail::ult

#endif  // TTG_UTIL_ULT_STACK_H
