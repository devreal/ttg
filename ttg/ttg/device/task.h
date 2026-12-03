// SPDX-License-Identifier: BSD-3-Clause
#ifndef TTG_DEVICE_TASK_H
#define TTG_DEVICE_TASK_H

#include <algorithm>
#include <array>
#include <vector>
#include <type_traits>
#include <stdexcept>
#include <span>


#include "ttg/fwd.h"
#include "ttg/impl_selector.h"
#include "ttg/ptr.h"
#include "ttg/devicescope.h"
#include "ttg/device/batch.h"
#include "ttg/util/coro_frame_pool.h"

#ifdef TTG_HAVE_COROUTINE

namespace ttg::device {

  namespace detail {

    struct device_input_data_t {
      using impl_data_t = decltype(TTG_IMPL_NS::buffer_data(std::declval<ttg::Buffer<int>>()));

      device_input_data_t() = default;
      device_input_data_t(impl_data_t data, ttg::scope scope, bool isconst, bool isscratch)
      : impl_data(data), scope(scope), is_const(isconst), is_scratch(isscratch)
      { }
      impl_data_t impl_data{};
      ttg::scope scope{};
      bool is_const = false;
      bool is_scratch = false;
    };

    template <typename... Ts>
    struct to_device_t {
      std::tuple<std::add_lvalue_reference_t<Ts>...> ties;
    };

    /* extract buffer information from to_device_t */
    template<typename... Ts, std::size_t... Is>
    auto extract_buffer_data(detail::to_device_t<Ts...>& a, std::index_sequence<Is...>) {
      using arg_types = std::tuple<Ts...>;
      return std::array<device_input_data_t, sizeof...(Ts)>{
                device_input_data_t{TTG_IMPL_NS::buffer_data(std::get<Is>(a.ties)),
                                    std::get<Is>(a.ties).scope(),
                                    ttg::meta::is_const_v<std::tuple_element_t<Is, arg_types>>,
                                    ttg::meta::is_devicescratch_v<std::tuple_element_t<Is, arg_types>>}...};
    }
  }  // namespace detail

  /**
   * A collection of input buffer objects to be used in a device task.
   *
   * TODO:
   *  - Filter out empty buffers. They can cause problems if empty flows appear between non-empty flows.
   *  - Filter out or error out on duplicated buffers.
   */
  struct Input {
  private:
    /* Inline storage for the common case: an Input is typically built by a task on a worker
     * thread and destroyed by the thread managing the device after the kernel launch, where
     * freeing a heap block allocated by another thread is expensive. Only an Input with more
     * buffers than that uses the heap (all entries then live in m_overflow). */
    static constexpr std::size_t inline_capacity = 24;
    std::array<detail::device_input_data_t, inline_capacity> m_inline;
    std::vector<detail::device_input_data_t> m_overflow;
    std::size_t m_size = 0;

    void push(detail::device_input_data_t d) {
      if (m_size < inline_capacity) {
        m_inline[m_size] = d;
      } else {
        if (m_size == inline_capacity) {
          m_overflow.reserve(2*inline_capacity);
          m_overflow.assign(m_inline.begin(), m_inline.end());
        }
        m_overflow.push_back(d);
      }
      ++m_size;
    }

  public:
    Input() { }
    template<typename... Args>
    Input(Args&&... args)
    {
      (push(detail::device_input_data_t{TTG_IMPL_NS::buffer_data(args), args.scope(),
                                        std::is_const_v<std::remove_reference_t<Args>>,
                                        ttg::meta::is_devicescratch_v<std::decay_t<Args>>}), ...);
    }

    template<typename T>
    void add(T&& v) {
      using type = std::remove_reference_t<T>;
      push(detail::device_input_data_t{TTG_IMPL_NS::buffer_data(v), v.scope(), std::is_const_v<type>,
                                       ttg::meta::is_devicescratch_v<type>});
    }

    ttg::span<detail::device_input_data_t> span() {
      if (m_size > inline_capacity) return ttg::span(m_overflow.data(), m_size);
      return ttg::span(m_inline.data(), m_size);
    }
  };

  namespace detail {
    // overload for Input
    template <>
    struct to_device_t<Input> {
      Input& input;
    };
  } // namespace detail

  /**
   * Select a device to execute on based on the provided buffer and scratchspace objects.
   * Returns an object that should be awaited on using \c co_await.
   * Upon resume, the device is selected (i.e., \sa ttg::device::current_device and
   * \sa ttg::device::current_stream are available) and the buffers are available on the
   * selected device.
   */
  template <typename... Args>
  [[nodiscard]]
  inline auto select(Args &&...args) {
    return detail::to_device_t<std::remove_reference_t<Args>...>{std::tie(std::forward<Args>(args)...)};
  }

  [[nodiscard]]
  inline auto select(Input& input) {
    return detail::to_device_t<Input>{input};
  }

  namespace detail {

    enum ttg_device_coro_state {
      TTG_DEVICE_CORO_STATE_NONE,
      TTG_DEVICE_CORO_INIT,
      TTG_DEVICE_CORO_WAIT_TRANSFER,
      /* suspended inside ttg::device::coop(), having registered this task's
       * batch arguments; resumed once every sibling task collected into the
       * same batch has also registered (see TT::set_batch_matcher and the
       * parsec backend's device_static_submit). */
      TTG_DEVICE_CORO_WAIT_BATCH,
      TTG_DEVICE_CORO_WAIT_KERNEL,
      /* suspended inside ttg::device::wait_final(): the task needs the device
       * for nothing else, the runtime resumes it on a worker thread once its
       * device work completed (see the parsec backend's device_static_op) */
      TTG_DEVICE_CORO_WAIT_FINAL,
      TTG_DEVICE_CORO_SENDOUT,
      TTG_DEVICE_CORO_COMPLETE,
      /* suspended inside ttg::device::suspend(); the runtime will resume the
       * task at a later time, after which the task continues in the state
       * it had before the suspension. */
      TTG_DEVICE_CORO_SUSPENDED
    };

    struct suspend_t { };

    /* the awaiter behind ttg::device::suspend(): always suspends and restores
     * the state the coroutine was in before suspending once it is resumed */
    struct suspend_awaiter {
      ttg_device_coro_state& state;
      ttg_device_coro_state resume_state;

      constexpr bool await_ready() const noexcept { return false; }

      template <typename Promise>
      constexpr void await_suspend(ttg::coroutine_handle<Promise>) const noexcept {}

      void await_resume() noexcept { state = resume_state; }
    };

    template <typename... Ts>
    struct wait_kernel_t {
      std::tuple<std::add_lvalue_reference_t<Ts>...> ties;

      /* always suspend */
      constexpr bool await_ready() const noexcept { return false; }

      /* always suspend */
      template <typename Promise>
      constexpr void await_suspend(ttg::coroutine_handle<Promise>) const noexcept {}

      void await_resume() noexcept {
        if constexpr (sizeof...(Ts) > 0) {
          /* hook to allow the backend to handle the data after pushout */
          TTG_IMPL_NS::post_device_out(ties);
        }
      }
    };

    template <typename... Ts>
    struct wait_final_t {
      std::tuple<std::add_lvalue_reference_t<Ts>...> ties;

      /* always suspend */
      constexpr bool await_ready() const noexcept { return false; }

      /* always suspend */
      template <typename Promise>
      constexpr void await_suspend(ttg::coroutine_handle<Promise>) const noexcept {}

      /* the host copies were marked current when the task suspended (see
       * device_task_promise_type::await_transform), nothing to do here */
      void await_resume() noexcept {}
    };

    /* the awaiter behind ttg::device::coop(); stores this task's batch
     * arguments (a copy of the tuple of references built by coop(), kept
     * alive as part of this awaiter, which itself lives in the coroutine
     * frame across the suspension) so that whichever task ends up building
     * the batch_view (see TTG_IMPL_NS::make_batch_view) can read them back
     * off of every collected sibling task's own promise. */
    template <typename Key, typename... Args>
    struct coop_awaiter {
      std::tuple<Args&...> args;

      /* always suspend: the runtime resumes this a second time, once every
       * sibling task collected into the same batch has also registered its
       * own arguments (see the parsec backend's device_static_submit). */
      constexpr bool await_ready() const noexcept { return false; }

      template <typename Promise>
      void await_suspend(ttg::coroutine_handle<Promise> h) noexcept {
        h.promise().set_batch_args(static_cast<void*>(&args), &coop_type_tag<Key, Args...>);
      }

      ttg::device::batch_view<Key, Args...> await_resume() {
        return TTG_IMPL_NS::detail::make_batch_view<Key, Args...>();
      }
    };
  }  // namespace detail

  /**
   * Wait for previously submitted kernels to complete and provided
   * ttg::Buffer and ttg::devicescratch to be transferred back to host.
   * Must only be called after awaiting \sa ttg::device::select has resumed.
   */
  template <typename... Buffers>
  [[nodiscard]]
  inline auto wait(Buffers &&...args) {
    static_assert(
        ((ttg::meta::is_buffer_v<std::decay_t<Buffers>> || ttg::meta::is_devicescratch_v<std::decay_t<Buffers>>) &&
         ...),
        "Only ttg::Buffer and ttg::devicescratch can be waited on!");
    return detail::wait_kernel_t<std::remove_reference_t<Buffers>...>{std::tie(std::forward<Buffers>(args)...)};
  }

  /**
   * Like \sa ttg::device::wait, but also tells the runtime that the task will not use
   * the device again: no kernels, transfers, ttg::device::current_stream() or
   * ttg::device::wait() after it. The task is resumed on a worker thread instead of the
   * thread managing the device, once the submitted kernels and the transfers of the
   * provided ttg::Buffer and ttg::devicescratch to the host completed. The task's sends
   * then also run on that worker. If a send requires data to be pushed out to the host,
   * the runtime hands the task back to the device for that, so prefer
   * \sa ttg::device::wait for tasks that usually push their data out.
   * Must only be called after awaiting \sa ttg::device::select has resumed.
   */
  template <typename... Buffers>
  [[nodiscard]]
  inline auto wait_final(Buffers &&...args) {
    static_assert(
        ((ttg::meta::is_buffer_v<std::decay_t<Buffers>> || ttg::meta::is_devicescratch_v<std::decay_t<Buffers>>) &&
         ...),
        "Only ttg::Buffer and ttg::devicescratch can be waited on!");
    return detail::wait_final_t<std::remove_reference_t<Buffers>...>{std::tie(std::forward<Buffers>(args)...)};
  }

  /**
   * Yield control back to the runtime, which will resume the task at a later
   * time. Can be used before \sa ttg::device::select (e.g., to wait for a
   * condition that is required to pick the task's inputs) and between
   * \sa ttg::device::select and the final send/broadcast (e.g., to wait for
   * a condition before submitting a kernel). Any kernels and transfers
   * submitted before suspending remain enqueued on the current stream.
   */
  [[nodiscard]]
  inline auto suspend() {
    return detail::suspend_t{};
  }

  /******************************
   * Send/Broadcast handling
   * We pass the value returned by the backend's copy handler into a coroutine
   * and execute the first part (prepare), before suspending it.
   * The second part (send/broadcast) is executed after the task completed.
   ******************************/

  namespace detail {
    struct send_coro_promise_type;

    using send_coro_handle_type = ttg::coroutine_handle<send_coro_promise_type>;

    /// a coroutine for sending data from the device
    struct send_coro_state : public send_coro_handle_type {
      using base_type = send_coro_handle_type;

      /// these are members mandated by the promise_type concept
      ///@{

      using promise_type = send_coro_promise_type;

      ///@}

      send_coro_state(base_type base) : base_type(std::move(base)) {}

      base_type &handle() { return *this; }

      /// @return true if ready to resume
      inline bool ready() { return true; }

      /// @return true if task completed and can be destroyed
      inline bool completed();
    };

    /// the promise type for the send coroutine
    struct send_coro_promise_type : public ttg::detail::pooled_coro_frame {
      /* do not suspend the coroutine on first invocation, we want to run
      * the coroutine immediately and suspend only once.
       */
      ttg::suspend_never initial_suspend() { return {}; }

      /* we don't suspend the coroutine at the end.
      * it can be destroyed once the send/broadcast is done
       */
      ttg::suspend_never final_suspend() noexcept { return {}; }

      send_coro_state get_return_object() { return send_coro_state{send_coro_handle_type::from_promise(*this)}; }

      /* the send coros only have an empty co_await */
      ttg::suspend_always await_transform(ttg::Void) { return {}; }

      void unhandled_exception() {
        std::cerr << "Send coroutine caught an unhandled exception!" << std::endl;
        throw;  // fwd
      }

      void return_void() {}
    };

    template <typename Key, typename Value, ttg::Runtime Runtime = ttg::ttg_runtime>
    inline send_coro_state send_coro(const Key &key, Value &&value, ttg::Out<Key, std::decay_t<Value>> &t,
                                     ttg::detail::value_copy_handler<Runtime> &ch) {
      ttg::detail::value_copy_handler<Runtime> copy_handler = std::move(ch);  // destroyed at the end of the coro
      Key k = key;
      t.prepare_send(k, std::forward<Value>(value));
      co_await ttg::Void{};  // we'll come back once the task is done
      t.send(k, std::forward<Value>(value));
    };

    template <typename Value, ttg::Runtime Runtime = ttg::ttg_runtime>
    inline send_coro_state sendv_coro(Value &&value, ttg::Out<void, std::decay_t<Value>> &t,
                                      ttg::detail::value_copy_handler<Runtime> &ch) {
      ttg::detail::value_copy_handler<Runtime> copy_handler = std::move(ch);  // destroyed at the end of the coro
      t.prepare_send(std::forward<Value>(value));
      co_await ttg::Void{};  // we'll come back once the task is done
      t.sendv(std::forward<Value>(value));
    };

    template <typename Key, ttg::Runtime Runtime = ttg::ttg_runtime>
    inline send_coro_state sendk_coro(const Key &key, ttg::Out<Key, void> &t) {
      // no need to prepare the send but we have to suspend once
      Key k = key;
      co_await ttg::Void{};  // we'll come back once the task is done
      t.sendk(k);
    };

    /* NOTE: the terminal type is a template parameter only to work around an nvcc (13.3)
     *       front-end crash ("internal error ... in select_overloaded_function") on coroutine
     *       function templates whose parameter types do not depend on any template parameter
     *       when the promise type declares operator new (see pooled_coro_frame). */
    template <typename OutT, ttg::Runtime Runtime = ttg::ttg_runtime>
    inline send_coro_state send_coro(OutT &t) {
      static_assert(std::is_same_v<std::remove_const_t<OutT>, ttg::Out<void, void>>,
                    "send_coro(t) sends on a terminal without key and value");
      // no need to prepare the send but we have to suspend once
      co_await ttg::Void{};  // we'll come back once the task is done
      t.send();
    };

    template <typename Fn>
    inline send_coro_state on_complete_coro(Fn fn) {
      co_await ttg::Void{};  // we'll come back once the task is done
      fn();
    };

    struct send_t {
      send_coro_state coro;
    };

    /**
     * The sends and broadcasts of a device task, executed once the task has completed.
     * Holds up to inline_capacity sends without allocating (a send is a single coroutine
     * handle), so that collecting the sends of a task does not put malloc on the critical
     * path of the thread managing the device. Move-only: every send runs exactly once.
     */
    class send_list {
     public:
      static constexpr std::size_t inline_capacity = 16;

      send_list() = default;

      send_list(send_list &&other) noexcept
          : m_inline(other.m_inline), m_overflow(std::move(other.m_overflow)), m_size(other.m_size) {
        other.m_size = 0;
        other.m_overflow.clear();
      }

      send_list &operator=(send_list &&other) noexcept {
        if (this != &other) {
          m_inline = other.m_inline;
          m_overflow = std::move(other.m_overflow);
          m_size = other.m_size;
          other.m_size = 0;
          other.m_overflow.clear();
        }
        return *this;
      }

      send_list(const send_list &) = delete;
      send_list &operator=(const send_list &) = delete;

      void push_back(send_t send) {
        if (m_size < inline_capacity) {
          m_inline[m_size] = send.coro.handle();
        } else {
          m_overflow.push_back(send.coro.handle());
        }
        ++m_size;
      }

      std::size_t size() const { return m_size; }
      bool empty() const { return m_size == 0; }

      void clear() {
        m_size = 0;
        m_overflow.clear();
      }

      /// execute all sends, in the order they were added, and clear the list
      void run() {
        const std::size_t n_inline = std::min(m_size, inline_capacity);
        for (std::size_t i = 0; i < n_inline; ++i) m_inline[i].resume();
        for (auto &h : m_overflow) h.resume();
        clear();
      }

     private:
      std::array<send_coro_handle_type, inline_capacity> m_inline{};
      std::vector<send_coro_handle_type> m_overflow;
      std::size_t m_size = 0;
    };
  }  // namespace detail

  /**
   * Invoke \c fn once the device task has completed, i.e., after the runtime
   * has released the task's device data, at the same point where the task's
   * sends and broadcasts are executed. Add the returned object to the sends
   * passed to the task's final \c co_await (e.g., via \sa ttg::device::forward).
   * Useful for publishing data written by the task to other tasks, which must
   * not access it on the device while the writing task is still active.
   */
  template <typename Fn>
  inline detail::send_t on_complete(Fn&& fn) {
    return detail::send_t{detail::on_complete_coro(std::decay_t<Fn>(std::forward<Fn>(fn)))};
  }

  template <size_t i, typename keyT, typename valueT, typename... out_keysT, typename... out_valuesT,
            ttg::Runtime Runtime = ttg::ttg_runtime>
  inline detail::send_t send(const keyT &key, valueT &&value, std::tuple<ttg::Out<out_keysT, out_valuesT>...> &t) {
    ttg::detail::value_copy_handler<Runtime> copy_handler;
    return detail::send_t{
        detail::send_coro(key, copy_handler(std::forward<valueT>(value)), std::get<i>(t), copy_handler)};
  }

  template <size_t i, typename valueT, typename... out_keysT, typename... out_valuesT,
            ttg::Runtime Runtime = ttg::ttg_runtime>
  inline detail::send_t sendv(valueT &&value, std::tuple<ttg::Out<out_keysT, out_valuesT>...> &t) {
    ttg::detail::value_copy_handler<Runtime> copy_handler;
    return detail::send_t{detail::sendv_coro(copy_handler(std::forward<valueT>(value)), std::get<i>(t), copy_handler)};
  }

  template <size_t i, typename Key, typename... out_keysT, typename... out_valuesT,
            ttg::Runtime Runtime = ttg::ttg_runtime>
  inline detail::send_t sendk(const Key &key, std::tuple<ttg::Out<out_keysT, out_valuesT>...> &t) {
    return detail::send_t{detail::sendk_coro(key, std::get<i>(t))};
  }

  // clang-format off
  /// \brief Sends a task id and a value to the template tasks attached to the output terminal of this template task
  /// \param[in] i Identifies which output terminal of this template task to select for sending
  /// \param[in] key: the id of the task(s) receiving the value
  /// \param[in] value: the value to send to the receiving task(s)
  // clang-format on
  template <typename keyT, typename valueT, ttg::Runtime Runtime = ttg::ttg_runtime>
  inline detail::send_t send(size_t i, const keyT &key, valueT &&value) {
    ttg::detail::value_copy_handler<Runtime> copy_handler;
    auto *terminal_ptr = ttg::detail::get_out_terminal<keyT, valueT>(i, "ttg::device::send(i, key, value)");
    return detail::send_t{detail::send_coro(key, copy_handler(std::forward<valueT>(value)), *terminal_ptr, copy_handler)};
  }

  // clang-format off
  /// \brief Sends a task id and a value to the template tasks attached to the output terminal of this template task
  /// \note this is provided to support `send<i>` with and without explicitly-passed terminal tuple
  /// \tparam <i> Identifies which output terminal of this template task to select for sending
  /// \param[in] key: the id of the task(s) receiving the value
  /// \param[in] value: the value to send to the receiving task(s)
  // clang-format on
  template <size_t i, typename keyT, typename valueT>
  inline auto send(const keyT &key, valueT &&value) {
    return ttg::device::send(i, key, std::forward<valueT>(value));
  }


  template <typename valueT, ttg::Runtime Runtime = ttg::ttg_runtime>
  inline detail::send_t sendv(std::size_t i, valueT &&value) {
    auto *terminal_ptr = ttg::detail::get_out_terminal<void, valueT>(i, "ttg::device::send(i, key, value)");
    ttg::detail::value_copy_handler<Runtime> copy_handler;
    return detail::send_t{detail::sendv_coro(copy_handler(std::forward<valueT>(value)), *terminal_ptr, copy_handler)};
  }

  template <typename Key, ttg::Runtime Runtime = ttg::ttg_runtime>
  inline detail::send_t sendk(std::size_t i, const Key& key) {
    auto *terminal_ptr = ttg::detail::get_out_terminal<Key, void>(i, "ttg::device::send(i, key, value)");
    return detail::send_t{detail::sendk_coro(key, *terminal_ptr)};
  }

  template <ttg::Runtime Runtime = ttg::ttg_runtime>
  inline detail::send_t send(std::size_t i) {
    auto *terminal_ptr = ttg::detail::get_out_terminal<void, void>(i, "ttg::device::send(i, key, value)");
    return detail::send_t{detail::send_coro(*terminal_ptr)};
  }


  template <std::size_t i, typename valueT, ttg::Runtime Runtime = ttg::ttg_runtime>
  inline detail::send_t sendv(valueT &&value) {
    return sendv(i, std::forward<valueT>(value));
  }

  template <size_t i, typename Key, ttg::Runtime Runtime = ttg::ttg_runtime>
  inline detail::send_t sendk(const Key& key) {
    return sendk(i, key);
  }

  template <size_t i, ttg::Runtime Runtime = ttg::ttg_runtime>
  inline detail::send_t sendk() {
    return send(i);
  }

  namespace detail {

    template<typename T, typename Enabler = void>
    struct broadcast_keylist_trait {
      using key_type = T;
    };

    /* overload for iterable types that extracts the type of the first element */
    template<typename T>
    struct broadcast_keylist_trait<T, std::enable_if_t<ttg::meta::is_iterable_v<T>>> {
      using key_type = decltype(*std::begin(std::declval<T>()));
    };

    template <size_t KeyId, size_t I, size_t... Is, typename... RangesT, typename valueT,
              typename... out_keysT, typename... out_valuesT>
    inline void prepare_broadcast(const std::tuple<RangesT...> &keylists, valueT &&value,
                                  std::tuple<ttg::Out<out_keysT, out_valuesT>...> &t) {
      std::get<I>(t).prepare_send(std::get<KeyId>(keylists), std::forward<valueT>(value));
      if constexpr (sizeof...(Is) > 0) {
        prepare_broadcast<KeyId+1, Is...>(keylists, std::forward<valueT>(value), t);
      }
    }

    template <size_t KeyId, size_t I, size_t... Is, typename... RangesT, typename valueT>
    inline void prepare_broadcast(const std::tuple<RangesT...> &keylists, valueT &&value) {
      using key_t = typename broadcast_keylist_trait<
                      std::tuple_element_t<KeyId, std::tuple<std::remove_reference_t<RangesT>...>>
                    >::key_type;
      auto *terminal_ptr = ttg::detail::get_out_terminal<key_t, valueT>(I, "ttg::device::broadcast(keylists, value)");
      terminal_ptr->prepare_send(std::get<KeyId>(keylists), value);
      if constexpr (sizeof...(Is) > 0) {
        prepare_broadcast<KeyId+1, Is...>(keylists, std::forward<valueT>(value));
      }
    }

    template <size_t KeyId, size_t I, size_t... Is, typename... RangesT, typename valueT,
              typename... out_keysT, typename... out_valuesT>
    inline void broadcast(const std::tuple<RangesT...> &keylists, valueT &&value,
                                  std::tuple<ttg::Out<out_keysT, out_valuesT>...> &t) {
      std::get<I>(t).broadcast(std::get<KeyId>(keylists), std::forward<valueT>(value));
      if constexpr (sizeof...(Is) > 0) {
        detail::broadcast<KeyId+1, Is...>(keylists, std::forward<valueT>(value), t);
      }
    }

    template <size_t KeyId, size_t I, size_t... Is, typename... RangesT, typename valueT>
    inline void broadcast(const std::tuple<RangesT...> &keylists, valueT &&value) {
      using key_t = typename broadcast_keylist_trait<
                      std::tuple_element_t<KeyId, std::tuple<std::remove_reference_t<RangesT>...>>
                    >::key_type;
      auto *terminal_ptr = ttg::detail::get_out_terminal<key_t, valueT>(I, "ttg::device::broadcast(keylists, value)");
      terminal_ptr->broadcast(std::get<KeyId>(keylists), value);
      if constexpr (sizeof...(Is) > 0) {
        ttg::device::detail::broadcast<KeyId+1, Is...>(keylists, std::forward<valueT>(value));
      }
    }

    /* overload with explicit terminals */
    template <size_t I, size_t... Is, typename RangesT, typename valueT,
              typename... out_keysT, typename... out_valuesT,
              ttg::Runtime Runtime = ttg::ttg_runtime>
    inline send_coro_state
    broadcast_coro(RangesT &&keylists, valueT &&value,
                    std::tuple<ttg::Out<out_keysT, out_valuesT>...> &t,
                    ttg::detail::value_copy_handler<Runtime>&& ch) {
      ttg::detail::value_copy_handler<Runtime> copy_handler = std::move(ch); // destroyed at the end of the coro
      RangesT kl = std::forward<RangesT>(keylists); // capture the keylist(s)
      if constexpr (ttg::meta::is_tuple_v<std::remove_cvref_t<RangesT>>) {
        // treat as tuple
        static_assert(sizeof...(Is)+1 == std::tuple_size_v<std::remove_cvref_t<RangesT>>,
                      "Size of keylist tuple must match the number of output terminals");
        prepare_broadcast<0, I, Is...>(kl, std::forward<valueT>(value), t);
        co_await ttg::Void{}; // we'll come back once the task is done
        ttg::device::detail::broadcast<0, I, Is...>(kl, std::forward<valueT>(value), t);
      } else {
        // create a tie to the captured keylist
        prepare_broadcast<0, I, Is...>(std::tie(kl), std::forward<valueT>(value), t);
        co_await ttg::Void{}; // we'll come back once the task is done
        ttg::device::detail::broadcast<0, I, Is...>(std::tie(kl), std::forward<valueT>(value), t);
      }
    }

    /* overload with implicit terminals */
    template <size_t I, size_t... Is, typename RangesT, typename valueT,
              ttg::Runtime Runtime = ttg::ttg_runtime>
    inline send_coro_state
    broadcast_coro(RangesT &&keylists, valueT &&value,
                    ttg::detail::value_copy_handler<Runtime>&& ch) {
      ttg::detail::value_copy_handler<Runtime> copy_handler = std::move(ch); // destroyed at the end of the coro
      RangesT kl = std::forward<RangesT>(keylists); // capture the keylist(s)
      if constexpr (ttg::meta::is_tuple_v<std::remove_cvref_t<RangesT>>) {
        // treat as tuple
        static_assert(sizeof...(Is)+1 == std::tuple_size_v<std::remove_cvref_t<RangesT>>,
                      "Size of keylist tuple must match the number of output terminals");
        prepare_broadcast<0, I, Is...>(kl, std::forward<valueT>(value));
        co_await ttg::Void{}; // we'll come back once the task is done
        ttg::device::detail::broadcast<0, I, Is...>(kl, std::forward<valueT>(value));
      } else {
        // create a tie to the captured keylist
        prepare_broadcast<0, I, Is...>(std::tie(kl), std::forward<valueT>(value));
        co_await ttg::Void{}; // we'll come back once the task is done
        ttg::device::detail::broadcast<0, I, Is...>(std::tie(kl), std::forward<valueT>(value));
      }
    }

    /**
     * broadcastk
     */

    template <size_t KeyId, size_t I, size_t... Is, typename... RangesT,
              typename... out_keysT, typename... out_valuesT>
    inline void broadcastk(const std::tuple<RangesT...> &keylists,
                           std::tuple<ttg::Out<out_keysT, out_valuesT>...> &t) {
      std::get<I>(t).broadcast(std::get<KeyId>(keylists));
      if constexpr (sizeof...(Is) > 0) {
        detail::broadcastk<KeyId+1, Is...>(keylists, t);
      }
    }

    template <size_t KeyId, size_t I, size_t... Is, typename... RangesT>
    inline void broadcastk(const std::tuple<RangesT...> &keylists) {
      using key_t = typename broadcast_keylist_trait<
                      std::tuple_element_t<KeyId, std::tuple<std::remove_reference_t<RangesT>...>>
                    >::key_type;
      auto *terminal_ptr = ttg::detail::get_out_terminal<key_t, void>(I, "ttg::device::broadcastk(keylists)");
      terminal_ptr->broadcast(std::get<KeyId>(keylists));
      if constexpr (sizeof...(Is) > 0) {
        ttg::device::detail::broadcastk<KeyId+1, Is...>(keylists);
      }
    }

    /* overload with explicit terminals */
    template <size_t I, size_t... Is, typename RangesT,
              typename... out_keysT, typename... out_valuesT,
              ttg::Runtime Runtime = ttg::ttg_runtime>
    inline send_coro_state
    broadcastk_coro(RangesT &&keylists,
                    std::tuple<ttg::Out<out_keysT, out_valuesT>...> &t) {
      RangesT kl = std::forward<RangesT>(keylists); // capture the keylist(s)
      if constexpr (ttg::meta::is_tuple_v<std::remove_cvref_t<RangesT>>) {
        // treat as tuple
        static_assert(sizeof...(Is)+1 == std::tuple_size_v<std::remove_cvref_t<RangesT>>,
                      "Size of keylist tuple must match the number of output terminals");
        co_await ttg::Void{}; // we'll come back once the task is done
        ttg::device::detail::broadcastk<0, I, Is...>(kl, t);
      } else {
        // create a tie to the captured keylist
        co_await ttg::Void{}; // we'll come back once the task is done
        ttg::device::detail::broadcastk<0, I, Is...>(std::tie(kl), t);
      }
    }

    /* overload with implicit terminals */
    template <size_t I, size_t... Is, typename RangesT,
              ttg::Runtime Runtime = ttg::ttg_runtime>
    inline send_coro_state
    broadcastk_coro(RangesT &&keylists) {
      RangesT kl = std::forward<RangesT>(keylists); // capture the keylist(s)
      if constexpr (ttg::meta::is_tuple_v<std::remove_cvref_t<RangesT>>) {
        // treat as tuple
        static_assert(sizeof...(Is)+1 == std::tuple_size_v<std::remove_cvref_t<RangesT>>,
                      "Size of keylist tuple must match the number of output terminals");
        co_await ttg::Void{}; // we'll come back once the task is done
        ttg::device::detail::broadcastk<0, I, Is...>(kl);
      } else {
        // create a tie to the captured keylist
        co_await ttg::Void{}; // we'll come back once the task is done
        ttg::device::detail::broadcastk<0, I, Is...>(std::tie(kl));
      }
    }
  }  // namespace detail

  /*
   * The keylist(s) are forwarded into the coroutine frame: rvalues are moved into the frame,
   * lvalues are captured by reference and must outlive the send. A tuple of keylists is used
   * to broadcast to multiple terminals, one keylist per terminal.
   */

  /* overload with explicit terminals */
  template <size_t I, size_t... Is, typename RangesT, typename valueT, typename... out_keysT, typename... out_valuesT,
            ttg::Runtime Runtime = ttg::ttg_runtime>
  [[nodiscard]]
  inline detail::send_t broadcast(RangesT &&keylist,
                                  valueT &&value,
                                  std::tuple<ttg::Out<out_keysT, out_valuesT>...> &t) {
    ttg::detail::value_copy_handler<Runtime> copy_handler;
    return detail::send_t{
            detail::broadcast_coro<I, Is...>(std::forward<RangesT>(keylist),
                                             copy_handler(std::forward<valueT>(value)),
                                             t, std::move(copy_handler))};
  }

  /* overload with implicit terminals */
  template <size_t I, size_t... Is, typename RangesT, typename valueT,
            ttg::Runtime Runtime = ttg::ttg_runtime>
  [[nodiscard]]
  inline detail::send_t broadcast(RangesT &&keylist, valueT &&value) {
    ttg::detail::value_copy_handler<Runtime> copy_handler;
    return detail::send_t{
            detail::broadcast_coro<I, Is...>(std::forward<RangesT>(keylist),
                                             copy_handler(std::forward<valueT>(value)),
                                             std::move(copy_handler))};
  }

  /* overload with explicit terminals */
  template <size_t I, size_t... Is, typename RangesT, typename... out_keysT, typename... out_valuesT>
  [[nodiscard]]
  inline detail::send_t broadcastk(RangesT &&keylist,
                                   std::tuple<ttg::Out<out_keysT, out_valuesT>...> &t) {
    return detail::send_t{detail::broadcastk_coro<I, Is...>(std::forward<RangesT>(keylist), t)};
  }

  /* overload with implicit terminals */
  template <size_t I, size_t... Is, typename RangesT>
  [[nodiscard]]
  inline detail::send_t broadcastk(RangesT &&keylist) {
    return detail::send_t{detail::broadcastk_coro<I, Is...>(std::forward<RangesT>(keylist))};
  }

  template<typename... Args, ttg::Runtime Runtime = ttg::ttg_runtime>
  [[nodiscard]]
  device::detail::send_list forward(Args&&... args) {
    device::detail::send_list sends;
    (sends.push_back(std::forward<Args>(args)), ...);
    return sends;
  }

  /*******************************************
   * Device task promise and coroutine handle
   *******************************************/

  namespace detail {
    // fwd-decl
    struct device_task_promise_type;
    // base type for ttg::device::Task
    using device_task_handle_type = ttg::coroutine_handle<device_task_promise_type>;
  } // namespace detail

  /// A device::Task is a coroutine (a callable that can be suspended and resumed).

  /// Since task execution in TTG is not preempable, tasks should not block.
  /// The purpose of suspending a task is to yield control back to the runtime until some events occur;
  /// in the meantime its executor (e.g., a user-space thread) can perform other work.
  /// Once the task function reaches a point where further progress is pending completion of one or more asynchronous
  /// actions the function needs to be suspended via a coroutine await (`co_await`).
  /// Resumption will be handled by the runtime.
  struct Task : public detail::device_task_handle_type {
    using base_type = detail::device_task_handle_type;

    /// these are members mandated by the promise_type concept
    ///@{

    using promise_type = detail::device_task_promise_type;

    ///@}

    Task(base_type base) : base_type(std::move(base)) {}

    base_type& handle() { return *this; }

    /// @return true if ready to resume
    inline bool ready() {
      return true;
    }

    /// @return true if task completed and can be destroyed
    inline bool completed();
  };

  namespace detail {

    /**
     * The state of a device task, shared by both implementations of device tasks:
     * the coroutine (part of device_task_promise_type, below) and the stackful fiber
     * (part of device_fiber, see ttg/device/fiber.h). Tracks the state of the task as it
     * moves from waiting for transfers to waiting for the submitted kernel to complete,
     * and holds the task's sends and batch arguments. The enter_* transitions implement
     * everything that happens when a task suspends at one of the device task's
     * suspension points (ttg::device::select, wait, wait_final, coop, suspend, and the
     * final send/forward), so that both implementations have identical semantics.
     */
    struct device_task_state {

      template<typename... Ts>
      void enter_select(detail::to_device_t<Ts...>& a) {
        check_first_select();
        auto arr = detail::extract_buffer_data(a, std::make_index_sequence<sizeof...(Ts)>{});
        [[maybe_unused]] bool need_transfer = !(TTG_IMPL_NS::register_device_memory(ttg::span(arr)));
        /* TODO: are we allowed to not suspend here and launch the kernel directly? */
        m_state = ttg::device::detail::TTG_DEVICE_CORO_WAIT_TRANSFER;
      }

      void enter_select(detail::to_device_t<Input>& a) {
        check_first_select();
        [[maybe_unused]] bool need_transfer = !(TTG_IMPL_NS::register_device_memory(a.input.span()));
        /* TODO: are we allowed to not suspend here and launch the kernel directly? */
        m_state = ttg::device::detail::TTG_DEVICE_CORO_WAIT_TRANSFER;
      }

      /* the matching post-resume step is wait_kernel_t::await_resume */
      template<typename... Ts>
      void enter_wait(detail::wait_kernel_t<Ts...>& a) {
        if constexpr (sizeof...(Ts) > 0) {
          TTG_IMPL_NS::mark_device_out(a.ties);
        }
        m_state = ttg::device::detail::TTG_DEVICE_CORO_WAIT_KERNEL;
      }

      template<typename... Ts>
      void enter_wait_final(detail::wait_final_t<Ts...>& a) {
        if constexpr (sizeof...(Ts) > 0) {
          TTG_IMPL_NS::mark_device_out(a.ties);
          /* the host copies become current once the transfers queued above complete,
           * which happens before the task is resumed; update the metadata now, while
           * the device still holds the task's data */
          TTG_IMPL_NS::post_device_out(a.ties);
        }
        m_state = ttg::device::detail::TTG_DEVICE_CORO_WAIT_FINAL;
      }

      void enter_sendout(device::detail::send_list&& v) {
        m_sends = std::move(v);
        m_state = ttg::device::detail::TTG_DEVICE_CORO_SENDOUT;
      }

      void enter_sendout(std::vector<device::detail::send_t>&& v) {
        m_sends.clear();
        for (auto& send : v) m_sends.push_back(send);
        v.clear();
        m_state = ttg::device::detail::TTG_DEVICE_CORO_SENDOUT;
      }

      void enter_sendout(device::detail::send_t&& v) {
        m_sends.clear();
        m_sends.push_back(std::forward<device::detail::send_t>(v));
        m_state = ttg::device::detail::TTG_DEVICE_CORO_SENDOUT;
      }

      /* @return the state to restore once the task is resumed */
      ttg_device_coro_state enter_suspend() {
        auto resume_state = m_state;
        m_state = ttg::device::detail::TTG_DEVICE_CORO_SUSPENDED;
        return resume_state;
      }

      /* called before suspending in ttg::device::coop(), which then calls set_batch_args */
      void check_coop() const {
        if (nullptr != m_batch_args_erased) {
          throw std::runtime_error("Repeated ttg::device::coop() calls are not allowed: "
                                   "a device task may join a batch only once.");
        }
      }

      /* invoked when suspending in ttg::device::coop(); not for direct use */
      void set_batch_args(void* erased_args_tuple, const void* type_tag) {
        m_batch_args_erased = erased_args_tuple;
        m_batch_args_type = type_tag;
        m_state = ttg::device::detail::TTG_DEVICE_CORO_WAIT_BATCH;
      }

      /* @return the tag identifying the coop<Key, Args...>() instantiation this task
       * called (see coop_type_tag), or nullptr if it never called coop() */
      const void* batch_args_type() const { return m_batch_args_type; }

      /* @return the (type-erased) tuple of references this task passed to
       * ttg::device::coop(), or nullptr if it never called coop(). Only
       * meaningful while this task is suspended at TTG_DEVICE_CORO_WAIT_BATCH
       * or later. Used by TTG_IMPL_NS::make_batch_view to read back the
       * arguments of every task collected into a batch. */
      void* batch_args_erased() const { return m_batch_args_erased; }

      bool complete() const {
        return m_state == ttg::device::detail::TTG_DEVICE_CORO_COMPLETE;
      }

      /* execute all pending send and broadcast operations */
      void do_sends() {
        m_sends.run();
      }

      ttg_device_coro_state state() const {
        return m_state;
      }

      void set_state(ttg_device_coro_state state) {
        m_state = state;
      }

    protected:
      /* The backend stages exactly the buffers passed to the first select();
       * buffers passed to any later select() would silently never be made
       * available on the device, so reject it outright. */
      void check_first_select() {
        if (m_selected) {
          throw std::runtime_error("Repeated ttg::device::select() calls are not allowed: "
                                   "a device task may select its buffers only once.");
        }
        m_selected = true;
      }

      device::detail::send_list m_sends;
      ttg_device_coro_state m_state = ttg::device::detail::TTG_DEVICE_CORO_STATE_NONE;
      void* m_batch_args_erased = nullptr;
      const void* m_batch_args_type = nullptr;
      bool m_selected = false;
    };

    /* The promise type of ttg::device::Task: the coroutine implementation of device
     * tasks. All state transitions are implemented by device_task_state. */
    struct device_task_promise_type : public ttg::detail::pooled_coro_frame, public device_task_state {

      /* do not suspend the coroutine on first invocation, we want to run
      * the coroutine immediately and suspend when we get the device transfers.
      */
      ttg::suspend_never initial_suspend() {
        m_state = ttg::device::detail::TTG_DEVICE_CORO_INIT;
        return {};
      }

      /* suspend the coroutine at the end of the execution
      * so we can access the promise.
      * TODO: necessary? maybe we can save one suspend here
      */
      ttg::suspend_always final_suspend() noexcept {
        m_state = ttg::device::detail::TTG_DEVICE_CORO_COMPLETE;
        return {};
      }

      template<typename... Ts>
      ttg::suspend_always await_transform(detail::to_device_t<Ts...>&& a) {
        enter_select(a);
        return {};
      }

      template<typename... Ts>
      auto await_transform(detail::wait_kernel_t<Ts...>&& a) {
        enter_wait(a);
        return a;
      }

      template<typename... Ts>
      auto await_transform(detail::wait_final_t<Ts...>&& a) {
        enter_wait_final(a);
        return a;
      }

      ttg::suspend_always await_transform(device::detail::send_list&& v) {
        enter_sendout(std::move(v));
        return {};
      }

      ttg::suspend_always await_transform(std::vector<device::detail::send_t>&& v) {
        enter_sendout(std::move(v));
        return {};
      }

      ttg::suspend_always await_transform(device::detail::send_t&& v) {
        enter_sendout(std::forward<device::detail::send_t>(v));
        return {};
      }

      detail::suspend_awaiter await_transform(detail::suspend_t&&) {
        auto resume_state = enter_suspend();
        return detail::suspend_awaiter{m_state, resume_state};
      }

      template <typename Key, typename... Args>
      auto await_transform(detail::coop_t<Key, Args...>&& a) {
        check_coop();
        return detail::coop_awaiter<Key, Args...>{a.args};
      }

      void return_void() {
        m_state = ttg::device::detail::TTG_DEVICE_CORO_COMPLETE;
      }

      ttg::device::Task get_return_object() { return {detail::device_task_handle_type::from_promise(*this)}; }

      void unhandled_exception() {
        try {
          throw;
        } catch (const std::exception& e) {
          std::cerr << "Task coroutine caught an unhandled exception: " << e.what() << std::endl;
        } catch (...) {
          std::cerr << "Task coroutine caught an unhandled exception!" << std::endl;
        }
        throw; // fwd
      }
    };

  } // namespace detail

  bool Task::completed() { return base_type::promise().state() == ttg::device::detail::TTG_DEVICE_CORO_COMPLETE; }

  struct device_wait_kernel
  { };


  /* NOTE: below is preliminary for reductions on the device, which is not available yet */
#if 0
  /**************************
   * Device reduction coros *
   **************************/

  struct device_reducer_promise_type;

  using device_reducer_handle_type = ttg::coroutine_handle<device_reducer_promise_type>;

  /// task that can be resumed after some events occur
  struct device_reducer : public device_reducer_handle_type {
    using base_type = device_reducer_handle_type;

    /// these are members mandated by the promise_type concept
    ///@{

    using promise_type = device_reducer_promise_type;

    ///@}

    device_reducer(base_type base) : base_type(std::move(base)) {}

    base_type& handle() { return *this; }

    /// @return true if ready to resume
    inline bool ready() {
      return true;
    }

    /// @return true if task completed and can be destroyed
    inline bool completed();
  };


  /* The promise type that stores the views provided by the
  * application task coroutine on the first co_yield. It subsequently
  * tracks the state of the task when it moves from waiting for transfers
  * to waiting for the submitted kernel to complete. */
  struct device_reducer_promise_type : public ttg::detail::pooled_coro_frame {

    /* do not suspend the coroutine on first invocation, we want to run
    * the coroutine immediately and suspend when we get the device transfers.
    */
    ttg::suspend_never initial_suspend() {
      m_state = ttg::device::detail::TTG_DEVICE_CORO_INIT;
      return {};
    }

    /* suspend the coroutine at the end of the execution
    * so we can access the promise.
    * TODO: necessary? maybe we can save one suspend here
    */
    ttg::suspend_always final_suspend() noexcept {
      m_state = ttg::device::detail::TTG_DEVICE_CORO_COMPLETE;
      return {};
    }

    template<typename... Ts>
    ttg::suspend_always await_transform(detail::to_device_t<Ts...>&& a) {
      bool need_transfer = !(TTG_IMPL_NS::register_device_memory(a.ties));
      /* TODO: are we allowed to not suspend here and launch the kernel directly? */
      m_state = ttg::device::detail::TTG_DEVICE_CORO_WAIT_TRANSFER;
      return {};
    }

    void return_void() {
      m_state = ttg::device::detail::TTG_DEVICE_CORO_COMPLETE;
    }

    bool complete() const {
      return m_state == ttg::device::detail::TTG_DEVICE_CORO_COMPLETE;
    }

    device_reducer get_return_object() { return device_reducer{device_reducer_handle_type::from_promise(*this)}; }

    void unhandled_exception() { }

    auto state() {
      return m_state;
    }


  private:
    ttg::device::detail::ttg_device_coro_state m_state = ttg::device::detail::TTG_DEVICE_CORO_STATE_NONE;

  };

  bool device_reducer::completed() { return base_type::promise().state() == ttg::device::detail::TTG_DEVICE_CORO_COMPLETE; }
#endif // 0

}  // namespace ttg::device

#endif // TTG_HAVE_COROUTINE

#endif // TTG_DEVICE_TASK_H

/* device tasks as fibers: ttg::device::await (outside the include guard, see fiber.h) */
#include "ttg/device/fiber.h"
