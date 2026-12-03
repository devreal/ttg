// SPDX-License-Identifier: BSD-3-Clause
// clang-format off
#ifndef PARSEC_TTG_H_INCLUDED
#define PARSEC_TTG_H_INCLUDED

/* set up env if this header was included directly */
#if !defined(TTG_IMPL_NAME)
#define TTG_USE_PARSEC 1
#endif  // !defined(TTG_IMPL_NAME)

/* Whether to defer a potential writer if there are readers.
 * This may avoid extra copies in exchange for concurrency.
 * This may cause deadlocks, so use with caution. */
#define TTG_PARSEC_DEFER_WRITER false

/* ttg_parsec::detail::defer_to_stream_completion is available */
#define TTG_HAVE_STREAM_COMPLETION_CALLBACKS 1

#include "ttg/config.h"

#include "ttg/impl_selector.h"

/* include ttg header to make symbols available in case this header is included directly */
#include "../../ttg.h"

#include "ttg/base/keymap.h"
#include "ttg/base/tt.h"
#include "ttg/base/world.h"
#include "ttg/constraint.h"
#include "ttg/edge.h"
#include "ttg/execution.h"
#include "ttg/func.h"
#include "ttg/runtimes.h"
#include "ttg/terminal.h"
#include "ttg/tt.h"
#include "ttg/util/env.h"
#include "ttg/util/hash.h"
#include "ttg/util/meta.h"
#include "ttg/util/meta/callable.h"
#include "ttg/util/print.h"
#include "ttg/util/scope_exit.h"
#include "ttg/util/trace.h"
#include "ttg/util/typelist.h"

#include "ttg/serialization/data_descriptor.h"

#include "ttg/parsec/fwd.h"
#include "ttg/aggregator.h"

#include "ttg/parsec/buffer.h"
#include "ttg/parsec/devicescratch.h"
#include "ttg/parsec/thread_local.h"
#include "ttg/parsec/devicefunc.h"
#include "ttg/parsec/ttvalue.h"
#include "ttg/device/task.h"
#include "ttg/parsec/parsec_data.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <experimental/type_traits>
#include <functional>
#include <future>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

// needed for MPIX_CUDA_AWARE_SUPPORT
#if defined(TTG_HAVE_MPI)
#include <mpi.h>
#if defined(TTG_HAVE_MPIEXT)
#include <mpi-ext.h>
#endif // TTG_HAVE_MPIEXT
#endif // TTG_HAVE_MPI


#include <parsec.h>
#include <parsec/class/parsec_hash_table.h>
#include <parsec/data_internal.h>
#include <parsec/execution_stream.h>
#include <parsec/interfaces/interface.h>
#include <parsec/mca/device/device.h>
#include <parsec/parsec_comm_engine.h>
#include <parsec/parsec_internal.h>
#include <parsec/scheduling.h>
#include <parsec/remote_dep.h>

#if defined(PARSEC_GPU_TASK_HAS_RESCHEDULE_HOOK)
/* ttg::device::wait_final resumes device tasks on a worker thread */
#define TTG_PARSEC_HAVE_WAIT_FINAL 1
#endif
#include <parsec/utils/mca_param.h>

#ifdef PARSEC_HAVE_DEV_CUDA_SUPPORT
#include <parsec/mca/device/cuda/device_cuda.h>
#endif // PARSEC_HAVE_DEV_CUDA_SUPPORT
#ifdef PARSEC_HAVE_DEV_HIP_SUPPORT
#include <parsec/mca/device/hip/device_hip.h>
#endif // PARSEC_HAVE_DEV_HIP_SUPPORT
#ifdef PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT
#include <parsec/mca/device/level_zero/device_level_zero.h>
#endif //PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT

#include <parsec/mca/device/device_gpu.h>
#include "ttg/parsec/stream_scratch.h"

#if defined(TTG_HAVE_PARSEC_DEV_BATCH)
/* OR'd into a device incarnation's type to mark it as eligible for
 * parsec_gpu_task_collect_batch(). PaRSEC forms task rings for any chore
 * with this bit set, independent of whether a matcher was ever installed
 * (parsec_gpu_task_selected_chore_allows_batch only inspects this static
 * bit) -- so it is NOT set at incarnation-registration time; TT::set_batch_matcher
 * ORs it in only for TTs that actually opt into batching (see below). */
#define TTG_PARSEC_BATCH_CHORE_BIT PARSEC_DEV_CHORE_ALLOW_BATCH
#else
#define TTG_PARSEC_BATCH_CHORE_BIT 0u
#endif  // defined(TTG_HAVE_PARSEC_DEV_BATCH)

#if defined(PARSEC_PROF_TRACE)
#include <parsec/profiling.h>
#undef PARSEC_TTG_PROFILE_BACKEND
#if defined(PARSEC_PROF_GRAPHER)
#include <parsec/parsec_prof_grapher.h>
#endif
#endif
#include <cstdlib>
#include <cstring>
#include <optional>

#if defined(TTG_PARSEC_DEBUG_TRACK_DATA_COPIES)
#include <unordered_set>
#endif

#include "ttg/parsec/ttg_data_copy.h"
#include "ttg/parsec/thread_local.h"
#include "ttg/parsec/ptr.h"
#include "ttg/parsec/task.h"
#include "ttg/parsec/parsec-ext.h"

#include "ttg/device/device.h"

#undef TTG_PARSEC_DEBUG_TRACK_DATA_COPIES

/* PaRSEC function declarations */
extern "C" {
void parsec_taskpool_termination_detected(parsec_taskpool_t *tp);
int parsec_add_fetch_runtime_task(parsec_taskpool_t *tp, int tasks);
}

namespace ttg_parsec {
  typedef void (*static_set_arg_fct_type)(void *, size_t, ttg::TTBase *);
  typedef std::pair<static_set_arg_fct_type, ttg::TTBase *> static_set_arg_fct_call_t;
  inline std::map<uint64_t, static_set_arg_fct_call_t> static_id_to_op_map;
  inline std::mutex static_map_mutex;
  typedef std::tuple<int, std::unique_ptr<std::byte[]>, size_t> static_set_arg_fct_arg_t;
  inline std::multimap<uint64_t, static_set_arg_fct_arg_t> delayed_unpack_actions;

  struct msg_header_t {
    typedef enum fn_id : std::int8_t {
      MSG_INVALID = -1,
      MSG_SET_ARG = 0,
      MSG_SET_ARGSTREAM_SIZE = 1,
      MSG_FINALIZE_ARGSTREAM_SIZE = 2,
      MSG_GET_FROM_PULL = 3,
      MSG_FETCH_LARGE = 4 /* a message too large for an active message, to be pulled with RMA */ } fn_id_t;
    uint32_t taskpool_id = std::numeric_limits<uint32_t>::max();
    uint64_t op_id = std::numeric_limits<uint64_t>::max();
    std::size_t key_offset = 0;
    fn_id_t fn_id = MSG_INVALID;
    std::int8_t num_iovecs = 0;
    bool inline_data = false;
    int32_t param_id = -1;
    int num_keys = 0;
    int sender = -1;

    msg_header_t() = default;

    msg_header_t(fn_id_t fid, uint32_t tid, uint64_t oid, int32_t pid, int sender, int nk)
    : fn_id(fid)
    , taskpool_id(tid)
    , op_id(oid)
    , param_id(pid)
    , num_keys(nk)
    , sender(sender)
    { }
  };

  static void unregister_parsec_tags(void *_);

  namespace detail {

    constexpr const int PARSEC_TTG_MAX_AM_SIZE = 1 * 1024*1024;

    struct msg_t {
      msg_header_t tt_id;
      static constexpr std::size_t max_payload_size = PARSEC_TTG_MAX_AM_SIZE - sizeof(msg_header_t);
      unsigned char bytes[max_payload_size];

      msg_t() = default;
      msg_t(uint64_t tt_id,
            uint32_t taskpool_id,
            msg_header_t::fn_id_t fn_id,
            int32_t param_id,
            int sender,
            int num_keys = 1)
      : tt_id(fn_id, taskpool_id, tt_id, param_id, sender, num_keys)
      {}
    };

    inline std::size_t max_inline_size = msg_t::max_payload_size;

    /* A message whose payload may exceed msg_t::max_payload_size: the storage extends beyond
     * msg_t (bytes is its trailing array) to the requested capacity. */
    struct msg_deleter {
      void operator()(msg_t *m) const {
        m->~msg_t();
        ::operator delete(static_cast<void *>(m));
      }
    };
    using msg_ptr_t = std::unique_ptr<msg_t, msg_deleter>;

    template <typename... Args>
    msg_ptr_t make_msg(std::size_t payload_capacity, Args &&...args) {
      const std::size_t size = std::max(sizeof(msg_t), sizeof(msg_header_t) + payload_capacity);
      void *mem = ::operator new(size);
      return msg_ptr_t(new (mem) msg_t(std::forward<Args>(args)...));
    }

    /* upper bound of the bytes packed for the registration of one iovec: size, handle, callback */
    constexpr const std::size_t iovec_header_bound = sizeof(int32_t) + 1024 + sizeof(std::intptr_t);

    static int get_remote_complete_cb(parsec_comm_engine_t *ce, parsec_ce_tag_t tag, void *msg, size_t msg_size,
                                      int src, void *cb_data);

    /* Send a message of `size` bytes (header included). One too large for an active message is
     * copied into a registered buffer and only its description (MSG_FETCH_LARGE) is sent: the
     * receiver pulls the message and processes it as if it had arrived as an active message,
     * and the buffer is released once the receiver signals completion of the transfer. */
    inline void send_msg(int tag, int owner, msg_t *msg, std::size_t size) {
      if (size <= static_cast<std::size_t>(PARSEC_TTG_MAX_AM_SIZE)) {
        parsec_ce.send_am(&parsec_ce, tag, owner, static_cast<void *>(msg), size);
        return;
      }
      std::shared_ptr<std::byte[]> buf(new std::byte[size]);
      std::memcpy(buf.get(), msg, size);
      parsec_ce_mem_reg_handle_t lreg;
      size_t lreg_size;
      parsec_ce.mem_register(buf.get(), PARSEC_MEM_TYPE_NONCONTIGUOUS, size, parsec_datatype_int8_t, size, &lreg,
                             &lreg_size);
      auto *fn = new std::function<void(void)>([buf, lreg]() mutable {
        parsec_ce.mem_unregister(&lreg);
        buf.reset();
      });
      auto env = make_msg(sizeof(uint64_t) + sizeof(int32_t) + lreg_size + sizeof(std::intptr_t));
      env->tt_id = msg->tt_id;
      env->tt_id.fn_id = msg_header_t::MSG_FETCH_LARGE;
      uint64_t pos = 0;
      uint64_t size64 = size;
      std::memcpy(env->bytes + pos, &size64, sizeof(size64));
      pos += sizeof(size64);
      int32_t lreg_size_i = lreg_size;
      std::memcpy(env->bytes + pos, &lreg_size_i, sizeof(lreg_size_i));
      pos += sizeof(lreg_size_i);
      std::memcpy(env->bytes + pos, lreg, lreg_size);
      pos += lreg_size;
      std::intptr_t fn_ptr{reinterpret_cast<std::intptr_t>(fn)};
      std::memcpy(env->bytes + pos, &fn_ptr, sizeof(fn_ptr));
      pos += sizeof(fn_ptr);
      parsec_ce.send_am(&parsec_ce, tag, owner, static_cast<void *>(env.get()), sizeof(msg_header_t) + pos);
    }

    static int static_unpack_msg(parsec_comm_engine_t *ce, uint64_t tag, void *data, long unsigned int size,
                                 int src_rank, void *obj) {
      static_set_arg_fct_type static_set_arg_fct;
      parsec_taskpool_t *tp = NULL;
      msg_header_t *msg = static_cast<msg_header_t *>(data);
      uint64_t op_id = msg->op_id;
      tp = parsec_taskpool_lookup(msg->taskpool_id);
      assert(NULL != tp);
      static_map_mutex.lock();
      if (PARSEC_TERM_TP_NOT_READY != tp->tdm.module->taskpool_state(tp)) {
        try {
          auto op_pair = static_id_to_op_map.at(op_id);
          static_map_mutex.unlock();
          tp->tdm.module->incoming_message_start(tp, src_rank, NULL, NULL, 0, NULL);
          static_set_arg_fct = op_pair.first;
          static_set_arg_fct(data, size, op_pair.second);
          tp->tdm.module->incoming_message_end(tp, NULL);
          return 0;
        } catch (const std::out_of_range &e)
        { /* fall-through */ }
      }
      auto data_cpy = std::make_unique_for_overwrite<std::byte[]>(size);
      memcpy(data_cpy.get(), data, size);
      ttg::trace("ttg_parsec(", ttg_default_execution_context().rank(), ") Delaying delivery of message (", src_rank,
                 ", ", op_id, ", ", data_cpy, ", ", size, ")");
      delayed_unpack_actions.insert(std::make_pair(op_id, std::make_tuple(src_rank, std::move(data_cpy), size)));
      static_map_mutex.unlock();
      return 1;
    }

    static int get_remote_complete_cb(parsec_comm_engine_t *ce, parsec_ce_tag_t tag, void *msg, size_t msg_size,
                                      int src, void *cb_data);

    inline bool &initialized_mpi() {
      static bool im = false;
      return im;
    }

    inline bool all_devices_peer_access;

  }  // namespace detail

  class WorldImpl : public ttg::base::WorldImplBase {
    ttg::Edge<> m_ctl_edge;
    bool _dag_profiling;
    bool _task_profiling;
    std::array<bool, static_cast<std::size_t>(ttg::ExecutionSpace::Invalid)>
               mpi_space_support = {true, false, false};

    int query_comm_size() {
      int comm_size;
      MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
      return comm_size;
    }

    int query_comm_rank() {
      int comm_rank;
      MPI_Comm_rank(MPI_COMM_WORLD, &comm_rank);
      return comm_rank;
    }

    static void ttg_parsec_ce_up(parsec_comm_engine_t *comm_engine, void *user_data)
    {
      parsec_ce.tag_register(WorldImpl::parsec_ttg_tag(), &detail::static_unpack_msg, user_data, detail::PARSEC_TTG_MAX_AM_SIZE);
      parsec_ce.tag_register(WorldImpl::parsec_ttg_rma_tag(), &detail::get_remote_complete_cb, user_data, 128);
    }

    static void ttg_parsec_ce_down(parsec_comm_engine_t *comm_engine, void *user_data)
    {
      parsec_ce.tag_unregister(WorldImpl::parsec_ttg_tag());
      parsec_ce.tag_unregister(WorldImpl::parsec_ttg_rma_tag());
    }

   public:
#if defined(PARSEC_PROF_TRACE) && defined(PARSEC_TTG_PROFILE_BACKEND)
    int parsec_ttg_profile_backend_set_arg_start, parsec_ttg_profile_backend_set_arg_end;
    int parsec_ttg_profile_backend_bcast_arg_start, parsec_ttg_profile_backend_bcast_arg_end;
    int parsec_ttg_profile_backend_allocate_datacopy, parsec_ttg_profile_backend_free_datacopy;
#endif

    WorldImpl(int *argc, char **argv[], int ncores, parsec_context_t *c = nullptr)
        : WorldImplBase(query_comm_size(), query_comm_rank())
        , ctx(c)
        , own_ctx(c == nullptr)
#if defined(PARSEC_PROF_TRACE)
        , profiling_array(nullptr)
        , profiling_array_size(0)
#endif
       , _dag_profiling(false)
       , _task_profiling(false)
    {
      ttg::detail::register_world(*this);
      if (own_ctx) ctx = parsec_init(ncores, argc, argv);

      /* query MPI device support */
      if (ttg::detail::force_device_comm()
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
          || MPIX_Query_cuda_support()
#endif // MPIX_CUDA_AWARE_SUPPORT
         ) {
        mpi_space_support[static_cast<std::size_t>(ttg::ExecutionSpace::CUDA)] = true;
      }

      if (ttg::detail::force_device_comm()
#if defined(MPIX_HIP_AWARE_SUPPORT) && MPIX_HIP_AWARE_SUPPORT
          || MPIX_Query_hip_support()
#endif // MPIX_HIP_AWARE_SUPPORT
         ) {
        mpi_space_support[static_cast<std::size_t>(ttg::ExecutionSpace::HIP)] = true;
      }

#if defined(PARSEC_PROF_TRACE)
      if(parsec_profile_enabled) {
        profile_on();
#if defined(PARSEC_TTG_PROFILE_BACKEND)
        parsec_profiling_add_dictionary_keyword("PARSEC_TTG_SET_ARG_IMPL", "fill:000000", 0, NULL,
                                                (int*)&parsec_ttg_profile_backend_set_arg_start,
                                                (int*)&parsec_ttg_profile_backend_set_arg_end);
        parsec_profiling_add_dictionary_keyword("PARSEC_TTG_BCAST_ARG_IMPL", "fill:000000", 0, NULL,
                                                (int*)&parsec_ttg_profile_backend_bcast_arg_start,
                                                (int*)&parsec_ttg_profile_backend_bcast_arg_end);
        parsec_profiling_add_dictionary_keyword("PARSEC_TTG_DATACOPY", "fill:000000",
                                                sizeof(size_t), "size{int64_t}",
                                                (int*)&parsec_ttg_profile_backend_allocate_datacopy,
                                                (int*)&parsec_ttg_profile_backend_free_datacopy);
#endif
      }
#endif

#ifdef PARSEC_PROF_GRAPHER
      /* check if PaRSEC's dot tracing is enabled */
      int dot_param_idx;
      dot_param_idx = parsec_mca_param_find("profile", NULL, "dot");

      if (dot_param_idx != PARSEC_ERROR) {
        char *filename;
        parsec_mca_param_lookup_string(dot_param_idx, &filename);
        dag_on(filename);
      }
#endif // PARSEC_PROF_GRAPHER

      if( NULL != parsec_ce.tag_register) {
        parsec_ce.tag_register(WorldImpl::parsec_ttg_tag(), &detail::static_unpack_msg, this, detail::PARSEC_TTG_MAX_AM_SIZE);
        parsec_ce.tag_register(WorldImpl::parsec_ttg_rma_tag(), &detail::get_remote_complete_cb, this, 128);
      }

      create_tpool();
    }


    auto *context() { return ctx; }
    auto *execution_stream() { return parsec_my_execution_stream(); }
    auto *taskpool() { return tpool; }

    void create_tpool() {
      assert(nullptr == tpool);
      tpool = PARSEC_OBJ_NEW(parsec_taskpool_t);
      tpool->taskpool_id = std::numeric_limits<uint32_t>::max();
      tpool->update_nb_runtime_task = parsec_add_fetch_runtime_task;
      tpool->taskpool_type = PARSEC_TASKPOOL_TYPE_TTG;
      tpool->taskpool_name = strdup("TTG Taskpool");
      parsec_taskpool_reserve_id(tpool);

      tpool->devices_index_mask = 0;
      for(int i = 0; i < (int)parsec_nb_devices; i++) {
          parsec_device_module_t *device = parsec_mca_device_get(i);
          if( NULL == device ) continue;
          tpool->devices_index_mask |= (1 << device->device_index);
      }

#ifdef TTG_USE_USER_TERMDET
      parsec_termdet_open_module(tpool, "user_trigger");
#else   // TTG_USE_USER_TERMDET
      parsec_termdet_open_dyn_module(tpool);
#endif  // TTG_USE_USER_TERMDET
      tpool->tdm.module->monitor_taskpool(tpool, parsec_taskpool_termination_detected);
      // In TTG, we use the pending actions to denote that the
      // taskpool is not ready, i.e. some local tasks could still
      // be added by the main thread. It should then be initialized
      // to 0, execute will set it to 1 and mark the tpool as ready,
      // and the fence() will decrease it back to 0.
      tpool->tdm.module->taskpool_set_runtime_actions(tpool, 0);
      parsec_taskpool_enable(tpool, NULL, NULL, execution_stream(), size() > 1);

#if defined(PARSEC_PROF_TRACE)
      tpool->profiling_array = profiling_array;
#endif

      // Termination detection in PaRSEC requires to synchronize the
      // taskpool enabling, to avoid a race condition that would keep
      // termination detection-related messages in a waiting queue
      // forever
      MPI_Barrier(comm());

      parsec_taskpool_started = false;
    }

    /* Deleted copy ctor */
    WorldImpl(const WorldImpl &other) = delete;

    /* Deleted move ctor */
    WorldImpl(WorldImpl &&other) = delete;

    /* Deleted copy assignment */
    WorldImpl &operator=(const WorldImpl &other) = delete;

    /* Deleted move assignment */
    WorldImpl &operator=(WorldImpl &&other) = delete;

    ~WorldImpl() { destroy(); }

    static constexpr int parsec_ttg_tag() { return PARSEC_DSL_TTG_TAG; }
    static constexpr int parsec_ttg_rma_tag() { return PARSEC_DSL_TTG_RMA_TAG; }

    MPI_Comm comm() const { return MPI_COMM_WORLD; }

    virtual void execute() override {
      if (!parsec_taskpool_started) {
        parsec_enqueue(ctx, tpool);
        tpool->tdm.module->taskpool_addto_runtime_actions(tpool, 1);
        tpool->tdm.module->taskpool_ready(tpool);
        [[maybe_unused]] auto ret = parsec_context_start(ctx);
        // ignore ret since all of its nonzero values are OK (e.g. -1 due to ctx already being active)
        parsec_taskpool_started = true;
      }
    }

    void destroy_tpool() {
#if defined(PARSEC_PROF_TRACE)
      // We don't want to release the profiling array, as it should be persistent
      // between fences() to allow defining a TT/TTG before a fence() and schedule
      // it / complete it after a fence()
      tpool->profiling_array = nullptr;
#endif
      assert(NULL != tpool->tdm.monitor);
      tpool->tdm.module->unmonitor_taskpool(tpool);
      parsec_taskpool_free(tpool);
      tpool = nullptr;
    }

    virtual void destroy() override {
      if (is_valid()) {
        if (parsec_taskpool_started) {
          // We are locally ready (i.e. we won't add new tasks)
          tpool->tdm.module->taskpool_addto_runtime_actions(tpool, -1);
          ttg::trace("ttg_parsec(", this->rank(), "): final waiting for completion");
          if (!own_ctx) parsec_taskpool_wait(tpool);
        }
        // Another runtime sharing our context (e.g., MADNESS's PaRSEC backend) may have started it
        // even if our taskpool never was; the reference parsec_context_start took is only dropped by
        // parsec_context_wait, without which parsec_fini waits for workers that never return.
        if (own_ctx && (ctx->flags & PARSEC_CONTEXT_FLAG_CONTEXT_ACTIVE)) parsec_context_wait(ctx);
        release_ops();
        ttg::detail::deregister_world(*this);
        destroy_tpool();
        if (own_ctx) {
          unregister_parsec_tags(nullptr);
        } else {
          parsec_context_at_fini(unregister_parsec_tags, nullptr);
        }
#if defined(PARSEC_PROF_TRACE)
        if(nullptr != profiling_array) {
          free(profiling_array);
          profiling_array = nullptr;
          profiling_array_size = 0;
        }
#endif
        if (own_ctx) parsec_fini(&ctx);
        mark_invalid();
      }
    }

    ttg::Edge<> &ctl_edge() { return m_ctl_edge; }

    const ttg::Edge<> &ctl_edge() const { return m_ctl_edge; }

    void increment_created() { taskpool()->tdm.module->taskpool_addto_nb_tasks(taskpool(), 1); }
    /* counterpart to increment_created(), for tasks that were counted as created but, unlike normal tasks,
     * never go through the scheduler/execute/complete pipeline that would otherwise account for them
     * (e.g. the bookkeeping "parent" task of a chunked aggregator input, torn down manually) */
    void decrement_created() { taskpool()->tdm.module->taskpool_addto_nb_tasks(taskpool(), -1); }

    void increment_inflight_msg() { taskpool()->tdm.module->taskpool_addto_runtime_actions(taskpool(), 1); }
    void decrement_inflight_msg() { taskpool()->tdm.module->taskpool_addto_runtime_actions(taskpool(), -1); }

    bool dag_profiling() override { return _dag_profiling; }

    virtual void dag_on(const std::string &filename) override {
#if defined(PARSEC_PROF_GRAPHER)
      if(!_dag_profiling) {
        profile_on();
        size_t len = strlen(filename.c_str())+32;
        char ext_filename[len];
        snprintf(ext_filename, len, "%s-%d.dot", filename.c_str(), rank());
        parsec_prof_grapher_init(ctx, ext_filename);
        _dag_profiling = true;
      }
#else
      ttg::print("Error: requested to create '", filename, "' to create a DAG of tasks,\n"
                 "but PaRSEC does not support graphing options. Reconfigure with PARSEC_PROF_GRAPHER=ON\n");
#endif
    }

    virtual void dag_off() override {
#if defined(PARSEC_PROF_GRAPHER)
      if(_dag_profiling) {
        parsec_prof_grapher_fini();
        _dag_profiling = false;
      }
#endif
    }

    virtual void profile_off() override {
#if defined(PARSEC_PROF_TRACE)
      _task_profiling = false;
#endif
    }

    virtual void profile_on() override {
#if defined(PARSEC_PROF_TRACE)
      _task_profiling = true;
#endif
    }

    virtual bool profiling() override { return _task_profiling; }

    bool mpi_support(ttg::ExecutionSpace space) {
      return mpi_space_support[static_cast<std::size_t>(space)];
    }

    virtual void final_task() override {
#ifdef TTG_USE_USER_TERMDET
      if(parsec_taskpool_started) {
        taskpool()->tdm.module->taskpool_set_nb_tasks(taskpool(), 0);
        parsec_taskpool_started = false;
      }
#endif  // TTG_USE_USER_TERMDET
    }

    template <typename keyT, typename output_terminalsT, typename derivedT,
              typename input_valueTs = ttg::typelist<>, ttg::ExecutionSpace Space>
    void register_tt_profiling(const TT<keyT, output_terminalsT, derivedT, input_valueTs, Space> *t) {
#if defined(PARSEC_PROF_TRACE)
      std::stringstream ss;
      build_composite_name_rec(t->ttg_ptr(), ss);
      ss << t->get_name();
      register_new_profiling_event(ss.str().c_str(), t->get_instance_id());
#endif
    }

   protected:
#if defined(PARSEC_PROF_TRACE)
    void build_composite_name_rec(const ttg::TTBase *t, std::stringstream &ss) {
      if(nullptr == t)
        return;
      build_composite_name_rec(t->ttg_ptr(), ss);
      ss << t->get_name() << "::";
    }

    void register_new_profiling_event(const char *name, int position) {
      if(2*position >= profiling_array_size) {
        size_t new_profiling_array_size = 64 * ((2*position + 63)/64 + 1);
        profiling_array = (int*)realloc((void*)profiling_array,
                                         new_profiling_array_size * sizeof(int));
        memset((void*)&profiling_array[profiling_array_size], 0, sizeof(int)*(new_profiling_array_size - profiling_array_size));
        profiling_array_size = new_profiling_array_size;
        tpool->profiling_array = profiling_array;
      }

      assert(0 == tpool->profiling_array[2*position]);
      assert(0 == tpool->profiling_array[2*position+1]);
      // TODO PROFILING: 0 and NULL should be replaced with something that depends on the key human-readable serialization...
      // Typically, we would put something like 3*sizeof(int32_t), "m{int32_t};n{int32_t};k{int32_t}" to say
      // there are three fields, named m, n and k, stored in this order, and each of size int32_t
      parsec_profiling_add_dictionary_keyword(name, "fill:000000", 64, "key{char[64]}",
                                              (int*)&tpool->profiling_array[2*position],
                                              (int*)&tpool->profiling_array[2*position+1]);
    }
#endif

    virtual void fence_impl(void) override {
      int rank = this->rank();
      if (!parsec_taskpool_started) {
        ttg::trace("ttg_parsec::(", rank, "): parsec taskpool has not been started, fence is a simple MPI_Barrier");
        MPI_Barrier(comm());
        return;
      }
      ttg::trace("ttg_parsec::(", rank, "): parsec taskpool is ready for completion");
      // We are locally ready (i.e. we won't add new tasks)
      tpool->tdm.module->taskpool_addto_runtime_actions(tpool, -1);
      ttg::trace("ttg_parsec(", rank, "): waiting for completion");
      parsec_taskpool_wait(tpool);

      // We need the synchronization between the end of the context and the restart of the taskpool
      // until we use parsec_taskpool_wait and implement an epoch in the PaRSEC taskpool
      // see Issue #118 (TTG)
      MPI_Barrier(comm());

      destroy_tpool();
      create_tpool();
      execute();
    }

   private:
    parsec_context_t *ctx = nullptr;
    bool own_ctx = false;  //< whether I own the context
    parsec_taskpool_t *tpool = nullptr;
    bool parsec_taskpool_started = false;
#if defined(PARSEC_PROF_TRACE)
    int        *profiling_array;
    std::size_t profiling_array_size;
#endif
  };

  static void unregister_parsec_tags(void *_pidx)
  {
    if(NULL != parsec_ce.tag_unregister) {
      parsec_ce.tag_unregister(WorldImpl::parsec_ttg_tag());
      parsec_ce.tag_unregister(WorldImpl::parsec_ttg_rma_tag());
    }
  }

  namespace detail {

#ifdef TTG_HAVE_COROUTINE
    /* Uniform access to the device task of a task, whether its body runs as a coroutine
     * (ttg::device::Task) or as a fiber (see ttg/device/fiber.h). Both share the state
     * machine in ttg::device::detail::device_task_state. */

    /* @return true if the task's body is a device task (coroutine or fiber) */
    inline bool is_device_task(const parsec_ttg_task_base_t *task) {
      return task->coroutine_id == ttg::TaskCoroutineID::DeviceTask
#if defined(TTG_HAVE_DEVICE_FIBERS)
             || task->coroutine_id == ttg::TaskCoroutineID::DeviceFiber
#endif  // TTG_HAVE_DEVICE_FIBERS
          ;
    }

    /* @return the state of the task's (suspended) device task */
    inline ttg::device::detail::device_task_state &device_state_of(parsec_ttg_task_base_t *task) {
      assert(nullptr != task->suspended_task_address);
#if defined(TTG_HAVE_DEVICE_FIBERS)
      if (task->coroutine_id == ttg::TaskCoroutineID::DeviceFiber) {
        return ttg::device::detail::device_fiber::from_address(task->suspended_task_address)->state();
      }
#endif  // TTG_HAVE_DEVICE_FIBERS
      assert(task->coroutine_id == ttg::TaskCoroutineID::DeviceTask);
      return ttg::device::detail::device_task_handle_type::from_address(task->suspended_task_address).promise();
    }

    /* resume the task's suspended device task; the caller sets up the thread-local task context */
    inline void resume_device_task(parsec_ttg_task_base_t *task) {
      assert(nullptr != task->suspended_task_address);
#if defined(TTG_HAVE_DEVICE_FIBERS)
      if (task->coroutine_id == ttg::TaskCoroutineID::DeviceFiber) {
        ttg::device::detail::device_fiber::from_address(task->suspended_task_address)->resume();
        return;
      }
#endif  // TTG_HAVE_DEVICE_FIBERS
      assert(task->coroutine_id == ttg::TaskCoroutineID::DeviceTask);
      ttg::device::detail::device_task_handle_type::from_address(task->suspended_task_address).resume();
    }

    /* destroy the task's device task (coroutine frame or fiber); does not reset suspended_task_address */
    inline void destroy_device_task(parsec_ttg_task_base_t *task) {
      assert(nullptr != task->suspended_task_address);
#if defined(TTG_HAVE_DEVICE_FIBERS)
      if (task->coroutine_id == ttg::TaskCoroutineID::DeviceFiber) {
        ttg::device::detail::device_fiber::from_address(task->suspended_task_address)->destroy();
        return;
      }
#endif  // TTG_HAVE_DEVICE_FIBERS
      assert(task->coroutine_id == ttg::TaskCoroutineID::DeviceTask);
      ttg::device::detail::device_task_handle_type::from_address(task->suspended_task_address).destroy();
    }
#endif  // TTG_HAVE_COROUTINE

    const parsec_symbol_t parsec_taskclass_param0 = {
      .flags = PARSEC_SYMBOL_IS_STANDALONE|PARSEC_SYMBOL_IS_GLOBAL,
      .name = "HASH0",
      .context_index = 0,
      .min = nullptr,
      .max = nullptr,
      .expr_inc = nullptr,
      .cst_inc = 0 };
    const parsec_symbol_t parsec_taskclass_param1 = {
      .flags = PARSEC_SYMBOL_IS_STANDALONE|PARSEC_SYMBOL_IS_GLOBAL,
      .name = "HASH1",
      .context_index = 1,
      .min = nullptr,
      .max = nullptr,
      .expr_inc = nullptr,
      .cst_inc = 0 };
    const parsec_symbol_t parsec_taskclass_param2 = {
      .flags = PARSEC_SYMBOL_IS_STANDALONE|PARSEC_SYMBOL_IS_GLOBAL,
      .name = "KEY0",
      .context_index = 2,
      .min = nullptr,
      .max = nullptr,
      .expr_inc = nullptr,
      .cst_inc = 0 };
    const parsec_symbol_t parsec_taskclass_param3 = {
      .flags = PARSEC_SYMBOL_IS_STANDALONE|PARSEC_SYMBOL_IS_GLOBAL,
      .name = "KEY1",
      .context_index = 3,
      .min = nullptr,
      .max = nullptr,
      .expr_inc = nullptr,
      .cst_inc = 0 };

    inline ttg_data_copy_t *find_copy_in_task(parsec_ttg_task_base_t *task, const void *ptr) {
      ttg_data_copy_t *res = nullptr;
      if (task == nullptr || ptr == nullptr) {
        return res;
      }
      /* newest first: a send looks up the copy its value handler just appended */
      for (int i = task->data_count - 1; i >= 0; --i) {
        auto copy = static_cast<ttg_data_copy_t *>(task->copies[i]);
        if (NULL != copy && copy->get_ptr() == ptr) {
          res = copy;
          break;
        }
      }
      return res;
    }

    inline int find_index_of_copy_in_task(parsec_ttg_task_base_t *task, const void *ptr) {
      int i = -1;
      if (task == nullptr || ptr == nullptr) {
        return i;
      }
      for (i = 0; i < task->data_count; ++i) {
        auto copy = static_cast<ttg_data_copy_t *>(task->copies[i]);
        if (NULL != copy && copy->get_ptr() == ptr) {
          return i;
        }
      }
      return -1;
    }

    inline bool add_copy_to_task(ttg_data_copy_t *copy, parsec_ttg_task_base_t *task) {
      if (task == nullptr || copy == nullptr) {
        return false;
      }

      /* the copies array holds copies_capacity entries: MAX_PARAM_COUNT for device tasks,
       * the number of inputs plus one for host tasks */
      if (task->data_count >= task->copies_capacity) {
        throw std::logic_error("Too many data copies, check MAX_PARAM_COUNT!");
      }

      task->copies[task->data_count] = copy;
      task->data_count++;
      return true;
    }

    /**
     * Runs fn(arg) once the work the calling device task has submitted to its stream so far
     * completed: when the device scheduler re-enters the task (or its batch ring) after the
     * stream event fired, i.e., where a ttg::device::wait() completes, or, if the task does
     * not come back, when the event PaRSEC records after its last submission fired (see
     * stream_completion_stage); at the latest when the task is released. Lets code that submits device work on behalf
     * of a task (e.g., a batched launch) reclaim resources that work uses without recording and querying an
     * event of its own. Returns false, registering nothing, outside a device task or when
     * the task has max_release_callbacks registered already; the caller then has to track
     * completion itself.
     */
    inline bool defer_to_stream_completion(void (*fn)(void*), void* arg) {
      parsec_ttg_task_base_t *task = parsec_ttg_caller;
      if (task == nullptr || task->dev_ptr == nullptr) return false;
#ifdef TTG_HAVE_COROUTINE
      if (!is_device_task(task)) return false;
#endif // TTG_HAVE_COROUTINE
      /* The callbacks of every member of the task's batch ring run when the ring re-enters the
       * device scheduler (or from complete_stage if none does), so a batch leader submitting
       * more than max_release_callbacks launches can use the room of the other members. */
      auto try_register = [&](parsec_ttg_task_base_t *t) {
        if (t->num_release_callbacks >= parsec_ttg_task_base_t::max_release_callbacks) return false;
        t->release_callbacks[t->num_release_callbacks++] = {fn, arg};
        /* the callback waits for stream work: an event has to be recorded */
        ttg::device::detail::stream_used_ts = true;
        return true;
      };
      if (try_register(task)) return true;
      parsec_gpu_task_t *ring_head = task->dev_ptr->batch_ring_head;
      if (ring_head == nullptr) return false;
      parsec_gpu_task_t *cur = ring_head;
      do {
        auto *member = reinterpret_cast<parsec_ttg_task_base_t *>(cur->ec);
        if (member != task && member->dev_ptr != nullptr && try_register(member)) return true;
        cur = (parsec_gpu_task_t *)cur->list_item.list_next;
      } while (cur != ring_head);
      return false;
    }

    /* runs and clears the callbacks registered with defer_to_stream_completion */
    inline void run_stream_completion_callbacks(parsec_ttg_task_base_t *task) {
      for (int i = 0; i < task->num_release_callbacks; ++i) {
        task->release_callbacks[i].fn(task->release_callbacks[i].arg);
      }
      task->num_release_callbacks = 0;
    }

    inline void remove_data_copy(ttg_data_copy_t *copy, parsec_ttg_task_base_t *task) {
      int i;
      /* find and remove entry; copies are usually appended and removed, so start from back */
      for (i = task->data_count-1; i >= 0; --i) {
        if (copy == task->copies[i]) {
          break;
        }
      }
      if (i < 0) return;
      /* move all following elements one up */
      for (; i < task->data_count - 1; ++i) {
        task->copies[i] = task->copies[i + 1];
      }
      /* null last element */
      task->copies[i] = nullptr;
      task->data_count--;
    }

#if defined(TTG_PARSEC_DEBUG_TRACK_DATA_COPIES)
#warning "ttg::PaRSEC enables data copy tracking"
    static std::unordered_set<ttg_data_copy_t *> pending_copies;
    static std::mutex pending_copies_mutex;
#endif
#if defined(PARSEC_PROF_TRACE) && defined(PARSEC_TTG_PROFILE_BACKEND)
    static int64_t parsec_ttg_data_copy_uid = 0;
#endif

    template <typename Value>
    inline ttg_data_copy_t *create_new_datacopy(Value &&value) {
      using value_type = std::decay_t<Value>;
      ttg_data_copy_t *copy = nullptr;
      if constexpr (std::is_base_of_v<ttg::TTValue<value_type>, value_type> &&
                    std::is_constructible_v<value_type, decltype(value)>) {
        copy = new value_type(std::forward<Value>(value));
      } else if constexpr (std::is_constructible_v<ttg_data_value_copy_t<value_type>, decltype(value)>) {
        copy = new ttg_data_value_copy_t<value_type>(std::forward<Value>(value));
      } else {
        /* we have no way to create a new copy from this value */
        throw std::logic_error("Trying to copy-construct data that is not copy-constructible!");
      }
#if defined(PARSEC_PROF_TRACE) && defined(PARSEC_TTG_PROFILE_BACKEND)
      // Keep track of additional memory usage
      if(ttg::default_execution_context().impl().profiling()) {
        copy->size = sizeof(Value);
        copy->uid = parsec_atomic_fetch_inc_int64(&parsec_ttg_data_copy_uid);
        parsec_profiling_ts_trace_flags(ttg::default_execution_context().impl().parsec_ttg_profile_backend_allocate_datacopy,
                                        static_cast<uint64_t>(copy->uid),
                                        PROFILE_OBJECT_ID_NULL, &copy->size,
                                        PARSEC_PROFILING_EVENT_COUNTER|PARSEC_PROFILING_EVENT_HAS_INFO);
      }
#endif
#if defined(TTG_PARSEC_DEBUG_TRACK_DATA_COPIES)
      {
        const std::lock_guard<std::mutex> lock(pending_copies_mutex);
        auto rc = pending_copies.insert(copy);
        assert(std::get<1>(rc));
      }
#endif
      return copy;
    }

#if 0
    template <std::size_t... IS, typename Key = keyT>
    void invoke_pull_terminals(std::index_sequence<IS...>, const Key &key, detail::parsec_ttg_task_base_t *task) {
      int junk[] = {0, (invoke_pull_terminal<IS>(
                            std::get<IS>(input_terminals), key, task),
                        0)...};
      junk[0]++;
    }
#endif // 0

    template<typename T>
    inline void transfer_ownership_impl(T&& arg, int device) {
      if constexpr(!std::is_const_v<std::remove_reference_t<T>>) {
        detail::foreach_parsec_data(arg, [&](parsec_data_t *data){
          parsec_data_transfer_ownership_to_copy(data, device, PARSEC_FLOW_ACCESS_RW);
          /* make sure we increment the version since we will modify the data */
          data->device_copies[0]->version++;
        });
      }
    }

    template<typename TT, std::size_t... Is>
    inline void transfer_ownership(parsec_ttg_task_t<TT> *me, int device, std::index_sequence<Is...>) {
      /* transfer ownership of each data */
      int junk[] = {0,
                    (transfer_ownership_impl(
                        *reinterpret_cast<std::remove_reference_t<std::tuple_element_t<Is, typename TT::input_refs_tuple_type>> *>(
                          me->copies[Is]->get_ptr()), device), 0)...};
      junk[0]++;
    }

    template<typename TT>
    inline parsec_hook_return_t hook(struct parsec_execution_stream_s *es, parsec_task_t *parsec_task) {
      parsec_ttg_task_t<TT> *me = (parsec_ttg_task_t<TT> *)parsec_task;
      if constexpr(std::tuple_size_v<typename TT::input_values_tuple_type> > 0) {
        transfer_ownership<TT>(me, 0, std::make_index_sequence<std::tuple_size_v<typename TT::input_values_tuple_type>>{});
      }
      return me->template invoke_op<ttg::ExecutionSpace::Host>();
    }

    template<typename TT>
    inline parsec_hook_return_t hook_cuda(struct parsec_execution_stream_s *es, parsec_task_t *parsec_task) {
      if constexpr(TT::derived_has_cuda_op()) {
        parsec_ttg_task_t<TT> *me = (parsec_ttg_task_t<TT> *)parsec_task;
        return me->template invoke_op<ttg::ExecutionSpace::CUDA>();
      } else {
        std::cerr << "CUDA hook called without having a CUDA op!" << std::endl;
        return PARSEC_HOOK_RETURN_ERROR;
      }
    }

    template<typename TT>
    inline parsec_hook_return_t hook_hip(struct parsec_execution_stream_s *es, parsec_task_t *parsec_task) {
      if constexpr(TT::derived_has_hip_op()) {
        parsec_ttg_task_t<TT> *me = (parsec_ttg_task_t<TT> *)parsec_task;
        return me->template invoke_op<ttg::ExecutionSpace::HIP>();
      } else {
        std::cerr << "HIP hook called without having a HIP op!" << std::endl;
        return PARSEC_HOOK_RETURN_ERROR;
      }
    }

    template<typename TT>
    inline parsec_hook_return_t hook_level_zero(struct parsec_execution_stream_s *es, parsec_task_t *parsec_task) {
      if constexpr(TT::derived_has_level_zero_op()) {
        parsec_ttg_task_t<TT> *me = (parsec_ttg_task_t<TT> *)parsec_task;
        return me->template invoke_op<ttg::ExecutionSpace::L0>();
      } else {
        std::cerr << "L0 hook called without having a L0 op!" << std::endl;
        return PARSEC_HOOK_RETURN_ERROR;
      }
    }


    template<typename TT>
    inline parsec_hook_return_t prepare_input(struct parsec_execution_stream_s *es, parsec_task_t *parsec_task) {
      parsec_ttg_task_t<TT> *me = (parsec_ttg_task_t<TT> *)parsec_task;
      return me->invoke_prepare_input();
    }


    template <typename KeyT, typename ActivationCallbackT>
    class rma_delayed_activate {
      std::vector<KeyT> _keylist;
      std::atomic<int> _outstanding_transfers;
      ActivationCallbackT _cb;
      detail::ttg_data_copy_t *_copy;

     public:
      rma_delayed_activate(std::vector<KeyT> &&key, detail::ttg_data_copy_t *copy, int num_transfers, ActivationCallbackT cb)
          : _keylist(std::move(key)), _outstanding_transfers(num_transfers), _cb(cb), _copy(copy) {}

      bool complete_transfer(void) {
        assert(_outstanding_transfers > 0);
        int left = --_outstanding_transfers;
        if (0 == left) {
          _cb(std::move(_keylist), _copy);
          return true;
        }
        return false;
      }
    };

    template <typename ActivationT>
    static int get_complete_cb(parsec_comm_engine_t *comm_engine, parsec_ce_mem_reg_handle_t lreg, ptrdiff_t ldispl,
                               parsec_ce_mem_reg_handle_t rreg, ptrdiff_t rdispl, size_t size, int remote,
                               void *cb_data) {
      parsec_ce.mem_unregister(&lreg);
      ActivationT *activation = static_cast<ActivationT *>(cb_data);
      if (activation->complete_transfer()) {
        delete activation;
      }
      return PARSEC_SUCCESS;
    }

    static int get_remote_complete_cb(parsec_comm_engine_t *ce, parsec_ce_tag_t tag, void *msg, size_t msg_size,
                                      int src, void *cb_data) {
      std::intptr_t *fn_ptr = static_cast<std::intptr_t *>(msg);
      std::function<void(void)> *fn = reinterpret_cast<std::function<void(void)> *>(*fn_ptr);
      (*fn)();
      delete fn;
      return PARSEC_SUCCESS;
    }

    template <typename FuncT>
    static int invoke_get_remote_complete_cb(parsec_comm_engine_t *ce, parsec_ce_tag_t tag, void *msg, size_t msg_size,
                                             int src, void *cb_data) {
      std::intptr_t *iptr = static_cast<std::intptr_t *>(msg);
      FuncT *fn_ptr = reinterpret_cast<FuncT *>(*iptr);
      (*fn_ptr)();
      delete fn_ptr;
      return PARSEC_SUCCESS;
    }

    inline void release_data_copy(ttg_data_copy_t *copy) {
      if (copy->is_mutable() && nullptr == copy->get_next_task()) {
        /* current task mutated the data but there are no consumers so prepare
        * the copy to be freed below */
        copy->reset_readers();
      }

      int32_t readers = copy->num_readers();
      if (readers > 1) {
        /* potentially more than one reader, decrement atomically */
        readers = copy->decrement_readers();
      } else if (readers == 1) {
        /* make sure readers drop to zero */
        readers = copy->decrement_readers<false>();
      }
      /* if there was only one reader (the current task) or
       * a mutable copy and a successor, we release the copy */
      if (1 == readers || readers == copy->mutable_tag) {
        std::atomic_thread_fence(std::memory_order_acquire);
        if (nullptr != copy->get_next_task()) {
          /* Release the deferred task.
           * The copy was mutable and will be mutated by the released task,
           * so simply transfer ownership.
           */
          parsec_task_t *next_task = copy->get_next_task();
          copy->set_next_task(nullptr);
          parsec_ttg_task_base_t *deferred_op = (parsec_ttg_task_base_t *)next_task;
          copy->mark_mutable();
          deferred_op->release_task();
        } else if ((1 == copy->num_ref()) || (1 == copy->drop_ref())) {
          /* we are the last reference, delete the copy */
#if defined(TTG_PARSEC_DEBUG_TRACK_DATA_COPIES)
          {
            const std::lock_guard<std::mutex> lock(pending_copies_mutex);
            size_t rc = pending_copies.erase(copy);
            assert(1 == rc);
          }
#endif
#if defined(PARSEC_PROF_TRACE) && defined(PARSEC_TTG_PROFILE_BACKEND)
          // Keep track of additional memory usage
          if(ttg::default_execution_context().impl().profiling()) {
            parsec_profiling_ts_trace_flags(ttg::default_execution_context().impl().parsec_ttg_profile_backend_free_datacopy,
                                            static_cast<uint64_t>(copy->uid),
                                            PROFILE_OBJECT_ID_NULL, &copy->size,
                                            PARSEC_PROFILING_EVENT_COUNTER|PARSEC_PROFILING_EVENT_HAS_INFO);
          }
#endif
          delete copy;
        }
      }
    }

    template <typename Value>
    inline ttg_data_copy_t *register_data_copy(ttg_data_copy_t *copy_in, parsec_ttg_task_base_t *task, bool readonly) {
      ttg_data_copy_t *copy_res = copy_in;
      bool replace = false;
      int32_t readers = copy_in->num_readers();
      assert(readers != 0);

      if (readonly && !copy_in->is_mutable()) {
        /* simply increment the number of readers */
        readers = copy_in->increment_readers();
      }

      if (readers == copy_in->mutable_tag) {
        if (copy_res->get_next_task() != nullptr) {
          if (readonly) {
            parsec_ttg_task_base_t *next_task = reinterpret_cast<parsec_ttg_task_base_t *>(copy_res->get_next_task());
            if (next_task->defer_writer) {
              /* there is a writer but it signalled that it wants to wait for readers to complete */
              return copy_res;
            }
          }
        }
        /* someone is going to write into this copy -> we need to make a copy */
        copy_res = NULL;
        if (readonly) {
          /* we replace the copy in a deferred task if the copy will be mutated by
           * the deferred task and we are readonly.
           * That way, we can share the copy with other readonly tasks and release
           * the deferred task. */
          replace = true;
        }
      } else if (!readonly) {
        /* this task will mutate the data
         * check whether there are other readers already and potentially
         * defer the release of this task to give following readers a
         * chance to make a copy of the data before this task mutates it
         *
         * Try to replace the readers with a negative value that indicates
         * the value is mutable. If that fails we know that there are other
         * readers or writers already.
         *
         * NOTE: this check is not atomic: either there is a single reader
         *       (current task) or there are others, in which we case won't
         *       touch it.
         */
        /* try hard to defer writers if we cannot make copies
         * if deferral fails we have to bail out */
        bool defer_writer = (!std::is_copy_constructible_v<std::decay_t<Value>>) ||
                            ((nullptr != task) && task->defer_writer);

        if (1 == copy_in->num_readers() && !defer_writer) {
          /**
           * no other readers, mark copy as mutable and defer the release
           * of the task
           */
          assert(nullptr == copy_in->get_next_task());
          copy_in->set_next_task(&task->parsec_task);
          std::atomic_thread_fence(std::memory_order_release);
          copy_in->mark_mutable();
        } else {
          if (defer_writer && nullptr == copy_in->get_next_task()) {
            /* we're the first writer and want to wait for all readers to complete */
            copy_res->set_next_task(&task->parsec_task);
            task->defer_writer = true;
          } else {
            /* there are writers and/or waiting already of this copy already, make a copy that we can mutate */
            copy_res = NULL;
          }
        }
      }

      if (NULL == copy_res) {
        // can only make a copy if Value is copy-constructible ... so this codepath should never be hit
        if constexpr (std::is_copy_constructible_v<std::decay_t<Value>>) {
          ttg_data_copy_t *new_copy = detail::create_new_datacopy(*static_cast<Value *>(copy_in->get_ptr()));
          if (replace && nullptr != copy_in->get_next_task()) {
            /* replace the task that was deferred */
            parsec_ttg_task_base_t *deferred_op = (parsec_ttg_task_base_t *)copy_in->get_next_task();
            new_copy->mark_mutable();
            /* replace the copy in the deferred task */
            for (int i = 0; i < deferred_op->data_count; ++i) {
              if (deferred_op->copies[i] == copy_in) {
                deferred_op->copies[i] = new_copy;
                break;
              }
            }
            copy_in->set_next_task(nullptr);
            deferred_op->release_task();
            copy_in->reset_readers();            // set the copy back to being read-only
            copy_in->increment_readers<false>(); // register as reader
            copy_res = copy_in;                  // return the copy we were passed
          } else {
            if (!readonly) {
              new_copy->mark_mutable();
            }
            copy_res = new_copy;  // return the new copy
          }
        }
        else {
          throw std::logic_error(std::string("TTG::PaRSEC: need to copy a datum of type") + typeid(std::decay_t<Value>).name() + " but the type is not copyable");
        }
      }
      return copy_res;
    }

  }  // namespace detail

  inline void ttg_initialize(int argc, char **argv, int num_threads, parsec_context_t *ctx) {
    if (detail::initialized_mpi()) throw std::runtime_error("ttg_parsec::ttg_initialize: can only be called once");

    // make sure it's not already initialized
    int mpi_initialized;
    MPI_Initialized(&mpi_initialized);
    if (!mpi_initialized) {  // MPI not initialized? do it, remember that we did it
      int provided;
      MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
      if (!provided)
        throw std::runtime_error("ttg_parsec::ttg_initialize: MPI_Init_thread did not provide MPI_THREAD_MULTIPLE");
      detail::initialized_mpi() = true;
    } else {  // no way to test that MPI was initialized with MPI_THREAD_MULTIPLE, cross fingers and proceed
    }

    if (num_threads < 1) num_threads = ttg::detail::num_threads();
    auto world_ptr = new ttg_parsec::WorldImpl{&argc, &argv, num_threads, ctx};
    std::shared_ptr<ttg::base::WorldImplBase> world_sptr{static_cast<ttg::base::WorldImplBase *>(world_ptr)};
    ttg::World world{std::move(world_sptr)};
    ttg::detail::set_default_world(std::move(world));

    // query the first device ID
    detail::first_device_id = -1;
    for (int i = 0; i < parsec_nb_devices; ++i) {
      bool is_gpu = parsec_mca_device_is_gpu(i);
      if (detail::first_device_id == -1 && is_gpu) {
        detail::first_device_id = i;
      } else if (detail::first_device_id > -1 && !is_gpu) {
        throw std::runtime_error("PaRSEC: Found non-GPU device in GPU ID range!");
      }
    }

    /* parse the maximum inline size */
    const char* ttg_max_inline_cstr = std::getenv("TTG_MAX_INLINE");
    if (nullptr != ttg_max_inline_cstr) {
      std::size_t inline_size = std::atol(ttg_max_inline_cstr);
      if (inline_size < detail::max_inline_size) {
        detail::max_inline_size = inline_size;
      }
    }

    bool all_peer_access = true;
    /* check whether all GPUs can access all peer GPUs */
    for (int i = 0; (i < parsec_nb_devices) && all_peer_access; ++i) {
      parsec_device_module_t *idevice = parsec_mca_device_get(i);
      if (PARSEC_DEV_IS_GPU(idevice->type)) {
        parsec_device_gpu_module_t *gpu_device = (parsec_device_gpu_module_t*)idevice;
        for (int j = 0; (j < parsec_nb_devices) && all_peer_access; ++j) {
          if (i != j) { // because no device can access itself, says PaRSEC
            parsec_device_module_t *jdevice = parsec_mca_device_get(j);
            if (PARSEC_DEV_IS_GPU(jdevice->type)) {
              all_peer_access &= (gpu_device->peer_access_mask & (1<<j)) ? true : false;
            }
          }
        }
      }
    }
    detail::all_devices_peer_access = all_peer_access;

#if defined(TTG_PARSEC_HAVE_STREAM_SCRATCH)
    /* the per-stream scratch regions (ttg::device::scratch()) are freed before PaRSEC
     * releases the devices; no device work is pending at that point */
    parsec_context_at_fini(&detail::stream_scratch_fini, nullptr);
#endif
  }
  inline void ttg_finalize() {
    // We need to notify the current taskpool of termination if we are in user termination detection mode
    // or the parsec_context_wait() in destroy_worlds() will never complete
    if(0 == ttg::default_execution_context().rank())
      ttg::default_execution_context().impl().final_task();
    ttg::detail::set_default_world(ttg::World{});  // reset the default world
    detail::ptr_impl::drop_all_ptr();
    ttg::detail::destroy_worlds<ttg_parsec::WorldImpl>();
    if (detail::initialized_mpi()) MPI_Finalize();
  }
  inline ttg::World ttg_default_execution_context() { return ttg::get_default_world(); }
  [[noreturn]]
  inline void ttg_abort() { MPI_Abort(ttg_default_execution_context().impl().comm(), 1); std::abort(); }
  inline void ttg_execute(ttg::World world) { world.impl().execute(); }
  inline void ttg_fence(ttg::World world) { world.impl().fence(); }

  template <typename T>
  inline void ttg_register_ptr(ttg::World world, const std::shared_ptr<T> &ptr) {
    world.impl().register_ptr(ptr);
  }

  template <typename T>
  inline void ttg_register_ptr(ttg::World world, std::unique_ptr<T> &&ptr) {
    world.impl().register_ptr(std::move(ptr));
  }

  inline void ttg_register_status(ttg::World world, const std::shared_ptr<std::promise<void>> &status_ptr) {
    world.impl().register_status(status_ptr);
  }

  template <typename Callback>
  inline void ttg_register_callback(ttg::World world, Callback &&callback) {
    world.impl().register_callback(std::forward<Callback>(callback));
  }

  inline ttg::Edge<> &ttg_ctl_edge(ttg::World world) { return world.impl().ctl_edge(); }

  inline void ttg_sum(ttg::World world, double &value) {
    double result = 0.0;
    MPI_Allreduce(&value, &result, 1, MPI_DOUBLE, MPI_SUM, world.impl().comm());
    value = result;
  }

  inline void make_executable_hook(ttg::World& world) {
    MPI_Barrier(world.impl().comm());
  }

  /// broadcast
  /// @tparam T a serializable type
  template <typename T>
  void ttg_broadcast(::ttg::World world, T &data, int source_rank) {
    int64_t BUFLEN;
    if (world.rank() == source_rank) {
      BUFLEN = ttg::default_data_descriptor<T>::payload_size(&data);
    }
    MPI_Bcast(&BUFLEN, 1, MPI_INT64_T, source_rank, world.impl().comm());

    unsigned char *buf = new unsigned char[BUFLEN];
    if (world.rank() == source_rank) {
      ttg::default_data_descriptor<T>::pack_payload(&data, BUFLEN, 0, buf);
    }
    MPI_Bcast(buf, BUFLEN, MPI_UNSIGNED_CHAR, source_rank, world.impl().comm());
    if (world.rank() != source_rank) {
      ttg::default_data_descriptor<T>::unpack_payload(&data, BUFLEN, 0, buf);
    }
    delete[] buf;
  }

  namespace detail {

    struct ParsecTTBase {
     protected:
      //  static std::map<int, ParsecBaseTT*> function_id_to_instance;
      parsec_hash_table_t tasks_table;
      parsec_hash_table_t task_constraint_table;
      parsec_task_class_t self;
    };

#ifdef TTG_HAVE_COROUTINE
    /* Type of the predicate passed to TT::set_batch_matcher, as a function of
     * the TT's key type. Deliberately NOT std::conditional_t: unlike
     * if-constexpr, conditional_t requires BOTH alternative types to already
     * be well-formed before one is selected, and std::function<bool(const
     * void&, const void&)> is ill-formed (can't form a reference to void) --
     * so a void-keyed TT would fail to compile even though it never uses this
     * type. Partial specialization instead avoids ever forming the
     * non-selected alternative. */
    template <typename Key, typename Enable = void>
    struct batch_matcher_type {
      using type = std::function<bool()>;  // void-keyed TT: batching is never enabled (see TT::batching_enabled)
    };
    template <typename Key>
    struct batch_matcher_type<Key, std::enable_if_t<!ttg::meta::is_void_v<Key>>> {
      using type = std::function<bool(const Key &, const Key &)>;
    };

    /* Implements ttg::device::coop()'s await_resume (see ttg/device/task.h
     * and its forward declaration in ttg/parsec/fwd.h). Returns a
     * ttg::device::batch_view over the batch arguments each task in the ring
     * of tasks batched together with the currently-executing task (see
     * TT::set_batch_matcher and device_static_submit) registered via its own
     * coop() call.
     *
     * device_static_submit's delivery pass resumes the members waiting in
     * coop() one group at a time, a group being the members that called the
     * same coop<Key, Args...>() instantiation (only their arguments can be
     * read as a std::tuple<Args&...>). The member list of a group is built
     * only once, by its first member resumed -- the leader -- and cached on
     * the ring head's device_ptr_t, so every other member of the group just
     * shares it. Building it requires every member of the group to still be
     * suspended at TTG_DEVICE_CORO_WAIT_BATCH, which holds only for the first
     * member resumed: any member resumed before may run to completion (e.g.,
     * the leader, right after submitting the batched kernel), destroying its
     * coroutine frame. Rebuilding the list for every member would thus not
     * only be quadratic in the batch size, it would also walk into completed
     * members.
     *
     * Members that never call coop() (e.g., a task of the same TT that only
     * forwards its inputs, without selecting) may still be collected into the
     * ring; they are left out of the batch here. */
    template <typename Key, typename... Args>
    ttg::device::batch_view<Key, Args...> make_batch_view() {
      parsec_ttg_task_base_t *caller = detail::parsec_ttg_caller;
      assert(nullptr != caller && nullptr != caller->dev_ptr);
      parsec_gpu_task_t *ring_head = caller->dev_ptr->batch_ring_head;
      assert(nullptr != ring_head);  // device_static_submit always sets this before resuming
      auto *head_base = reinterpret_cast<parsec_ttg_task_base_t *>(ring_head->ec);

      using batch_view_t = ttg::device::batch_view<Key, Args...>;
      using member_t = typename batch_view_t::member_type;
      using members_t = typename batch_view_t::members_type;
      using args_t = std::tuple<Args &...>;
      const void *type_tag = &ttg::device::detail::coop_type_tag<Key, Args...>;

      /* the caller is suspended in its own coop() call, so its arguments are registered */
      [[maybe_unused]] auto &caller_state = device_state_of(caller);
      assert(caller_state.batch_args_type() == type_tag);

      /* the list was built by the leader of the caller's group, see device_static_submit;
       * do not look at its members, which may have completed */
      if (head_base->dev_ptr->batch_members) {
        assert(head_base->dev_ptr->batch_members_type == type_tag);
        auto members = std::static_pointer_cast<const members_t>(head_base->dev_ptr->batch_members);
        return batch_view_t(std::move(members), false);
      }

      auto members = std::make_shared<members_t>();
      parsec_gpu_task_t *cur = ring_head;
      do {
        auto *mtask = reinterpret_cast<parsec_ttg_task_base_t *>(cur->ec);
        bool is_member = false;
        if (nullptr != mtask->suspended_task_address) {
          auto &promise = device_state_of(mtask);
          if (promise.state() == ttg::device::detail::TTG_DEVICE_CORO_WAIT_BATCH &&
              promise.batch_args_type() == type_tag) {
            /* the arguments are registered together with entering WAIT_BATCH */
            assert(nullptr != promise.batch_args_erased());
            members->emplace_back(*static_cast<args_t *>(promise.batch_args_erased()));
            is_member = true;
          }
        }
        if (!is_member) {
          /* completed, past or not yet at its coop() call, or waiting in a different coop() */
          ttg::trace("ttg::device::coop(): task of ", mtask->parsec_task.task_class->name,
                     " in the ring is not waiting in this batch's coop() and is left out of it");
        }
        cur = (parsec_gpu_task_t *)cur->list_item.list_next;
      } while (cur != ring_head);
      /* the caller is the first member of its group resumed, see device_static_submit */
      assert(!members->empty() && &(*members)[0].args() == caller_state.batch_args_erased());

      std::shared_ptr<const members_t> shared = std::move(members);
      head_base->dev_ptr->batch_members = shared;
      head_base->dev_ptr->batch_members_type = type_tag;
      return batch_view_t(std::move(shared), true);
    }
#endif  // TTG_HAVE_COROUTINE

  }  // namespace detail

  template <typename keyT, typename output_terminalsT, typename derivedT, typename input_valueTs, ttg::ExecutionSpace Space>
  class TT : public ttg::TTBase, detail::ParsecTTBase {
   private:
    /// preconditions
    static_assert(ttg::meta::is_typelist_v<input_valueTs>,
                  "The fourth template for ttg::TT must be a ttg::typelist containing the input types");
    // create a virtual control input if the input list is empty, to be used in invoke()
    // input types are unwrapped here (e.g. Aggregator<T> -> T) so that reducers/streams operate on the
    // underlying per-value type; input_tuple_type (below) retains the wrapped type for the op() signature
    using actual_input_tuple_type =
        std::conditional_t<!ttg::meta::typelist_is_empty_v<input_valueTs>,
                            ttg::meta::remove_wrapper_tuple_t<ttg::meta::typelist_to_tuple_t<input_valueTs>>,
                            std::tuple<void>>;
    using input_tuple_type = ttg::meta::typelist_to_tuple_t<input_valueTs>;
    static_assert(ttg::meta::is_tuple_v<output_terminalsT>,
                  "Second template argument for ttg::TT must be std::tuple containing the output terminal types");
    static_assert((ttg::meta::none_has_reference_v<input_valueTs>), "Input typelist cannot contain reference types");
    static_assert(ttg::meta::is_none_Void_v<input_valueTs>, "ttg::Void is for internal use only, do not use it");

    /// The memory pool of this TT's task objects, shared by all TTs of this type (see
    /// shared_task_mempool)
    parsec_mempool_t *mempools = nullptr;

    /// The task memory pool of all TTs of this type (task_t). Destroying a pool frees every task
    /// object it ever handed out, one at a time, which made the destruction of a graph's TTs take
    /// tens of milliseconds; TTs created later reuse the task objects instead. The pool lives until
    /// the process exits: destroying it in ttg_finalize crashed (the PaRSEC context it was made
    /// with may already be gone).
    static parsec_mempool_t *shared_task_mempool(int nbthreads) {
      static parsec_mempool_t *pool = [nbthreads] {
        auto *p = new parsec_mempool_t;
        parsec_mempool_construct(p, PARSEC_OBJ_CLASS(parsec_task_t), sizeof(task_t),
                                 offsetof(parsec_task_t, mempool_owner), nbthreads);
        return p;
      }();
      if (static_cast<int>(pool->nb_thread_mempools) != nbthreads)
        throw std::runtime_error("ttg_parsec::TT: the number of threads changed after the first TT of a type");
      return pool;
    }

    // check for a non-type member named have_cuda_op
    template <typename T>
    using have_cuda_op_non_type_t = decltype(T::have_cuda_op);

    template <typename T>
    using have_hip_op_non_type_t = decltype(T::have_hip_op);

    template <typename T>
    using have_level_zero_op_non_type_t = decltype(T::have_level_zero_op);

    bool alive = true;

    static constexpr int numinedges = std::tuple_size_v<input_tuple_type>;     // number of input edges
    static constexpr int numins = std::tuple_size_v<actual_input_tuple_type>;  // number of input arguments
    static constexpr int numouts = std::tuple_size_v<output_terminalsT>;       // number of outputs
    static constexpr int numflows = std::max(numins, numouts);                 // max number of flows

   public:
    /// @return true if derivedT::have_cuda_op exists and is defined to true
    template<typename DerivedT = derivedT>
    static constexpr bool derived_has_cuda_op() {
      return Space == ttg::ExecutionSpace::CUDA;
    }

    /// @return true if derivedT::have_hip_op exists and is defined to true
    template<typename DerivedT = derivedT>
    static constexpr bool derived_has_hip_op() {
      return Space == ttg::ExecutionSpace::HIP;
    }

    /// @return true if derivedT::have_hip_op exists and is defined to true
    template<typename DerivedT = derivedT>
    static constexpr bool derived_has_level_zero_op() {
      return Space == ttg::ExecutionSpace::L0;
    }

    /// @return true if the TT supports device execution
    template<typename DerivedT = derivedT>
    static constexpr bool derived_has_device_op() {
      return (derived_has_cuda_op<DerivedT>() ||
              derived_has_hip_op<DerivedT>() ||
              derived_has_level_zero_op<DerivedT>());
    }

    static_assert(!derived_has_device_op() || ttg::meta::probe_all_v<ttg::detail::has_buffer_apply,
                                                                     ttg::edges_to_output_value_types<output_terminalsT>>,
                  "Data sent from a device-capable template task must be serializable.");

    using ttT = TT;
    using key_type = keyT;
    using input_terminals_type = ttg::detail::input_terminals_tuple_t<keyT, input_tuple_type>;
    using input_args_type = actual_input_tuple_type;
    using input_edges_type = ttg::detail::edges_tuple_t<keyT, ttg::meta::decayed_typelist_t<input_tuple_type>>;
    using aggregator_factory_tuple_type = ttg::meta::aggregator_factory_tuple_type_t<input_edges_type>;

    template <std::size_t... Is>
    static constexpr int count_aggregator_inputs(std::index_sequence<Is...>) {
      return (int(ttg::detail::is_aggregator_v<typename std::tuple_element_t<Is, input_edges_type>::value_type>) +
              ... + 0);
    }
    static constexpr int num_aggregator_inputs_v =
        count_aggregator_inputs(std::make_index_sequence<std::tuple_size_v<input_edges_type>>{});
    // coordinating chunk boundaries across more than one independently-chunking aggregator input would
    // require synchronizing their forks with each other; not supported.
    static_assert(num_aggregator_inputs_v <= 1, "ttg::TT: at most one aggregating input is supported per TT");

    template <std::size_t... Is>
    static constexpr int find_aggregator_input_index(std::index_sequence<Is...>) {
      int idx = -1;
      ((ttg::detail::is_aggregator_v<typename std::tuple_element_t<Is, input_edges_type>::value_type>
            ? (idx = static_cast<int>(Is))
            : 0),
       ...);
      return idx;
    }
    // -1 if this TT has no aggregating input
    static constexpr int aggregator_input_index_v =
        find_aggregator_input_index(std::make_index_sequence<std::tuple_size_v<input_edges_type>>{});
    // v1 restriction: a chunked/capped-batch aggregator input fires its consumer task more than once per
    // key, forking off a fresh task_t per batch. Coordinating that with other ("shared") inputs on the same
    // TT -- which would need to be visible to every such firing -- is intentionally out of scope: compose
    // instead, e.g. by having the aggregator-consuming TT emit a partial result per chunk (using
    // Aggregator::is_final() to know when it's processing the last one) into a separate, ordinary reducer
    // that combines them; see tests/unit/aggregator.cc.
    static_assert(num_aggregator_inputs_v == 0 || numins == 1,
                  "ttg::TT: a TT with an aggregating input may not have any other data inputs");

    // if have data inputs and (always last) control input, convert last input to Void to make logic easier
    using input_values_full_tuple_type =
        ttg::meta::void_to_Void_tuple_t<ttg::meta::decayed_typelist_t<actual_input_tuple_type>>;
    using input_refs_full_tuple_type =
        ttg::meta::add_glvalue_reference_tuple_t<ttg::meta::void_to_Void_tuple_t<actual_input_tuple_type>>;
    using input_values_tuple_type = ttg::meta::drop_void_t<ttg::meta::decayed_typelist_t<input_tuple_type>>;
    using input_refs_tuple_type = ttg::meta::drop_void_t<ttg::meta::add_glvalue_reference_tuple_t<input_tuple_type>>;

    static constexpr int numinvals =
        std::tuple_size_v<input_refs_tuple_type>;  // number of input arguments with values (i.e. omitting the control
                                                   // input, if any)

    using output_terminals_type = output_terminalsT;
    using output_edges_type = typename ttg::terminals_to_edges<output_terminalsT>::type;

    template <std::size_t i, typename resultT, typename InTuple>
    static resultT get(InTuple &&intuple) {
      return static_cast<resultT>(std::get<i>(std::forward<InTuple>(intuple)));
    };
    template <std::size_t i, typename InTuple>
    static auto &get(InTuple &&intuple) {
      return std::get<i>(std::forward<InTuple>(intuple));
    };

   private:
    using task_t = detail::parsec_ttg_task_t<ttT>;

    friend detail::parsec_ttg_task_base_t;
    friend task_t;

    /* the offset of the key placed after the task structure in the memory from mempool */
    constexpr static const size_t task_key_offset = sizeof(task_t);

    input_terminals_type input_terminals;
    output_terminalsT output_terminals;
    aggregator_factory_tuple_type aggregator_factories;
    std::array<std::size_t, numinedges> aggregator_chunk_sizes;

   protected:
    const auto &get_output_terminals() const { return output_terminals; }

   private:
    template <std::size_t... IS>
    static constexpr auto make_set_args_fcts(std::index_sequence<IS...>) {
      using resultT = decltype(set_arg_from_msg_fcts);
      return resultT{{&TT::set_arg_from_msg<IS>...}};
    }
    constexpr static std::array<void (TT::*)(void *, std::size_t), numins> set_arg_from_msg_fcts =
        make_set_args_fcts(std::make_index_sequence<numins>{});

    template <std::size_t... IS>
    static constexpr auto make_set_size_fcts(std::index_sequence<IS...>) {
      using resultT = decltype(set_argstream_size_from_msg_fcts);
      return resultT{{&TT::argstream_set_size_from_msg<IS>...}};
    }
    constexpr static std::array<void (TT::*)(void *, std::size_t), numins> set_argstream_size_from_msg_fcts =
        make_set_size_fcts(std::make_index_sequence<numins>{});

    template <std::size_t... IS>
    static constexpr auto make_finalize_argstream_fcts(std::index_sequence<IS...>) {
      using resultT = decltype(finalize_argstream_from_msg_fcts);
      return resultT{{&TT::finalize_argstream_from_msg<IS>...}};
    }
    constexpr static std::array<void (TT::*)(void *, std::size_t), numins> finalize_argstream_from_msg_fcts =
        make_finalize_argstream_fcts(std::make_index_sequence<numins>{});

    template <std::size_t... IS>
    static constexpr auto make_get_from_pull_fcts(std::index_sequence<IS...>) {
      using resultT = decltype(get_from_pull_msg_fcts);
      return resultT{{&TT::get_from_pull_msg<IS>...}};
    }
    constexpr static std::array<void (TT::*)(void *, std::size_t), numinedges> get_from_pull_msg_fcts =
        make_get_from_pull_fcts(std::make_index_sequence<numinedges>{});

    template<std::size_t... IS>
    constexpr static auto make_input_is_const(std::index_sequence<IS...>) {
      using resultT = decltype(input_is_const);
      return resultT{{std::is_const_v<std::tuple_element_t<IS, input_args_type>>...}};
    }
    constexpr static std::array<bool, numins> input_is_const = make_input_is_const(std::make_index_sequence<numins>{});

    ttg::World world;
    ttg::meta::detail::keymap_t<keyT> keymap;
    ttg::meta::detail::keymap_t<keyT> priomap;
    ttg::meta::detail::keymap_t<keyT, ttg::device::Device> devicemap;
#ifdef TTG_HAVE_COROUTINE
    // matcher used to decide which sibling tasks may be collected together into
    // a single GPU kernel batch (see set_batch_matcher); disabled (empty) by default,
    // in which case device_static_submit behaves exactly as without batching support.
    using batch_matcher_t = typename detail::batch_matcher_type<keyT>::type;
    batch_matcher_t m_batch_matcher;
    std::size_t m_max_batch_size = 1;
    // the group of TTs whose tasks may be batched together with this TT's (see set_batch_group);
    // without a group, only tasks of this TT are batched together
    std::optional<ttg::device::batch_group> m_batch_group;
#endif  // TTG_HAVE_COROUTINE
    // For now use same type for unary/streaming input terminals, and stream reducers assigned at runtime
    ttg::meta::detail::input_reducers_t<actual_input_tuple_type>
        input_reducers;  //!< Reducers for the input terminals (empty = expect single value)
    std::array<parsec_task_class_t*, numins> inpute_reducers_taskclass = { nullptr };
    std::array<std::size_t, numins> static_stream_goal = { std::numeric_limits<std::size_t>::max() };
    int num_pullins = 0;

    bool m_defer_writer = TTG_PARSEC_DEFER_WRITER;

    std::vector<ttg::meta::detail::constraint_callback_t<keyT>> constraints_check;
    std::vector<ttg::meta::detail::constraint_callback_t<keyT>> constraints_complete;

   public:
    ttg::World get_world() const override final { return world; }

   private:
    /// dispatches a call to derivedT::op
    /// @return void if called a synchronous function, or ttg::coroutine_handle<> if called a coroutine (if non-null,
    ///    points to the suspended coroutine)
    template <typename... Args>
    auto op(Args &&...args) {
      derivedT *derived = static_cast<derivedT *>(this);
      using return_type = decltype(derived->op(std::forward<Args>(args)...));
      if constexpr (std::is_same_v<return_type,void>) {
        derived->op(std::forward<Args>(args)...);
        return;
      }
      else {
        return derived->op(std::forward<Args>(args)...);
      }
    }

    template <std::size_t i, typename terminalT, typename Key>
    void invoke_pull_terminal(terminalT &in, const Key &key, detail::parsec_ttg_task_base_t *task) {
      if (in.is_pull_terminal) {
        auto owner = in.container.owner(key);
        if (owner != world.rank()) {
          get_pull_terminal_data_from<i>(owner, key);
        } else {
          // push the data to the task
          set_arg<i>(key, (in.container).get(key));
        }
      }
    }

    template <std::size_t i, typename Key>
    void get_pull_terminal_data_from(const int owner,
                                     const Key &key) {
      using msg_t = detail::msg_t;
      auto &world_impl = world.impl();
      parsec_taskpool_t *tp = world_impl.taskpool();
      std::unique_ptr<msg_t> msg = std::make_unique<msg_t>(get_instance_id(), tp->taskpool_id,
                                                            msg_header_t::MSG_GET_FROM_PULL, i,
                                                            world.rank(), 1);
      /* pack the key */
      size_t pos = 0;
      pos = pack(key, msg->bytes, pos);
      tp->tdm.module->outgoing_message_start(tp, owner, NULL);
      tp->tdm.module->outgoing_message_pack(tp, owner, NULL, NULL, 0);
      parsec_ce.send_am(&parsec_ce, world_impl.parsec_ttg_tag(), owner, static_cast<void *>(msg.get()),
                        sizeof(msg_header_t) + pos);
    }

    template <std::size_t... IS, typename Key = keyT>
    void invoke_pull_terminals(std::index_sequence<IS...>, const Key &key, detail::parsec_ttg_task_base_t *task) {
      int junk[] = {0, (invoke_pull_terminal<IS>(
                            std::get<IS>(input_terminals), key, task),
                        0)...};
      junk[0]++;
    }

    template <std::size_t... IS>
    static input_refs_tuple_type make_tuple_of_ref_from_array(task_t *task, std::index_sequence<IS...>) {
      return input_refs_tuple_type{static_cast<std::tuple_element_t<IS, input_refs_tuple_type>>(
          *reinterpret_cast<std::remove_reference_t<std::tuple_element_t<IS, input_refs_tuple_type>> *>(
              task->copies[IS]->get_ptr()))...};
    }

#ifdef TTG_HAVE_DEVICE
#if defined(TTG_HAVE_PARSEC_DEV_BATCH)
    /* How long a batch head that could not fill its batch waits for more tasks
     * (see device_static_submit): at most TTG_BATCH_WAITS visits of the device
     * (default 1) and, if TTG_BATCH_WAIT_US is set, at most that many
     * microseconds since it first waited. */
    struct batch_wait_policy_t {
      int max_waits = 1;
      uint64_t max_ns = 0;  // 0: no time bound
      batch_wait_policy_t() {
        if (const char *e = std::getenv("TTG_BATCH_WAITS")) max_waits = std::atoi(e);
        if (const char *e = std::getenv("TTG_BATCH_WAIT_US")) max_ns = std::strtoull(e, nullptr, 10) * 1000;
      }
    };
    static const batch_wait_policy_t &batch_wait_policy() {
      static const batch_wait_policy_t policy;
      return policy;
    }

    struct batch_match_ctx_t {
      TT *tt;
      const keyT *head_key;
      std::size_t accepted = 0;
      std::size_t max_size = 1;
    };

    /* Callback bridging PaRSEC's C parsec_gpu_task_batch_cb_t to the TT's
     * batch matcher (see TT::set_batch_matcher). PaRSEC's collector filters
     * candidates only by batch-capable incarnation and matching selected
     * device (see docs/doxygen/task-batching.md); it does NOT filter by task
     * class. Only TTs that called set_batch_matcher mark their incarnation
     * batch-capable, but every taskpool sharing a device (other TTs, and
     * other DSLs such as PTG) shares that device's stream/fifo_pending, so a
     * candidate here may belong to an entirely different task class (different
     * key type, different task_t layout) -- exactly the failure mode the doc's
     * own example callback guards against by checking task_class itself. We
     * must do the same before ever reinterpreting candidate->ec as this TT's
     * task_t.
     *
     * Per parsec_gpu_task_batch_cb_t's contract: <0 stops the scan entirely
     * (tasks already spliced into the ring remain attached; this is how we
     * signal "batch is full", not an error), 0 accepts the candidate, >0
     * leaves it pending and continues scanning.
     *
     * NB: we cannot compare task_class *pointers* here. device_static_prepare_input
     * gives every task instance its own private copy of the task_class struct
     * (task->dev_ptr->task_class = *task->parsec_task.task_class;), so two
     * tasks belonging to the very same TT always have distinct task_class
     * pointers -- comparing pointers would reject every candidate. Nor can we
     * compare task_class_id: PaRSEC stores it in 8 bits, while TTG fills it from
     * the process-wide TT instance counter (get_instance_id()), so TTs whose
     * instance ids differ by a multiple of 256 share a task_class_id, also within
     * one taskpool. Compare the batch class instead (see TT::batch_class), stamped
     * into every gpu_task's batch_key: it is the TT's batch_group if it joined one
     * and the TT's incarnations array otherwise, which is allocated once per TT
     * object (see the TT constructor) and so distinct between live TTs. A
     * batch_group only admits TTs of a single type, so a candidate of the head's
     * batch class is always a task_t of this TT type -- though possibly of a
     * different TT instance: the head's matcher and max_batch_size apply to the
     * whole batch. The batch_key is compared before touching candidate->ec,
     * which also rules out tasks of other DSLs (e.g., PTG/DPLASMA) on the same
     * device: their batch_key is NULL or a pointer of their own, never one of
     * a live TT or batch_group.
     *
     * Only candidates fresh off their select() (WAIT_TRANSFER) may join a
     * batch: a task of this TT re-routed through the device scheduler for a
     * pushout (SENDOUT) is also queued in fifo_pending, but its coroutine is
     * past the point where it could take part in a batch. */
    static int batch_match_cb(parsec_gpu_task_t *candidate, parsec_gpu_task_t *batch_head, void *cb_data) {
      if (candidate->batch_key != batch_head->batch_key) {
        return 1;  // a TT outside the head's batch class, or another DSL: not compatible, keep scanning
      }
      if (candidate->ec->selected_chore != batch_head->ec->selected_chore) {
        return 1;  // a different incarnation: not compatible, keep scanning
      }
      if constexpr (ttg::meta::is_void_v<keyT>) {
        return -1;  // batching is not supported for void-keyed TTs (see set_batch_matcher)
      } else {
        auto *ctx = static_cast<batch_match_ctx_t *>(cb_data);
        if (ctx->accepted + 1 >= ctx->max_size) {
          return -1;  // batch already at capacity (including the head): stop scanning
        }
        auto *ctask = (task_t *)candidate->ec;
        if (nullptr == ctask->suspended_task_address ||
            detail::device_state_of(ctask).state() != ttg::device::detail::TTG_DEVICE_CORO_WAIT_TRANSFER) {
          return 1;  // not fresh off its select() (e.g., queued for a pushout): keep scanning
        }
        bool ok;
        try {
          ok = ctx->tt->m_batch_matcher(*ctx->head_key, ctask->key);
        } catch (...) {
          /* treat a throwing predicate as "incompatible" rather than stopping
           * collection, so tasks already accepted are not left stranded; still
           * surface it, since a matcher that throws is very likely a bug and
           * silently degrading to unbatched execution is easy to miss otherwise */
          ttg::print_error(ctx->tt->get_name(), ": batch matcher threw an exception, treating candidate ",
                            ctask->key, " as incompatible with batch head ", *ctx->head_key);
          return 1;
        }
        if (ok) {
          ++ctx->accepted;
          return 0;  // accept: splice into the batch ring
        }
        return 1;  // reject: leave candidate pending, keep scanning
      }
    }
#endif  // defined(TTG_HAVE_PARSEC_DEV_BATCH)

    /**
     * complete_stage of a ring whose members deferred work until their stream work completed
     * (see device_static_submit_impl): PaRSEC calls it on the ring head once the event
     * recorded after the ring's submission fired; the ring is still intact then.
     */
    static int stream_completion_stage(parsec_device_gpu_module_t *gpu_device,
                                       parsec_gpu_task_t **gpu_task,
                                       parsec_gpu_exec_stream_t *gpu_stream) {
      (void)gpu_device;
      (void)gpu_stream;
      parsec_gpu_task_t *head = *gpu_task;
      parsec_gpu_task_t *cur = head;
      do {
        detail::run_stream_completion_callbacks((task_t *)cur->ec);
        cur = (parsec_gpu_task_t *)cur->list_item.list_next;
      } while (cur != head);
      head->complete_stage = nullptr;
      return PARSEC_HOOK_RETURN_DONE;
    }

    /**
     * Submit callback called by PaRSEC once all input transfers have completed.
     * PaRSEC's device manager is C code that exceptions must not unwind through,
     * so errors raised while progressing the ring (by the runtime, e.g. a misuse
     * of ttg::device::coop(), or by the task bodies themselves) abort here.
     */
    static int device_static_submit(parsec_device_gpu_module_t  *gpu_device,
                                    parsec_gpu_task_t           *gpu_task,
                                    parsec_gpu_exec_stream_t    *gpu_stream) {
      try {
        return device_static_submit_impl(gpu_device, gpu_task, gpu_stream);
      } catch (const std::exception &e) {
        ttg::print_error(((task_t *)gpu_task->ec)->tt->get_name(), " : device task failed: ", e.what());
      } catch (...) {
        ttg::print_error(((task_t *)gpu_task->ec)->tt->get_name(), " : device task failed with an unknown exception");
      }
      ttg::abort();
      return PARSEC_HOOK_RETURN_ERROR;
    }

    static int device_static_submit_impl(parsec_device_gpu_module_t  *gpu_device,
                                         parsec_gpu_task_t           *gpu_task,
                                         parsec_gpu_exec_stream_t    *gpu_stream) {

      task_t *task = (task_t*)gpu_task->ec;

      task->dev_ptr->stream = gpu_stream;

      //std::cout << "device_static_submit task " << task << std::endl;

      /* the coroutine state of a ring member; a member whose coroutine has
       * completed has no frame left (suspended_task_address is null) */
      auto member_state = [](parsec_gpu_task_t *member_gpu_task) {
        task_t *mtask = (task_t *)member_gpu_task->ec;
        if (nullptr == mtask->suspended_task_address) return ttg::device::detail::TTG_DEVICE_CORO_COMPLETE;
        return detail::device_state_of(mtask).state();
      };

      /* gpu_task is the ring head; on a later entry it may already have
       * completed while other members of its ring are still pending */
      const auto head_state = member_state(gpu_task);


      auto is_singleton = [](parsec_gpu_task_t *task)
      {
        parsec_list_item_t *item = &task->list_item;
        return (item->list_next == item) && (item->list_prev == item);
      };


      /* On a later entry the stream event fired: the work every member of gpu_task's ring
       * (gpu_task alone if it is a singleton) submitted before the previous return
       * completed, so run what they deferred until then (defer_to_stream_completion). */
      if (head_state != ttg::device::detail::TTG_DEVICE_CORO_WAIT_TRANSFER) {
        parsec_gpu_task_t *cur = gpu_task;
        do {
          detail::run_stream_completion_callbacks((task_t *)cur->ec);
          cur = (parsec_gpu_task_t *)cur->list_item.list_next;
        } while (cur != gpu_task);
      }

      /**
       * NOTE: we can only take this short-cut if the device is a singleton, i.e., it
       *       is not the leader of a ring. If it is, we have to make sure we account
       *       for all other tasks in the ring.
       */
      if (head_state == ttg::device::detail::TTG_DEVICE_CORO_SENDOUT && is_singleton(gpu_task)) {
        /* The device task is sending out already but we go through the device scheduler
         * for a pushout. We just report this task done, no callbacks to invoke. */
#if defined(PARSEC_GPU_TASK_HAS_NOTHING_QUEUED)
        gpu_task->nothing_queued = 1;
#endif
        return PARSEC_HOOK_RETURN_DONE;
      }

      /* we're waiting for the initial transfers, for the kernel to complete,
       * for the rest of the batch to register, or for a suspended task to resume;
       * the head may also be done already while the rest of its ring is not */
      assert(head_state == ttg::device::detail::TTG_DEVICE_CORO_WAIT_TRANSFER ||
             head_state == ttg::device::detail::TTG_DEVICE_CORO_WAIT_BATCH ||
             head_state == ttg::device::detail::TTG_DEVICE_CORO_WAIT_KERNEL ||
             head_state == ttg::device::detail::TTG_DEVICE_CORO_SUSPENDED ||
             head_state == ttg::device::detail::TTG_DEVICE_CORO_SENDOUT ||
             ((head_state == ttg::device::detail::TTG_DEVICE_CORO_COMPLETE ||
               head_state == ttg::device::detail::TTG_DEVICE_CORO_WAIT_FINAL) && !is_singleton(gpu_task)));

      /* Never batch a task re-entering purely to resolve a pending kernel wait;
       * only tasks fresh off their select() (WAIT_TRANSFER) can become a batch head. */
      bool is_first_entry = (head_state == ttg::device::detail::TTG_DEVICE_CORO_WAIT_TRANSFER);

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(TTG_HAVE_CUDA)
      {
        parsec_cuda_exec_stream_t *cuda_stream = (parsec_cuda_exec_stream_t *)gpu_stream;
        int device = detail::parsec_device_to_ttg_device(gpu_device->super.device_index);
        ttg::device::detail::set_current(device, cuda_stream->cuda_stream);
        detail::stream_scratch_enter(gpu_device, gpu_stream, device, cuda_stream->cuda_stream);
      }
#elif defined(PARSEC_HAVE_DEV_HIP_SUPPORT) && defined(TTG_HAVE_HIP)
      {
        parsec_hip_exec_stream_t *hip_stream = (parsec_hip_exec_stream_t *)gpu_stream;
        int device = detail::parsec_device_to_ttg_device(gpu_device->super.device_index);
        ttg::device::detail::set_current(device, hip_stream->hip_stream);
        detail::stream_scratch_enter(gpu_device, gpu_stream, device, hip_stream->hip_stream);
      }
#elif defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT) && defined(TTG_HAVE_LEVEL_ZERO)
      {
        parsec_level_zero_exec_stream_t *stream;
        stream = (parsec_level_zero_exec_stream_t *)gpu_stream;
        int device = detail::parsec_device_to_ttg_device(gpu_device->super.device_index);
        ttg::device::detail::set_current(device, stream->swq->queue);
      }
#endif // defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT) && defined(TTG_HAVE_LEVEL_ZERO)

      /* the head of the ring of tasks batched together with this one (a
       * singleton ring containing just `task` if no batching occurred or was
       * ever configured for this TT) */
      parsec_gpu_task_t *ring_head = gpu_task;

      if (is_first_entry) {
        task->dev_ptr->batch_ring_head = gpu_task;

#if defined(TTG_HAVE_PARSEC_DEV_BATCH)
        // batching requires a non-void key (see TT::set_batch_matcher); guarded with
        // if constexpr (rather than relying on the runtime batching_enabled() check
        // alone) because task_t has no `key` member at all for void-keyed TTs.
        if constexpr (!ttg::meta::is_void_v<keyT>) {
          TT *tt = task->tt;
          if (tt->batching_enabled() && parsec_mca_device_type_supports_batch(gpu_device->super.type)) {
            /* a head resumed after PARSEC_HOOK_RETURN_BATCH_WAIT still carries the
             * followers it collected before, count them towards the batch size */
            std::size_t collected = parsec_gpu_task_batch_size(gpu_task) - 1;
            batch_match_ctx_t ctx{tt, &task->key, collected, tt->m_max_batch_size};
            int nb = parsec_gpu_task_collect_batch(gpu_stream, gpu_task, &batch_match_cb, &ctx);
            /* nb < 0 means the callback stopped the scan early (batch_match_cb
             * only ever does so once capacity is reached, never on a genuine
             * error) -- tasks already accepted before that point are still
             * spliced into the ring and must be stamped just the same, so
             * treat any non-zero result (positive or negative) alike. */
            if (nb != 0) {
              /* stamp every collected member so it (and make_batch_view, which may
               * be invoked from any member's own resume) can find the ring head
               * and the stream/device shared by the whole batch */
              parsec_gpu_task_t *cur = (parsec_gpu_task_t *)gpu_task->list_item.list_next;
              while (cur != gpu_task) {
                task_t *mtask = (task_t *)cur->ec;
                mtask->dev_ptr->batch_ring_head = gpu_task;
                mtask->dev_ptr->stream = gpu_stream;
                mtask->dev_ptr->device = gpu_device;
                cur = (parsec_gpu_task_t *)cur->list_item.list_next;
              }
            }
            /* The batch is not full: park the head with its followers so that the
             * device scheduler can ingest and stage in more tasks, and collect them
             * when the head is resumed. Nothing has been queued on the stream yet,
             * as required by PaRSEC. Bounded by batch_wait_policy(), since PaRSEC never
             * forces a parked head to execute. */
            const auto &policy = batch_wait_policy();
            if (ctx.accepted + 1 < ctx.max_size && task->dev_ptr->batch_waits < policy.max_waits &&
                (policy.max_ns == 0 || task->dev_ptr->batch_waits == 0 ||
                 parsec_gpu_task_batch_wait_elapsed(gpu_task) < policy.max_ns)) {
              ++task->dev_ptr->batch_waits;
#if defined(TTG_PARSEC_HAVE_STREAM_SCRATCH)
              detail::stream_scratch_exit();
#endif
              return PARSEC_HOOK_RETURN_BATCH_WAIT;
            }
          }
        }
#endif  // defined(TTG_HAVE_PARSEC_DEV_BATCH)
      } else {
        /* second (or later) entry: the ring was already formed on the first entry */
        ring_head = task->dev_ptr->batch_ring_head;
      }

      auto resume_member = [](parsec_gpu_task_t *member_gpu_task) {
        task_t *mtask = (task_t *)member_gpu_task->ec;
        static_op(&mtask->parsec_task);
      };

      using ttg::device::detail::TTG_DEVICE_CORO_WAIT_TRANSFER;
      using ttg::device::detail::TTG_DEVICE_CORO_WAIT_BATCH;
      using ttg::device::detail::TTG_DEVICE_CORO_WAIT_KERNEL;
      using ttg::device::detail::TTG_DEVICE_CORO_SUSPENDED;

      task_t *head_task = (task_t *)ring_head->ec;

      /* The passes below are repeated while they queue nothing on the stream and every member
       * still pending waits for its stream work (WAIT_KERNEL): that work completed before this
       * entry (or there is none), so waiting for an event would only delay them. */
      bool any_pending;
      bool stream_used;
      for (;;) {
      ttg::device::detail::stream_used_ts = false;
#if defined(TTG_HAVE_PARSEC_DEV_BATCH)
      /* defer the device->host copies of ttg::device::wait() to the flush pass below */
      assert(!detail::pending_device_copies.active && detail::pending_device_copies.size() == 0);
      detail::pending_device_copies.active = true;
#endif  // defined(TTG_HAVE_PARSEC_DEV_BATCH)

      /* Progress pass: resume every ring member that can make progress, each
       * at most once per entry:
       *  - on the first entry, every member is fresh off its select()
       *    (WAIT_TRANSFER). A task using ttg::device::coop() suspends at
       *    WAIT_BATCH having registered its batch arguments; an ordinary
       *    (non-batching) device task runs straight through its inline
       *    kernel-launch code to WAIT_KERNEL -- for a singleton ring this
       *    degenerates to a single static_op() call.
       *  - on later entries, the shared stream event fired, so the kernels
       *    and every member's D2H copies submitted before the previous return
       *    (on the same stream, hence ordered) have completed. Members at
       *    WAIT_KERNEL run their post-wait code and reach SENDOUT.
       *  - members parked in ttg::device::suspend() (SUSPENDED) are resumed
       *    on every later entry and continue where they left off.
       * Members parked at WAIT_BATCH are left alone until the delivery pass. */
      {
        parsec_gpu_task_t *cur = ring_head;
        do {
          auto state = member_state(cur);
          if ((is_first_entry && state == TTG_DEVICE_CORO_WAIT_TRANSFER) ||
              (!is_first_entry && (state == TTG_DEVICE_CORO_WAIT_KERNEL || state == TTG_DEVICE_CORO_SUSPENDED))) {
            resume_member(cur);
          }
          cur = (parsec_gpu_task_t *)cur->list_item.list_next;
        } while (cur != ring_head);
      }

      /* Delivery pass: resume every member parked at WAIT_BATCH a second
       * time; this is what hands each of them the completed
       * ttg::device::batch_view. Members are delivered in groups of those
       * that called the same coop<Key, Args...>() instantiation, since only
       * their arguments can be batched together (see make_batch_view).
       * Members that are not (yet) waiting in coop() are not waited for: a
       * member may never call coop(), and one suspended in
       * ttg::device::suspend() may wait for a member of the batch, so
       * holding the batch back for them could stall the ring. A member that
       * calls coop() later is delivered on a later entry, together with the
       * members waiting in coop() then. */
      {
        auto member_batch_type = [](parsec_gpu_task_t *member_gpu_task) -> const void * {
          task_t *mtask = (task_t *)member_gpu_task->ec;
          return detail::device_state_of(mtask).batch_args_type();
        };
        while (true) {
          /* the group of the first member, from the ring head, still waiting in coop() */
          const void *group_type = nullptr;
          parsec_gpu_task_t *cur = ring_head;
          do {
            if (member_state(cur) == TTG_DEVICE_CORO_WAIT_BATCH) {
              group_type = member_batch_type(cur);
              break;
            }
            cur = (parsec_gpu_task_t *)cur->list_item.list_next;
          } while (cur != ring_head);
          if (nullptr == group_type) break;

          /* resume the group in ring order: the first member resumed is the
           * leader, it builds the batch's member list in make_batch_view
           * while every member of the group is still suspended, all others
           * reuse it. Resumed members leave WAIT_BATCH for good, since
           * coop() may only be called once per task. */
          do {
            if (member_state(cur) == TTG_DEVICE_CORO_WAIT_BATCH && member_batch_type(cur) == group_type) {
              resume_member(cur);
            }
            cur = (parsec_gpu_task_t *)cur->list_item.list_next;
          } while (cur != ring_head);
          /* every member holds its own reference to the list it got */
          head_task->dev_ptr->batch_members.reset();
          head_task->dev_ptr->batch_members_type = nullptr;
        }
      }

#if defined(TTG_HAVE_PARSEC_DEV_BATCH)
      /* Flush pass: every ring member that reached ttg::device::wait() above
       * (during the progress pass, if it never called coop(), or the
       * delivery pass otherwise) queued its device->host copies onto this
       * thread's pending_device_copies instead of submitting them immediately
       * (see mark_device_out in ttg/parsec/devicefunc.h). Coalesce them all
       * into a single gpu->memcpy_multi_async() call here, on the same
       * shared stream the kernel(s) above were submitted to, so the
       * next entry still only has to wait on one stream event. */
      {
        auto &pending = detail::pending_device_copies;
        if (pending.size() > 0) {
          int ret = gpu_device->memcpy_multi_async(gpu_device, gpu_stream, pending.dsts.data(), pending.srcs.data(),
                                                    pending.sizes.data(), pending.directions.data(),
                                                    static_cast<int>(pending.size()));
          if (ret != PARSEC_SUCCESS) throw std::runtime_error("Failed to batch-copy data from device to host!");
          pending.clear();
          ttg::device::detail::stream_used_ts = true;
        }
        pending.active = false;
      }
#endif  // defined(TTG_HAVE_PARSEC_DEV_BATCH)
      stream_used = ttg::device::detail::stream_used_ts;

      auto discard_tmp_flows = [](parsec_gpu_task_t *member_gpu_task, task_t *mtask){
        for (int i = 0; i < MAX_PARAM_COUNT; ++i) {
          if (member_gpu_task->flow[i]->flow_flags & TTG_PARSEC_FLOW_ACCESS_TMP) {
            /* temporary flow, discard by setting it to read-only to avoid evictions */
            const_cast<parsec_flow_t*>(member_gpu_task->flow[i])->flow_flags = PARSEC_FLOW_ACCESS_READ;
            mtask->parsec_task.data[i].data_out->readers = 1;
          }
        }
      };

      /* We will come back into this function once the kernel and transfers
       * are done (or, for members parked in ttg::device::suspend(), once the stream caught up),
       * unless every member of the ring has already fully completed
       * (reached SENDOUT/COMPLETE, or returned immediately without
       * suspending at all). For a singleton ring this is exactly the
       * single-task check this replaced. */
      any_pending = false;
      bool all_wait_kernel = true;  // every pending member waits for its stream work
      {
        parsec_gpu_task_t *cur = ring_head;
        do {
          task_t *mtask = (task_t *)cur->ec;
          auto state = member_state(cur);
          if (state == ttg::device::detail::TTG_DEVICE_CORO_SENDOUT ||
              state == ttg::device::detail::TTG_DEVICE_CORO_COMPLETE) {
            /* the task started sending (or returned immediately) so we won't come back for it */
            discard_tmp_flows(cur, mtask);
          } else if (state == ttg::device::detail::TTG_DEVICE_CORO_WAIT_FINAL) {
            /* the task is done with the device: once its work completed, PaRSEC hands it back
             * to a worker, where device_static_op resumes it (see ttg::device::wait_final) */
            discard_tmp_flows(cur, mtask);
#if defined(TTG_PARSEC_HAVE_WAIT_FINAL)
            cur->reschedule_hook = 1;
#else
            throw std::runtime_error("ttg::device::wait_final requires PaRSEC with parsec_gpu_task_t::reschedule_hook");
#endif
          } else {
            any_pending = true;
            if (state != TTG_DEVICE_CORO_WAIT_KERNEL) all_wait_kernel = false;
          }
          cur = (parsec_gpu_task_t *)cur->list_item.list_next;
        } while (cur != ring_head);
      }
      if (!any_pending || stream_used || !all_wait_kernel) break;
      /* nothing queued: resume the members waiting for their (completed) stream work */
      is_first_entry = false;
      } // for (;;)

      ttg::device::detail::reset_current();
#if defined(TTG_PARSEC_HAVE_STREAM_SCRATCH)
      detail::stream_scratch_exit();
#endif

      if (any_pending) return PARSEC_HOOK_RETURN_AGAIN;

      /* No member comes back. If a member deferred work until its stream work completed
       * (defer_to_stream_completion), run it from complete_stage, which PaRSEC calls once
       * the event it records after every submission (parsec_device_kernel_exec) fired. */
      {
        bool any_callbacks = false;
        parsec_gpu_task_t *cur = ring_head;
        do {
          if (((task_t *)cur->ec)->num_release_callbacks > 0) any_callbacks = true;
          cur = (parsec_gpu_task_t *)cur->list_item.list_next;
        } while (!any_callbacks && cur != ring_head);
        if (any_callbacks) {
          gpu_task->complete_stage = &stream_completion_stage;
        }
      }
#if defined(PARSEC_GPU_TASK_HAS_NOTHING_QUEUED)
      /* nothing to wait for: PaRSEC completes the stage without recording an event */
      if (!stream_used) gpu_task->nothing_queued = 1;
#endif
      return PARSEC_HOOK_RETURN_DONE;
    }

    /* @return true if the task's coroutine is suspended in ttg::device::suspend() */
    static bool device_task_is_suspended(task_t *task) {
      if (nullptr == task->suspended_task_address) return false;
      return detail::device_state_of(task).state() == ttg::device::detail::TTG_DEVICE_CORO_SUSPENDED;
    }

    /**
     * Set up the device task of \p task in the task's storage, with every flow unused.
     * The constructor zeroes it and the static allocator only destructs it once PaRSEC
     * releases it. Also used to set up a new device task for the pushout of a task that
     * waited in ttg::device::wait_final (see device_static_op).
     */
    static parsec_gpu_task_t *init_gpu_task(task_t *task) {
      parsec_gpu_task_t *gpu_task = &task->dev_state.m_gpu_task;
      PARSEC_OBJ_CONSTRUCT(gpu_task, parsec_gpu_task_t, &parsec_obj_static_allocator);
      gpu_task->ec = &task->parsec_task;
      gpu_task->task_type = 0; // user task
      gpu_task->last_data_check_epoch = std::numeric_limits<uint64_t>::max(); // used internally
      gpu_task->pushout = 0;
      gpu_task->submit = &TT::device_static_submit;
      parsec_flow_t *flows = task->dev_ptr->flows;
      /* set up flow information so it is available for pushout */
      for (uint8_t i = 0; i < MAX_PARAM_COUNT; ++i) {
        gpu_task->flow[i] = &flows[i]; // will be set in register_device_memory
        /* ignore the flow */
        flows[i] = parsec_flow_t{.name = nullptr,
                                 .sym_type = PARSEC_FLOW_ACCESS_NONE,
                                 .flow_flags = 0,
                                 .flow_index = i,
                                 .flow_datatype_mask = ~0 };
        task->parsec_task.data[i].data_in = nullptr;
      }
      return gpu_task;
    }

    /**
     * Prepare-input callback called by PaRSEC before selecting a device.
     * Runs the task's coroutine until it has collected its inputs in
     * ttg::device::select() and sets up the flows accordingly.
     * Returns PARSEC_HOOK_RETURN_AGAIN if the task suspended in
     * ttg::device::suspend() before selecting its inputs, in which case
     * PaRSEC reschedules the task and we resume it on the next invocation.
     */
    static parsec_hook_return_t device_static_prepare_input(parsec_task_t* parsec_task) {

      task_t *task = (task_t*)parsec_task;
      parsec_gpu_task_t *gpu_task = task->dev_ptr->gpu_task;
      if (gpu_task == nullptr) {

        gpu_task = init_gpu_task(task);

        // one way to force the task device
        // currently this will probably break all of PaRSEC if this hint
        // does not match where the data is located, not really useful for us
        // instead we set a hint on the data if there is no hint set yet
        //parsec_task->selected_device = ...;

        /* set the gpu_task so it's available in register_device_memory */
        task->dev_ptr->gpu_task = gpu_task;

        /* TODO: is this the right place to set the mask? */
        task->parsec_task.chore_mask = PARSEC_DEV_ALL;

        /* copy over the task class, because that's what we need */
        task->dev_ptr->task_class = *task->parsec_task.task_class;
#if defined(TTG_HAVE_PARSEC_DEV_BATCH)
        /* the device moves tasks of the same batch group together through its stages
         * and lets them compete for a single batch, see batch_match_cb */
        gpu_task->batch_key = task->tt->batch_class();
#endif  // defined(TTG_HAVE_PARSEC_DEV_BATCH)

        // first invocation of the coroutine to get the coroutine handle
        static_op(parsec_task);
      } else if (device_task_is_suspended(task)) {
        /* the task suspended in ttg::device::suspend() before selecting its inputs */
        static_op(parsec_task);
      } else {
        ttg::print_error(task->tt->get_name(), " : prepare_input called on task with assigned GPU task!");
        return PARSEC_HOOK_RETURN_ERROR;
      }

      if (device_task_is_suspended(task)) {
        /* come back later */
        return PARSEC_HOOK_RETURN_AGAIN;
      }

      /* when we come back here, the flows in gpu_task are set (see register_device_memory) */

      parsec_task_class_t& tc = task->dev_ptr->task_class;

      // input flows are set up during register_device_memory as part of the first invocation above
      for (int i = 0; i < MAX_PARAM_COUNT; ++i) {
        tc.in[i]  = gpu_task->flow[i];
        tc.out[i] = gpu_task->flow[i];
      }
      tc.nb_flows = MAX_PARAM_COUNT;

      /* set the device hint on the data */
      TT *tt = task->tt;
      if (tt->devicemap) {
        int parsec_dev;
        if constexpr (std::is_void_v<keyT>) {
          parsec_dev = detail::ttg_device_to_parsec_device(tt->devicemap());
        } else {
          parsec_dev = detail::ttg_device_to_parsec_device(tt->devicemap(task->key));
        }
        for (int i = 0; i < MAX_PARAM_COUNT; ++i) {
          /* only set on mutable data since we have exclusive access */
          if (tc.in[i] != nullptr && (tc.in[i]->flow_flags & PARSEC_FLOW_ACCESS_WRITE)) {
            parsec_data_t *data = parsec_task->data[i].data_in->original;
            /* only set the preferred device if the host has the latest copy
             * as otherwise we may end up with the wrong data if there is a newer
             * version on a different device. Also, keep fingers crossed. */
            if (data->owner_device == 0) {
              parsec_advise_data_on_device(data, parsec_dev, PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE);
            }
          }
        }
      }

      /* set the new task class that contains the flows */
      task->parsec_task.task_class = &task->dev_ptr->task_class;

      /* inputs are prepared, make sure PaRSEC does not call us again if the task is rescheduled */
      task->parsec_task.status = PARSEC_TASK_STATUS_HOOK;

      return PARSEC_HOOK_RETURN_DONE;
    }

    static parsec_hook_return_t device_static_op(parsec_task_t* parsec_task) {
      static_assert(derived_has_device_op());

      /* when we come in here we have a device assigned and are ready to go */

      task_t *task = (task_t*)parsec_task;

      /* the gpu_task is only released by PaRSEC if handed to
       * parsec_device_kernel_scheduler below, so release it if we return before */
      auto release_gpu_task = [task]() {
        if (nullptr != task->dev_ptr->gpu_task) {
          PARSEC_OBJ_RELEASE(task->dev_ptr->gpu_task);
          assert(nullptr == task->dev_ptr->gpu_task);
        }
      };

      if (nullptr == task->suspended_task_address) {
        /* short-cut in case the task returned immediately */
        release_gpu_task();
        return PARSEC_HOOK_RETURN_DONE;
      }

      // the state of the device task (coroutine or fiber)
      ttg::device::detail::device_task_state& dev_data = detail::device_state_of(task);

      parsec_gpu_task_t *gpu_task = task->dev_ptr->gpu_task;

      if (dev_data.state() == ttg::device::detail::TTG_DEVICE_CORO_WAIT_FINAL) {
        /* the device completed the task's work and handed it back to us (see
         * ttg::device::wait_final): finish the task here, on a worker. PaRSEC released
         * the device task, set up a new one, with no flows, so that the sends can request
         * pushouts, which add read-only flows to it (see copy_mark_pushout). */
        /* dev_ptr->gpu_task still points to the storage of the released device task */
        gpu_task = init_gpu_task(task);
        task->dev_ptr->gpu_task = gpu_task;
        /* the ring of the first pass is gone: the device may chain this task with others
         * waiting for a pushout, and device_static_submit then reads the head from here */
        task->dev_ptr->batch_ring_head = gpu_task;
        detail::parsec_ttg_caller = task;
        auto old_output_tls_ptr = task->tt->outputs_tls_ptr_accessor();
        task->tt->set_outputs_tls_ptr();
        detail::resume_device_task(task);
        task->tt->set_outputs_tls_ptr(old_output_tls_ptr);
        detail::parsec_ttg_caller = nullptr;
        assert(dev_data.state() == ttg::device::detail::TTG_DEVICE_CORO_SENDOUT ||
               dev_data.state() == ttg::device::detail::TTG_DEVICE_CORO_COMPLETE);
      }

      if (dev_data.state() == ttg::device::detail::TTG_DEVICE_CORO_SENDOUT) {
        /* check if any of the copies needs to be pushed out
         * if so, we need to push the task into the scheduler where the pushout can happen */
        if (gpu_task->pushout == 0) {
          release_gpu_task();
          return PARSEC_HOOK_RETURN_DONE;
        }
#if defined(TTG_HAVE_PARSEC_DEV_BATCH)
        /* The device moves the task only for its pushout: let it share a ring only with
         * other such tasks of this TT, never with tasks fresh off their select(), which a
         * ring headed by a task at SENDOUT would not resume (see device_static_submit). */
        gpu_task->batch_key = &task->tt->self;
#endif  // defined(TTG_HAVE_PARSEC_DEV_BATCH)
      }

      if (dev_data.state() == ttg::device::detail::TTG_DEVICE_CORO_COMPLETE) {
        /* the task returned immediately so we're done */
        release_gpu_task();
        return PARSEC_HOOK_RETURN_DONE;
      }

      parsec_device_gpu_module_t *device = (parsec_device_gpu_module_t*)task->parsec_task.selected_device;
      assert(NULL != device);

      task->dev_ptr->device = device;
      parsec_execution_stream_s *es = task->tt->world.impl().execution_stream();

      switch(device->super.type) {

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
        case PARSEC_DEV_CUDA:
          if constexpr (Space == ttg::ExecutionSpace::CUDA) {
            /* TODO: we need custom staging functions because PaRSEC looks at the
             *       task-class to determine the number of flows. */
            gpu_task->stage_in  = parsec_default_gpu_stage_in;
            gpu_task->stage_out = parsec_default_gpu_stage_out;
            return parsec_device_kernel_scheduler(&device->super, es, gpu_task);
          }
          break;
#endif
#if defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
        case PARSEC_DEV_HIP:
          if constexpr (Space == ttg::ExecutionSpace::HIP) {
            gpu_task->stage_in  = parsec_default_gpu_stage_in;
            gpu_task->stage_out = parsec_default_gpu_stage_out;
            return parsec_device_kernel_scheduler(&device->super, es, gpu_task);
          }
          break;
#endif // PARSEC_HAVE_DEV_HIP_SUPPORT
#if defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
        case PARSEC_DEV_LEVEL_ZERO:
          if constexpr (Space == ttg::ExecutionSpace::L0) {
            gpu_task->stage_in  = parsec_default_gpu_stage_in;
            gpu_task->stage_out = parsec_default_gpu_stage_out;
            return parsec_device_kernel_scheduler(&device->super, es, gpu_task);
          }
          break;
#endif // PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT
        default:
          break;
      }
      ttg::print_error(task->tt->get_name(), " : received mismatching device type ", (int)device->super.type, " from PaRSEC");
      ttg::abort();
      return PARSEC_HOOK_RETURN_DONE; // will not be reacehed
    }
#endif  // TTG_HAVE_DEVICE

    /* invoke the task body with the task's key and inputs; returns what the body returns */
    static decltype(auto) invoke_op_body(task_t *task) {
      ttT *baseobj = task->tt;
      derivedT *obj = static_cast<derivedT *>(baseobj);
      if constexpr (!ttg::meta::is_void_v<keyT> && !ttg::meta::is_empty_tuple_v<input_values_tuple_type>) {
        auto input = make_tuple_of_ref_from_array(task, std::make_index_sequence<numinvals>{});
        return baseobj->op(task->key, std::move(input), obj->output_terminals);
      } else if constexpr (!ttg::meta::is_void_v<keyT> && ttg::meta::is_empty_tuple_v<input_values_tuple_type>) {
        return baseobj->op(task->key, obj->output_terminals);
      } else if constexpr (ttg::meta::is_void_v<keyT> && !ttg::meta::is_empty_tuple_v<input_values_tuple_type>) {
        auto input = make_tuple_of_ref_from_array(task, std::make_index_sequence<numinvals>{});
        return baseobj->op(std::move(input), obj->output_terminals);
      } else {
        return baseobj->op(obj->output_terminals);
      }
    }

#if defined(TTG_HAVE_DEVICE_FIBERS)
    /* A device task body returning void runs as a fiber (see ttg/device/fiber.h) */
    static constexpr bool op_runs_as_fiber() {
      return derived_has_device_op() && std::is_void_v<decltype(invoke_op_body(std::declval<task_t *>()))>;
    }

    /* entry point of a device task's fiber; the task's inputs live on the fiber's stack */
    static void fiber_entry(void *arg) { invoke_op_body(static_cast<task_t *>(arg)); }
#endif  // TTG_HAVE_DEVICE_FIBERS

    static parsec_hook_return_t static_op(parsec_task_t *parsec_task) {

      task_t *task = (task_t*)parsec_task;
      void* suspended_task_address =
#ifdef TTG_HAVE_COROUTINE
        task->suspended_task_address;  // non-null = need to resume the task
#else  // TTG_HAVE_COROUTINE
        nullptr;
#endif // TTG_HAVE_COROUTINE
      //std::cout << "static_op: suspended_task_address " << suspended_task_address << std::endl;
      ttT *baseobj = task->tt;
      derivedT *obj = static_cast<derivedT *>(baseobj);
      if (suspended_task_address == nullptr) {  // task is a coroutine that has not started or an ordinary function

        if constexpr (!ttg::meta::is_void_v<keyT>)
          obj->trace(obj->get_world().rank(), ":", obj->get_name(), " : ", task->key, ": executing");
        else
          obj->trace(obj->get_world().rank(), ":", obj->get_name(), " : executing");
        assert(detail::parsec_ttg_caller == nullptr);
        detail::parsec_ttg_caller = static_cast<detail::parsec_ttg_task_base_t*>(task);

#if defined(TTG_HAVE_DEVICE_FIBERS)
        if constexpr (op_runs_as_fiber()) {
          /* run the body on its own stack until it suspends for the first time; like a
           * coroutine, it stays around (in state COMPLETE) if it returns right away */
          auto *fiber = ttg::device::detail::device_fiber::create(&fiber_entry, task);
          task->coroutine_id = ttg::TaskCoroutineID::DeviceFiber;
          task->suspended_task_address = suspended_task_address = fiber->address();
          fiber->resume();
        } else
#endif  // TTG_HAVE_DEVICE_FIBERS
        {
          TTG_PROCESS_TT_OP_RETURN(suspended_task_address, task->coroutine_id, invoke_op_body(task));
        }
        detail::parsec_ttg_caller = nullptr;
      }
      else {  // resume the suspended coroutine

#ifdef TTG_HAVE_COROUTINE
        assert(task->coroutine_id != ttg::TaskCoroutineID::Invalid);

#ifdef TTG_HAVE_DEVICE
        if (detail::is_device_task(task)) {
          assert(detail::parsec_ttg_caller == nullptr);
          detail::parsec_ttg_caller = static_cast<detail::parsec_ttg_task_base_t*>(task);
          // TODO: unify the outputs tls handling
          auto old_output_tls_ptr = task->tt->outputs_tls_ptr_accessor();
          task->tt->set_outputs_tls_ptr();
          detail::resume_device_task(task);
          if (detail::device_state_of(task).complete()) {
            detail::destroy_device_task(task);
            suspended_task_address = nullptr;
          }
          task->tt->set_outputs_tls_ptr(old_output_tls_ptr);
          detail::parsec_ttg_caller = nullptr;
        } else
#endif  // TTG_HAVE_DEVICE
      if (task->coroutine_id == ttg::TaskCoroutineID::ResumableTask) {
        auto ret = static_cast<ttg::resumable_task>(ttg::coroutine_handle<ttg::resumable_task_state>::from_address(suspended_task_address));
        assert(ret.ready());
        auto old_output_tls_ptr = task->tt->outputs_tls_ptr_accessor();
        task->tt->set_outputs_tls_ptr();
        ret.resume();
        if (ret.completed()) {
          ret.destroy();
          suspended_task_address = nullptr;
        }
        else { // not yet completed
          // leave suspended_task_address as is

          // right now can events are not properly implemented, we are only testing the workflow with dummy events
          // so mark the events finished manually, parsec will rerun this task again and it should complete the second time
          auto events = static_cast<ttg::resumable_task>(ttg::coroutine_handle<ttg::resumable_task_state>::from_address(suspended_task_address)).events();
          for (auto &event_ptr : events) {
            event_ptr->finish();
          }
          assert(ttg::coroutine_handle<ttg::resumable_task_state>::from_address(suspended_task_address).promise().ready());
        }
        task->tt->set_outputs_tls_ptr(old_output_tls_ptr);
        detail::parsec_ttg_caller = nullptr;
        task->suspended_task_address = suspended_task_address;
      }
      else
        ttg::abort();  // unrecognized task id
#else // TTG_HAVE_COROUTINE
      ttg::abort();  // should not happen
#endif  // TTG_HAVE_COROUTINE
      }
#ifdef TTG_HAVE_COROUTINE
      task->suspended_task_address = suspended_task_address;
#endif // TTG_HAVE_COROUTINE
      if (suspended_task_address == nullptr) {
        if constexpr (!ttg::meta::is_void_v<keyT>)
          obj->trace(obj->get_world().rank(), ":", obj->get_name(), " : ", task->key, ": done executing");
        else
          obj->trace(obj->get_world().rank(), ":", obj->get_name(), " : done executing");
      }

      return PARSEC_HOOK_RETURN_DONE;
    }

    static parsec_hook_return_t static_op_noarg(parsec_task_t *parsec_task) {
      task_t *task = static_cast<task_t*>(parsec_task);

      void* suspended_task_address =
#ifdef TTG_HAVE_COROUTINE
        task->suspended_task_address;  // non-null = need to resume the task
#else // TTG_HAVE_COROUTINE
        nullptr;
#endif // TTG_HAVE_COROUTINE
      if (suspended_task_address == nullptr) {  // task is a coroutine that has not started or an ordinary function
        ttT *baseobj = (ttT *)task->object_ptr;
        derivedT *obj = (derivedT *)task->object_ptr;
        assert(detail::parsec_ttg_caller == NULL);
        detail::parsec_ttg_caller = task;
        if constexpr (!ttg::meta::is_void_v<keyT>) {
          TTG_PROCESS_TT_OP_RETURN(suspended_task_address, task->coroutine_id, baseobj->op(task->key, obj->output_terminals));
        } else if constexpr (ttg::meta::is_void_v<keyT>) {
          TTG_PROCESS_TT_OP_RETURN(suspended_task_address, task->coroutine_id, baseobj->op(obj->output_terminals));
        } else  // unreachable
          ttg:: abort();
        detail::parsec_ttg_caller = NULL;
      }
      else {
#ifdef TTG_HAVE_COROUTINE
        auto ret = static_cast<ttg::resumable_task>(ttg::coroutine_handle<ttg::resumable_task_state>::from_address(suspended_task_address));
        assert(ret.ready());
        ret.resume();
        if (ret.completed()) {
          ret.destroy();
          suspended_task_address = nullptr;
        }
        else { // not yet completed
          // leave suspended_task_address as is
        }
#else  // TTG_HAVE_COROUTINE
        ttg::abort();  // should not happen
#endif // TTG_HAVE_COROUTINE
      }
      task->suspended_task_address = suspended_task_address;

      if (suspended_task_address) {
        ttg::abort();  // not yet implemented
        // see comments in static_op()
        return PARSEC_HOOK_RETURN_AGAIN;
      }
      else
        return PARSEC_HOOK_RETURN_DONE;
    }

    template <std::size_t i>
    static parsec_hook_return_t static_reducer_op(parsec_execution_stream_s *es, parsec_task_t *parsec_task) {
      using rtask_t = detail::reducer_task_t;
      using value_t = std::tuple_element_t<i, actual_input_tuple_type>;
      using edge_value_t = typename std::tuple_element_t<i, input_edges_type>::value_type;
      constexpr const bool val_is_void = ttg::meta::is_void_v<value_t>;
      constexpr const bool is_aggregator = !val_is_void && ttg::detail::is_aggregator_v<edge_value_t>;
      rtask_t *rtask = (rtask_t*)parsec_task;
      task_t *parent_task = static_cast<task_t*>(rtask->parent_task);
      ttT *baseobj = parent_task->tt;
      derivedT *obj = static_cast<derivedT *>(baseobj);

      auto& reducer = std::get<i>(baseobj->input_reducers);

      //std::cout << "static_reducer_op " << parent_task->key << std::endl;

      if constexpr (!ttg::meta::is_void_v<keyT>)
        obj->trace(obj->get_world().rank(), ":", obj->get_name(), " : ", parent_task->key, ": reducer executing");
      else
        obj->trace(obj->get_world().rank(), ":", obj->get_name(), " : reducer executing");

      /* the copy to reduce into */
      detail::ttg_data_copy_t *target_copy;
      target_copy = parent_task->copies[i];
      assert(val_is_void || nullptr != target_copy);
      auto &stream = parent_task->streams[i];
      assert(stream.reduce_count > 0);

      assert(detail::parsec_ttg_caller == NULL);
      detail::parsec_ttg_caller = rtask->parent_task;

      /* reduce_count is decremented and the goal is checked under the stream lock, under which
       * set_argstream_size and finalize_argstream change the goal: they cannot see a count of 0
       * while we still use the parent task, and exactly one of us releases it. Once the count hits 0
       * another thread may enqueue a new reducer task, and unless we release the parent task it may
       * be released elsewhere and freed, so we must not touch it after dropping the lock.
       * The first reducer has nothing to reduce: the first value was set directly. */
      bool reduce_next = !rtask->is_first;
      bool release;
      {
        detail::atomic_unique_lock lock(stream.reduce_copies_lock);
        while (true) {
          if (reduce_next) {
            if constexpr (!val_is_void) {
              /* values are enqueued before reduce_count is incremented, so there is one for each count */
              assert(!stream.reduce_copies.empty());
              detail::ttg_data_copy_t *source_copy = stream.reduce_copies.back();
              stream.reduce_copies.pop_back();
              lock.unlock();
              assert(target_copy->num_readers() == target_copy->mutable_tag);
              assert(source_copy->num_readers() > 0);
              if constexpr (is_aggregator) {
                edge_value_t *agg = reinterpret_cast<edge_value_t *>(target_copy->get_ptr());
                agg->add_value(*reinterpret_cast<std::decay_t<value_t> *>(source_copy->get_ptr()), source_copy);
                /* ownership of source_copy transfers into the aggregator; released when the
                 * aggregator itself is released (see complete_task_and_release) */
              } else {
                reducer(*reinterpret_cast<std::decay_t<value_t> *>(target_copy->get_ptr()),
                        *reinterpret_cast<std::decay_t<value_t> *>(source_copy->get_ptr()));
                detail::release_data_copy(source_copy);
              }
              lock.lock();
            } else {
              lock.unlock();
              reducer();  // invoke control reducer
              lock.lock();
            }
            ++stream.size;
            if constexpr (is_aggregator) {
              /* capped-batch aggregator: fork off every full chunk as soon as it completes, so the consumer
               * fires repeatedly instead of only once at the end (the final, possibly partial, chunk is
               * forked in release_stream_task once the goal is reached). We are the only reducer of this
               * stream, so nobody else touches parent_task->copies[i]. */
              const std::size_t goal = stream.goal.load(std::memory_order_relaxed);
              const std::size_t chunk_size = obj->aggregator_chunk_sizes[i];
              const bool chunked = (chunk_size != edge_value_t::undef_target) && (chunk_size < goal);
              if (chunked && stream.size < goal && (stream.size % chunk_size) == 0) {
                const std::size_t next_cap = std::min(chunk_size, goal - stream.size);
                lock.unlock();
                obj->template fork_aggregator_chunk<i>(parent_task, false, next_cap);
                /* parent_task->copies[i] now points at a freshly created aggregator; refresh our cached pointer */
                target_copy = parent_task->copies[i];
                lock.lock();
              }
            }
          }
          reduce_next = true;
          if (1 == stream.reduce_count.fetch_sub(1, std::memory_order_acq_rel)) break;
        }

        /* finalize_argstream sets goal to 1, so size may be larger than goal */
        const std::size_t goal = stream.goal.load(std::memory_order_relaxed);
        release = !stream.released && stream.size >= goal;
        stream.released |= release;

        /* trace before releasing the parent task: once released it may run to completion and be
         * destroyed on another thread, which invalidates parent_task->key */
        if constexpr (!ttg::meta::is_void_v<keyT>)
          obj->trace(obj->get_world().rank(), ":", obj->get_name(), " : ", parent_task->key, ": size ", stream.size,
                     " of ", goal, " release ", release, ": done executing");
        else
          obj->trace(obj->get_world().rank(), ":", obj->get_name(), " : size ", stream.size, " of ", goal,
                     " release ", release, ": done executing");
      }

      if (release) {
        baseobj->template release_stream_task<i>(parent_task);
      }

      detail::parsec_ttg_caller = NULL;

      return PARSEC_HOOK_RETURN_DONE;
    }


   protected:
    /// releases \c task once stream \c i has reached its goal; the caller has set the stream's \c released flag
    template <std::size_t i>
    void release_stream_task(task_t *task) {
      using value_t = std::tuple_element_t<i, actual_input_tuple_type>;
      if constexpr (!ttg::meta::is_void_v<value_t> && std::tuple_size_v<input_edges_type> > i) {
        using edge_value_t = typename std::tuple_element_t<i, input_edges_type>::value_type;
        if constexpr (ttg::detail::is_aggregator_v<edge_value_t>) {
          const std::size_t chunk_size = aggregator_chunk_sizes[i];
          if (chunk_size != edge_value_t::undef_target &&
              chunk_size < task->streams[i].goal.load(std::memory_order_relaxed)) {
            /* chunked aggregator: fork the final (possibly partial) chunk and tear down the task -- no more
             * values are coming for this key. task's memory may be freed by this call. */
            fork_aggregator_chunk<i>(task, true, 0);
            return;
          }
        }
      }
      if constexpr (!ttg::meta::is_void_v<value_t> && std::is_const_v<value_t>) {
        /* make the consumer task a reader if its input is const */
        task->copies[i]->reset_readers();
      }
      /* task may not be runnable yet because other inputs are missing, have release_task decide */
      task->remove_from_hash = true;
      release_task(task);
    }

    /// sets the goal of stream \c i of \c task, releasing the task if no reducer is active and the goal is reached
    template <std::size_t i>
    void set_stream_goal(task_t *task, std::size_t goal) {
      // The goal is changed under the stream lock, under which the reducer also decrements reduce_count
      // and checks for completion: either the reducer sees the new goal, or we see that no reducer is
      // active. reduce_count is not used as a lock: an increment without a queued value lets a running
      // reducer leave early while values arriving meanwhile assume that it still runs.
      auto &stream = task->streams[i];
      bool release;
      {
        detail::atomic_lock_guard lock(stream.reduce_copies_lock);
        stream.goal.store(goal, std::memory_order_relaxed);
        release = !stream.released && 0 == stream.reduce_count.load(std::memory_order_acquire) && stream.size >= goal;
        stream.released |= release;
      }
      if (release) {
        release_stream_task<i>(task);
      }
    }

    template <typename T>
    uint64_t unpack(T &obj, void *_bytes, uint64_t pos) {
      using dd_t = ttg::default_data_descriptor<ttg::meta::remove_cvr_t<T>>;
      uint64_t payload_size;
      if constexpr (!dd_t::serialize_size_is_const) {
        pos = ttg::default_data_descriptor<uint64_t>::unpack_payload(&payload_size, sizeof(uint64_t), pos, _bytes);
      } else {
        payload_size = dd_t::payload_size(&obj);
      }
      pos = dd_t::unpack_payload(&obj, payload_size, pos, _bytes);
      return pos;
    }

    template <typename T>
    uint64_t pack(T &obj, void *bytes, uint64_t pos, detail::ttg_data_copy_t *copy = nullptr) {
      using dd_t = ttg::default_data_descriptor<ttg::meta::remove_cvr_t<T>>;
      uint64_t payload_size = dd_t::payload_size(&obj);
      if constexpr (!dd_t::serialize_size_is_const) {
        pos = ttg::default_data_descriptor<uint64_t>::pack_payload(&payload_size, sizeof(uint64_t), pos, bytes);
      }
      pos = dd_t::pack_payload(&obj, payload_size, pos, bytes);
      return pos;
    }

    /* a message pulled with RMA (see detail::send_msg) */
    struct large_msg_fetch {
      std::unique_ptr<std::byte[]> buf;
      std::size_t size;
      TT *tt;
    };

    static int large_msg_fetched_cb(parsec_comm_engine_t *comm_engine, parsec_ce_mem_reg_handle_t lreg,
                                    ptrdiff_t ldispl, parsec_ce_mem_reg_handle_t rreg, ptrdiff_t rdispl, size_t size,
                                    int remote, void *cb_data) {
      parsec_ce.mem_unregister(&lreg);
      std::unique_ptr<large_msg_fetch> fetch(static_cast<large_msg_fetch *>(cb_data));
      TT *tt = fetch->tt;
      static_set_arg(fetch->buf.get(), fetch->size, tt);
      /* the fetch kept the taskpool from terminating until the message was processed */
      tt->world.impl().decrement_inflight_msg();
      return PARSEC_SUCCESS;
    }

    void fetch_large_msg(void *data, std::size_t size) {
      detail::msg_t *msg = static_cast<detail::msg_t *>(data);
      uint64_t pos = 0;
      uint64_t msg_size;
      std::memcpy(&msg_size, msg->bytes + pos, sizeof(msg_size));
      pos += sizeof(msg_size);
      int32_t rreg_size_i;
      std::memcpy(&rreg_size_i, msg->bytes + pos, sizeof(rreg_size_i));
      pos += sizeof(rreg_size_i);
      parsec_ce_mem_reg_handle_t rreg = static_cast<parsec_ce_mem_reg_handle_t>(msg->bytes + pos);
      pos += rreg_size_i;
      std::intptr_t fn_ptr;
      std::memcpy(&fn_ptr, msg->bytes + pos, sizeof(fn_ptr));
      pos += sizeof(fn_ptr);

      auto *fetch = new large_msg_fetch{std::make_unique_for_overwrite<std::byte[]>(msg_size), msg_size, this};
      parsec_ce_mem_reg_handle_t lreg;
      size_t lreg_size;
      parsec_ce.mem_register(fetch->buf.get(), PARSEC_MEM_TYPE_NONCONTIGUOUS, msg_size, parsec_datatype_int8_t, msg_size,
                             &lreg, &lreg_size);
      world.impl().increment_inflight_msg();
      parsec_ce_tag_t cbtag = reinterpret_cast<parsec_ce_tag_t>(&detail::get_remote_complete_cb);
      parsec_ce.get(&parsec_ce, lreg, 0, rreg, 0, msg_size, msg->tt_id.sender, &large_msg_fetched_cb, fetch, cbtag,
                    &fn_ptr, sizeof(std::intptr_t));
    }

    /* Upper bound of the payload of a message carrying `value` and `num_keys` keys like `key`
     * (as packed by set_arg_impl and broadcast_arg). */
    template <typename Value, typename Key>
    std::size_t msg_payload_bound(Value *value_ptr, bool inline_data, const Key &key, std::size_t num_keys) {
      using decvalueT = std::decay_t<Value>;
      std::size_t bound = 64; /* size prefixes, callback tag */
      if constexpr (ttg::has_split_metadata<decvalueT>::value) {
        ttg::SplitMetadataDescriptor<decvalueT> descr;
        auto metadata = descr.get_metadata(*const_cast<decvalueT *>(value_ptr));
        bound += sizeof(uint64_t) + ttg::default_data_descriptor<decltype(metadata)>::payload_size(&metadata);
        for (auto &&iov : descr.get_data(*const_cast<decvalueT *>(value_ptr))) {
          bound += inline_data ? iov.num_bytes : detail::iovec_header_bound;
        }
      } else {
        bound += sizeof(uint64_t) + ttg::default_data_descriptor<ttg::meta::remove_cvr_t<Value>>::payload_size(value_ptr);
        detail::foreach_parsec_data(*value_ptr, [&](parsec_data_t *data) {
          bound += inline_data ? data->nb_elts : detail::iovec_header_bound;
        });
      }
      if constexpr (!ttg::meta::is_void_v<Key>) {
        bound += num_keys * (sizeof(uint64_t) + ttg::default_data_descriptor<Key>::payload_size(&key));
      }
      return bound;
    }

    static void static_set_arg(void *data, std::size_t size, ttg::TTBase *bop) {
      assert(size >= sizeof(msg_header_t) &&
             "Trying to unpack as message that does not hold enough bytes to represent a single header");
      msg_header_t *hd = static_cast<msg_header_t *>(data);
      derivedT *obj = reinterpret_cast<derivedT *>(bop);
      switch (hd->fn_id) {
        case msg_header_t::MSG_SET_ARG: {
          if (0 <= hd->param_id) {
            assert(hd->param_id >= 0);
            assert(hd->param_id < obj->set_arg_from_msg_fcts.size());
            auto member = obj->set_arg_from_msg_fcts[hd->param_id];
            (obj->*member)(data, size);
          } else {
            // there is no good reason to have negative param ids
            ttg::abort();
          }
          break;
        }
        case msg_header_t::MSG_SET_ARGSTREAM_SIZE: {
          assert(hd->param_id >= 0);
          assert(hd->param_id < obj->set_argstream_size_from_msg_fcts.size());
          auto member = obj->set_argstream_size_from_msg_fcts[hd->param_id];
          (obj->*member)(data, size);
          break;
        }
        case msg_header_t::MSG_FINALIZE_ARGSTREAM_SIZE: {
          assert(hd->param_id >= 0);
          assert(hd->param_id < obj->finalize_argstream_from_msg_fcts.size());
          auto member = obj->finalize_argstream_from_msg_fcts[hd->param_id];
          (obj->*member)(data, size);
          break;
        }
        case msg_header_t::MSG_GET_FROM_PULL: {
          assert(hd->param_id >= 0);
          assert(hd->param_id < obj->get_from_pull_msg_fcts.size());
          auto member = obj->get_from_pull_msg_fcts[hd->param_id];
          (obj->*member)(data, size);
          break;
        }
        case msg_header_t::MSG_FETCH_LARGE: {
          obj->fetch_large_msg(data, size);
          break;
        }
        default:
          ttg::abort();
      }
    }

    /** Returns the memory pool of \c mempool owned by the calling thread */
    inline parsec_thread_mempool_t *get_thread_mempool(parsec_mempool_t &mempool) {
      auto &world_impl = world.impl();
      parsec_execution_stream_s *es = world_impl.execution_stream();
      int index = (es->virtual_process->vp_id * es->virtual_process->nb_cores + es->th_id);
      return &mempool.thread_mempools[index];
    }

    /** Returns the task memory pool owned by the calling thread */
    inline parsec_thread_mempool_t *get_task_mempool(void) {
      return get_thread_mempool(*mempools);
    }

    template <size_t i, typename valueT>
    void set_arg_from_msg_keylist(ttg::span<keyT> &&keylist, detail::ttg_data_copy_t *copy) {
      /* create a dummy task that holds the copy, which can be reused by others */
      task_t *dummy;
      parsec_execution_stream_s *es = world.impl().execution_stream();
      parsec_thread_mempool_t *mempool = get_task_mempool();
      dummy = new (parsec_thread_mempool_allocate(mempool)) task_t(mempool, &this->self, this);
      dummy->set_dummy(true);
      // TODO: do we need to copy static_stream_goal in dummy?

      /* set the received value as the dummy's only data */
      dummy->copies[0] = copy;

      /* We received the task on this world, so it's using the same taskpool */
      dummy->parsec_task.taskpool = world.impl().taskpool();

      /* save the current task and set the dummy task */
      auto parsec_ttg_caller_save = detail::parsec_ttg_caller;
      detail::parsec_ttg_caller = dummy;

      /* iterate over the keys and have them use the copy we made */
      parsec_task_t *task_ring = nullptr;
      for (auto &&key : keylist) {
        // copy-constructible? can broadcast to any number of keys
        if constexpr (std::is_copy_constructible_v<valueT>) {
          set_arg_local_impl<i>(key, *reinterpret_cast<valueT *>(copy->get_ptr()), copy, &task_ring);
        }
        else {
          // not copy-constructible? every key shares the received copy, as with a local broadcast:
          // with a copy passed in, set_arg_local_impl registers the copy and does not move from the value.
          // register_data_copy throws if a consumer needs a copy of its own.
          static_assert(!std::is_reference_v<valueT>);
          set_arg_local_impl<i>(key, std::move(*reinterpret_cast<valueT *>(copy->get_ptr())), copy, &task_ring);
        }
      }

      if (nullptr != task_ring) {
        auto &world_impl = world.impl();
        parsec_task_t *vp_task_ring[1] = { task_ring };
        __parsec_schedule_vp(world_impl.execution_stream(), vp_task_ring, 0);
      }

      /* restore the previous task */
      detail::parsec_ttg_caller = parsec_ttg_caller_save;

      /* release the dummy task; its PaRSEC header stays readable after destroy() */
      parsec_task_t *dummy_parsec_task = &dummy->parsec_task;
      complete_task_and_release(es, dummy_parsec_task);
      dummy->destroy();
      parsec_thread_mempool_free(mempool, dummy_parsec_task);
    }

    // there are 6 types of set_arg:
    // - case 1: nonvoid Key, complete Value type
    // - case 2: nonvoid Key, void Value, mixed (data+control) inputs
    // - case 3: nonvoid Key, void Value, no inputs
    // - case 4:    void Key, complete Value type
    // - case 5:    void Key, void Value, mixed (data+control) inputs
    // - case 6:    void Key, void Value, no inputs
    // implementation of these will be further split into "local-only" and global+local

    template <std::size_t i>
    void set_arg_from_msg(void *data, std::size_t size) {
      using valueT = std::tuple_element_t<i, actual_input_tuple_type>;
      using msg_t = detail::msg_t;
      msg_t *msg = static_cast<msg_t *>(data);
      if constexpr (!ttg::meta::is_void_v<keyT>) {
        /* unpack the keys */
        /* TODO: can we avoid copying all the keys?! */
        uint64_t pos = msg->tt_id.key_offset;
        uint64_t key_end_pos;
        std::vector<keyT> keylist;
        int num_keys = msg->tt_id.num_keys;
        keylist.reserve(num_keys);
        auto rank = world.rank();
        for (int k = 0; k < num_keys; ++k) {
          keyT key;
          pos = unpack(key, msg->bytes, pos);
          assert(keymap(key) == rank);
          keylist.push_back(std::move(key));
        }
        key_end_pos = pos;
        /* jump back to the beginning of the message to get the value */
        pos = 0;
        // case 1
        if constexpr (!ttg::meta::is_void_v<valueT>) {
          using decvalueT = std::decay_t<valueT>;
          int32_t num_iovecs = msg->tt_id.num_iovecs;
          //bool inline_data = msg->inline_data;
          detail::ttg_data_copy_t *copy;
          if constexpr (ttg::has_split_metadata<decvalueT>::value) {
            ttg::SplitMetadataDescriptor<decvalueT> descr;
            using metadata_t = decltype(descr.get_metadata(std::declval<decvalueT>()));

            /* unpack the metadata */
            metadata_t metadata;
            pos = unpack(metadata, msg->bytes, pos);

            //std::cout << "set_arg_from_msg splitmd num_iovecs " << num_iovecs << std::endl;

            copy = detail::create_new_datacopy(descr.create_from_metadata(metadata));
          } else if constexpr (!ttg::has_split_metadata<decvalueT>::value) {
            copy = detail::create_new_datacopy(decvalueT{});
            /* unpack the object, potentially discovering iovecs */
            pos = unpack(*static_cast<decvalueT *>(copy->get_ptr()), msg->bytes, pos);
          }

          if (num_iovecs == 0) {
            set_arg_from_msg_keylist<i, decvalueT>(ttg::span<keyT>(&keylist[0], num_keys), copy);
          } else {
            /* unpack the header and start the RMA transfers */

            /* get the remote rank */
            int remote = msg->tt_id.sender;
            assert(remote < world.size());

            auto &val = *static_cast<decvalueT *>(copy->get_ptr());

            bool inline_data = msg->tt_id.inline_data;

            int nv = 0;
            parsec_ce_tag_t cbtag;
            /* start the RMA transfers */
            auto create_activation_fn = [&]() {
              /* extract the callback tag */
              std::memcpy(&cbtag, msg->bytes + pos, sizeof(cbtag));
              pos += sizeof(cbtag);

              copy->add_ref(); // so we can safely decrement the readers in the activation
              /* create the value from the metadata */
              auto activation = new detail::rma_delayed_activate(
                  std::move(keylist), copy, num_iovecs, [this, &val](std::vector<keyT> &&keylist, detail::ttg_data_copy_t *copy) {
                    set_arg_from_msg_keylist<i, decvalueT>(keylist, copy);
                    this->world.impl().decrement_inflight_msg();
                    detail::foreach_parsec_data(val, [&](parsec_data_t* data){
                      /* decrement readers we incremented before the transfer */
                      parsec_atomic_fetch_dec_int32(&data->device_copies[data->owner_device]->readers);
                    });
                    copy->drop_ref();
                  });
              return activation;
            };
            auto read_inline_data = [&](auto&& iovec){
              /* unpack the data from the message */
              ++nv;
              std::memcpy(iovec.data, msg->bytes + pos, iovec.num_bytes);
              pos += iovec.num_bytes;
            };
            auto handle_iovec_fn = [&](auto&& iovec, auto activation) {
              using ActivationT = std::decay_t<decltype(*activation)>;

              ++nv;
              parsec_ce_mem_reg_handle_t rreg;
              int32_t rreg_size_i;
              std::memcpy(&rreg_size_i, msg->bytes + pos, sizeof(rreg_size_i));
              pos += sizeof(rreg_size_i);
              rreg = static_cast<parsec_ce_mem_reg_handle_t>(msg->bytes + pos);
              pos += rreg_size_i;
              // std::intptr_t *fn_ptr = reinterpret_cast<std::intptr_t *>(msg->bytes + pos);
              // pos += sizeof(*fn_ptr);
              std::intptr_t fn_ptr;
              std::memcpy(&fn_ptr, msg->bytes + pos, sizeof(fn_ptr));
              pos += sizeof(fn_ptr);

              /* register the local memory */
              parsec_ce_mem_reg_handle_t lreg;
              size_t lreg_size;
              parsec_ce.mem_register(iovec.data, PARSEC_MEM_TYPE_NONCONTIGUOUS, iovec.num_bytes, parsec_datatype_int8_t,
                                     iovec.num_bytes, &lreg, &lreg_size);
              world.impl().increment_inflight_msg();
              /* TODO: PaRSEC should treat the remote callback as a tag, not a function pointer! */
              //std::cout << "set_arg_from_msg: get rreg " << rreg << " remote " << remote << std::endl;
              parsec_ce.get(&parsec_ce, lreg, 0, rreg, 0, iovec.num_bytes, remote,
                            &detail::get_complete_cb<ActivationT>, activation,
                            /*world.impl().parsec_ttg_rma_tag()*/
                            cbtag, &fn_ptr, sizeof(std::intptr_t));
            };
            /* make sure all buffers are properly allocated */
            ttg::detail::buffer_apply(val, [&]<typename T, typename A>(const ttg::Buffer<T, A>& b){
              /* cast away const */
              auto& buffer = const_cast<ttg::Buffer<T, A>&>(b);
              /* remember which device we used last time */
              static auto last_device = ttg::device::Device{0, Space};
              ttg::device::Device device;
              if (inline_data || !world.impl().mpi_support(Space))  {
                device = ttg::device::Device::host(); // have to allocate on host
              } else if (!keylist.empty() && devicemap) {
                device = devicemap(keylist[0]); // pick a device we know will use the data
              } else {
                device = last_device; // use the previously used device
              }
              // remember where we started so we can cycle through all devices once
              auto start_device = device;
              do {
                /* try to allocate on any device */
                try {
                  buffer.allocate_on(device);
                  buffer.set_owner_device(device);
                  break;
                } catch (const std::bad_alloc&) {
                  device = device.cycle();
                  if (device == start_device) {
                    /* make sure we have memory on the host */
                    buffer.allocate_on(ttg::device::Device::host());
                    break; // failed to find a device that works
                  }
                  last_device = device;
                }
              } while(true);
            });

            /* kick off transfers */
            if constexpr (ttg::has_split_metadata<decvalueT>::value) {
              ttg::SplitMetadataDescriptor<decvalueT> descr;
              if (inline_data) {
                for (auto&& iov : descr.get_data(val)) {
                  read_inline_data(iov);
                }
              } else {
                auto activation = create_activation_fn();
                for (auto&& iov : descr.get_data(val)) {
                  handle_iovec_fn(iov, activation);
                }
              }
            } else if constexpr (!ttg::has_split_metadata<decvalueT>::value) {
              if (inline_data) {
                detail::foreach_parsec_data(val, [&](parsec_data_t* data){
                  read_inline_data(ttg::iovec{data->nb_elts, data->device_copies[data->owner_device]->device_private});
                });
              } else {
                auto activation = create_activation_fn();
                detail::foreach_parsec_data(val, [&](parsec_data_t* data){
                  parsec_atomic_fetch_inc_int32(&data->device_copies[data->owner_device]->readers);
                  handle_iovec_fn(ttg::iovec{data->nb_elts, data->device_copies[data->owner_device]->device_private}, activation);
                });
              }
            }

            assert(num_iovecs == nv);
            assert(size == (key_end_pos + sizeof(msg_header_t)));

            if (inline_data) {
              set_arg_from_msg_keylist<i, decvalueT>(ttg::span<keyT>(&keylist[0], num_keys), copy);
            }
          }
          // case 2 and 3
        } else if constexpr (!ttg::meta::is_void_v<keyT> && std::is_void_v<valueT>) {
          for (auto &&key : keylist) {
            set_arg<i, keyT, ttg::Void>(key, ttg::Void{});
          }
        }
        // case 4
      } else if constexpr (ttg::meta::is_void_v<keyT> && !std::is_void_v<valueT>) {
        using decvalueT = std::decay_t<valueT>;
        decvalueT val;
        /* TODO: handle split-metadata case as with non-void keys */
        unpack(val, msg->bytes, 0);
        set_arg<i, keyT, valueT>(std::move(val));
        // case 5 and 6
      } else if constexpr (ttg::meta::is_void_v<keyT> && std::is_void_v<valueT>) {
        set_arg<i, keyT, ttg::Void>(ttg::Void{});
      } else {  // unreachable
        ttg::abort();
      }
    }

    template <std::size_t i>
    void finalize_argstream_from_msg(void *data, std::size_t size) {
      using msg_t = detail::msg_t;
      msg_t *msg = static_cast<msg_t *>(data);
      if constexpr (!ttg::meta::is_void_v<keyT>) {
        /* unpack the key */
        uint64_t pos = 0;
        auto rank = world.rank();
        keyT key;
        pos = unpack(key, msg->bytes, pos);
        assert(keymap(key) == rank);
        finalize_argstream<i>(key);
      } else {
        auto rank = world.rank();
        assert(keymap() == rank);
        finalize_argstream<i>();
      }
    }

    template <std::size_t i>
    void argstream_set_size_from_msg(void *data, std::size_t size) {
      using msg_t = detail::msg_t;
      auto msg = static_cast<msg_t *>(data);
      uint64_t pos = 0;
      if constexpr (!ttg::meta::is_void_v<keyT>) {
        /* unpack the key */
        auto rank = world.rank();
        keyT key;
        pos = unpack(key, msg->bytes, pos);
        assert(keymap(key) == rank);
        std::size_t argstream_size;
        pos = unpack(argstream_size, msg->bytes, pos);
        set_argstream_size<i>(key, argstream_size);
      } else {
        auto rank = world.rank();
        assert(keymap() == rank);
        std::size_t argstream_size;
        pos = unpack(argstream_size, msg->bytes, pos);
        set_argstream_size<i>(argstream_size);
      }
    }

    template <std::size_t i>
    void get_from_pull_msg(void *data, std::size_t size) {
      using msg_t = detail::msg_t;
      msg_t *msg = static_cast<msg_t *>(data);
      auto &in = std::get<i>(input_terminals);
      if constexpr (!ttg::meta::is_void_v<keyT>) {
        /* unpack the key */
        uint64_t pos = 0;
        keyT key;
        pos = unpack(key, msg->bytes, pos);
        set_arg<i>(key, (in.container).get(key));
      }
    }

    template <std::size_t i, typename Key, typename Value>
    std::enable_if_t<!ttg::meta::is_void_v<Key> && !std::is_void_v<std::decay_t<Value>>, void> set_arg_local(
        const Key &key, Value &&value) {
      set_arg_local_impl<i>(key, std::forward<Value>(value));
    }

    template <std::size_t i, typename Key = keyT, typename Value>
    std::enable_if_t<ttg::meta::is_void_v<Key> && !std::is_void_v<std::decay_t<Value>>, void> set_arg_local(
        Value &&value) {
      set_arg_local_impl<i>(ttg::Void{}, std::forward<Value>(value));
    }

    template <std::size_t i, typename Key, typename Value>
    std::enable_if_t<!ttg::meta::is_void_v<Key> && !std::is_void_v<std::decay_t<Value>>, void> set_arg_local(
        const Key &key, const Value &value) {
      set_arg_local_impl<i>(key, value);
    }

    template <std::size_t i, typename Key = keyT, typename Value>
    std::enable_if_t<ttg::meta::is_void_v<Key> && !std::is_void_v<std::decay_t<Value>>, void> set_arg_local(
        const Value &value) {
      set_arg_local_impl<i>(ttg::Void{}, value);
    }

    template <std::size_t i, typename Key = keyT, typename Value>
    std::enable_if_t<ttg::meta::is_void_v<Key> && !std::is_void_v<std::decay_t<Value>>, void> set_arg_local(
        std::shared_ptr<const Value> &valueptr) {
      set_arg_local_impl<i>(ttg::Void{}, *valueptr);
    }

    template <typename Key>
    task_t *create_new_task(const Key &key) {
      constexpr const bool keyT_is_Void = ttg::meta::is_void_v<keyT>;
      auto &world_impl = world.impl();
      task_t *newtask;
      parsec_thread_mempool_t *mempool = get_task_mempool();
      char *taskobj = (char *)parsec_thread_mempool_allocate(mempool);
      int32_t priority = 0;
      if constexpr (!keyT_is_Void) {
        priority = priomap(key);
        /* placement-new the task */
        newtask = new (taskobj) task_t(key, mempool, &this->self, world_impl.taskpool(), this, priority);
      } else {
        priority = priomap();
        /* placement-new the task */
        newtask = new (taskobj) task_t(mempool, &this->self, world_impl.taskpool(), this, priority);
      }

      for (int i = 0; i < static_stream_goal.size(); ++i) {
        newtask->streams[i].goal = static_stream_goal[i];
      }

      ttg::trace(world.rank(), ":", get_name(), " : ", key, ": creating task");
      return newtask;
    }


    /* Ensures inpute_reducers_taskclass[I] exists for every aggregator input, by piggy-backing on the
     * same lazy task-class creation that set_input_reducer() performs for a real streaming reducer. */
    template <std::size_t I, std::size_t... Is>
    void setup_aggregator_reducer_taskclasses(std::index_sequence<I, Is...>) {
      using edge_value_type = typename std::tuple_element_t<I, input_edges_type>::value_type;
      if constexpr (ttg::detail::is_aggregator_v<edge_value_type>) {
        using elem_type = typename edge_value_type::decay_value_type;
        set_input_reducer<I>([](elem_type &, const elem_type &) {
          ttg::abort();  // never invoked: aggregator inputs are drained by add_value, not a reducer
        });
      }
      if constexpr (sizeof...(Is) > 0) {
        setup_aggregator_reducer_taskclasses(std::index_sequence<Is...>());
      }
    }

    template <std::size_t i>
    detail::reducer_task_t *create_new_reducer_task(task_t *task, bool is_first) {
      /* make sure we can reuse the existing memory pool and don't have to create a new one */
      static_assert(sizeof(task_t) >= sizeof(detail::reducer_task_t));
      constexpr const bool keyT_is_Void = ttg::meta::is_void_v<keyT>;
      auto &world_impl = world.impl();
      detail::reducer_task_t *newtask;
      parsec_thread_mempool_t *mempool = get_task_mempool();
      char *taskobj = (char *)parsec_thread_mempool_allocate(mempool);
      // use the priority of the task we stream into
      int32_t priority = 0;
      if constexpr (!keyT_is_Void) {
        priority = priomap(task->key);
        ttg::trace(world.rank(), ":", get_name(), " : ", task->key, ": creating reducer task");
      } else {
        priority = priomap();
        ttg::trace(world.rank(), ":", get_name(), ": creating reducer task");
      }
      /* placement-new the task */
      newtask = new (taskobj) detail::reducer_task_t(task, mempool, inpute_reducers_taskclass[i],
                                                     world_impl.taskpool(), priority, is_first);

      return newtask;
    }

    /* Detaches the just-completed chunk of an aggregator input from parent_task and hands it to a freshly
     * scheduled fork task_t, which runs the TT's op() body against exactly that chunk (with
     * Aggregator::is_final() reflecting whether it's the last one). If !is_final, parent_task gets a fresh
     * (empty) Aggregator to keep accumulating the next chunk; if is_final, parent_task is removed from the
     * hash table and its memory is returned to the mempool (mirroring the "dummy task" pattern used
     * elsewhere for tasks that never go through the normal PaRSEC schedule/execute/complete pipeline).
     *
     * Precondition: numins == 1 (enforced by a static_assert above), so there are no other ("shared")
     * inputs to worry about sharing across forks -- the aggregator is the task's only input. A TT that
     * needs to combine per-chunk results should send each chunk's partial result (using is_final() to know
     * when it's the last one) to a separate, ordinary reducer instead; see tests/unit/aggregator.cc.
     */
    template <std::size_t i>
    void fork_aggregator_chunk(task_t *parent_task, bool is_final, std::size_t next_chunk_cap) {
      using aggregator_t = typename std::tuple_element_t<i, input_edges_type>::value_type;

      auto atomic_copy_ref = std::atomic_ref<detail::ttg_data_copy_t*>(parent_task->copies[i]);
      detail::ttg_data_copy_t *new_copy = nullptr;
      if (!is_final) {
        /* fresh aggregator for the next chunk; only used as a value collector, so a bare constructor
         * with the (bounded) capacity hint is enough -- no need to re-derive the per-key target */
        aggregator_t fresh_agg(next_chunk_cap);
        new_copy = detail::create_new_datacopy(std::move(fresh_agg));
        new_copy->mark_mutable();
      }
      detail::ttg_data_copy_t *chunk_copy = atomic_copy_ref.exchange(new_copy, std::memory_order_release);
      assert(chunk_copy != nullptr);
      reinterpret_cast<aggregator_t *>(chunk_copy->get_ptr())->set_final(is_final);

      auto &world_impl = world.impl();
      task_t *fork_task = create_new_task(parent_task->key);
      world_impl.increment_created();
      fork_task->copies[i] = chunk_copy;
      /* this task never goes through the hash table; it's already fully "ready" */
      fork_task->remove_from_hash = false;
      release_task(fork_task);

      if (is_final) {
        parsec_execution_stream_t *es = world_impl.execution_stream();
        parsec_hash_table_remove(&tasks_table, parent_task->pkey());
        /* the PaRSEC header stays readable after destroy() */
        parsec_task_t *parent_parsec_task = &parent_task->parsec_task;
        complete_task_and_release(es, parent_parsec_task);
        parent_task->destroy();
        /* the task may have been allocated by another thread: return it to its owning thread mempool */
        parsec_mempool_free(mempools, parent_parsec_task);
        /* parent_task was counted as "created" when first set up (the same code path used for any
         * multi-input task), but -- unlike a normal task -- it never runs through the scheduler, so it
         * never decrements that count on its own; balance it out here now that it's truly done. */
        world_impl.decrement_created();
      }
    }

    // Used to set the i'th argument
    template <std::size_t i, typename Key, typename Value>
    void set_arg_local_impl(const Key &key, Value &&value, detail::ttg_data_copy_t *copy_in = nullptr,
                            parsec_task_t **task_ring = nullptr) {
      using valueT = std::tuple_element_t<i, input_values_full_tuple_type>;
      constexpr const bool input_is_const = std::is_const_v<std::tuple_element_t<i, input_args_type>>;
      constexpr const bool valueT_is_Void = ttg::meta::is_void_v<valueT>;
      constexpr const bool keyT_is_Void = ttg::meta::is_void_v<Key>;


      ttg::trace(world.rank(), ":", get_name(), " : ", key, ": received value for argument : ", i);

      parsec_key_t hk = 0;
      if constexpr (!keyT_is_Void) {
        hk = reinterpret_cast<parsec_key_t>(&key);
        assert(keymap(key) == world.rank());
      }

      task_t *task;
      auto &world_impl = world.impl();
      auto &reducer = std::get<i>(input_reducers);
      auto is_aggregator_check = [&]() {
        if constexpr (valueT_is_Void) return false;
        else return ttg::detail::is_aggregator_v<typename std::tuple_element_t<i, input_edges_type>::value_type>;
      };
      constexpr bool is_aggregator = is_aggregator_check();
      bool release = false;
      bool remove_from_hash = true;
#if defined(PARSEC_PROF_GRAPHER)
      bool discover_task = true;
#endif
      bool get_pull_data = false;
      bool has_lock = false;
      /* If we have only one input and no reducer/aggregator on that input we can skip the hash table */
      if (numins > 1 || reducer || is_aggregator) {
        has_lock = true;
        parsec_hash_table_lock_bucket(&tasks_table, hk);
        if (nullptr == (task = (task_t *)parsec_hash_table_nolock_find(&tasks_table, hk))) {
          task = create_new_task(key);
          world_impl.increment_created();
          parsec_hash_table_nolock_insert(&tasks_table, &task->tt_ht_item);
          get_pull_data = !is_lazy_pull();
          if( world_impl.dag_profiling() ) {
#if defined(PARSEC_PROF_GRAPHER)
            parsec_prof_grapher_task(&task->parsec_task, world_impl.execution_stream()->th_id, 0,
                                     key_hash(make_key(task->parsec_task.taskpool, task->parsec_task.locals), nullptr));
#endif
          }
        } else if (!reducer && !is_aggregator && numins == (task->in_data_count + 1)) {
          /* remove while we have the lock */
          parsec_hash_table_nolock_remove(&tasks_table, hk);
          remove_from_hash = false;
        }
        /* if we have a reducer/aggregator, we need to hold on to the lock for just a little longer */
        if (!reducer && !is_aggregator) {
          parsec_hash_table_unlock_bucket(&tasks_table, hk);
          has_lock = false;
        }
      } else {
        task = create_new_task(key);
        world_impl.increment_created();
        remove_from_hash = false;
        if( world_impl.dag_profiling() ) {
#if defined(PARSEC_PROF_GRAPHER)
          parsec_prof_grapher_task(&task->parsec_task, world_impl.execution_stream()->th_id, 0,
                                   key_hash(make_key(task->parsec_task.taskpool, task->parsec_task.locals), nullptr));
#endif
        }
      }

      if( world_impl.dag_profiling() ) {
#if defined(PARSEC_PROF_GRAPHER)
        if(NULL != detail::parsec_ttg_caller && !detail::parsec_ttg_caller->is_dummy()) {
          int orig_index = detail::find_index_of_copy_in_task(detail::parsec_ttg_caller, &value);
          char orig_str[32];
          char dest_str[32];
          if(orig_index >= 0) {
            snprintf(orig_str, 32, "%d", orig_index);
          } else {
            strncpy(orig_str, "_", 32);
          }
          snprintf(dest_str, 32, "%lu", i);
          parsec_flow_t orig{ .name = orig_str, .sym_type = PARSEC_SYM_INOUT, .flow_flags = PARSEC_FLOW_ACCESS_RW,
                              .flow_index = 0, .flow_datatype_mask = ~0 };
          parsec_flow_t dest{ .name = dest_str, .sym_type = PARSEC_SYM_INOUT, .flow_flags = PARSEC_FLOW_ACCESS_RW,
                              .flow_index = 0, .flow_datatype_mask = ~0 };
          parsec_prof_grapher_dep(&detail::parsec_ttg_caller->parsec_task, &task->parsec_task, discover_task ? 1 : 0, &orig, &dest);
        }
#endif
      }

      auto get_copy_fn = [&](detail::parsec_ttg_task_base_t *task, auto&& value, bool is_const){
        detail::ttg_data_copy_t *copy = copy_in;
        if (nullptr == copy && nullptr != detail::parsec_ttg_caller) {
          copy = detail::find_copy_in_task(detail::parsec_ttg_caller, &value);
        }
        if (nullptr != copy) {
          /* retain the data copy */
          copy = detail::register_data_copy<valueT>(copy, task, is_const);
        } else {
          /* create a new copy */
          copy = detail::create_new_datacopy(std::forward<Value>(value));
          if (!is_const) {
            copy->mark_mutable();
          }
        }
        return copy;
      };

      if constexpr (is_aggregator) {
        // aggregating input: accumulate the received value into this key's Aggregator, firing once
        // the (possibly per-key) target size is reached. Reuses the same lock-free single-consumer
        // drain (reduce_copies/reducer_task_t) as a plain streaming reducer -- see static_reducer_op.
        using aggregator_t = typename std::tuple_element_t<i, input_edges_type>::value_type;
        if constexpr (!valueT_is_Void) {
          if (nullptr == task->copies[i]) {
            /* first value for this key: create the aggregator and fix its target size */
            auto &factory = std::get<i>(aggregator_factories);
            aggregator_t agg = factory(key);
            std::size_t target = agg.target();
            detail::ttg_data_copy_t *agg_copy = detail::create_new_datacopy(std::move(agg));
            agg_copy->mark_mutable();
            task->copies[i] = agg_copy;
            detail::atomic_lock_guard lock(task->streams[i].reduce_copies_lock);
            task->streams[i].goal.store(target, std::memory_order_relaxed);
            task->streams[i].size = 0;
            task->streams[i].reduce_count.store(0, std::memory_order_relaxed);
            task->streams[i].released = false;
          }
          /* unlock the bucket, not needed anymore -- the queue + atomic counter below take over */
          parsec_hash_table_unlock_bucket(&tasks_table, hk);

          /* aggregated values are always read-only */
          detail::ttg_data_copy_t *val_copy = get_copy_fn(task, std::forward<Value>(value), /* is_const = */ true);
          {
            detail::atomic_lock_guard lock(task->streams[i].reduce_copies_lock);
            task->streams[i].reduce_copies.push_back(val_copy);
          }
          std::size_t c = task->streams[i].reduce_count.fetch_add(1, std::memory_order_release);
          if (0 == c) {
            /* we are responsible for creating the drain task */
            detail::reducer_task_t *agg_task = create_new_reducer_task<i>(task, false);
            agg_task->release_task(agg_task);
          }
        } else {
          parsec_hash_table_unlock_bucket(&tasks_table, hk);
        }
      } else if (reducer && 1 != task->streams[i].goal.load(std::memory_order_relaxed)) {
        // is this a streaming input? reduce the received value
        auto submit_reducer_task = [&](auto *parent_task){
          /* check if we need to create a task */
          std::size_t c = parent_task->streams[i].reduce_count.fetch_add(1, std::memory_order_release);
          //std::cout << "submit_reducer_task " << key << " c " << c << std::endl;
          if (0 == c) {
            /* we are responsible for creating the reduction task */
            detail::reducer_task_t *reduce_task;
            reduce_task = create_new_reducer_task<i>(parent_task, false);
            reduce_task->release_task(reduce_task); // release immediately
          }
        };

        if constexpr (!ttg::meta::is_void_v<valueT>) {  // for data values
          // have a value already? if not, set, otherwise reduce
          detail::ttg_data_copy_t *copy = nullptr;
          if (nullptr == (copy = task->copies[i])) {
            using decay_valueT = std::decay_t<valueT>;

            /* first input value, create a task and bind it to the copy */
            //std::cout << "Creating new reducer task for " << key << std::endl;
            detail::reducer_task_t *reduce_task;
            reduce_task = create_new_reducer_task<i>(task, true);

            /* protected by the bucket lock, and by the stream lock against set_argstream_size */
            {
              detail::atomic_lock_guard lock(task->streams[i].reduce_copies_lock);
              task->streams[i].size = 1;
              task->streams[i].reduce_count.store(1, std::memory_order_relaxed);
            }

            /* get the copy to use as input for this task */
            detail::ttg_data_copy_t *copy = get_copy_fn(reduce_task, std::forward<Value>(value), false);

            /* put the copy into the task */
            task->copies[i] = copy;

            /* release the task if we're not deferred
             * TODO: can we delay that until we get the second value?
             */
            if (copy->get_next_task() != &reduce_task->parsec_task) {
              reduce_task->release_task(reduce_task);
            }

            /* now we can unlock the bucket */
            parsec_hash_table_unlock_bucket(&tasks_table, hk);
          } else {
            /* unlock the bucket, the lock is not needed anymore */
            parsec_hash_table_unlock_bucket(&tasks_table, hk);

            /* get the copy to use as input for this task */
            detail::ttg_data_copy_t *copy = get_copy_fn(task, std::forward<Value>(value), true);

            /* enqueue the data copy to be reduced */
            {
              detail::atomic_lock_guard lock(task->streams[i].reduce_copies_lock);
              task->streams[i].reduce_copies.push_back(copy);
            }
            submit_reducer_task(task);
          }
        } else {
          /* unlock the bucket, the lock is not needed anymore */
          parsec_hash_table_unlock_bucket(&tasks_table, hk);
          /* submit reducer for void values to handle side effects */
          submit_reducer_task(task);
        }
        //if (release) {
        //  parsec_hash_table_nolock_remove(&tasks_table, hk);
        //  remove_from_hash = false;
        //}
        //parsec_hash_table_unlock_bucket(&tasks_table, hk);
      } else {
        /* unlock the bucket, the lock is not needed anymore */
        if (has_lock) {
          parsec_hash_table_unlock_bucket(&tasks_table, hk);
        }
        /* whether the task needs to be deferred or not */
        if constexpr (!valueT_is_Void) {
          if (nullptr != task->copies[i]) {
            ttg::print_error(get_name(), " : ", key, ": error argument is already set : ", i);
            throw std::logic_error("bad set arg");
          }

          /* get the copy to use as input for this task */
          detail::ttg_data_copy_t *copy = get_copy_fn(task, std::forward<Value>(value), input_is_const);

          /* if we registered as a writer and were the first to register with this copy
           * we need to defer the release of this task to give other tasks a chance to
           * make a copy of the original data */
          release = (copy->get_next_task() != &task->parsec_task);
          task->copies[i] = copy;
        } else {
          release = true;
        }
      }
      task->remove_from_hash = remove_from_hash;
      if (release) {
        release_task(task, task_ring);
      }
      /* if not pulling lazily, pull the data here */
      if constexpr (!ttg::meta::is_void_v<keyT>) {
        if (get_pull_data) {
          invoke_pull_terminals(std::make_index_sequence<std::tuple_size_v<input_values_tuple_type>>{}, task->key, task);
        }
      }
    }

    bool check_constraints(task_t *task) {
      bool constrained = false;
      if (constraints_check.size() > 0) {
        if constexpr (ttg::meta::is_void_v<keyT>) {
          constrained = !constraints_check[0]();
        } else {
          constrained = !constraints_check[0](task->key);
        }
      }
      if (constrained) {
        // store the task so we can later access it once it is released
        parsec_hash_table_insert(&task_constraint_table, &task->tt_ht_item);
      }
      return !constrained;
    }

    template<typename Key = keyT>
    std::enable_if_t<ttg::meta::is_void_v<Key>, void> release_constraint(std::size_t cid) {
      // check the next constraint, if any
      assert(cid < constraints_check.size());
      bool release = true;
      for (std::size_t i = cid+1; i < constraints_check.size(); i++) {
        if (!constraints_check[i]()) {
          release = false;
          break;
        }
      }
      if (release) {
        // no constraint blocked us
        task_t *task;
        parsec_key_t hk = 0;
        task = (task_t*)parsec_hash_table_remove(&task_constraint_table, hk);
        assert(task != nullptr);
        auto &world_impl = world.impl();
        parsec_execution_stream_t *es = world_impl.execution_stream();
        parsec_task_t *vp_task_rings[1] = { &task->parsec_task };
        __parsec_schedule_vp(es, vp_task_rings, 0);
      }
    }

    template<typename Key = keyT>
    std::enable_if_t<!ttg::meta::is_void_v<Key>, void> release_constraint(std::size_t cid, const std::span<Key>& keys) {
      assert(cid < constraints_check.size());
      parsec_task_t *task_ring = nullptr;
      for (auto& key : keys) {
        task_t *task;
        bool release = true;
        for (std::size_t i = cid+1; i < constraints_check.size(); i++) {
          if (!constraints_check[i](key)) {
            release = false;
            break;
          }
        }

        if (release) {
          // no constraint blocked this task, so go ahead and release
          auto hk = reinterpret_cast<parsec_key_t>(&key);
          task = (task_t*)parsec_hash_table_remove(&task_constraint_table, hk);
          assert(task != nullptr);
          if (task_ring == nullptr) {
            /* the first task is set directly */
            task_ring = &task->parsec_task;
          } else {
            /* push into the ring */
            parsec_list_item_ring_push_sorted(&task_ring->super, &task->parsec_task.super,
                                              offsetof(parsec_task_t, priority));
          }
        }
      }
      if (nullptr != task_ring) {
        auto &world_impl = world.impl();
        parsec_execution_stream_t *es = world_impl.execution_stream();
        parsec_task_t *vp_task_rings[1] = { task_ring };
        __parsec_schedule_vp(es, vp_task_rings, 0);
      }
    }

    void release_task(task_t *task,
                      parsec_task_t **task_ring = nullptr) {
      constexpr const bool keyT_is_Void = ttg::meta::is_void_v<keyT>;

      /* if remove_from_hash == false, someone has already removed the task from the hash table
       * so we know that the task is ready, no need to do atomic increments here */
      bool is_ready = !task->remove_from_hash;
      int32_t count;
      if (is_ready) {
        count = numins;
      } else {
        count = parsec_atomic_fetch_inc_int32(&task->in_data_count) + 1;
        assert(count <= self.dependencies_goal);
      }

      auto &world_impl = world.impl();
      ttT *baseobj = task->tt;

      if (count == numins) {
        parsec_execution_stream_t *es = world_impl.execution_stream();
        parsec_key_t hk = task->pkey();
        if (tracing()) {
          if constexpr (!keyT_is_Void) {
            ttg::trace(world.rank(), ":", get_name(), " : ", task->key, ": submitting task for op ");
          } else {
            ttg::trace(world.rank(), ":", get_name(), ": submitting task for op ");
          }
        }
        if (task->remove_from_hash) parsec_hash_table_remove(&tasks_table, hk);

        if (check_constraints(task)) {
          if (nullptr == task_ring) {
            parsec_task_t *vp_task_rings[1] = { &task->parsec_task };
            __parsec_schedule_vp(es, vp_task_rings, 0);
          } else if (*task_ring == nullptr) {
            /* the first task is set directly */
            *task_ring = &task->parsec_task;
          } else {
            /* push into the ring */
            parsec_list_item_ring_push_sorted(&(*task_ring)->super, &task->parsec_task.super,
                                              offsetof(parsec_task_t, priority));
          }
        }
      } else if constexpr (!ttg::meta::is_void_v<keyT>) {
        if ((baseobj->num_pullins + count == numins) && baseobj->is_lazy_pull()) {
          /* lazily pull the pull terminal data */
          baseobj->invoke_pull_terminals(std::make_index_sequence<std::tuple_size_v<input_values_tuple_type>>{}, task->key, task);
        }
      }
    }

    // cases 1+2
    template <std::size_t i, typename Key, typename Value>
    std::enable_if_t<!ttg::meta::is_void_v<Key> && !std::is_void_v<std::decay_t<Value>>, void> set_arg(const Key &key,
                                                                                                       Value &&value) {
      set_arg_impl<i>(key, std::forward<Value>(value));
    }

    // cases 4+5+6
    template <std::size_t i, typename Key, typename Value>
    std::enable_if_t<ttg::meta::is_void_v<Key> && !std::is_void_v<std::decay_t<Value>>, void> set_arg(Value &&value) {
      set_arg_impl<i>(ttg::Void{}, std::forward<Value>(value));
    }

    template <std::size_t i, typename Key = keyT>
    std::enable_if_t<ttg::meta::is_void_v<Key>, void> set_arg() {
      set_arg_impl<i>(ttg::Void{}, ttg::Void{});
    }

    // case 3
    template <std::size_t i, typename Key>
    std::enable_if_t<!ttg::meta::is_void_v<Key>, void> set_arg(const Key &key) {
      set_arg_impl<i>(key, ttg::Void{});
    }

    template<typename Value, typename Key>
    bool can_inline_data(Value* value_ptr, detail::ttg_data_copy_t *copy, const Key& key, std::size_t num_keys) {
      if constexpr (derived_has_device_op()) {
        /* don't inline if data is possibly on the device */
        return false;
      }
      /* non-device data */
      using decvalueT = std::decay_t<Value>;
      bool inline_data = false;
      /* check whether to send data in inline */
      std::size_t iov_size = 0;
      std::size_t metadata_size = 0;
      if constexpr (ttg::has_split_metadata<std::decay_t<Value>>::value) {
        ttg::SplitMetadataDescriptor<decvalueT> descr;
        auto iovs = descr.get_data(*const_cast<decvalueT *>(value_ptr));
        iov_size = std::accumulate(iovs.begin(), iovs.end(), 0,
                                    [](std::size_t s, auto& iov){ return s + iov.num_bytes; });
        auto metadata = descr.get_metadata(*const_cast<decvalueT *>(value_ptr));
        metadata_size = ttg::default_data_descriptor<decltype(metadata)>::payload_size(&metadata);
      } else {
        /* TODO: how can we query the iovecs of the buffers here without actually packing the data? */
        metadata_size = ttg::default_data_descriptor<ttg::meta::remove_cvr_t<Value>>::payload_size(value_ptr);
        detail::foreach_parsec_data(*value_ptr, [&](parsec_data_t* data){ iov_size += data->nb_elts; });
      }
      /* key is packed at the end */
      std::size_t key_pack_size = ttg::default_data_descriptor<Key>::payload_size(&key);
      std::size_t pack_size = key_pack_size + metadata_size + iov_size;
      if (pack_size < detail::max_inline_size) {
        inline_data = true;
      }
      return inline_data;
    }

    // Used to set the i'th argument
    template <std::size_t i, typename Key, typename Value>
    void set_arg_impl(const Key &key, Value &&value, detail::ttg_data_copy_t *copy_in = nullptr) {
      int owner;
      using decvalueT = std::decay_t<Value>;
      using norefvalueT = std::remove_reference_t<Value>;
      norefvalueT *value_ptr = &value;

#if defined(PARSEC_PROF_TRACE) && defined(PARSEC_TTG_PROFILE_BACKEND)
      if(world.impl().profiling()) {
        parsec_profiling_ts_trace(world.impl().parsec_ttg_profile_backend_set_arg_start, 0, 0, NULL);
      }
#endif

      if constexpr (!ttg::meta::is_void_v<Key>)
        owner = keymap(key);
      else
        owner = keymap();
      if (owner == world.rank()) {
        if constexpr (!ttg::meta::is_void_v<keyT>)
          set_arg_local_impl<i>(key, std::forward<Value>(value), copy_in);
        else
          set_arg_local_impl<i>(ttg::Void{}, std::forward<Value>(value), copy_in);
#if defined(PARSEC_PROF_TRACE) && defined(PARSEC_TTG_PROFILE_BACKEND)
          if(world.impl().profiling()) {
            parsec_profiling_ts_trace(world.impl().parsec_ttg_profile_backend_set_arg_end, 0, 0, NULL);
          }
#endif
        return;
      }
      // the target task is remote. Pack the information and send it to
      // the corresponding peer.
      // TODO do we need to copy value?
      using msg_t = detail::msg_t;
      auto &world_impl = world.impl();
      uint64_t pos = 0;
      int num_iovecs = 0;
      std::size_t msg_capacity = msg_t::max_payload_size;
      if constexpr (!ttg::meta::is_void_v<decvalueT>) {
        msg_capacity = std::max(msg_capacity,
                                msg_payload_bound(value_ptr, can_inline_data(value_ptr, copy_in, key, 1), key, 1));
      }
      detail::msg_ptr_t msg = detail::make_msg(msg_capacity, get_instance_id(), world_impl.taskpool()->taskpool_id,
                                               msg_header_t::MSG_SET_ARG, i, world_impl.rank(), 1);

      if constexpr (!ttg::meta::is_void_v<decvalueT>) {

        detail::ttg_data_copy_t *copy = copy_in;
        /* make sure we have a data copy to register with */
        if (nullptr == copy) {
          copy = detail::find_copy_in_task(detail::parsec_ttg_caller, value_ptr);
          if (nullptr == copy) {
            // We need to create a copy for this data, as it does not exist yet.
            copy = detail::create_new_datacopy(std::forward<Value>(value));
            // use the new value from here on out
            value_ptr = static_cast<norefvalueT*>(copy->get_ptr());
          }
        }

        bool inline_data = can_inline_data(value_ptr, copy, key, 1);
        msg->tt_id.inline_data = inline_data;

        auto write_header_fn = [&]() {
          if (!inline_data) {
            /* TODO: at the moment, the tag argument to parsec_ce.get() is treated as a
            * raw function pointer instead of a preregistered AM tag, so play that game.
            * Once this is fixed in PaRSEC we need to use parsec_ttg_rma_tag instead! */
            parsec_ce_tag_t cbtag = reinterpret_cast<parsec_ce_tag_t>(&detail::get_remote_complete_cb);
            std::memcpy(msg->bytes + pos, &cbtag, sizeof(cbtag));
            pos += sizeof(cbtag);
          }
        };
        auto handle_iovec_fn = [&](auto&& iovec, parsec_data_copy_t *device_copy = nullptr) {

          if (inline_data) {
            /* inline data is packed right after the tt_id in the message */
            std::memcpy(msg->bytes + pos, iovec.data, iovec.num_bytes);
            pos += iovec.num_bytes;
          } else {

            /**
             * register the generic iovecs and pack the registration handles
             * memory layout: [<lreg_size, lreg, release_cb_ptr>, ...]
             */
            copy = detail::register_data_copy<decvalueT>(copy, nullptr, true);
            parsec_ce_mem_reg_handle_t lreg;
            size_t lreg_size;
            /* TODO: only register once when we can broadcast the data! */
            parsec_ce.mem_register(iovec.data, PARSEC_MEM_TYPE_NONCONTIGUOUS, iovec.num_bytes, parsec_datatype_int8_t,
                                   iovec.num_bytes, &lreg, &lreg_size);
            auto lreg_ptr = std::shared_ptr<void>{lreg, [device_copy](void *ptr) {
                                                    parsec_ce_mem_reg_handle_t memreg = (parsec_ce_mem_reg_handle_t)ptr;
                                                    parsec_ce.mem_unregister(&memreg);
                                                    if (device_copy != nullptr) {
                                                      /* remove a reader */
                                                      parsec_atomic_fetch_sub_int32(&device_copy->readers, 1);
                                                    }
                                                  }};
            int32_t lreg_size_i = lreg_size;
            std::memcpy(msg->bytes + pos, &lreg_size_i, sizeof(lreg_size_i));
            pos += sizeof(lreg_size_i);
            std::memcpy(msg->bytes + pos, lreg, lreg_size);
            pos += lreg_size;
            //std::cout << "set_arg_impl lreg " << lreg << std::endl;
            /* TODO: can we avoid the extra indirection of going through std::function? */
            std::function<void(void)> *fn = new std::function<void(void)>([=]() mutable {
              /* shared_ptr of value and registration captured by value so resetting
              * them here will eventually release the memory/registration */
              lreg_ptr.reset();
              detail::release_data_copy(copy);
            });
            std::intptr_t fn_ptr{reinterpret_cast<std::intptr_t>(fn)};
            std::memcpy(msg->bytes + pos, &fn_ptr, sizeof(fn_ptr));
            pos += sizeof(fn_ptr);
          }
        };

        if constexpr (ttg::has_split_metadata<std::decay_t<Value>>::value) {
          ttg::SplitMetadataDescriptor<decvalueT> descr;
          auto iovs = descr.get_data(*const_cast<decvalueT *>(value_ptr));
          num_iovecs = std::distance(std::begin(iovs), std::end(iovs));
          /* pack the metadata */
          auto metadata = descr.get_metadata(*const_cast<decvalueT *>(value_ptr));
          pos = pack(metadata, msg->bytes, pos);
          //std::cout << "set_arg_impl splitmd num_iovecs " << num_iovecs << std::endl;
          write_header_fn();
          for (auto&& iov : iovs) {
            handle_iovec_fn(iov);
          }
        } else if constexpr (!ttg::has_split_metadata<std::decay_t<Value>>::value) {
          /* serialize the object */
          pos = pack(*value_ptr, msg->bytes, pos, copy);
          detail::foreach_parsec_data(value, [&](parsec_data_t *data){ ++num_iovecs; });
          //std::cout << "POST pack num_iovecs " << num_iovecs << std::endl;
          /* handle any iovecs contained in it */
          write_header_fn();
          detail::foreach_parsec_data(value, [&](parsec_data_t *data){
            int device = 0;
            parsec_data_copy_t* device_copy = nullptr;
            if (world.impl().mpi_support(Space) && Space != ttg::ExecutionSpace::Host) {
              /* Try to find a device that is not the host and has the latest version. */
              std::tie(device, device_copy) = detail::find_device_copy(data);
            }
            handle_iovec_fn(ttg::iovec{data->nb_elts, data->device_copies[device]->device_private},
                            device_copy);
          });
        }

        msg->tt_id.num_iovecs = num_iovecs;
      }

      /* pack the key */
      msg->tt_id.num_keys = 0;
      msg->tt_id.key_offset = pos;
      if constexpr (!ttg::meta::is_void_v<Key>) {
        size_t tmppos = pack(key, msg->bytes, pos);
        pos = tmppos;
        msg->tt_id.num_keys = 1;
      }

      parsec_taskpool_t *tp = world_impl.taskpool();
      tp->tdm.module->outgoing_message_start(tp, owner, NULL);
      tp->tdm.module->outgoing_message_pack(tp, owner, NULL, NULL, 0);
      //std::cout << "set_arg_impl send_am owner " << owner << " sender " << msg->tt_id.sender << std::endl;
      detail::send_msg(world_impl.parsec_ttg_tag(), owner, msg.get(), sizeof(msg_header_t) + pos);
#if defined(PARSEC_PROF_TRACE) && defined(PARSEC_TTG_PROFILE_BACKEND)
      if(world.impl().profiling()) {
        parsec_profiling_ts_trace(world.impl().parsec_ttg_profile_backend_set_arg_end, 0, 0, NULL);
      }
#endif
#if defined(PARSEC_PROF_GRAPHER)
      if(NULL != detail::parsec_ttg_caller && !detail::parsec_ttg_caller->is_dummy()) {
        int orig_index = detail::find_index_of_copy_in_task(detail::parsec_ttg_caller, value_ptr);
        char orig_str[32];
        char dest_str[32];
        if(orig_index >= 0) {
          snprintf(orig_str, 32, "%d", orig_index);
        } else {
          strncpy(orig_str, "_", 32);
        }
        snprintf(dest_str, 32, "%lu", i);
        parsec_flow_t orig{ .name = orig_str, .sym_type = PARSEC_SYM_INOUT, .flow_flags = PARSEC_FLOW_ACCESS_RW,
                            .flow_index = 0, .flow_datatype_mask = ~0 };
        parsec_flow_t dest{ .name = dest_str, .sym_type = PARSEC_SYM_INOUT, .flow_flags = PARSEC_FLOW_ACCESS_RW,
                            .flow_index = 0, .flow_datatype_mask = ~0 };
        task_t *task = create_new_task(key);
        parsec_prof_grapher_dep(&detail::parsec_ttg_caller->parsec_task, &task->parsec_task, 0, &orig, &dest);
        delete task;
      }
#endif
    }

    template <int i, typename Iterator, typename Value>
    void broadcast_arg_local(Iterator &&begin, Iterator &&end, const Value &value) {
#if defined(PARSEC_PROF_TRACE) && defined(PARSEC_TTG_PROFILE_BACKEND)
      if(world.impl().profiling()) {
        parsec_profiling_ts_trace(world.impl().parsec_ttg_profile_backend_bcast_arg_start, 0, 0, NULL);
      }
#endif
      parsec_task_t *task_ring = nullptr;
      detail::ttg_data_copy_t *copy = nullptr;
      if (nullptr != detail::parsec_ttg_caller) {
        copy = detail::find_copy_in_task(detail::parsec_ttg_caller, &value);
      }

      for (auto it = begin; it != end; ++it) {
        set_arg_local_impl<i>(*it, value, copy, &task_ring);
      }
      /* submit all ready tasks at once */
      if (nullptr != task_ring) {
        parsec_task_t *vp_task_ring[1] = { task_ring };
        __parsec_schedule_vp(world.impl().execution_stream(), vp_task_ring, 0);
      }
#if defined(PARSEC_PROF_TRACE) && defined(PARSEC_TTG_PROFILE_BACKEND)
      if(world.impl().profiling()) {
        parsec_profiling_ts_trace(world.impl().parsec_ttg_profile_backend_set_arg_end, 0, 0, NULL);
      }
#endif
    }

    template <std::size_t i, typename Key, typename Value>
    std::enable_if_t<!ttg::meta::is_void_v<Key> && !std::is_void_v<std::decay_t<Value>>,
                     void>
    broadcast_arg(const ttg::span<const Key> &keylist, const Value &value) {
      using valueT = std::tuple_element_t<i, input_values_full_tuple_type>;
      /* the TT's world, not a copy of the default one: copying a World touches a shared
       * reference count, which all threads sending contend on */
      auto &world = this->world;
      auto np = world.size();
      int rank = world.rank();
      uint64_t pos = 0;
      bool have_remote = (np > 1) &&
                         keylist.end() != std::find_if(keylist.begin(), keylist.end(),
                                                       [&](const Key &key) { return keymap(key) != rank; });

      if (have_remote) {
        using decvalueT = std::decay_t<Value>;

        /* sort the input key list by owner and check whether there are remote keys */
        std::vector<Key> keylist_sorted(keylist.begin(), keylist.end());
        std::sort(keylist_sorted.begin(), keylist_sorted.end(), [&](const Key &a, const Key &b) mutable {
          int rank_a = keymap(a);
          int rank_b = keymap(b);
          // sort so that the keys for my rank are first, rank+1 next, ..., wrapping around to 0
          int pos_a = (rank_a + np - rank) % np;
          int pos_b = (rank_b + np - rank) % np;
          return pos_a < pos_b;
        });

        /* Assuming there are no local keys, will be updated while iterating over the keys */
        auto local_begin = keylist_sorted.end();
        auto local_end = keylist_sorted.end();

        int32_t num_iovs = 0;

        detail::ttg_data_copy_t *copy;
        copy = detail::find_copy_in_task(detail::parsec_ttg_caller, &value);
        assert(nullptr != copy);

        using msg_t = detail::msg_t;
        auto &world_impl = world.impl();
        /* check if we inline the data */
        /* TODO: this assumes the worst case: that all keys are packed at once (i.e., go to the same remote). Can we do better?*/
        bool inline_data = can_inline_data(&value, copy, keylist_sorted[0], keylist_sorted.size());
        /* The keys of an owner are split across messages of at most max_payload_size. If the value
         * (with a key) does not fit into one, the message holds all keys and is pulled with RMA. */
        std::size_t msg_capacity = msg_t::max_payload_size;
        if (msg_payload_bound(&value, inline_data, keylist_sorted[0], 1) > msg_t::max_payload_size) {
          msg_capacity = msg_payload_bound(&value, inline_data, keylist_sorted[0], keylist_sorted.size());
        }
        detail::msg_ptr_t msg = detail::make_msg(msg_capacity, get_instance_id(), world_impl.taskpool()->taskpool_id,
                                                 msg_header_t::MSG_SET_ARG, i, world_impl.rank());
        msg->tt_id.inline_data = inline_data;

        std::vector<std::pair<int32_t, std::shared_ptr<void>>> memregs;
        auto write_iov_header = [&](){
          if (!inline_data) {
            /* TODO: at the moment, the tag argument to parsec_ce.get() is treated as a
              * raw function pointer instead of a preregistered AM tag, so play that game.
              * Once this is fixed in PaRSEC we need to use parsec_ttg_rma_tag instead! */
            parsec_ce_tag_t cbtag = reinterpret_cast<parsec_ce_tag_t>(&detail::get_remote_complete_cb);
            std::memcpy(msg->bytes + pos, &cbtag, sizeof(cbtag));
            pos += sizeof(cbtag);
          }
        };
        auto handle_iov_fn = [&](auto&& iovec, parsec_data_copy_t *device_copy = nullptr){
          if (inline_data) {
            /* inline data is packed right after the tt_id in the message */
            std::memcpy(msg->bytes + pos, iovec.data, iovec.num_bytes);
            pos += iovec.num_bytes;
          } else {
            parsec_ce_mem_reg_handle_t lreg;
            size_t lreg_size;
            parsec_ce.mem_register(iovec.data, PARSEC_MEM_TYPE_NONCONTIGUOUS, iovec.num_bytes, parsec_datatype_int8_t,
                                   iovec.num_bytes, &lreg, &lreg_size);
            /* TODO: use a static function for deregistration here? */
            memregs.push_back(
              std::make_pair(static_cast<int32_t>(lreg_size),
                             /* TODO: this assumes that parsec_ce_mem_reg_handle_t is void* */
                             std::shared_ptr<void>{lreg,
                                                  [device_copy](void *ptr) {
                                                    parsec_ce_mem_reg_handle_t memreg =
                                                        (parsec_ce_mem_reg_handle_t)ptr;
                                                    //std::cout << "broadcast_arg memunreg lreg " << memreg << std::endl;
                                                    parsec_ce.mem_unregister(&memreg);
                                                    if (device_copy != nullptr) {
                                                      /* remove a reader */
                                                      parsec_atomic_fetch_sub_int32(&device_copy->readers, 1);
                                                    }
                                                  }})
            );
            //std::cout << "broadcast_arg memreg lreg " << lreg << std::endl;
          }
        };

        if constexpr (ttg::has_split_metadata<std::decay_t<Value>>::value) {
          ttg::SplitMetadataDescriptor<decvalueT> descr;
          /* pack the metadata */
          auto metadata = descr.get_metadata(value);
          pos = pack(metadata, msg->bytes, pos);
          auto iovs = descr.get_data(*const_cast<decvalueT *>(&value));
          num_iovs = std::distance(std::begin(iovs), std::end(iovs));
          memregs.reserve(num_iovs);
          write_iov_header();
          for (auto &&iov : iovs) {
            handle_iov_fn(iov);
          }
          //std::cout << "broadcast_arg splitmd num_iovecs " << num_iovs << std::endl;
        } else if constexpr (!ttg::has_split_metadata<std::decay_t<Value>>::value) {
          /* serialize the object once */
          pos = pack(value, msg->bytes, pos, copy);
          detail::foreach_parsec_data(value, [&](parsec_data_t *data){ ++num_iovs; });
          memregs.reserve(num_iovs);
          write_iov_header();
          detail::foreach_parsec_data(value, [&](parsec_data_t *data){
            int device = 0;
            parsec_data_copy_t* device_copy = nullptr;
            if (world.impl().mpi_support(Space) && Space != ttg::ExecutionSpace::Host) {
              /* Try to find a device that is not the host and has the latest version. */
              std::tie(device, device_copy) = detail::find_device_copy(data);
            }
            handle_iov_fn(ttg::iovec{data->nb_elts,
                                     data->device_copies[device]->device_private},
                          device_copy);
          });
        }

        msg->tt_id.num_iovecs = num_iovs;

        std::size_t save_pos = pos;

        parsec_taskpool_t *tp = world_impl.taskpool();
        for (auto it = keylist_sorted.begin(); it < keylist_sorted.end(); /* increment done inline */) {

          auto owner = keymap(*it);
          if (owner == rank) {
            local_begin = it;
            /* find first non-local key */
            local_end =
                std::find_if_not(++it, keylist_sorted.end(), [&](const Key &key) { return keymap(key) == rank; });
            it = local_end;
            continue;
          }

          /* rewind the buffer and start packing a new set of memregs and keys */
          pos = save_pos;
          /**
           * pack the registration handles
           * memory layout: [<lreg_size, lreg, lreg_fn>, ...]
           * NOTE: we need to pack these for every receiver to ensure correct ref-counting of the registration
           */
          if (!inline_data) {
            for (int idx = 0; idx < num_iovs; ++idx) {
              // auto [lreg_size, lreg_ptr] = memregs[idx];
              int32_t lreg_size;
              std::shared_ptr<void> lreg_ptr;
              std::tie(lreg_size, lreg_ptr) = memregs[idx];
              std::memcpy(msg->bytes + pos, &lreg_size, sizeof(lreg_size));
              pos += sizeof(lreg_size);
              std::memcpy(msg->bytes + pos, lreg_ptr.get(), lreg_size);
              pos += lreg_size;
              //std::cout << "broadcast_arg lreg_ptr " << lreg_ptr.get() << std::endl;
              /* mark another reader on the copy */
              copy = detail::register_data_copy<valueT>(copy, nullptr, true);
              /* create a function that will be invoked upon RMA completion at the target */
              std::function<void(void)> *fn = new std::function<void(void)>([=]() mutable {
                /* shared_ptr of value and registration captured by value so resetting
                  * them here will eventually release the memory/registration */
                lreg_ptr.reset();
                detail::release_data_copy(copy);
              });
              std::intptr_t fn_ptr{reinterpret_cast<std::intptr_t>(fn)};
              std::memcpy(msg->bytes + pos, &fn_ptr, sizeof(fn_ptr));
              pos += sizeof(fn_ptr);
            }
          }

          /* mark the beginning of the keys */
          msg->tt_id.key_offset = pos;

          /* pack the keys for this owner, as many as fit into the message: the remaining keys of
           * this owner go into further messages (the loop comes back here with the same owner) */
          int num_keys = 0;
          do {
            const std::size_t key_size = sizeof(uint64_t) + ttg::default_data_descriptor<Key>::payload_size(&*it);
            if (num_keys > 0 && pos + key_size > msg_capacity) break;
            if (pos + key_size > msg_capacity) {
              throw std::runtime_error("broadcast_arg: a key does not fit into a message");
            }
            ++num_keys;
            pos = pack(*it, msg->bytes, pos);
            ++it;
          } while (it < keylist_sorted.end() && keymap(*it) == owner);
          msg->tt_id.num_keys = num_keys;

          tp->tdm.module->outgoing_message_start(tp, owner, NULL);
          tp->tdm.module->outgoing_message_pack(tp, owner, NULL, NULL, 0);
          //std::cout << "broadcast_arg send_am owner " << owner << std::endl;
          detail::send_msg(world_impl.parsec_ttg_tag(), owner, msg.get(), sizeof(msg_header_t) + pos);
        }
        /* handle local keys */
        broadcast_arg_local<i>(local_begin, local_end, value);
      } else {
        /* handle local keys */
        broadcast_arg_local<i>(keylist.begin(), keylist.end(), value);
      }
    }

    // Used by invoke to set all arguments associated with a task
    // Is: index sequence of elements in args
    // Js: index sequence of input terminals to set
    template <typename Key, typename... Ts, size_t... Is, size_t... Js>
    std::enable_if_t<ttg::meta::is_none_void_v<Key>, void> set_args(std::index_sequence<Is...>,
                                                                    std::index_sequence<Js...>, const Key &key,
                                                                    const std::tuple<Ts...> &args) {
      static_assert(sizeof...(Js) == sizeof...(Is));
      constexpr size_t js[] = {Js...};
      int junk[] = {0, (set_arg<js[Is]>(key, TT::get<Is>(args)), 0)...};
      junk[0]++;
    }

    // Used by invoke to set all arguments associated with a task
    // Is: index sequence of input terminals to set
    template <typename Key, typename... Ts, size_t... Is>
    std::enable_if_t<ttg::meta::is_none_void_v<Key>, void> set_args(std::index_sequence<Is...> is, const Key &key,
                                                                    const std::tuple<Ts...> &args) {
      set_args(std::index_sequence_for<Ts...>{}, is, key, args);
    }

    // Used by invoke to set all arguments associated with a task
    // Is: index sequence of elements in args
    // Js: index sequence of input terminals to set
    template <typename Key = keyT, typename... Ts, size_t... Is, size_t... Js>
    std::enable_if_t<ttg::meta::is_void_v<Key>, void> set_args(std::index_sequence<Is...>, std::index_sequence<Js...>,
                                                               const std::tuple<Ts...> &args) {
      static_assert(sizeof...(Js) == sizeof...(Is));
      constexpr size_t js[] = {Js...};
      int junk[] = {0, (set_arg<js[Is], void>(TT::get<Is>(args)), 0)...};
      junk[0]++;
    }

    // Used by invoke to set all arguments associated with a task
    // Is: index sequence of input terminals to set
    template <typename Key = keyT, typename... Ts, size_t... Is>
    std::enable_if_t<ttg::meta::is_void_v<Key>, void> set_args(std::index_sequence<Is...> is,
                                                               const std::tuple<Ts...> &args) {
      set_args(std::index_sequence_for<Ts...>{}, is, args);
    }

   public:
    /// sets the default stream size for input \c i
    /// \param size positive integer that specifies the default stream size
    template <std::size_t i>
    void set_static_argstream_size(std::size_t size) {
      assert(std::get<i>(input_reducers) && "TT::set_static_argstream_size called on nonstreaming input terminal");
      assert(size > 0 && "TT::set_static_argstream_size(key,size) called with size=0");

      this->trace(world.rank(), ":", get_name(), ": setting global stream size for terminal ", i);

      // Check if stream is already bounded
      if (static_stream_goal[i] < std::numeric_limits<std::size_t>::max()) {
        ttg::print_error(world.rank(), ":", get_name(), " : error stream is already bounded : ", i);
        throw std::runtime_error("TT::set_static_argstream_size called for a bounded stream");
      }

      static_stream_goal[i] = size;
    }

    /// sets stream size for input \c i
    /// \param size positive integer that specifies the stream size
    /// \param key the task identifier that expects this number of inputs in the streaming terminal
    template <std::size_t i, typename Key>
    std::enable_if_t<!ttg::meta::is_void_v<Key>, void> set_argstream_size(const Key &key, std::size_t size) {
      // preconditions
      assert(std::get<i>(input_reducers) && "TT::set_argstream_size called on nonstreaming input terminal");
      assert(size > 0 && "TT::set_argstream_size(key,size) called with size=0");

      // body
      const auto owner = keymap(key);
      if (owner != world.rank()) {
        ttg::trace(world.rank(), ":", get_name(), ":", key, " : forwarding stream size for terminal ", i);
        using msg_t = detail::msg_t;
        auto &world_impl = world.impl();
        uint64_t pos = 0;
        std::unique_ptr<msg_t> msg = std::make_unique<msg_t>(get_instance_id(), world_impl.taskpool()->taskpool_id,
                                                             msg_header_t::MSG_SET_ARGSTREAM_SIZE, i,
                                                             world_impl.rank(), 1);
        /* pack the key */
        pos = pack(key, msg->bytes, pos);
        pos = pack(size, msg->bytes, pos);
        parsec_taskpool_t *tp = world_impl.taskpool();
        tp->tdm.module->outgoing_message_start(tp, owner, NULL);
        tp->tdm.module->outgoing_message_pack(tp, owner, NULL, NULL, 0);
        parsec_ce.send_am(&parsec_ce, world_impl.parsec_ttg_tag(), owner, static_cast<void *>(msg.get()),
                          sizeof(msg_header_t) + pos);
      } else {
        ttg::trace(world.rank(), ":", get_name(), ":", key, " : setting stream size to ", size, " for terminal ", i);

        auto hk = reinterpret_cast<parsec_key_t>(&key);
        task_t *task;
        parsec_hash_table_lock_bucket(&tasks_table, hk);
        if (nullptr == (task = (task_t *)parsec_hash_table_nolock_find(&tasks_table, hk))) {
          task = create_new_task(key);
          world.impl().increment_created();
          parsec_hash_table_nolock_insert(&tasks_table, &task->tt_ht_item);
          if( world.impl().dag_profiling() ) {
#if defined(PARSEC_PROF_GRAPHER)
            parsec_prof_grapher_task(&task->parsec_task, world.impl().execution_stream()->th_id, 0, *(uintptr_t*)&(task->parsec_task.locals[0]));
#endif
          }
        }
        parsec_hash_table_unlock_bucket(&tasks_table, hk);

        // TODO: Unfriendly implementation, cannot check if stream is already bounded
        // TODO: Unfriendly implementation, cannot check if stream has been finalized already

        // commit changes
        set_stream_goal<i>(task, size);
      }
    }

    /// sets stream size for input \c i
    /// \param size positive integer that specifies the stream size
    template <std::size_t i, typename Key = keyT>
    std::enable_if_t<ttg::meta::is_void_v<Key>, void> set_argstream_size(std::size_t size) {
      // preconditions
      assert(std::get<i>(input_reducers) && "TT::set_argstream_size called on nonstreaming input terminal");
      assert(size > 0 && "TT::set_argstream_size(key,size) called with size=0");

      // body
      const auto owner = keymap();
      if (owner != world.rank()) {
        ttg::trace(world.rank(), ":", get_name(), " : forwarding stream size for terminal ", i);
        using msg_t = detail::msg_t;
        auto &world_impl = world.impl();
        uint64_t pos = 0;
        std::unique_ptr<msg_t> msg = std::make_unique<msg_t>(get_instance_id(), world_impl.taskpool()->taskpool_id,
                                                             msg_header_t::MSG_SET_ARGSTREAM_SIZE, i,
                                                             world_impl.rank(), 0);
        pos = pack(size, msg->bytes, pos);
        parsec_taskpool_t *tp = world_impl.taskpool();
        tp->tdm.module->outgoing_message_start(tp, owner, NULL);
        tp->tdm.module->outgoing_message_pack(tp, owner, NULL, NULL, 0);
        parsec_ce.send_am(&parsec_ce, world_impl.parsec_ttg_tag(), owner, static_cast<void *>(msg.get()),
                          sizeof(msg_header_t) + pos);
      } else {
        ttg::trace(world.rank(), ":", get_name(), " : setting stream size to ", size, " for terminal ", i);

        parsec_key_t hk = 0;
        task_t *task;
        parsec_hash_table_lock_bucket(&tasks_table, hk);
        if (nullptr == (task = (task_t *)parsec_hash_table_nolock_find(&tasks_table, hk))) {
          task = create_new_task(ttg::Void{});
          world.impl().increment_created();
          parsec_hash_table_nolock_insert(&tasks_table, &task->tt_ht_item);
          if( world.impl().dag_profiling() ) {
#if defined(PARSEC_PROF_GRAPHER)
            parsec_prof_grapher_task(&task->parsec_task, world.impl().execution_stream()->th_id, 0, *(uintptr_t*)&(task->parsec_task.locals[0]));
#endif
          }
        }
        parsec_hash_table_unlock_bucket(&tasks_table, hk);

        // TODO: Unfriendly implementation, cannot check if stream is already bounded
        // TODO: Unfriendly implementation, cannot check if stream has been finalized already

        // commit changes
        set_stream_goal<i>(task, size);
      }
    }

    /// finalizes stream for input \c i
    template <std::size_t i, typename Key>
    std::enable_if_t<!ttg::meta::is_void_v<Key>, void> finalize_argstream(const Key &key) {
      // preconditions
      assert(std::get<i>(input_reducers) && "TT::finalize_argstream called on nonstreaming input terminal");

      // body
      const auto owner = keymap(key);
      if (owner != world.rank()) {
        ttg::trace(world.rank(), ":", get_name(), " : ", key, ": forwarding stream finalize for terminal ", i);
        using msg_t = detail::msg_t;
        auto &world_impl = world.impl();
        uint64_t pos = 0;
        std::unique_ptr<msg_t> msg = std::make_unique<msg_t>(get_instance_id(), world_impl.taskpool()->taskpool_id,
                                                             msg_header_t::MSG_FINALIZE_ARGSTREAM_SIZE, i,
                                                             world_impl.rank(), 1);
        /* pack the key */
        pos = pack(key, msg->bytes, pos);
        parsec_taskpool_t *tp = world_impl.taskpool();
        tp->tdm.module->outgoing_message_start(tp, owner, NULL);
        tp->tdm.module->outgoing_message_pack(tp, owner, NULL, NULL, 0);
        parsec_ce.send_am(&parsec_ce, world_impl.parsec_ttg_tag(), owner, static_cast<void *>(msg.get()),
                          sizeof(msg_header_t) + pos);
      } else {
        ttg::trace(world.rank(), ":", get_name(), " : ", key, ": finalizing stream for terminal ", i);

        auto hk = reinterpret_cast<parsec_key_t>(&key);
        task_t *task = nullptr;
        //parsec_hash_table_lock_bucket(&tasks_table, hk);
        if (nullptr == (task = (task_t *)parsec_hash_table_find(&tasks_table, hk))) {
          ttg::print_error(world.rank(), ":", get_name(), ":", key,
                           " : error finalize called on stream that never received an input data: ", i);
          throw std::runtime_error("TT::finalize called on stream that never received an input data");
        }

        // TODO: Unfriendly implementation, cannot check if stream is already bounded
        // TODO: Unfriendly implementation, cannot check if stream has been finalized already

        // commit changes
        set_stream_goal<i>(task, 1);
      }
    }

    /// finalizes stream for input \c i
    template <std::size_t i, bool key_is_void = ttg::meta::is_void_v<keyT>>
    std::enable_if_t<key_is_void, void> finalize_argstream() {
      // preconditions
      assert(std::get<i>(input_reducers) && "TT::finalize_argstream called on nonstreaming input terminal");

      // body
      const auto owner = keymap();
      if (owner != world.rank()) {
        ttg::trace(world.rank(), ":", get_name(), ": forwarding stream finalize for terminal ", i);
        using msg_t = detail::msg_t;
        auto &world_impl = world.impl();
        uint64_t pos = 0;
        std::unique_ptr<msg_t> msg = std::make_unique<msg_t>(get_instance_id(), world_impl.taskpool()->taskpool_id,
                                                             msg_header_t::MSG_FINALIZE_ARGSTREAM_SIZE, i,
                                                             world_impl.rank(), 0);
        parsec_taskpool_t *tp = world_impl.taskpool();
        tp->tdm.module->outgoing_message_start(tp, owner, NULL);
        tp->tdm.module->outgoing_message_pack(tp, owner, NULL, NULL, 0);
        parsec_ce.send_am(&parsec_ce, world_impl.parsec_ttg_tag(), owner, static_cast<void *>(msg.get()),
                          sizeof(msg_header_t) + pos);
      } else {
        ttg::trace(world.rank(), ":", get_name(), ": finalizing stream for terminal ", i);

        auto hk = static_cast<parsec_key_t>(0);
        task_t *task = nullptr;
        if (nullptr == (task = (task_t *)parsec_hash_table_find(&tasks_table, hk))) {
          ttg::print_error(world.rank(), ":", get_name(),
                           " : error finalize called on stream that never received an input data: ", i);
          throw std::runtime_error("TT::finalize called on stream that never received an input data");
        }

        // TODO: Unfriendly implementation, cannot check if stream is already bounded
        // TODO: Unfriendly implementation, cannot check if stream has been finalized already

        // commit changes
        set_stream_goal<i>(task, 1);
      }
    }

    template<typename Value>
    void copy_mark_pushout(const Value& value) {

      assert(detail::parsec_ttg_caller->dev_ptr && detail::parsec_ttg_caller->dev_ptr->gpu_task);
      parsec_gpu_task_t *gpu_task = detail::parsec_ttg_caller->dev_ptr->gpu_task;
      auto check_parsec_data = [&](parsec_data_t* data) {
        if (data->owner_device != 0) {
          /* find the flow */
          int flowidx = 0;
          /**
           * TODO: We should support cases where empty flows are in the middle of the flow array.
           *       Right now this happens in MRA if the norm check is disabled and the norm buffer is in the middle of the flows.
           *       We should iterate over all of the array to find the right flow and remember which flows are empty.
           */
          int empty_flowidx = -1;
          while (flowidx < MAX_PARAM_COUNT &&
                gpu_task->flow[flowidx] != nullptr) {
            if (gpu_task->flow[flowidx]->flow_flags == PARSEC_FLOW_ACCESS_NONE) {
              if (empty_flowidx == -1) {
                empty_flowidx = flowidx;
              }
              flowidx++;
              continue;
            }
            if (detail::parsec_ttg_caller->parsec_task.data[flowidx].data_in->original == data) {
              /* found the right data, set the corresponding flow as pushout */
              break;
            }
            ++flowidx;
          }
          if (flowidx == MAX_PARAM_COUNT) {
            if (empty_flowidx == -1) {
              throw std::runtime_error("Cannot add more than MAX_PARAM_COUNT flows to a task!");
            } else {
              /* we found an empty flow, use it */
              flowidx = empty_flowidx;
            }
          }
          if (gpu_task->flow[flowidx]->flow_flags == PARSEC_FLOW_ACCESS_NONE) {
            /* no flow found, add a read-only one and mark it pushout */
            detail::parsec_ttg_caller->parsec_task.data[flowidx].data_in = data->device_copies[0];
            detail::parsec_ttg_caller->parsec_task.data[flowidx].data_out = data->device_copies[data->owner_device];
            gpu_task->flow_nb_elts[flowidx] = data->nb_elts;
            ((parsec_flow_t *)gpu_task->flow[flowidx])->flow_flags = PARSEC_FLOW_ACCESS_READ;
          }
          /* PaRSEC pushes out read-only flows too: the flow keeps its access mode, so a
           * pushout of data this task only reads does not claim write access to it
           * (which would conflict with concurrent readers of the device copy) */
          gpu_task->pushout |= 1<<flowidx;
        }
      };
      detail::foreach_parsec_data(value,
        [&](parsec_data_t* data){
          check_parsec_data(data);
        });
    }


    /* check whether a data needs to be pushed out */
    template <std::size_t i, typename Value, typename RemoteCheckFn>
    std::enable_if_t<!std::is_void_v<std::decay_t<Value>>,
                     void>
    do_prepare_send(const Value &value, RemoteCheckFn&& remote_check) {
      constexpr const bool value_is_const = std::is_const_v<std::tuple_element_t<i, input_args_type>>;

      /* get the copy */
      detail::ttg_data_copy_t *copy;
      copy = detail::find_copy_in_task(detail::parsec_ttg_caller, &value);

      /* if there is no copy we don't need to prepare anything */
      if (nullptr == copy) {
        return;
      }

      detail::parsec_ttg_task_base_t *caller = detail::parsec_ttg_caller;
      bool need_pushout = false;
      /* A datum that receives both readers and a writer is copied for the writer
       * (from the host copy, hence the pushout) -- unless it cannot be copied, in which
       * case the writer is deferred until the readers are done (see register_data_copy)
       * and the data can stay on the device. */
      constexpr const bool copyable = std::is_copy_constructible_v<std::decay_t<Value>>;

      if (caller->data_flags & detail::ttg_parsec_data_flags::MARKED_PUSHOUT) {
        /* already marked pushout, skip the rest */
        return;
      }

      /* TODO: remove this once we support reductions on the GPU */
      auto &reducer = std::get<i>(input_reducers);
      /* an aggregating input only collects references to the values (its reducer is a
       * placeholder that never runs), so the data can stay on the device */
      constexpr const bool is_aggregator_input = [] {
        if constexpr (i < std::tuple_size_v<input_edges_type>) {
          return ttg::detail::is_aggregator_v<typename std::tuple_element_t<i, input_edges_type>::value_type>;
        } else {
          return false;
        }
      }();
      if (reducer && !is_aggregator_input) {
        /* reductions are currently done only on the host so push out */
        copy_mark_pushout(value);
        caller->data_flags |= detail::ttg_parsec_data_flags::MARKED_PUSHOUT;
        return;
      }

      if constexpr (value_is_const) {
        if (caller->data_flags & detail::ttg_parsec_data_flags::IS_MODIFIED) {
          /* The data has been modified previously. If not all devices can access
           * their peers then we need to push out to the host so that all devices
           * have the data available for reading.
           * NOTE: we currently don't allow users to force the next writer to be
           *       on a different device. In that case PaRSEC would take the host-side
           *       copy. If we change our restriction we need to revisit this.
           *       Ideally, PaRSEC would take the device copy if the owner moves... */
          need_pushout = !detail::all_devices_peer_access;
        }

        /* check for multiple readers */
        if (caller->data_flags & detail::ttg_parsec_data_flags::SINGLE_READER) {
          caller->data_flags |= detail::ttg_parsec_data_flags::MULTIPLE_READER;
        }

        if (copyable && (caller->data_flags & detail::ttg_parsec_data_flags::SINGLE_WRITER)) {
          /* there is a writer already, we will need to create a copy */
          need_pushout = true;
        }

        caller->data_flags |= detail::ttg_parsec_data_flags::SINGLE_READER;
      } else {
        if (caller->data_flags & detail::ttg_parsec_data_flags::SINGLE_WRITER) {
          caller->data_flags |= detail::ttg_parsec_data_flags::MULTIPLE_WRITER;
          need_pushout = copyable;
        } else {
          if (copyable && (caller->data_flags & detail::ttg_parsec_data_flags::SINGLE_READER)) {
            /* there are readers, we will need to create a copy */
            need_pushout = true;
          }
          caller->data_flags |= detail::ttg_parsec_data_flags::SINGLE_WRITER;
        }
      }

      if constexpr (!derived_has_device_op()) {
        need_pushout = true;
      }

      /* check if there are non-local successors if it's a device task */
      if (!need_pushout) {
        bool device_supported = world.impl().mpi_support(Space);
        /* if MPI supports the device we don't care whether we have remote peers
         * because we can send from the device directly */
        if (!device_supported) {
          need_pushout = remote_check();
        }
      }

      if (need_pushout) {
        copy_mark_pushout(value);
        caller->data_flags |= detail::ttg_parsec_data_flags::MARKED_PUSHOUT;
      }
    }

    /* check whether a data needs to be pushed out */
    template <std::size_t i, typename Key, typename Value>
    std::enable_if_t<!ttg::meta::is_void_v<Key> && !std::is_void_v<std::decay_t<Value>>,
                     void>
    prepare_send(const ttg::span<const Key> &keylist, const Value &value) {
      auto remote_check = [&](){
          /* a single rank has no remote successors: don't evaluate the keymap */
          if (this->world.size() == 1) return false;
          int rank = this->world.rank();
          bool remote = keylist.end() != std::find_if(keylist.begin(), keylist.end(),
                                                      [&](const Key &key) { return keymap(key) != rank; });
          return remote;
        };
      do_prepare_send<i>(value, remote_check);
    }

    template <std::size_t i, typename Key, typename Value>
    std::enable_if_t<ttg::meta::is_void_v<Key> && !std::is_void_v<std::decay_t<Value>>,
                     void>
    prepare_send(const Value &value) {
      auto remote_check = [&](){
          if (this->world.size() == 1) return false;
          int rank = this->world.rank();
          return (keymap() != rank);
        };
      do_prepare_send<i>(value, remote_check);
    }

   private:
    // Copy/assign/move forbidden ... we could make it work using
    // PIMPL for this base class.  However, this instance of the base
    // class is tied to a specific instance of a derived class a
    // pointer to which is captured for invoking derived class
    // functions.  Thus, not only does the derived class has to be
    // involved but we would have to do it in a thread safe way
    // including for possibly already running tasks and remote
    // references.  This is not worth the effort ... wherever you are
    // wanting to move/assign an TT you should be using a pointer.
    TT(const TT &other) = delete;
    TT &operator=(const TT &other) = delete;
    TT(TT &&other) = delete;
    TT &operator=(TT &&other) = delete;

    // Registers the callback for the i'th input terminal
    template <typename terminalT, std::size_t i>
    void register_input_callback(terminalT &input) {
      using valueT = std::decay_t<typename terminalT::value_type>;
      if (input.is_pull_terminal) {
        num_pullins++;
      }
      //////////////////////////////////////////////////////////////////
      // case 1: nonvoid key, nonvoid value
      //////////////////////////////////////////////////////////////////
      if constexpr (!ttg::meta::is_void_v<keyT> && !std::is_void_v<valueT>) {
        auto move_callback = [this](const keyT &key, valueT &&value) {
          set_arg<i, keyT, valueT>(key, std::forward<valueT>(value));
        };
        auto send_callback = [this](const keyT &key, const valueT &value) {
          set_arg<i, keyT, const valueT &>(key, value);
        };
        auto broadcast_callback = [this](const ttg::span<const keyT> &keylist, const valueT &value) {
          broadcast_arg<i, keyT, valueT>(keylist, value);
        };
        auto prepare_send_callback = [this](const ttg::span<const keyT> &keylist, const valueT &value) {
            prepare_send<i, keyT, valueT>(keylist, value);
        };
        auto setsize_callback = [this](const keyT &key, std::size_t size) { set_argstream_size<i>(key, size); };
        auto finalize_callback = [this](const keyT &key) { finalize_argstream<i>(key); };
        input.set_callback(send_callback, move_callback, broadcast_callback,
                           setsize_callback, finalize_callback, prepare_send_callback);
      }
      //////////////////////////////////////////////////////////////////
      // case 2: nonvoid key, void value, mixed inputs
      //////////////////////////////////////////////////////////////////
      else if constexpr (!ttg::meta::is_void_v<keyT> && std::is_void_v<valueT>) {
        auto send_callback = [this](const keyT &key) { set_arg<i, keyT, ttg::Void>(key, ttg::Void{}); };
        auto setsize_callback = [this](const keyT &key, std::size_t size) { set_argstream_size<i>(key, size); };
        auto finalize_callback = [this](const keyT &key) { finalize_argstream<i>(key); };
        input.set_callback(send_callback, send_callback, {}, setsize_callback, finalize_callback);
      }
      //////////////////////////////////////////////////////////////////
      // case 3: nonvoid key, void value, no inputs
      // NOTE: subsumed in case 2 above, kept for historical reasons
      //////////////////////////////////////////////////////////////////
      //////////////////////////////////////////////////////////////////
      // case 4: void key, nonvoid value
      //////////////////////////////////////////////////////////////////
      else if constexpr (ttg::meta::is_void_v<keyT> && !std::is_void_v<valueT>) {
        auto move_callback = [this](valueT &&value) { set_arg<i, keyT, valueT>(std::forward<valueT>(value)); };
        auto send_callback = [this](const valueT &value) {
          if constexpr (std::is_copy_constructible_v<valueT>) {
            set_arg<i, keyT, const valueT &>(value);
          }
          else {
            throw std::logic_error(std::string("TTG::PaRSEC: send_callback is invoked on datum of type ") + typeid(std::decay_t<valueT>).name() + " which is not copy constructible, std::move datum into send/broadcast statement");
          }
        };
        auto setsize_callback = [this](std::size_t size) { set_argstream_size<i>(size); };
        auto finalize_callback = [this]() { finalize_argstream<i>(); };
        auto prepare_send_callback = [this](const valueT &value) {
            prepare_send<i, void>(value);
        };
        input.set_callback(send_callback, move_callback, {}, setsize_callback, finalize_callback, prepare_send_callback);
      }
      //////////////////////////////////////////////////////////////////
      // case 5: void key, void value, mixed inputs
      //////////////////////////////////////////////////////////////////
      else if constexpr (ttg::meta::is_void_v<keyT> && std::is_void_v<valueT>) {
        auto send_callback = [this]() { set_arg<i, keyT, ttg::Void>(ttg::Void{}); };
        auto setsize_callback = [this](std::size_t size) { set_argstream_size<i>(size); };
        auto finalize_callback = [this]() { finalize_argstream<i>(); };
        input.set_callback(send_callback, send_callback, {}, setsize_callback, finalize_callback);
      }
      //////////////////////////////////////////////////////////////////
      // case 6: void key, void value, no inputs
      // NOTE: subsumed in case 5 above, kept for historical reasons
      //////////////////////////////////////////////////////////////////
      else
        ttg::abort();
    }

    template <std::size_t... IS>
    void register_input_callbacks(std::index_sequence<IS...>) {
      int junk[] = {
          0,
          (register_input_callback<std::tuple_element_t<IS, input_terminals_type>, IS>(std::get<IS>(input_terminals)),
           0)...};
      junk[0]++;
    }

    template <std::size_t... IS, typename inedgesT>
    void connect_my_inputs_to_incoming_edge_outputs(std::index_sequence<IS...>, inedgesT &inedges) {
      int junk[] = {0, (std::get<IS>(inedges).set_out(&std::get<IS>(input_terminals)), 0)...};
      junk[0]++;
    }

    template <std::size_t... IS, typename outedgesT>
    void connect_my_outputs_to_outgoing_edge_inputs(std::index_sequence<IS...>, outedgesT &outedges) {
      int junk[] = {0, (std::get<IS>(outedges).set_in(&std::get<IS>(output_terminals)), 0)...};
      junk[0]++;
    }

#if 0
    template <typename input_terminals_tupleT, std::size_t... IS, typename flowsT>
    void _initialize_flows(std::index_sequence<IS...>, flowsT &&flows) {
      int junk[] = {0,
                    (*(const_cast<std::remove_const_t<decltype(flows[IS]->flow_flags)> *>(&(flows[IS]->flow_flags))) =
                         (std::is_const_v<std::tuple_element_t<IS, input_terminals_tupleT>> ? PARSEC_FLOW_ACCESS_READ
                                                                                            : PARSEC_FLOW_ACCESS_RW),
                     0)...};
      junk[0]++;
    }

    template <typename input_terminals_tupleT, typename flowsT>
    void initialize_flows(flowsT &&flows) {
      _initialize_flows<input_terminals_tupleT>(
          std::make_index_sequence<std::tuple_size<input_terminals_tupleT>::value>{}, flows);
    }
#endif // 0

    void fence() override { ttg::default_execution_context().impl().fence(); }

    static int key_equal(parsec_key_t a, parsec_key_t b, void *user_data) {
      if constexpr (std::is_same_v<keyT, void>) {
        return 1;
      } else {
        keyT &ka = *(reinterpret_cast<keyT *>(a));
        keyT &kb = *(reinterpret_cast<keyT *>(b));
        return ka == kb;
      }
    }

    static uint64_t key_hash(parsec_key_t k, void *user_data) {
      constexpr const bool keyT_is_Void = ttg::meta::is_void_v<keyT>;
      if constexpr (keyT_is_Void || std::is_same_v<keyT, void>) {
        return 0;
      } else {
        keyT &kk = *(reinterpret_cast<keyT *>(k));
        using ttg::hash;
        uint64_t hv = hash<std::decay_t<decltype(kk)>>{}(kk);
        return hv;
      }
    }

    static char *key_print(char *buffer, size_t buffer_size, parsec_key_t k, void *user_data) {
      if constexpr (std::is_same_v<keyT, void>) {
        buffer[0] = '\0';
        return buffer;
      } else {
        keyT kk = *(reinterpret_cast<keyT *>(k));
        std::stringstream iss;
        iss << kk;
        memset(buffer, 0, buffer_size);
        iss.get(buffer, buffer_size);
        return buffer;
      }
    }

    static parsec_key_t make_key(const parsec_taskpool_t *tp, const parsec_assignment_t *as) {
        // we use the parsec_assignment_t array as a scratchpad to store the hash and address of the key
        keyT *key = *(keyT**)&(as[2]);
        return reinterpret_cast<parsec_key_t>(key);
    }

    static char *parsec_ttg_task_snprintf(char *buffer, size_t buffer_size, const parsec_task_t *parsec_task) {
      if(buffer_size == 0)
        return buffer;

      if constexpr (ttg::meta::is_void_v<keyT>) {
        snprintf(buffer, buffer_size, "%s()[]<%d>", parsec_task->task_class->name, parsec_task->priority);
      }  else {
        const task_t *task = reinterpret_cast<const task_t*>(parsec_task);
        std::stringstream ss;
        ss << task->key;

        std::string keystr = ss.str();
        std::replace(keystr.begin(), keystr.end(), '(', ':');
        std::replace(keystr.begin(), keystr.end(), ')', ':');

        snprintf(buffer, buffer_size, "%s(%s)[]<%d>", parsec_task->task_class->name, keystr.c_str(), parsec_task->priority);
      }
      return buffer;
    }

#if defined(PARSEC_PROF_TRACE)
    static void *parsec_ttg_task_info(void *dst, const void *data, size_t size)
    {
      const task_t *task = reinterpret_cast<const task_t *>(data);

      if constexpr (ttg::meta::is_void_v<keyT>) {
        snprintf(reinterpret_cast<char*>(dst), size, "()");
      } else {
        std::stringstream ss;
        ss << task->key;
        snprintf(reinterpret_cast<char*>(dst), size, "%s", ss.str().c_str());
      }
      return dst;
    }
#endif

    parsec_key_fn_t tasks_hash_fcts = {key_equal, key_print, key_hash};

    /* tasks are placement-new'd into the mempool so we have to destroy their
     * non-trivial members before returning the memory to the mempool */
    static parsec_hook_return_t release_task_to_mempool(parsec_execution_stream_t *es, parsec_task_t *parsec_task) {
      task_t *task = reinterpret_cast<task_t *>(parsec_task);
      task->destroy();
      return parsec_release_task_to_mempool_update_nbtasks(es, parsec_task);
    }

    /* Releases the individual value copies collected inside any aggregator inputs of this task.
     * Must run before the generic copy-release loop below releases the aggregators' own copies. */
    template <std::size_t I, std::size_t... Is>
    static void release_aggregator_contents(task_t *task, std::index_sequence<I, Is...>) {
      using edge_value_type = typename std::tuple_element_t<I, input_edges_type>::value_type;
      if constexpr (ttg::detail::is_aggregator_v<edge_value_type>) {
        detail::ttg_data_copy_t *copy = task->copies[I];
        if (nullptr != copy) {
          auto *agg = reinterpret_cast<edge_value_type *>(copy->get_ptr());
          for (auto &&elem : agg->data()) {
            auto *elem_copy = reinterpret_cast<detail::ttg_data_copy_t *>(elem.ptr);
            if (nullptr != elem_copy) {
              detail::release_data_copy(elem_copy);
            }
          }
        }
      }
      if constexpr (sizeof...(Is) > 0) {
        release_aggregator_contents(task, std::index_sequence<Is...>());
      }
    }

    static parsec_hook_return_t complete_task_and_release(parsec_execution_stream_t *es, parsec_task_t *parsec_task) {

      //std::cout << "complete_task_and_release: task " << parsec_task << std::endl;

      task_t *task = (task_t*)parsec_task;

#ifdef TTG_HAVE_COROUTINE
      /* if we still have a coroutine handle we invoke it one more time to get the sends/broadcasts */
      if (task->suspended_task_address) {
        assert(task->coroutine_id != ttg::TaskCoroutineID::Invalid);
#ifdef TTG_HAVE_DEVICE
        if (detail::is_device_task(task)) {
          // the state of the device task (coroutine or fiber), which owns the sends
          auto& dev_data = detail::device_state_of(task);

          assert(dev_data.state() == ttg::device::detail::TTG_DEVICE_CORO_SENDOUT ||
                 dev_data.state() == ttg::device::detail::TTG_DEVICE_CORO_COMPLETE);

          /* execute the sends we stored */
          if (dev_data.state() == ttg::device::detail::TTG_DEVICE_CORO_SENDOUT) {
            /* set the current task, needed inside the sends */
            detail::parsec_ttg_caller = task;
            auto old_output_tls_ptr = task->tt->outputs_tls_ptr_accessor();
            task->tt->set_outputs_tls_ptr();
            dev_data.do_sends(); // all sends happen here
            task->tt->set_outputs_tls_ptr(old_output_tls_ptr);
            detail::parsec_ttg_caller = nullptr;
          }
          detail::destroy_device_task(task); // safe to destroy the coroutine (or fiber) now
        }
#endif // TTG_HAVE_DEVICE
        /* the coroutine should have completed and we cannot access the promise anymore */
        task->suspended_task_address = nullptr;
      }
#endif // TTG_HAVE_COROUTINE

      /* release the contents of any aggregator inputs before releasing the aggregators themselves below;
       * a dummy task (set_arg_from_msg_keylist) holds the received value itself in copies[0], not an aggregator */
      if constexpr (numinedges > 0) {
        if (!task->is_dummy()) {
          release_aggregator_contents(task, std::make_index_sequence<numinedges>{});
        }
      }

      /* release our data copies */
      for (int i = 0; i < task->data_count; i++) {
        detail::ttg_data_copy_t *copy = task->copies[i];
        if (nullptr == copy) continue;
        detail::release_data_copy(copy);
        task->copies[i] = nullptr;
      }

      for (auto& c : task->tt->constraints_complete) {
        if constexpr(std::is_void_v<keyT>) {
          c();
        } else {
          c(task->key);
        }
      }

      /* callbacks registered with defer_to_stream_completion and not yet run */
      detail::run_stream_completion_callbacks(task);

      return PARSEC_HOOK_RETURN_DONE;
    }

   public:
    template <typename keymapT = ttg::detail::default_keymap<keyT>,
              typename priomapT = ttg::detail::default_priomap<keyT>>
    TT(const input_edges_type &inedges,
       const std::string &name, const std::vector<std::string> &innames, const std::vector<std::string> &outnames,
       ttg::World world, keymapT &&keymap_ = keymapT(), priomapT &&priomap_ = priomapT())
        : ttg::TTBase(name, numinedges, numouts)
        , world(world)
        // if using default keymap, rebind to the given world
        , keymap(std::is_same<keymapT, ttg::detail::default_keymap<keyT>>::value
                     ? decltype(keymap)(ttg::detail::default_keymap<keyT>(world))
                     : decltype(keymap)(std::forward<keymapT>(keymap_)))
        , priomap(decltype(keymap)(std::forward<priomapT>(priomap_)))
        , aggregator_factories(ttg::meta::make_aggregator_factory_tuple(inedges))
        , aggregator_chunk_sizes(ttg::meta::make_aggregator_chunk_size_array(inedges)) {
      // Cannot call these in base constructor since terminals not yet constructed
      if (innames.size() != numinedges) throw std::logic_error("ttg_parsec::TT: #input names != #input terminals");
      if (outnames.size() != numouts) throw std::logic_error("ttg_parsec::TT: #output names != #output terminals");

      auto &world_impl = world.impl();
      world_impl.register_op(this);

      if constexpr (numinedges == numins) {
        register_input_terminals(input_terminals, innames);
      } else {
        // create a name for the virtual control input
        register_input_terminals(input_terminals, std::array<std::string, 1>{std::string("Virtual Control")});
      }
      register_output_terminals(output_terminals, outnames);

      register_input_callbacks(std::make_index_sequence<numinedges>{});
      int i;

      memset(&self, 0, sizeof(parsec_task_class_t));

      self.name = strdup(get_name().c_str());
      self.task_class_id = get_instance_id();
      self.nb_parameters = 0;
      self.nb_locals = 0;
      //self.nb_flows = numflows;
      self.nb_flows = MAX_PARAM_COUNT; // we're not using all flows but have to
                                       // trick the device handler into looking at all of them

      if( world_impl.profiling() ) {
        // first two ints are used to store the hash of the key.
        self.nb_parameters = (sizeof(void*)+sizeof(int)-1)/sizeof(int);
        // seconds two ints are used to store a pointer to the key of the task.
        self.nb_locals     = self.nb_parameters + (sizeof(void*)+sizeof(int)-1)/sizeof(int);

        // If we have parameters and locals, we need to define the corresponding dereference arrays
        self.params[0] = &detail::parsec_taskclass_param0;
        self.params[1] = &detail::parsec_taskclass_param1;

        self.locals[0] = &detail::parsec_taskclass_param0;
        self.locals[1] = &detail::parsec_taskclass_param1;
        self.locals[2] = &detail::parsec_taskclass_param2;
        self.locals[3] = &detail::parsec_taskclass_param3;
      }
      self.make_key = make_key;
      self.key_functions = &tasks_hash_fcts;
      self.task_snprintf = parsec_ttg_task_snprintf;

#if defined(PARSEC_PROF_TRACE)
      self.profile_info = &parsec_ttg_task_info;
#endif

      world_impl.taskpool()->nb_task_classes = std::max(world_impl.taskpool()->nb_task_classes, static_cast<decltype(world_impl.taskpool()->nb_task_classes)>(self.task_class_id+1));
      //    function_id_to_instance[self.task_class_id] = this;
      //self.incarnations = incarnations_array.data();
//#if 0
      if constexpr (derived_has_cuda_op()) {
        self.incarnations = (__parsec_chore_t *)malloc(3 * sizeof(__parsec_chore_t));
        ((__parsec_chore_t *)self.incarnations)[0].type = PARSEC_DEV_CUDA;
        ((__parsec_chore_t *)self.incarnations)[0].evaluate = NULL;
        ((__parsec_chore_t *)self.incarnations)[0].hook = &detail::hook_cuda<TT>;
        ((__parsec_chore_t *)self.incarnations)[1].type = PARSEC_DEV_NONE;
        ((__parsec_chore_t *)self.incarnations)[1].evaluate = NULL;
        ((__parsec_chore_t *)self.incarnations)[1].hook = NULL;
      } else if constexpr (derived_has_hip_op()) {
        self.incarnations = (__parsec_chore_t *)malloc(3 * sizeof(__parsec_chore_t));
        ((__parsec_chore_t *)self.incarnations)[0].type = PARSEC_DEV_HIP;
        ((__parsec_chore_t *)self.incarnations)[0].evaluate = NULL;
        ((__parsec_chore_t *)self.incarnations)[0].hook = &detail::hook_hip<TT>;

        ((__parsec_chore_t *)self.incarnations)[1].type = PARSEC_DEV_NONE;
        ((__parsec_chore_t *)self.incarnations)[1].evaluate = NULL;
        ((__parsec_chore_t *)self.incarnations)[1].hook = NULL;
#if defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
      } else if constexpr (derived_has_level_zero_op()) {
        self.incarnations = (__parsec_chore_t *)malloc(3 * sizeof(__parsec_chore_t));
        ((__parsec_chore_t *)self.incarnations)[0].type = PARSEC_DEV_LEVEL_ZERO;
        ((__parsec_chore_t *)self.incarnations)[0].evaluate = NULL;
        ((__parsec_chore_t *)self.incarnations)[0].hook = &detail::hook_level_zero<TT>;

        ((__parsec_chore_t *)self.incarnations)[1].type = PARSEC_DEV_NONE;
        ((__parsec_chore_t *)self.incarnations)[1].evaluate = NULL;
        ((__parsec_chore_t *)self.incarnations)[1].hook = NULL;
#endif // PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT
      } else {
        self.incarnations = (__parsec_chore_t *)malloc(2 * sizeof(__parsec_chore_t));
        ((__parsec_chore_t *)self.incarnations)[0].type = PARSEC_DEV_CPU;
        ((__parsec_chore_t *)self.incarnations)[0].evaluate = NULL;
        ((__parsec_chore_t *)self.incarnations)[0].hook = &detail::hook<TT>;
        ((__parsec_chore_t *)self.incarnations)[1].type = PARSEC_DEV_NONE;
        ((__parsec_chore_t *)self.incarnations)[1].evaluate = NULL;
        ((__parsec_chore_t *)self.incarnations)[1].hook = NULL;
      }
//#endif // 0

      /* device tasks collect their inputs and select a device here (host tasks
       * start in PARSEC_TASK_STATUS_HOOK and skip it, see parsec_ttg_task_t) */
      self.prepare_input = &detail::prepare_input<TT>;
      self.release_task = &release_task_to_mempool;
      self.complete_execution = complete_task_and_release;

      for (i = 0; i < MAX_PARAM_COUNT; i++) {
        parsec_flow_t *flow = new parsec_flow_t;
        flow->name = strdup((std::string("flow in") + std::to_string(i)).c_str());
        flow->sym_type = PARSEC_SYM_INOUT;
        // see initialize_flows below
        // flow->flow_flags = PARSEC_FLOW_ACCESS_RW;
        flow->dep_in[0] = NULL;
        flow->dep_out[0] = NULL;
        flow->flow_index = i;
        flow->flow_datatype_mask = ~0;
        *((parsec_flow_t **)&(self.in[i])) = flow;
      }
      //*((parsec_flow_t **)&(self.in[i])) = NULL;
      //initialize_flows<input_terminals_type>(self.in);

      for (i = 0; i < MAX_PARAM_COUNT; i++) {
        parsec_flow_t *flow = new parsec_flow_t;
        flow->name = strdup((std::string("flow out") + std::to_string(i)).c_str());
        flow->sym_type = PARSEC_SYM_INOUT;
        flow->flow_flags = PARSEC_FLOW_ACCESS_READ;  // does PaRSEC use this???
        flow->dep_in[0] = NULL;
        flow->dep_out[0] = NULL;
        flow->flow_index = i;
        flow->flow_datatype_mask = (1 << i);
        *((parsec_flow_t **)&(self.out[i])) = flow;
      }
      //*((parsec_flow_t **)&(self.out[i])) = NULL;

      self.flags = 0;
      self.dependencies_goal = numins; /* (~(uint32_t)0) >> (32 - numins); */

      int nbthreads = 0;
      auto *context = world_impl.context();
      for (int i = 0; i < context->nb_vp; i++) {
        nbthreads += context->virtual_processes[i]->nb_cores;
      }

      mempools = shared_task_mempool(nbthreads);

      parsec_hash_table_init(&tasks_table, offsetof(detail::parsec_ttg_task_base_t, tt_ht_item), 8, tasks_hash_fcts,
                             NULL);

      parsec_hash_table_init(&task_constraint_table, offsetof(detail::parsec_ttg_task_base_t, tt_ht_item), 8, tasks_hash_fcts,
                             NULL);

      /* aggregator inputs drain through the same task class as a streaming reducer input (see
       * create_new_reducer_task/static_reducer_op); make sure that task class exists even though
       * the user never calls set_input_reducer for an aggregator input. */
      if constexpr (numinedges > 0) {
        setup_aggregator_reducer_taskclasses(std::make_index_sequence<numinedges>{});
      }
    }

    template <typename keymapT = ttg::detail::default_keymap<keyT>,
              typename priomapT = ttg::detail::default_priomap<keyT>>
    TT(const std::string &name, const std::vector<std::string> &innames, const std::vector<std::string> &outnames,
       keymapT &&keymap = keymapT(ttg::default_execution_context()), priomapT &&priomap = priomapT())
        : TT(input_edges_type(), name, innames, outnames, ttg::default_execution_context(),
             std::forward<keymapT>(keymap), std::forward<priomapT>(priomap)) {}

    template <typename keymapT = ttg::detail::default_keymap<keyT>,
              typename priomapT = ttg::detail::default_priomap<keyT>>
    TT(const input_edges_type &inedges, const output_edges_type &outedges, const std::string &name,
       const std::vector<std::string> &innames, const std::vector<std::string> &outnames, ttg::World world,
       keymapT &&keymap_ = keymapT(), priomapT &&priomap = priomapT())
        : TT(inedges, name, innames, outnames, world, std::forward<keymapT>(keymap_), std::forward<priomapT>(priomap)) {
      connect_my_inputs_to_incoming_edge_outputs(std::make_index_sequence<numinedges>{}, inedges);
      connect_my_outputs_to_outgoing_edge_inputs(std::make_index_sequence<numouts>{}, outedges);
      //DO NOT MOVE THIS - information about the number of pull terminals is only available after connecting the edges.
      if constexpr (numinedges > 0) {
        register_input_callbacks(std::make_index_sequence<numinedges>{});
      }
    }
    template <typename keymapT = ttg::detail::default_keymap<keyT>,
              typename priomapT = ttg::detail::default_priomap<keyT>>
    TT(const input_edges_type &inedges, const output_edges_type &outedges, const std::string &name,
       const std::vector<std::string> &innames, const std::vector<std::string> &outnames,
       keymapT &&keymap = keymapT(ttg::default_execution_context()), priomapT &&priomap = priomapT())
        : TT(inedges, outedges, name, innames, outnames, ttg::default_execution_context(),
             std::forward<keymapT>(keymap), std::forward<priomapT>(priomap)) {}

    // Destructor checks for unexecuted tasks
    virtual ~TT() {
      if(nullptr != self.name ) {
        free((void*)self.name);
        self.name = nullptr;
      }

      for (std::size_t i = 0; i < numins; ++i) {
        if (inpute_reducers_taskclass[i] != nullptr) {
          std::free(inpute_reducers_taskclass[i]);
          inpute_reducers_taskclass[i] = nullptr;
        }
      }
      release();
    }

    static void ht_iter_cb(void *item, void *cb_data) {
      task_t *task = (task_t *)item;
      ttT *op = (ttT *)cb_data;
      /* which data inputs arrived (1) and which are missing (0), and the number of inputs received */
      std::string inputs;
      for (std::size_t i = 0; i < numins; ++i) inputs += (task->copies[i] != nullptr) ? '1' : '0';
      if constexpr (!ttg::meta::is_void_v<keyT>) {
        std::cout << "Left over task " << op->get_name() << " " << task->key << " inputs " << inputs
                  << " received " << task->in_data_count << std::endl;
      } else {
        std::cout << "Left over task " << op->get_name() << " inputs " << inputs
                  << " received " << task->in_data_count << std::endl;
      }
    }

    virtual void print_incomplete_tasks() const override {
      parsec_hash_table_for_all((parsec_hash_table_t*)&tasks_table, ht_iter_cb, (void*)this);
    }

    virtual void release() override { do_release(); }

    void do_release() {
      if (!alive) {
        return;
      }
      alive = false;
      /* print all outstanding tasks */
      print_incomplete_tasks();
      parsec_hash_table_fini(&tasks_table);
      // the task objects stay in the shared pool of this TT type (see shared_task_mempool)
      // uintptr_t addr = (uintptr_t)self.incarnations;
      // free((void *)addr);
      free((__parsec_chore_t *)self.incarnations);
      for (int i = 0; i < MAX_PARAM_COUNT; i++) {
        if (NULL != self.in[i]) {
          free(self.in[i]->name);
          delete self.in[i];
          self.in[i] = nullptr;
        }
        if (NULL != self.out[i]) {
          free(self.out[i]->name);
          delete self.out[i];
          self.out[i] = nullptr;
        }
      }
      world.impl().deregister_op(this);
    }

    static constexpr const ttg::Runtime runtime = ttg::Runtime::PaRSEC;

    /// define the reducer function to be called when additional inputs are
    /// received on a streaming terminal
    ///   @tparam <i> the index of the input terminal that is used as a streaming terminal
    ///   @param[in] reducer: a function of prototype `void(input_type<i> &a, const input_type<i> &b)`
    ///                       that function should aggregate b into a
    template <std::size_t i, typename Reducer>
    void set_input_reducer(Reducer &&reducer) {
      ttg::trace(world.rank(), ":", get_name(), " : setting reducer for terminal ", i);
      std::get<i>(input_reducers) = reducer;

      parsec_task_class_t *tc = inpute_reducers_taskclass[i];
      if (nullptr == tc) {
        tc = (parsec_task_class_t *)std::calloc(1, sizeof(*tc));
        inpute_reducers_taskclass[i] = tc;

        tc->name = strdup((get_name() + std::string(" reducer ") + std::to_string(i)).c_str());
        tc->task_class_id = get_instance_id();
        tc->nb_parameters = 0;
        tc->nb_locals = 0;
        tc->nb_flows = numflows;

        auto &world_impl = world.impl();

        if( world_impl.profiling() ) {
          // first two ints are used to store the hash of the key.
          tc->nb_parameters = (sizeof(void*)+sizeof(int)-1)/sizeof(int);
          // seconds two ints are used to store a pointer to the key of the task.
          tc->nb_locals     = self.nb_parameters + (sizeof(void*)+sizeof(int)-1)/sizeof(int);

          // If we have parameters and locals, we need to define the corresponding dereference arrays
          tc->params[0] = &detail::parsec_taskclass_param0;
          tc->params[1] = &detail::parsec_taskclass_param1;

          tc->locals[0] = &detail::parsec_taskclass_param0;
          tc->locals[1] = &detail::parsec_taskclass_param1;
          tc->locals[2] = &detail::parsec_taskclass_param2;
          tc->locals[3] = &detail::parsec_taskclass_param3;
        }
        tc->make_key = make_key;
        tc->key_functions = &tasks_hash_fcts;
        tc->task_snprintf = parsec_ttg_task_snprintf;

#if defined(PARSEC_PROF_TRACE)
        tc->profile_info = &parsec_ttg_task_info;
#endif

        world_impl.taskpool()->nb_task_classes = std::max(world_impl.taskpool()->nb_task_classes, static_cast<decltype(world_impl.taskpool()->nb_task_classes)>(self.task_class_id+1));

#if 0
        // FIXME: currently only support reduction on the host
        if constexpr (derived_has_cuda_op()) {
          self.incarnations = (__parsec_chore_t *)malloc(3 * sizeof(__parsec_chore_t));
          ((__parsec_chore_t *)self.incarnations)[0].type = PARSEC_DEV_CUDA;
          ((__parsec_chore_t *)self.incarnations)[0].evaluate = NULL;
          ((__parsec_chore_t *)self.incarnations)[0].hook = detail::hook_cuda;
          ((__parsec_chore_t *)self.incarnations)[1].type = PARSEC_DEV_CPU;
          ((__parsec_chore_t *)self.incarnations)[1].evaluate = NULL;
          ((__parsec_chore_t *)self.incarnations)[1].hook = detail::hook;
          ((__parsec_chore_t *)self.incarnations)[2].type = PARSEC_DEV_NONE;
          ((__parsec_chore_t *)self.incarnations)[2].evaluate = NULL;
          ((__parsec_chore_t *)self.incarnations)[2].hook = NULL;
        } else
#endif // 0
        {
          tc->incarnations = (__parsec_chore_t *)malloc(2 * sizeof(__parsec_chore_t));
          ((__parsec_chore_t *)tc->incarnations)[0].type = PARSEC_DEV_CPU;
          ((__parsec_chore_t *)tc->incarnations)[0].evaluate = NULL;
          ((__parsec_chore_t *)tc->incarnations)[0].hook = &static_reducer_op<i>;
          ((__parsec_chore_t *)tc->incarnations)[1].type = PARSEC_DEV_NONE;
          ((__parsec_chore_t *)tc->incarnations)[1].evaluate = NULL;
          ((__parsec_chore_t *)tc->incarnations)[1].hook = NULL;
        }

        /* the reduction task does not alter the termination detection because the target task will execute */
        tc->release_task = &parsec_release_task_to_mempool;
        tc->complete_execution = NULL;
      }
    }

    /// define the reducer function to be called when additional inputs are
    /// received on a streaming terminal
    ///   @tparam <i> the index of the input terminal that is used as a streaming terminal
    ///   @param[in] reducer: a function of prototype `void(input_type<i> &a, const input_type<i> &b)`
    ///                       that function should aggregate b into a
    ///   @param[in] size: the default number of inputs that are received in this streaming terminal,
    ///                    for each task
    template <std::size_t i, typename Reducer>
    void set_input_reducer(Reducer &&reducer, std::size_t size) {
      set_input_reducer<i>(std::forward<Reducer>(reducer));
      set_static_argstream_size<i>(size);
    }

    // Returns reference to input terminal i to facilitate connection --- terminal
    // cannot be copied, moved or assigned
    template <std::size_t i>
    std::tuple_element_t<i, input_terminals_type> *in() {
      return &std::get<i>(input_terminals);
    }

    // Returns reference to output terminal for purpose of connection --- terminal
    // cannot be copied, moved or assigned
    template <std::size_t i>
    std::tuple_element_t<i, output_terminalsT> *out() {
      return &std::get<i>(output_terminals);
    }

    // Manual injection of a task with all input arguments specified as a tuple
    template <typename Key = keyT>
    std::enable_if_t<!ttg::meta::is_void_v<Key> && !ttg::meta::is_empty_tuple_v<input_values_tuple_type>, void> invoke(
        const Key &key, const input_values_tuple_type &args) {
      TTG_OP_ASSERT_EXECUTABLE();
      if constexpr(!std::is_same_v<Key, key_type>) {
        key_type k = key; /* cast that type into the key type we know */
        invoke(k, args);
      } else {
        /* trigger non-void inputs */
        set_args(ttg::meta::nonvoid_index_seq<actual_input_tuple_type>{}, key, args);
        /* trigger void inputs */
        using void_index_seq = ttg::meta::void_index_seq<actual_input_tuple_type>;
        set_args(void_index_seq{}, key, ttg::detail::make_void_tuple<void_index_seq::size()>());
      }
    }

    // Manual injection of a key-free task and all input arguments specified as a tuple
    template <typename Key = keyT>
    std::enable_if_t<ttg::meta::is_void_v<Key> && !ttg::meta::is_empty_tuple_v<input_values_tuple_type>, void> invoke(
        const input_values_tuple_type &args) {
      TTG_OP_ASSERT_EXECUTABLE();
      /* trigger non-void inputs */
      set_args(ttg::meta::nonvoid_index_seq<actual_input_tuple_type>{}, args);
      /* trigger void inputs */
      using void_index_seq = ttg::meta::void_index_seq<actual_input_tuple_type>;
      set_args(void_index_seq{}, ttg::detail::make_void_tuple<void_index_seq::size()>());
    }

    // Manual injection of a task that has no arguments
    template <typename Key = keyT>
    std::enable_if_t<!ttg::meta::is_void_v<Key> && ttg::meta::is_empty_tuple_v<input_values_tuple_type>, void> invoke(
        const Key &key) {
      TTG_OP_ASSERT_EXECUTABLE();

      if constexpr(!std::is_same_v<Key, key_type>) {
        key_type k = key; /* cast that type into the key type we know */
        invoke(k);
      } else {
        /* trigger void inputs */
        using void_index_seq = ttg::meta::void_index_seq<actual_input_tuple_type>;
        set_args(void_index_seq{}, key, ttg::detail::make_void_tuple<void_index_seq::size()>());
      }
    }

    // Manual injection of a task that has no key or arguments
    template <typename Key = keyT>
    std::enable_if_t<ttg::meta::is_void_v<Key> && ttg::meta::is_empty_tuple_v<input_values_tuple_type>, void> invoke() {
      TTG_OP_ASSERT_EXECUTABLE();
      /* trigger void inputs */
      using void_index_seq = ttg::meta::void_index_seq<actual_input_tuple_type>;
      set_args(void_index_seq{}, ttg::detail::make_void_tuple<void_index_seq::size()>());
    }

    // overrides TTBase::invoke()
    void invoke() override {
      if constexpr (ttg::meta::is_void_v<keyT> && ttg::meta::is_empty_tuple_v<input_values_tuple_type>)
        invoke<keyT>();
      else
        TTBase::invoke();
    }

  private:
    template<typename Key, typename Arg, typename... Args, std::size_t I, std::size_t... Is>
    void invoke_arglist(std::index_sequence<I, Is...>, const Key& key, Arg&& arg, Args&&... args) {
      using arg_type = std::decay_t<Arg>;
      if constexpr (ttg::meta::is_ptr_v<arg_type>) {
        /* add a reference to the object */
        auto copy = ttg_parsec::detail::get_copy(arg);
        copy->add_ref();
        /* reset readers so that the value can flow without copying */
        copy->reset_readers();
        auto& val = *arg;
        set_arg_impl<I>(key, val, copy);
        ttg_parsec::detail::release_data_copy(copy);
        if constexpr (std::is_rvalue_reference_v<Arg>) {
          /* if the ptr was moved in we reset it */
          arg.reset();
        }
      } else if constexpr (!ttg::meta::is_ptr_v<arg_type>) {
        set_arg<I>(key, std::forward<Arg>(arg));
      }
      if constexpr (sizeof...(Is) > 0) {
        /* recursive next argument */
        invoke_arglist(std::index_sequence<Is...>{}, key, std::forward<Args>(args)...);
      }
    }

  public:
    // Manual injection of a task with all input arguments specified as variadic arguments
    template <typename Key = keyT, typename Arg, typename... Args>
    std::enable_if_t<!ttg::meta::is_void_v<Key> && !ttg::meta::is_empty_tuple_v<input_values_tuple_type>, void> invoke(
        const Key &key, Arg&& arg, Args&&... args) {
      static_assert(sizeof...(Args)+1 == std::tuple_size_v<actual_input_tuple_type>,
                    "Number of arguments to invoke must match the number of task inputs.");
      TTG_OP_ASSERT_EXECUTABLE();
      /* trigger non-void inputs */
      invoke_arglist(ttg::meta::nonvoid_index_seq<actual_input_tuple_type>{}, key,
                     std::forward<Arg>(arg), std::forward<Args>(args)...);
      //set_args(ttg::meta::nonvoid_index_seq<actual_input_tuple_type>{}, key, args);
      /* trigger void inputs */
      using void_index_seq = ttg::meta::void_index_seq<actual_input_tuple_type>;
      set_args(void_index_seq{}, key, ttg::detail::make_void_tuple<void_index_seq::size()>());
    }

    void set_defer_writer(bool value) {
      m_defer_writer = value;
    }

    bool get_defer_writer(bool value) {
      return m_defer_writer;
    }

   public:
    void make_executable() override {
      world.impl().register_tt_profiling(this);
      register_static_op_function();
      ::ttg::TTBase::make_executable();
    }

    /// keymap accessor
    /// @return the keymap
    const decltype(keymap) &get_keymap() const { return keymap; }

    /// keymap setter
    template <typename Keymap>
    void set_keymap(Keymap &&km) {
      keymap = km;
    }

    /// priority map accessor
    /// @return the priority map
    const decltype(priomap) &get_priomap() const { return priomap; }

    /// priomap setter
    /// @arg pm a function that maps a key to an integral priority value.
    template <typename Priomap>
    void set_priomap(Priomap &&pm) {
      priomap = std::forward<Priomap>(pm);
    }

    /// device map setter
    /// The device map provides a hint on which device a task should execute.
    /// TTG may not be able to honor the request and the corresponding task
    /// may execute on a different device.
    /// @arg pm a function that provides a hint on which device the task should execute.
    template<typename Devicemap>
    void set_devicemap(Devicemap&& dm) {
      //static_assert(derived_has_device_op(), "Device map only allowed on device-enabled TT!");
      // TTG_IGNORE_DEVICEMAP=1: leave the choice of device to PaRSEC (by data location and load)
      static const bool ignore = [] {
        const char *e = std::getenv("TTG_IGNORE_DEVICEMAP");
        return e != nullptr && std::atoi(e) != 0;
      }();
      if (ignore) return;
      if constexpr (std::is_same_v<ttg::device::Device, decltype(dm(std::declval<keyT>()))>) {
        // dm returns a Device
        devicemap = std::forward<Devicemap>(dm);
      } else {
        // convert dm return into a Device
        devicemap = [=](const keyT& key) {
          if constexpr (derived_has_cuda_op()) {
            return ttg::device::Device(dm(key), ttg::ExecutionSpace::CUDA);
          } else if constexpr (derived_has_hip_op()) {
            return ttg::device::Device(dm(key), ttg::ExecutionSpace::HIP);
          } else if constexpr (derived_has_level_zero_op()) {
            return ttg::device::Device(dm(key), ttg::ExecutionSpace::L0);
          } else {
            throw std::runtime_error("Unknown device type!");
            return ttg::device::Device{};
          }
        };
      }
    }

    /// device map accessor
    /// @return the device map
    auto get_devicemap() { return devicemap; }

#ifdef TTG_HAVE_COROUTINE
    /// Enable application-driven GPU kernel batching for this TT (requires a
    /// PaRSEC built with kernel batching support; see TTG_HAVE_PARSEC_DEV_BATCH).
    /// Device tasks may then use \sa ttg::device::coop to collect the batch of
    /// sibling tasks the runtime forms using \c matcher and submit a single
    /// (batched) kernel on behalf of all of them. If the linked PaRSEC lacks
    /// batching support, or batching is disabled at runtime, this has no
    /// effect and every task behaves as a singleton batch (as if this were
    /// never called), so device task code does not need to special-case it.
    /// @arg matcher returns true if \c candidate may be collected into the
    ///      same batch as \c head; only ever called with tasks of this TT.
    /// @arg max_batch_size upper bound on the number of tasks (including the
    ///      head) collected into a single batch.
    template <typename Matcher>
    void set_batch_matcher(Matcher&& matcher, std::size_t max_batch_size) {
      static_assert(!ttg::meta::is_void_v<keyT>, "Batching requires a non-void key type!");
      m_batch_matcher = std::forward<Matcher>(matcher);
      m_max_batch_size = std::max(std::size_t{1}, max_batch_size);
      /* Only now, with a matcher actually installed, mark the device incarnation
       * eligible for parsec_gpu_task_collect_batch(); see TTG_PARSEC_BATCH_CHORE_BIT. */
      if (nullptr != self.incarnations) {
        ((__parsec_chore_t *)self.incarnations)[0].type |= TTG_PARSEC_BATCH_CHORE_BIT;
      }
    }

    /// Allow the device tasks of this TT to be batched together with those of
    /// every other TT that joined the same \c group (by default, only tasks of
    /// the same TT are batched together). All TTs of a group must have the
    /// same type, typically several instances created by the same factory
    /// function. A batch is formed using the matcher and maximum batch size of
    /// the TT of its first task (\sa set_batch_matcher), so the TTs of a group
    /// should use equivalent ones. Must be called before any task of this TT
    /// is executed.
    /// @throw std::logic_error if a TT of a different type joined \c group
    void set_batch_group(ttg::device::batch_group group) {
      static_assert(!ttg::meta::is_void_v<keyT>, "Batching requires a non-void key type!");
      group.join<TT>();
      m_batch_group = std::move(group);
    }

    /// @return the identifier shared by all TTs whose tasks may be batched
    ///         together with this TT's (\sa set_batch_group)
    const void *batch_class() const {
      return m_batch_group ? m_batch_group->id() : static_cast<const void *>(self.incarnations);
    }

    /// @return true if \sa set_batch_matcher was called with a matcher
    bool batching_enabled() const {
      if constexpr (ttg::meta::is_void_v<keyT>) {
        return false;
      } else {
        return static_cast<bool>(m_batch_matcher);
      }
    }
#endif  // TTG_HAVE_COROUTINE

    /// add a shared constraint
    /// the constraint must provide a valid override of `check_key(key)`
    template<typename Constraint>
    void add_constraint(std::shared_ptr<Constraint> c) {
      std::size_t cid = constraints_check.size();
      if constexpr(ttg::meta::is_void_v<keyT>) {
        c->add_listener([this, cid](){ this->release_constraint(cid); }, this);
        constraints_check.push_back([c, this](){ return c->check(this); });
        constraints_complete.push_back([c, this](const keyT& key){ c->complete(this); return true; });
      } else {
        c->add_listener([this, cid](const std::span<keyT>& keys){ this->release_constraint(cid, keys); }, this);
        constraints_check.push_back([c, this](const keyT& key){ return c->check(key, this); });
        constraints_complete.push_back([c, this](const keyT& key){ c->complete(key, this); return true; });
      }
    }

    /// add a constraint
    /// the constraint must provide a valid override of `check_key(key)`
    template<typename Constraint>
    void add_constraint(Constraint&& c) {
      // need to make this a shared_ptr since it's shared between different callbacks
      this->add_constraint(std::make_shared<Constraint>(std::forward<Constraint>(c)));
    }

    /// add a shared constraint
    /// the constraint must provide a valid override of `check_key(key, map(key))`
    /// ths overload can be used to provide different key mapping functions for each TT
    template<typename Constraint, typename Mapper>
    void add_constraint(std::shared_ptr<Constraint> c, Mapper&& map) {
      static_assert(std::is_same_v<typename Constraint::key_type, keyT>);
      std::size_t cid = constraints_check.size();
      if constexpr(ttg::meta::is_void_v<keyT>) {
        c->add_listener([this, cid](){ this->release_constraint(cid); }, this);
        constraints_check.push_back([map, c, this](){ return c->check(map(), this); });
        constraints_complete.push_back([map, c, this](){ c->complete(map(), this); return true; });
      } else {
        c->add_listener([this, cid](const std::span<keyT>& keys){ this->release_constraint(cid, keys); }, this);
        constraints_check.push_back([map, c, this](const keyT& key){ return c->check(key, map(key), this); });
        constraints_complete.push_back([map, c, this](const keyT& key){ c->complete(key, map(key), this); return true; });
      }
    }

    /// add a shared constraint
    /// the constraint must provide a valid override of `check_key(key, map(key))`
    /// ths overload can be used to provide different key mapping functions for each TT
    template<typename Constraint, typename Mapper>
    void add_constraint(Constraint c, Mapper&& map) {
      // need to make this a shared_ptr since it's shared between different callbacks
      this->add_constraint(std::make_shared<Constraint>(std::forward<Constraint>(c)), std::forward<Mapper>(map));
    }

    // Register the static_op function to associate it to instance_id
    void register_static_op_function(void) {
      int rank;
      MPI_Comm_rank(MPI_COMM_WORLD, &rank);
      ttg::trace("ttg_parsec(", rank, ") Inserting into static_id_to_op_map at ", get_instance_id());
      static_set_arg_fct_call_t call = std::make_pair(&TT::static_set_arg, this);
      auto &world_impl = world.impl();
      static_map_mutex.lock();
      static_id_to_op_map.insert(std::make_pair(get_instance_id(), call));
      if (delayed_unpack_actions.count(get_instance_id()) > 0) {
        auto tp = world_impl.taskpool();

        ttg::trace("ttg_parsec(", rank, ") There are ", delayed_unpack_actions.count(get_instance_id()),
                   " messages delayed with op_id ", get_instance_id());

        auto se = delayed_unpack_actions.equal_range(get_instance_id());
        std::vector<static_set_arg_fct_arg_t> tmp;
        for (auto it = se.first; it != se.second;) {
          assert(it->first == get_instance_id());
          tmp.push_back(std::move(it->second));
          it = delayed_unpack_actions.erase(it);
        }
        static_map_mutex.unlock();

        for (auto& it : tmp) {
          if(ttg::tracing())
            ttg::print("ttg_parsec(", rank, ") Unpacking delayed message (", ", ", get_instance_id(), ", ",
                       std::get<1>(it).get(), ", ", std::get<2>(it), ")");
          int rc = detail::static_unpack_msg(&parsec_ce, world_impl.parsec_ttg_tag(), std::get<1>(it).get(), std::get<2>(it),
                                             std::get<0>(it), NULL);
          assert(rc == 0);
        }

        tmp.clear();
      } else {
        static_map_mutex.unlock();
      }
    }
  };

#include "ttg/make_tt.h"

}  // namespace ttg_parsec

/**
 * The PaRSEC backend tracks data copies so we make a copy of the data
 * if the data is not being tracked yet or if the data is not const, i.e.,
 * the user may mutate the data after it was passed to send/broadcast.
 */
template <>
struct ttg::detail::value_copy_handler<ttg::Runtime::PaRSEC> {
 private:
  ttg_parsec::detail::ttg_data_copy_t *copy_to_remove = nullptr;
  bool do_release = true;

 public:
  value_copy_handler() = default;
  value_copy_handler(const value_copy_handler& h) = delete;
  value_copy_handler(value_copy_handler&& h)
  : copy_to_remove(h.copy_to_remove)
  {
    h.copy_to_remove = nullptr;
  }

  value_copy_handler& operator=(const value_copy_handler& h) = delete;
  value_copy_handler& operator=(value_copy_handler&& h)
  {
    std::swap(copy_to_remove, h.copy_to_remove);
    return *this;
  }

  ~value_copy_handler() {
    if (nullptr != copy_to_remove) {
      ttg_parsec::detail::remove_data_copy(copy_to_remove, ttg_parsec::detail::parsec_ttg_caller);
      if (do_release) {
        ttg_parsec::detail::release_data_copy(copy_to_remove);
      }
    }
  }

  template <typename Value>
  inline std::conditional_t<std::is_reference_v<Value>,Value,Value&&> operator()(Value &&value) {
    constexpr auto value_is_rvref = std::is_rvalue_reference_v<decltype(value)>;
    using value_type = std::remove_reference_t<Value>;
    static_assert(value_is_rvref ||
                  std::is_copy_constructible_v<std::decay_t<Value>>,
                  "Data sent without being moved must be copy-constructible!");

    auto caller = ttg_parsec::detail::parsec_ttg_caller;
    if (nullptr == caller) {
      throw std::runtime_error("ERROR: ttg::send or ttg::broadcast called outside of a task!");
    }

    ttg_parsec::detail::ttg_data_copy_t *copy;
    copy = ttg_parsec::detail::find_copy_in_task(caller, &value);
    value_type *value_ptr = &value;
    if (nullptr == copy) {
      /**
       * the value is not known, create a copy that we can track
       * depending on Value, this uses either the copy or move constructor
       */
      copy = ttg_parsec::detail::create_new_datacopy(std::forward<Value>(value));
      bool inserted = ttg_parsec::detail::add_copy_to_task(copy, caller);
      assert(inserted);
      value_ptr = reinterpret_cast<value_type *>(copy->get_ptr());
      copy_to_remove = copy;
    } else {
      if constexpr (value_is_rvref) {
        /* this copy won't be modified anymore so mark it as read-only */
        copy->reset_readers();
      }
    }
    /* We're coming from a writer so mark the data as modified.
     * That way we can force a pushout in prepare_send if we move to read-only tasks (needed by PaRSEC). */
    caller->data_flags = ttg_parsec::detail::ttg_parsec_data_flags::IS_MODIFIED;
    if constexpr (value_is_rvref)
      return std::move(*value_ptr);
    else
      return *value_ptr;
  }

  template<typename Value>
  inline std::add_lvalue_reference_t<Value> operator()(ttg_parsec::detail::persistent_value_ref<Value> vref) {
    auto caller = ttg_parsec::detail::parsec_ttg_caller;
    if (nullptr == caller) {
      throw std::runtime_error("ERROR: ttg::send or ttg::broadcast called outside of a task!");
    }
    ttg_parsec::detail::ttg_data_copy_t *copy;
    copy = ttg_parsec::detail::find_copy_in_task(caller, &vref.value_ref);
    if (nullptr == copy) {
      // no need to create a new copy since it's derived from the copy already
      copy = const_cast<ttg_parsec::detail::ttg_data_copy_t *>(static_cast<const ttg_parsec::detail::ttg_data_copy_t *>(&vref.value_ref));
      bool inserted = ttg_parsec::detail::add_copy_to_task(copy, caller);
      assert(inserted);
      copy_to_remove = copy; // we want to remove the copy from the task once done sending
      do_release = true; // we don't release the copy since we didn't allocate it
      copy->add_ref(); // add a reference so that TTG does not attempt to delete this object
      copy->add_ref(); // add another reference so that TTG never attempts to free this copy
      if (copy->num_readers() == 0) {
        /* add at least one reader (the current task) */
        copy->increment_readers<false>();
      }
    }
    return vref.value_ref;
  }

  template <typename Value>
  inline const Value &operator()(const Value &value) {
    auto caller = ttg_parsec::detail::parsec_ttg_caller;
    if (nullptr == caller) {
      throw std::runtime_error("ERROR: ttg::send or ttg::broadcast called outside of a task!");
    }
    ttg_parsec::detail::ttg_data_copy_t *copy;
    copy = ttg_parsec::detail::find_copy_in_task(caller, &value);
    const Value *value_ptr = &value;
    if (nullptr == copy) {
      /**
       * the value is not known, create a copy that we can track
       * depending on Value, this uses either the copy or move constructor
       */
      copy = ttg_parsec::detail::create_new_datacopy(value);
      bool inserted = ttg_parsec::detail::add_copy_to_task(copy, caller);
      assert(inserted);
      value_ptr = reinterpret_cast<Value *>(copy->get_ptr());
      copy_to_remove = copy;
    }
    caller->data_flags = ttg_parsec::detail::ttg_parsec_data_flags::NONE;
    return *value_ptr;
  }

};

#endif  // PARSEC_TTG_H_INCLUDED
// clang-format on
