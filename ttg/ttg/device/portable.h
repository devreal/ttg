// SPDX-License-Identifier: BSD-3-Clause
//
// Macros to write device task bodies that compile either as C++20 coroutines
// (ttg::device::Task, the default) or as stackful fibers (see ttg/device/fiber.h),
// e.g., to compare both implementations with the same source:
//
//   auto tt = ttg::make_tt<ttg::ExecutionSpace::CUDA>(
//       [](const int& key, Value&& v) -> TTG_DEVICE_TASK {
//         TTG_DEVICE_AWAIT(ttg::device::select(v.buffer));
//         launch_kernel(...);
//         TTG_DEVICE_AWAIT(ttg::device::wait(v.buffer));
//         TTG_DEVICE_AWAIT(ttg::device::forward(ttg::device::send<0>(key, std::move(v))));
//       }, ...);
//
// Define TTG_DEVICE_USE_FIBERS before including this header (typically on the command line)
// to compile the task bodies as fibers. A task body using TTG_DEVICE_AWAIT must not use
// `return` with a value; `TTG_DEVICE_RETURN;` ends the task body early in either mode.

#ifndef TTG_DEVICE_PORTABLE_H
#define TTG_DEVICE_PORTABLE_H

#include "ttg/config.h"
#include "ttg/device/task.h"

#if defined(TTG_DEVICE_USE_FIBERS)

#if !defined(TTG_HAVE_DEVICE_FIBERS)
#error "TTG_DEVICE_USE_FIBERS requires TTG configured with TTG_ENABLE_DEVICE_FIBERS=ON"
#endif

/// the return type of a device task body
#define TTG_DEVICE_TASK void
/// suspend the device task until the runtime resumes it, see ttg::device::await
#define TTG_DEVICE_AWAIT(...) ::ttg::device::await(__VA_ARGS__)
/// end the device task body
#define TTG_DEVICE_RETURN return

#else  // defined(TTG_DEVICE_USE_FIBERS)

#define TTG_DEVICE_TASK ::ttg::device::Task
#define TTG_DEVICE_AWAIT(...) co_await (__VA_ARGS__)
#define TTG_DEVICE_RETURN co_return

#endif  // defined(TTG_DEVICE_USE_FIBERS)

#endif  // TTG_DEVICE_PORTABLE_H
