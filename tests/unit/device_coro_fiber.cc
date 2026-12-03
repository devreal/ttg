// SPDX-License-Identifier: BSD-3-Clause
// The device task tests of device_coro.cc, with the device tasks run as fibers
// (see ttg/device/fiber.h) instead of coroutines.
#include "ttg/config.h"
#if defined(TTG_HAVE_DEVICE_FIBERS)
#define TTG_DEVICE_USE_FIBERS 1
#include "device_coro.cc"
#endif  // defined(TTG_HAVE_DEVICE_FIBERS)
