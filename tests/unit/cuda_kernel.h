// SPDX-License-Identifier: BSD-3-Clause
#include "ttg/config.h"
#include <cinttypes>

void increment_buffer(double* buffer, std::size_t buffer_size, double* scratch, std::size_t scratch_size);
/* buffer -> scratch_a (+1) -> scratch_b -> buffer, as three kernels on `stream` (a cudaStream_t) */
void scratch_roundtrip(double* buffer, std::size_t n, double* scratch_a, double* scratch_b, void* stream);
