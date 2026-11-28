// SPDX-License-Identifier: BSD-3-Clause

#include "cuda_kernel.h"

#ifdef TTG_HAVE_CUDA

static __global__ void cu_increment_buffer(double* buffer, double* scratch) {
  // Thread index
  int tx = threadIdx.x;

  buffer[tx] += 1.0;
  if (tx == 0 && scratch != nullptr) {
    *scratch += 1.0;
  }
}

void increment_buffer(double* buffer, std::size_t buffer_size, double* scratch, std::size_t scratch_size) {

  cu_increment_buffer<<<1, buffer_size>>>(buffer, scratch);

}

static __global__ void cu_copy_add(double* dst, const double* src, std::size_t n, double add) {
  std::size_t i = blockIdx.x * (std::size_t)blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[i] + add;
}

void scratch_roundtrip(double* buffer, std::size_t n, double* scratch_a, double* scratch_b, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const unsigned nblocks = (n + 127) / 128;
  cu_copy_add<<<nblocks, 128, 0, s>>>(scratch_a, buffer, n, 1.0);
  cu_copy_add<<<nblocks, 128, 0, s>>>(scratch_b, scratch_a, n, 0.0);
  cu_copy_add<<<nblocks, 128, 0, s>>>(buffer, scratch_b, n, 0.0);
}

#endif // TTG_HAVE_CUDA