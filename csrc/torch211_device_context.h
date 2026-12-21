#pragma once

// Device translation units only need this host-side property query. Importing
// ATen/Context.h also imports CUDA-compatible half/complex implementations,
// which conflict with the native PPU types used by Actlize.
#if defined(__CUDACC__) || defined(__HGGCCC__)
#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAException.h>
// Torch's macro stores cudaError_t, while native SDK calls return hggcError_t.
// Preserve Torch's check implementation without requiring implicit enum casts.
#undef C10_CUDA_CHECK
#define C10_CUDA_CHECK(EXPR) \
  do { \
    const auto flashmla_status = (EXPR); \
    c10::cuda::c10_cuda_check_implementation( \
        static_cast<int32_t>(flashmla_status), __FILE__, __func__, \
        static_cast<uint32_t>(__LINE__), true); \
  } while (0)
namespace at::cuda {
cudaDeviceProp* getCurrentDeviceProperties();
}
#else
#include <ATen/cuda/CUDAContext.h>
#endif
