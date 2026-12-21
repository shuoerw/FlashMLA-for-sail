#pragma once

// These Torch tensors are used by host dispatch only. Parse their headers in
// host mode so CUDA half/complex intrinsics do not collide with native Actlize.
#pragma push_macro("__CUDACC__")
#pragma push_macro("__CUDA_ARCH__")
#pragma push_macro("__CUDA__")
#undef __CUDACC__
#undef __CUDA_ARCH__
#undef __CUDA__
#include <torch/extension.h>
#pragma pop_macro("__CUDA__")
#pragma pop_macro("__CUDA_ARCH__")
#pragma pop_macro("__CUDACC__")
