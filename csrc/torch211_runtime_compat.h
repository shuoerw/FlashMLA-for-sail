#pragma once

#if defined(__CUDACC__) || defined(__HGGCCC__)
#include <hggc_runtime_api.hpp>
#include <hggc_bf16.h>
#include <hggc_fp8.h>
// Native Actlize types must also back the CUDA-spelled vector types in the
// shared PPU kernel headers; no conversion or arithmetic is performed here.
using __nv_bfloat16 = __ppu_bfloat16;
using __nv_bfloat162 = __ppu_bfloat162;
using __nv_fp8_e4m3 = __hg_fp8_e4m3;
using __nv_fp8x2_e4m3 = __hg_fp8x2_e4m3;
using __nv_fp8x4_e4m3 = __hg_fp8x4_e4m3;
#else
#include <cuda_runtime.h>
#include <hggc_runtime_api.h>
#endif
