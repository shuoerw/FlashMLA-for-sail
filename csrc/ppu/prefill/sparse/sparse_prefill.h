/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/
#pragma once

#include <type_traits>

#include "params.h"
#include "kerutils/host/host.h"

#include "prefill/sparse/sparse_prefill_wg.cuh"
#include "prefill/sparse/sparse_prefill_std.cuh"
#include "prefill/sparse/sparse_prefill_h128_verify.cuh"

namespace flashmla::dsa::hs64 {

// Implemented alongside decode to share the M64N64 attention pipeline.
template<int HeadDim, int Arch>
void run_flash_sparse_prefill_fwd_hs64(SparsePrefillParams &params);

} // namespace flashmla::dsa::hs64

namespace flash {

// Keep both halves of the reduction over each 64-key block on the same
// warps. Smaller groups of heads give the last wave more independent CTAs.
inline void run_h128_shared_kv(SparsePrefillParams &params, int num_sms) {
    using T = cutlass::bfloat16_t;
    const int tail_rows = params.s_q % num_sms;
    if (tail_rows == 0 || 2 * tail_rows > num_sms) {
        run_flash_sparse_prefill_fwd<H128SharedKvTraits, true>(params);
        return;
    }

    auto main = params;
    main.s_q -= tail_rows;
    run_flash_sparse_prefill_fwd<H128SharedKvTraits, true>(main);

    auto tail = params;
    tail.s_q = tail_rows;
    const int64_t first = main.s_q;
    const int64_t first_head = first * params.h_q;
    tail.q = static_cast<T *>(params.q) + first * params.stride_q_s_q;
    tail.indices += first * params.stride_indices_s_q;
    tail.topk_length += first;
    tail.out = static_cast<T *>(params.out) + first_head * params.d_v;
    tail.max_logits = static_cast<float *>(params.max_logits) + first_head;
    tail.lse = static_cast<float *>(params.lse) + first_head;

    if (4 * tail_rows <= num_sms) {
        run_flash_sparse_prefill_fwd<H128TailTraits<32>, true>(tail);
    } else {
        run_flash_sparse_prefill_fwd<H128TailTraits<64>, true>(tail);
    }
}

} // namespace flash

template<typename T>
void run_sparse_prefill_fwd_dispatch(SparsePrefillParams& params) {
    // constexpr int B_H = 64; // kBlockM
    constexpr int B_TOPK = 64;    // kBlockM
    // constexpr int NUM_THREADS = 128*4; // 16*32
    // static constexpr float MAX_INIT_VAL = -1e30;    // We use this number as the initial value for mi (max logits)

    FLASH_ASSERT(params.h_kv == 1);
    if constexpr (std::is_same_v<T, cutlass::bfloat16_t>) {
        if (params.h_q == 8 && params.h_kv == 1 &&
            params.d_qk == 512 && params.d_v == 512 &&
            params.topk > 0 && params.topk % 64 == 0) {
            const auto *props = at::cuda::getCurrentDeviceProperties();
            if (props->major == 8 && props->minor == 9) {
                using H8Traits = Flash_fwd_kernel_traits<
                    512, 16, 32, 8, false, false, T, 512, true, false,
                    1, 1, 32, 2, 2>;
                DISPATCH_BOOLEAN_FLAG(params.topk_length != nullptr, HAVE_TOPK_LENGTH, [&]() {
                    run_flash_sparse_prefill_fwd<H8Traits, HAVE_TOPK_LENGTH>(params);
                });
                return;
            }
        }
    }
    FLASH_ASSERT(params.topk % (2*B_TOPK) == 0);   // To save some boundry checkings
    FLASH_ASSERT(params.topk > 0);
    // FLASH_ASSERT(params.h_q % B_H == 0);

    if constexpr (std::is_same_v<T, cutlass::bfloat16_t>) {
        if (params.head_max != nullptr && params.h_q == 128) {
            run_flash_sparse_prefill_fwd_wg<T, 89, 512, true>(params);
            return;
        }
    }

    // The double-warpgroup pipeline amortizes its setup on long topk;
    // retain the standard prefill kernel for short sparse rows.
    const bool use_hs64 = params.h_q % 128 == 64 && params.h_kv == 1 &&
        params.topk >= 512;
    // Query device properties only for the eligible short-query WI domain.
    bool short_query_wi = std::is_same_v<T, cutlass::bfloat16_t> &&
        params.d_qk == 512 && params.d_v == 512 &&
        params.h_q == 128 && params.h_kv == 1 &&
        (params.topk == 1152 || params.topk == 8320) && params.topk_length != nullptr &&
        params.s_q < 256 && params.s_kv >= params.topk;
    if (short_query_wi) {
        const auto *props = at::cuda::getCurrentDeviceProperties();
        short_query_wi = props->major == 8 && props->minor == 9 &&
            params.s_q >= 6 * props->multiProcessorCount;
    }
    const bool warp_interleave = (((params.s_q % 128 == 0) || (params.s_q > 256)) &&
        params.h_q == 128 && params.s_kv >= params.topk) || short_query_wi;

    if constexpr (std::is_same_v<T, cutlass::bfloat16_t>) {
        if (use_hs64) {
            DISPATCH_HEAD_DIM(params.d_qk, HEAD_DIM_QK, [&]() {
                if (is_sm89_or_newer()) {
                    flashmla::dsa::hs64::run_flash_sparse_prefill_fwd_hs64<HEAD_DIM_QK, 89>(params);
                } else {
                    flashmla::dsa::hs64::run_flash_sparse_prefill_fwd_hs64<HEAD_DIM_QK, 80>(params);
                }
            });
            return;
        }
    }

    if (warp_interleave) {
        DISPATCH_HEAD_DIM(params.d_qk, HEAD_DIM_QK, [&]() {
            if (!is_sm89_or_newer()) {
                run_flash_sparse_prefill_fwd_wg<cutlass::bfloat16_t, 80, HEAD_DIM_QK>(params);
            } else {
                if constexpr (std::is_same_v<T, cutlass::bfloat16_t>) {
                    if (params.topk == 128 && params.topk_length != nullptr) {
                        using ShortTraits = Flash_fwd_kernel_traits<
                            HEAD_DIM_QK, 64, 32, 8, false, false, T, 512, true, false,
                            4, 1, 32, 2, 8>;
                        run_flash_sparse_prefill_fwd<ShortTraits, true, true>(params);
                        return;
                    }
                }
                run_flash_sparse_prefill_fwd_wg<cutlass::bfloat16_t, 89, HEAD_DIM_QK>(params);
            }
        });
        return;
    }

    // Keep the existing head-max and warp-interleaved paths above.
    // For the remaining H128 tiles, share KV without changing the 64-key
    // softmax update or the order of the PV accumulation.
    if constexpr (std::is_same_v<T, cutlass::bfloat16_t>) {
        if (params.h_q == 128 && params.d_qk == 512 && params.d_v == 512 &&
            params.topk_length && (params.topk == 2176 || params.topk == 8320) &&
            params.s_q >= 32 && params.s_kv > 0) {
            const auto *props = at::cuda::getCurrentDeviceProperties();
            if (props->major == 8 && props->minor == 9 && props->multiProcessorCount == 39) {
                // Before the candidate list fills up, many causal rows are short.
                // Use one CTA per row, keeping the 64-key accumulation order.
                if (params.s_q >= 512 && params.s_kv < params.topk && params.h_kv == 1 &&
                    params.stride_q_h_q == 512 && params.stride_q_s_q == 128 * 512 &&
                    params.stride_kv_s_kv == 512) {
                    flash::run_h128_prefill_rows(params);
                    return;
                }
                // Exact 160-row decomposition for a 39-CU device. The
                // head-max and warp-interleaved paths have priority above.
                if (params.s_q == 160 && params.stride_q_h_q == 512 &&
                    params.stride_q_s_q == 128 * 512 && params.stride_kv_s_kv == 512) {
                    if (params.topk == 8320) {
                        flash::run_h128_verify<true>(params);
                    } else {
                        flash::run_h128_verify<false>(params);
                    }
                    return;
                }
                flash::run_h128_shared_kv(params, props->multiProcessorCount);
                return;
            }
        }
    }

    constexpr bool USE_MMA_M8 = 0;
    constexpr static int kBlockN = 64;
    SEQLENG_SWITCH_ALIGN(params.h_q, [&] {
        // constexpr static int kBlockM = 64;
        constexpr int AtomLayoutQ = kBlockM / 16;
        constexpr int AtomLayoutP = 1;
        constexpr int kNwarps = 16;
        constexpr bool Is_Q_in_regs = 0; //(kBlockM == 16) ? 1 : 0;

        DISPATCH_HEAD_DIM(params.d_qk, HEAD_DIM_QK, [&]() {
            DISPATCH_BOOLEAN_FLAG(params.topk_length != nullptr, HAVE_TOPK_LENGTH, [&]() {
                // Small query batches retain full QK parallelism to minimize latency.
                DISPATCH_BOOLEAN_FLAG(params.s_q >= 32, REDUCE_QK_WARPS, [&]() {
                    constexpr bool reduce_qk_warps = REDUCE_QK_WARPS && kBlockM == 64 &&
                        std::is_same_v<T, cutlass::bfloat16_t>;
                    if constexpr (HAVE_TOPK_LENGTH && reduce_qk_warps && HEAD_DIM_QK == 512) {
                        if (params.h_q == 64 && params.topk == 128) {
                            const auto *props = at::cuda::getCurrentDeviceProperties();
                            constexpr int kMinCtaWaves = 8;
                            if ((props->major > 8 || (props->major == 8 && props->minor >= 9)) &&
                                params.s_q >= kMinCtaWaves * props->multiProcessorCount) {
                                using ShortTraits = Flash_fwd_kernel_traits<
                                    512, 64, 32, 8, false, false, T, 512, true, false, 4, 1, 32, 2, 8>;
                                run_flash_sparse_prefill_fwd<ShortTraits, true, true>(params);
                                return;
                            }
                        }
                    }
                    constexpr int kNwarps0 = AtomLayoutQ * (reduce_qk_warps ? 2 : kBlockN / 16);
                    run_flash_sparse_prefill_fwd<Flash_fwd_kernel_traits<
                        HEAD_DIM_QK/*Headdim*/, kBlockM, kBlockN, kNwarps,
                        Is_Q_in_regs/*Is_Q_in_regs*/, Is_Q_in_regs/*Share_Q_K_smem*/, T, 512/*Headdim_V*/,
                        1/*CrossCut*/, USE_MMA_M8/*USE_MMA_M8*/, AtomLayoutQ, AtomLayoutP,
                        kBlockN/*kBlockNPagedPerAiuLoad*/, 2/*kStages*/, kNwarps0
                        >, HAVE_TOPK_LENGTH>(params);
                });
            });
        });
    });
}
