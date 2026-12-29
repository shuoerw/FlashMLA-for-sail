/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/
#pragma once

#include <c10/core/Allocator.h>
#include "sparse_prefill_std.cuh"

namespace flash {

struct H128VerifyTraits : H128SharedKvTraits {
    using GmemTiledCopyO = decltype(make_tiled_copy(
        Copy_Atom<DefaultCopy, cutlass::bfloat16_t>{},
        Layout<Shape<_64, _8>, Stride<_8, _1>>{},
        Layout<Shape<_1, _8>>{}));
};

// This schedule assigns 160 queries to 39 resident CTAs. Each split
// saves the FP32 accumulator, two partial sums and two running maxima
// per thread. Resume at a 64-key boundary in the original key order.
// WholeRow reuses the KV pipeline for prefill without splitting a query.
template<bool LongK, bool Prefix, bool WholeRow = false, typename Kernel_traits = H128VerifyTraits,
         bool CheckPrefix = false>
__global__ void __launch_bounds__(Kernel_traits::kNThreads, 1, 1)
flash_sparse_h128_verify(__grid_constant__ const SparsePrefillParams params, float *saved, int count, int offset_tiles) {
    constexpr int Keep = Kernel_traits::kKeepSteps;
    constexpr int kIndexGroupStride = 16;
    using Element = typename Kernel_traits::Element;
    using ElementAccum = typename Kernel_traits::ElementAccum;
    using index_t = typename Kernel_traits::index_t;

    constexpr int kBlockM = Kernel_traits::kBlockM;
    constexpr int kBlockN = Kernel_traits::kBlockN;
    constexpr int kHeadDim = Kernel_traits::kHeadDim;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int kNWarps = Kernel_traits::kNWarps;
    constexpr int kNWarps0 = Kernel_traits::kNWarps0;
    constexpr int AtomLayoutQ = Kernel_traits::AtomLayoutQ;
    constexpr int AtomLayoutP = Kernel_traits::AtomLayoutP;
    constexpr bool USE_MMA_M8 = Kernel_traits::USE_MMA_M8;
    constexpr int MMA_ATOM_K_M = Kernel_traits::USE_MMA_M8 ? 1 : 2;
    constexpr int MMA_ATOM_M = USE_MMA_M8 ? 8 : 16;

#if DSA_SIM_AIU
    using KVCacheGmem = KVCacheGmemBf16SimAIU<Element, kBlockN, Kernel_traits::kNThreads, kHeadDim>;
    using SmemLayoutKSim = typename KVCacheGmem::SmemLayoutKSim;
#else
    using KVCacheGmem = KVCacheGmemBf16<Element, kBlockN, Kernel_traits::kNThreads, kHeadDim>;
#endif
    using SmemLayoutKNoAiu = typename KVCacheGmem::SmemLayoutK;
    using GmemTiledCopyKNoAiu = typename KVCacheGmem::GmemTiledCopy;
    using SmemLayoutVtNoAiu = typename KVCacheGmem::SmemLayoutVtransposed;
    using SmemLayoutVtNoSwizzle = typename KVCacheGmem::SmemLayoutVtransposedNoSwizzle;

    extern __shared__ char smem_[];

    const int tidx = threadIdx.x;

    static_assert(kBlockM == 128 && kBlockN == 64 && kNWarps == 16);
    static_assert(AtomLayoutQ == 8 && AtomLayoutP == 4 && Keep == 8);
    constexpr int m_block = 0;
    const int block = blockIdx.x;

    constexpr int cus = 39;
    const int tail = params.s_q % cus;
    const int complete = params.s_q / cus;
    const bool last = block >= 35;
    const int rows = WholeRow ? 1 : LongK ? (Prefix ? 2 : (last ? 3 : 4))
                           : (Prefix ? 1 : complete + (block < tail));
    #pragma unroll 1
    for (int z = 0; z < rows; ++z) {
        bool part;
        int slot, cut;
        index_t s_q_idx;
        if constexpr (WholeRow) {
            // Causal rows near the end usually have the most work.
            s_q_idx = params.s_q - 1 - block;
            part = false;
            slot = cut = 0;
        } else if constexpr (LongK) {
            // Four chains of length 10, 10, 10 and 9. The right query
            // of CTA b and the left query of b+4 have complementary
            // cuts. Their suffixes together cost one full query.
            const int n = block % 4 == 3 ? 9 : 10;
            const int level = block / 4;
            const int tiles = params.topk / 64;
            const int right = (tiles * (level + 1) + n / 2) / n;
            part = Prefix ? (z == 0 ? level != 0 : !last) : (!last && z < 2);
            slot = Prefix ? 2 * block + z : 2 * block + 1 + z * 7;
            int whole = 78 + block + 39 * (last ? z : z - 2);
            if (last && z == 2) whole -= 35;
            s_q_idx = Prefix || part ? slot : whole;
            const int split = Prefix ? (z == 1 ? right : tiles - (tiles * level + n / 2) / n)
                                     : (z == 0 ? right : tiles - right);
            cut = part ? split + offset_tiles : tiles;
        } else {
            // Prefix only the rows of the four CTAs with extra work.
            const int first = Prefix ? block / count * (complete + 1) + block % count
                                     : block * complete + min(block, tail);
            part = Prefix || (block < tail && z < count);
            slot = Prefix ? block : block * count + z;
            s_q_idx = first + z;
            cut = offset_tiles;
        }
        float *ptr = WholeRow ? nullptr : saved + (part ? slot : 0) * 132 * 512 + tidx;
        const int length = __ldg(params.topk_length + s_q_idx);
        // A partial row that fits in the prefix is handled entirely
        // in the second launch. No scratch is read for those rows.
        if (Prefix && part && length <= cut * 64) continue;
        const int start = !Prefix && part && length > cut * 64 ? cut : 0;
        const int topk_length = Prefix ? min(length, cut * 64) : length - start * 64;
        const int lane_idx = tidx % 32;
        const int warp_idx = cutlass::canonical_warp_idx_sync();

        const int load_col_idx = tidx/8; // 0~64
        // col = col_x * 16 + col_y * 4 + col_z; -> col_in_indices = col_z * 16 + col_x * 4 + col_y;
        // (col_x, col_y, col_z) = (col_load / 16, (col_load % 16) / 4, col_load % 4) ->
#if ACOMPUTE_VERSION ==10000
        const int col_in_indices = (lane_idx / 8) * kIndexGroupStride + warp_idx;
#else
        const int col_in_indices = load_col_idx;
#endif

        const int n_block_max = (topk_length + 63) / 64;
        int* gIndices_ptr = params.indices + s_q_idx * params.stride_indices_s_q + start*64 + load_col_idx;
        int nxt_token_idx = __ldg(gIndices_ptr);

        // With fewer keys than the selection width, sorted Top-K often spans
        // a complete causal prefix. Verify the actual indices on every replay.
        // Only vector-load from aligned, padded rows (checked by the launcher).
        bool bad_prefix = false;
        if constexpr (CheckPrefix) {
            static_assert(WholeRow && !Prefix);
            const int* ids = gIndices_ptr - load_col_idx;
            const int64_t first = __ldg(ids);
            bad_prefix = first < 0 || first + topk_length > params.s_kv;
            #pragma unroll 2
            for (int j = tidx * 4; j < topk_length; j += kNWarps * 32 * 4) {
                const int4 keys = __ldg(reinterpret_cast<const int4*>(ids + j));
                const int64_t expected = first + j;
                bad_prefix |= (keys.x != expected) |
                              (j + 1 < topk_length && keys.y != expected + 1) |
                              (j + 2 < topk_length && keys.z != expected + 2) |
                              (j + 3 < topk_length && keys.w != expected + 3);
            }
        }
        const index_t row_offset_q = s_q_idx * params.stride_q_s_q + m_block * (kBlockM * params.stride_q_h_q);
        Tensor gQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.q) + row_offset_q),
                                Shape<Int<kBlockM>, Int<kHeadDim>>{},
                                make_stride(params.stride_q_h_q, _1{}));
        Tensor gK = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.kv)),
                                Shape<Int<kBlockN>, Int<kHeadDim>>{},
                                make_stride(params.stride_kv_s_kv, _1{})); // may not used

        // smem
        // Stage one borrows the Q prefix that the prologue keeps in registers.
        auto storage = make_smem_ptr(reinterpret_cast<Element*>(smem_));
        Tensor sQ = make_tensor(storage + Kernel_traits::kQOffset, typename Kernel_traits::SmemLayoutQ{});

        Tensor sK = make_tensor(sQ.data() + (Kernel_traits::Share_Q_K_smem ? 0 : size(sQ)), SmemLayoutKNoAiu{});
#if DSA_SIM_AIU
        Tensor sKSim = make_tensor(sK.data(), SmemLayoutKSim{});
#endif
        Tensor sVt = make_tensor(sK.data(), SmemLayoutVtNoAiu{});
        Tensor sVtNoSwizzle = make_tensor(sK.data(), SmemLayoutVtNoSwizzle{}); // only for layout

        Tensor sK_double = make_tensor(storage, SmemLayoutKNoAiu{});
#if DSA_SIM_AIU
        Tensor sKSim_double = make_tensor(sK_double.data(), SmemLayoutKSim{});
#endif
        Tensor sVt_double = make_tensor(sK_double.data(), SmemLayoutVtNoAiu{});

        Tensor sP = make_tensor(sK.data() + size(sK_double), typename Kernel_traits::SmemLayoutP{});
        Tensor smem_row_scale = make_tensor(make_smem_ptr(reinterpret_cast<ElementAccum*>((sP.data() + size(sP)).get())),
            Shape<Int<kBlockM>>{}, Stride<_1>{});
        Tensor smem_row_via_warp = make_tensor(smem_row_scale.data() + size(smem_row_scale),
            Shape<Int<kBlockM>, Int<kNWarps0/AtomLayoutQ>>{}, Stride<Int<kNWarps0/AtomLayoutQ>, _1>{});
        Tensor smem_valid_indices = make_tensor(make_smem_ptr(
            reinterpret_cast<bool*>((smem_row_via_warp.data() + ((kNWarps0==AtomLayoutQ) ? 0: size(smem_row_via_warp))).get())),
            Shape<_2, Int<kBlockN>>{}, Stride<Int<kBlockN>, _1>{});

        typename Kernel_traits::GmemTiledCopyQ gmem_tiled_copy_Q;
        GmemTiledCopyKNoAiu gmem_tiled_copy_K;

        auto gmem_thr_copy_Q = gmem_tiled_copy_Q.get_thread_slice(tidx);
#if DSA_SIM_AIU && (ACOMPUTE_VERSION ==10000)
        int cross_tid_h = (tidx & 0xFFFFFFF8) >> 3;
        int cross_tid_l = tidx & 0x7;
        int cross_bias = (cross_tid_l / 2 == 1) ? 2 : ((cross_tid_l / 2 == 2) ? 1 : cross_tid_l / 2);
        cross_tid_h = (cross_tid_h & 0xFFFFFFFC) | (((cross_tid_h & 0x3) + cross_bias) & 0x3);
        int sim_cross_tid = (cross_tid_h << 3) | cross_tid_l;
        auto gmem_thr_copy_K = gmem_tiled_copy_K.get_thread_slice(sim_cross_tid);
#else
        auto gmem_thr_copy_K = gmem_tiled_copy_K.get_thread_slice(tidx);
#endif

        Tensor tQgQ = gmem_thr_copy_Q.partition_S(make_mix_tensor_like(gQ));
        Tensor tQsQ = gmem_thr_copy_Q.partition_D(sQ);
        Tensor tKgK = gmem_thr_copy_K.partition_S(gK);  // (KCPY, KCPY_N, KCPY_K)
#if DSA_SIM_AIU
        Tensor tKsK = gmem_thr_copy_K.partition_D(sKSim);
        Tensor tKsK_double = gmem_thr_copy_K.partition_D(sKSim_double);
#else
        Tensor tKsK = gmem_thr_copy_K.partition_D(sK);
        Tensor tKsK_double = gmem_thr_copy_K.partition_D(sK_double);
#endif

        typename Kernel_traits::TiledMmaS tiled_mma_s;
        auto thr_mma_s = tiled_mma_s.get_thread_slice(tidx);
        Tensor tSrQ  = thr_mma_s.partition_fragment_A(sQ);                           // (MMA,MMA_M,MMA_K)
        Tensor tSrK  = thr_mma_s.partition_fragment_B(sK);                           // (MMA,MMA_N,MMA_K)

        typename Kernel_traits::TiledMma tiled_mma_o;
        auto thr_mma_o = tiled_mma_o.get_thread_slice(tidx);
        Tensor tOrP  = thr_mma_o.partition_fragment_A(sP);                           // (MMA,MMA_M,MMA_N)
        Tensor tOrVt  = thr_mma_o.partition_fragment_B(sVtNoSwizzle);                // (MMA, MMA_K,MMA_N)

        Tensor acc_o = partition_fragment_C(tiled_mma_o, Shape<Int<kBlockM>, Int<kHeadDimV>>{});  // MMA, MMA_M, MMA_K

#if USE_AIU
#if ACOMPUTE_VERSION == 10000
        gmem_tiled_copy_Q.desc_ = AiuDesc{nullptr, kBlockM, params.stride_q_h_q, kBlockM, Kernel_traits::kBlockKSmem, 0};
#else
        gmem_tiled_copy_Q.desc_.init(nullptr, kBlockM, params.d_qk, params.stride_q_h_q);
#endif
        const int tid_thread_slice = warp_idx * 32;
#else
        const int tid_thread_slice = tidx;
#endif

        auto smem_tiled_copy_Q = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtomQ{}, tiled_mma_s);
        auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tid_thread_slice);
        Tensor tSsQ = smem_thr_copy_Q.partition_S(make_mix_tensor_like(sQ));

        // Construct identity layout for sQ and sK
        Tensor cQ = make_identity_tensor(make_shape(size<0>(sQ), size<1>(sQ)));    // (BLK_M,BLK_K) -> (blk_m,blk_k)
        // Repeat the partitioning with identity layouts
        Tensor tQcQ = gmem_thr_copy_Q.partition_S(cQ);       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
        // Allocate predicate tensors for k
        Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));
        copy<false, true>(gmem_tiled_copy_Q, tQgQ, tQsQ, tQcQ, tQpQ,
                                 params.h_q - m_block * kBlockM);
#if DSA_SIM_AIU
        auto smem_tiled_copy_K = make_tiled_copy_B(typename KVCacheGmem::SmemCopyAtomK{}, tiled_mma_s);
        auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(warp_idx * 32);
        auto tSsK = smem_thr_copy_K.partition_S(make_mix_tensor_like(sK));
        auto tSsK_double = smem_thr_copy_K.partition_S(make_mix_tensor_like(sK_double));

        auto smem_tiled_copy_V = make_tiled_copy_B(typename KVCacheGmem::SmemCopyAtomV{}, tiled_mma_o);
        auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(warp_idx * 32);
        auto tOsVt = smem_thr_copy_V.partition_S(make_mix_tensor_like(sVt));
        auto tOsVt_double = smem_thr_copy_V.partition_S(make_mix_tensor_like(sVt_double));
#else
        auto smem_tiled_copy_K = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtom{}, tiled_mma_s);
        auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
        auto tSsK = smem_thr_copy_K.partition_S(sK);
        auto tSsK_double = smem_thr_copy_K.partition_S(sK_double);

        auto smem_tiled_copy_V = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtomTransposed{}, tiled_mma_o);
        auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
        auto tOsVt = smem_thr_copy_V.partition_S(sVt);
        auto tOsVt_double = smem_thr_copy_V.partition_S(sVt_double);
#endif

        auto smem_tiled_copy_S = make_tiled_copy_C(typename Kernel_traits::SmemCopyAtomS{}, tiled_mma_s);
        auto smem_thr_copy_S = smem_tiled_copy_S.get_thread_slice(tidx);
        Tensor tSsS = smem_thr_copy_S.partition_D(sP);

        auto smem_tiled_copy_P = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtomP{}, tiled_mma_o);
        auto smem_thr_copy_P = smem_tiled_copy_P.get_thread_slice(tidx);
        Tensor tOsP = smem_thr_copy_P.partition_S(sP);

        Element *gK_base = reinterpret_cast<Element *>(params.kv);
        const int first_idx = nxt_token_idx;
        const bool first_valid = first_idx >= 0 && first_idx < params.s_kv && load_col_idx < topk_length;
        tKgK.data() = gK_base + first_idx * (index_t)params.stride_kv_s_kv + (tidx % 8) * 8;
        gmem_tiled_copy_K.pred = first_valid;
        cute::copy(gmem_tiled_copy_K, tKgK, tKsK);
        if (n_block_max > 1) nxt_token_idx = __ldg(gIndices_ptr + kBlockN);
        if ((lane_idx & 7) == 0) smem_valid_indices(0, col_in_indices) = first_valid;
        cute::cp_async_fence();
        if constexpr (Keep > 0) {
            flash::cp_async_wait<0>();
            __syncthreads();
            if (warp_idx < kNWarps0) {
                Tensor view = smem_thr_copy_Q.retile_D(tSrQ);
                #pragma unroll
                for (int i = 0; i < Keep; ++i)
                    cute::copy(smem_tiled_copy_Q, tSsQ(_,_,i), view(_,_,i));
            }
        }
        clear(acc_o);

        flash::SoftmaxBetweenWarps<USE_MMA_M8, kBlockM, AtomLayoutQ, AtomLayoutP, kNWarps0/AtomLayoutQ, 1/*ForceUseTsm*/> softmax;
        cute::fill(softmax.row_max, -INFINITY);
        cute::clear(softmax.row_sum);

        static_assert(decltype(size(acc_o))::value == 128);
        if (start) {
            const auto *saved_o = reinterpret_cast<const float4*>(ptr - tidx);
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                const float4 v = saved_o[i * 512 + tidx];
                acc_o(4 * i) = v.x;
                acc_o(4 * i + 1) = v.y;
                acc_o(4 * i + 2) = v.z;
                acc_o(4 * i + 3) = v.w;
            }
            softmax.row_sum(0) = ptr[128 * 512];
            softmax.row_sum(1) = ptr[129 * 512];
            softmax.row_max(0) = ptr[130 * 512];
            softmax.row_max(1) = ptr[131 * 512];
        }
        auto run_blocks = [&](auto prefix_tag) __attribute__((always_inline)) {
            constexpr bool Contiguous = decltype(prefix_tag)::value;
            for (int n_block = 0; n_block < n_block_max; ++n_block) {
                Tensor acc_s = partition_fragment_C(tiled_mma_s, Shape<Int<kBlockM>, Int<kBlockN>>{});  // (MMA=4, MMA_M, MMA_N)
                clear(acc_s);

                flash::cp_async_wait<0>();
                __syncthreads();

                // Stagger the four warp groups over the QK main loop. Use the
                // same wait at the top of the next iteration for all groups.
                const int read_stage = n_block % 2;
                const int write_stage = 1 - read_stage;
                auto issue = [&] {
                    if (n_block < n_block_max - 1) {
                        auto tKsK_current = write_stage == 0 ? tKsK : tKsK_double;
                        if constexpr (Contiguous) {
                            // The prologue positioned every lane on its first key.
                            // Only lanes in the partial final tile may be inactive.
                            tKgK.data() = tKgK.data() + kBlockN * kHeadDim;
                            gmem_tiled_copy_K.pred = load_col_idx + (n_block + 1) * kBlockN < topk_length;
                            cute::copy(gmem_tiled_copy_K, tKgK, tKsK_current);
                        } else {
                            const int token_idx = nxt_token_idx;
                            const bool valid = token_idx >= 0 && token_idx < params.s_kv &&
                                load_col_idx + (n_block + 1) * kBlockN < topk_length;
                            const index_t stride = CheckPrefix ? kHeadDim : params.stride_kv_s_kv;
                            tKgK.data() = gK_base + token_idx * stride + (tidx % 8) * 8;
                            gmem_tiled_copy_K.pred = valid;
                            cute::copy(gmem_tiled_copy_K, tKgK, tKsK_current);
                            if ((lane_idx & 7) == 0) smem_valid_indices(write_stage, col_in_indices) = valid;
                            if (n_block < n_block_max - 2) {
                                nxt_token_idx = __ldg(gIndices_ptr + (n_block + 2) * kBlockN);
                            }
                        }
                        cute::cp_async_fence();
                    }
                };
                constexpr int stagger = (Contiguous || (WholeRow && !CheckPrefix)) ? 12 : 8;
                constexpr int second = LongK ? 24 : 16;
                constexpr int third = LongK || !Prefix ? 28 : 24;
                // Offset the second set of eight warps to stagger the loads
                // of the two warps that meet at each row-max barrier.
                const int grp = WholeRow ? (warp_idx % 4) ^ (warp_idx / 8) : warp_idx % 4;
                if (grp == 0) issue();
                auto tSsK_current = read_stage == 0 ? tSsK : tSsK_double;
                auto tOsVt_current = read_stage == 0 ? tOsVt : tOsVt_double;
                // Keep the QK and softmax region warp-scoped, matching the
                // score partition. The PV group barrier stays outside.
                if (warp_idx < kNWarps0) {
                    auto qa = smem_thr_copy_Q.retile_D(tSrQ);
                    auto kb = smem_thr_copy_K.retile_D(tSrK);
                    cute::copy(smem_tiled_copy_K,tSsK_current(_,_,_0{}),kb(_,_,_0{}));
                    #pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        if (i + 1 < 32) {
                            if (i + 1 >= Keep) cute::copy(smem_tiled_copy_Q,tSsQ(_,_,i+1),qa(_,_,i+1));
                            cute::copy(smem_tiled_copy_K,tSsK_current(_,_,i+1),kb(_,_,i+1));
                        }
                        cute::gemm(tiled_mma_s,tSrQ(_,_,i),tSrK(_,_,i),acc_s);
                        if (i + 1 == stagger && grp == 1) issue();
                        if (i + 1 == second && grp == 2) issue();
                        if (i + 1 == third && grp == 3) issue();
                    }
                    if constexpr (Contiguous) {
                        if (n_block + 1 == n_block_max) {
                            auto coords = thr_mma_s.partition_C(
                                make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{}));
                            #pragma unroll
                            for (int i = 0; i < size(acc_s); ++i) {
                                if (get<1>(coords(i)) >= topk_length - n_block * kBlockN)
                                    acc_s(i) = -INFINITY;
                            }
                        }
                    } else {
                        constexpr int MMA_N_S = kBlockN / decltype(typename Kernel_traits::TiledMmaS{}.template tile_size_mnk<1>())::value;
                        if constexpr (MMA_N_S == 1) {
                            flash::apply_indices_mask<kIndexGroupStride>(acc_s, smem_valid_indices, (warp_idx / AtomLayoutQ) * MMA_N_S, read_stage);
                        } else {
                            auto score_coords = thr_mma_s.partition_C(
                                make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{}));
                            #pragma unroll
                            for (int i = 0; i < size(acc_s); ++i) {
                                int col = get<1>(score_coords(i));
            #if ACOMPUTE_VERSION == 10000
                                // Match col_in_indices used when storing valid indices.
                                col = (col % 4) * kIndexGroupStride + (col / 16) * 4 + (col % 16) / 4;
            #endif
                                if (!smem_valid_indices(read_stage, col))
                                    acc_s(i) = -INFINITY;
                            }
                        }
                    }

                    // Warps w and w+8 process the same 16 heads over 32 keys each.
                    auto scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
                    auto& mx = softmax.row_max;
                    auto prev = make_fragment_like(mx);
                    cute::copy(mx, prev);
                    flash::reduce_max<false>(scores,mx);
                    float2* tmp = reinterpret_cast<float2*>(smem_row_via_warp.data().get());
                    const int id = (warp_idx << 3) + (lane_idx >> 2);
                    if ((lane_idx & 3) == 0) tmp[id] = make_float2(mx(0), mx(1));
                    asm volatile("ppu.bar.sync %0, %1;" : : "r"(1 + warp_idx % 8), "r"(64) : "memory");
                    float2 other = tmp[id ^ 64];
                    mx(0) = fmaxf(mx(0), other.x);
                    mx(1) = fmaxf(mx(1), other.y);
                    #pragma unroll
                    for (int m=0;m<2;m++) {
                        float cur = mx(m) == -INFINITY ? 0.f : mx(m);
                        float factor = exp2f((prev(m) - cur)*params.sm_scale_div_log2);
                        softmax.scores_scale(m) = factor;
                        softmax.row_sum(m) *= factor;
                    }
                    if (warp_idx < 8 && (lane_idx & 3) == 0) {
                        reinterpret_cast<float2*>(smem_row_scale.data().get())[softmax.row_idx_offsetQ / 2] =
                            make_float2(softmax.scores_scale(0),softmax.scores_scale(1));
                    }
                    flash::scale_apply_exp2(scores,mx,params.sm_scale_div_log2);
                    auto sf = flash::convert_type<Element>(acc_s);
                    cute::copy(smem_tiled_copy_S, smem_thr_copy_S.retile_S(sf),tSsS);
                    flash::reduce_sum<false>(scores,softmax.row_sum);
                }
                asm volatile("ppu.bar.sync %0, %1;" : : "r"(9+warp_idx%AtomLayoutP), "r"(512/AtomLayoutP) : "memory");

                auto rc = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
                const auto scales = reinterpret_cast<const float2*>(smem_row_scale.data().get());
                if constexpr (LongK || Contiguous || (WholeRow && !CheckPrefix)) {
                    // Skip the multiply only when every participating lane has
                    // two exact FP32 ones. No threshold or exponent approximation.
                    const int base = (warp_idx % AtomLayoutP) * 8 + lane_idx / 4;
                    float2 lo = scales[base];
                    float2 hi = scales[base + AtomLayoutP * 8];
                    auto scale_pair = [&](auto r, float2 x) {
                        constexpr int row = decltype(r)::value;
                        #pragma unroll
                        for (int col = 0; col < size<1>(rc); ++col) {
                            rc(row, col) *= x.x;
                            rc(row + 1, col) *= x.y;
                        }
                    };
                    auto needs_scale = [](float2 x) {
                        constexpr unsigned one = 0x3f800000u;
                        unsigned mask = (__float_as_uint(x.x) ^ one) | (__float_as_uint(x.y) ^ one);
                        return __any_sync(0xffffffff, mask != 0);
                    };
                    if (needs_scale(lo)) scale_pair(Int<0>{}, lo);
                    if (needs_scale(hi)) scale_pair(Int<2>{}, hi);
                } else {
                    #pragma unroll
                    for (int row = 0; row < size<0>(rc); row += 2) {
                        const int idx = (warp_idx % AtomLayoutP + AtomLayoutP * (row / 2)) * 8 + lane_idx / 4;
                        const float2 r = scales[idx];
                        #pragma unroll
                        for (int col = 0; col < size<1>(rc); ++col) {
                            rc(row, col) *= r.x;
                            rc(row + 1, col) *= r.y;
                        }
                    }
                }
                flash::gemm(acc_o, tOrP, tOrVt, tOsP, tOsVt_current,
                    tiled_mma_o, smem_tiled_copy_P, smem_tiled_copy_V,
                    smem_thr_copy_P, smem_thr_copy_V);
            }
        };

        if constexpr (CheckPrefix) {
            // Reuse the idle rescale buffer. The barrier before the first
            // QK tile ensures all warps read the decision before reuse.
            const unsigned votes = __ballot_sync(0xffffffffu, !bad_prefix);
            if (lane_idx == 0)
                smem_row_scale(warp_idx) = float(votes == 0xffffffffu);
            __syncthreads();
            if (warp_idx == 0) {
                const bool ok = lane_idx >= kNWarps || smem_row_scale(lane_idx) != 0.0f;
                const unsigned warp_votes = __ballot_sync(0xffffffffu, ok);
                if (lane_idx == 0)
                    smem_row_scale(kNWarps) = float(warp_votes == 0xffffffffu);
            }
            __syncthreads();
            if (smem_row_scale(kNWarps) != 0.0f)
                run_blocks(cute::true_type{});
            else
                run_blocks(cute::false_type{});
        } else {
            run_blocks(cute::false_type{});
        }

        __syncthreads();
        if (Prefix && part) {
            auto *saved_o = reinterpret_cast<float4*>(ptr - tidx);
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                saved_o[i * 512 + tidx] = make_float4(
                    acc_o(4 * i), acc_o(4 * i + 1), acc_o(4 * i + 2), acc_o(4 * i + 3));
            }
            ptr[128 * 512] = softmax.row_sum(0);
            ptr[129 * 512] = softmax.row_sum(1);
            ptr[130 * 512] = softmax.row_max(0);
            ptr[131 * 512] = softmax.row_max(1);
            __syncthreads();
            continue;
        }
        if (warp_idx < kNWarps0) {
            softmax.template normalize_softmax_lse_per_warp<false, /*UseTbSync=*/false>(
                smem_row_via_warp, smem_row_scale, params.sm_scale, params.attn_sink,
                params.sm_scale_div_log2, m_block, kBlockM == 16 ? params.h_q : INT_MAX);
        }
        __syncthreads();

        softmax.template softmax_rescale_o(acc_o, smem_row_scale);
        // store
        Tensor lse = make_tensor_like<ElementAccum>(softmax.lse);
        Tensor mlogits = make_tensor_like(lse);
        #pragma unroll
        for (int mi = 0; mi < size(lse); ++mi) {
            lse(mi) = softmax.lse(mi) * float(M_LOG2E);
            mlogits(mi) = softmax.row_max(mi) *  params.sm_scale_div_log2;
        }

        // Round only after completing the entire row.
        Tensor rO = flash::convert_type<Element>(acc_o);

        Tensor sO = make_tensor(sQ.data(), typename Kernel_traits::SmemLayoutO{});    // (SMEM_M,SMEM_N)
        // Partition sO to match the accumulator partitioning
        auto smem_tiled_copy_O = make_tiled_copy_C(typename Kernel_traits::SmemCopyAtomO{}, tiled_mma_o);
        auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(tidx);
        Tensor taccOrO = smem_thr_copy_O.retile_S(rO);        // ((Atom,AtomNum), MMA_M, MMA_N)
        Tensor taccOsO = smem_thr_copy_O.partition_D(sO);     // ((Atom,AtomNum),PIPE_M,PIPE_N)

        cute::copy(smem_tiled_copy_O, taccOrO, taccOsO);

        const index_t row_offset_o = s_q_idx * (params.h_q * kHeadDimV) + m_block * (kBlockM * kHeadDimV);
        const index_t row_offset_lse = s_q_idx * params.h_q + m_block * kBlockM;
        Tensor gO = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.out) + row_offset_o),
                                Shape<Int<kBlockM>, Int<kHeadDimV>>{},
                                make_stride(kHeadDimV, _1{}));
        Tensor gLSE = make_tensor(make_gmem_ptr(reinterpret_cast<ElementAccum *>(params.lse) + row_offset_lse),
                                  Shape<Int<kBlockM>>{}, Stride<_1>{});
        Tensor gMLogits = make_tensor(make_gmem_ptr(reinterpret_cast<ElementAccum *>(params.max_logits) + row_offset_lse),
                                  Shape<Int<kBlockM>>{}, Stride<_1>{});

        typename Kernel_traits::GmemTiledCopyO gmem_tiled_copy_O;
        auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(tidx);
        Tensor tOsO = gmem_thr_copy_O.partition_S(sO);        // ((Atom,AtomNum),ATOM_M,ATOM_N)
        Tensor tOgO = gmem_thr_copy_O.partition_D(gO);

        __syncthreads();

        Tensor tOrO = make_tensor<Element>(shape(tOgO));
        cute::copy(gmem_tiled_copy_O, tOsO, tOrO);

        const int row_lse_base = warp_idx % AtomLayoutQ * MMA_ATOM_M + (tidx % 32) / 4;
        const int warp_stride = MMA_ATOM_M * AtomLayoutQ;
        if (warp_idx < Kernel_traits::kNWarps0) {
            #pragma unroll
            for (int mi = 0; mi < size(lse); ++mi) {
                const int row = row_lse_base + (mi / MMA_ATOM_K_M) * warp_stride + (mi % MMA_ATOM_K_M) *8;
                if (row < params.h_q - m_block * kBlockM) {
                    gLSE(row) = lse(mi) * CUDART_LN2_F;
                    gMLogits(row) = topk_length == 0 ? -INFINITY : mlogits(mi) * CUDART_LN2_F;
                }
            }
        }

        // Construct identity layout for sO
        Tensor cO = make_identity_tensor(make_shape(size<0>(sO), size<1>(sO)));    // (BLK_M,BLK_K) -> (blk_m,blk_k)
        // Repeat the partitioning with identity layouts
        Tensor tOcO = gmem_thr_copy_O.partition_D(cO);                           // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
        Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOgO)));
        if (topk_length > 0) {
            copy</*Is_even_MN=*/false, /*Is_even_K=*/true, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
                gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, params.h_q - m_block * kBlockM
            );
        } else {
            #pragma unroll
            for (int m = 0; m < size<1>(tOgO); ++m) {
                if (get<0>(tOcO(0, m, 0)) < params.h_q - m_block * kBlockM) {
                    cute::clear(tOgO(_, m, _));
                }
            }
        }

        __syncthreads();
    }
}

inline void run_h128_prefill_rows(SparsePrefillParams &params) {
    using T = H128VerifyTraits;
    constexpr size_t smem = T::kSmemSize + 2 * T::kBlockN * sizeof(bool);
    auto kernel = &flash_sparse_h128_verify<false, false, true>;
    // Small chunks do not amortize the per-row validation.
    if (params.s_q >= 1024 && params.stride_kv_s_kv == T::kHeadDim &&
        params.stride_indices_s_q % 4 == 0 && reinterpret_cast<uintptr_t>(params.indices) % 16 == 0)
        kernel = &flash_sparse_h128_verify<false, false, true, T, true>;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem));
    kernel<<<params.s_q, T::kNThreads, smem, params.stream>>>(params, nullptr, 0, 0);
    CHECK_CUDA_KERNEL_LAUNCH();
}

template<bool LongK>
inline void run_h128_verify(SparsePrefillParams &params) {
    using T = H128VerifyTraits;
    constexpr size_t smem = T::kSmemSize + 2 * T::kBlockN * sizeof(bool);
    auto prefix = &flash_sparse_h128_verify<LongK, true>;
    auto resume = &flash_sparse_h128_verify<LongK, false>;
    C10_CUDA_CHECK(hggcFuncSetAttribute(prefix, hggcFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(hggcFuncSetAttribute(resume, hggcFuncAttributeMaxDynamicSharedMemorySize, smem));
    // The sparse API launches on the current stream. The graph allocator
    // can reuse this storage after the second kernel on that stream.
    constexpr int slots = LongK ? 78 : 20;
    auto *allocator = c10::GetAllocator(c10::DeviceType::CUDA);
    auto state = allocator->allocate(slots * 132 * 512 * sizeof(float));
    auto *ptr = static_cast<float *>(state.get());
    const int count = params.s_q / 39 + 1;
    const int offset_tiles = LongK ? 0 : (params.topk / 64 + count - 1) / count + 1;
    prefix<<<LongK ? 39 : 20, 512, smem, params.stream>>>(params, ptr, count, offset_tiles);
    CHECK_CUDA_KERNEL_LAUNCH();
    resume<<<39, 512, smem, params.stream>>>(params, ptr, count, offset_tiles);
    CHECK_CUDA_KERNEL_LAUNCH();
}

} // namespace flash
