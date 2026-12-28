#pragma once

namespace flashmla::sparse_prefill {

template<typename T>
__device__ __forceinline__ float* head_max_scratch() {
    extern __shared__ char wksp_buf[];
    auto& plan = *reinterpret_cast<typename T::SharedMemoryPlan*>(wksp_buf);
    return plan.head_max_partials.data();
}

// Each SM89 lane holds two heads at adjacent candidate columns. Reduce the
// sixteen heads owned by one warp, then publish one partial per candidate.
template<typename T, typename Scores>
__device__ __forceinline__ void reduce_head_max(
    const Scores& scores, int group, int thread) {
    static_assert(T::kStoreHeadMax && T::Arch_value == 89 && T::kBlockM == 128);
    static_assert(T::kBlockN == 32 && T::kHeadWarps == 8);
    const int lane = thread % 32;
    const int warp = thread / 32;
    float* partials = head_max_scratch<T>() +
        (group * T::kHeadWarps + warp) * T::kBlockN;
    #pragma unroll
    for (int i = 0; i < size(scores); i += 4) {
        const int col = (i / 4) * 8 + (lane % 4) * 2;
        float first = fmaxf(scores(i), scores(i + 2));
        float second = fmaxf(scores(i + 1), scores(i + 3));
        const bool odd = (lane & 4) != 0;
        const float peer = __shfl_xor_sync(0xffffffffu, odd ? first : second, 4);
        float value = odd ? fmaxf(peer, second) : fmaxf(first, peer);
        #pragma unroll
        for (int delta = 8; delta <= 16; delta *= 2)
            value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, delta));
        if (lane < 8)
            partials[col + int(odd)] = value;
    }
}

// Call after the existing CTA scale rendezvous has published all warp
// partials. Each compute group owns a different set of candidate positions.
template<typename T>
__device__ __forceinline__ void store_head_max(
    const SparsePrefillParams& params, int start, int length, int group, int thread) {
    const int candidate = start + thread;
    if (thread < T::kBlockN && candidate < length) {
        const int64_t query = blockIdx.x;
        const int index = params.indices[query * params.stride_indices_s_q + candidate];
        float maximum = -INFINITY;
        if (static_cast<unsigned int>(index) < static_cast<unsigned int>(params.s_kv)) {
            const float* partials = head_max_scratch<T>() +
                group * T::kHeadWarps * T::kBlockN + thread;
            #pragma unroll
            for (int warp = 0; warp < T::kHeadWarps; ++warp)
                maximum = fmaxf(maximum, partials[warp * T::kBlockN]);
        }
        auto* output = static_cast<cutlass::bfloat16_t*>(params.head_max);
        output[query * params.topk + candidate] = cutlass::bfloat16_t(maximum);
    }
}

} // namespace flashmla::sparse_prefill
