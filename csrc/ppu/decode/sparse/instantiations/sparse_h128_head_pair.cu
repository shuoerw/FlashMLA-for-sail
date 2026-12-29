// Two independent H64 tasks share one set of indices, lengths and KV.
// The output and both row statistics already have contiguous head dimensions.
#include "decode/sparse/sparse_decode_wg_hs64.cuh"

namespace flashmla::dsa::hs64 {
namespace {
using PairBase = Hs64HeadPairTraits<Hs64PrefillTraits<512, 89, true, false>>;
using Tile = Hs64KvOffsetTraits<PairBase, uint32_t>;
constexpr int kCus = 39;
constexpr int kMaxUnsplitPairs = 6;

// Compare one nearly full wave of paired CTAs against two full waves.
// Charge an extra half pair for the partial-state transfer. A split must
// finish at a complete pair of 64-key tiles, as in the H64 baseline.
Hs64PrefixPlan choose_pair_plan(int tasks, int topk) {
    const int pairs = topk / 128;
    const int waves = cute::ceil_div(tasks, kCus);
    const int grid = cute::ceil_div(tasks, kCus - 1) == waves ? kCus - 1 : 2 * kCus;
    Hs64PrefixPlan best{tasks / grid + 1, 0, tasks % grid, 0};
    int cost = 2 * pairs * waves;
    for (int g : {kCus - 1, 2 * kCus}) {
        if (g > tasks) continue;
        const int tail = tasks % g;
        if (tail == 0) continue;
        const int heavy = tasks / g + 1;
        const int split = std::min(heavy, kCus / tail);
        if (split < 2) continue;
        const int cut = (pairs + (split + 1) / 2) / split + 1;
        const int remaining = std::max((heavy - 1) * pairs, heavy * pairs - cut * split);
        const int score = 2 * (cut + cute::ceil_div(g, kCus) * remaining) + 1;
        if (score < cost) {
            best = {heavy, split, tail, cut};
            cost = score;
        }
    }
    return best;
}

// One warp recomputes the plan on the capture stream at every replay.
// The attention kernel keeps its usual H64 instruction sequence.
__global__ void prepare_h128_plan(__grid_constant__ const SparsePrefillParams params,
                                  Hs64PrefixPlan plan, Hs64PrefixPlan *active) {
    const int rows = params.s_q / 2;
    int low = params.topk, high = 0, short_rows = 0;
    for (int j = threadIdx.x; j < rows; j += 32) {
        const int n = __ldg(params.topk_length + j);
        short_rows += (n <= 64);
        if (n > 64) low = min(low, n);
        high = max(high, n);
    }
    #pragma unroll
    for (int d = 16; d > 0; d /= 2) {
        short_rows += __shfl_xor_sync(0xffffffff, short_rows, d);
        low = min(low, __shfl_xor_sync(0xffffffff, low, d));
        high = max(high, __shfl_xor_sync(0xffffffff, high, d));
    }
    if (threadIdx.x != 0) return;
    // Graph padding can have nonzero lengths after verification offsets.
    // Count rows fitting one KV tile as short for scheduling only. Keep
    // both H64 tasks and the exact candidate count for every query.
    // Prefer independent CTAs if short work can cover the tail wave.
    const int tail = (params.s_q - 1) % kCus + 1;
    const bool long_tail = short_rows * 8 > rows || short_rows * 2 >= tail;
    if (high > 64 && (long_tail || high - low > 128)) {
        plan = {2, 0, 0, 0};
    } else if (plan.split) {
        const int pairs = (high + 127) / 128;
        if (pairs <= kMaxUnsplitPairs) plan.split = 0;
        else plan.cut_pairs = (pairs + (plan.split + 1) / 2) / plan.split + 1;
    }
    *active = plan;
}

template<Hs64Phase Phase>
__global__ void __launch_bounds__(Tile::NUM_THREADS, 1, 1)
h128_paired_rows(__grid_constant__ const SparsePrefillParams params,
                 float *state, const Hs64PrefixPlan *active) {
    const auto plan = *active;
    if constexpr (Phase == Hs64Phase::Prefix) {
        if (!plan.split) return;
    } else {
        if (blockIdx.x >= (params.s_q - plan.tail) / (plan.heavy_rows - 1)) return;
    }
    prefill_hs64_impl<Tile, Phase>(params, state, plan);
}

template<Hs64Phase Phase>
void launch_pair(const SparsePrefillParams &p, float *state, const Hs64PrefixPlan *active, int grid) {
    constexpr size_t smem = std::max(sizeof(Tile::SharedMemoryPlan), sizeof(Tile::SharedMemoryOutPut));
    auto kernel = &h128_paired_rows<Phase>;
    C10_CUDA_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem));
    kernel<<<grid, Tile::NUM_THREADS, smem, p.stream>>>(p, state, active);
    CHECK_CUDA_KERNEL_LAUNCH();
}
} // namespace

bool try_h128_as_head_pairs(SparsePrefillParams &params) {
    // Each H128 row creates two H64 tasks. Balance the tail as soon as
    // those tasks exceed one CU wave, even if the rows alone would fit.
    if (params.h_q != 128 || params.head_max || !params.topk_length || params.h_kv != 1 ||
        params.d_qk != 512 || params.d_v != 512 ||
        (params.topk != 2176 && params.topk != 8320) ||
        params.s_q <= kCus / 2 || params.s_q > 256 ||
        params.stride_q_h_q != 512 || params.stride_q_s_q != 128 * 512 ||
        params.stride_kv_s_kv != 512 ||
        !sparse_decode_hs64_cache_range_supported(params.s_kv, 1, 512, params.stride_kv_s_kv))
        return false;
    if (params.s_kv < params.topk) {
        // Only extend short-cache dispatch for the first partial wave.
        // At 32 rows the shared-KV fallback wins for longer prefixes.
        const int min_kv = params.s_q < 32 ? 256 : 1024;
        if (params.s_q >= kCus || params.s_kv < min_kv) return false;
    }
    const auto [major, minor] = get_compute_capability(get_current_device());
    if (major != 8 || minor != 9 || get_num_sm(get_current_device()) != kCus)
        return false;

    auto view = params;
    view.s_q *= 2;
    view.h_q = 64;
    view.stride_q_s_q = 64 * view.stride_q_h_q;
    // For short caches, issue both head tiles without a planning kernel.
    if (params.s_kv <= kMaxUnsplitPairs * 128) {
        launch_sparse_prefill_hs64<512, 89, false, false, false, true>(view);
        return true;
    }
    const auto plan = choose_pair_plan(view.s_q, view.topk);
    const int slots = plan.tail * plan.split;
    static_assert(sizeof(Hs64PrefixPlan) % sizeof(float) == 0);
    constexpr int plan_floats = sizeof(Hs64PrefixPlan) / sizeof(float);
    auto scratch = at::empty({slots * kHs64StateFloats + plan_floats},
        at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, get_current_device()));
    float *state = scratch.data_ptr<float>();
    auto *active = reinterpret_cast<Hs64PrefixPlan *>(state + slots * kHs64StateFloats);
    prepare_h128_plan<<<1, 32, 0, view.stream>>>(view, plan, active);
    CHECK_CUDA_KERNEL_LAUNCH();
    if (slots) {
        launch_pair<Hs64Phase::Prefix>(view, state, active, slots);
        launch_pair<Hs64Phase::Resume>(view, state, active, view.s_q);
    } else {
        launch_pair<Hs64Phase::Full>(view, nullptr, active, view.s_q);
    }
    return true;
}
} // namespace flashmla::dsa::hs64
