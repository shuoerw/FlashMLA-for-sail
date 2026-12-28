#include "decode/sparse/sparse_decode_wg_hs64.cuh"

template void flashmla::dsa::hs64::run_flash_sparse_prefill_fwd_hs64<512, 80>(SparsePrefillParams &params);
template void flashmla::dsa::hs64::run_flash_sparse_prefill_fwd_hs64<576, 80>(SparsePrefillParams &params);
template void flashmla::dsa::hs64::run_flash_sparse_prefill_fwd_hs64<512, 89>(SparsePrefillParams &params);
template void flashmla::dsa::hs64::run_flash_sparse_prefill_fwd_hs64<576, 89>(SparsePrefillParams &params);

namespace flashmla::dsa::hs64 {

template<int HeadDim>
struct Hs64LegacyInt8Decode : Hs64Traits<HeadDim, true, 80> {
    static constexpr bool kLegacyInt8 = true;
    static constexpr int kLegacyInt8PageSize = 64;
    static constexpr int kBytesPerToken = HeadDim == 576 ? 656 : 576;
};

void run_legacy_int8_decode(Flash_fwd_params &params, hggcStream_t stream) {
    if (params.d == 576) {
        launch_flash_sparse_decode_wg_hs64<Hs64LegacyInt8Decode<576>, false>(params, stream);
    } else {
        launch_flash_sparse_decode_wg_hs64<Hs64LegacyInt8Decode<512>, false>(params, stream);
    }
}

void run_flash_sparse_decode_wg_kernel_hs64(
    Flash_fwd_params &params, hggcStream_t stream,
    bool is_v41_fp8, bool is_extra_fp4) {
    if (is_v41_fp8) {
        FLASH_ASSERT(params.d == 512 && params.ngroups == 64 && params.q_orig > 0);
        if (is_extra_fp4) {
            run_flash_sparse_decode_wg_kernel_hs64_hdim<512, true, 89, true, true>(
                params, stream);
        } else {
            run_flash_sparse_decode_wg_kernel_hs64_hdim<512, true, 89, true, false>(
                params, stream);
        }
        return;
    }
    const auto [major, minor] = get_compute_capability(get_current_device());
    if (major > 8 || (major == 8 && minor >= 9)) {
        run_flash_sparse_decode_wg_kernel_hs64_arch<89>(params, stream);
    } else {
        run_flash_sparse_decode_wg_kernel_hs64_arch<80>(params, stream);
    }
}

bool supports_v41_packed_flat_mtp(const Flash_fwd_params &params, int extra_bytes) {
    const int sq = params.q_orig;
    const bool supported_sq = sq == 3 || sq == 4 || sq == 5 || (sq == 2 && extra_bytes == 288);
    if (!supported_sq || params.b <= 0 || params.b > 65535 / sq ||
        params.d != 512 || params.d_v != 512 || params.h != 1 || params.ngroups != 64 ||
        params.seqlen_q != 64 * sq || params.topk != 128 || params.extra_topk != 512 ||
        params.page_block_size != 128 || params.k_batch_stride != 128 * 528 ||
        params.extra_page_block_size != 64 || params.extra_k_batch_stride != 64 * extra_bytes)
        return false;
    const auto affine = [](int64_t batch_pitch, int64_t row_pitch, int rows) {
        return batch_pitch > 0 && row_pitch > 0 &&
               batch_pitch % rows == 0 && batch_pitch / rows == row_pitch;
    };
    return affine(params.q_batch_stride, params.q_row_stride, sq * 64) &&
           affine(params.o_batch_stride, params.o_row_stride, sq * 64) &&
           affine(params.indices_batch_stride, params.indices_row_stride, sq) &&
           affine(params.extra_indices_batch_stride, params.extra_indices_row_stride, sq);
}

template<int MainCapacity, Hs64Worklist W, bool ExtraFP4>
using PackedCodec = std::conditional_t<ExtraFP4, Hs64PackedDecode<MainCapacity, W>,
    std::conditional_t<MainCapacity == 128 && W == Hs64Worklist::Flat,
        Hs64PackedFp8ExtraDecode, Hs64PackedFp8ExtraWorklist<MainCapacity, W>>>;

template<bool ExtraFP4>
static void run_v41_packed_page_decode_typed(Flash_fwd_params &params, hggcStream_t stream) {
    if (params.topk == 256) {
        launch_flash_sparse_decode_wg_hs64<PackedCodec<256, Hs64Worklist::Batch, ExtraFP4>, true>(params, stream);
        return;
    }
    // Sq1 enters this wrapper only on the validated 39-CU target. Reserve
    // the resident worklist for at least sixteen full waves of independent rows.
    if (params.q_orig == 1 &&
        params.b >= 16 * 39) {
        launch_flash_sparse_decode_wg_hs64<PackedCodec<128, Hs64Worklist::Batch, ExtraFP4>, true>(params, stream);
        return;
    }
    const int sq = params.q_orig;
    if (supports_v41_packed_flat_mtp(params, ExtraFP4 ? 288 : 528)) {
        // Public Q, O, index and LSE buffers are affine in t = b * Sq + q.
        // Both optional length arrays still have B elements. q_orig retains Sq.
        Flash_fwd_params view = params;
        view.b *= sq;
        view.seqlen_q = 64;
        view.q_batch_stride /= sq;
        view.o_batch_stride /= sq;
        view.indices_batch_stride = view.indices_row_stride;
        view.extra_indices_batch_stride = view.extra_indices_row_stride;
        launch_flash_sparse_decode_wg_hs64<PackedCodec<128, Hs64Worklist::Flat, ExtraFP4>, true>(view, stream);
        return;
    }
    launch_flash_sparse_decode_wg_hs64<PackedCodec<128, Hs64Worklist::Single, ExtraFP4>, true>(params, stream);
}

void run_v41_packed_page_decode(Flash_fwd_params &params, hggcStream_t stream, bool sm80) {
    if (sm80) {
        using FloatKV = Hs64PackedDecode<128, Hs64Worklist::Single, 80, true>;
        using IntKV = Hs64PackedDecode<128, Hs64Worklist::Single, 80, false>;
        if (params.v41_float_kv)
            launch_flash_sparse_decode_wg_hs64<FloatKV, true>(params, stream);
        else
            launch_flash_sparse_decode_wg_hs64<IntKV, true>(params, stream);
        return;
    }
    if (params.extra_k_row_stride == 528)
        run_v41_packed_page_decode_typed<false>(params, stream);
    else
        run_v41_packed_page_decode_typed<true>(params, stream);
}

} // namespace flashmla::dsa::hs64

namespace {
struct H128HeadPairSchedule {
    int grid = 0;
    flashmla::dsa::hs64::Hs64PrefixPlan balance{};
    double waves = 0;
};

H128HeadPairSchedule h128_head_pair_schedule(const SparsePrefillParams& params, int cus) {
    using namespace flashmla::dsa::hs64;
    const int tasks = 2 * params.s_q;
    H128HeadPairSchedule best{0, {}, double(cute::ceil_div(tasks, cus))};
    const bool narrow = flashmla::dsa::sparse_decode_hs64_cache_range_supported(
        params.s_kv, 1, 512, params.stride_kv_s_kv);
    if (!narrow) return best;
    for (int factor : {1, 2}) {
        if (tasks % factor != 0) continue;
        auto balance = hs64_prefix_plan(tasks / factor, cus, params.topk);
        if (balance.split < 2) continue;
        balance.tail *= factor;
        const int grid = factor * cus;
        const int slots = balance.tail * balance.split;
        const double prefix = double(balance.cut_pairs) / (params.topk / 128);
        const double remaining = std::max(double(balance.heavy_rows - 1),
            balance.heavy_rows - balance.split * prefix);
        // Multiple full SM waves use the same prefix/resume ownership rule.
        const double waves = cute::ceil_div(slots, cus) * prefix +
            cute::ceil_div(grid, cus) * remaining;
        if (waves < best.waves) best = {grid, balance, waves};
    }
    return best;
}
}  // namespace

bool use_sparse_prefill_h128_head_tiles(const SparsePrefillParams& params) {
    if (params.h_q != 128 || params.topk != 8320 ||
        int64_t(params.stride_q_s_q) != 128 * int64_t(params.stride_q_h_q))
        return false;
    const int cus = get_num_sm(get_current_device());
    const auto schedule = h128_head_pair_schedule(params, cus);
    const int64_t native_waves = (int64_t(params.s_q) + cus - 1) / cus;
    // Relative M890P CTA costs, including the candidate-head reduction.
    constexpr int h64_cost = 100;
    constexpr int h128_cost = 197;
    return schedule.waves * h64_cost < native_waves * h128_cost;
}

void run_sparse_prefill_h128_head_tiles(SparsePrefillParams& params, void* head_max_work) {
    using namespace flashmla::dsa::hs64;
    FLASH_ASSERT(params.h_q == 128 && params.h_kv == 1 && params.d_qk == 512);
    FLASH_ASSERT(int64_t(params.stride_q_s_q) == 128 * int64_t(params.stride_q_h_q));
    SparsePrefillParams view = params;
    view.s_q = 2 * params.s_q;
    view.h_q = 64;
    view.stride_q_s_q = 64 * params.stride_q_h_q;
    view.head_max = head_max_work;
    const auto schedule = h128_head_pair_schedule(params, get_num_sm(get_current_device()));
    if (schedule.balance.split >= 2)
        launch_balanced_prefill_hs64<true, true>(view, schedule.grid, schedule.balance);
    else
        launch_sparse_prefill_hs64<512, 89, true, false, true, true>(view, view.s_q);
    const int64_t count = int64_t(params.s_q) * params.topk;
    merge_h128_head_tasks<256><<<cute::ceil_div(count, int64_t{256}), 256, 0, params.stream>>>(
        static_cast<cutlass::bfloat16_t*>(params.head_max),
        static_cast<const cutlass::bfloat16_t*>(head_max_work),
        params.topk_length, params.s_q, params.topk);
    CHECK_CUDA_KERNEL_LAUNCH();
}
