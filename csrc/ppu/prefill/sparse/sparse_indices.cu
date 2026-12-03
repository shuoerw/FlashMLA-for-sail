/******************************************************************************
 * Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 ******************************************************************************/
#include "sparse_indices.h"

namespace {

__global__ void sparse_indices_to_physical_kernel(
    const int32_t *__restrict__ indices, const int32_t *__restrict__ lengths,
    const int32_t *__restrict__ block_table, int32_t *__restrict__ output,
    int query_count, int width, int page_shift, int page_count, int64_t table_stride,
    int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int row = i / width;
        const int column = i % width;
        int physical = -1;
        if (column < lengths[row]) {
            const int position = indices[i];
            const int page = position >> page_shift;
            if (position >= 0 && page < page_count) {
                const int block = block_table[int64_t(row / query_count) * table_stride + page];
                if (block >= 0) {
                    const int offset = position & ((1 << page_shift) - 1);
                    physical = int64_t(block) * (1 << page_shift) + offset;
                }
            }
        }
        output[i] = physical;
    }
}

} // namespace

at::Tensor sparse_indices_to_physical(
    const at::Tensor &indices, const at::Tensor &lengths,
    const at::Tensor &block_table, int64_t page_size) {
    CHECK_DEVICE(indices);
    CHECK_DEVICE(lengths);
    CHECK_DEVICE(block_table);
    TORCH_CHECK(indices.device() == lengths.device() && indices.device() == block_table.device(),
                "indices, lengths and block_table must be on the same device");
    TORCH_CHECK(indices.scalar_type() == at::kInt && lengths.scalar_type() == at::kInt &&
                block_table.scalar_type() == at::kInt, "indices, lengths and block_table must be int32");
    TORCH_CHECK(indices.dim() == 3 && indices.is_contiguous(), "indices must be contiguous [B,S,K]");
    TORCH_CHECK(lengths.is_contiguous() && lengths.numel() == indices.size(0) * indices.size(1),
                "lengths must have one contiguous element per query");
    TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) == indices.size(0) &&
                block_table.stride(1) == 1, "block_table must be [B,pages] with contiguous pages");
    TORCH_CHECK(page_size == 1 || page_size == 64, "page_size must be 1 or 64");
    auto output = at::empty_like(indices);
    if (indices.numel() == 0) return output;
    TORCH_CHECK(indices.size(0) * indices.size(1) <= INT_MAX && indices.size(2) <= INT_MAX &&
                block_table.size(1) <= INT_MAX, "sparse index tensor exceeds launch limits");

    const at::cuda::CUDAGuard guard(indices.device());
    constexpr int threads = 256;
    const int blocks = std::min<int64_t>((indices.numel() + threads - 1) / threads, 65535);
    sparse_indices_to_physical_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
        indices.data_ptr<int32_t>(), lengths.data_ptr<int32_t>(), block_table.data_ptr<int32_t>(),
        output.data_ptr<int32_t>(), indices.size(1), indices.size(2), page_size == 64 ? 6 : 0,
        block_table.size(1), block_table.stride(0), indices.numel());
    CHECK_CUDA_KERNEL_LAUNCH();
    return output;
}
