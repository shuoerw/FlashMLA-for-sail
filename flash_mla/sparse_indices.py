"""Translate candidate positions through the paged KV-cache block table."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sparse_indices_to_physical(
    indices, lengths, block_table, output,
    query_count: tl.constexpr, width: tl.constexpr,
    page_size: tl.constexpr, page_count: tl.constexpr,
    table_stride: tl.constexpr, block_size: tl.constexpr,
):
    row = tl.program_id(1)
    columns = tl.program_id(0) * block_size + tl.arange(0, block_size)
    offsets = row.to(tl.int64) * width + columns
    length = tl.load(lengths + row)
    valid = (columns < width) & (columns < length)
    position = tl.load(indices + offsets, valid, other=0)
    page = position // page_size
    valid = valid & (position >= 0) & (page < page_count)
    block = tl.load(
        block_table + (row // query_count).to(tl.int64) * table_stride + page,
        valid, other=-1,
    )
    physical = block * page_size + (position % page_size)
    tl.store(output + offsets, tl.where(valid & (block >= 0), physical, -1), columns < width)


def sparse_indices_to_physical(indices, lengths, block_table, page_size):
    """Map contiguous int32 [B, S, K] positions and fill invalid candidates with -1."""
    if page_size not in (1, 64):
        raise ValueError("page_size must be 1 or 64")
    if indices.ndim != 3 or not indices.is_contiguous():
        raise ValueError("indices must be contiguous [B, S, K]")
    batch_size, query_count, width = indices.shape
    if not lengths.is_contiguous() or lengths.numel() != batch_size * query_count:
        raise ValueError("lengths must have one contiguous element per query")
    if (block_table.ndim != 2 or block_table.shape[0] != batch_size
            or block_table.stride(-1) != 1):
        raise ValueError("block_table must be [B, pages] with contiguous pages")
    if not indices.is_cuda or any(
        x.dtype != torch.int32 or x.device != indices.device
        for x in (indices, lengths, block_table)
    ):
        raise ValueError("all inputs must be int32 on the same CUDA device")
    output = torch.empty_like(indices)
    if output.numel():
        block_size = 256
        with torch.cuda.device(indices.device):
            _sparse_indices_to_physical[(triton.cdiv(width, block_size), batch_size * query_count)](
                indices, lengths, block_table, output,
                query_count, width, page_size, block_table.shape[1],
                block_table.stride(0), block_size,
            )
    return output
