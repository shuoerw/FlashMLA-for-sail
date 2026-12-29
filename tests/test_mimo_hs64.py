"""Bitwise regression for the M890P MiMo Verify4 HS64 launch policies."""

import pytest
import torch

from flash_mla import flash_mla_sparse_fwd


def _bits(tensor):
    dtype = torch.int16 if tensor.dtype == torch.bfloat16 else torch.int32
    return tensor.contiguous().view(dtype)


@pytest.mark.parametrize(
    "rows,kv_rows",
    [(r, 16384) for r in (20, 24, 28, 29, 32, 36, 38, 39)]
    + [(20, 256), (24, 512), (28, 768), (31, 769), (32, 1024), (36, 4096)],
)
@pytest.mark.parametrize("width", [2176, 8320])
@torch.inference_mode()
def test_h128_first_partial_wave(rows, kv_rows, width):
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        pytest.skip("requires an M890P")
    if torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count != 39:
        pytest.skip("requires 39 CUs")

    torch.manual_seed(512)
    q = torch.randn(rows, 128, 512, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(kv_rows, 1, 512, device="cuda", dtype=q.dtype)
    ids = torch.randint(kv.size(0), (rows, 1, width), device="cuda", dtype=torch.int32)
    lengths = torch.full((rows,), min(kv_rows, width), device="cuda", dtype=torch.int32)
    sink = torch.randn(128, device="cuda") if width == 2176 else None

    def forward(heads):
        return flash_mla_sparse_fwd(
            q[:, heads], kv, ids, 512**-0.5, topk_length=lengths,
            attn_sink=sink[heads] if sink is not None else None,
        )

    forward(slice(None))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = forward(slice(None))

    def check():
        graph.replay()
        left, right = forward(slice(0, 64)), forward(slice(64, 128))
        for output, a, b in zip(actual, left, right):
            assert torch.equal(_bits(output), _bits(torch.cat((a, b), dim=1)))

    check()
    # Replay the same graph with independent rows, then restore full lengths.
    lengths[::3] = 0
    lengths[1::3] = 65
    ids[:, :, 11::23] = -1
    check()
    lengths.fill_(min(kv_rows, width))
    check()


@pytest.mark.parametrize("rows", range(128, 257, 4))
@pytest.mark.parametrize("width,store_max", [(8320, False), (8320, True), (2176, False)])
@pytest.mark.parametrize("strided", [False, True])
@torch.inference_mode()
def test_mimo_hs64_graph(rows, width, store_max, strided):
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        pytest.skip("requires an M890P")
    torch.manual_seed(512)
    q = torch.randn(rows, 64, 512, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(4096, 1, 1024 if strided else 512, device="cuda", dtype=q.dtype)[..., :512]
    ids = torch.randint(4096, (rows, 1, width), dtype=torch.int32, device="cuda")
    lengths = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    sink = torch.randn(64, device="cuda") if strided else None

    def forward(chunk):
        head_max = q.new_empty((q[chunk].size(0), width)) if store_max else None
        outputs = flash_mla_sparse_fwd(
            q[chunk], kv, ids[chunk], 512**-0.5, topk_length=lengths[chunk],
            attn_sink=sink, head_max_out=head_max,
        )
        return list(outputs) + ([head_max] if store_max else [])

    def check(outputs):
        # Chunks of at most 64 rows use the ungrouped reference path.
        chunks = [forward(slice(i, i + 64)) for i in range(0, rows, 64)]
        for i, actual in enumerate(outputs):
            expected = torch.cat([chunk[i] for chunk in chunks])
            if i == 3:
                valid = torch.arange(width, device="cuda")[None, :] < lengths[:, None]
                actual, expected = actual[valid], expected[valid]
            assert torch.equal(_bits(actual), _bits(expected)), i

    check(forward(slice(None)))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = forward(slice(None))
    # Exercise both sides of a resumed KV pair, including all owner
    # boundaries when some queries per CTA have no prefix.
    cus = torch.cuda.get_device_properties(q.device).multi_processor_count
    tail = rows % cus
    split = min(rows // cus + 1, cus // tail) if tail else 0
    if split >= 2:
        cut = 128 * ((width // 128 + (split + 1) // 2) // split + 1)
        edge = [0, 1, 63, 64, 127, 128, cut - 1, cut, cut + 1, width]
        lengths.copy_(lengths.new_tensor((edge * (rows // len(edge) + 1))[:rows]))
        graph.replay()
        check(outputs)
        lengths.fill_(width)
    for case in range(6 if store_max else 3):
        if case == 1:
            ids[:, :, 11::23] = -1
            ids[:, :, 13::51] = kv.size(0)
            lengths.copy_(torch.arange(rows, device="cuda", dtype=torch.int32) * (width // rows))
        elif case == 2:
            q.neg_()
            lengths[::2] = 0
            lengths[1::2] = 65
        elif case == 3:
            lengths.fill_(width)
            q[:, ::3].fill_(float("nan"))
        elif case == 4:
            q.zero_()
            q[:, ::4].fill_(float("inf"))
        elif case == 5:
            q.zero_()
            q[:, 1::2].fill_(-0.0)
        graph.replay()
        check(outputs)
