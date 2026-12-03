"""Bitwise regression for the M890P MiMo Verify4 HS64 launch policies."""

import pytest
import torch

from flash_mla import flash_mla_sparse_fwd


def _bits(tensor):
    dtype = torch.int16 if tensor.dtype == torch.bfloat16 else torch.int32
    return tensor.contiguous().view(dtype)


@pytest.mark.parametrize("width,store_max", [(8320, False), (8320, True), (2176, False)])
@pytest.mark.parametrize("strided", [False, True])
@torch.inference_mode()
def test_mimo_hs64_graph(width, store_max, strided):
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        pytest.skip("requires an M890P")
    torch.manual_seed(512)
    q = torch.randn(128, 64, 512, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(4096, 1, 1024 if strided else 512, device="cuda", dtype=q.dtype)[..., :512]
    ids = torch.randint(4096, (128, 1, width), dtype=torch.int32, device="cuda")
    lengths = torch.full((128,), width, device="cuda", dtype=torch.int32)
    sink = torch.randn(64, device="cuda") if strided else None

    def forward(rows):
        head_max = q.new_empty((q[rows].size(0), width)) if store_max else None
        outputs = flash_mla_sparse_fwd(
            q[rows], kv, ids[rows], 512**-0.5, topk_length=lengths[rows],
            attn_sink=sink, head_max_out=head_max,
        )
        return list(outputs) + ([head_max] if store_max else [])

    def check(outputs):
        # Two 64-row calls use the ungrouped upstream path on the same inputs.
        halves = [forward(slice(0, 64)), forward(slice(64, 128))]
        for i, actual in enumerate(outputs):
            expected = torch.cat([half[i] for half in halves])
            if i == 3:
                valid = torch.arange(width, device="cuda")[None, :] < lengths[:, None]
                actual, expected = actual[valid], expected[valid]
            assert torch.equal(_bits(actual), _bits(expected)), i

    check(forward(slice(None)))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = forward(slice(None))
    for case in range(6 if store_max else 3):
        if case == 1:
            ids[:, :, 11::23] = -1
            ids[:, :, 13::51] = kv.size(0)
            lengths.copy_(torch.arange(128, device="cuda", dtype=torch.int32) * (width // 128))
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
