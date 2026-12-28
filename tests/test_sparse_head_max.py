"""Correctness coverage for sparse-attention candidate maxima across heads."""

import unittest

import torch

from flash_mla import flash_mla_sparse_fwd


def make_case(heads, rows, topk, *, ragged=False, strided=False, seed=17, exact=False,
              kv_rows=None, unique=False):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    kv_rows = max(topk + 17, 1024) if kv_rows is None else kv_rows
    q = torch.randn((rows, heads * (2 if strided else 1), 512),
                    device="cuda", dtype=torch.bfloat16, generator=generator)
    kv = torch.randn((kv_rows, 2 if strided else 1, 512),
                     device="cuda", dtype=torch.bfloat16, generator=generator)
    if strided:
        q = q[:, ::2]
        kv = kv[:, :1]
    if exact:
        q.copy_(torch.randint(-4, 5, q.shape, device="cuda", generator=generator) * 0.125)
        kv.copy_(torch.randint(-4, 5, kv.shape, device="cuda", generator=generator) * 0.125)
    storage = torch.randint(0, kv_rows, (rows, 1, topk + (16 if strided else 0)),
                            device="cuda", dtype=torch.int32, generator=generator)
    indices = storage[:, :, :topk]
    if unique:
        if kv_rows < topk:
            raise ValueError("unique candidates require kv_rows >= topk")
        order = torch.rand((rows, kv_rows), device="cuda", dtype=torch.float32, generator=generator)
        indices[:, 0].copy_(order.topk(topk, dim=1).indices.to(torch.int32))
    lengths = None
    if ragged:
        options = torch.tensor([0, 1, 31, 32, 33, 63, 64, 65, topk - 1, topk],
                               device="cuda", dtype=torch.int32)
        lengths = options[torch.arange(rows, device="cuda") % len(options)]
        indices[:, :, 5::37] = -1
        indices[:, :, 11::43] = kv_rows
        indices[:, :, 23::59] = -2147483648
        if rows > 2:
            indices[2].fill_(-1)
    return q, kv, indices, lengths


def reference_head_max(q, kv, indices):
    result = []
    for token in range(q.shape[0]):
        positions = indices[token, 0].long()
        valid = (positions >= 0) & (positions < kv.shape[0])
        candidates = kv[:, 0].index_select(0, positions.clamp(0, kv.shape[0] - 1)).float()
        scores = q[token].float() @ candidates.T
        maximum = scores.amax(0).masked_fill_(~valid, -float("inf"))
        result.append(maximum.to(torch.bfloat16))
    return torch.stack(result) if result else q.new_empty((0, indices.shape[-1]))


def bf16_ulp_distance(first, second):
    def ordered(tensor):
        bits = tensor.contiguous().view(torch.int16).to(torch.int32) & 0xffff
        return torch.where((bits & 0x8000) != 0, (~bits) & 0xffff, bits ^ 0x8000)
    return (ordered(first) - ordered(second)).abs()


@unittest.skipUnless(torch.cuda.is_available(), "requires a PPU device")
class SparseHeadMaxTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.backends.cuda.matmul.allow_tf32 = False
        if torch.cuda.get_device_capability() != (8, 9):
            raise unittest.SkipTest("head-max requires M890")

    def check_case(self, heads, rows, topk, **options):
        q, kv, indices, lengths = make_case(heads, rows, topk, **options)
        maximum = q.new_full((rows, topk), 123)
        flash_mla_sparse_fwd(q, kv, indices, 512**-0.5,
                             topk_length=lengths, head_max_out=maximum)
        expected = reference_head_max(q, kv, indices)
        prefix = torch.arange(topk, device=q.device)[None, :] < (
            lengths[:, None] if lengths is not None else topk)
        prefix = prefix.expand(rows, topk)
        if options.get("exact", False):
            torch.testing.assert_close(maximum[prefix], expected[prefix], rtol=0, atol=0)
        else:
            actual, reference = maximum[prefix], expected[prefix]
            torch.testing.assert_close(torch.isfinite(actual), torch.isfinite(reference))
            torch.testing.assert_close(torch.isneginf(actual), torch.isneginf(reference))
            finite = torch.isfinite(reference)
            if finite.any():
                self.assertLessEqual(bf16_ulp_distance(actual[finite], reference[finite]).max().item(), 1)
        torch.cuda.synchronize()

    def test_exact_head_and_candidate_mapping(self):
        for heads in (64, 128):
            for topk in (512, 8320):
                with self.subTest(heads=heads, topk=topk):
                    self.check_case(heads, 3, topk, exact=True)

    def test_ragged_invalid_and_strided_inputs(self):
        for heads in (64, 128):
            with self.subTest(heads=heads):
                self.check_case(heads, 10, 8320, ragged=True, strided=True, exact=True)

    def test_random_inputs(self):
        for rows in (8, 64):
            for seed in (19, 41, 73):
                with self.subTest(rows=rows, seed=seed):
                    self.check_case(128, rows, 8320, seed=seed)

    def test_each_head_can_supply_the_maximum(self):
        q = torch.zeros((1, 128, 512), device="cuda", dtype=torch.bfloat16)
        q[0, torch.arange(128), torch.arange(128)] = 1
        kv = torch.zeros((512, 1, 512), device="cuda", dtype=torch.bfloat16)
        kv[torch.arange(512), 0, torch.arange(512) % 128] = 2
        indices = torch.arange(512, device="cuda", dtype=torch.int32)[None, None]
        maximum = q.new_empty((1, 512))
        flash_mla_sparse_fwd(q, kv, indices, 0.125, head_max_out=maximum)
        torch.testing.assert_close(maximum, torch.full_like(maximum, 2), rtol=0, atol=0)

    def test_negative_scores_and_small_cache(self):
        q = torch.zeros((1, 128, 512), device="cuda", dtype=torch.bfloat16)
        q[:, :, 0] = -2
        q[:, 127, 0] = -1
        kv = torch.ones((257, 1, 512), device="cuda", dtype=torch.bfloat16)
        indices = (torch.arange(8320, device="cuda", dtype=torch.int32) % 257)[None, None]
        maximum = q.new_empty((1, 8320))
        flash_mla_sparse_fwd(q, kv, indices, 512**-0.5, head_max_out=maximum)
        torch.testing.assert_close(maximum, torch.full_like(maximum, -1), rtol=0, atol=0)

    def test_attention_unchanged(self):
        for topk in (512, 8320):
            with self.subTest(topk=topk):
                q, kv, indices, lengths = make_case(128, 128, topk, ragged=True)
                sink = torch.linspace(-2, 2, 128, device="cuda", dtype=torch.float32)
                native = flash_mla_sparse_fwd(q, kv, indices, 512**-0.5,
                                             attn_sink=sink, topk_length=lengths)
                halves = [flash_mla_sparse_fwd(q[:, h:h + 64], kv, indices, 512**-0.5,
                                               attn_sink=sink[h:h + 64], topk_length=lengths)
                          for h in (0, 64)]
                tiled = tuple(torch.cat([halves[0][i], halves[1][i]], dim=1) for i in range(3))
                maximum = q.new_empty((128, topk))
                actual = flash_mla_sparse_fwd(q, kv, indices, 512**-0.5,
                                             attn_sink=sink, topk_length=lengths, head_max_out=maximum)
                def identical(expected):
                    try:
                        for a, b in zip(actual, expected):
                            torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
                        return True
                    except AssertionError:
                        return False
                self.assertTrue(identical(native) or identical(tiled),
                                "attention changed from both existing arithmetic paths")

    def test_large_batch_head_max(self):
        self.check_case(128, 256, 512, ragged=True, strided=True, exact=True)

    def test_graph_replay(self):
        q, kv, indices, lengths = make_case(128, 3, 8320, ragged=True, exact=True)
        maximum = q.new_empty((3, 8320))
        def run():
            return flash_mla_sparse_fwd(q, kv, indices, 512**-0.5,
                                        topk_length=lengths, head_max_out=maximum)
        run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        graph.replay()
        q.mul_(2)
        graph.replay()
        expected = reference_head_max(q, kv, indices)
        prefix = torch.arange(8320, device=q.device)[None] < lengths[:, None]
        torch.testing.assert_close(maximum[prefix], expected[prefix], rtol=0, atol=0)

    def test_padded_query_token_stride(self):
        q, kv, indices, lengths = make_case(128, 5, 8320, ragged=True, exact=True)
        padded = q.new_empty((q.size(0), 144, 512))
        padded[:, :128].copy_(q)
        q = padded[:, :128]
        maximum = q.new_full((q.size(0), 8320), 123)
        actual = flash_mla_sparse_fwd(q, kv, indices, 512**-0.5,
                                    topk_length=lengths, head_max_out=maximum)
        expected = reference_head_max(q, kv, indices)
        valid = torch.arange(8320, device=q.device)[None] < lengths[:, None]
        torch.testing.assert_close(maximum[valid], expected[valid], rtol=0, atol=0)
        # Keep the native M128 arithmetic on a contiguous Q reference.
        # Extra invalid storage does not change any query's valid prefix.
        control_indices = torch.nn.functional.pad(indices, (0, 128), value=-1)
        control_max = q.new_empty((q.size(0), control_indices.size(-1)))
        control = flash_mla_sparse_fwd(q.contiguous(), kv, control_indices, 512**-0.5,
            topk_length=lengths, head_max_out=control_max)
        for a, b in zip(actual, control):
            torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)

    def test_head_pair_scheduler_graph(self):
        # 64/128 query tokens exercise 128/256 independently scheduled head sets.
        for queries in (64, 66, 80, 128, 132, 160):
            with self.subTest(queries=queries):
                q, kv, indices, lengths = make_case(128, queries, 8320)
                lengths = torch.full((queries,), 8320, device=q.device, dtype=torch.int32)
                sink = torch.linspace(-3, 3, 128, device=q.device)
                maximum = q.new_full((queries, 8320), 123)
                def run():
                    return flash_mla_sparse_fwd(q, kv, indices, 512**-0.5,
                        attn_sink=sink, topk_length=lengths, head_max_out=maximum)
                run()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    actual = run()
                for change in range(3):
                    if change == 1:
                        edge = [0, 1, 63, 64, 127, 128, 2943, 2944, 2945, 8320]
                        lengths.copy_(lengths.new_tensor((edge * (queries // len(edge) + 1))[:queries]))
                        indices[:, :, 13::47] = -1
                        indices[:, :, 29::79] = kv.size(0)
                        q.neg_()
                    elif change == 2:
                        lengths.fill_(8320)
                        q[:, ::3].fill_(float("nan"))
                    graph.replay()
                    halves = []
                    maxima = []
                    for head in (0, 64):
                        part = q.new_empty((queries, 8320))
                        halves.append(flash_mla_sparse_fwd(q[:, head:head + 64], kv, indices,
                            512**-0.5, attn_sink=sink[head:head + 64],
                            topk_length=lengths, head_max_out=part))
                        maxima.append(part)
                    for output in range(3):
                        control = torch.cat([half[output] for half in halves], dim=1)
                        torch.testing.assert_close(actual[output], control, rtol=0, atol=0, equal_nan=True)
                    valid = torch.arange(8320, device=q.device)[None] < lengths[:, None]
                    control_max = torch.maximum(*maxima)
                    torch.testing.assert_close(maximum[valid], control_max[valid],
                                               rtol=0, atol=0, equal_nan=True)

    def test_empty_query(self):
        q = torch.empty((0, 128, 512), device="cuda", dtype=torch.bfloat16)
        kv = q.new_empty((512, 1, 512))
        indices = torch.empty((0, 1, 8320), device="cuda", dtype=torch.int32)
        maximum = q.new_empty((0, 8320))
        out, logits, lse = flash_mla_sparse_fwd(q, kv, indices, 1, head_max_out=maximum)
        self.assertEqual(out.shape, (0, 128, 512))
        self.assertEqual(logits.shape, (0, 128))
        self.assertEqual(lse.shape, (0, 128))


if __name__ == "__main__":
    unittest.main(verbosity=2)
