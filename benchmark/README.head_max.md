# Sparse attention head-max validation

`flash_mla_sparse_fwd` accepts an optional contiguous BF16 `head_max_out`
with shape `[T, K]`. Each element is the maximum raw QK dot product across
all query heads for one candidate position. QK accumulation and the head
reduction use FP32, before the final BF16 conversion. Scale, softmax and
attention sinks do not affect this output.

M890 supports H64 and H128 with QK/V dimension 512 and one shared KV head.
Invalid candidate indices in the valid prefix produce negative infinity.
Positions beyond `topk_length` are unspecified.

H128 has two execution layouts. Native H128 computes all 128 heads in
one CTA per query token. Its paired-lane reduction computes two candidate
maxima with three warp shuffles instead of six, then combines the eight
head-warp partials through shared memory.

The head-pair layout exposes each query as two H64 tasks: heads 0–63 and
heads 64–127. Q, attention output, LSE and max-logit storage use affine views;
candidate indices and valid lengths remain shared by the original query.
Attention sinks retain their original per-head indexing. The scheduler can
therefore balance 64 query tokens as 128 tasks without increasing the batch.

Dispatch estimates native H128 and head-pair scheduling waves using relative
M890P CTA costs of 197 and 100. For eligible M890P schedules, GYH's
prefix/resume policy balances the final partial wave. H128 evaluates both
one and two physical SM waves, selecting a prefix plan only when its
estimated work is less than the unsplit head-pair schedule. It saves FP32 running attention state and resumes the original
candidate order. It does not merge independently normalized attention outputs.
A final kernel combines the two BF16 per-head-set maxima into `[T, K]`.
The prefix/resume route uses three kernels in total; an unsplit head-pair
route uses two, and native H128 uses one. The head-pair layout requires
`q.stride(0) == 128 * q.stride(1)` and K=8320; other layouts and capacities
retain native H128 support.

`T` counts query tokens on one device, including speculative verification
positions. With four positions per request, T=64 means 16 requests and
T=128 means 32 requests. These are different workloads from T=16.

Set `CUDA_VISIBLE_DEVICES` to an idle card before running these commands.

```sh
PYTHONPATH=. python tests/test_sparse_head_max.py
PYTHONPATH=. python benchmark/bench_head_max.py --label auto \
  --rows 16 32 64 128 256 --output head-max.json \
  --trace-dir traces --trace-rows 64 128
PYTHONPATH=. python benchmark/bench_head_max.py --label auto-prefix5500 \
  --valid-length 5500 --rows 16 64 128 --output head-max-prefix5500.json
```

Use `--kv-rows 131072 --unique-candidates` to measure a 128 MiB KV pool
with distinct candidates per query. The default pool is approximately 8 MiB
for K=8320 and fits in the tested M890P L2.

The benchmark captures each complete path in a graph and alternates their
measurement order. The control includes two H64 attention calls and a
maximum of their BF16 head-max outputs. It excludes concatenating the two
attention outputs, making the control comparison conservative. Reports
include all timing samples, head-max mismatch counts, attention differences,
query-token counts, candidate capacity, valid prefix length and SM count.
The standalone tests check exact binary-valued references, random data,
all-head coverage, negative scores, invalid indices, short KV storage,
non-contiguous input strides, empty queries and graph replay. Scheduled
H128 tests additionally compare attention, LSE, max logits and head maxima
against two H64 calls with changing candidate indices, valid lengths and
head-specific attention sinks. `tests/test_mimo_hs64.py` retains GYH's H64
scheduler regression coverage.

`--query-head-padding 1` exercises the native H128 fallback with padded
query-token storage. It changes the input layout and should be reported as
such rather than mixed into contiguous-input timing results.

## M890P validation

CNP88 card 1, 39 SMs, PyTorch 2.11, SDK 2.2.0-663c22, driver 2.2.1-rc0f8b.
BF16 Q/KV, H128/D512/shared KV, TopK=8320, 128 MiB KV pool and distinct
candidate indices per query. Each latency is the median of 21 samples,
with 10 graph replays per sample. The control and H128 order alternate.
These are standalone operator timings, not end-to-end model timings.

| Query tokens per device | Previous H128 (ee10efe) | This branch | GYH two H64 + MAX |
| --- | ---: | ---: | ---: |
| 64 | 1.054 ms | 0.908 ms | 1.081 ms |
| 128 | 1.877 ms | 1.795 ms | 1.789 ms |

At a valid prefix of 5500 candidates, previous/current H128 latencies are
0.734/0.649 ms for 64 query tokens and 1.272/1.281 ms for 128 query tokens.
The latter is approximately 0.7% slower; this branch does not improve every
candidate-length and batch combination.

Validation passed 11 H128 unittest methods and all 198 existing H64 pytest
cases. At 64/128 query tokens, audited head maxima and attention outputs
match the two-H64 control bitwise. The sampled native H128 fallbacks at
20, 32 and 256 query tokens differ from H64 by at most one BF16 ULP;
FP64 dot-product audits show rounding-boundary differences on both paths.
Both 64/128 query-token traces use three GPU kernels per invocation:
prefix, resume and candidate-head-max merge. The native M128 build uses
248 vector registers with no stack spills.
