# Sparse attention head-max validation

`flash_mla_sparse_fwd` accepts an optional contiguous BF16 `head_max_out`
with shape `[T, K]`. Each element is the maximum raw QK dot product across
all query heads for one candidate position. QK accumulation and the head
reduction use FP32, before the final BF16 conversion. Scale, softmax and
attention sinks do not affect this output.

M890 supports H64 and H128 with QK/V dimension 512 and one shared KV head.
Invalid candidate indices in the valid prefix produce negative infinity.
Positions beyond `topk_length` are unspecified.

H128 has two execution layouts. Native H128 computes all heads in one CTA
per query token and writes head maxima from the existing QK fragments.
Parallel head tiles compute heads 0–63 and 64–127 in separate CTAs in one
attention launch, followed by a small head-max merge. Both layouts retain
the attention arithmetic of their corresponding existing kernel.

For K=8320, dispatch estimates the number of SM scheduling waves and uses
relative M890 CTA costs of 100 for H64 and 195 for H128. It selects parallel
head tiles only when their wave advantage covers the merge. Other candidate
capacities use native H128. The kernel count can therefore be one or two.

`T` counts query tokens on one device. It includes speculative verification
positions and is not necessarily the number of requests.

Set `CUDA_VISIBLE_DEVICES` to an idle card before running these commands.

```sh
PYTHONPATH=. python tests/test_sparse_head_max.py
PYTHONPATH=. python benchmark/bench_head_max.py --label auto \
  --rows 1 8 16 32 64 128 256 --output head-max.json \
  --trace-dir traces --trace-rows 16 64 128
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
non-contiguous input strides, empty queries and graph replay.
