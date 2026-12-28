"""Compare native H128 head-max with two H64 attention calls and a maximum."""

import argparse
import gzip
import json
import os
from pathlib import Path
import statistics
import sys

import torch

from flash_mla import flash_mla_sparse_fwd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_sparse_head_max import make_case, reference_head_max


def capture(function):
    for _ in range(3):
        function()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = function()
    return graph, outputs


def measure(graph, repeats):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / repeats


def export_trace(path, label, graph):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                             torch.profiler.ProfilerActivity.CUDA]) as profiler:
        for _ in range(3):
            with torch.profiler.record_function(label):
                graph.replay()
        torch.cuda.synchronize()
    plain = path.with_suffix("")
    profiler.export_chrome_trace(str(plain))
    with plain.open("rb") as source, gzip.open(path, "wb") as target:
        target.write(source.read())
    plain.unlink()


def benchmark(rows, args):
    q, kv, indices, lengths = make_case(128, rows, args.topk,
                                       ragged=args.ragged, seed=1327 + rows,
                                       kv_rows=args.kv_rows, unique=args.unique_candidates)
    if args.query_head_padding:
        storage = q.new_empty((rows, 128 + args.query_head_padding, 512))
        storage[:, :128].copy_(q)
        q = storage[:, :128]
    if args.valid_length is not None:
        lengths = torch.full((rows,), args.valid_length, device=q.device, dtype=torch.int32)
    heads = [q[:, :64], q[:, 64:]]
    halves = [q.new_empty((rows, 64, 512)) for _ in range(2)]
    scores = [q.new_empty((rows, args.topk)) for _ in range(2)]
    combined = q.new_empty((rows, args.topk))
    fused_scores = torch.empty_like(combined)
    fused_out = torch.empty_like(q)
    ordinary_out = torch.empty_like(q)
    scale = 512**-0.5

    def control():
        result = [flash_mla_sparse_fwd(heads[h], kv, indices, scale,
                                       topk_length=lengths, out=halves[h], head_max_out=scores[h])
                  for h in range(2)]
        torch.maximum(scores[0], scores[1], out=combined)
        return result

    def fused():
        return flash_mla_sparse_fwd(q, kv, indices, scale, topk_length=lengths,
                                    out=fused_out, head_max_out=fused_scores)

    def ordinary():
        return flash_mla_sparse_fwd(q, kv, indices, scale, topk_length=lengths, out=ordinary_out)

    control()
    fused()
    ordinary()
    torch.cuda.synchronize()
    valid = torch.arange(args.topk, device=q.device)[None] < (
        lengths[:, None] if lengths is not None else args.topk)
    valid = valid.expand(rows, args.topk)
    a, b = combined[valid], fused_scores[valid]
    finite = torch.isfinite(a) & torch.isfinite(b)
    mismatch = (a != b).sum().item()
    absolute = (a[finite].float() - b[finite].float()).abs()
    comparison = {"head_max_values": a.numel(), "head_max_mismatches": mismatch,
                  "head_max_max_abs": absolute.max().item() if absolute.numel() else 0,
                  "attention_max_abs_vs_two_h64": max(
                      (fused_out[:, :64].float() - halves[0].float()).abs().max().item(),
                      (fused_out[:, 64:].float() - halves[1].float()).abs().max().item()),
                  "attention_max_abs_vs_native_h128":
                      (fused_out.float() - ordinary_out.float()).abs().max().item()}
    if not torch.equal(torch.isneginf(a), torch.isneginf(b)):
        raise AssertionError("H128 and H64 disagree on masked candidate positions")
    torch.testing.assert_close(a, b, rtol=0.008, atol=1e-4)
    if rows <= 16:
        reference = reference_head_max(q, kv, indices)[valid]
        torch.testing.assert_close(b, reference, rtol=0.008, atol=1e-4)
        comparison["head_max_mismatches_vs_fp32_reference"] = (b != reference).sum().item()

    graphs = {}
    captured_outputs = {}
    for name, function in (("two_h64_plus_max", control), ("h128_fused", fused),
                           ("h128_attention_only", ordinary)):
        graphs[name], captured_outputs[name] = capture(function)
    timings = {name: [] for name in graphs}
    names = list(graphs)
    for trial in range(args.trials):
        for name in names if trial % 2 == 0 else reversed(names):
            timings[name].append(measure(graphs[name], args.repeats))
    median = {name: statistics.median(samples) for name, samples in timings.items()}
    result = {"rows": rows, "topk": args.topk, "ragged": args.ragged,
              "valid_length": args.valid_length, "kv_rows": kv.shape[0],
              "unique_candidates": args.unique_candidates,
              "median_us": median, "samples_us": timings, "correctness": comparison,
              "speedup": median["two_h64_plus_max"] / median["h128_fused"]}
    print(json.dumps(result), flush=True)
    if args.trace_dir and rows in args.trace_rows:
        directory = Path(args.trace_dir)
        directory.mkdir(parents=True, exist_ok=True)
        for name in ("two_h64_plus_max", "h128_fused"):
            export_trace(directory / f"{name}-rows{rows}.trace.json.gz", name, graphs[name])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 8, 16, 32, 64, 128, 256])
    parser.add_argument("--topk", type=int, default=8320)
    parser.add_argument("--ragged", action="store_true")
    parser.add_argument("--label", default="h128_head_max")
    parser.add_argument("--valid-length", type=int)
    parser.add_argument("--kv-rows", type=int)
    parser.add_argument("--query-head-padding", type=int, default=0,
                        help="pad storage between query tokens to exercise the stride fallback")
    parser.add_argument("--unique-candidates", action="store_true")
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--trace-rows", type=int, nargs="+", default=[16, 64, 128])
    args = parser.parse_args()
    if args.valid_length is not None and not 0 <= args.valid_length <= args.topk:
        parser.error("--valid-length must be between zero and --topk")
    if args.query_head_padding < 0:
        parser.error("--query-head-padding must be nonnegative")
    torch.backends.cuda.matmul.allow_tf32 = False
    report = {"device": torch.cuda.get_device_name(), "torch": torch.__version__,
              "multiprocessors": torch.cuda.get_device_properties(0).multi_processor_count,
              "implementation": args.label,
              "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "query_head_padding": args.query_head_padding,
              "baseline_includes_output_concatenation": False, "results": []}
    for rows in args.rows:
        report["results"].append(benchmark(rows, args))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
