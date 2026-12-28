"""Audit BF16 head-max differences against H64 control and FP64 dot products."""

import argparse
import json
from pathlib import Path
import sys

import torch

from flash_mla import flash_mla_sparse_fwd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_sparse_head_max import bf16_ulp_distance, make_case


def audit(rows, kv_rows=None, unique=False):
    q, kv, indices, lengths = make_case(128, rows, 8320, seed=1327 + rows,
                                       kv_rows=kv_rows, unique=unique)
    first, second, actual = [q.new_empty((rows, 8320)) for _ in range(3)]
    flash_mla_sparse_fwd(q[:, :64], kv, indices, 512**-0.5, head_max_out=first)
    flash_mla_sparse_fwd(q[:, 64:], kv, indices, 512**-0.5, head_max_out=second)
    control = torch.maximum(first, second)
    flash_mla_sparse_fwd(q, kv, indices, 512**-0.5, head_max_out=actual)
    mismatch = (actual != control).nonzero().cpu().tolist()
    distance = bf16_ulp_distance(actual, control).max().item()
    result = {"rows": rows, "values": actual.numel(), "mismatches": len(mismatch),
              "kv_rows": kv.shape[0], "unique_candidates": unique,
              "max_bf16_ulp": distance, "control_matches_fp64": 0,
              "actual_matches_fp64": 0, "examples": []}
    queries = {}
    for token, candidate in mismatch:
        if token not in queries:
            queries[token] = q[token].cpu().double()
        position = int(indices[token, 0, candidate].item())
        key = kv[position, 0].cpu().double()
        exact = (queries[token] @ key).max()
        rounded = exact.to(torch.bfloat16).item()
        a = actual[token, candidate].item()
        b = control[token, candidate].item()
        result["actual_matches_fp64"] += int(a == rounded)
        result["control_matches_fp64"] += int(b == rounded)
        if len(result["examples"]) < 4:
            result["examples"].append({"query": token, "candidate": candidate,
                "control": b, "actual": a, "fp64_max": exact.item(), "fp64_rounded_bf16": rounded})
    if distance > 1:
        raise AssertionError(f"More than one BF16 ULP: {result}")
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kv-rows", type=int)
    parser.add_argument("--unique-candidates", action="store_true")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    results = [audit(rows, args.kv_rows, args.unique_candidates) for rows in args.rows]
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
