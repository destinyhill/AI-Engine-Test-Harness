#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np


def parse_shape(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(",") if part)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("actual", type=Path)
    parser.add_argument("expected", type=Path)
    parser.add_argument("--shape", required=True)
    parser.add_argument("--dtype", default="int8")
    parser.add_argument("--report", type=Path, default=Path("golden/compare_report.txt"))
    parser.add_argument("--max-print", type=int, default=20)
    args = parser.parse_args()

    dtype = np.dtype(args.dtype)
    shape = parse_shape(args.shape)
    actual = np.fromfile(args.actual, dtype=dtype).reshape(shape).astype(np.float64)
    expected = np.fromfile(args.expected, dtype=dtype).reshape(shape).astype(np.float64)
    diff = actual - expected
    abs_diff = np.abs(diff)
    flat_mismatch = np.flatnonzero(diff.reshape(-1) != 0)
    dot = float(np.dot(actual.reshape(-1), expected.reshape(-1)))
    denom = float(np.linalg.norm(actual.reshape(-1)) * np.linalg.norm(expected.reshape(-1)))
    cosine = dot / denom if denom else 0.0
    lines = [
        f"shape: {list(shape)}",
        f"dtype: {args.dtype}",
        f"mismatches: {flat_mismatch.size}",
        f"max_abs_error: {float(abs_diff.max()) if abs_diff.size else 0.0}",
        f"mean_abs_error: {float(abs_diff.mean()) if abs_diff.size else 0.0}",
        f"cosine_similarity: {cosine}",
        f"actual_min/max/mean: {actual.min()} {actual.max()} {actual.mean()}",
        f"expected_min/max/mean: {expected.min()} {expected.max()} {expected.mean()}",
    ]
    for index in flat_mismatch[: args.max_print]:
        lines.append(f"mismatch[{int(index)}]: actual={actual.reshape(-1)[index]} expected={expected.reshape(-1)[index]}")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()