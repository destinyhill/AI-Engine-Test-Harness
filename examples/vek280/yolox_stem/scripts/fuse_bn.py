#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weight", type=Path, default=Path("data/stem_weight_fp32.bin"))
    parser.add_argument("--bias", type=Path, default=Path("data/stem_bias_fp32.bin"))
    parser.add_argument("--bn-gamma", type=Path)
    parser.add_argument("--bn-beta", type=Path)
    parser.add_argument("--bn-mean", type=Path)
    parser.add_argument("--bn-var", type=Path)
    parser.add_argument("--eps", type=float, default=1e-5)
    parser.add_argument("--out-weight", type=Path, default=Path("data/stem_weight_fused_fp32.bin"))
    parser.add_argument("--out-bias", type=Path, default=Path("data/stem_bias_fused_fp32.bin"))
    args = parser.parse_args()

    weight = np.fromfile(args.weight, dtype=np.float32).reshape(32, 12, 3, 3)
    if args.bias.exists():
        bias = np.fromfile(args.bias, dtype=np.float32)
    else:
        bias = np.zeros((32,), dtype=np.float32)

    if all([args.bn_gamma, args.bn_beta, args.bn_mean, args.bn_var]):
        gamma = np.fromfile(args.bn_gamma, dtype=np.float32)
        beta = np.fromfile(args.bn_beta, dtype=np.float32)
        mean = np.fromfile(args.bn_mean, dtype=np.float32)
        var = np.fromfile(args.bn_var, dtype=np.float32)
        scale = gamma / np.sqrt(var + args.eps)
        weight = weight * scale.reshape(32, 1, 1, 1)
        bias = beta + (bias - mean) * scale

    args.out_weight.parent.mkdir(parents=True, exist_ok=True)
    weight.astype(np.float32).tofile(args.out_weight)
    bias.astype(np.float32).tofile(args.out_bias)
    print(f"wrote {args.out_weight} and {args.out_bias}")


if __name__ == "__main__":
    main()