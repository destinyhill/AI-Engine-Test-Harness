#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=float)
    parser.add_argument("--scale-file", type=Path, default=Path("data/output_scale.txt"))
    parser.add_argument("--out", type=Path, default=Path("data/silu_lut_int8.bin"))
    args = parser.parse_args()

    scale = args.scale
    if scale is None:
        scale = float(np.loadtxt(args.scale_file))
    values = np.arange(-128, 128, dtype=np.int16)
    fp32 = values.astype(np.float32) * scale
    activated = fp32 / (1.0 + np.exp(-fp32))
    quantized = np.clip(np.rint(activated / scale), -128, 127).astype(np.int8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    quantized.tofile(args.out)
    print(f"wrote {args.out} with scale={scale}")


if __name__ == "__main__":
    main()