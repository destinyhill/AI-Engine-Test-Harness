#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Reorder stem weights. Default keeps OIHW for the first AIE bring-up.")
    parser.add_argument("--input", type=Path, default=Path("data/stem_weight_int8.bin"))
    parser.add_argument("--output", type=Path, default=Path("data/stem_weight_int8.bin"))
    parser.add_argument("--layout", choices=["OIHW", "OHWI"], default="OIHW")
    args = parser.parse_args()

    weight = np.fromfile(args.input, dtype=np.int8).reshape(32, 12, 3, 3)
    if args.layout == "OHWI":
        weight = np.transpose(weight, (0, 2, 3, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    weight.astype(np.int8).tofile(args.output)
    print(f"wrote {args.output} as {args.layout}")


if __name__ == "__main__":
    main()