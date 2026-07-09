#!/usr/bin/env python3
"""Convert raw .bin tensors into AIE PLIO .txt stimulus files.

The graph in ``aie/graph.h`` declares 128-bit PLIO ports that reference
``data/*.txt`` files. Those text files are only consumed by standalone AIE
simulation (``x86simulator`` / ``aiesimulator``); the test-harness hardware
path streams the ``.bin`` buffers over the harness channels instead.

Each 128-bit PLIO transfer carries ``128 / (8 * sizeof(dtype))`` elements, so
one line holds 16 ``int8`` values or 4 ``int32`` values (space separated,
decimal). Element counts that are not a multiple of the per-line width are
zero padded to fill the final transfer.
"""
import argparse
from pathlib import Path

import numpy as np

PLIO_BITS = 128

DTYPES = {
    "int8": np.int8,
    "int32": np.int32,
}

# Standard stem stimulus set: (bin name, txt name, dtype).
STANDARD_SET = [
    ("focus_out_int8.bin", "focus_out_int8.txt", "int8"),
    ("stem_weight_int8.bin", "stem_weight_int8.txt", "int8"),
    ("stem_bias_int32.bin", "stem_bias_int32.txt", "int32"),
    ("silu_lut_int8.bin", "silu_lut_int8.txt", "int8"),
]


def per_line(dtype: np.dtype) -> int:
    return PLIO_BITS // (8 * np.dtype(dtype).itemsize)


def convert(bin_path: Path, txt_path: Path, dtype_name: str) -> int:
    dtype = DTYPES[dtype_name]
    data = np.fromfile(bin_path, dtype=dtype)
    width = per_line(dtype)
    remainder = data.size % width
    if remainder:
        data = np.concatenate([data, np.zeros(width - remainder, dtype=dtype)])
    rows = data.reshape(-1, width)
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    with txt_path.open("w") as handle:
        for row in rows:
            handle.write(" ".join(str(int(value)) for value in row) + "\n")
    return rows.shape[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory holding the .bin/.txt files")
    parser.add_argument("--input", type=Path, help="Single .bin file to convert (requires --output and --dtype)")
    parser.add_argument("--output", type=Path, help="Single .txt output path")
    parser.add_argument("--dtype", choices=sorted(DTYPES), help="Element type for --input")
    parser.add_argument("--identity", action="store_true", help="Convert only the focus input used by identity-copy mode")
    args = parser.parse_args()

    if args.input:
        if not args.output or not args.dtype:
            raise SystemExit("--input requires --output and --dtype")
        lines = convert(args.input, args.output, args.dtype)
        print(f"wrote {args.output} ({lines} transfers)")
        return

    entries = STANDARD_SET[:1] if args.identity else STANDARD_SET
    for bin_name, txt_name, dtype_name in entries:
        bin_path = args.data_dir / bin_name
        if not bin_path.exists():
            print(f"skip {bin_path} (missing)")
            continue
        txt_path = args.data_dir / txt_name
        lines = convert(bin_path, txt_path, dtype_name)
        print(f"wrote {txt_path} ({lines} transfers)")


if __name__ == "__main__":
    main()
