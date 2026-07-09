#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np


CIN = 12
COUT = 32


def qsym_scale(values: np.ndarray) -> float:
    max_abs = float(np.max(np.abs(values)))
    return max(max_abs / 127.0, 1.0e-8)


def quantize_i8(values: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(np.rint(values / scale), -128, 127).astype(np.int8)


def conv3x3_i32(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    _, _, height, width = x.shape
    padded = np.pad(x.astype(np.int32), ((0, 0), (0, 0), (1, 1), (1, 1)))
    out = np.zeros((1, COUT, height, width), dtype=np.int32)
    for oc in range(COUT):
        acc = np.full((height, width), bias[oc], dtype=np.int32)
        for ic in range(CIN):
            for ky in range(3):
                for kx in range(3):
                    acc += padded[0, ic, ky : ky + height, kx : kx + width] * np.int32(weight[oc, ic, ky, kx])
        out[0, oc] = acc
    return out


def rounded_shift(values: np.ndarray, shift: int) -> np.ndarray:
    if shift <= 0:
        return values
    offset = np.int32(1 << (shift - 1))
    positive = values >= 0
    out = np.empty_like(values, dtype=np.int32)
    out[positive] = (values[positive] + offset) >> shift
    out[~positive] = -(((-values[~positive]) + offset) >> shift)
    return out


def silu(values: np.ndarray, scale: float) -> np.ndarray:
    fp32 = values.astype(np.float32) * scale
    out = fp32 / (1.0 + np.exp(-fp32))
    return quantize_i8(out, scale)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--height", type=int, default=8)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--requant-shift", type=int, default=8)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()

    data_dir = args.root / "data"
    golden_dir = args.root / "golden"
    focus = np.fromfile(golden_dir / "focus_out_fp32.bin", dtype=np.float32).reshape(1, CIN, args.height, args.width)
    weight_path = data_dir / "stem_weight_fused_fp32.bin"
    if not weight_path.exists():
        weight_path = data_dir / "stem_weight_fp32.bin"
    weight = np.fromfile(weight_path, dtype=np.float32).reshape(COUT, CIN, 3, 3)
    bias = np.fromfile(data_dir / "stem_bias_fused_fp32.bin", dtype=np.float32)

    input_scale = qsym_scale(focus)
    weight_scale = np.array([qsym_scale(weight[c]) for c in range(COUT)], dtype=np.float32)
    focus_q = quantize_i8(focus, input_scale)
    weight_q = np.stack([quantize_i8(weight[c], float(weight_scale[c])) for c in range(COUT)]).astype(np.int8)
    bias_q = np.rint(bias / (input_scale * weight_scale)).astype(np.int32)

    conv_i32 = conv3x3_i32(focus_q, weight_q, bias_q)
    requant_i8 = np.clip(rounded_shift(conv_i32, args.requant_shift), -128, 127).astype(np.int8)
    output_scale = float(input_scale * np.mean(weight_scale) * (2 ** args.requant_shift))
    silu_i8 = silu(requant_i8, output_scale)

    data_dir.mkdir(parents=True, exist_ok=True)
    golden_dir.mkdir(parents=True, exist_ok=True)
    focus_q.tofile(data_dir / "focus_out_int8.bin")
    weight_q.tofile(data_dir / "stem_weight_int8.bin")
    bias_q.tofile(data_dir / "stem_bias_int32.bin")
    conv_i32.tofile(golden_dir / "stem_conv_out_int32_ref.bin")
    requant_i8.tofile(golden_dir / "stem_requant_out_int8_ref.bin")
    silu_i8.tofile(golden_dir / "stem_silu_out_int8_ref.bin")
    np.savetxt(data_dir / "input_scale.txt", np.array([input_scale], dtype=np.float32))
    np.savetxt(data_dir / "weight_scale_per_channel.txt", weight_scale)
    np.savetxt(data_dir / "output_scale.txt", np.array([output_scale], dtype=np.float32))
    meta = {
        "name": "yolox_s_stem",
        "input_shape": [1, 12, args.height, args.width],
        "weight_shape": [32, 12, 3, 3],
        "bias_shape": [32],
        "output_shape": [1, 32, args.height, args.width],
        "layout": "NCHW",
        "input_dtype": "int8",
        "weight_dtype": "int8",
        "bias_dtype": "int32",
        "output_dtype": "int8",
        "stride": 1,
        "padding": 1,
        "kernel": [3, 3],
        "activation": "silu",
        "requant_shift": args.requant_shift,
    }
    (data_dir / "tensor_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote int8 stem data for shape [1,12,{args.height},{args.width}], requant_shift={args.requant_shift}")


if __name__ == "__main__":
    main()