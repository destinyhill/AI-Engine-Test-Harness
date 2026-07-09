#!/usr/bin/env python3
"""Dump YOLOX-S stem golden data.

Two sources are supported:

* ``--synthetic`` : deterministic random weights/input for board bring-up.
* ``--checkpoint yolox_s.pth`` : extract the real stem (``Focus`` + first
  Conv-BN-SiLU) from a YOLOX-S checkpoint, fold BatchNorm into the conv, and
  dump fused fp32 weights/bias plus golden activations. ``quantize_stem.py``
  then picks up ``data/stem_weight_fused_fp32.bin`` /
  ``data/stem_bias_fused_fp32.bin`` automatically.
"""
import argparse
from pathlib import Path

import numpy as np


CIN = 12
COUT = 32


def focus_numpy(image: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            image[:, :, 0::2, 0::2],
            image[:, :, 1::2, 0::2],
            image[:, :, 0::2, 1::2],
            image[:, :, 1::2, 1::2],
        ],
        axis=1,
    )


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def conv3x3_numpy(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    n, cin, height, width = x.shape
    assert n == 1 and cin == CIN
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    out = np.zeros((1, COUT, height, width), dtype=np.float32)
    for oc in range(COUT):
        acc = np.full((height, width), bias[oc], dtype=np.float32)
        for ic in range(CIN):
            for ky in range(3):
                for kx in range(3):
                    acc += padded[0, ic, ky : ky + height, kx : kx + width] * weight[oc, ic, ky, kx]
        out[0, oc] = acc
    return out


def save(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array.astype(array.dtype).tofile(path)


def load_state_dict(checkpoint: Path) -> dict:
    try:
        import torch
    except ImportError as error:  # pragma: no cover - depends on environment
        raise SystemExit("checkpoint extraction requires PyTorch (pip install torch)") from error

    blob = torch.load(str(checkpoint), map_location="cpu")
    if isinstance(blob, dict) and isinstance(blob.get("model"), dict):
        state = blob["model"]
    elif isinstance(blob, dict) and isinstance(blob.get("state_dict"), dict):
        state = blob["state_dict"]
    else:
        state = blob
    return {key: value.detach().cpu().numpy() for key, value in state.items()}


def find_stem_conv_key(state: dict, override) -> str:
    if override:
        if override not in state:
            raise SystemExit(f"weight key '{override}' not found in checkpoint")
        return override
    candidates = [
        key
        for key, value in state.items()
        if key.endswith("conv.weight")
        and value.ndim == 4
        and value.shape[1] == CIN
        and value.shape[2] == 3
        and value.shape[3] == 3
    ]
    if not candidates:
        raise SystemExit("could not locate a [*,12,3,3] stem conv weight; pass --weight-key explicitly")
    stem_first = [key for key in candidates if "stem" in key]
    return sorted(stem_first or candidates)[0]


def extract_fused_stem(state: dict, weight_key: str, eps: float):
    base = weight_key[: -len("conv.weight")]  # e.g. '...stem.conv.'
    weight = state[weight_key].astype(np.float32)
    if weight.shape[0] != COUT:
        raise SystemExit(f"expected {COUT} output channels, got {weight.shape[0]} for key '{weight_key}'")

    bias = state.get(base + "conv.bias")
    bias = np.zeros((COUT,), dtype=np.float32) if bias is None else bias.astype(np.float32)

    gamma = state.get(base + "bn.weight")
    if gamma is None:
        raise SystemExit(f"no BatchNorm found next to '{weight_key}'; pass --weight-key for a fused conv")
    beta = state[base + "bn.bias"].astype(np.float32)
    mean = state[base + "bn.running_mean"].astype(np.float32)
    var = state[base + "bn.running_var"].astype(np.float32)

    scale = gamma.astype(np.float32) / np.sqrt(var + eps)
    fused_weight = weight * scale.reshape(COUT, 1, 1, 1)
    fused_bias = beta + (bias - mean) * scale
    return fused_weight.astype(np.float32), fused_bias.astype(np.float32)


def load_input_image(image_path, height: int, width: int, rng) -> np.ndarray:
    if image_path is None:
        return rng.normal(0.0, 0.5, size=(1, 3, height * 2, width * 2)).astype(np.float32)
    if image_path.suffix == ".npy":
        image = np.load(image_path).astype(np.float32)
    else:
        image = np.fromfile(image_path, dtype=np.float32)
    return image.reshape(1, 3, height * 2, width * 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--height", type=int, default=8, help="Focus output height")
    parser.add_argument("--width", type=int, default=8, help="Focus output width")
    parser.add_argument("--synthetic", action="store_true", help="Generate deterministic synthetic weights and input")
    parser.add_argument("--checkpoint", type=Path, help="YOLOX-S checkpoint (.pth) for real stem extraction")
    parser.add_argument("--weight-key", type=str, help="Override the stem conv weight key inside the checkpoint")
    parser.add_argument("--bn-eps", type=float, default=1e-3, help="BatchNorm eps used by YOLOX inference (init_yolo sets 1e-3)")
    parser.add_argument("--image", type=Path, help="Optional real pre-Focus input, fp32 [1,3,2H,2W] .npy or raw .bin")
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    if not args.synthetic and not args.checkpoint:
        raise SystemExit("choose a data source: --synthetic or --checkpoint <yolox_s.pth>")
    if args.synthetic and args.checkpoint:
        raise SystemExit("--synthetic and --checkpoint are mutually exclusive")

    data_dir = args.out_dir / "data"
    golden_dir = args.out_dir / "golden"
    rng = np.random.default_rng(20260708)

    if args.checkpoint:
        state = load_state_dict(args.checkpoint)
        weight_key = find_stem_conv_key(state, args.weight_key)
        weight, bias = extract_fused_stem(state, weight_key, args.bn_eps)
        image = load_input_image(args.image, args.height, args.width, rng)
        source = f"checkpoint '{args.checkpoint}' key '{weight_key}'"
    else:
        image = rng.normal(0.0, 0.5, size=(1, 3, args.height * 2, args.width * 2)).astype(np.float32)
        weight = rng.normal(0.0, 0.08, size=(COUT, CIN, 3, 3)).astype(np.float32)
        bias = rng.normal(0.0, 0.02, size=(COUT,)).astype(np.float32)
        source = "synthetic"

    focus = focus_numpy(image)
    conv = conv3x3_numpy(focus, weight, bias)
    activated = silu(conv).astype(np.float32)

    save(data_dir / "input_fp32.bin", image)
    save(golden_dir / "focus_out_fp32.bin", focus)
    save(data_dir / "stem_weight_fp32.bin", weight)
    save(data_dir / "stem_bias_fp32.bin", bias)
    # Fused names are what quantize_stem.py prefers; for checkpoint mode BN is
    # already folded, for synthetic mode fusion is a no-op passthrough.
    save(data_dir / "stem_weight_fused_fp32.bin", weight)
    save(data_dir / "stem_bias_fused_fp32.bin", bias)
    save(golden_dir / "stem_conv_out_fp32_ref.bin", conv)
    save(golden_dir / "stem_silu_out_fp32_ref.bin", activated)
    print(f"wrote golden data from {source} for focus output shape [1,12,{args.height},{args.width}]")


if __name__ == "__main__":
    main()