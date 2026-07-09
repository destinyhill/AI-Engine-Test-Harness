#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np


def HWC_to_CHW(image: np.ndarray) -> np.ndarray:
    return np.transpose(image, (2, 0, 1)).copy()


def NCHW_copy(tensor: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(tensor)


def Focus_slice_copy(tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        tensor[:, :, 0::2, 0::2].copy(),
        tensor[:, :, 1::2, 0::2].copy(),
        tensor[:, :, 0::2, 1::2].copy(),
        tensor[:, :, 1::2, 1::2].copy(),
    )


def Focus_channel_concat(slices: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    return np.concatenate(slices, axis=1)


def weight_reorder(weight: np.ndarray, layout: str = "OIHW") -> np.ndarray:
    if layout == "OIHW":
        return np.ascontiguousarray(weight)
    if layout == "OHWI":
        return np.ascontiguousarray(np.transpose(weight, (0, 2, 3, 1)))
    raise ValueError(f"unsupported layout: {layout}")


def zero_padding_copy(tensor: np.ndarray, pad: int = 1) -> np.ndarray:
    return np.pad(tensor, ((0, 0), (0, 0), (pad, pad), (pad, pad))).copy()


def halo_copy_for_3x3(tensor: np.ndarray, y: int, x: int) -> np.ndarray:
    padded = zero_padding_copy(tensor, 1)
    return padded[:, :, y : y + 3, x : x + 3].copy()


def output_layout_copy(tensor: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(tensor)


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOX stem layout/copy helper smoke test")
    parser.add_argument("--height", type=int, default=8)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("data/focus_layout_smoke_int8.bin"))
    args = parser.parse_args()

    image = np.arange(1 * 3 * args.height * 2 * args.width * 2, dtype=np.int8).reshape(1, 3, args.height * 2, args.width * 2)
    focus = Focus_channel_concat(Focus_slice_copy(image))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output_layout_copy(focus).tofile(args.out)
    print(f"wrote {args.out} with shape {focus.shape}")


if __name__ == "__main__":
    main()