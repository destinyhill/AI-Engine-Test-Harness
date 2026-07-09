# YOLOX-S Stem Bring-Up on VEK280

This example brings up the YOLOX-S stem on top of AI-Engine-Test-Harness. It is a correctness-first implementation for board validation, not a performance implementation.

Pipeline:

```text
focus_out_int8 [1,12,H,W]
  -> Conv3x3_s1_int8, fixed Cin=12, Cout=32, pad=1
  -> int32 bias add
  -> int32 to int8 requantize
  -> SiLU int8 LUT
  -> stem_silu_out_int8 [1,32,H,W]
```

Identity-copy mode is also available:

```text
focus_out_int8 [1,12,H,W] -> identity_copy_int8 -> output [1,12,H,W]
```

## Implementations

Three implementation styles are selectable with `AIE_IMPL`:

- `tiling`: default. The host splits a full tensor into small AIE windows and stitches the results back together.
- `stream`: stream identity-copy path. This is an entry point for future line-buffer convolution work; stem stream mode is intentionally rejected.
- `window`: legacy whole-tensor window path. This is only practical for small tensors.

For tiling, runtime `H/W` is the full tensor shape. `STEM_TILE_H/STEM_TILE_W` is the compile-time AIE tile size. Default tile size is `16x16`.

## Rule Of Use

Data shape and run shape must match. In `window` and `stream` mode, compile shape must also match runtime shape. In default `tiling` mode, compile tile shape may be smaller than runtime shape. For example, `identity 128 128` with `16x16` tiles uses:

```sh
python3 scripts/dump_stem_golden.py --synthetic --height 128 --width 128
python3 scripts/quantize_stem.py --height 128 --width 128 --requant-shift 8
make all AIE_IMPL=tiling AIE_MODE=identity STEM_TILE_H=16 STEM_TILE_W=16
cd pkg.hw.*.xpfm
./run_script.sh identity 128 128
```

The run mode must also match the compiled graph mode:

- Compile with `AIE_MODE=identity` before running `./run_script.sh identity H W`.
- Compile with `AIE_MODE=stem` before running `./run_script.sh stem H W`.

Running an identity host command against a stem xclbin, or using mismatched full-shape data, can stall until the server watchdog disconnects.

## Generate Data

Synthetic smoke data:

```sh
python3 scripts/dump_stem_golden.py --synthetic --height 8 --width 8
python3 scripts/quantize_stem.py --height 8 --width 8 --requant-shift 8
python3 scripts/generate_silu_lut.py --scale-file data/output_scale.txt --out data/silu_lut_int8.bin
```

This creates the hardware-run binaries:

```text
data/focus_out_int8.bin
data/stem_weight_int8.bin
data/stem_bias_int32.bin
data/silu_lut_int8.bin
golden/stem_silu_out_int8_ref.bin
```

Real YOLOX-S checkpoint data:

```sh
python3 scripts/dump_stem_golden.py --checkpoint yolox_s.pth --height 320 --width 320
python3 scripts/quantize_stem.py --height 320 --width 320 --requant-shift 8
python3 scripts/generate_silu_lut.py --scale-file data/output_scale.txt --out data/silu_lut_int8.bin
```

The checkpoint extractor finds a `[*,12,3,3]` stem conv weight, preferring keys containing `stem`. Use `--weight-key` if the checkpoint uses different names. BatchNorm is folded into the conv before quantization.

## Build

Identity-copy build:

```sh
make cleanall
make all AIE_IMPL=tiling AIE_MODE=identity STEM_TILE_H=16 STEM_TILE_W=16
```

Stem build:

```sh
make cleanall
make all AIE_IMPL=tiling AIE_MODE=stem STEM_TILE_H=16 STEM_TILE_W=16 REQUANT_SHIFT=8
```

The Makefile generates `aie/stem_config.h` before AIE compilation. Check it when debugging mode/shape mismatches:

```sh
cat aie/stem_config.h
```

For identity mode it should contain `YOLOX_STEM_IDENTITY`; for stem mode it should not.

For tiling mode it should contain `YOLOX_STEM_IMPL_TILING`, `STEM_TILE_H`, and `STEM_TILE_W`.

Stream identity-copy build:

```sh
make cleanall
make all AIE_IMPL=stream AIE_MODE=identity STEM_H=128 STEM_W=128
```

In stream mode, runtime shape must match `STEM_H/STEM_W`:

```sh
cd pkg.hw.*.xpfm
./run_script.sh identity 128 128
```

## Package

`make all` already builds and copies the runnable files into `pkg.hw.*.xpfm/`.

Run `make package` only when the build already exists and you want to recopy `run_script.sh`, `data/`, `golden/`, or `output/` into the package directory:

```sh
make package
```

`make package` is intentionally copy-only. It should not run `g++` or `v++`.

## Run With Remote Server

Start the test-harness server on the VEK280 side first. On the client side:

```sh
cd pkg.hw.*.xpfm
export SERVER_IP_PORT=192.168.2.57:8080
./run_script.sh stem 8 8
```

Identity run:

```sh
cd pkg.hw.*.xpfm
export SERVER_IP_PORT=192.168.2.57:8080
./run_script.sh identity 8 8
```

If `SERVER_IP_PORT` is not set, `run_script.sh` defaults to `127.0.0.1:8080`.

## Outputs

Successful identity run prints:

```text
identity_copy bit-exact
INFO: TEST PASSED, RC=0
```

Successful stem run writes:

```text
output/stem_silu_out_int8.bin
golden/compare_report.txt
```

Expected smoke-test result:

```text
mismatches=0 max_abs_error=0 mean_abs_error=0 cosine=1
INFO: TEST PASSED, RC=0
```

## Standalone AIE Simulation

The hardware test-harness path streams `.bin` buffers over server channels. The `data/*.txt` files are only for standalone AIE simulation (`x86simulator` / `aiesimulator`).

Generate PLIO text files after quantization:

```sh
python3 scripts/bin_to_plio_txt.py --data-dir data
python3 scripts/bin_to_plio_txt.py --data-dir data --identity
```

Each 128-bit PLIO line holds 16 int8 values or 4 int32 values.

## Troubleshooting

- `failed to open data/focus_out_int8.bin`: generate data and rerun `make package`.
- `unexpected byte count in data/focus_out_int8.bin`: data shape does not match runtime `H/W`; regenerate data for that shape and package again.
- `Failed to receive data` after about 60 seconds: mode/shape mismatch is likely. Rebuild with matching `AIE_MODE`, `STEM_H`, and `STEM_W`, then restart the server if the previous session timed out.
- `make package` compiles: the Makefile is stale. `package` should not depend on `$(RUN_DEPS)`.

## Known Limits

- Tiling stem is scalar and correctness-oriented. It repeats weight/bias/LUT streams once per tile.
- Stream mode currently supports identity-copy only.
- 8x8 identity and stem have been validated on the remote VEK280 server path.
- Whole-window mode is limited by AIE ping-pong window memory. Use tiling for larger tensors.
- Requantization is a fixed right shift in this bring-up version; replace it with per-channel multiplier/shift for production accuracy.
