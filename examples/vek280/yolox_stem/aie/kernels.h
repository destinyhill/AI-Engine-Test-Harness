#pragma once

#include <adf.h>
#include <cstdint>

#if __has_include("stem_config.h")
#include "stem_config.h"
#endif

#ifndef STEM_H
#define STEM_H 8
#endif

#ifndef STEM_W
#define STEM_W 8
#endif

#ifndef STEM_REQUANT_SHIFT
#define STEM_REQUANT_SHIFT 8
#endif

#if !defined(YOLOX_STEM_IMPL_TILING) && !defined(YOLOX_STEM_IMPL_STREAM) && !defined(YOLOX_STEM_IMPL_WINDOW)
#define YOLOX_STEM_IMPL_TILING 1
#endif

#ifndef STEM_TILE_H
#define STEM_TILE_H 16
#endif

#ifndef STEM_TILE_W
#define STEM_TILE_W 16
#endif

static constexpr int STEM_BATCH = 1;
static constexpr int STEM_CIN = 12;
static constexpr int STEM_COUT = 32;
static constexpr int STEM_KERNEL = 3;
static constexpr int STEM_PAD = 1;
static constexpr int STEM_INPUT_ELEMENTS = STEM_BATCH * STEM_CIN * STEM_H * STEM_W;
static constexpr int STEM_WEIGHT_ELEMENTS = STEM_COUT * STEM_CIN * STEM_KERNEL * STEM_KERNEL;
static constexpr int STEM_BIAS_ELEMENTS = STEM_COUT;
static constexpr int STEM_LUT_ELEMENTS = 256;
static constexpr int STEM_OUTPUT_ELEMENTS = STEM_BATCH * STEM_COUT * STEM_H * STEM_W;
static constexpr int STEM_TILE_INPUT_ELEMENTS = STEM_BATCH * STEM_CIN * STEM_TILE_H * STEM_TILE_W;
static constexpr int STEM_TILE_HALO_H = STEM_TILE_H + 2 * STEM_PAD;
static constexpr int STEM_TILE_HALO_W = STEM_TILE_W + 2 * STEM_PAD;
static constexpr int STEM_TILE_HALO_INPUT_ELEMENTS = STEM_BATCH * STEM_CIN * STEM_TILE_HALO_H * STEM_TILE_HALO_W;
static constexpr int STEM_TILE_OUTPUT_ELEMENTS = STEM_BATCH * STEM_COUT * STEM_TILE_H * STEM_TILE_W;

void identity_copy_int8(adf::input_buffer<int8_t>& in, adf::output_buffer<int8_t>& out);
void identity_copy_tile_int8(adf::input_buffer<int8_t>& in, adf::output_buffer<int8_t>& out);
#if defined(YOLOX_STEM_IMPL_STREAM)
void identity_copy_stream_int8(adf::input_stream<int8_t>* in, adf::output_stream<int8_t>* out);
#endif

void conv3x3_s1_int8(adf::input_buffer<int8_t>& input,
                     adf::input_buffer<int8_t>& weight,
                     adf::input_buffer<int32_t>& bias,
                     adf::input_buffer<int8_t>& silu_lut,
                     adf::output_buffer<int8_t>& output);

void conv3x3_s1_tile_int8(adf::input_buffer<int8_t>& input,
                          adf::input_buffer<int8_t>& weight,
                          adf::input_buffer<int32_t>& bias,
                          adf::input_buffer<int8_t>& silu_lut,
                          adf::output_buffer<int8_t>& output);
