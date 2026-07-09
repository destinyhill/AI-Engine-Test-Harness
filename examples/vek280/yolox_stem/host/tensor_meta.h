#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if __has_include("stem_config.h")
#include "stem_config.h"
#endif

#if !defined(YOLOX_STEM_IMPL_TILING) && !defined(YOLOX_STEM_IMPL_STREAM) && !defined(YOLOX_STEM_IMPL_WINDOW)
#define YOLOX_STEM_IMPL_TILING 1
#endif

#ifndef STEM_H
#define STEM_H 8
#endif

#ifndef STEM_W
#define STEM_W 8
#endif

#ifndef STEM_TILE_H
#define STEM_TILE_H 16
#endif

#ifndef STEM_TILE_W
#define STEM_TILE_W 16
#endif

namespace yolox_stem {

struct TensorShape {
    int n;
    int c;
    int h;
    int w;
};

struct CompareReport {
    std::size_t mismatches = 0;
    int max_abs_error = 0;
    double mean_abs_error = 0.0;
    double cosine_similarity = 0.0;
};

constexpr int kCin = 12;
constexpr int kCout = 32;
constexpr int kKernel = 3;
constexpr int kSiluLutEntries = 256;
constexpr int kCompiledH = STEM_H;
constexpr int kCompiledW = STEM_W;
constexpr int kTileH = STEM_TILE_H;
constexpr int kTileW = STEM_TILE_W;

#if defined(YOLOX_STEM_IMPL_STREAM)
constexpr bool kImplStream = true;
#else
constexpr bool kImplStream = false;
#endif

#if defined(YOLOX_STEM_IMPL_WINDOW)
constexpr bool kImplWindow = true;
#else
constexpr bool kImplWindow = false;
#endif

#if defined(YOLOX_STEM_IMPL_TILING)
constexpr bool kImplTiling = true;
#else
constexpr bool kImplTiling = false;
#endif

std::vector<int8_t> read_i8_file(const std::string& path, std::size_t expected_count);
std::vector<int32_t> read_i32_file(const std::string& path, std::size_t expected_count);
void write_i8_file(const std::string& path, const std::vector<int8_t>& data);
void ensure_copy_bit_exact(const std::vector<int8_t>& input, const std::vector<int8_t>& output);
CompareReport compare_i8(const std::vector<int8_t>& actual, const std::vector<int8_t>& expected, std::size_t max_print);
void write_compare_report(const std::string& path,
                          const TensorShape& shape,
                          const std::vector<int8_t>& actual,
                          const std::vector<int8_t>& expected,
                          const CompareReport& report);

}
