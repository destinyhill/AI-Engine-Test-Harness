#pragma once

#include <adf.h>
#include "kernels.h"
#include "test_harness_graph.hpp"

using namespace adf;

class yolox_stem_graph : public graph {
   private:
    kernel stem_kernel;

   public:
    input_plio pl_input;
#if !defined(YOLOX_STEM_IDENTITY)
    input_plio pl_weight;
    input_plio pl_bias;
    input_plio pl_lut;
#endif
    output_plio pl_output;

    yolox_stem_graph() {
#if defined(YOLOX_STEM_IMPL_STREAM) && !defined(YOLOX_STEM_IDENTITY)
#error "AIE_IMPL=stream currently supports identity mode only. Use AIE_IMPL=tiling for stem."
#endif

#if defined(YOLOX_STEM_IMPL_STREAM)
        stem_kernel = kernel::create(identity_copy_stream_int8);
#elif defined(YOLOX_STEM_IMPL_TILING) && defined(YOLOX_STEM_IDENTITY)
        stem_kernel = kernel::create(identity_copy_tile_int8);
#elif defined(YOLOX_STEM_IMPL_TILING)
        stem_kernel = kernel::create(conv3x3_s1_tile_int8);
#elif defined(YOLOX_STEM_IDENTITY)
        stem_kernel = kernel::create(identity_copy_int8);
#else
        stem_kernel = kernel::create(conv3x3_s1_int8);
#endif

        pl_input = input_plio::create("PLIO_01_TO_AIE", adf::plio_128_bits, "data/focus_out_int8.txt");
        pl_output = output_plio::create("PLIO_01_FROM_AIE", adf::plio_128_bits, "data/stem_silu_out_int8.txt");

#if defined(YOLOX_STEM_IMPL_STREAM)
        connect<stream>(pl_input.out[0], stem_kernel.in[0]);
        connect<stream>(stem_kernel.out[0], pl_output.in[0]);
#elif defined(YOLOX_STEM_IMPL_TILING) && defined(YOLOX_STEM_IDENTITY)
        connect<>(pl_input.out[0], stem_kernel.in[0]);
        connect<>(stem_kernel.out[0], pl_output.in[0]);
        dimensions(stem_kernel.in[0]) = {STEM_TILE_INPUT_ELEMENTS};
        dimensions(stem_kernel.out[0]) = {STEM_TILE_INPUT_ELEMENTS};
#elif defined(YOLOX_STEM_IDENTITY)
        connect<>(pl_input.out[0], stem_kernel.in[0]);
        connect<>(stem_kernel.out[0], pl_output.in[0]);
        dimensions(stem_kernel.in[0]) = {STEM_INPUT_ELEMENTS};
        dimensions(stem_kernel.out[0]) = {STEM_INPUT_ELEMENTS};
#else
        pl_weight = input_plio::create("PLIO_02_TO_AIE", adf::plio_128_bits, "data/stem_weight_int8.txt");
        pl_bias = input_plio::create("PLIO_03_TO_AIE", adf::plio_128_bits, "data/stem_bias_int32.txt");
        pl_lut = input_plio::create("PLIO_04_TO_AIE", adf::plio_128_bits, "data/silu_lut_int8.txt");

        connect<>(pl_input.out[0], stem_kernel.in[0]);
        connect<>(pl_weight.out[0], stem_kernel.in[1]);
        connect<>(pl_bias.out[0], stem_kernel.in[2]);
        connect<>(pl_lut.out[0], stem_kernel.in[3]);
        connect<>(stem_kernel.out[0], pl_output.in[0]);
#if defined(YOLOX_STEM_IMPL_TILING)
        dimensions(stem_kernel.in[0]) = {STEM_TILE_HALO_INPUT_ELEMENTS};
        dimensions(stem_kernel.in[1]) = {STEM_WEIGHT_ELEMENTS};
        dimensions(stem_kernel.in[2]) = {STEM_BIAS_ELEMENTS};
        dimensions(stem_kernel.in[3]) = {STEM_LUT_ELEMENTS};
        dimensions(stem_kernel.out[0]) = {STEM_TILE_OUTPUT_ELEMENTS};
#else
        dimensions(stem_kernel.in[0]) = {STEM_INPUT_ELEMENTS};
        dimensions(stem_kernel.in[1]) = {STEM_WEIGHT_ELEMENTS};
        dimensions(stem_kernel.in[2]) = {STEM_BIAS_ELEMENTS};
        dimensions(stem_kernel.in[3]) = {STEM_LUT_ELEMENTS};
        dimensions(stem_kernel.out[0]) = {STEM_OUTPUT_ELEMENTS};
#endif
#endif

        source(stem_kernel) = "conv3x3_s1_int8.cc";
        runtime<ratio>(stem_kernel) = 1.0;
    }
};
