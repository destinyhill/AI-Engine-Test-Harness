#include "conv3x3_s1_int8.h"

#include <algorithm>
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>

using namespace adf;

namespace {
inline int input_index(int c, int y, int x) {
    return (c * STEM_H + y) * STEM_W + x;
}

inline int weight_index(int oc, int ic, int ky, int kx) {
    return ((oc * STEM_CIN + ic) * STEM_KERNEL + ky) * STEM_KERNEL + kx;
}

inline int output_index(int oc, int y, int x) {
    return (oc * STEM_H + y) * STEM_W + x;
}

inline int tile_index(int c, int y, int x) {
    return (c * STEM_TILE_H + y) * STEM_TILE_W + x;
}

inline int tile_halo_index(int c, int y, int x) {
    return (c * STEM_TILE_HALO_H + y) * STEM_TILE_HALO_W + x;
}

inline int tile_output_index(int oc, int y, int x) {
    return (oc * STEM_TILE_H + y) * STEM_TILE_W + x;
}

inline int8_t saturate_int8(int value) {
    if (value > 127) {
        return 127;
    }
    if (value < -128) {
        return -128;
    }
    return static_cast<int8_t>(value);
}

inline int rounded_shift(int32_t value) {
#if STEM_REQUANT_SHIFT <= 0
    return value;
#else
    const int32_t offset = 1 << (STEM_REQUANT_SHIFT - 1);
    if (value >= 0) {
        return (value + offset) >> STEM_REQUANT_SHIFT;
    }
    return -(((-value) + offset) >> STEM_REQUANT_SHIFT);
#endif
}
}

void identity_copy_int8(input_buffer<int8_t>& in, output_buffer<int8_t>& out) {
    auto in_iter = aie::begin(in);
    auto out_iter = aie::begin(out);
    for (int i = 0; i < STEM_INPUT_ELEMENTS; ++i) {
        *out_iter++ = *in_iter++;
    }
}

void identity_copy_tile_int8(input_buffer<int8_t>& in, output_buffer<int8_t>& out) {
    auto in_iter = aie::begin(in);
    auto out_iter = aie::begin(out);
    for (int i = 0; i < STEM_TILE_INPUT_ELEMENTS; ++i) {
        *out_iter++ = *in_iter++;
    }
}

#if defined(YOLOX_STEM_IMPL_STREAM)
void identity_copy_stream_int8(input_stream<int8_t>* in, output_stream<int8_t>* out) {
    for (int i = 0; i < STEM_INPUT_ELEMENTS; ++i) {
        writeincr(out, readincr(in));
    }
}
#endif

void conv3x3_s1_int8(input_buffer<int8_t>& input,
                     input_buffer<int8_t>& weight,
                     input_buffer<int32_t>& bias,
                     input_buffer<int8_t>& silu_lut,
                     output_buffer<int8_t>& output) {
    auto input_iter = aie::begin(input);
    auto weight_iter = aie::begin(weight);
    auto bias_iter = aie::begin(bias);
    auto lut_iter = aie::begin(silu_lut);
    auto output_iter = aie::begin(output);

    const int8_t* input_ptr = &(*input_iter);
    const int8_t* weight_ptr = &(*weight_iter);
    const int32_t* bias_ptr = &(*bias_iter);
    const int8_t* lut_ptr = &(*lut_iter);
    int8_t* output_ptr = &(*output_iter);

    for (int oc = 0; oc < STEM_COUT; ++oc) {
        for (int oy = 0; oy < STEM_H; ++oy) {
            for (int ox = 0; ox < STEM_W; ++ox) {
                int32_t acc = bias_ptr[oc];
                for (int ic = 0; ic < STEM_CIN; ++ic) {
                    for (int ky = 0; ky < STEM_KERNEL; ++ky) {
                        const int iy = oy + ky - STEM_PAD;
                        if (iy < 0 || iy >= STEM_H) {
                            continue;
                        }
                        for (int kx = 0; kx < STEM_KERNEL; ++kx) {
                            const int ix = ox + kx - STEM_PAD;
                            if (ix < 0 || ix >= STEM_W) {
                                continue;
                            }
                            acc += static_cast<int32_t>(input_ptr[input_index(ic, iy, ix)]) *
                                   static_cast<int32_t>(weight_ptr[weight_index(oc, ic, ky, kx)]);
                        }
                    }
                }
                const int requant = rounded_shift(acc);
                const int8_t requant_i8 = saturate_int8(requant);
                output_ptr[output_index(oc, oy, ox)] = lut_ptr[static_cast<int>(requant_i8) + 128];
            }
        }
    }
}

void conv3x3_s1_tile_int8(input_buffer<int8_t>& input,
                          input_buffer<int8_t>& weight,
                          input_buffer<int32_t>& bias,
                          input_buffer<int8_t>& silu_lut,
                          output_buffer<int8_t>& output) {
    auto input_iter = aie::begin(input);
    auto weight_iter = aie::begin(weight);
    auto bias_iter = aie::begin(bias);
    auto lut_iter = aie::begin(silu_lut);
    auto output_iter = aie::begin(output);

    const int8_t* input_ptr = &(*input_iter);
    const int8_t* weight_ptr = &(*weight_iter);
    const int32_t* bias_ptr = &(*bias_iter);
    const int8_t* lut_ptr = &(*lut_iter);
    int8_t* output_ptr = &(*output_iter);

    for (int oc = 0; oc < STEM_COUT; ++oc) {
        for (int oy = 0; oy < STEM_TILE_H; ++oy) {
            for (int ox = 0; ox < STEM_TILE_W; ++ox) {
                int32_t acc = bias_ptr[oc];
                for (int ic = 0; ic < STEM_CIN; ++ic) {
                    for (int ky = 0; ky < STEM_KERNEL; ++ky) {
                        for (int kx = 0; kx < STEM_KERNEL; ++kx) {
                            acc += static_cast<int32_t>(input_ptr[tile_halo_index(ic, oy + ky, ox + kx)]) *
                                   static_cast<int32_t>(weight_ptr[weight_index(oc, ic, ky, kx)]);
                        }
                    }
                }
                const int requant = rounded_shift(acc);
                const int8_t requant_i8 = saturate_int8(requant);
                output_ptr[tile_output_index(oc, oy, ox)] = lut_ptr[static_cast<int>(requant_i8) + 128];
            }
        }
    }
}
