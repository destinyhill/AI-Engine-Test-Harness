#include "tensor_meta.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "test_harness_mgr_base.hpp"
#include "test_harness_mgr_client.hpp"
#include "test_harness_sockets.hpp"

using namespace test_harness;

namespace {
std::size_t input_count(int height, int width) {
    return static_cast<std::size_t>(yolox_stem::kCin) * height * width;
}

std::size_t output_count(int height, int width) {
    return static_cast<std::size_t>(yolox_stem::kCout) * height * width;
}

std::size_t ceil_div(int value, int divisor) {
    return static_cast<std::size_t>((value + divisor - 1) / divisor);
}

std::size_t num_tiles(int height, int width) {
    return ceil_div(height, yolox_stem::kTileH) * ceil_div(width, yolox_stem::kTileW);
}

std::size_t nchw_index(int c, int y, int x, int height, int width) {
    return (static_cast<std::size_t>(c) * height + y) * width + x;
}

std::vector<int8_t> pack_identity_tiles(const std::vector<int8_t>& input, int height, int width) {
    const std::size_t tiles_y = ceil_div(height, yolox_stem::kTileH);
    const std::size_t tiles_x = ceil_div(width, yolox_stem::kTileW);
    const std::size_t tile_elements = static_cast<std::size_t>(yolox_stem::kCin) * yolox_stem::kTileH * yolox_stem::kTileW;
    std::vector<int8_t> packed(tiles_y * tiles_x * tile_elements, 0);

    for (std::size_t ty = 0; ty < tiles_y; ++ty) {
        for (std::size_t tx = 0; tx < tiles_x; ++tx) {
            const std::size_t tile_id = ty * tiles_x + tx;
            const int base_y = static_cast<int>(ty) * yolox_stem::kTileH;
            const int base_x = static_cast<int>(tx) * yolox_stem::kTileW;
            for (int c = 0; c < yolox_stem::kCin; ++c) {
                for (int y = 0; y < yolox_stem::kTileH; ++y) {
                    const int gy = base_y + y;
                    if (gy >= height) {
                        continue;
                    }
                    for (int x = 0; x < yolox_stem::kTileW; ++x) {
                        const int gx = base_x + x;
                        if (gx >= width) {
                            continue;
                        }
                        const std::size_t dst = tile_id * tile_elements +
                                                (static_cast<std::size_t>(c) * yolox_stem::kTileH + y) * yolox_stem::kTileW + x;
                        packed[dst] = input[nchw_index(c, gy, gx, height, width)];
                    }
                }
            }
        }
    }
    return packed;
}

std::vector<int8_t> pack_stem_tiles_with_halo(const std::vector<int8_t>& input, int height, int width) {
    const std::size_t tiles_y = ceil_div(height, yolox_stem::kTileH);
    const std::size_t tiles_x = ceil_div(width, yolox_stem::kTileW);
    const int halo_h = yolox_stem::kTileH + 2;
    const int halo_w = yolox_stem::kTileW + 2;
    const std::size_t tile_elements = static_cast<std::size_t>(yolox_stem::kCin) * halo_h * halo_w;
    std::vector<int8_t> packed(tiles_y * tiles_x * tile_elements, 0);

    for (std::size_t ty = 0; ty < tiles_y; ++ty) {
        for (std::size_t tx = 0; tx < tiles_x; ++tx) {
            const std::size_t tile_id = ty * tiles_x + tx;
            const int base_y = static_cast<int>(ty) * yolox_stem::kTileH;
            const int base_x = static_cast<int>(tx) * yolox_stem::kTileW;
            for (int c = 0; c < yolox_stem::kCin; ++c) {
                for (int y = 0; y < halo_h; ++y) {
                    const int gy = base_y + y - 1;
                    if (gy < 0 || gy >= height) {
                        continue;
                    }
                    for (int x = 0; x < halo_w; ++x) {
                        const int gx = base_x + x - 1;
                        if (gx < 0 || gx >= width) {
                            continue;
                        }
                        const std::size_t dst = tile_id * tile_elements +
                                                (static_cast<std::size_t>(c) * halo_h + y) * halo_w + x;
                        packed[dst] = input[nchw_index(c, gy, gx, height, width)];
                    }
                }
            }
        }
    }
    return packed;
}

void unpack_identity_tiles(const std::vector<int8_t>& packed, std::vector<int8_t>& output, int height, int width) {
    const std::size_t tiles_y = ceil_div(height, yolox_stem::kTileH);
    const std::size_t tiles_x = ceil_div(width, yolox_stem::kTileW);
    const std::size_t tile_elements = static_cast<std::size_t>(yolox_stem::kCin) * yolox_stem::kTileH * yolox_stem::kTileW;

    for (std::size_t ty = 0; ty < tiles_y; ++ty) {
        for (std::size_t tx = 0; tx < tiles_x; ++tx) {
            const std::size_t tile_id = ty * tiles_x + tx;
            const int base_y = static_cast<int>(ty) * yolox_stem::kTileH;
            const int base_x = static_cast<int>(tx) * yolox_stem::kTileW;
            for (int c = 0; c < yolox_stem::kCin; ++c) {
                for (int y = 0; y < yolox_stem::kTileH && base_y + y < height; ++y) {
                    for (int x = 0; x < yolox_stem::kTileW && base_x + x < width; ++x) {
                        const std::size_t src = tile_id * tile_elements +
                                                (static_cast<std::size_t>(c) * yolox_stem::kTileH + y) * yolox_stem::kTileW + x;
                        output[nchw_index(c, base_y + y, base_x + x, height, width)] = packed[src];
                    }
                }
            }
        }
    }
}

void unpack_stem_tiles(const std::vector<int8_t>& packed, std::vector<int8_t>& output, int height, int width) {
    const std::size_t tiles_y = ceil_div(height, yolox_stem::kTileH);
    const std::size_t tiles_x = ceil_div(width, yolox_stem::kTileW);
    const std::size_t tile_elements = static_cast<std::size_t>(yolox_stem::kCout) * yolox_stem::kTileH * yolox_stem::kTileW;

    for (std::size_t ty = 0; ty < tiles_y; ++ty) {
        for (std::size_t tx = 0; tx < tiles_x; ++tx) {
            const std::size_t tile_id = ty * tiles_x + tx;
            const int base_y = static_cast<int>(ty) * yolox_stem::kTileH;
            const int base_x = static_cast<int>(tx) * yolox_stem::kTileW;
            for (int c = 0; c < yolox_stem::kCout; ++c) {
                for (int y = 0; y < yolox_stem::kTileH && base_y + y < height; ++y) {
                    for (int x = 0; x < yolox_stem::kTileW && base_x + x < width; ++x) {
                        const std::size_t src = tile_id * tile_elements +
                                                (static_cast<std::size_t>(c) * yolox_stem::kTileH + y) * yolox_stem::kTileW + x;
                        output[nchw_index(c, base_y + y, base_x + x, height, width)] = packed[src];
                    }
                }
            }
        }
    }
}

template <typename T>
std::vector<T> repeat_for_tiles(const std::vector<T>& input, std::size_t tiles) {
    std::vector<T> repeated(input.size() * tiles);
    for (std::size_t tile = 0; tile < tiles; ++tile) {
        std::copy(input.begin(), input.end(), repeated.begin() + static_cast<std::ptrdiff_t>(tile * input.size()));
    }
    return repeated;
}
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "usage: " << argv[0] << " <xclbin> <identity|stem> <height> <width> [iterations] [repetitions] [delay]\n";
        return EXIT_FAILURE;
    }

    try {
        const std::string xclbin_path(argv[1]);
        const std::string mode(argv[2]);
        const int height = std::atoi(argv[3]);
        const int width = std::atoi(argv[4]);
        const int iterations = (argc >= 6) ? std::atoi(argv[5]) : 1;
        const int repetitions = (argc >= 7) ? std::atoi(argv[6]) : 1;
        const int delay = (argc >= 8) ? std::atoi(argv[7]) : 0;

        if (mode != "identity" && mode != "stem") {
            throw std::runtime_error("mode must be 'identity' or 'stem'");
        }
        if (height <= 0 || width <= 0) {
            throw std::runtime_error("height and width must be positive");
        }

        const std::size_t in_count = input_count(height, width);
        const std::size_t out_count = (mode == "identity") ? in_count : output_count(height, width);

        auto input = yolox_stem::read_i8_file("data/focus_out_int8.bin", in_count);
        std::vector<int8_t> output(out_count, 0);
        std::vector<int8_t> input_payload = input;
        std::vector<int8_t> output_payload(out_count, 0);
        std::size_t graph_windows = 1;

        if (yolox_stem::kImplTiling) {
            graph_windows = num_tiles(height, width);
            if (mode == "identity") {
                input_payload = pack_identity_tiles(input, height, width);
                output_payload.assign(input_payload.size(), 0);
            } else {
                input_payload = pack_stem_tiles_with_halo(input, height, width);
                output_payload.assign(graph_windows * static_cast<std::size_t>(yolox_stem::kCout) *
                                          yolox_stem::kTileH * yolox_stem::kTileW,
                                      0);
            }
        } else if (yolox_stem::kImplStream) {
            if (mode != "identity") {
                throw std::runtime_error("stream implementation currently supports identity mode only");
            }
            if (height != yolox_stem::kCompiledH || width != yolox_stem::kCompiledW) {
                throw std::runtime_error("stream runtime shape must match compiled STEM_H/STEM_W");
            }
        } else if (yolox_stem::kImplWindow) {
            if (height != yolox_stem::kCompiledH || width != yolox_stem::kCompiledW) {
                throw std::runtime_error("window runtime shape must match compiled STEM_H/STEM_W");
            }
        }

        std::cout << "Using XCLBIN file: " << xclbin_path << "\n";
        std::cout << "Mode: " << mode << ", shape HxW=" << height << "x" << width << "\n";
        if (yolox_stem::kImplTiling) {
            std::cout << "Implementation: tiling, tile HxW=" << yolox_stem::kTileH << "x" << yolox_stem::kTileW
                      << ", tiles=" << graph_windows << "\n";
        } else if (yolox_stem::kImplStream) {
            std::cout << "Implementation: stream\n";
        } else {
            std::cout << "Implementation: window\n";
        }

        test_harness_mgr_client mgr(xclbin_path, {"gr"}, "vek280");

        std::vector<test_harness_args> args;
        args.push_back({channel_index(PLIO_01_TO_AIE), input_payload.size(), static_cast<std::size_t>(repetitions), static_cast<uint64_t>(delay), reinterpret_cast<char*>(input_payload.data())});

        std::vector<int8_t> weight;
        std::vector<int32_t> bias;
        std::vector<int8_t> lut;

        if (mode == "stem") {
            weight = yolox_stem::read_i8_file("data/stem_weight_int8.bin", yolox_stem::kCout * yolox_stem::kCin * yolox_stem::kKernel * yolox_stem::kKernel);
            bias = yolox_stem::read_i32_file("data/stem_bias_int32.bin", yolox_stem::kCout);
            lut = yolox_stem::read_i8_file("data/silu_lut_int8.bin", yolox_stem::kSiluLutEntries);
            if (yolox_stem::kImplTiling) {
                weight = repeat_for_tiles(weight, graph_windows);
                bias = repeat_for_tiles(bias, graph_windows);
                lut = repeat_for_tiles(lut, graph_windows);
            }
            args.push_back({channel_index(PLIO_02_TO_AIE), weight.size(), static_cast<std::size_t>(repetitions), static_cast<uint64_t>(delay), reinterpret_cast<char*>(weight.data())});
            args.push_back({channel_index(PLIO_03_TO_AIE), bias.size() * sizeof(int32_t), static_cast<std::size_t>(repetitions), static_cast<uint64_t>(delay), reinterpret_cast<char*>(bias.data())});
            args.push_back({channel_index(PLIO_04_TO_AIE), lut.size(), static_cast<std::size_t>(repetitions), static_cast<uint64_t>(delay), reinterpret_cast<char*>(lut.data())});
        }

        args.push_back({channel_index(PLIO_01_FROM_AIE), output_payload.size(), static_cast<std::size_t>(repetitions), static_cast<uint64_t>(delay), reinterpret_cast<char*>(output_payload.data())});

        mgr.runAIEGraph(0, static_cast<unsigned int>(graph_windows) * iterations * repetitions);
        mgr.runTestHarness(FUNC_MODE, args);
        mgr.waitForRes(0);
        mgr.printPerf();

        if (yolox_stem::kImplTiling) {
            if (mode == "identity") {
                unpack_identity_tiles(output_payload, output, height, width);
            } else {
                unpack_stem_tiles(output_payload, output, height, width);
            }
        } else {
            output = output_payload;
        }

        if (mode == "identity") {
            yolox_stem::ensure_copy_bit_exact(input, output);
            std::cout << "identity_copy bit-exact\n";
        } else {
            yolox_stem::write_i8_file("output/stem_silu_out_int8.bin", output);
            auto expected = yolox_stem::read_i8_file("golden/stem_silu_out_int8_ref.bin", output.size());
            auto report = yolox_stem::compare_i8(output, expected, 20);
            yolox_stem::write_compare_report("golden/compare_report.txt", {1, yolox_stem::kCout, height, width}, output, expected, report);
            std::cout << "mismatches=" << report.mismatches << " max_abs_error=" << report.max_abs_error
                      << " mean_abs_error=" << report.mean_abs_error << " cosine=" << report.cosine_similarity << "\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << "\n";
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
