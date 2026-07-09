#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int kCin = 12;
constexpr int kCout = 32;
constexpr int kKernel = 3;
constexpr int kPad = 1;

template <typename T>
std::vector<T> read_bin(const std::string& path, std::size_t count) {
    std::vector<T> data(count);
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("failed to open " + path);
    input.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (input.gcount() != static_cast<std::streamsize>(count * sizeof(T))) throw std::runtime_error("short read " + path);
    return data;
}

template <typename T>
void write_bin(const std::string& path, const std::vector<T>& data) {
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("failed to open " + path);
    output.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(T)));
}

int input_index(int c, int y, int x, int h, int w) { return (c * h + y) * w + x; }
int weight_index(int oc, int ic, int ky, int kx) { return ((oc * kCin + ic) * kKernel + ky) * kKernel + kx; }
int output_index(int oc, int y, int x, int h, int w) { return (oc * h + y) * w + x; }
}

int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "usage: " << argv[0] << " <H> <W> <input_i8> <weight_i8> <bias_i32> <out_i32>\n";
        return 1;
    }
    const int h = std::stoi(argv[1]);
    const int w = std::stoi(argv[2]);
    auto input = read_bin<int8_t>(argv[3], kCin * h * w);
    auto weight = read_bin<int8_t>(argv[4], kCout * kCin * kKernel * kKernel);
    auto bias = read_bin<int32_t>(argv[5], kCout);
    std::vector<int32_t> output(kCout * h * w, 0);

    for (int oc = 0; oc < kCout; ++oc) {
        for (int oy = 0; oy < h; ++oy) {
            for (int ox = 0; ox < w; ++ox) {
                int32_t acc = bias[oc];
                for (int ic = 0; ic < kCin; ++ic) {
                    for (int ky = 0; ky < kKernel; ++ky) {
                        const int iy = oy + ky - kPad;
                        if (iy < 0 || iy >= h) continue;
                        for (int kx = 0; kx < kKernel; ++kx) {
                            const int ix = ox + kx - kPad;
                            if (ix < 0 || ix >= w) continue;
                            acc += static_cast<int32_t>(input[input_index(ic, iy, ix, h, w)]) *
                                   static_cast<int32_t>(weight[weight_index(oc, ic, ky, kx)]);
                        }
                    }
                }
                output[output_index(oc, oy, ox, h, w)] = acc;
            }
        }
    }
    write_bin(argv[6], output);
    return 0;
}