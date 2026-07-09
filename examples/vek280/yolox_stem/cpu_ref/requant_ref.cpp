#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
template <typename T>
std::vector<T> read_bin(const std::string& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("failed to open " + path);
    const auto bytes = input.tellg();
    input.seekg(0);
    std::vector<T> data(static_cast<std::size_t>(bytes) / sizeof(T));
    input.read(reinterpret_cast<char*>(data.data()), bytes);
    return data;
}

void write_bin(const std::string& path, const std::vector<int8_t>& data) {
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("failed to open " + path);
    output.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

int rounded_shift(int32_t value, int shift) {
    if (shift <= 0) return value;
    const int32_t offset = 1 << (shift - 1);
    if (value >= 0) return (value + offset) >> shift;
    return -(((-value) + offset) >> shift);
}
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: " << argv[0] << " <shift> <input_i32> <output_i8>\n";
        return 1;
    }
    const int shift = std::stoi(argv[1]);
    auto input = read_bin<int32_t>(argv[2]);
    std::vector<int8_t> output(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        const int value = std::clamp(rounded_shift(input[i], shift), -128, 127);
        output[i] = static_cast<int8_t>(value);
    }
    write_bin(argv[3], output);
    return 0;
}