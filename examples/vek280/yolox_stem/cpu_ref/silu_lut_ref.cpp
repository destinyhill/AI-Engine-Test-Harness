#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::vector<int8_t> read_i8(const std::string& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("failed to open " + path);
    const auto bytes = input.tellg();
    input.seekg(0);
    std::vector<int8_t> data(static_cast<std::size_t>(bytes));
    input.read(reinterpret_cast<char*>(data.data()), bytes);
    return data;
}

void write_i8(const std::string& path, const std::vector<int8_t>& data) {
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("failed to open " + path);
    output.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: " << argv[0] << " <input_i8> <lut_i8_256> <output_i8>\n";
        return 1;
    }
    auto input = read_i8(argv[1]);
    auto lut = read_i8(argv[2]);
    if (lut.size() != 256) throw std::runtime_error("LUT must contain 256 entries");
    std::vector<int8_t> output(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        output[i] = lut[static_cast<uint8_t>(input[i])];
    }
    write_i8(argv[3], output);
    return 0;
}