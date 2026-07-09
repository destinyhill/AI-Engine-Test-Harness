#include "tensor_meta.h"

#include <fstream>
#include <stdexcept>

namespace yolox_stem {

namespace {
template <typename T>
std::vector<T> read_file(const std::string& path, std::size_t expected_count) {
    std::vector<T> data(expected_count);
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open " + path);
    }
    input.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(T)));
    if (input.gcount() != static_cast<std::streamsize>(data.size() * sizeof(T))) {
        throw std::runtime_error("unexpected byte count in " + path);
    }
    if (input.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error("unexpected byte count in " + path);
    }
    return data;
}
}

std::vector<int8_t> read_i8_file(const std::string& path, std::size_t expected_count) {
    return read_file<int8_t>(path, expected_count);
}

std::vector<int32_t> read_i32_file(const std::string& path, std::size_t expected_count) {
    return read_file<int32_t>(path, expected_count);
}

void write_i8_file(const std::string& path, const std::vector<int8_t>& data) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("failed to open " + path);
    }
    output.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

}
