#include "tensor_meta.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace yolox_stem {

void ensure_copy_bit_exact(const std::vector<int8_t>& input, const std::vector<int8_t>& output) {
    if (input.size() != output.size()) {
        throw std::runtime_error("identity_copy size mismatch");
    }
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (input[i] != output[i]) {
            throw std::runtime_error("identity_copy mismatch at index " + std::to_string(i));
        }
    }
}

CompareReport compare_i8(const std::vector<int8_t>& actual, const std::vector<int8_t>& expected, std::size_t max_print) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error("compare size mismatch");
    }

    CompareReport report;
    double abs_sum = 0.0;
    double dot = 0.0;
    double actual_norm = 0.0;
    double expected_norm = 0.0;

    for (std::size_t i = 0; i < actual.size(); ++i) {
        const int a = static_cast<int>(actual[i]);
        const int e = static_cast<int>(expected[i]);
        const int abs_error = std::abs(a - e);
        if (abs_error != 0) {
            ++report.mismatches;
            if (report.mismatches <= max_print) {
                std::cout << "mismatch[" << i << "] actual=" << a << " expected=" << e << "\n";
            }
        }
        report.max_abs_error = std::max(report.max_abs_error, abs_error);
        abs_sum += abs_error;
        dot += static_cast<double>(a) * static_cast<double>(e);
        actual_norm += static_cast<double>(a) * static_cast<double>(a);
        expected_norm += static_cast<double>(e) * static_cast<double>(e);
    }

    report.mean_abs_error = abs_sum / static_cast<double>(actual.size());
    if (actual_norm > 0.0 && expected_norm > 0.0) {
        report.cosine_similarity = dot / (std::sqrt(actual_norm) * std::sqrt(expected_norm));
    }
    return report;
}

void write_compare_report(const std::string& path,
                          const TensorShape& shape,
                          const std::vector<int8_t>& actual,
                          const std::vector<int8_t>& expected,
                          const CompareReport& report) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("failed to open " + path);
    }
    const auto actual_minmax = std::minmax_element(actual.begin(), actual.end());
    const auto expected_minmax = std::minmax_element(expected.begin(), expected.end());
    output << "shape: [" << shape.n << "," << shape.c << "," << shape.h << "," << shape.w << "]\n";
    output << "dtype: int8\n";
    output << "mismatches: " << report.mismatches << "\n";
    output << "max_abs_error: " << report.max_abs_error << "\n";
    output << "mean_abs_error: " << report.mean_abs_error << "\n";
    output << "cosine_similarity: " << report.cosine_similarity << "\n";
    output << "actual_min: " << static_cast<int>(*actual_minmax.first) << "\n";
    output << "actual_max: " << static_cast<int>(*actual_minmax.second) << "\n";
    output << "expected_min: " << static_cast<int>(*expected_minmax.first) << "\n";
    output << "expected_max: " << static_cast<int>(*expected_minmax.second) << "\n";
}

}