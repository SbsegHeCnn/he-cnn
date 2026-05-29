// Utility helpers for the polynomial-CNN OpenFHE port.
//
// Two concerns:
//   * `load_csv_doubles` — comma/whitespace-separated `.bin` loader.
//     Packed weight slabs (outputs/3_he_packed/weights/*.bin) use
//     `np.savetxt`'s default `%.18e`, which round-trips float64 exactly
//     through `strtod`. The rotation-index files
//     (outputs/3_he_packed/rotations/*.txt) are one-int-per-line; the same
//     loader works (callers can `static_cast<int>` the parsed double).
//   * `read_npy_f64_1d` — minimal NumPy `.npy` v1 reader for the 1-D
//     float64 packed inputs (outputs/3_he_packed/inputs/img*.npy).
//     We parse the header just enough to confirm dtype `<f8`,
//     `fortran_order: False`, and a 1-D shape, then memcpy the trailing
//     little-endian payload. Avoids a Python conversion step.

#ifndef HE_CNN_CPP_COMMON_UTILS_H
#define HE_CNN_CPP_COMMON_UTILS_H

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace utils {

// Read a file containing whitespace- or comma-separated doubles, in any
// mix of line layouts (one-per-line, all on one line, mixed). Returns
// the values in file order. Non-numeric tokens are skipped silently —
// trailing whitespace on the final line is harmless.
inline std::vector<double> load_csv_doubles(const std::string& filename) {
    std::ifstream f(filename);
    if (!f.is_open()) {
        throw std::runtime_error("cannot open " + filename);
    }
    std::ostringstream sink;
    sink << f.rdbuf();
    const std::string buffer = sink.str();

    std::vector<double> values;
    values.reserve(buffer.size() / 16u);

    const char* cursor = buffer.c_str();
    const char* const tail = cursor + buffer.size();
    while (cursor < tail) {
        // Step over any run of separators (commas + standard whitespace).
        while (cursor < tail) {
            const char c = *cursor;
            if (c == ',' || c == ' ' || c == '\t' ||
                c == '\n' || c == '\r' || c == '\v' || c == '\f') {
                ++cursor;
            } else {
                break;
            }
        }
        if (cursor >= tail) break;

        char* end_of_number = nullptr;
        const double parsed = std::strtod(cursor, &end_of_number);
        if (end_of_number == cursor) {
            // strtod made no progress on a non-numeric token — skip one
            // char and continue, so trailing punctuation or stray
            // whitespace in the packed-weight files doesn't abort.
            ++cursor;
            continue;
        }
        values.push_back(parsed);
        cursor = end_of_number;
    }
    return values;
}

// Parse a 1-D float64 .npy v1 file into a vector<double>. Throws on
// any deviation from the assumed layout — the packed inputs are
// produced by a single script we control, so a deviation is a bug, not
// a format-flexibility request.
inline std::vector<double> read_npy_f64_1d(const std::string& filename) {
    std::ifstream f(filename, std::ios::binary);
    if (!f.is_open()) {
        throw std::runtime_error("cannot open " + filename);
    }

    char magic[6];
    f.read(magic, 6);
    if (std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        throw std::runtime_error("not a .npy file: " + filename);
    }
    uint8_t major, minor;
    f.read(reinterpret_cast<char*>(&major), 1);
    f.read(reinterpret_cast<char*>(&minor), 1);
    if (major != 1) {
        throw std::runtime_error(".npy major version != 1: " + filename);
    }
    uint16_t header_len_le;
    f.read(reinterpret_cast<char*>(&header_len_le), 2);
    std::string header(header_len_le, '\0');
    f.read(header.data(), header_len_le);

    // Verify dtype + fortran_order + 1-D shape, and extract length.
    if (header.find("'descr': '<f8'") == std::string::npos) {
        throw std::runtime_error(".npy dtype != <f8 (header: " + header + ")");
    }
    if (header.find("'fortran_order': False") == std::string::npos) {
        throw std::runtime_error(".npy fortran_order != False: " + filename);
    }
    auto shape_pos = header.find("'shape':");
    if (shape_pos == std::string::npos) {
        throw std::runtime_error(".npy missing shape: " + filename);
    }
    auto open_paren = header.find('(', shape_pos);
    auto close_paren = header.find(')', shape_pos);
    if (open_paren == std::string::npos || close_paren == std::string::npos) {
        throw std::runtime_error(".npy malformed shape: " + filename);
    }
    std::string shape_inner = header.substr(open_paren + 1,
                                            close_paren - open_paren - 1);
    // Expected forms: "32768,"   or   "32768, "   — 1-D only.
    if (shape_inner.find(',') != shape_inner.rfind(',')) {
        throw std::runtime_error(".npy not 1-D (shape: (" + shape_inner + ")");
    }
    auto comma_pos = shape_inner.find(',');
    std::string num_str = shape_inner.substr(0, comma_pos);
    size_t n = static_cast<size_t>(std::stoull(num_str));

    std::vector<double> out(n);
    f.read(reinterpret_cast<char*>(out.data()),
           static_cast<std::streamsize>(n * sizeof(double)));
    if (!f) {
        throw std::runtime_error(".npy data underrun: " + filename);
    }
    return out;
}

}  // namespace utils

#endif  // HE_CNN_CPP_COMMON_UTILS_H
