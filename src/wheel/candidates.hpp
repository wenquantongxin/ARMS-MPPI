// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "wheel/fixed_steer.hpp"
#include <stdint.h>

namespace arms {
namespace wheel_core {
constexpr int grid_capacity = 3724;
struct Angles {
    double v[2]{};
    ARMS_FIXED_HD double &operator[](int i) {
        return v[i];
    }
    ARMS_FIXED_HD const double &operator[](int i) const {
        return v[i];
    }
    ARMS_FIXED_HD double *data() {
        return v;
    }
    ARMS_FIXED_HD const double *data() const {
        return v;
    }
};
struct Candidate {
    Angles delta{};
    ArmsFixedSteerOutput value{};
    int order = 0;
};
ARMS_FIXED_HD inline double clamp(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

// Exact binary64 -> decimal-12 nearest/even key, without first rounding x*1e12.
// For |x| >= 8192 the binary spacing exceeds one decimal quantum, so rounding
// is injective and the binary representation itself is a sufficient key.
struct DecimalKey {
    uint64_t bits;
    int kind;
    ARMS_FIXED_HD bool operator==(const DecimalKey &b) const {
        return bits == b.bits && kind == b.kind;
    }
};
ARMS_FIXED_HD inline DecimalKey decimal_key(double x) {
    if (::fabs(x) < 0.5e-12)
        x = 0;
    union {
        double d;
        uint64_t u;
    } rep;
    rep.d = x;
    const uint64_t sign = rep.u >> 63, magnitude = rep.u & 0x7fffffffffffffffULL;
    if (::fabs(x) >= 8192)
        return {rep.u, 1};
    if (magnitude == 0)
        return {0, 0};
    const int exponent = int((magnitude >> 52) & 2047) - 1023 - 52 + 12;
    const uint64_t mantissa = (magnitude & 0xfffffffffffffULL) | (1ULL << 52);
    // 53-bit significand times 5^12 is at most 81 bits. Two limbs suffice.
    const uint64_t a = (mantissa & 0xffffffffULL) * 244140625ULL;
    const uint64_t b = (mantissa >> 32) * 244140625ULL;
    const uint64_t low = a + (b << 32);
    const uint64_t high = (b >> 32) + (low < a);
    const int shift = -exponent; // Positive here (tiny values canonicalized above).
    uint64_t quotient = 0;
    bool half = false, remainder = false;
    if (shift < 64) {
        quotient = (low >> shift) | (high << (64 - shift));
        half = ((low >> (shift - 1)) & 1) != 0;
        remainder = (low & ((1ULL << (shift - 1)) - 1)) != 0;
    } else if (shift == 64) {
        quotient = high;
        half = (low >> 63) != 0;
        remainder = (low & 0x7fffffffffffffffULL) != 0;
    } else if (shift < 128) {
        const int s = shift - 64;
        quotient = high >> s;
        half = ((high >> (s - 1)) & 1) != 0;
        remainder = low != 0 || (high & ((1ULL << (s - 1)) - 1)) != 0;
    }
    if (half && (remainder || (quotient & 1)))
        ++quotient;
    // Preserve the sign after rounding to zero.
    return {quotient | (sign << 63), 0};
}
ARMS_FIXED_HD inline bool same_angles(const Angles &a, const Angles &b) {
    return decimal_key(a[0]) == decimal_key(b[0]) && decimal_key(a[1]) == decimal_key(b[1]);
}
// Cartesian grid: deduplicate each monotone axis first, preserving exactly the
// front-outer/rear-inner order of first occurrences in the full grid.
ARMS_FIXED_HD inline int make_grid(const Angles &lo, const Angles &hi, Angles *grid) {
    double axis[2][61]{};
    int counts[2]{};
    for (int k = 0; k < 2; ++k) {
        const int n = lo[k] == hi[k] ? 1 : 61;
        for (int i = 0; i < n; ++i) {
            double x = n == 1 ? 0 : (i == 60 ? hi[k] : lo[k] + i * ((hi[k] - lo[k]) / 60));
            x = clamp(x, lo[k], hi[k]);
            bool seen = counts[k] && decimal_key(x) == decimal_key(axis[k][counts[k] - 1]);
            if (!seen)
                axis[k][counts[k]++] = x;
        }
    }
    int count = 0;
    for (int i = 0; i < counts[0]; ++i)
        for (int j = 0; j < counts[1]; ++j)
            grid[count++] = {{axis[0][i], axis[1][j]}};
    return count;
}
ARMS_FIXED_HD inline void append_grid(Angles a, const Angles &lo, const Angles &hi, Angles *grid,
                                      int &count, int base_count) {
    for (int k = 0; k < 2; ++k)
        a[k] = clamp(a[k], lo[k], hi[k]);
    // The Cartesian prefix is sorted; only the <=3 appended points are unsorted.
    int first = 0, last = base_count;
    while (first < last) {
        int mid = first + (last - first) / 2;
        const Angles &b = grid[mid];
        if (same_angles(a, b))
            return;
        bool less = decimal_key(b[0]) == decimal_key(a[0]) ? b[1] < a[1] : b[0] < a[0];
        if (less)
            first = mid + 1;
        else
            last = mid;
    }
    for (int i = base_count; i < count; ++i)
        if (same_angles(a, grid[i]))
            return;
    grid[count++] = a;
}
ARMS_FIXED_HD inline double score(const Candidate &c, bool exact) {
    return exact ? c.value.max_eta : c.value.objective;
}
} // namespace wheel_core
} // namespace arms
