#include <tensoracle/builder.h>
#include "error.hpp"
#include "structure.hpp"

#include <cstdint>
#include <cstring>
#include <limits>

static_assert(sizeof(float) == sizeof(std::uint32_t) && std::numeric_limits<float>::is_iec559 &&
              std::numeric_limits<float>::digits == 24 && std::numeric_limits<float>::max_exponent == 128,
              "binary16 conversion requires IEEE binary32 float storage");

namespace {
// Retain the nearest integer, choosing its even neighbor at an exact midpoint.
std::uint32_t rounded_significand(std::uint32_t value, unsigned shift) noexcept {
    auto retained = value >> shift;
    auto remainder = value & ((std::uint32_t{1} << shift) - 1);
    auto midpoint = std::uint32_t{1} << (shift - 1);
    return retained + (remainder > midpoint || (remainder == midpoint && (retained & 1)));
}

std::uint16_t binary16_bits(std::uint32_t bits) noexcept {
    auto sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000);
    auto exponent = (bits >> 23) & 0xff;
    auto fraction = bits & 0x7fffff;
    if (exponent == 0xff) {
        auto payload = fraction ? ((fraction >> 13) | 0x0200) : 0;
        return static_cast<std::uint16_t>(sign | 0x7c00 | payload);
    }
    if (exponent >= 143) return static_cast<std::uint16_t>(sign | 0x7c00);
    // Anything below 2^-25 rounds to zero, including binary32 subnormals.
    if (exponent < 102) return sign;
    auto significand = 0x800000 | fraction;
    if (exponent < 113)
        return static_cast<std::uint16_t>(sign | rounded_significand(significand, 126 - exponent));
    // Carry from rounding can produce the next exponent, including infinity.
    auto magnitude = ((exponent - 113) << 10) + rounded_significand(significand, 13);
    return static_cast<std::uint16_t>(sign | magnitude);
}
}

extern "C" tensoracle_status tensoracle_binary32_to_binary16(
    const float* input, size_t count, std::uint16_t* output,
    tensoracle_binary16_report* report, tensoracle_error** error) noexcept {
    return tensoracle::detail::guard(error, [&]() -> tensoracle_status {
        if (!report || tensoracle::detail::structure_size(report) < sizeof(size_t))
            return tensoracle::detail::fail(TENSORACLE_INVALID_ARGUMENT,
                "binary16 report requires a struct_size field", error);
        if (count && (!input || !output))
            return tensoracle::detail::fail(TENSORACLE_INVALID_ARGUMENT,
                "binary16 conversion requires input and output buffers for nonzero count", error);
        auto size = tensoracle::detail::structure_size(report);
        size_t overflow_count = 0, underflow_count = 0;
        for (size_t i = 0; i < count; ++i) {
            std::uint32_t bits;
            // Copy the representation so signaling NaNs never undergo float arithmetic.
            std::memcpy(&bits, input + i, sizeof(bits));
            auto converted = binary16_bits(bits);
            output[i] = converted;
            auto magnitude = bits & 0x7fffffff;
            if (magnitude < 0x7f800000 && (converted & 0x7fff) == 0x7c00) ++overflow_count;
            if (magnitude && (converted & 0x7fff) == 0) ++underflow_count;
        }
        tensoracle::detail::write_field(report, size,
            offsetof(tensoracle_binary16_report, overflow_count), overflow_count);
        tensoracle::detail::write_field(report, size,
            offsetof(tensoracle_binary16_report, underflow_count), underflow_count);
        return TENSORACLE_SUCCESS;
    });
}
