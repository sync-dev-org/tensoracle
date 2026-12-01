#include <tensoracle/builder.h>
#include <tensoracle/builder.hpp>

#include <catch2/catch_test_macros.hpp>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace {
float binary32(std::uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

float finite_binary16(std::uint16_t bits) {
    auto exponent = (bits >> 10) & 31;
    auto fraction = bits & 1023;
    return exponent ? std::ldexp(float(1024 + fraction), exponent - 25)
                    : std::ldexp(float(fraction), -24);
}
}

TEST_CASE("Every finite binary16 value converts exactly with its sign",
          "[SP-TENSORACLE-085]") {
    std::vector<float> input;
    std::vector<std::uint16_t> expected;
    for (std::uint32_t sign : {0u, 0x8000u}) {
        for (std::uint32_t bits = 0; bits < 0x7c00; ++bits) {
            auto value = finite_binary16(static_cast<std::uint16_t>(bits));
            input.push_back(sign ? -value : value);
            expected.push_back(static_cast<std::uint16_t>(sign | bits));
        }
    }
    std::vector<std::uint16_t> output(input.size(), 0xffff);
    auto report = tensoracle::to_binary16(input.data(), input.size(), output.data());
    REQUIRE(output == expected);
    REQUIRE(report.overflow_count == 0);
    REQUIRE(report.underflow_count == 0);
}

TEST_CASE("Every adjacent finite binary16 pair rounds at its midpoint to the even value",
          "[SP-TENSORACLE-085]") {
    std::vector<float> input;
    std::vector<std::uint16_t> expected;
    for (std::uint32_t sign : {0u, 0x8000u}) {
        for (std::uint32_t bits = 0; bits < 0x7bff; ++bits) {
            auto low = finite_binary16(static_cast<std::uint16_t>(bits));
            auto high = finite_binary16(static_cast<std::uint16_t>(bits + 1));
            auto midpoint = (low + high) / 2;
            for (auto value : {std::nextafter(midpoint, low), midpoint,
                               std::nextafter(midpoint, high)})
                input.push_back(sign ? -value : value);
            expected.push_back(static_cast<std::uint16_t>(sign | bits));
            expected.push_back(static_cast<std::uint16_t>(sign | (bits + (bits & 1))));
            expected.push_back(static_cast<std::uint16_t>(sign | (bits + 1)));
        }
    }
    std::vector<std::uint16_t> output(input.size(), 0xffff);
    auto report = tensoracle::to_binary16(input.data(), input.size(), output.data());
    REQUIRE(output == expected);
    REQUIRE(report.overflow_count == 0);
    REQUIRE(report.underflow_count == 4);
}

TEST_CASE("Finite values overflow at the roundTiesToEven boundary and infinities retain their sign",
          "[SP-TENSORACLE-085]") {
    const auto infinity = std::numeric_limits<float>::infinity();
    const std::array<float, 12> input{
        65504.f, std::nextafter(65520.f, 0.f), 65520.f,
        std::nextafter(65520.f, infinity), std::numeric_limits<float>::max(), infinity,
        -65504.f, -std::nextafter(65520.f, 0.f), -65520.f,
        -std::nextafter(65520.f, infinity), -std::numeric_limits<float>::max(), -infinity};
    const std::array<std::uint16_t, 12> expected{
        0x7bff, 0x7bff, 0x7c00, 0x7c00, 0x7c00, 0x7c00,
        0xfbff, 0xfbff, 0xfc00, 0xfc00, 0xfc00, 0xfc00};
    std::array<std::uint16_t, 12> output{};
    auto report = tensoracle::to_binary16(input.data(), input.size(), output.data());
    REQUIRE(output == expected);
    REQUIRE(report.overflow_count == 6);
    REQUIRE(report.underflow_count == 0);
}

TEST_CASE("Quiet and signaling NaNs retain their sign and high payload bits as quiet binary16 NaNs",
          "[SP-TENSORACLE-085]") {
    const std::array<std::uint32_t, 6> bits{
        0x7fc00000, 0x7fc02000, 0x7fffffff, 0x7f800001, 0x7f802000, 0x7fa00000};
    const std::array<std::uint16_t, 6> expected{0x7e00, 0x7e01, 0x7fff, 0x7e00, 0x7e01, 0x7f00};
    for (std::uint32_t sign : {0u, 0x80000000u}) {
        std::array<float, 6> input{};
        std::array<std::uint16_t, 6> output{};
        for (std::size_t i = 0; i < bits.size(); ++i) input[i] = binary32(sign | bits[i]);
        auto report = tensoracle::to_binary16(input.data(), input.size(), output.data());
        for (std::size_t i = 0; i < output.size(); ++i)
            REQUIRE(output[i] == (expected[i] | (sign ? 0x8000 : 0)));
        REQUIRE(report.overflow_count == 0);
        REQUIRE(report.underflow_count == 0);
    }
}

TEST_CASE("Underflow counts nonzero inputs rounded to signed zero and excludes zeros and subnormals",
          "[SP-TENSORACLE-085]") {
    const std::array<float, 12> input{
        0.f, -0.f, binary32(1), binary32(0x80000001),
        std::numeric_limits<float>::min(), -std::numeric_limits<float>::min(),
        0x1p-25f, -0x1p-25f, std::nextafter(0x1p-25f, 1.f),
        -std::nextafter(0x1p-25f, 1.f), 0x1p-24f, -0x1p-24f};
    const std::array<std::uint16_t, 12> expected{
        0, 0x8000, 0, 0x8000, 0, 0x8000, 0, 0x8000, 1, 0x8001, 1, 0x8001};
    std::array<std::uint16_t, 12> output{};
    tensoracle_binary16_report report{sizeof(report), 71, 72};
    tensoracle_error* diagnostic = reinterpret_cast<tensoracle_error*>(1);
    REQUIRE(tensoracle_binary32_to_binary16(input.data(), input.size(), output.data(),
                                           &report, &diagnostic) == TENSORACLE_SUCCESS);
    REQUIRE(diagnostic == nullptr);
    REQUIRE(output == expected);
    REQUIRE(report.struct_size == sizeof(report));
    REQUIRE(report.overflow_count == 0);
    REQUIRE(report.underflow_count == 6);
}

TEST_CASE("Binary16 conversion writes only complete report fields and preserves unknown bytes",
          "[SP-TENSORACLE-085][SP-TENSORACLE-055][SP-TENSORACLE-056]") {
    alignas(tensoracle_binary16_report)
        std::array<unsigned char, sizeof(tensoracle_binary16_report) + 16> storage;
    const float input[]{std::numeric_limits<float>::max(), binary32(1), -binary32(1)};
    std::uint16_t output[3]{};
    for (auto size : {sizeof(std::size_t), offsetof(tensoracle_binary16_report, underflow_count) - 1,
                     offsetof(tensoracle_binary16_report, underflow_count),
                     sizeof(tensoracle_binary16_report), storage.size()}) {
        storage.fill(0xa5);
        std::memcpy(storage.data(), &size, sizeof(size));
        auto* report = reinterpret_cast<tensoracle_binary16_report*>(storage.data());
        REQUIRE(tensoracle_binary32_to_binary16(input, 3, output, report, nullptr) == TENSORACLE_SUCCESS);
        REQUIRE(output[0] == 0x7c00);
        REQUIRE(output[1] == 0);
        REQUIRE(output[2] == 0x8000);
        std::size_t preserved_size = 0;
        std::memcpy(&preserved_size, storage.data(), sizeof(preserved_size));
        REQUIRE(preserved_size == size);
        for (auto field : {offsetof(tensoracle_binary16_report, overflow_count),
                           offsetof(tensoracle_binary16_report, underflow_count)}) {
            if (size >= field + sizeof(std::size_t)) {
                std::size_t value = 0;
                std::memcpy(&value, storage.data() + field, sizeof(value));
                REQUIRE(value == (field == offsetof(tensoracle_binary16_report, overflow_count) ? 1 : 2));
            } else {
                for (auto i = field; i < field + sizeof(std::size_t); ++i) REQUIRE(storage[i] == 0xa5);
            }
        }
        for (auto i = sizeof(tensoracle_binary16_report); i < storage.size(); ++i)
            REQUIRE(storage[i] == 0xa5);
    }
}

TEST_CASE("An empty binary16 conversion accepts null buffers and reports zero conversions",
          "[SP-TENSORACLE-085]") {
    tensoracle_binary16_report report{sizeof(report), 71, 72};
    tensoracle_error* diagnostic = reinterpret_cast<tensoracle_error*>(1);
    REQUIRE(tensoracle_binary32_to_binary16(nullptr, 0, nullptr, &report, &diagnostic)
            == TENSORACLE_SUCCESS);
    REQUIRE(diagnostic == nullptr);
    REQUIRE(report.overflow_count == 0);
    REQUIRE(report.underflow_count == 0);
    float input = 1.f;
    std::uint16_t output = 0xa5a5;
    REQUIRE(tensoracle_binary32_to_binary16(&input, 0, &output, &report, nullptr) == TENSORACLE_SUCCESS);
    REQUIRE(output == 0xa5a5);
    auto empty = tensoracle::to_binary16(nullptr, 0, nullptr);
    REQUIRE(empty.overflow_count == 0);
    REQUIRE(empty.underflow_count == 0);
    REQUIRE(tensoracle_binary32_to_binary16(nullptr, 0, nullptr, nullptr, nullptr)
            == TENSORACLE_INVALID_ARGUMENT);
    report.struct_size = sizeof(std::size_t) - 1;
    REQUIRE(tensoracle_binary32_to_binary16(nullptr, 0, nullptr, &report, nullptr)
            == TENSORACLE_INVALID_ARGUMENT);
}

TEST_CASE("Invalid binary16 conversion arguments return owned errors without writing outputs",
          "[SP-TENSORACLE-085][SP-TENSORACLE-056]") {
    float input = 1.f;
    std::uint16_t output = 0xa5a5;
    tensoracle_binary16_report report{sizeof(report), 71, 72};
    for (auto kind : {0, 1, 2, 3}) {
        report.struct_size = kind == 3 ? sizeof(std::size_t) - 1 : sizeof(report);
        tensoracle_error* diagnostic = nullptr;
        auto status = tensoracle_binary32_to_binary16(kind == 0 ? nullptr : &input, 1,
            kind == 1 ? nullptr : &output, kind == 2 ? nullptr : &report, &diagnostic);
        tensoracle::error_handle owner(diagnostic);
        REQUIRE(status == TENSORACLE_INVALID_ARGUMENT);
        REQUIRE(owner != nullptr);
        const char* message = nullptr;
        REQUIRE(tensoracle_error_message(owner.get(), &message, nullptr) == TENSORACLE_SUCCESS);
        REQUIRE(message != nullptr);
        REQUIRE(*message != '\0');
        REQUIRE(output == 0xa5a5);
        REQUIRE(report.overflow_count == 71);
        REQUIRE(report.underflow_count == 72);
    }
    REQUIRE(tensoracle_binary32_to_binary16(nullptr, 1, &output, &report, nullptr)
            == TENSORACLE_INVALID_ARGUMENT);
    try {
        (void)tensoracle::to_binary16(nullptr, 1, &output);
        FAIL("an invalid conversion must throw");
    } catch (const tensoracle::error& failure) {
        REQUIRE(failure.status() == TENSORACLE_INVALID_ARGUMENT);
    }
    static_assert(std::is_same_v<decltype(tensoracle::to_binary16(&input, 1, &output)),
                                 tensoracle::binary16_report>);
}
