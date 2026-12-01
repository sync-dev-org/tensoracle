#pragma once


#include <tensoracle/tensoracle.h>

#include <exception>
#include <memory>
#include <new>
#include <stdexcept>
#include <system_error>

namespace tensoracle::detail {

class status_error : public std::runtime_error {
public:
    status_error(tensoracle_status status, const char* message)
        : std::runtime_error(message), status_(status) {}
    tensoracle_status status() const noexcept { return status_; }
private:
    tensoracle_status status_;
};

// Consume a diagnostic before propagating a C ABI failure within core.
inline void check_status(tensoracle_status status, tensoracle_error* diagnostic) {
    std::unique_ptr<tensoracle_error, decltype(&tensoracle_error_destroy)>
        owner(diagnostic, tensoracle_error_destroy);
    if (status == TENSORACLE_SUCCESS) return;
    const char* message = "tensoracle operation failed without a diagnostic";
    if (diagnostic) (void)tensoracle_error_message(diagnostic, &message, nullptr);
    throw status_error(status, message);
}

tensoracle_status fail(tensoracle_status status, const char* message,
                      tensoracle_error** error) noexcept;
#if defined(_WIN32)
tensoracle_status fail_system_error(const std::system_error& failure, tensoracle_error** error) noexcept;
#endif

/* The common exception boundary for operations added to the C ABI. */
template <class Operation>
tensoracle_status guard(tensoracle_error** error, Operation&& operation) noexcept {
    if (error) *error = nullptr;
    try {
        return operation();
    } catch (const status_error& e) {
        return fail(e.status(), e.what(), error);
    } catch (const std::bad_alloc&) {
        return fail(TENSORACLE_OUT_OF_MEMORY, "tensoracle allocation failed", error);
    } catch (const std::invalid_argument& e) {
        return fail(TENSORACLE_INVALID_ARGUMENT, e.what(), error);
#if defined(_WIN32)
    } catch (const std::system_error& e) {
        return fail_system_error(e, error);
#endif
    } catch (const std::exception& e) {
        return fail(TENSORACLE_INTERNAL_ERROR, e.what(), error);
    } catch (...) {
        return fail(TENSORACLE_INTERNAL_ERROR, "unknown tensoracle exception", error);
    }
}

} // namespace tensoracle::detail
