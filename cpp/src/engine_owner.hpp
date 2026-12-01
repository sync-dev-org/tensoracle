#pragma once

#include <tensoracle/engine.h>
#include <memory>

namespace tensoracle::detail {
struct engine_deleter {
    void operator()(tensoracle_engine* engine) const noexcept {
        (void)tensoracle_engine_destroy(engine);
    }
};
using engine_owner = std::unique_ptr<tensoracle_engine, engine_deleter>;
}
