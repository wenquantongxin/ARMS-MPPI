// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

struct SpckRtInstance;

namespace arms::cosim {

using Command = std::array<double, 18>;
using Feedback = std::array<double, 132>;
using Names = std::vector<std::string>;
inline constexpr double exchange_s = 0.005;

// One solver process and its POSIX message queues, released even on exceptions.
class Realtime {
public:
    Realtime(const std::filesystem::path& installation, const std::filesystem::path& model,
             const Names& inputs, const Names& outputs);

    const Names& output_names() const { return output_names_; }
    Feedback initialize(const Command& inputs);
    Feedback advance(const Command& inputs, double time_s);

private:
    struct Finish {
        void operator()(SpckRtInstance* solver) const noexcept;
    };
    Feedback read() const;

    std::unique_ptr<SpckRtInstance, Finish> solver_;
    Names output_names_;
};

}  // namespace arms::cosim
