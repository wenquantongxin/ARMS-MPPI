// SPDX-License-Identifier: Apache-2.0
#include "config.hpp"
#include "process.hpp"
#include "realtime.hpp"
#include "session.hpp"
#include "vehicle.hpp"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <string_view>

namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using namespace arms::cosim;

constexpr auto usage = "arms_mppi SCENARIO METHOD [--seed N] [--weight W] [--output DIR]";

struct Options {
    std::string scenario, method;
    std::optional<int> seed;
    std::optional<double> weight;
    fs::path output;
};

template <class T>
T number(std::string_view text) {
    T value{};
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(value)) {
        throw std::invalid_argument("Invalid number " + std::string(text));
    }
    return value;
}

Options parse(int argc, char** argv) {
    if (argc < 3 || (argc - 3) % 2 != 0) throw std::invalid_argument(usage);
    Options args{argv[1], argv[2], {}, {}, {}};
    for (int i = 3; i < argc; i += 2) {
        const std::string_view flag = argv[i];
        const std::string_view value = argv[i + 1];
        if (flag == "--seed" && !args.seed && args.method != "EA-MPC") {
            args.seed = number<int>(value);
        } else if (flag == "--weight" && !args.weight) {
            args.weight = number<double>(value);
        } else if (flag == "--output" && args.output.empty() && !value.empty()) {
            args.output = fs::absolute(value);
        } else {
            throw std::invalid_argument("Unexpected or repeated option " + std::string(flag));
        }
    }
    return args;
}

fs::path create_run(const Options& args) {
    if (!args.output.empty()) {
        if (fs::create_directories(args.output)) return args.output;
        throw std::invalid_argument("Output already exists " + args.output.string());
    }
    std::string name = args.scenario + "_" + args.method;
    if (args.method != "EA-MPC") name += "_seed" + std::to_string(args.seed.value_or(1));
    if (args.weight) name += "_weight" + Json(*args.weight).dump();
    std::ranges::replace(name, ' ', '_');
    const auto runs = fs::path(PROJECT_ROOT) / "runs";
    fs::create_directories(runs);
    for (size_t i = 1; ; ++i) {
        const auto dir = runs / (name + "_" + std::to_string(i));
        if (fs::create_directory(dir)) return dir;
    }
}

std::ofstream csv(const fs::path& path) {
    std::ofstream stream;
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.open(path);
    stream << std::setprecision(std::numeric_limits<double>::max_digits10) << "time_s";
    return stream;
}

template <class Controller>
void simulate(Controller& controller, int period, const Json& config, const Json& contract,
              const fs::path& model, const fs::path& run) {
    const auto inputs = contract.at("input_names").get<Names>();
    Realtime plant(SIMPACK_ROOT, model, inputs, contract.at("output_names").get<Names>());
    StateMapper mapper(plant.output_names());
    const Actuators actuators(config);
    auto previous = checked_command(config.at("initial_inputs").get<std::vector<double>>());
    auto feedback = csv(run / "feedback.csv");
    for (const auto& channel : plant.output_names()) feedback << ',' << channel;
    feedback << '\n';
    auto commands = csv(run / "commands.csv");
    for (const auto* prefix : {"raw_", "applied_"}) {
        for (const auto& channel : inputs) commands << ',' << prefix << channel;
    }
    commands << '\n';

    // Fig. 8. Hold each decision for 20 (MPPI) or 2 (EA-MPC) exchanges.
    // Recompute the load-dependent torque and slew limits on every exchange.
    auto y = plant.initialize(previous);
    Command target{};
    const int exchanges = config.at("decision_count").get<int>() * period;
    for (int i = 0; ; ++i) {
        const double time = i * exchange_s;
        feedback << time;
        for (double value : y) feedback << ',' << value;
        feedback << '\n';
        if (i == exchanges) break;

        const auto fz = mapper.loads(y);
        if (i % period == 0) {
            const auto input = mapper.input(time, y, previous);
            target = checked_command(controller.step(input));
        }
        previous = actuators.apply(target, previous, fz);
        y = plant.advance(previous, (i + 1) * exchange_s);
        commands << time;
        for (double value : target) commands << ',' << value;
        for (double value : previous) commands << ',' << value;
        commands << '\n';
    }
    commands.close();
    feedback.close();
}

void run(const Options& args) {
    const auto root = fs::path(PROJECT_ROOT);
    const bool ea = args.method == "EA-MPC";
    const auto config = arms::load_config(root / "config", args.scenario, args.method,
                                          args.seed.value_or(ea ? 0 : 1), args.weight);
    const auto contract = Json::parse(std::ifstream(root / "simpack/io_contract.json"));
    const auto dir = create_run(args);
    std::cout << "Run directory " << dir << std::endl;
    const auto model = prepare(dir, config.at("equilibrium").get<std::string>());
    if (ea) {
        EaWorker worker(root / "config/scenarios" / (args.scenario + ".json"), config.at("hinge_weight"));
        worker.configure();
        simulate(worker, 2, config, contract, model, dir);
        worker.close();
    } else {
        arms::Session session(config.at("bundle"));
        simulate(session, 20, config, contract, model, dir);
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << usage << '\n';
            return 0;
        }
        run(parse(argc, argv));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
