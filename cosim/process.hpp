// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <nlohmann/json.hpp>
#include <fcntl.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace arms::cosim {

// Run without a shell. Solver messages go to a run-local file and the EA-MPC
// worker uses its private socket for both stdin and stdout.
inline pid_t launch(std::vector<std::string> args, int worker_socket = -1) {
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    posix_spawn_file_actions_t actions;
    int error = posix_spawn_file_actions_init(&actions);
    if (error) throw std::system_error(error, std::generic_category(), "posix_spawn actions");
    if (worker_socket >= 0) {
        error = posix_spawn_file_actions_adddup2(&actions, worker_socket, STDIN_FILENO);
        if (!error) error = posix_spawn_file_actions_adddup2(&actions, worker_socket, STDOUT_FILENO);
    } else {
        error = posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "prepare.log",
                                                 O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (!error) error = posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO);
    }
    pid_t pid = -1;
    if (!error) error = posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (error) throw std::system_error(error, std::generic_category(), args.front());
    return pid;
}

inline bool succeeded(pid_t pid) noexcept {
    int status = 0;
    pid_t result;
    do {
        result = waitpid(pid, &status, 0);
    } while (result < 0 && errno == EINTR);
    return result == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

inline std::filesystem::path prepare(const std::filesystem::path& run, const std::string& equilibrium) {
    namespace fs = std::filesystem;
    const auto source = fs::path(PROJECT_ROOT) / "simpack";
    const auto plant = run / "plant";
    fs::create_directories(plant / "main_model");
    fs::create_directory(plant / "ref_files");
    for (const char* file : {"main_model/vtt_train.spck", "ref_files/vtt_module.spck", "ref_files/vtt_tire.tdx"}) {
        fs::copy_file(source / file, plant / file);
    }
    const auto solver = fs::path(SIMPACK_ROOT) / "run/bin/linux64/simpack-slv";
    const auto model = plant / "main_model/online.spck";
    fs::current_path(plant);
    const auto pid = launch({solver, "--no-gui", "-s", source / "prepare.sjs", plant / "main_model/vtt_train.spck",
                             source / "equilibrium" / equilibrium, model});
    if (!succeeded(pid) || !fs::is_regular_file(model.string() + ".reopened.spckst")) {
        throw std::runtime_error("SIMPACK preparation failed. See " + (plant / "prepare.log").string());
    }
    fs::current_path(run);
    return model;
}

// One Python process per EA-MPC run preserves its controller state between decisions.
class EaWorker {
    using Json = nlohmann::json;
    FILE* reader_ = nullptr;
    pid_t pid_ = -1;

    Json ask(const Json& request) {
        const auto line = request.dump() + '\n';
        size_t sent = 0;
        while (sent < line.size()) {
            const auto count = send(fileno(reader_), line.data() + sent, line.size() - sent, MSG_NOSIGNAL);
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) throw std::system_error(errno, std::generic_category(), "EA-MPC send");
            sent += static_cast<size_t>(count);
        }
        char* buffer = nullptr;
        size_t size = 0;
        const auto count = getline(&buffer, &size, reader_);
        const std::unique_ptr<char, decltype(&free)> owned(buffer, &free);
        if (count <= 0) throw std::runtime_error("EA-MPC worker ended without a reply");
        auto reply = Json::parse(buffer, buffer + count);
        if (!reply.at("ok").get<bool>()) throw std::runtime_error("EA-MPC " + reply.at("error").get<std::string>());
        return reply;
    }

    bool finish() noexcept {
        if (!reader_) return true;
        fclose(reader_);
        reader_ = nullptr;
        return succeeded(pid_);
    }

public:
    EaWorker(const std::filesystem::path& scenario, double weight) {
        int pair[2];
        if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair) != 0) {
            throw std::system_error(errno, std::generic_category(), "EA-MPC socketpair");
        }
        reader_ = fdopen(pair[0], "r");
        if (!reader_) {
            const int error = errno;
            ::close(pair[0]);
            ::close(pair[1]);
            throw std::system_error(error, std::generic_category(), "EA-MPC reader");
        }
        try {
            const auto bridge = std::filesystem::path(PROJECT_ROOT) / "ea_mpc/bridge.py";
            pid_ = launch({"python3", "-B", "-u", bridge, scenario, Json(weight).dump()}, pair[1]);
        } catch (...) {
            ::close(pair[1]);
            fclose(reader_);
            throw;
        }
        ::close(pair[1]);
    }

    EaWorker(const EaWorker&) = delete;
    EaWorker& operator=(const EaWorker&) = delete;
    ~EaWorker() { finish(); }

    void configure() { ask({{"op", "configure"}}); }

    std::vector<double> step(const Json& input) {
        auto reply = ask({{"op", "step"}, {"input", input}});
        return reply.at("command").get<std::vector<double>>();
    }

    void close() {
        if (!finish()) throw std::runtime_error("EA-MPC worker exited unsuccessfully");
    }
};

}  // namespace arms::cosim
