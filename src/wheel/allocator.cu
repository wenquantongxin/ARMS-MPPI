// SPDX-License-Identifier: Apache-2.0
#include "wheel/allocator.hpp"
#include "wheel/allocation_core.hpp"
#include "wheel/refine.hpp"
#include "wheel/sqp.hpp"
#include <cuda_runtime.h>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {
using namespace arms;
using namespace arms::wheel_core;
constexpr int tiles = (grid_capacity + 127) / 128;
// A stride of floor(n/400) can leave 799 samples, followed by up to 8 refinements.
constexpr int effort_capacity = 808;
struct Key {
    double value;
    int index, order;
};
struct KeyList {
    Key keys[16];
    int count;
};
struct SeedWork {
    RefinementInfo info;
    double angles[2];
    Candidate candidate;
    int error;
    int functions, jacobians;
    double raw_violation;
};
struct ModuleWork {
    ArmsFixedSteerInput in;
    Angles lo, hi, grid[grid_capacity];
    double scale[3], ftol, mtol;
    int error, grid_count, exact_seeds, effort_seeds, effort_count, fallback;
    int evaluations[5], branch, have;
    Candidate exact[grid_capacity + 16], effort[effort_capacity], selected;
    KeyList tile[tiles], top, seeds;
    SeedWork work[16];
    ArmsExactRefinementStats exact_stats;
};
__device__ bool key_less(const Key &a, const Key &b) {
    return a.value < b.value || (a.value == b.value && a.order < b.order);
}
__device__ void insert(KeyList &list, const Candidate &c, int index, bool exact) {
    if (c.value.status != ARMS_FIXED_VALID)
        return;
    Key key{score(c, exact), index, c.order};
    int pos = list.count;
    while (pos && key_less(key, list.keys[pos - 1]))
        --pos;
    if (pos == 16)
        return;
    int end = list.count < 16 ? list.count++ : 15;
    for (int i = end; i > pos; --i)
        list.keys[i] = list.keys[i - 1];
    list.keys[pos] = key;
}
template <bool Exact> __device__ int evaluate(const ModuleWork &m, Angles angle, Candidate &out) {
    out = {};
    for (int i = 0; i < 2; ++i)
        angle[i] = clamp(angle[i], m.lo[i], m.hi[i]);
    out.delta = angle;
    auto in = m.in;
    in.delta_rad[0] = angle[0];
    in.delta_rad[1] = angle[1];
    if constexpr (Exact) {
        evaluate_fixed_steer_exact(in, out.value);
        return out.value.status == ARMS_FIXED_INVALID_INPUT       ? 1
               : out.value.status == ARMS_FIXED_NUMERICAL_FAILURE ? 2
                                                                  : 0;
    } else {
        int status = best_effort(in, m.scale, out.value);
        if (!status)
            out.value.status = ARMS_FIXED_NO_EXACT;
        return status < 0 ? 2 : 0;
    }
}
__global__ void initialize(const ArmsCudaWheelInput *inputs, const int *module_count,
                           ModuleWork *modules) {
    const int id = blockIdx.x;
    if (id >= *module_count)
        return;
    auto &m = modules[id];
    const auto &row = inputs[id];
    const auto &p = row.config;
    m.error = m.branch = m.have = m.exact_seeds = m.effort_seeds = 0;
    m.effort_count = m.fallback = 0;
    m.exact_stats = {};
    m.exact_stats.solver_kind = 2;
    m.top.count = m.seeds.count = 0;
    for (int i = 0; i < 5; ++i)
        m.evaluations[i] = 0;
    m.in = {};
    for (int i = 0; i < 3; ++i) {
        m.in.target[i] = row.target[i];
        m.in.kinematics[i] = row.kinematics[i];
    }
    double radius = 0;
    for (int i = 0; i < 4; ++i) {
        m.in.wheel_x_m[i] = p.wheel_x_m[i];
        m.in.wheel_y_m[i] = p.wheel_y_m[i];
        radius = fixed_steer::maximum(radius, ::hypot(p.wheel_x_m[i], p.wheel_y_m[i]));
    }
    m.in.effective_radius_m = p.effective_radius_m;
    m.in.C_alpha_axle_N_per_rad = p.C_alpha_axle_N_per_rad;
    m.in.mu = p.mu;
    m.in.Fz_per_wheel_N = p.Fz_per_wheel_N;
    m.in.min_abs_vx_mps = p.min_abs_vx_mps;
    if (!fixed_steer::valid_input(m.in)) {
        m.error = 1;
        return;
    }
    double budget = 4 * (p.mu * p.Fz_per_wheel_N);
    m.scale[0] = m.scale[1] = fixed_steer::maximum(budget, 1.0);
    m.scale[2] = fixed_steer::maximum(budget * radius, 1.0);
    m.ftol = fixed_steer::maximum(500., .01 * budget);
    m.mtol = fixed_steer::maximum(1000., .01 * budget * radius);
    if (!steering_bounds(p.steer_limit_rad, p.steer_rate_limit_rad_s, p.reachability_dt_s,
                         p.previous_delta_rad, m.lo, m.hi)) {
        m.error = 1;
        return;
    }
    m.grid_count = make_grid(m.lo, m.hi, m.grid);
    const int base_count = m.grid_count;
    Angles initial;
    if (!initial_delta(m.in, p.steer_limit_rad, initial)) {
        m.error = 2;
        return;
    }
    append_grid(initial, m.lo, m.hi, m.grid, m.grid_count, base_count);
    append_grid({{0, 0}}, m.lo, m.hi, m.grid, m.grid_count, base_count);
    append_grid({{p.previous_delta_rad[0], p.previous_delta_rad[1]}}, m.lo, m.hi, m.grid, m.grid_count,
                base_count);
    m.evaluations[1] = m.grid_count;
}
__global__ void evaluate_grid(ModuleWork *modules, const int *module_count) {
    int id = blockIdx.y, index = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= *module_count)
        return;
    auto &m = modules[id];
    if (m.error || index >= m.grid_count)
        return;
    Candidate c;
    int error = evaluate<true>(m, m.grid[index], c);
    c.order = index;
    if (error)
        c.value.status = ARMS_FIXED_NUMERICAL_FAILURE;
    m.exact[index] = c;
}
__global__ void select_tiles(ModuleWork *modules, const int *module_count, bool exact) {
    int id = blockIdx.y, tile = blockIdx.x;
    if (id >= *module_count || threadIdx.x)
        return;
    auto &m = modules[id];
    auto &list = m.tile[tile];
    list.count = 0;
    if (m.error || (!exact && m.have))
        return;
    int count = exact ? m.grid_count : m.effort_count;
    auto *pool = exact ? m.exact : m.effort;
    for (int i = tile * 128; i < count && i < (tile + 1) * 128; ++i) {
        if (pool[i].value.status == ARMS_FIXED_NUMERICAL_FAILURE) {
            // Each tile has a disjoint list; error is reduced by the following kernel.
            list.count = -1;
            return;
        }
        insert(list, pool[i], i, exact);
    }
}
__global__ void merge_tiles(ModuleWork *modules, const int *module_count, bool exact) {
    int id = blockIdx.x;
    if (id >= *module_count)
        return;
    auto &m = modules[id];
    if (m.error || (!exact && m.have))
        return;
    m.top.count = 0;
    auto *pool = exact ? m.exact : m.effort;
    for (int t = 0; t < tiles; ++t) {
        if (m.tile[t].count < 0) {
            m.error = 2;
            return;
        }
        for (int j = 0; j < m.tile[t].count; ++j) {
            int index = m.tile[t].keys[j].index;
            insert(m.top, pool[index], index, exact);
        }
    }
    m.seeds = m.top;
    if (exact) {
        int top = m.top.count && m.top.keys[0].value >= .95 && m.top.keys[0].value <= 1.05 ? 16 : 8;
        m.exact_seeds = m.top.count < top ? m.top.count : top;
    } else
        m.effort_seeds = m.top.count < 8 ? m.top.count : 8;
}
// One warp per seed. Lane zero advances SLSQP while the other lanes evaluate Eq. (49).
__global__ void refine_exact(ModuleWork *modules, const int *module_count) {
    __shared__ wheel_sqp::Workspace workspace;
    int id = blockIdx.y, seed = blockIdx.x, lane = threadIdx.x;
    if (id >= *module_count)
        return;
    auto &m = modules[id];
    if (m.error || m.have || seed >= m.exact_seeds)
        return;
    auto &s = m.work[seed];
    auto &w = workspace;
    if (!lane) {
        s = {};
        wheel_sqp::begin(w, m.in, m.exact[m.seeds.keys[seed].index], m.lo.data(), m.hi.data());
        wheel_sqp::prepare(w);
    }
    __syncwarp();
    while (w.request) {
        if (lane < 4)
            wheel_sqp::evaluate_wheel(w, m.in, lane);
        __syncwarp();
        if ((w.request & 1) && lane < 7)
            wheel_sqp::value_row(w, m.in, lane);
        if (w.request & 2)
            for (int entry = lane; entry < 7 * (w.n + 1); entry += 32)
                wheel_sqp::jacobian_entry(w, entry);
        __syncwarp();
        if (!lane) {
            if (!wheel_sqp::accept_evaluation(w)) {
                w.numerical_error = 1;
                w.request = 0;
            } else
                wheel_sqp::advance(w);
        }
        __syncwarp();
    }
    if (!lane) {
        s.error = w.numerical_error ? 2 : 0;
        s.info = {};
        s.info.status = w.mode;
        s.info.iterations = w.iter;
        s.angles[0] = w.angles[0];
        s.angles[1] = w.angles[1];
        s.functions = w.function_evaluations;
        s.jacobians = w.jacobian_evaluations;
        s.raw_violation = w.violation;
    }
}
__global__ void polish_exact(ModuleWork *modules, const int *module_count) {
    int id = blockIdx.x, seed = threadIdx.x;
    if (id >= *module_count)
        return;
    auto &m = modules[id];
    if (m.error || m.have || seed >= m.exact_seeds)
        return;
    auto &s = m.work[seed];
    if (!s.error)
        s.error = evaluate<true>(m, {{s.angles[0], s.angles[1]}}, s.candidate);
}
// L-BFGS-B uses one finite difference direction per free axle angle.
__global__ void refine_effort(ModuleWork *modules, const int *module_count) {
    __shared__ RefinementWorkspace workspace;
    __shared__ int point_errors[3];
    __shared__ int seed_error;
    int id = blockIdx.y, seed = blockIdx.x, lane = threadIdx.x;
    if (id >= *module_count)
        return;
    auto &m = modules[id];
    if (m.error || m.have || seed >= m.effort_seeds)
        return;
    auto &s = m.work[seed];
    auto &w = workspace;
    if (!lane) {
        s = {};
        seed_error = 0;
        refinement_begin(w, m.effort[m.seeds.keys[seed].index].delta.data(), m.lo.data(), m.hi.data());
    }
    __syncwarp();
    for (;;) {
        int request = 0;
        if (!lane)
            request = refinement_request(w);
        request = __shfl_sync(0xffffffff, request, 0);
        if (request <= 0) {
            if (!lane && request < 0)
                seed_error = 2;
            break;
        }
        if (!lane) {
            Candidate c;
            point_errors[0] = evaluate<false>(m, {{w.points[0][0], w.points[0][1]}}, c);
            w.values[0] = c.value.status == ARMS_FIXED_VALID ? c.value.objective : 1e6;
            ++w.info.evaluations;
        }
        __syncwarp();
        if (point_errors[0]) {
            if (!lane)
                seed_error = point_errors[0];
            break;
        }
        if (lane > 0 && lane < request) {
            Candidate c;
            point_errors[lane] = evaluate<false>(m, {{w.points[lane][0], w.points[lane][1]}}, c);
            w.values[lane] = c.value.status == ARMS_FIXED_VALID ? c.value.objective : 1e6;
        }
        __syncwarp();
        if (!lane) {
            w.info.evaluations += request - 1;
            for (int p = 1; p < request; ++p)
                if (point_errors[p])
                    seed_error = point_errors[p];
            if (!seed_error && !refinement_accept(w))
                seed_error = 2;
        }
        __syncwarp();
        if (seed_error)
            break;
    }
    if (!lane) {
        s.error = seed_error;
        s.info = w.info;
        s.angles[0] = w.angles[0];
        s.angles[1] = w.angles[1];
        if (!s.error)
            s.error = evaluate<false>(m, {{w.angles[0], w.angles[1]}}, s.candidate);
    }
}
__global__ void collect_refinements(ModuleWork *modules, const int *module_count, bool exact) {
    int id = blockIdx.x;
    if (id >= *module_count)
        return;
    auto &m = modules[id];
    if (m.error || m.have)
        return;
    int count = exact ? m.exact_seeds : m.effort_seeds;
    int phase = exact ? 2 : 3;
    auto *pool = exact ? m.exact : m.effort;
    int offset = exact ? grid_capacity : m.effort_count;
    for (int i = 0; i < count; ++i) {
        auto &s = m.work[i];
        if (s.error) {
            m.error = s.error;
            return;
        }
        int order = m.evaluations[1] + m.evaluations[2] + m.evaluations[3];
        s.candidate.order = order + s.info.evaluations;
        m.evaluations[phase] += s.info.evaluations + 1;
        pool[offset + i] = s.candidate;
        insert(m.top, pool[offset + i], offset + i, exact);
        if (exact) {
            m.exact_stats.iterations += s.info.iterations;
            m.exact_stats.function_evaluations += s.functions;
            m.exact_stats.jacobian_evaluations += s.jacobians;
            ++m.exact_stats.polish_calls;
            m.exact_stats.finite_stops += s.info.status != 0;
            m.exact_stats.max_raw_constraint_violation =
                fixed_steer::maximum(m.exact_stats.max_raw_constraint_violation, s.raw_violation);
        }
    }
    if (m.top.count) {
        auto best = pool[m.top.keys[0].index];
        if (!exact || engineering(best, m.ftol, m.mtol)) {
            m.selected = best;
            m.have = 1;
            m.branch = exact ? 1 : 2;
        }
    }
    if (exact && !m.have) {
        m.effort_count = m.top.count;
        // Preserve the final exact top-16 while the effort pool is filled.
        for (int i = 0; i < m.top.count; ++i)
            m.effort[i].delta = m.exact[m.top.keys[i].index].delta;
    }
}
__global__ void effort_initial(ModuleWork *modules, const int *module_count) {
    int id = blockIdx.x, index = threadIdx.x;
    if (id >= *module_count)
        return;
    auto &m = modules[id];
    if (m.error || m.have || index >= m.effort_count)
        return;
    Candidate c;
    int error = evaluate<false>(m, m.effort[index].delta, c);
    c.order = m.evaluations[1] + m.evaluations[2] + index;
    if (error)
        c.value.status = ARMS_FIXED_NUMERICAL_FAILURE;
    m.effort[index] = c;
}
__global__ void prepare_fallback(ModuleWork *modules, const int *module_count) {
    int id = blockIdx.x;
    if (id >= *module_count)
        return;
    auto &m = modules[id];
    if (m.error || m.have)
        return;
    int valid = 0;
    for (int i = 0; i < m.effort_count; ++i) {
        if (m.effort[i].value.status == ARMS_FIXED_NUMERICAL_FAILURE) {
            m.error = 2;
            return;
        }
        valid += m.effort[i].value.status == ARMS_FIXED_VALID;
    }
    m.evaluations[3] = m.effort_count;
    m.fallback = !valid;
    if (m.fallback) {
        int stride = m.grid_count / 400;
        if (!stride)
            stride = 1;
        m.effort_count = (m.grid_count + stride - 1) / stride;
    }
}
__global__ void effort_fallback(ModuleWork *modules, const int *module_count) {
    int id = blockIdx.y, index = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= *module_count)
        return;
    auto &m = modules[id];
    if (m.error || m.have || !m.fallback || index >= m.effort_count)
        return;
    int stride = m.grid_count / 400;
    if (!stride)
        stride = 1;
    Candidate c;
    int error = evaluate<false>(m, m.grid[index * stride], c);
    c.order = m.evaluations[1] + m.evaluations[2] + m.evaluations[3] + index;
    if (error)
        c.value.status = ARMS_FIXED_NUMERICAL_FAILURE;
    m.effort[index] = c;
}
__global__ void count_fallback(ModuleWork *modules, const int *module_count) {
    int id = blockIdx.x;
    if (id >= *module_count)
        return;
    auto &m = modules[id];
    if (!m.error && !m.have && m.fallback)
        m.evaluations[3] += m.effort_count;
}
__global__ void finish(ModuleWork *modules, const int *module_count, ArmsWheelAllocatorResult *results) {
    int id = blockIdx.x;
    if (id >= *module_count)
        return;
    auto &m = modules[id];
    auto &out = results[id];
    out = {};
    out.error_code = m.error;
    if (m.error)
        return;
    out.branch = m.branch;
    out.status_code = !m.have ? 3 : engineering(m.selected, m.ftol, m.mtol) ? 1 : 2;
    out.success = out.status_code == 1;
    out.exact_stats = m.exact_stats;
    out.objective = m.have ? score(m.selected, m.branch == 1) : fixed_steer::infinity_value();
    for (int i = 0; i < 5; ++i) {
        out.stage_evaluations[i] = m.evaluations[i];
        out.outer_evaluations += m.evaluations[i];
    }
    assemble(m.have ? &m.selected : nullptr, m.in, out);
}
void checked(cudaError_t status, const char *operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
#define check(call) checked((call), #call)
} // namespace

struct ArmsCudaWheelContext {
    int device, capacity;
    std::string error;
    ModuleWork *modules{};
};

void wheel_destroy(ArmsCudaWheelContext *c) {
    if (!c)
        return;
    cudaSetDevice(c->device);
    cudaFree(c->modules);
    delete c;
}

int wheel_create(int device, int capacity, ArmsCudaWheelContext **out, char *error, int error_capacity) {
    if (!out || capacity != 3 || device < 0)
        return 1;
    *out = nullptr;
    ArmsCudaWheelContext *c = nullptr;
    try {
        check(cudaSetDevice(device));
        c = new ArmsCudaWheelContext{device, capacity, {}};
        check(cudaMalloc(&c->modules, capacity * sizeof(ModuleWork)));
        check(cudaMemset(c->modules, 0, capacity * sizeof(ModuleWork)));
        *out = c;
        return 0;
    } catch (const std::exception &e) {
        if (error && error_capacity > 0) {
            std::strncpy(error, e.what(), error_capacity - 1);
            error[error_capacity - 1] = 0;
        }
        wheel_destroy(c);
        return 2;
    }
}

const char *wheel_error(ArmsCudaWheelContext *c) {
    return c ? c->error.c_str() : "null CUDA wheel context";
}

// Capture the exact and bounded least-squares paths in the controller graph.
// Each kernel reads the module count on the device after feasibility checks.
int wheel_capture(ArmsCudaWheelContext *c, const ArmsCudaWheelInput *inputs, const int *count,
                  ArmsWheelAllocatorResult *results, void *stream) {
    if (!c || !inputs || !count || !results)
        return 1;
    try {
        const auto s = static_cast<cudaStream_t>(stream);
        const int n = c->capacity;
        auto *modules = c->modules;
        initialize<<<n, 1, 0, s>>>(inputs, count, modules);
        evaluate_grid<<<dim3(tiles, n), 128, 0, s>>>(modules, count);
        select_tiles<<<dim3(tiles, n), 1, 0, s>>>(modules, count, true);
        merge_tiles<<<n, 1, 0, s>>>(modules, count, true);
        refine_exact<<<dim3(16, n), 32, 0, s>>>(modules, count);
        polish_exact<<<n, 16, 0, s>>>(modules, count);
        collect_refinements<<<n, 1, 0, s>>>(modules, count, true);
        effort_initial<<<n, 16, 0, s>>>(modules, count);
        prepare_fallback<<<n, 1, 0, s>>>(modules, count);
        effort_fallback<<<dim3(7, n), 128, 0, s>>>(modules, count);
        count_fallback<<<n, 1, 0, s>>>(modules, count);
        select_tiles<<<dim3(tiles, n), 1, 0, s>>>(modules, count, false);
        merge_tiles<<<n, 1, 0, s>>>(modules, count, false);
        refine_effort<<<dim3(8, n), 32, 0, s>>>(modules, count);
        collect_refinements<<<n, 1, 0, s>>>(modules, count, false);
        finish<<<n, 1, 0, s>>>(modules, count, results);
        check(cudaGetLastError());
        return 0;
    } catch (const std::exception &e) {
        c->error = e.what();
        return 2;
    }
}
