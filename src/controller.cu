// SPDX-License-Identifier: Apache-2.0
#include "arms_mppi/controller.h"
#include "response.hpp"
#include "wheel/allocator.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <curand_kernel.h>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace arms::controller;
using namespace arms::rollout;
struct Device {
    ArmsControllerConfig cfg;
    ArmsControllerInput input;
    ArmsControllerState state;
    ArmsRolloutInput in;
    ArmsRolloutOutput out;
    ArmsControllerResult result;
    Response response;
    Basis sampling, per;
    double *nominal, *weights, *weighted, *optimal, *trial, *trial_poses;
    ArmsControllerValidation trial_validation;
    ArmsCudaWheelInput wheel_input[3];
    int wheel_count, accepted, weight_valid, per_needed;
    uint64_t current_counter;
    double minimum, maximum;
};
__device__ Array<double, 18> state_x(const Device &d) {
    Array<double, 18> x{};
    for (int i = 0; i < 18; ++i)
        x[i] = d.input.X[i];
    return x;
}
__device__ bool running(const Device &d) {
    return !d.result.error;
}
__global__ void begin_cycle(Device *d, const ArmsControllerInput *input) {
    d->input = *input;
    d->cfg.rollout.t0 = input->time;
    d->result = {};
    d->result.best_index = -1;
    d->accepted = d->wheel_count = 0;
    d->weight_valid = 1;
    d->result.attempts = 1;
    d->current_counter = d->state.attempt_counter++;
    if (!all_finite(input->X, 18) || !finite_number(input->time) ||
        !all_finite(input->previous_delta, 6)) {
        d->result.error = 1;
        return;
    }
    if (d->cfg.sampling_mode || d->cfg.per) {
        d->response = response(state_x(*d), d->cfg.rollout);
        if (d->cfg.sampling_mode) {
            d->sampling = basis(d->response, d->cfg, d->cfg.sample_scales);
            if (!d->sampling.valid)
                d->result.error = 2;
        }
        if (d->cfg.per) {
            d->per = basis(d->response, d->cfg, d->cfg.rollout.control_scales);
            if (!d->per.valid)
                d->result.error = 2;
        }
    }
    d->result.sample_rank = d->sampling.rank;
    d->result.sample_nullity = d->sampling.nullity;
    d->result.per_nullity = d->per.nullity;
}

// Eqs. (54), (55) and (65). Each sample and prediction step has its own Philox stream.
__global__ void sample_kernel(Device *d) {
    if (!running(*d))
        return;
    const auto &c = d->cfg;
    int K = c.rollout.sample_count, N = c.rollout.step_count;
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * K)
        return;
    int j = index / K, s = index % K;
    double normal[6], z[6], transformed[6] = {};
    {
        curandStatePhilox4_32_10_t rng;
        curand_init(d->state.seed, (d->current_counter * N + j) * K + s, 0, &rng);
        for (int a = 0; a < 6; a += 2) {
            double2 p = curand_normal2_double(&rng);
            normal[a] = p.x;
            normal[a + 1] = p.y;
        }
    }
    for (int a = 0; a < 6; ++a)
        z[a] = tanh(normal[a]) * c.k;
    if (c.sampling_mode == 4) {
        for (int a = 0; a < 6; ++a)
            for (int b = 0; b < d->sampling.rank; ++b)
                transformed[a] += d->sampling.motion[a][b] * z[b];
    } else {
        for (int a = 0; a < 6; ++a)
            transformed[a] = z[a];
    }
    for (int a = 0; a < 6; ++a) {
        size_t p = (size_t(a) * N + j) * K + s;
        double prev = d->nominal[a * N + j];
        double u =
            clamp(prev + transformed[a] * c.sample_scales[a], -c.sample_scales[a], c.sample_scales[a]);
        d->in.controls[p] = u;
        d->in.delta[p] = u - prev;
    }
}
__global__ __launch_bounds__(128, 4) void rollout_kernel(Device *d) {
    if (!running(*d))
        return;
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= d->cfg.rollout.sample_count)
        return;
    auto input = d->in;
    input.X = d->input.X;
    input.integral = d->state.integral;
    run_sample(d->cfg.rollout, input, d->out, s);
}
__device__ double sum_block(double v, double *shared) {
    int t = threadIdx.x;
    shared[t] = v;
    __syncthreads();
    for (int n = blockDim.x / 2; n; n >>= 1) {
        if (t < n)
            shared[t] += shared[t + n];
        __syncthreads();
    }
    double result = shared[0];
    __syncthreads();
    return result;
}
__device__ double ess_value(Device &d, double lambda, double *sh) {
    double total = 0, squares = 0;
    for (int i = threadIdx.x; i < d.cfg.rollout.sample_count; i += blockDim.x)
        if (isfinite(d.out.J[i])) {
            double x = exp(-(d.out.J[i] - d.minimum) / lambda);
            total += x;
            squares += x * x;
        }
    total = sum_block(total, sh);
    squares = sum_block(squares, sh);
    return total > 0 && squares > 0 ? total * total / squares : 0.;
}

// Eq. (57). Choose the temperature for the target effective sample size.
__global__ void weights_kernel(Device *d) {
    if (!running(*d))
        return;
    __shared__ double sh[256], lambda, target;
    __shared__ int code, best;
    int t = threadIdx.x, K = d->cfg.rollout.sample_count;
    if (t == 0) {
        d->minimum = CUDART_INF;
        d->maximum = -CUDART_INF;
        best = -1;
        for (int i = 0; i < K; ++i) {
            d->result.valid_count += d->out.status[i] != 0;
            d->result.collision_count += d->out.status[K + i] != 0;
            if (isfinite(d->out.J[i])) {
                ++d->result.finite_count;
                if (d->out.J[i] < d->minimum) {
                    d->minimum = d->out.J[i];
                    best = i;
                }
                d->maximum = fmax(d->maximum, d->out.J[i]);
            }
        }
        d->result.best_index = best;
        lambda = d->cfg.lambda;
        target = NAN;
        code = 0;
        if (!d->result.finite_count || !isfinite(lambda) || lambda <= 0) {
            d->weight_valid = 0;
            code = 7;
        }
    }
    __syncthreads();
    if (!d->weight_valid) {
        for (int i = t; i < K; i += blockDim.x)
            d->weights[i] = 0;
        return;
    }
    const auto &c = d->cfg;
    int n = d->result.finite_count;
    {
        if (n <= 1) {
            if (t == 0) {
                target = 1;
                code = 3;
            }
        } else if (n < c.ess_min_count) {
            if (t == 0) {
                lambda = 0;
                target = 1;
                code = 2;
            }
        } else if (d->maximum - d->minimum <= 1e-12) {
            if (t == 0) {
                target = n;
                code = 4;
            }
        } else {
            double goal = fmin(double(n), fmax(c.ess_min, c.ess_ratio * n));
            double e = ess_value(*d, lambda, sh);
            if (fabs(e - goal) <= 1e-6) {
                if (t == 0) {
                    target = goal;
                    code = 5;
                }
            } else {
                double lo = fmax(lambda, 1e-12), hi = lo, limit = fmax(c.lambda_max, hi);
                bool cap = false;
                if (e < goal) {
                    while (ess_value(*d, hi, sh) < goal && hi < limit) {
                        hi = fmin(hi * 2, limit);
                        if (hi == limit)
                            break;
                    }
                    if (ess_value(*d, hi, sh) < goal)
                        cap = true;
                } else
                    while (ess_value(*d, lo, sh) > goal && lo > 1e-12) {
                        lo = fmax(lo * .5, 1e-12);
                        if (lo == 1e-12)
                            break;
                    }
                if (!cap)
                    for (int k = 0; k < c.ess_iterations; ++k) {
                        double mid = .5 * (lo + hi);
                        if (ess_value(*d, mid, sh) >= goal)
                            hi = mid;
                        else
                            lo = mid;
                    }
                if (t == 0) {
                    lambda = hi;
                    target = goal;
                    code = cap ? 6 : 1;
                }
            }
        }
    }
    __syncthreads();
    double sum = 0;
    for (int i = t; i < K; i += blockDim.x) {
        double x = !isfinite(d->out.J[i])
                       ? 0
                       : ((code == 2) ? double(i == best) : exp(-(d->out.J[i] - d->minimum) / lambda));
        d->weights[i] = x;
        sum += x;
    }
    double total = sum_block(sum, sh);
    double square = 0, entropy = 0, mx = 0;
    for (int i = t; i < K; i += blockDim.x) {
        double x = d->weights[i] / total;
        d->weights[i] = x;
        square += x * x;
        if (x > 0)
            entropy -= x * log(x);
        mx = fmax(mx, x);
    }
    double ss = sum_block(square, sh), ent = sum_block(entropy, sh);
    sh[t] = mx;
    __syncthreads();
    for (int n = 128; n; n >>= 1) {
        if (t < n)
            sh[t] = fmax(sh[t], sh[t + n]);
        __syncthreads();
    }
    if (t == 0) {
        d->result.effective_lambda = lambda;
        d->result.target_ess = target;
        d->result.temperature_status = code;
        d->result.ess = 1 / ss;
        d->result.weight_entropy = ent;
        d->result.weight_max = sh[0];
    }
}

// Eq. (58). Weighted force sequence and PI integrals for the next cycle.
__global__ void weighted_control(Device *d) {
    if (!running(*d) || !d->weight_valid)
        return;
    __shared__ double sh[256];
    int row = blockIdx.x, K = d->cfg.rollout.sample_count, N = d->cfg.rollout.step_count;
    double val = 0;
    for (int i = threadIdx.x; i < K; i += blockDim.x)
        if (isfinite(d->out.J[i])) {
            double v =
                row < 9 * N ? d->out.U[size_t(row) * K + i] : d->out.integral[(row - 9 * N) * K + i];
            if (!isfinite(v))
                atomicExch(&d->weight_valid, 0);
            val += v * d->weights[i];
        }
    val = sum_block(val, sh);
    if (threadIdx.x == 0) {
        if (row < 9 * N)
            d->weighted[row] = val;
        else
            d->result.integral[row - 9 * N] = val;
    }
}
__device__ void propagate(Device &d, const double *seq, int stride, int sample, double *poses,
                          ArmsControllerValidation &v) {
    v = {};
    v.min_node = v.min_substep = CUDART_INF;
    v.first_time = NAN;
    v.diagnostic[4] = v.diagnostic[5] = CUDART_INF;
    auto x = state_x(d);
    for (int i = 0; i < 9; ++i)
        poses[i] = x[i];
    const auto &c = d.cfg.rollout;
    for (int j = 0; j < c.step_count; ++j) {
        Array<double, 9> ub{}, uw{};
        for (int i = 0; i < 9; ++i)
            ub[i] = seq[(i * c.step_count + j) * stride + sample];
        auto ctrl = control_diag(ub, c);
        v.diagnostic[7] = fmax(v.diagnostic[7], ctrl.friction_eta);
        v.diagnostic[8] = fmax(v.diagnostic[8], ctrl.yaw_eta);
        v.diagnostic[9] = fmax(v.diagnostic[9], ctrl.combined_eta);
        if (!ctrl.valid) {
            v.failure_step = j + 1;
            v.reason = !all_finite(ub.data(), 9) ? 3 : ctrl.friction_eta > 1 + c.friction_tol ? 1 : 2;
            break;
        }
        body_to_world_control(ub, x, uw);
        auto r = discrete_step(x, uw, c);
        v.diagnostic[0] = fmax(v.diagnostic[0], double(r.pos_iter));
        v.diagnostic[1] = fmax(v.diagnostic[1], r.phi_inf);
        v.diagnostic[2] = fmax(v.diagnostic[2], r.vel_inf);
        v.diagnostic[3] = fmax(v.diagnostic[3], r.acc_inf);
        v.diagnostic[4] = fmin(v.diagnostic[4], r.rcond_G);
        v.diagnostic[5] = fmin(v.diagnostic[5], r.min_eig_G);
        v.diagnostic[6] = fmax(v.diagnostic[6], r.lambda_abs);
        if (!r.valid) {
            v.failure_step = j + 1;
            v.reason = 4;
            break;
        }
        x = r.X_next;
        v.completed = j + 1;
        for (int i = 0; i < 9; ++i)
            poses[(j + 1) * 9 + i] = x[i];
    }
}
__device__ bool validation_enabled(const Device &d, bool per) {
    return !d.result.error && d.weight_valid && (!per || (d.accepted && d.per_needed));
}
__global__ void propagate_kernel(Device *d, bool per) {
    if (!validation_enabled(*d, per))
        return;
    if (per)
        propagate(*d, d->trial, 1, 0, d->trial_poses, d->trial_validation);
    else
        propagate(*d, d->weighted, 1, 0, d->trial_poses, d->result.weighted);
}

// Eqs. (69)–(70). Check nodes and interpolated poses before accepting the update or PER.
__global__ void collision_kernel(Device *d, bool per) {
    if (!validation_enabled(*d, per))
        return;
    __shared__ double mn[128], ms[128];
    __shared__ int nc[128], sc[128], ft[128];
    int t = threadIdx.x, N = d->cfg.rollout.step_count;
    auto &v = per ? d->trial_validation : d->result.weighted;
    const auto &c = d->cfg.rollout;
    int sub = max(1, d->cfg.min_substeps);
    for (int j = 1; j <= v.completed; ++j) {
        double dt = (d->input.time + j * c.dt) - (d->input.time + (j - 1) * c.dt);
        sub = max(sub, int(ceil(dt / d->cfg.substep_dt)));
    }
    int pairs = 3 * c.obstacle_count, nodes = v.completed + 1, total = nodes + v.completed * sub;
    double minnode = CUDART_INF, minsub = CUDART_INF;
    int nodehits = 0, subhits = 0, first = INT_MAX;
    for (int index = t; index < total * pairs; index += blockDim.x) {
        int slot = index / pairs, car = (index % pairs) / c.obstacle_count,
            obs = index % c.obstacle_count;
        bool isnode = slot < nodes;
        int step = isnode ? slot : 1 + (slot - nodes) / sub;
        double interval = (d->input.time + step * c.dt) - (d->input.time + (step - 1) * c.dt);
        int actual = max(1, max(d->cfg.min_substeps, int(ceil(interval / d->cfg.substep_dt))));
        if (!isnode && (slot - nodes) % sub >= actual)
            continue;
        double alpha = isnode ? 1. : double((slot - nodes) % sub + 1) / actual;
        double q[3];
        for (int i = 0; i < 3; ++i) {
            double b = d->trial_poses[step * 9 + 3 * car + i];
            if (isnode)
                q[i] = b;
            else {
                double a = d->trial_poses[(step - 1) * 9 + 3 * car + i];
                q[i] = i == 2 ? a + alpha * wrap_to_pi(b - a) : (1 - alpha) * a + alpha * b;
            }
        }
        double time = isnode ? d->input.time + step * c.dt
                             : (d->input.time + (step - 1) * c.dt) + alpha * interval;
        const double *g = d->in.geometry + 6 * obs;
        const double *vel = d->in.velocity + 2 * obs;
        Rect vehicle{q[0], q[1], c.vehicle_length, c.vehicle_width, q[2]};
        Pair<bool, double> r;
        if (g[5] == 0.)
            r = rectangle_intersection_distance(
                vehicle, {g[0] + time * vel[0], g[1] + time * vel[1], g[2], g[3], g[4]});
        else {
            double circle[3] = {g[0] + time * vel[0], g[1] + time * vel[1], g[2]};
            r = rectangle_circle_distance(vehicle, circle);
        }
        if (isnode) {
            nodehits += r.first;
            minnode = fmin(minnode, r.second);
        } else {
            subhits += r.first;
            minsub = fmin(minsub, r.second);
            if (r.first)
                first = min(first, slot - nodes);
        }
    }
    mn[t] = minnode;
    ms[t] = minsub;
    nc[t] = nodehits;
    sc[t] = subhits;
    ft[t] = first;
    __syncthreads();
    for (int n = 64; n; n >>= 1) {
        if (t < n) {
            mn[t] = fmin(mn[t], mn[t + n]);
            ms[t] = fmin(ms[t], ms[t + n]);
            nc[t] += nc[t + n];
            sc[t] += sc[t + n];
            ft[t] = min(ft[t], ft[t + n]);
        }
        __syncthreads();
    }
    if (t == 0) {
        v.node_count = nc[0];
        v.substep_count = sc[0];
        v.min_node = isinf(mn[0]) ? NAN : mn[0];
        v.min_substep = v.completed == 0 ? v.min_node : isinf(ms[0]) ? NAN : ms[0];
        if (ft[0] != INT_MAX) {
            v.first_step = ft[0] / sub + 1;
            double t0 = d->input.time + (v.first_step - 1) * c.dt,
                   t1 = d->input.time + v.first_step * c.dt;
            int count = max(1, max(d->cfg.min_substeps, int(ceil((t1 - t0) / d->cfg.substep_dt))));
            v.first_time = t0 + double(ft[0] % sub + 1) / count * (t1 - t0);
        }
        if (v.node_count || v.substep_count) {
            int bad = v.first_step ? v.first_step : 1;
            v.failure_step = v.failure_step ? min(v.failure_step, bad) : bad;
            if (!v.reason)
                v.reason = 5;
        }
        v.horizon_valid = v.failure_step == 0;
        v.hard_valid =
            v.horizon_valid || v.failure_step > min(N, max(1, int(ceil(d->cfg.hard_time / c.dt))));
    }
}
__global__ void accept_weighted(Device *d) {
    if (!running(*d) || !d->weight_valid)
        return;
    if (!d->result.weighted.hard_valid) {
        d->result.weighted_rejected = 1;
        return;
    }
    const auto &v = d->result.weighted;
    int N = d->cfg.rollout.step_count;
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < N; ++j)
            d->optimal[i * N + j] =
                (v.failure_step && j >= v.failure_step - 1) ? 0. : d->weighted[i * N + j];
    d->result.selected = v;
    d->result.trimmed_step = v.failure_step;
    d->accepted = 1;
}
__global__ void per_prepare(Device *d) {
    d->per_needed = 0;
    if (!d->accepted || d->result.error)
        return;
    int N = d->cfg.rollout.step_count;
    for (int i = 0; i < 9; ++i)
        d->result.command[i] = d->optimal[i * N];
    if (!d->cfg.per)
        return;
    auto p = redistribute(state_x(*d), d->result.command, d->cfg, d->per);
    if (!p.valid) {
        d->result.error = 2;
        return;
    }
    d->result.per_before = p.before;
    d->result.per_unconstrained = p.unconstrained;
    d->result.per_after = p.after;
    d->result.per_motion_error = p.motion;
    d->per_needed = p.applied;
    if (p.applied) {
        for (int i = 0; i < 9 * N; ++i)
            d->trial[i] = d->optimal[i];
        for (int i = 0; i < 9; ++i)
            d->trial[i * N] = p.u[i];
    }
}
__global__ void per_accept(Device *d) {
    if (!d->accepted || d->result.error || !d->per_needed)
        return;
    d->result.per_validation = d->trial_validation;
    if (d->trial_validation.hard_valid) {
        d->result.per_applied = 1;
        for (int i = 0; i < 9; ++i)
            d->result.command[i] = d->trial[i * d->cfg.rollout.step_count];
    } else
        d->result.per_rejected = 1;
}

// Eqs. (47)–(50). Allocate each module command using measured steering angles.
__global__ void wheel_prepare(Device *d) {
    d->wheel_count = 0;
    if (!d->accepted || d->result.error)
        return;
    d->wheel_count = 3;
    for (int car = 0; car < 3; ++car) {
        auto &w = d->wheel_input[car];
        w.config = d->cfg.wheel[car];
        auto v =
            body_velocity(d->input.X[3 * car + 2], d->input.X[9 + 3 * car], d->input.X[10 + 3 * car]);
        w.kinematics[0] = v[0];
        w.kinematics[1] = v[1];
        w.kinematics[2] = d->input.X[11 + 3 * car];
        for (int i = 0; i < 3; ++i)
            w.target[i] = d->result.command[3 * car + i];
        for (int i = 0; i < 2; ++i)
            w.config.previous_delta_rad[i] = d->input.previous_delta[2 * car + i];
        w.config.reachability_dt_s = d->cfg.rollout.dt;
    }
}

// Algorithm 1. Shift the accepted base sequence. PER changes only the applied input.
__global__ void commit(Device *d) {
    d->result.rng_counter = d->state.attempt_counter;
    if (!d->accepted || d->result.error)
        return;
    for (int car = 0; car < 3; ++car) {
        auto &w = d->result.wheels[car];
        if (w.error_code || w.status_code == 3)
            ++d->result.wheel_failures;
    }
    int N = d->cfg.rollout.step_count;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < N; ++j)
            d->nominal[i * N + j] = d->optimal[(3 * (i / 2) + 1 + i % 2) * N + min(j + 1, N - 1)];
    for (int i = 0; i < 3; ++i)
        d->state.integral[i] = d->result.integral[i];
    d->result.success = 1;
}
__global__ void copy_result(Device *d, ArmsControllerResult *r, double *sequence) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, N = d->cfg.rollout.step_count;
    if (t == 0)
        *r = d->result;
    if (sequence && t < 15 * N)
        sequence[t] = t < 9 * N ? d->optimal[t] : d->nominal[t - 9 * N];
}
void check(cudaError_t s, const char *name) {
    if (s != cudaSuccess)
        throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(s));
}
struct Context {
    Device h{}, *d{};
    int device = 0, K = 0, N = 0, O = 0;
    cudaStream_t stream{};
    cudaGraph_t graph{};
    cudaGraphExec_t graph_exec{};
    ArmsCudaWheelContext *wheel{};
    ArmsControllerInput *input{}, *host_input{};
    ArmsControllerResult *output{}, *host_output{};
    double *host_sequence{}, *sequence{};
    std::vector<void *> allocations;
    template <class T> void alloc(T *&p, size_t n) {
        check(cudaMalloc(&p, n * sizeof(T)), "workspace allocation");
        allocations.push_back(p);
        check(cudaMemset(p, 0, n * sizeof(T)), "initialize workspace");
    }
    ~Context() {
        cudaSetDevice(device);
        if (stream)
            cudaStreamSynchronize(stream);
        if (graph_exec)
            cudaGraphExecDestroy(graph_exec);
        if (graph)
            cudaGraphDestroy(graph);
        if (wheel)
            wheel_destroy(wheel);
        for (void *p : allocations)
            cudaFree(p);
        cudaFreeHost(host_input);
        cudaFreeHost(host_output);
        cudaFreeHost(host_sequence);
        if (stream)
            cudaStreamDestroy(stream);
    }
};
void initialize(Context &x) {
    check(cudaSetDevice(x.device), "device");
    check(cudaStreamCreateWithFlags(&x.stream, cudaStreamNonBlocking), "stream");
    auto &h = x.h;
    size_t nk = size_t(x.N) * x.K;
    h.in = {};
    h.out = {};
    x.alloc(x.d, 1);
    x.alloc(x.input, 1);
    x.alloc(x.output, 1);
    x.alloc(x.sequence, 15 * x.N);
    double *p;
    x.alloc(p, 6 * nk);
    h.in.controls = p;
    x.alloc(p, 6 * nk);
    h.in.delta = p;
    x.alloc(p, 6 * x.O);
    h.in.geometry = p;
    x.alloc(p, 2 * x.O);
    h.in.velocity = p;
    x.alloc(p, 4);
    h.in.lane_params = p;
    x.alloc(h.out.U, 9 * nk);
    x.alloc(h.out.J, x.K);
    x.alloc(h.out.integral, 3 * x.K);
    x.alloc(h.out.status, STATUS_ROWS * x.K);
    x.alloc(h.nominal, 6 * x.N);
    x.alloc(h.weights, x.K);
    x.alloc(h.weighted, 9 * x.N);
    x.alloc(h.optimal, 9 * x.N);
    x.alloc(h.trial, 9 * x.N);
    x.alloc(h.trial_poses, 9 * (x.N + 1));
    check(cudaMallocHost(&x.host_input, sizeof(*x.host_input)), "pinned input");
    check(cudaMallocHost(&x.host_output, sizeof(*x.host_output)), "pinned output");
    check(cudaMallocHost(&x.host_sequence, 15 * x.N * sizeof(double)), "pinned sequence");
    check(cudaMemcpy(x.d, &h, sizeof(h), cudaMemcpyHostToDevice), "device views");
    char err[1024] = {};
    if (wheel_create(x.device, 3, &x.wheel, err, sizeof(err)))
        throw std::runtime_error(err);
    check(cudaStreamBeginCapture(x.stream, cudaStreamCaptureModeThreadLocal), "begin controller graph");
    begin_cycle<<<1, 1, 0, x.stream>>>(x.d, x.input);
    sample_kernel<<<(nk + 127) / 128, 128, 0, x.stream>>>(x.d);
    rollout_kernel<<<(x.K + 127) / 128, 128, 0, x.stream>>>(x.d);
    weights_kernel<<<1, 256, 0, x.stream>>>(x.d);
    weighted_control<<<9 * x.N + 3, 256, 0, x.stream>>>(x.d);
    propagate_kernel<<<1, 1, 0, x.stream>>>(x.d, false);
    collision_kernel<<<1, 128, 0, x.stream>>>(x.d, false);
    accept_weighted<<<1, 1, 0, x.stream>>>(x.d);
    per_prepare<<<1, 1, 0, x.stream>>>(x.d);
    if (h.cfg.per) {
        propagate_kernel<<<1, 1, 0, x.stream>>>(x.d, true);
        collision_kernel<<<1, 128, 0, x.stream>>>(x.d, true);
        per_accept<<<1, 1, 0, x.stream>>>(x.d);
    }
    wheel_prepare<<<1, 1, 0, x.stream>>>(x.d);
    if (wheel_capture(x.wheel, x.d->wheel_input, &x.d->wheel_count, x.d->result.wheels, x.stream))
        throw std::runtime_error(wheel_error(x.wheel));
    commit<<<1, 1, 0, x.stream>>>(x.d);
    copy_result<<<(15 * x.N + 127) / 128, 128, 0, x.stream>>>(x.d, x.output, x.sequence);
    check(cudaGetLastError(), "controller capture");
    check(cudaStreamEndCapture(x.stream, &x.graph), "end controller graph");
    check(cudaGraphInstantiate(&x.graph_exec, x.graph, 0), "controller graph instantiate");
}
template <class F> int protect(F f, char *err, size_t size) {
    try {
        f();
        if (err && size)
            err[0] = 0;
        return 0;
    } catch (const std::exception &e) {
        if (err && size)
            std::snprintf(err, size, "%s", e.what());
        return 1;
    }
}
Context &context(void *p) {
    if (!p)
        throw std::invalid_argument("closed CUDA controller");
    return *static_cast<Context *>(p);
}
void available(Context &x) {
    check(cudaSetDevice(x.device), "device");
}
} // namespace
extern "C" {
int arms_create(const ArmsControllerConfig *c, int device, void **out, char *err, size_t n) {
    return protect(
        [&] {
            if (!out || !c || device < 0 || c->rollout.sample_count < 1 || c->rollout.step_count < 1 ||
                c->rollout.obstacle_count < 1 || !(c->substep_dt > 0) || !(c->rollout.dt > 0) ||
                c->rollout.sample_count > INT_MAX / c->rollout.step_count / 9 ||
                (c->sampling_mode != 0 && c->sampling_mode != 4) ||
                (c->decomposition != 0 && c->decomposition != 1))
                throw std::invalid_argument("invalid controller configuration");
            if (!std::isfinite(c->rollout.path_return_speed_limit_mps) ||
                c->rollout.path_return_speed_limit_mps < 0.)
                throw std::invalid_argument("invalid return speed preference");
            *out = nullptr;
            auto *x = new Context;
            x->device = device;
            x->h.cfg = *c;
            x->K = c->rollout.sample_count;
            x->N = c->rollout.step_count;
            x->O = c->rollout.obstacle_count;
            try {
                initialize(*x);
            } catch (...) {
                delete x;
                throw;
            }
            *out = x;
        },
        err, n);
}
int arms_set_environment(void *p, const ArmsRolloutConfig *c, const ArmsRolloutInput *input, char *err,
                         size_t n) {
    return protect(
        [&] {
            auto &x = context(p);
            available(x);
            if (!c || !input || c->sample_count != x.K || c->step_count != x.N ||
                c->obstacle_count < 1 || c->obstacle_count > x.O || !input->geometry ||
                !input->velocity || !input->lane_params)
                throw std::invalid_argument("environment capacity exceeded; reconfigure");
            if (!std::isfinite(c->path_return_speed_limit_mps) || c->path_return_speed_limit_mps < 0.)
                throw std::invalid_argument("invalid return speed preference");
            x.h.cfg.rollout = *c;
            check(cudaMemcpy(&x.d->cfg, &x.h.cfg, sizeof(x.h.cfg), cudaMemcpyHostToDevice),
                  "environment configuration");
            auto copy = [&](const double *dst, const double *src, size_t count) {
                if (count)
                    check(cudaMemcpy(const_cast<double *>(dst), src, count * 8, cudaMemcpyHostToDevice),
                          "environment upload");
            };
            copy(x.h.in.geometry, input->geometry, 6 * c->obstacle_count);
            copy(x.h.in.velocity, input->velocity, 2 * c->obstacle_count);
            copy(x.h.in.lane_params, input->lane_params, 4);
        },
        err, n);
}
int arms_reset(void *p, const ArmsControllerState *s, const double *u, char *err, size_t n) {
    return protect(
        [&] {
            auto &x = context(p);
            available(x);
            if (!s || !u || !all_finite(s->integral, 3) || !all_finite(u, 6 * x.N))
                throw std::invalid_argument("invalid reset state");
            check(cudaMemcpy(&x.d->state, s, sizeof(*s), cudaMemcpyHostToDevice), "state reset");
            check(cudaMemcpy(x.h.nominal, u, 6 * x.N * 8, cudaMemcpyHostToDevice), "nominal reset");
        },
        err, n);
}
int arms_step(void *p, const ArmsControllerInput *input, ArmsControllerResult *output, double *sequence,
              char *err, size_t n) {
    return protect(
        [&] {
            auto &x = context(p);
            available(x);
            if (!input || !output || !sequence)
                throw std::invalid_argument("null controller input/output");
            *x.host_input = *input;
            check(
                cudaMemcpyAsync(x.input, x.host_input, sizeof(*input), cudaMemcpyHostToDevice, x.stream),
                "input upload");
            check(cudaGraphLaunch(x.graph_exec, x.stream), "controller graph");
            check(cudaMemcpyAsync(x.host_output, x.output, sizeof(*output), cudaMemcpyDeviceToHost,
                                  x.stream),
                  "output download");
            check(cudaMemcpyAsync(x.host_sequence, x.sequence, 15 * x.N * 8, cudaMemcpyDeviceToHost,
                                  x.stream),
                  "sequence download");
            check(cudaStreamSynchronize(x.stream), "controller completion");
            *output = *x.host_output;
            std::memcpy(sequence, x.host_sequence, 15 * x.N * 8);
        },
        err, n);
}
int arms_destroy(void *p, char *err, size_t n) {
    return protect([&] { delete static_cast<Context *>(p); }, err, n);
}
}
