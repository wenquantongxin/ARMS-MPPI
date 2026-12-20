// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cmath>
#include <limits>
#include <algorithm>
#include "arms_mppi/rollout_types.h"
#include "dynamics/collision.hpp"
#if defined(__CUDACC__)
#define ARMS_ROLLOUT_HD __host__ __device__ inline
#else
#define ARMS_ROLLOUT_HD inline
#endif
namespace arms {
namespace rollout {
using FusedRolloutConfig = ArmsRolloutConfig;
template <class T, int N> struct Array {
    T values[N];
    ARMS_ROLLOUT_HD T &operator[](int i) {
        return values[i];
    }
    ARMS_ROLLOUT_HD const T &operator[](int i) const {
        return values[i];
    }
    ARMS_ROLLOUT_HD T *data() {
        return values;
    }
    ARMS_ROLLOUT_HD const T *data() const {
        return values;
    }
    ARMS_ROLLOUT_HD T *begin() {
        return values;
    }
    ARMS_ROLLOUT_HD T *end() {
        return values + N;
    }
    ARMS_ROLLOUT_HD const T *begin() const {
        return values;
    }
    ARMS_ROLLOUT_HD const T *end() const {
        return values + N;
    }
    ARMS_ROLLOUT_HD int size() const {
        return N;
    }
    ARMS_ROLLOUT_HD void fill(const T &v) {
        for (int i = 0; i < N; ++i)
            values[i] = v;
    }
};
template <class A, class B> struct Pair {
    A first;
    B second;
};
enum Diagnostic {
    PROJ_ITER,
    PHI,
    VEL,
    ACC,
    RCOND,
    MIN_EIG,
    LAMBDA,
    FRICTION,
    YAW,
    COMBINED,
    J_COLLISION,
    J_DISTANCE,
    J_CONTROL,
    J_HINGE,
    J_LAMBDA,
    J_LANE,
    J_STABILITY,
    DIAG_ROWS
};
constexpr int STATUS_ROWS = 2;
ARMS_ROLLOUT_HD bool finite_number(double v) {
#if defined(__CUDA_ARCH__)
    return ::isfinite(v);
#else
    return std::isfinite(v);
#endif
}
constexpr int kStateRows = 18;
constexpr int kConfigRows = 9;

ARMS_ROLLOUT_HD double inf() {
    return std::numeric_limits<double>::infinity();
}

ARMS_ROLLOUT_HD double nan() {
    return std::numeric_limits<double>::quiet_NaN();
}

ARMS_ROLLOUT_HD std::size_t idx6(int row, int step, int sample, const FusedRolloutConfig &cfg) {
    return (static_cast<std::size_t>(row) * cfg.step_count + step) * cfg.sample_count + sample;
}

ARMS_ROLLOUT_HD std::size_t idx9(int row, int step, int sample, const FusedRolloutConfig &cfg) {
    return (static_cast<std::size_t>(row) * cfg.step_count + step) * cfg.sample_count + sample;
}

ARMS_ROLLOUT_HD std::size_t idx3(int row, int sample, const FusedRolloutConfig &cfg) {
    return static_cast<std::size_t>(row) * cfg.sample_count + sample;
}

ARMS_ROLLOUT_HD bool all_finite(const double *values, int count) {
    for (int idx = 0; idx < count; ++idx) {
        if (!finite_number(values[idx])) {
            return false;
        }
    }
    return true;
}

ARMS_ROLLOUT_HD double clamp(double value, double lo, double hi) {
    return std::max(lo, std::min(hi, value));
}

ARMS_ROLLOUT_HD double wrap_to_pi(double angle) {
    return std::atan2(std::sin(angle), std::cos(angle));
}

ARMS_ROLLOUT_HD double norm_inf4(const Array<double, 4> &values) {
    double out = 0.0;
    for (double value : values) {
        out = std::max(out, std::abs(value));
    }
    return out;
}

ARMS_ROLLOUT_HD double max_abs4(const Array<double, 4> &values) {
    return norm_inf4(values);
}

ARMS_ROLLOUT_HD double sum_sq4(const Array<double, 4> &values) {
    double out = 0.0;
    for (double value : values) {
        out += value * value;
    }
    return out;
}

ARMS_ROLLOUT_HD double norm1_4x4(const Array<Array<double, 4>, 4> &A) {
    double max_col = 0.0;
    for (int col = 0; col < 4; ++col) {
        double total = 0.0;
        for (int row = 0; row < 4; ++row) {
            total += std::abs(A[row][col]);
        }
        max_col = std::max(max_col, total);
    }
    return max_col;
}

// One SPD factor per Schur matrix, reused for its exact 1-norm reciprocal
// condition number and the physical/projection RHS. No condition estimator.
struct SchurFactor {
    Array<Array<double, 4>, 4> L{};
    bool valid = false;
    double reciprocal = 0.;
    ARMS_ROLLOUT_HD bool solve(const Array<double, 4> &b, Array<double, 4> &x) const {
        for (int i = 0; i < 4; ++i) {
            double z = b[i];
            for (int j = 0; j < i; ++j)
                z -= L[i][j] * x[j];
            x[i] = z / L[i][i];
        }
        for (int i = 3; i >= 0; --i) {
            double z = x[i];
            for (int j = i + 1; j < 4; ++j)
                z -= L[j][i] * x[j];
            x[i] = z / L[i][i];
        }
        return all_finite(x.data(), 4);
    }
    ARMS_ROLLOUT_HD explicit SchurFactor(const Array<Array<double, 4>, 4> &G) {
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j <= i; ++j) {
                double z = G[i][j];
                for (int k = 0; k < j; ++k)
                    z -= L[i][k] * L[j][k];
                if (i == j) {
                    if (!(z > 0.) || !finite_number(z))
                        return;
                    L[i][j] = std::sqrt(z);
                } else
                    L[i][j] = z / L[j][j];
            }
        double inv_norm = 0.;
        for (int i = 0; i < 4; ++i) {
            Array<double, 4> b{}, x{};
            b[i] = 1.;
            if (!solve(b, x))
                return;
            double sum = 0.;
            for (int j = 0; j < 4; ++j)
                sum += std::abs(x[j]);
            inv_norm = std::max(inv_norm, sum);
        }
        const double denom = norm1_4x4(G) * inv_norm;
        if (!(denom > 0.) || !finite_number(denom))
            return;
        reciprocal = 1. / denom;
        valid = true;
    }
};

ARMS_ROLLOUT_HD double min_eig_sym_jacobi(const Array<Array<double, 4>, 4> &G) {
    Array<Array<double, 4>, 4> A = G;
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            if (!finite_number(A[row][col])) {
                return nan();
            }
        }
    }
    for (int iter = 0; iter < 64; ++iter) {
        int p = 0;
        int q = 1;
        double max_offdiag = std::abs(A[p][q]);
        for (int row = 0; row < 4; ++row) {
            for (int col = row + 1; col < 4; ++col) {
                const double value = std::abs(A[row][col]);
                if (value > max_offdiag) {
                    max_offdiag = value;
                    p = row;
                    q = col;
                }
            }
        }
        if (max_offdiag <= 1.0e-14) {
            break;
        }
        const double app = A[p][p];
        const double aqq = A[q][q];
        const double apq = A[p][q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double sign_tau = tau >= 0.0 ? 1.0 : -1.0;
        const double t = sign_tau / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        for (int k = 0; k < 4; ++k) {
            if (k == p || k == q) {
                continue;
            }
            const double akp = A[k][p];
            const double akq = A[k][q];
            A[k][p] = c * akp - s * akq;
            A[p][k] = A[k][p];
            A[k][q] = s * akp + c * akq;
            A[q][k] = A[k][q];
        }
        A[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        A[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        A[p][q] = 0.0;
        A[q][p] = 0.0;
    }
    double min_val = A[0][0];
    for (int idx = 1; idx < 4; ++idx) {
        min_val = std::min(min_val, A[idx][idx]);
    }
    return min_val;
}

// Eqs. (4)–(5) and (7)–(11). Hitch coincidence, constraint Jacobian and its time derivative.
ARMS_ROLLOUT_HD void constraints(const Array<double, 9> &q, const Array<double, 9> &dq, double Lh,
                                 Array<double, 4> &Phi, Array<Array<double, 9>, 4> &Phi_q,
                                 Array<Array<double, 9>, 4> &dotPhi_q) {
    for (auto &row : Phi_q) {
        row.fill(0.0);
    }
    for (auto &row : dotPhi_q) {
        row.fill(0.0);
    }
    const double a1x = -Lh;
    const double b1x = Lh;
    const double a2x = -Lh;
    const double b2x = Lh;
    const double psi1 = q[2];
    const double psi2 = q[5];
    const double psi3 = q[8];
    const double w1 = dq[2];
    const double w2 = dq[5];
    const double w3 = dq[8];
    const double c1 = std::cos(psi1);
    const double s1 = std::sin(psi1);
    const double c2 = std::cos(psi2);
    const double s2 = std::sin(psi2);
    const double c3 = std::cos(psi3);
    const double s3 = std::sin(psi3);

    Phi[0] = q[0] + c1 * a1x - q[3] - c2 * b1x;
    Phi[1] = q[1] + s1 * a1x - q[4] - s2 * b1x;
    Phi[2] = q[3] + c2 * a2x - q[6] - c3 * b2x;
    Phi[3] = q[4] + s2 * a2x - q[7] - s3 * b2x;

    const double c11x = -s1 * a1x;
    const double c11y = c1 * a1x;
    const double c12x = -s2 * b1x;
    const double c12y = c2 * b1x;
    const double c22x = -s2 * a2x;
    const double c22y = c2 * a2x;
    const double c23x = -s3 * b2x;
    const double c23y = c3 * b2x;

    Phi_q[0][0] = 1.0;
    Phi_q[0][2] = c11x;
    Phi_q[0][3] = -1.0;
    Phi_q[0][5] = -c12x;
    Phi_q[1][1] = 1.0;
    Phi_q[1][2] = c11y;
    Phi_q[1][4] = -1.0;
    Phi_q[1][5] = -c12y;
    Phi_q[2][3] = 1.0;
    Phi_q[2][5] = c22x;
    Phi_q[2][6] = -1.0;
    Phi_q[2][8] = -c23x;
    Phi_q[3][4] = 1.0;
    Phi_q[3][5] = c22y;
    Phi_q[3][7] = -1.0;
    Phi_q[3][8] = -c23y;

    dotPhi_q[0][2] = -c1 * a1x * w1;
    dotPhi_q[1][2] = -s1 * a1x * w1;
    dotPhi_q[0][5] = -(-c2 * b1x) * w2;
    dotPhi_q[1][5] = -(-s2 * b1x) * w2;
    dotPhi_q[2][5] = -c2 * a2x * w2;
    dotPhi_q[3][5] = -s2 * a2x * w2;
    dotPhi_q[2][8] = -(-c3 * b2x) * w3;
    dotPhi_q[3][8] = -(-s3 * b2x) * w3;
}

ARMS_ROLLOUT_HD void schur_terms(const Array<double, 9> &U, const Array<Array<double, 9>, 4> &Phi_q,
                                 double mass, double Izz, Array<double, 9> &MinvU,
                                 Array<Array<double, 4>, 9> &MinvPhiT, Array<Array<double, 4>, 4> &G) {
    for (int idx = 0; idx < 9; ++idx) {
        const double denom = (idx == 2 || idx == 5 || idx == 8) ? Izz : mass;
        MinvU[idx] = U[idx] / denom;
        for (int row = 0; row < 4; ++row) {
            MinvPhiT[idx][row] = Phi_q[row][idx] / denom;
        }
    }
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            double total = 0.0;
            for (int idx = 0; idx < 9; ++idx) {
                total += Phi_q[row][idx] * MinvPhiT[idx][col];
            }
            G[row][col] = total;
        }
    }
    for (int row = 0; row < 4; ++row) {
        for (int col = row + 1; col < 4; ++col) {
            const double sym = 0.5 * (G[row][col] + G[col][row]);
            G[row][col] = sym;
            G[col][row] = sym;
        }
    }
}

struct ContinuousResult {
    Array<double, 18> dX{};
    Array<double, 4> lambda_phys{};
    Array<double, 4> acc_resid{};
    bool valid = false;
    double rcond_G = nan();
    double min_eig_G = nan();
};

// Eqs. (12)–(17). Solve the four constraint reactions, then recover accelerations.
ARMS_ROLLOUT_HD ContinuousResult continuous_dynamics(const Array<double, 18> &X,
                                                     const Array<double, 9> &U,
                                                     const FusedRolloutConfig &cfg) {
    ContinuousResult result;
    result.dX.fill(nan());
    result.lambda_phys.fill(nan());
    result.acc_resid.fill(nan());
    if (!all_finite(X.data(), kStateRows) || !all_finite(U.data(), kConfigRows)) {
        return result;
    }

    Array<double, 9> q{};
    Array<double, 9> dq{};
    for (int idx = 0; idx < 9; ++idx) {
        q[idx] = X[idx];
        dq[idx] = X[9 + idx];
        result.dX[idx] = dq[idx];
    }

    Array<double, 4> Phi{};
    Array<Array<double, 9>, 4> Phi_q{};
    Array<Array<double, 9>, 4> dotPhi_q{};
    constraints(q, dq, cfg.Lh, Phi, Phi_q, dotPhi_q);

    Array<double, 9> MinvU{};
    Array<Array<double, 4>, 9> MinvPhiT{};
    Array<Array<double, 4>, 4> G{};
    schur_terms(U, Phi_q, cfg.mass, cfg.Izz, MinvU, MinvPhiT, G);
    result.min_eig_G = min_eig_sym_jacobi(G);
    const SchurFactor factor(G);
    result.rcond_G = factor.reciprocal;
    if (!factor.valid || !(result.min_eig_G > 0.0) || result.rcond_G < cfg.rcond_min) {
        return result;
    }

    Array<double, 4> b{};
    for (int row = 0; row < 4; ++row) {
        double total = 0.0;
        for (int idx = 0; idx < 9; ++idx) {
            total += Phi_q[row][idx] * MinvU[idx] + dotPhi_q[row][idx] * dq[idx];
        }
        b[row] = total;
    }
    Array<double, 4> lambda_correction{};
    if (!factor.solve(b, lambda_correction)) {
        return result;
    }
    Array<double, 9> ddq{};
    for (int idx = 0; idx < 9; ++idx) {
        double correction = 0.0;
        for (int row = 0; row < 4; ++row) {
            correction += MinvPhiT[idx][row] * lambda_correction[row];
        }
        ddq[idx] = MinvU[idx] - correction;
        result.dX[9 + idx] = ddq[idx];
    }
    for (int row = 0; row < 4; ++row) {
        result.lambda_phys[row] = -lambda_correction[row];
        double resid = 0.0;
        for (int idx = 0; idx < 9; ++idx) {
            resid += Phi_q[row][idx] * ddq[idx] + dotPhi_q[row][idx] * dq[idx];
        }
        result.acc_resid[row] = resid;
    }
    result.valid = all_finite(ddq.data(), 9);
    return result;
}

struct ProjectionPositionResult {
    Array<double, 9> q{};
    bool ok = false;
    int iterations = 0;
    double phi_inf = inf();
};

ARMS_ROLLOUT_HD ProjectionPositionResult project_position(const Array<double, 9> &q,
                                                          const Array<double, 9> &dq,
                                                          const FusedRolloutConfig &cfg) {
    ProjectionPositionResult result;
    result.q = q;
    const Array<double, 9> zero_U{};
    for (int iteration = 1; iteration <= cfg.max_position_iterations; ++iteration) {
        Array<double, 4> Phi{};
        Array<Array<double, 9>, 4> Phi_q{};
        Array<Array<double, 9>, 4> dotPhi_q{};
        constraints(result.q, dq, cfg.Lh, Phi, Phi_q, dotPhi_q);
        result.iterations = iteration;
        result.phi_inf = norm_inf4(Phi);
        if (result.phi_inf <= cfg.position_tol) {
            result.ok = true;
            return result;
        }
        Array<double, 9> MinvU{};
        Array<Array<double, 4>, 9> MinvPhiT{};
        Array<Array<double, 4>, 4> G{};
        schur_terms(zero_U, Phi_q, cfg.mass, cfg.Izz, MinvU, MinvPhiT, G);
        const SchurFactor factor(G);
        if (!factor.valid || factor.reciprocal < cfg.rcond_min) {
            return result;
        }
        Array<double, 4> solved{};
        if (!factor.solve(Phi, solved)) {
            return result;
        }
        for (int idx = 0; idx < 9; ++idx) {
            double correction = 0.0;
            for (int row = 0; row < 4; ++row) {
                correction += MinvPhiT[idx][row] * solved[row];
            }
            result.q[idx] -= correction;
        }
    }

    Array<double, 4> Phi{};
    Array<Array<double, 9>, 4> Phi_q{};
    Array<Array<double, 9>, 4> dotPhi_q{};
    constraints(result.q, dq, cfg.Lh, Phi, Phi_q, dotPhi_q);
    result.phi_inf = norm_inf4(Phi);
    result.ok = result.phi_inf <= cfg.position_tol;
    return result;
}

struct ProjectionVelocityResult {
    Array<double, 9> dq{};
    bool ok = false;
    double vel_inf = inf();
};

ARMS_ROLLOUT_HD ProjectionVelocityResult project_velocity(const Array<double, 9> &q,
                                                          const Array<double, 9> &dq,
                                                          const FusedRolloutConfig &cfg) {
    ProjectionVelocityResult result;
    result.dq = dq;
    const Array<double, 9> zero_U{};
    Array<double, 4> Phi{};
    Array<Array<double, 9>, 4> Phi_q{};
    Array<Array<double, 9>, 4> dotPhi_q{};
    constraints(q, dq, cfg.Lh, Phi, Phi_q, dotPhi_q);
    Array<double, 9> MinvU{};
    Array<Array<double, 4>, 9> MinvPhiT{};
    Array<Array<double, 4>, 4> G{};
    schur_terms(zero_U, Phi_q, cfg.mass, cfg.Izz, MinvU, MinvPhiT, G);
    const SchurFactor factor(G);
    if (!factor.valid || factor.reciprocal < cfg.rcond_min) {
        return result;
    }
    Array<double, 4> rhs{};
    for (int row = 0; row < 4; ++row) {
        for (int idx = 0; idx < 9; ++idx) {
            rhs[row] += Phi_q[row][idx] * dq[idx];
        }
    }
    Array<double, 4> solved{};
    if (!factor.solve(rhs, solved)) {
        return result;
    }
    for (int idx = 0; idx < 9; ++idx) {
        double correction = 0.0;
        for (int row = 0; row < 4; ++row) {
            correction += MinvPhiT[idx][row] * solved[row];
        }
        result.dq[idx] -= correction;
    }
    constraints(q, result.dq, cfg.Lh, Phi, Phi_q, dotPhi_q);
    Array<double, 4> resid{};
    for (int row = 0; row < 4; ++row) {
        for (int idx = 0; idx < 9; ++idx) {
            resid[row] += Phi_q[row][idx] * result.dq[idx];
        }
    }
    result.vel_inf = norm_inf4(resid);
    result.ok = result.vel_inf <= cfg.velocity_tol;
    return result;
}

struct StepResult {
    Array<double, 18> X_next{};
    bool valid = false;
    int pos_iter = 0;
    double phi_inf = inf();
    double vel_inf = inf();
    double acc_inf = inf();
    double rcond_G = nan();
    double min_eig_G = nan();
    double lambda_abs = inf();
    double lambda_sq = inf();
    Array<double, 4> lambda_phys{};
    int failure_code = 3; // dynamics
};

// Eqs. (28)–(32). Project position and velocity to the articulation constraints.
ARMS_ROLLOUT_HD StepResult discrete_step(const Array<double, 18> &X_now, const Array<double, 9> &U_now,
                                         const FusedRolloutConfig &cfg) {
    StepResult result;
    result.X_next = X_now;
    const ContinuousResult continuous = continuous_dynamics(X_now, U_now, cfg);
    result.rcond_G = continuous.rcond_G;
    result.min_eig_G = continuous.min_eig_G;
    result.lambda_phys = continuous.lambda_phys;
    if (!continuous.valid) {
        return result;
    }

    Array<double, 9> q_new{};
    Array<double, 9> dq_new{};
    for (int idx = 0; idx < 9; ++idx) {
        dq_new[idx] = X_now[9 + idx] + cfg.dt * continuous.dX[9 + idx];
        q_new[idx] = X_now[idx] + cfg.dt * dq_new[idx];
    }

    ProjectionPositionResult pos = project_position(q_new, dq_new, cfg);
    result.pos_iter = pos.iterations;
    result.phi_inf = pos.phi_inf;
    result.acc_inf = norm_inf4(continuous.acc_resid);
    result.lambda_abs = max_abs4(continuous.lambda_phys);
    result.lambda_sq = sum_sq4(continuous.lambda_phys);
    if (!pos.ok) {
        result.failure_code = 4;
        return result;
    }

    ProjectionVelocityResult vel = project_velocity(pos.q, dq_new, cfg);
    result.vel_inf = vel.vel_inf;
    if (!vel.ok) {
        result.failure_code = 5;
        return result;
    }

    for (int idx = 0; idx < 9; ++idx) {
        result.X_next[idx] = pos.q[idx];
        result.X_next[9 + idx] = vel.dq[idx];
    }
    result.valid = all_finite(result.X_next.data(), kStateRows);
    result.failure_code = result.valid ? 0 : 6;
    return result;
}

ARMS_ROLLOUT_HD Array<double, 2> body_velocity(double theta, double dx, double dy) {
    const double c = std::cos(-theta);
    const double s = std::sin(-theta);
    return {c * dx - s * dy, s * dx + c * dy};
}

// Eqs. (21)–(22). Longitudinal PI feedback with conditional integration.
ARMS_ROLLOUT_HD Pair<double, double> pi_speed(double v, double v_desire, double dt, double integral_prev,
                                              const FusedRolloutConfig &cfg) {
    const double e = v_desire - v;
    const double integral_candidate = integral_prev + e * dt;
    const double Fx_candidate = cfg.Kp * e + cfg.Ki * integral_candidate;
    const double Fx_limited = clamp(Fx_candidate, -cfg.Fx_max, cfg.Fx_max);
    const bool saturating_positive = Fx_candidate > cfg.Fx_max && e > 0.0;
    const bool saturating_negative = Fx_candidate < -cfg.Fx_max && e < 0.0;
    if (saturating_positive || saturating_negative) {
        return {clamp(cfg.Kp * e + cfg.Ki * integral_prev, -cfg.Fx_max, cfg.Fx_max), integral_prev};
    }
    return {Fx_limited, integral_candidate};
}

// Eqs. (24)–(27). Rotate the forces of each module into the world frame.
ARMS_ROLLOUT_HD void body_to_world_control(const Array<double, 9> &U_body, const Array<double, 18> &X,
                                           Array<double, 9> &U_world) {
    for (int car = 0; car < 3; ++car) {
        const double theta = X[3 * car + 2];
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        const double fx = U_body[3 * car];
        const double fy = U_body[3 * car + 1];
        U_world[3 * car] = c * fx - s * fy;
        U_world[3 * car + 1] = s * fx + c * fy;
        U_world[3 * car + 2] = U_body[3 * car + 2];
    }
}

struct ControlDiag {
    bool valid = false;
    double friction_eta = 0.0;
    double yaw_eta = 0.0;
    double combined_eta = 0.0;
};

// Eqs. (46) and (49). Check the resultant force and yaw moment limits.
ARMS_ROLLOUT_HD ControlDiag control_diag(const Array<double, 9> &U_body, const FusedRolloutConfig &cfg) {
    ControlDiag out;
    out.valid = all_finite(U_body.data(), kConfigRows);
    for (int car = 0; car < 3; ++car) {
        const double fx = U_body[3 * car];
        const double fy = U_body[3 * car + 1];
        const double mz = U_body[3 * car + 2];
        const double friction_eta = std::hypot(fx, fy) / cfg.Fmax;
        const double yaw_eta = std::abs(mz) / cfg.Mzmax;
        const double combined = friction_eta + yaw_eta;
        out.friction_eta = std::max(out.friction_eta, friction_eta);
        out.yaw_eta = std::max(out.yaw_eta, yaw_eta);
        out.combined_eta = std::max(out.combined_eta, combined);
    }
    out.valid =
        out.valid && out.friction_eta <= 1.0 + cfg.friction_tol && out.yaw_eta <= 1.0 + cfg.friction_tol;
    return out;
}

ARMS_ROLLOUT_HD double line_arc_line_signed_error(double x, double y, const double *lane_params,
                                                  double *heading = nullptr) {
    if (heading)
        *heading = 0.;
    const double entry = lane_params == nullptr ? 0.0 : lane_params[0];
    const double radius = lane_params == nullptr ? 0.0 : lane_params[1];
    const double arc_angle = lane_params == nullptr ? 0.0 : lane_params[2];
    const double exit_length = lane_params == nullptr ? 0.0 : lane_params[3];
    if (radius <= 0.0 || arc_angle <= 0.0) {
        return y;
    }

    double phi = std::atan2(x - entry, radius - y);
    phi = clamp(phi, 0.0, arc_angle);
    const double sin_phi = std::sin(phi);
    const double cos_phi = std::cos(phi);
    double x_ref = entry + radius * sin_phi;
    double y_ref = radius - radius * cos_phi;
    double dx = x - x_ref;
    double dy = y - y_ref;
    double best_dist_sq = dx * dx + dy * dy;
    double best_e = dx * (-sin_phi) + dy * cos_phi;
    double best_heading = phi;

    double u = clamp(x, 0.0, entry);
    dx = x - u;
    dy = y;
    double dist_sq = dx * dx + dy * dy;
    if (dist_sq < best_dist_sq) {
        best_dist_sq = dist_sq;
        best_e = y;
        best_heading = 0.;
    }

    const double end_x = entry + radius * std::sin(arc_angle);
    const double end_y = radius - radius * std::cos(arc_angle);
    const double tangent_x = std::cos(arc_angle);
    const double tangent_y = std::sin(arc_angle);
    const double normal_x = -std::sin(arc_angle);
    const double normal_y = std::cos(arc_angle);
    u = (x - end_x) * tangent_x + (y - end_y) * tangent_y;
    u = clamp(u, 0.0, exit_length);
    x_ref = end_x + u * tangent_x;
    y_ref = end_y + u * tangent_y;
    dx = x - x_ref;
    dy = y - y_ref;
    dist_sq = dx * dx + dy * dy;
    if (dist_sq < best_dist_sq) {
        best_e = dx * normal_x + dy * normal_y;
        best_heading = arc_angle;
    }
    if (heading)
        *heading = best_heading;
    return best_e;
}

struct Point {
    double x = 0.0;
    double y = 0.0;
};

struct Rect {
    double cx = 0.0;
    double cy = 0.0;
    double width = 0.0;
    double height = 0.0;
    double theta = 0.0;
};

using Vertices = Array<Point, 4>;

ARMS_ROLLOUT_HD Point operator-(const Point &a, const Point &b) {
    return {a.x - b.x, a.y - b.y};
}

ARMS_ROLLOUT_HD Point operator+(const Point &a, const Point &b) {
    return {a.x + b.x, a.y + b.y};
}

ARMS_ROLLOUT_HD Point operator*(double scalar, const Point &p) {
    return {scalar * p.x, scalar * p.y};
}

ARMS_ROLLOUT_HD double dot(const Point &a, const Point &b) {
    return a.x * b.x + a.y * b.y;
}

ARMS_ROLLOUT_HD double norm(const Point &p) {
    return std::hypot(p.x, p.y);
}

ARMS_ROLLOUT_HD Vertices rectangle_vertices(const Rect &rect) {
    const double c = std::cos(rect.theta);
    const double s = std::sin(rect.theta);
    const double half_w = 0.5 * rect.width;
    const double half_h = 0.5 * rect.height;
    const Array<Point, 4> local = {{
        {-half_w, -half_h},
        {half_w, -half_h},
        {half_w, half_h},
        {-half_w, half_h},
    }};
    Vertices out{};
    for (int idx = 0; idx < local.size(); ++idx) {
        out[idx] = {
            rect.cx + c * local[idx].x - s * local[idx].y,
            rect.cy + s * local[idx].x + c * local[idx].y,
        };
    }
    return out;
}

ARMS_ROLLOUT_HD double point_to_segment_distance(const Point &point, const Point &a, const Point &b) {
    const Point ab = b - a;
    const double denom = dot(ab, ab);
    if (denom == 0.0) {
        return norm(point - a);
    }
    const double ratio = clamp(dot(point - a, ab) / denom, 0.0, 1.0);
    const Point projection = a + ratio * ab;
    return norm(point - projection);
}

ARMS_ROLLOUT_HD bool separated_on_axis(const Vertices &a, const Vertices &b, const Point &axis) {
    double min_a = std::numeric_limits<double>::infinity();
    double max_a = -std::numeric_limits<double>::infinity();
    double min_b = std::numeric_limits<double>::infinity();
    double max_b = -std::numeric_limits<double>::infinity();
    for (const Point &point : a) {
        const double projection = dot(point, axis);
        min_a = std::min(min_a, projection);
        max_a = std::max(max_a, projection);
    }
    for (const Point &point : b) {
        const double projection = dot(point, axis);
        min_b = std::min(min_b, projection);
        max_b = std::max(max_b, projection);
    }
    return max_a < min_b || max_b < min_a;
}

ARMS_ROLLOUT_HD bool rectangles_intersect(const Vertices &a, const Vertices &b) {
    for (int rect_idx = 0; rect_idx < 2; ++rect_idx) {
        const Vertices &vertices = rect_idx == 0 ? a : b;
        for (int idx = 0; idx < vertices.size(); ++idx) {
            const Point edge = vertices[(idx + 1) % vertices.size()] - vertices[idx];
            Point axis{-edge.y, edge.x};
            const double length = norm(axis);
            if (length == 0.0) {
                continue;
            }
            axis.x /= length;
            axis.y /= length;
            if (separated_on_axis(a, b, axis)) {
                return false;
            }
        }
    }
    return true;
}

ARMS_ROLLOUT_HD Pair<bool, double> rectangle_intersection_distance(const Rect &rect_a,
                                                                   const Rect &rect_b) {
    const Vertices a = rectangle_vertices(rect_a);
    const Vertices b = rectangle_vertices(rect_b);
    if (rectangles_intersect(a, b)) {
        return {true, 0.0};
    }
    // For disjoint convex rectangles a closest pair has a vertex on at least
    // one side. Eight exact point-to-filled-rectangle distances replace 32 edge
    // projections per direction; SAT/contact semantics above are unchanged.
    double min_distance = inf();
    const double ca = std::cos(rect_a.theta), sa = std::sin(rect_a.theta);
    const double cb = std::cos(rect_b.theta), sb = std::sin(rect_b.theta);
    for (int i = 0; i < 4; ++i) {
        const double dx = a[i].x - rect_b.cx, dy = a[i].y - rect_b.cy;
        const double x = cb * dx + sb * dy, y = -sb * dx + cb * dy;
        const double ex = x - clamp(x, -rect_b.width * .5, rect_b.width * .5);
        const double ey = y - clamp(y, -rect_b.height * .5, rect_b.height * .5);
        min_distance = std::min(min_distance, std::hypot(ex, ey));
    }
    for (int i = 0; i < 4; ++i) {
        const double dx = b[i].x - rect_a.cx, dy = b[i].y - rect_a.cy;
        const double x = ca * dx + sa * dy, y = -sa * dx + ca * dy;
        const double ex = x - clamp(x, -rect_a.width * .5, rect_a.width * .5);
        const double ey = y - clamp(y, -rect_a.height * .5, rect_a.height * .5);
        min_distance = std::min(min_distance, std::hypot(ex, ey));
    }
    return {false, min_distance};
}

ARMS_ROLLOUT_HD Pair<bool, double> rectangle_circle_distance(const Rect &r, const double *circle) {
    const auto result = geometry::rectangle_circle_distance(r, circle);
    return {result.hit, result.distance};
}
struct Sample {
    Array<double, 18> X;
    Array<double, 3> integral, integral_first;
    Array<double, 9> U;
    double d[DIAG_ROWS];
    int valid, collision, failure_code, failure_step, completed;
};
ARMS_ROLLOUT_HD void initialize(const FusedRolloutConfig &c, const ArmsRolloutInput &in,
                                const ArmsRolloutOutput &out, int sample, Sample &s) {
    for (int i = 0; i < 18; ++i)
        s.X[i] = in.X[i];
    for (int i = 0; i < 3; ++i)
        s.integral[i] = s.integral_first[i] = in.integral[i];
    for (int i = 0; i < DIAG_ROWS; ++i)
        s.d[i] = 0.;
    s.d[RCOND] = s.d[MIN_EIG] = inf();
    s.valid = 1;
    s.collision = 0;
    s.failure_code = 0;
    s.failure_step = -1;
    s.completed = 0;
    for (int j = 0; j < c.step_count; ++j) {
        for (int i = 0; i < 9; ++i)
            out.U[idx9(i, j, sample, c)] = nan();
    }
}
ARMS_ROLLOUT_HD void reject(Sample &s, int code, int j) {
    s.valid = 0;
    s.failure_code = code;
    s.failure_step = j;
}
// Eqs. (18)–(20). Propagate the speed reference from the leading module through both joints.
ARMS_ROLLOUT_HD bool prepare_control(const FusedRolloutConfig &c, const ArmsRolloutInput &in,
                                     const ArmsRolloutOutput &out, int sample, int j, Sample &s) {
    if (!all_finite(s.X.data(), 18)) {
        reject(s, 1, j);
        return false;
    }
    const auto v1 = body_velocity(s.X[2], s.X[9], s.X[10]);
    const auto v2 = body_velocity(s.X[5], s.X[12], s.X[13]);
    const auto v3 = body_velocity(s.X[8], s.X[15], s.X[16]);
    const double g1 = s.X[2] - s.X[5], g2 = s.X[5] - s.X[8];
    const double vd2 = c.v_desire * std::cos(g1) - (v1[1] - c.Lh * s.X[11]) * std::sin(g1);
    const double vd3 = vd2 * std::cos(g2) - (v2[1] - c.Lh * s.X[14]) * std::sin(g2);
    const auto f1 = pi_speed(v1[0], c.v_desire, c.dt, s.integral[0], c);
    const auto f2 = pi_speed(v2[0], vd2, c.dt, s.integral[1], c);
    const auto f3 = pi_speed(v3[0], vd3, c.dt, s.integral[2], c);
    s.integral[0] = f1.second;
    s.integral[1] = f2.second;
    s.integral[2] = f3.second;
    if (j == 0)
        s.integral_first = s.integral;
    s.U[0] = f1.first;
    s.U[3] = f2.first;
    s.U[6] = f3.first;
    for (int car = 0; car < 3; ++car) {
        s.U[car * 3 + 1] = in.controls[idx6(car * 2, j, sample, c)];
        s.U[car * 3 + 2] = in.controls[idx6(car * 2 + 1, j, sample, c)];
    }
    for (int i = 0; i < 9; ++i)
        out.U[idx9(i, j, sample, c)] = s.U[i];
    const ControlDiag control = control_diag(s.U, c);
    s.d[FRICTION] = std::max(s.d[FRICTION], control.friction_eta);
    s.d[YAW] = std::max(s.d[YAW], control.yaw_eta);
    s.d[COMBINED] = std::max(s.d[COMBINED], control.combined_eta);
    if (!control.valid) {
        reject(s, 2, j);
        return false;
    }
    return true;
}
ARMS_ROLLOUT_HD void account_step(const FusedRolloutConfig &c, int j, Sample &s, const StepResult &r) {
    s.d[PROJ_ITER] = std::max(s.d[PROJ_ITER], double(r.pos_iter));
    s.d[PHI] = std::max(s.d[PHI], r.phi_inf);
    s.d[VEL] = std::max(s.d[VEL], r.vel_inf);
    s.d[ACC] = std::max(s.d[ACC], r.acc_inf);
    s.d[RCOND] = std::min(s.d[RCOND], r.rcond_G);
    s.d[MIN_EIG] = std::min(s.d[MIN_EIG], r.min_eig_G);
    s.d[LAMBDA] = std::max(s.d[LAMBDA], r.lambda_abs);
    // Eq. (64). Direct ARF penalty, enabled only for the penalty baseline.
    if (c.w_lambda_phys != 0.)
        s.d[J_LAMBDA] += c.w_lambda_phys * r.lambda_sq / (c.lambda_phys_ref_N * c.lambda_phys_ref_N);
    if (!r.valid) {
        reject(s, r.failure_code, j);
        return;
    }
    s.X = r.X_next;
    ++s.completed;
}
ARMS_ROLLOUT_HD void advance(const FusedRolloutConfig &c, const ArmsRolloutInput &in,
                             const ArmsRolloutOutput &out, int sample, int j, Sample &s) {
    if (!prepare_control(c, in, out, sample, j, s))
        return;
    Array<double, 9> world{};
    body_to_world_control(s.U, s.X, world);
    const StepResult r = discrete_step(s.X, world, c);
    account_step(c, j, s, r);
}

// Eq. (47). Translate each obstacle in world coordinates to the prediction time.
ARMS_ROLLOUT_HD Pair<bool, double> obstacle_pair(const FusedRolloutConfig &c, const ArmsRolloutInput &in,
                                                 const Sample &s, int j, int obs, int car) {
    const double t = c.t0 + (j + 1) * c.dt;
    const double *g = in.geometry + 6 * obs;
    const double *v = in.velocity + 2 * obs;
    const Rect vehicle{s.X[3 * car], s.X[3 * car + 1], c.vehicle_length, c.vehicle_width,
                       s.X[3 * car + 2]};
    if (g[5] == 1.) {
        const double circle[3] = {g[0] + v[0] * t, g[1] + v[1] * t, g[2]};
        return rectangle_circle_distance(vehicle, circle);
    }
    const Rect obstacle{g[0] + v[0] * t, g[1] + v[1] * t, g[2], g[3], g[4]};
    return rectangle_intersection_distance(vehicle, obstacle);
}
ARMS_ROLLOUT_HD void add_obstacle(Sample &s, const FusedRolloutConfig &c, Pair<bool, double> p) {
    if (p.first) {
        s.collision = 1;
        s.d[J_COLLISION] = c.collision_penalty;
    }
    s.d[J_DISTANCE] += std::exp(-c.alpha_d * p.second) * c.w_distance;
}

// Eqs. (48), (49) and (65). The normalized deviation from the nominal sequence
// also has a small common regularizer w_delta in all five implementations.
ARMS_ROLLOUT_HD void node_cost(const FusedRolloutConfig &c, const ArmsRolloutInput &in, Sample &s, int j,
                               int sample) {
    double val = 0.;
    for (int i = 0; i < 6; ++i) {
        const double u = in.delta[idx6(i, j, sample, c)] / c.control_scales[i];
        val += u * u;
    }
    s.d[J_CONTROL] += val * c.w_delta;
    const double g1 = wrap_to_pi(s.X[2] - s.X[5]), g2 = wrap_to_pi(s.X[5] - s.X[8]);
    s.d[J_HINGE] += (g1 * g1 + g2 * g2) * c.w_hinge;
    double lane = 0.;
    for (int car = 0; car < 3; ++car) {
        const double d =
            c.lane_mode == 2
                ? std::abs(line_arc_line_signed_error(s.X[3 * car], s.X[3 * car + 1], in.lane_params))
                : std::abs(s.X[3 * car + 1] - c.lane_y);
        lane += std::exp(c.alpha_l * d);
    }
    s.d[J_LANE] += lane * c.w_lane;
    for (int car = 0; car < 3; ++car) {
        double reference = 0.;
        const double en = c.lane_mode == 2 ? line_arc_line_signed_error(s.X[3 * car], s.X[3 * car + 1],
                                                                        in.lane_params, &reference)
                                           : s.X[3 * car + 1] - c.lane_y;
        const double vn =
            -std::sin(reference) * s.X[9 + 3 * car] + std::cos(reference) * s.X[10 + 3 * car];
        const double epsi = wrap_to_pi(s.X[3 * car + 2] - reference);
        constexpr double path_return_time_s = 1.;
        double target = en / path_return_time_s;
        if (c.path_return_speed_limit_mps > 0.)
            target = std::fmin(c.path_return_speed_limit_mps,
                               std::fmax(-c.path_return_speed_limit_mps, target));
        const double residual = target + vn;
        s.d[J_STABILITY] += c.w_lateral * residual * residual + c.w_yaw * epsi * epsi;
    }
}
ARMS_ROLLOUT_HD void finish(const FusedRolloutConfig &c, const ArmsRolloutOutput &out, int sample,
                            const Sample &s) {
    out.status[sample] = s.valid;
    out.status[c.sample_count + sample] = s.collision;
    for (int i = 0; i < 3; ++i)
        out.integral[i * c.sample_count + sample] = s.integral_first[i];
    double total = 0.;
    for (int i = J_COLLISION; i < DIAG_ROWS; ++i)
        total += s.d[i];
    out.J[sample] = (s.valid && !s.collision && finite_number(total)) ? total : inf();
}
ARMS_ROLLOUT_HD void run_sample(const FusedRolloutConfig &c, const ArmsRolloutInput &in,
                                const ArmsRolloutOutput &out, int sample) {
    Sample s;
    initialize(c, in, out, sample, s);
    for (int j = 0; j < c.step_count; ++j) {
        advance(c, in, out, sample, j, s);
        if (!s.valid)
            break;
        for (int obs = 0; obs < c.obstacle_count; ++obs)
            for (int car = 0; car < 3; ++car)
                add_obstacle(s, c, obstacle_pair(c, in, s, j, obs, car));
        node_cost(c, in, s, j, sample);
    }
    finish(c, out, sample, s);
}
} // namespace rollout
} // namespace arms
