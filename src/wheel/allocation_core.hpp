// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "wheel/candidates.hpp"
#include "scipy/trf.hpp"

namespace arms {
namespace wheel_core {
// Eq. (49) constrains both axles to their reachable steering intervals.
ARMS_FIXED_HD inline bool steering_bounds(double limit, double rate, double dt, const double *previous,
                                          Angles &lo, Angles &hi) {
    if (!fixed_steer::finite(limit) || limit < 0 || !fixed_steer::finite(rate) || rate <= 0 ||
        !fixed_steer::finite(dt) || dt <= 0)
        return false;
    const double step = rate * dt;
    if (!fixed_steer::finite(step))
        return false;
    for (int a = 0; a < 2; ++a) {
        if (!fixed_steer::finite(previous[a]))
            return false;
        lo[a] = fixed_steer::maximum(-limit, previous[a] - step);
        const double upper = previous[a] + step;
        hi[a] = upper < limit ? upper : limit;
        if (lo[a] > hi[a])
            return false;
    }
    return true;
}

ARMS_FIXED_HD inline bool initial_delta(const ArmsFixedSteerInput &in, double limit, Angles &out) {
    double G[18]{}, b[3]{in.target[0], in.target[1], in.target[2]};
    double vx = in.kinematics[0];
    if (::fabs(vx) < in.min_abs_vx_mps)
        vx = vx >= 0 ? in.min_abs_vx_mps : -in.min_abs_vx_mps;
    const double c = 0.5 * in.C_alpha_axle_N_per_rad;
    for (int i = 0; i < 4; ++i) {
        G[i] = 1 / in.effective_radius_m;
        G[12 + i] = -in.wheel_y_m[i] / in.effective_radius_m;
        G[6 + 4 + i / 2] += c;
        G[12 + 4 + i / 2] += in.wheel_x_m[i] * c;
        double fy = -c * (in.kinematics[1] + in.wheel_x_m[i] * in.kinematics[2]) / vx;
        b[1] -= fy;
        b[2] -= in.wheel_x_m[i] * fy;
    }
    fixed_steer::SvdN3<6> svd;
    double z[6];
    if (!fixed_steer::svd_transpose_3xn<6>(G, svd) || !fixed_steer::minimum_norm(svd, b, z))
        return false;
    out = {{clamp(z[4], -limit, limit), clamp(z[5], -limit, limit)}};
    return true;
}
// When Eq. (49) has no exact solution, minimize the scaled force and moment errors.
ARMS_FIXED_HD inline int best_effort(ArmsFixedSteerInput in, const double *scale,
                                     ArmsFixedSteerOutput &out) {
    out = {};
    const auto map = fixed_steer::build_steer_map(in);
    double limit = in.mu * in.Fz_per_wheel_N, lo[4]{}, hi[4]{}, A[3][4]{}, b[3], q[4]{};
    int active[4], n = 0;
    for (int i = 0; i < 4; ++i) {
        if (::fabs(map.fy[i]) > limit + 1e-9)
            return 0;
        double bound = in.effective_radius_m *
                       ::sqrt(fixed_steer::maximum(limit * limit - map.fy[i] * map.fy[i], 0.0));
        if (2 * bound > 1e-12) {
            active[n] = i;
            lo[n] = -bound;
            hi[n] = bound;
            for (int r = 0; r < 3; ++r)
                A[r][n] = map.M[4 * r + i] / scale[r];
            ++n;
        }
    }
    for (int r = 0; r < 3; ++r)
        b[r] = (in.target[r] - map.offset[r]) / scale[r];
    if (n) {
        double x[4]{};
        int it, status;
        if (!wheel_trf::solve(n, A, b, lo, hi, x, it, status))
            return -1;
        for (int j = 0; j < n; ++j)
            q[active[j]] = x[j];
    }
    double norm = 0;
    for (int r = 0; r < 3; ++r) {
        double force = map.offset[r];
        for (int j = 0; j < 4; ++j)
            force += map.M[4 * r + j] * q[j];
        out.residual[r] = force - in.target[r];
        double z = out.residual[r] / scale[r];
        norm += z * z;
    }
    for (int j = 0; j < 4; ++j) {
        out.torque_Nm[j] = q[j];
        const double eta = ::hypot(q[j] / in.effective_radius_m, map.fy[j]) / limit;
        out.max_eta = fixed_steer::maximum(out.max_eta, eta);
        if (!fixed_steer::finite(q[j]) || !fixed_steer::finite(eta))
            return -1;
    }
    out.objective = ::sqrt(norm) + 1e-3 * out.max_eta;
    out.status = ARMS_FIXED_VALID;
    if (!fixed_steer::finite(out.objective))
        return -1;
    return 1;
}
ARMS_FIXED_HD inline bool engineering(const Candidate &c, double ftol, double mtol) {
    return ::fabs(c.value.residual[0]) <= ftol && ::fabs(c.value.residual[1]) <= ftol &&
           ::fabs(c.value.residual[2]) <= mtol && c.value.max_eta <= 1 + 1e-8;
}
// Eq. (46) sums tire forces and moments in the module frame.
template <class Output>
ARMS_FIXED_HD inline void assemble(const Candidate *c, ArmsFixedSteerInput in, Output &out) {
    if (c) {
        in.delta_rad[0] = c->delta[0];
        in.delta_rad[1] = c->delta[1];
    }
    const auto map = fixed_steer::build_steer_map(in);
    for (int j = 0; j < 4; ++j) {
        out.torque_Nm[j] = c ? c->value.torque_Nm[j] : 0;
        out.steer_rad[j] = map.steer[j];
        double fx = out.torque_Nm[j] / in.effective_radius_m, fy = map.fy[j], cs = ::cos(map.steer[j]),
               sn = ::sin(map.steer[j]);
        out.tire_forces[j] = fx;
        out.tire_forces[4 + j] = fy;
        out.module_forces[j] = cs * fx - sn * fy;
        out.module_forces[4 + j] = sn * fx + cs * fy;
        out.alpha_rad[j] = map.alpha[j];
        out.friction_eta[j] = ::hypot(fx, fy) / (in.mu * in.Fz_per_wheel_N);
        out.max_friction_eta = fixed_steer::maximum(out.max_friction_eta, out.friction_eta[j]);
        out.max_alpha_rad = fixed_steer::maximum(out.max_alpha_rad, ::fabs(map.alpha[j]));
        out.cg_force_N_N_Nm[0] += out.module_forces[j];
        out.cg_force_N_N_Nm[1] += out.module_forces[4 + j];
    }
    for (int j = 0; j < 4; ++j)
        out.cg_force_N_N_Nm[2] +=
            in.wheel_x_m[j] * out.module_forces[4 + j] - in.wheel_y_m[j] * out.module_forces[j];
    for (int j = 0; j < 3; ++j)
        out.generalized_error[j] = out.cg_force_N_N_Nm[j] - in.target[j];
}
} // namespace wheel_core
} // namespace arms
