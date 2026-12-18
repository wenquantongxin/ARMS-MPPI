// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "scipy/slsqp.hpp"
#include "wheel/candidates.hpp"

namespace arms {
namespace wheel_sqp {
constexpr int max_iterations = 80;
constexpr double accuracy = 1e-12;
// Includes the elastic variable used by Kraft's inconsistent-QP recovery.
struct Workspace {
    int n = 0, index[7]{}, mode = 0, iter = max_iterations, request = 3;
    int m = 7, meq = 3, la = 7, len_w = 1024, len_jw = 32, jw[32]{};
    double x[7]{}, lo[7]{}, hi[7]{}, f = 0, c[7]{}, g[8]{}, a[56]{}, w[1024]{};
    double acc = accuracy, alpha = 0, f0 = 0, gs = 0, h1 = 0, h2 = 0, h3 = 0, h4 = 0, t = 0, t0 = 0,
           tol = 0;
    int iexact = 0, incons = 0, ireset = 0, itermx = 0, line = 0, n1 = 0, n2 = 0, n3 = 0;
    double full[7]{}, fixed[7]{}, scale[3]{}, limit = 0;
    double force[4][3]{}, ddelta[4][3]{}, dq[4][3]{};
    double eta2[4]{}, eta_delta[4]{}, eta_q[4]{};
    double angles[2]{}, violation = 0;
    int function_evaluations = 0, jacobian_evaluations = 0, numerical_error = 0, factor_resets = 0;
};

ARMS_FIXED_HD inline void begin(Workspace &w, const ArmsFixedSteerInput &in,
                                const wheel_core::Candidate &seed, const double lo[2],
                                const double hi[2]) {
    w = Workspace{};
    w.limit = in.mu * in.Fz_per_wheel_N;
    const double torque_scale = in.effective_radius_m * w.limit;
    double radius = 0;
    for (int i = 0; i < 4; ++i)
        radius = fixed_steer::maximum(radius, ::hypot(in.wheel_x_m[i], in.wheel_y_m[i]));
    w.scale[0] = w.scale[1] = fixed_steer::maximum(4 * w.limit, 1.0);
    w.scale[2] = fixed_steer::maximum(4 * w.limit * radius, 1.0);
    for (int i = 0; i < 7; ++i) {
        double value = 0, lower = NAN, upper = NAN;
        bool active = true;
        if (i < 2) {
            value = seed.delta[i];
            lower = lo[i];
            upper = hi[i];
            active = lo[i] != hi[i];
            if (!active)
                value = lo[i];
        } else if (i < 6)
            value = seed.value.torque_Nm[i - 2] / torque_scale;
        else {
            value = seed.value.max_eta * seed.value.max_eta;
            lower = 0;
        }
        w.fixed[i] = value;
        if (active) {
            int j = w.n++;
            w.index[j] = i;
            w.x[j] = value;
            w.lo[j] = lower;
            w.hi[j] = upper;
        }
    }
}

// A reverse-communication request uses the same clipped coordinates as SciPy's
// bound-safe function wrapper; it never clips physical tire forces or torques.
ARMS_FIXED_HD inline void prepare(Workspace &w) {
    for (int i = 0; i < 7; ++i)
        w.full[i] = w.fixed[i];
    for (int j = 0; j < w.n; ++j) {
        double x = w.x[j];
        if (w.lo[j] == w.lo[j] && x < w.lo[j])
            x = w.lo[j];
        if (w.hi[j] == w.hi[j] && x > w.hi[j])
            x = w.hi[j];
        w.full[w.index[j]] = x;
    }
    w.angles[0] = w.full[0];
    w.angles[1] = w.full[1];
}
// Independent wheel contributions; four CUDA lanes evaluate these concurrently.
ARMS_FIXED_HD inline void evaluate_wheel(Workspace &w, const ArmsFixedSteerInput &in, int i) {
    double vx = in.kinematics[0];
    if (::fabs(vx) < in.min_abs_vx_mps)
        vx = vx >= 0 ? in.min_abs_vx_mps : -in.min_abs_vx_mps;
    const double d = w.full[i / 2];
    const double fyprime = .5 * in.C_alpha_axle_N_per_rad;
    const double fy = fyprime * (d - (in.kinematics[1] + in.wheel_x_m[i] * in.kinematics[2]) / vx);
    const double q = w.full[2 + i], fx = q * w.limit, cs = ::cos(d), sn = ::sin(d);
    w.force[i][0] = cs * fx - sn * fy;
    w.force[i][1] = sn * fx + cs * fy;
    w.force[i][2] = in.wheel_x_m[i] * w.force[i][1] - in.wheel_y_m[i] * w.force[i][0];
    w.ddelta[i][0] = -sn * fx - cs * fy - sn * fyprime;
    w.ddelta[i][1] = cs * fx - sn * fy + cs * fyprime;
    w.ddelta[i][2] = in.wheel_x_m[i] * w.ddelta[i][1] - in.wheel_y_m[i] * w.ddelta[i][0];
    w.dq[i][0] = cs * w.limit;
    w.dq[i][1] = sn * w.limit;
    w.dq[i][2] = in.wheel_x_m[i] * w.dq[i][1] - in.wheel_y_m[i] * w.dq[i][0];
    const double y = fy / w.limit;
    w.eta2[i] = q * q + y * y;
    w.eta_delta[i] = 2 * y * (fyprime / w.limit);
    w.eta_q[i] = 2 * q;
}
// Eq. (49) has three generalized force equalities and four friction inequalities.
ARMS_FIXED_HD inline void value_row(Workspace &w, const ArmsFixedSteerInput &in, int row) {
    if (row < 3) {
        double total = 0;
        for (int i = 0; i < 4; ++i)
            total += w.force[i][row];
        w.c[row] = (total - in.target[row]) / w.scale[row];
    } else
        w.c[row] = w.full[6] - w.eta2[row - 3];
}
ARMS_FIXED_HD inline void jacobian_entry(Workspace &w, int entry) {
    const int row = entry % 7, col = entry / 7;
    double value = 0;
    if (col < w.n) {
        const int p = w.index[col];
        if (row < 3) {
            if (p < 2)
                for (int i = 2 * p; i < 2 * p + 2; ++i)
                    value += w.ddelta[i][row] / w.scale[row];
            else if (p < 6)
                value = w.dq[p - 2][row] / w.scale[row];
        } else {
            int i = row - 3;
            if (p < 2 && p == i / 2)
                value = -w.eta_delta[i];
            else if (p == 2 + i)
                value = -w.eta_q[i];
            else if (p == 6)
                value = 1;
        }
    }
    w.a[entry] = value;
}
ARMS_FIXED_HD inline bool accept_evaluation(Workspace &w) {
    if (w.request & 1) {
        w.f = w.full[6];
        ++w.function_evaluations;
        w.violation = 0;
        for (int i = 0; i < 7; ++i) {
            if (!fixed_steer::finite(w.c[i]))
                return false;
            double violation = i < 3 ? ::fabs(w.c[i]) : fixed_steer::maximum(-w.c[i], 0.0);
            w.violation = fixed_steer::maximum(w.violation, violation);
        }
    }
    if (w.request & 2) {
        ++w.jacobian_evaluations;
        for (int i = 0; i <= w.n; ++i)
            w.g[i] = i < w.n && w.index[i] == 6 ? 1 : 0;
        for (int i = 0; i < 7 * (w.n + 1); ++i)
            if (!fixed_steer::finite(w.a[i]))
                return false;
    }
    return fixed_steer::finite(w.f);
}
ARMS_FIXED_HD inline int advance(Workspace &w) {
    slsqp::slsqp_(&w.m, &w.meq, &w.la, &w.n, w.x, w.lo, w.hi, &w.f, w.c, w.g, w.a, &w.acc, &w.iter,
                  &w.mode, w.w, &w.len_w, w.jw, &w.len_jw, &w.alpha, &w.f0, &w.gs, &w.h1, &w.h2, &w.h3,
                  &w.h4, &w.t, &w.t0, &w.tol, &w.iexact, &w.incons, &w.ireset, &w.itermx, &w.line, &w.n1,
                  &w.n2, &w.n3, &w.factor_resets);
    for (int i = 0; i < w.n; ++i)
        if (!fixed_steer::finite(w.x[i])) {
            w.numerical_error |= 1;
        }
    const double state[] = {w.alpha, w.f0, w.gs, w.h1, w.h2, w.h3, w.h4, w.t, w.t0, w.tol};
    for (int i = 0; i < 10; ++i)
        if (!fixed_steer::finite(state[i])) {
            w.numerical_error |= 2;
        }
    // The leading multipliers and packed BFGS factor must be finite. Later
    // scratch slices legitimately contain NaNs representing unbounded variables.
    for (int i = 0; i < w.la + w.n * (w.n + 1) / 2; ++i)
        if (!fixed_steer::finite(w.w[i])) {
            w.numerical_error |= 4;
        }
    if (w.mode >= 10)
        w.numerical_error |= 8;
    w.request = w.numerical_error ? 0 : (w.mode == 1 ? 1 : (w.mode == -1 ? 2 : 0));
    prepare(w);
    return w.request;
}
} // namespace wheel_sqp
} // namespace arms
