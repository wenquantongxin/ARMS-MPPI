// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <cfloat>
#include <limits>
#include "wheel/fixed_steer_types.h"

#if defined(__CUDACC__)
#define ARMS_FIXED_HD __host__ __device__
#else
#define ARMS_FIXED_HD
#endif

namespace arms {
namespace fixed_steer {

ARMS_FIXED_HD inline bool finite(double x) {
    return x == x && x <= DBL_MAX && x >= -DBL_MAX;
}
ARMS_FIXED_HD inline double maximum(double a, double b) {
    return a > b ? a : b;
}
ARMS_FIXED_HD inline double absval(double a) {
    return ::fabs(a);
}
ARMS_FIXED_HD inline double infinity_value() {
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(0x7ff0000000000000LL);
#else
    return std::numeric_limits<double>::infinity();
#endif
}
ARMS_FIXED_HD inline double norm4(const double *x) {
    return ::hypot(::hypot(x[0], x[1]), ::hypot(x[2], x[3]));
}
ARMS_FIXED_HD inline double norm3(const double *x) {
    return ::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
}

template <int Rows> struct SvdN3 {
    double u[Rows][3]{};
    double v[3][3]{};
    double sigma[3]{};
};

using Svd43 = SvdN3<4>;

template <int Rows> ARMS_FIXED_HD inline double column_norm(const double *x) {
    if constexpr (Rows == 4)
        return norm4(x);
    else {
        double n = 0;
        for (int i = 0; i < Rows; ++i)
            n = ::hypot(n, x[i]);
        return n;
    }
}

struct SteerMap {
    double M[12]{};
    double offset[3]{};
    double fy[4]{};
    double alpha[4]{};
    double steer[4]{};
};

// Eqs. (42)–(44) give an affine map from drive torques to generalized force at fixed steering.
ARMS_FIXED_HD inline SteerMap build_steer_map(const ArmsFixedSteerInput &in) {
    SteerMap map;
    const double vx = in.kinematics[0];
    const double vx_eff =
        absval(vx) >= in.min_abs_vx_mps ? vx : (vx >= 0.0 ? in.min_abs_vx_mps : -in.min_abs_vx_mps);
    for (int i = 0; i < 4; ++i) {
        map.steer[i] = in.delta_rad[i / 2];
        map.alpha[i] = map.steer[i] - (in.kinematics[1] + in.wheel_x_m[i] * in.kinematics[2]) / vx_eff;
        map.fy[i] = 0.5 * in.C_alpha_axle_N_per_rad * map.alpha[i];
        const double cs = ::cos(map.steer[i]), sn = ::sin(map.steer[i]);
        const double fx = -sn * map.fy[i], fy = cs * map.fy[i];
        map.offset[0] += fx;
        map.offset[1] += fy;
        map.offset[2] += in.wheel_x_m[i] * fy - in.wheel_y_m[i] * fx;
        const double inv_rw = 1.0 / in.effective_radius_m;
        map.M[i] = cs * inv_rw;
        map.M[4 + i] = sn * inv_rw;
        map.M[8 + i] = (in.wheel_x_m[i] * sn - in.wheel_y_m[i] * cs) * inv_rw;
    }
    return map;
}

// One-sided Jacobi SVD of the transposed map. Normalize each column
// before testing its correlation and keep the CUDA routine out of line.
template <int Rows>
ARMS_FIXED_HD
#if defined(__CUDACC__)
    __noinline__
#endif
    inline bool svd_transpose_3xn(const double *M, SvdN3<Rows> &out) {
    out = SvdN3<Rows>{};
    double scale = 0.0;
    for (int i = 0; i < 3 * Rows; ++i) {
        if (!finite(M[i]))
            return false;
        scale = maximum(scale, absval(M[i]));
    }
    for (int i = 0; i < 3; ++i)
        out.v[i][i] = 1.0;
    if (scale == 0.0)
        return true;
    for (int i = 0; i < Rows; ++i)
        for (int j = 0; j < 3; ++j)
            out.u[i][j] = M[Rows * j + i] / scale;
    bool converged = false;
    for (int sweep = 0; sweep < 64; ++sweep) {
        bool rotated = false;
        for (int p = 0; p < 3; ++p)
            for (int q = p + 1; q < 3; ++q) {
                double xp[Rows], xq[Rows];
                for (int i = 0; i < Rows; ++i) {
                    xp[i] = out.u[i][p];
                    xq[i] = out.u[i][q];
                }
                const double np = column_norm<Rows>(xp), nq = column_norm<Rows>(xq);
                // Rank-deficient columns can decay into subnormal arithmetic. Normalize
                // neither an underflowed column nor its correlations: it carries less
                // than DBL_MIN of the scaled matrix, far below either reference cutoff.
                if (np != 0.0 && np < DBL_MIN) {
                    for (int i = 0; i < Rows; ++i)
                        out.u[i][p] = 0.0;
                    rotated = true;
                    continue;
                }
                if (nq != 0.0 && nq < DBL_MIN) {
                    for (int i = 0; i < Rows; ++i)
                        out.u[i][q] = 0.0;
                    rotated = true;
                    continue;
                }
                if (np == 0.0 || nq == 0.0)
                    continue;
                double correlation = 0.0;
                for (int i = 0; i < Rows; ++i)
                    correlation += (xp[i] / np) * (xq[i] / nq);
                if (absval(correlation) <= 2.0 * DBL_EPSILON)
                    continue;
                const double big = maximum(np, nq), rp = np / big, rq = nq / big;
                const double cross = 2.0 * correlation * rp * rq;
                if (cross == 0.0)
                    return false;
                const double tau = (rq * rq - rp * rp) / cross;
                double t;
                if (!finite(tau))
                    t = 0.5 * cross / (rq * rq - rp * rp);
                else
                    t = (tau >= 0.0 ? 1.0 : -1.0) / (absval(tau) + ::hypot(1.0, tau));
                const double c = 1.0 / ::hypot(1.0, t), s = t * c;
                for (int i = 0; i < Rows; ++i) {
                    out.u[i][p] = c * xp[i] - s * xq[i];
                    out.u[i][q] = s * xp[i] + c * xq[i];
                }
                for (int i = 0; i < 3; ++i) {
                    const double vp = out.v[i][p], vq = out.v[i][q];
                    out.v[i][p] = c * vp - s * vq;
                    out.v[i][q] = s * vp + c * vq;
                }
                rotated = true;
            }
        if (!rotated) {
            converged = true;
            break;
        }
    }
    if (!converged)
        return false;
    for (int j = 0; j < 3; ++j) {
        double col[Rows];
        for (int i = 0; i < Rows; ++i)
            col[i] = out.u[i][j];
        const double n = column_norm<Rows>(col);
        out.sigma[j] = n * scale;
        if (!finite(out.sigma[j]))
            return false;
        if (n != 0.0)
            for (int i = 0; i < Rows; ++i)
                out.u[i][j] /= n;
    }
    // Stable descending singular-value order.
    for (int i = 1; i < 3; ++i)
        for (int j = i; j > 0 && out.sigma[j] > out.sigma[j - 1]; --j) {
            double t = out.sigma[j];
            out.sigma[j] = out.sigma[j - 1];
            out.sigma[j - 1] = t;
            for (int r = 0; r < Rows; ++r) {
                t = out.u[r][j];
                out.u[r][j] = out.u[r][j - 1];
                out.u[r][j - 1] = t;
            }
            for (int r = 0; r < 3; ++r) {
                t = out.v[r][j];
                out.v[r][j] = out.v[r][j - 1];
                out.v[r][j - 1] = t;
            }
        }
    return true;
}

template <int Rows>
ARMS_FIXED_HD inline bool minimum_norm(const SvdN3<Rows> &svd, const double b[3], double *q,
                                       double relative_cutoff = Rows * DBL_EPSILON) {
    for (int i = 0; i < Rows; ++i)
        q[i] = 0.0;
    const double cutoff = relative_cutoff * svd.sigma[0];
    for (int j = 0; j < 3; ++j)
        if (svd.sigma[j] > cutoff) {
            double dot = 0.0;
            for (int r = 0; r < 3; ++r)
                dot += svd.v[r][j] * b[r];
            const double factor = dot / svd.sigma[j];
            for (int i = 0; i < Rows; ++i)
                q[i] += svd.u[i][j] * factor;
        }
    for (int i = 0; i < Rows; ++i)
        if (!finite(q[i]))
            return false;
    return true;
}

ARMS_FIXED_HD inline bool svd_transpose_3x4(const double M[12], Svd43 &out) {
    return svd_transpose_3xn<4>(M, out);
}

// Complete the thin U with the fourth column of its Householder QR Q.
ARMS_FIXED_HD inline bool householder_complement(const Svd43 &svd, double d[4]) {
    double a[4][3], reflect[3][4]{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 3; ++j)
            a[i][j] = svd.u[i][j];
    for (int k = 0; k < 3; ++k) {
        double v[4]{};
        for (int i = k; i < 4; ++i)
            v[i] = a[i][k];
        const double n = norm4(v);
        if (n == 0.0 || !finite(n))
            return false;
        v[k] += (v[k] >= 0.0 ? n : -n);
        const double vn = norm4(v);
        if (vn == 0.0 || !finite(vn))
            return false;
        for (int i = k; i < 4; ++i)
            reflect[k][i] = v[i] / vn;
        for (int j = k; j < 3; ++j) {
            double dot = 0.0;
            for (int i = k; i < 4; ++i)
                dot += reflect[k][i] * a[i][j];
            for (int i = k; i < 4; ++i)
                a[i][j] -= 2.0 * reflect[k][i] * dot;
        }
    }
    for (int i = 0; i < 4; ++i)
        d[i] = (i == 3 ? 1.0 : 0.0);
    for (int k = 2; k >= 0; --k) {
        double dot = 0.0;
        for (int i = k; i < 4; ++i)
            dot += reflect[k][i] * d[i];
        for (int i = k; i < 4; ++i)
            d[i] -= 2.0 * reflect[k][i] * dot;
    }
    const double n = norm4(d);
    if (!finite(n) || n == 0.0)
        return false;
    int pivot = 0;
    for (int i = 1; i < 4; ++i)
        if (absval(d[i]) > absval(d[pivot]))
            pivot = i;
    const double sign = d[pivot] >= 0.0 ? 1.0 : -1.0;
    for (int i = 0; i < 4; ++i)
        d[i] = sign * d[i] / n;
    return true;
}

struct MinimaxResult {
    double lambdas[17]{};
    int count = 0;
    int selected = -1;
};

ARMS_FIXED_HD inline void append_lambda(MinimaxResult &result, double value) {
    if (finite(value))
        result.lambdas[result.count++] = value;
}

ARMS_FIXED_HD inline bool minimize_eta(const double a[4], const double b[4], const double c[4],
                                       MinimaxResult &r) {
    r = MinimaxResult{};
    for (int i = 0; i < 4; ++i)
        if (!finite(a[i]) || !finite(b[i]) || !finite(c[i]))
            return false;
    append_lambda(r, 0.0);
    for (int i = 0; i < 4; ++i)
        if (absval(b[i]) > 1e-14) {
            const double value = -a[i] / b[i];
            if (!finite(value))
                return false;
            append_lambda(r, value);
        }
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j) {
            const double qa = b[i] * b[i] - b[j] * b[j];
            const double qb = 2.0 * (a[i] * b[i] - a[j] * b[j]);
            const double qc = a[i] * a[i] - a[j] * a[j] + c[i] - c[j];
            if (!finite(qa) || !finite(qb) || !finite(qc))
                return false;
            if (absval(qa) <= 1e-14) {
                if (absval(qb) > 1e-14) {
                    const double value = -qc / qb;
                    if (!finite(value))
                        return false;
                    append_lambda(r, value);
                }
                continue;
            }
            const double disc = qb * qb - 4.0 * qa * qc;
            if (!finite(disc))
                return false;
            if (disc < -1e-12)
                continue;
            const double root = ::sqrt(maximum(disc, 0.0));
            const double first = (-qb - root) / (2.0 * qa), second = (-qb + root) / (2.0 * qa);
            if (!finite(first) || !finite(second))
                return false;
            append_lambda(r, first);
            append_lambda(r, second);
        }
    double best = infinity_value();
    for (int k = 0; k < r.count; ++k) {
        double eta = 0.0;
        for (int i = 0; i < 4; ++i) {
            const double x = a[i] + r.lambdas[k] * b[i], value = x * x + c[i];
            if (!finite(value))
                return false;
            eta = maximum(eta, value);
        }
        if (r.selected < 0 || eta < best) {
            best = eta;
            r.selected = k;
        }
    }
    return finite(best);
}

ARMS_FIXED_HD inline bool valid_input(const ArmsFixedSteerInput &in) {
    for (int i = 0; i < 3; ++i)
        if (!finite(in.target[i]) || !finite(in.kinematics[i]))
            return false;
    for (int i = 0; i < 2; ++i)
        if (!finite(in.delta_rad[i]))
            return false;
    for (int i = 0; i < 4; ++i) {
        if (!finite(in.wheel_x_m[i]) || !finite(in.wheel_y_m[i]))
            return false;
    }
    return finite(in.effective_radius_m) && in.effective_radius_m > 0.0 &&
           finite(in.C_alpha_axle_N_per_rad) && in.C_alpha_axle_N_per_rad >= 0.0 && finite(in.mu) &&
           in.mu > 0.0 && finite(in.Fz_per_wheel_N) && in.Fz_per_wheel_N > 0.0 &&
           finite(in.min_abs_vx_mps) && in.min_abs_vx_mps > 0.0;
}

} // namespace fixed_steer

// For a full-rank 3-by-4 map, search its one-dimensional null space for
// the minimum peak tire utilization while maintaining Eq. (45) exactly.
ARMS_FIXED_HD inline void evaluate_fixed_steer_exact(const ArmsFixedSteerInput &in,
                                                     ArmsFixedSteerOutput &out) {
    using namespace fixed_steer;
    if (!valid_input(in)) {
        out.status = ARMS_FIXED_INVALID_INPUT;
        return;
    }
    const auto map = build_steer_map(in);
    out.status = ARMS_FIXED_NUMERICAL_FAILURE;
    const double limit = in.mu * in.Fz_per_wheel_N, torque_scale = in.effective_radius_m * limit;
    double radius = 0.0;
    for (int i = 0; i < 4; ++i)
        radius = maximum(radius, ::hypot(in.wheel_x_m[i], in.wheel_y_m[i]));
    const double scale[3] = {maximum(4.0 * limit, 1.0), maximum(4.0 * limit, 1.0),
                             maximum(4.0 * limit * radius, 1.0)};
    if (!finite(torque_scale) || torque_scale <= 0.0 || !finite(scale[2]) || !finite(scale[0]))
        return;
    const double *M = map.M;
    const double *offset = map.offset;
    const double *fy = map.fy;
    for (int i = 0; i < 4; ++i) {
        if (!finite(fy[i]) || !finite(map.alpha[i]))
            return;
    }
    double b[3];
    for (int r = 0; r < 3; ++r) {
        b[r] = in.target[r] - offset[r];
        if (!finite(b[r]))
            return;
    }
    for (int i = 0; i < 12; ++i)
        if (!finite(M[i]))
            return;
    Svd43 svd;
    if (!svd_transpose_3x4(M, svd))
        return;
    double q0[4], residual0[3], normalized[3];
    if (!minimum_norm(svd, b, q0))
        return;
    const double rank_tol = 4.0 * DBL_EPSILON * maximum(svd.sigma[0], 1.0);
    int rank = 0;
    for (int i = 0; i < 3; ++i)
        if (svd.sigma[i] > rank_tol)
            ++rank;
    for (int r = 0; r < 3; ++r) {
        double value = 0.0;
        for (int i = 0; i < 4; ++i)
            value += M[4 * r + i] * q0[i];
        residual0[r] = value - b[r];
        normalized[r] = residual0[r] / scale[r];
    }
    const double residual_norm = norm3(normalized);
    if (!finite(residual_norm))
        return;
    if (residual_norm > 1e-8) {
        out.status = ARMS_FIXED_NO_EXACT;
        return;
    }
    if (rank != 3) {
        out.status = ARMS_FIXED_NO_EXACT;
        return;
    }
    double direction[4];
    if (!householder_complement(svd, direction))
        return;
    double a[4], bd[4], c[4];
    for (int i = 0; i < 4; ++i) {
        a[i] = q0[i] / torque_scale;
        bd[i] = direction[i] / torque_scale;
        c[i] = (fy[i] / limit) * (fy[i] / limit);
    }
    MinimaxResult minimum;
    if (!minimize_eta(a, bd, c, minimum))
        return;
    double torque[4], eta[4], cg[3], residual[3], max_eta = 0.0;
    for (int i = 0; i < 4; ++i) {
        torque[i] = q0[i] + minimum.lambdas[minimum.selected] * direction[i];
        const double fx = torque[i] / in.effective_radius_m;
        eta[i] = ::hypot(fx, fy[i]) / limit;
        if (!finite(torque[i]) || !finite(eta[i]))
            return;
        max_eta = maximum(max_eta, eta[i]);
    }
    for (int r = 0; r < 3; ++r) {
        double value = 0.0;
        for (int i = 0; i < 4; ++i)
            value += M[4 * r + i] * torque[i];
        cg[r] = value + offset[r];
        residual[r] = cg[r] - in.target[r];
        if (!finite(cg[r]) || !finite(residual[r]))
            return;
    }
    for (int i = 0; i < 4; ++i)
        out.torque_Nm[i] = torque[i];
    for (int r = 0; r < 3; ++r)
        out.residual[r] = residual[r];
    out.max_eta = max_eta;
    out.status = ARMS_FIXED_VALID;
}
} // namespace arms
