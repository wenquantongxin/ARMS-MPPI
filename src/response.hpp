// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "arms_mppi/controller.h"
#include "dynamics/rollout.hpp"
#include <cfloat>
namespace arms {
namespace controller {
using namespace rollout;
#define CTRL_HD ARMS_ROLLOUT_HD
template <int R, int C>
CTRL_HD bool svd(const double (&input)[R][C], double (&a)[R][C], double (&v)[C][C], double (&s)[C]) {
    double scale = 0.;
    for (int i = 0; i < R; ++i)
        for (int j = 0; j < C; ++j)
            scale = std::max(scale, std::abs(input[i][j]));
    for (int i = 0; i < C; ++i)
        for (int j = 0; j < C; ++j)
            v[i][j] = i == j ? 1. : 0.;
    for (int i = 0; i < R; ++i)
        for (int j = 0; j < C; ++j)
            a[i][j] = scale ? input[i][j] / scale : 0.;
    bool done = false;
    for (int sweep = 0; sweep < 128; ++sweep) {
        bool changed = false;
        for (int p = 0; p < C; ++p)
            for (int q = p + 1; q < C; ++q) {
                double np = 0, nq = 0;
                for (int i = 0; i < R; ++i) {
                    np = std::hypot(np, a[i][p]);
                    nq = std::hypot(nq, a[i][q]);
                }
                if (np < DBL_MIN || nq < DBL_MIN)
                    continue;
                double corr = 0;
                for (int i = 0; i < R; ++i)
                    corr += (a[i][p] / np) * (a[i][q] / nq);
                if (std::abs(corr) <= 2 * DBL_EPSILON)
                    continue;
                const double mx = std::max(np, nq), ap = np / mx, aq = nq / mx, off = corr * ap * aq;
                if (off == 0.)
                    continue;
                const double z = (aq * aq - ap * ap) / (2 * off);
                const double t = std::copysign(1., z) / (std::abs(z) + std::hypot(1., z));
                const double c = 1 / std::hypot(1., t), sn = t * c;
                for (int i = 0; i < R; ++i) {
                    double x = a[i][p], y = a[i][q];
                    a[i][p] = c * x - sn * y;
                    a[i][q] = sn * x + c * y;
                }
                for (int i = 0; i < C; ++i) {
                    double x = v[i][p], y = v[i][q];
                    v[i][p] = c * x - sn * y;
                    v[i][q] = sn * x + c * y;
                }
                changed = true;
            }
        if (!changed) {
            done = true;
            break;
        }
    }
    for (int j = 0; j < C; ++j) {
        s[j] = 0;
        for (int i = 0; i < R; ++i)
            s[j] = std::hypot(s[j], a[i][j]);
    }
    for (int p = 0; p < C; ++p) {
        int q = p;
        for (int j = p + 1; j < C; ++j)
            if (s[j] > s[q])
                q = j;
        if (q != p) {
            double t = s[p];
            s[p] = s[q];
            s[q] = t;
            for (int i = 0; i < R; ++i) {
                t = a[i][p];
                a[i][p] = a[i][q];
                a[i][q] = t;
            }
            for (int i = 0; i < C; ++i) {
                t = v[i][p];
                v[i][p] = v[i][q];
                v[i][q] = t;
            }
        }
        for (int i = 0; i < R; ++i)
            a[i][p] *= scale;
        s[p] *= scale;
    }
    return done && all_finite(s, C);
}
CTRL_HD void canonical(double a[6][6], int n) {
    for (int j = 0; j < n; ++j) {
        double maximum = 0;
        for (int i = 0; i < 6; ++i)
            maximum = std::max(maximum, std::abs(a[i][j]));
        int pivot = 0;
        while (pivot < 5 && std::abs(a[pivot][j]) < maximum * (1. - 64. * DBL_EPSILON))
            ++pivot;
        if (a[pivot][j] < 0)
            for (int i = 0; i < 6; ++i)
                a[i][j] = -a[i][j];
    }
}
// Complete Householder QR, using the same reflector sign convention as DGEQRF.
CTRL_HD void qr(const double input[6][6], int cols, double q[6][6]) {
    double r[6][6];
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) {
            r[i][j] = input[i][j];
            q[i][j] = i == j ? 1. : 0.;
        }
    for (int k = 0; k < std::min(cols, 6); ++k) {
        double n = 0;
        for (int i = k + 1; i < 6; ++i)
            n = std::hypot(n, r[i][k]);
        if (n == 0.)
            continue;
        const double alpha = r[k][k], beta = -std::copysign(std::hypot(alpha, n), alpha),
                     tau = (beta - alpha) / beta;
        double v[6] = {};
        v[k] = 1;
        for (int i = k + 1; i < 6; ++i)
            v[i] = r[i][k] / (alpha - beta);
        for (int j = k; j < cols; ++j) {
            double d = 0;
            for (int i = k; i < 6; ++i)
                d += v[i] * r[i][j];
            for (int i = k; i < 6; ++i)
                r[i][j] -= tau * v[i] * d;
        }
        for (int i = 0; i < 6; ++i) {
            double d = 0;
            for (int j = k; j < 6; ++j)
                d += q[i][j] * v[j];
            for (int j = k; j < 6; ++j)
                q[i][j] -= tau * d * v[j];
        }
    }
}
CTRL_HD bool eigen6(double a[6][6], double v[6][6], double ev[6]) {
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            v[i][j] = i == j ? 1. : 0.;
    bool done = false;
    for (int sweep = 0; sweep < 96; ++sweep) {
        bool changed = false;
        for (int p = 0; p < 6; ++p)
            for (int q = p + 1; q < 6; ++q) {
                double off = a[p][q];
                if (std::abs(off) <=
                        DBL_EPSILON * std::sqrt(std::abs(a[p][p])) * std::sqrt(std::abs(a[q][q])) ||
                    off == 0.)
                    continue;
                const double z = (a[q][q] - a[p][p]) / (2 * off),
                             t = std::copysign(1., z) / (std::abs(z) + std::hypot(1., z));
                const double c = 1 / std::hypot(1., t), s = t * c;
                a[p][p] -= t * off;
                a[q][q] += t * off;
                a[p][q] = a[q][p] = 0.;
                for (int k = 0; k < 6; ++k) {
                    if (k != p && k != q) {
                        double x = a[k][p], y = a[k][q];
                        a[k][p] = a[p][k] = c * x - s * y;
                        a[k][q] = a[q][k] = s * x + c * y;
                    }
                    double x = v[k][p], y = v[k][q];
                    v[k][p] = c * x - s * y;
                    v[k][q] = s * x + c * y;
                }
                changed = true;
            }
        if (!changed) {
            done = true;
            break;
        }
    }
    for (int i = 0; i < 6; ++i)
        ev[i] = a[i][i];
    for (int p = 0; p < 6; ++p) {
        int q = p;
        for (int j = p + 1; j < 6; ++j)
            if (ev[j] > ev[q])
                q = j;
        if (p != q) {
            double t = ev[p];
            ev[p] = ev[q];
            ev[q] = t;
            for (int i = 0; i < 6; ++i) {
                t = v[i][p];
                v[i][p] = v[i][q];
                v[i][q] = t;
            }
        }
    }
    return done && all_finite(ev, 6);
}
struct Response {
    double m[9][6], h[4][6];
    bool valid;
};

// Eqs. (33)–(41). The same six lateral-force and yaw-moment inputs drive both maps.
CTRL_HD Response response(const Array<double, 18> &X, const ArmsRolloutConfig &c) {
    Response out{};
    Array<double, 9> q{}, dq{}, zero{}, mu{};
    for (int i = 0; i < 9; ++i) {
        q[i] = X[i];
        dq[i] = X[i + 9];
    }
    Array<double, 4> phi{};
    Array<Array<double, 9>, 4> A{}, dA{};
    constraints(q, dq, c.Lh, phi, A, dA);
    Array<Array<double, 4>, 9> mit{};
    Array<Array<double, 4>, 4> G{};
    schur_terms(zero, A, c.mass, c.Izz, mu, mit, G);
    SchurFactor f(G);
    if (!f.valid || f.reciprocal < c.rcond_min)
        return out;
    for (int col = 0; col < 6; ++col) {
        int car = col / 2;
        Array<double, 9> ub{}, uw{};
        ub[3 * car + 1 + col % 2] = 1.;
        body_to_world_control(ub, X, uw);
        for (int i = 0; i < 9; ++i)
            mu[i] = uw[i] / (i % 3 == 2 ? c.Izz : c.mass);
        Array<double, 4> b{}, lambda{};
        for (int r = 0; r < 4; ++r)
            for (int i = 0; i < 9; ++i)
                b[r] += A[r][i] * mu[i];
        if (!f.solve(b, lambda))
            return out;
        for (int r = 0; r < 4; ++r)
            out.h[r][col] = -lambda[r];
        for (int i = 0; i < 9; ++i) {
            out.m[i][col] = mu[i];
            for (int r = 0; r < 4; ++r)
                out.m[i][col] -= mit[i][r] * lambda[r];
        }
    }
    out.valid = true;
    return out;
}
struct Basis {
    double m[9][6], h[4][6], motion[6][6], null[6][6], singular[6], mu[6];
    int rank, nullity, svd_rank, valid;
};

// Eqs. (54)–(59). Split motion and load-adjustment directions using the gain ratio.
// MSS-MPPI uses only the singular vectors of the motion response.
CTRL_HD Basis basis(const Response &raw, const ArmsControllerConfig &c, const double scales[6]) {
    Basis b{};
    if (!raw.valid)
        return b;
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 6; ++j)
            b.m[i][j] = raw.m[i][j] * scales[j] / c.motion_scales[i];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 6; ++j)
            b.h[i][j] = raw.h[i][j] * scales[j];
    double a[9][6], v[6][6];
    if (!svd(b.m, a, v, b.singular))
        return b;
    canonical(v, 6);
    double tol = b.singular[0] > 0 ? 1e-6 * b.singular[0] : 1e-6;
    for (double x : b.singular)
        if (x > tol)
            ++b.svd_rank;
    if (c.decomposition == 0) {
        b.rank = b.svd_rank;
        b.nullity = 6 - b.rank;
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < b.rank; ++j)
                b.motion[i][j] = v[i][j];
            for (int j = 0; j < b.nullity; ++j)
                b.null[i][j] = v[i][j + b.rank];
        }
    } else {
        double H[6][6] = {}, L[6][6] = {}, B[6][6] = {}, inv[6][6] = {};
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j) {
                for (int k = 0; k < 4; ++k)
                    H[i][j] += (b.h[k][i] / c.force_ref) * (b.h[k][j] / c.force_ref);
                for (int k = 0; k < 9; ++k)
                    B[i][j] += b.m[k][i] * b.m[k][j];
                if (i == j)
                    B[i][j] += c.regularization;
            }
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j <= i; ++j) {
                double x = B[i][j];
                for (int k = 0; k < j; ++k)
                    x -= L[i][k] * L[j][k];
                if (i == j) {
                    if (!(x > 0))
                        return b;
                    L[i][j] = std::sqrt(x);
                } else
                    L[i][j] = x / L[j][j];
            }
        for (int col = 0; col < 6; ++col)
            for (int i = 0; i < 6; ++i) {
                double x = i == col ? 1. : 0.;
                for (int j = 0; j < i; ++j)
                    x -= L[i][j] * inv[j][col];
                inv[i][col] = x / L[i][i];
            }
        double tmp[6][6] = {}, C[6][6] = {}, ev[6][6];
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                for (int k = 0; k < 6; ++k)
                    tmp[i][j] += inv[i][k] * H[k][j];
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                for (int k = 0; k < 6; ++k)
                    C[i][j] += tmp[i][k] * inv[j][k];
        for (int i = 0; i < 6; ++i)
            for (int j = i + 1; j < 6; ++j)
                C[i][j] = C[j][i] = .5 * (C[i][j] + C[j][i]);
        if (!eigen6(C, ev, b.mu))
            return b;
        double vec[6][6] = {};
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                for (int k = 0; k < 6; ++k)
                    vec[i][j] += inv[k][i] * ev[k][j];
        for (int j = 0; j < 6; ++j) {
            double n = 0;
            for (int i = 0; i < 6; ++i)
                n = std::hypot(n, vec[i][j]);
            if (n)
                for (int i = 0; i < 6; ++i)
                    vec[i][j] /= n;
        }
        canonical(vec, 6);
        int count = 0;
        for (double x : b.mu)
            if (std::sqrt(std::max(x, 0.)) > std::sqrt(std::max(c.mu_threshold, 0.)))
                ++count;
        b.nullity = std::max(0, std::min(5, std::min(std::max(c.max_nullity, 6 - b.svd_rank),
                                                     std::max(6 - b.svd_rank, count))));
        b.rank = 6 - b.nullity;
        if (b.nullity) {
            double q[6][6], first[6][6] = {}, full[6][6];
            qr(vec, b.nullity, q);
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j)
                    first[i][j] = j < b.nullity ? q[i][j] : (i == j - b.nullity ? 1. : 0.);
            qr(first, 6, full);
            for (int i = 0; i < 6; ++i) {
                for (int j = 0; j < b.nullity; ++j)
                    b.null[i][j] = full[i][j];
                for (int j = 0; j < b.rank; ++j)
                    b.motion[i][j] = full[i][j + b.nullity];
            }
        } else
            for (int i = 0; i < 6; ++i)
                b.motion[i][i] = 1.;
        canonical(b.motion, b.rank);
        canonical(b.null, b.nullity);
    }
    b.valid = 1;
    return b;
}
struct Per {
    double u[9], before, unconstrained, after, motion;
    int applied, valid;
};
struct PerProposal {
    double coef[6]{}, A[6][6]{}, lambda[4]{}, lo = -inf(), hi = inf();
    double before = nan(), unconstrained = nan();
    int valid = 0, count = 0;
};

// Eqs. (61)–(63). Solve the first-step load redistribution in the reserved subspace.
CTRL_HD PerProposal per_proposal(const Array<double, 18> &X, const double u[9],
                                 const ArmsControllerConfig &c, const Basis &b) {
    PerProposal p;
    if (!b.valid)
        return p;
    p.valid = 1;
    if (!b.nullity)
        return p;
    Array<double, 9> ub{}, uw{};
    for (int i = 0; i < 9; ++i)
        ub[i] = u[i];
    body_to_world_control(ub, X, uw);
    auto dyn = continuous_dynamics(X, uw, c.rollout);
    if (!dyn.valid)
        return p;
    double A[6][6] = {}, at[6][6], v[6][6], s[6], coef[6] = {};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < b.nullity; ++j)
            for (int k = 0; k < 6; ++k)
                A[i][j] += b.h[i][k] * b.null[k][j];
    if (!svd(A, at, v, s)) {
        p.valid = 0;
        return p;
    }
    for (int k = 0; k < 6; ++k)
        if (s[k] > 1e-15 * s[0]) {
            double z = 0;
            for (int i = 0; i < 4; ++i)
                z -= at[i][k] * dyn.lambda_phys[i];
            z /= s[k] * s[k];
            for (int j = 0; j < b.nullity; ++j)
                coef[j] += v[j][k] * z;
        }
    p.before = 0;
    for (double x : dyn.lambda_phys)
        p.before += x * x;
    p.before = std::sqrt(p.before);
    p.unconstrained = 0;
    for (int i = 0; i < 4; ++i) {
        double x = dyn.lambda_phys[i];
        for (int j = 0; j < b.nullity; ++j)
            x += A[i][j] * coef[j];
        p.unconstrained += x * x;
    }
    p.unconstrained = std::sqrt(p.unconstrained);
    double lo = -inf(), hi = inf();
    if (b.nullity == 1)
        for (int j = 0; j < 6; ++j) {
            int row = 3 * (j / 2) + 1 + j % 2;
            double bound =
                j % 2
                    ? c.rollout.Mzmax
                    : std::sqrt(std::max(0., c.rollout.Fmax * c.rollout.Fmax - u[row - 1] * u[row - 1]));
            bound /= c.rollout.control_scales[j];
            double offset = u[row] / c.rollout.control_scales[j], slope = b.null[j][0];
            if (std::abs(slope) <= 1e-15) {
                if (std::abs(offset) > bound) {
                    lo = 1;
                    hi = 0;
                    break;
                }
            } else {
                double x = (-bound - offset) / slope, y = (bound - offset) / slope;
                lo = std::max(lo, std::min(x, y));
                hi = std::min(hi, std::max(x, y));
            }
        }
    p.lo = lo;
    p.hi = hi;
    p.count = b.nullity == 1 ? (lo <= hi ? 5 : 2) : 103;
    for (int i = 0; i < 6; ++i) {
        p.coef[i] = coef[i];
        for (int j = 0; j < 6; ++j)
            p.A[i][j] = A[i][j];
    }
    for (int i = 0; i < 4; ++i)
        p.lambda[i] = dyn.lambda_phys[i];
    return p;
}
CTRL_HD bool per_candidate(const PerProposal &p, const double u[9], const ArmsControllerConfig &c,
                           const Basis &b, int n, Array<double, 9> &cand, double &score,
                           double &motion) {
    if (n < 0 || n >= p.count)
        return false;
    double cc[6] = {};
    if (n)
        for (int j = 0; j < b.nullity; ++j)
            cc[j] = p.coef[j];
    if (b.nullity == 1) {
        if (n == 2)
            cc[0] = clamp(p.coef[0], p.lo, p.hi);
        if (n == 3)
            cc[0] = p.lo;
        if (n == 4)
            cc[0] = p.hi;
    } else if (n >= 2)
        for (int j = 0; j < b.nullity; ++j)
            cc[j] *= (n == 102 ? 0. : 1. - .01 * (n - 2));
    for (int i = 0; i < 9; ++i)
        cand[i] = u[i];
    if (n)
        for (int i = 0; i < 6; ++i) {
            double z = 0;
            for (int j = 0; j < b.nullity; ++j)
                z += b.null[i][j] * cc[j];
            int r = 3 * (i / 2) + 1 + i % 2;
            cand[r] = (u[r] / c.rollout.control_scales[i] + z) * c.rollout.control_scales[i];
        }
    if (!control_diag(cand, c.rollout).valid)
        return false;
    score = 0;
    for (int i = 0; i < 4; ++i) {
        double x = p.lambda[i];
        for (int j = 0; j < b.nullity; ++j)
            x += p.A[i][j] * cc[j];
        score += x * x;
    }
    score = std::sqrt(score);
    motion = 0;
    for (int i = 0; i < 9; ++i) {
        double x = 0;
        for (int k = 0; k < 6; ++k) {
            double z = 0;
            for (int j = 0; j < b.nullity; ++j)
                z += b.null[k][j] * cc[j];
            x += b.m[i][k] * z;
        }
        motion += x * x;
    }
    motion = std::sqrt(motion);
    return true;
}
CTRL_HD Per redistribute(const Array<double, 18> &X, const double u[9], const ArmsControllerConfig &c,
                         const Basis &b) {
    Per p{};
    for (int i = 0; i < 9; ++i)
        p.u[i] = u[i];
    p.before = p.after = p.unconstrained = nan();
    const auto proposal = per_proposal(X, u, c, b);
    p.valid = proposal.valid;
    if (!p.valid || !proposal.count)
        return p;
    p.before = p.after = proposal.before;
    p.unconstrained = proposal.unconstrained;
    for (int n = 1; n < proposal.count; ++n) {
        Array<double, 9> cand{};
        double score, motion;
        if (per_candidate(proposal, u, c, b, n, cand, score, motion) && score < p.after) {
            p.after = score;
            p.motion = motion;
            for (int i = 0; i < 9; ++i)
                p.u[i] = cand[i];
        }
    }
    p.applied = p.after < p.before - 1e-9;
    return p;
}
} // namespace controller
} // namespace arms
