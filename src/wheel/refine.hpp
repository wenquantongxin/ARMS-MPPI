// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "scipy/lbfgsb.hpp"

namespace arms {
struct RefinementInfo {
    int status = 0, iterations = 0, evaluations = 0;
};
// One L-BFGS-B workspace in shared memory per steering seed.
struct RefinementWorkspace {
    double x[2]{}, l[2]{}, u[2]{}, g[2]{}, wa[1230]{}, dsave[29]{}, f = 0;
    int index[2]{}, n = 0, nbd[2]{2, 2}, iwa[6]{}, task[2]{}, ln_task[2]{};
    int lsave[4]{}, isave[44]{};
    bool cached = false;
    double angles[2]{}, last[2]{}, cached_f = 0, cached_g[2]{};
    double points[3][2]{}, dx[2]{}, values[3]{};
    int request = 0;
    RefinementInfo info{};
};
ARMS_FIXED_HD inline void refinement_begin(RefinementWorkspace &w, const double angles[2],
                                           const double lo[2], const double hi[2]) {
    w = RefinementWorkspace{};
    for (int i = 0; i < 2; ++i) {
        w.angles[i] = angles[i];
        if (lo[i] != hi[i]) {
            int j = w.n++;
            w.index[j] = i;
            w.x[j] = angles[i];
            w.l[j] = lo[i];
            w.u[j] = hi[i];
        } else
            w.angles[i] = lo[i];
    }
}
// >0: number of f/finite-difference points; 0: finished; -1: numerical failure.
ARMS_FIXED_HD inline int refinement_request(RefinementWorkspace &w) {
    if (!w.n)
        return w.request = 0;
    for (;;) {
        lbfgsb::setulb(w.n, 10, w.x, w.l, w.u, w.nbd, &w.f, w.g, 1e-10 / DBL_EPSILON, 1e-5, w.wa, w.iwa,
                       w.task, w.lsave, w.isave, w.dsave, 20, w.ln_task);
        if (w.task[0] == 3) {
            bool same = w.cached;
            for (int j = 0; j < w.n; ++j)
                if (w.x[j] != w.last[j])
                    same = false;
            if (same) {
                w.f = w.cached_f;
                for (int j = 0; j < w.n; ++j)
                    w.g[j] = w.cached_g[j];
                continue;
            }
            for (int j = 0; j < w.n; ++j)
                w.angles[w.index[j]] = w.x[j];
            for (int p = 0; p <= w.n; ++p)
                for (int k = 0; k < 2; ++k)
                    w.points[p][k] = w.angles[k];
            for (int j = 0; j < w.n; ++j) {
                double h = 1e-8, lower = w.x[j] - w.l[j], upper = w.u[j] - w.x[j];
                if (w.x[j] + h > w.u[j]) {
                    if (h <= lower)
                        h = -h;
                    else
                        h = upper >= lower ? upper : -lower;
                }
                w.points[j + 1][w.index[j]] = w.x[j] + h;
                w.dx[j] = w.points[j + 1][w.index[j]] - w.x[j];
                if (w.dx[j] == 0)
                    return w.request = -1;
            }
            return w.request = 1 + w.n;
        } else if (w.task[0] == 1) {
            ++w.info.iterations;
            if (w.info.iterations >= 80) {
                w.task[0] = 5;
                w.task[1] = 504;
            } else if (w.info.evaluations > 15000) {
                w.task[0] = 5;
                w.task[1] = 502;
            }
        } else
            break;
    }
    for (int j = 0; j < w.n; ++j) {
        w.angles[w.index[j]] = w.x[j];
        if (!fixed_steer::finite(w.x[j]))
            return w.request = -1;
    }
    return w.request = 0;
}
ARMS_FIXED_HD inline bool refinement_accept(RefinementWorkspace &w) {
    w.f = w.values[0];
    if (!fixed_steer::finite(w.f))
        return false;
    for (int j = 0; j < w.n; ++j) {
        w.g[j] = (w.values[j + 1] - w.f) / w.dx[j];
        if (!fixed_steer::finite(w.g[j]))
            return false;
    }
    w.cached = true;
    w.cached_f = w.f;
    for (int j = 0; j < w.n; ++j) {
        w.last[j] = w.x[j];
        w.cached_g[j] = w.g[j];
    }
    return true;
}
} // namespace arms
