// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "wheel/fixed_steer.hpp"

namespace arms {
namespace small_linalg {
ARMS_FIXED_HD inline void dcopy_(const int *n, const double *x, const int *ix, double *y,
                                 const int *iy) {
    for (int i = 0; i < *n; ++i)
        y[i * (*iy)] = x[i * (*ix)];
}
ARMS_FIXED_HD inline void dscal_(const int *n, const double *a, double *x, const int *ix) {
    for (int i = 0; i < *n; ++i)
        x[i * (*ix)] *= *a;
}
ARMS_FIXED_HD inline double ddot_(const int *n, const double *x, const int *ix, const double *y,
                                  const int *iy) {
    double s = 0;
    for (int i = 0; i < *n; ++i)
        s += x[i * (*ix)] * y[i * (*iy)];
    return s;
}
ARMS_FIXED_HD inline void daxpy_(const int *n, const double *a, const double *x, const int *ix,
                                 double *y, const int *iy) {
    for (int i = 0; i < *n; ++i)
        y[i * (*iy)] += *a * x[i * (*ix)];
}
ARMS_FIXED_HD inline double dnrm2_(const int *n, const double *x, const int *ix) {
    double s = 0;
    for (int i = 0; i < *n; ++i)
        s = ::hypot(s, x[i * (*ix)]);
    return s;
}
// Column-major upper-triangle kernels used by L-BFGS-B (at most 20 x 20).
ARMS_FIXED_HD inline void dpotrf_(const char *u, const int *n, double *a, const int *ld, int *info) {
    *info = 0;
    if (*u != 'U') {
        *info = -1;
        return;
    }
    for (int j = 0; j < *n; ++j) {
        double d = a[j + j * (*ld)];
        for (int k = 0; k < j; ++k)
            d -= a[k + j * (*ld)] * a[k + j * (*ld)];
        if (!(d > 0)) {
            *info = j + 1;
            return;
        }
        a[j + j * (*ld)] = ::sqrt(d);
        for (int c = j + 1; c < *n; ++c) {
            double v = a[j + c * (*ld)];
            for (int k = 0; k < j; ++k)
                v -= a[k + j * (*ld)] * a[k + c * (*ld)];
            a[j + c * (*ld)] = v / a[j + j * (*ld)];
        }
    }
}
ARMS_FIXED_HD inline void dtrtrs_(const char *u, const char *trans, const char *diag, const int *n,
                                  const int *nrhs, const double *a, const int *ld, double *b,
                                  const int *ldb, int *info) {
    *info = 0;
    if (*u != 'U') {
        *info = -1;
        return;
    }
    for (int i = 0; i < *n; ++i)
        if (*diag != 'U' && a[i + i * (*ld)] == 0) {
            *info = i + 1;
            return;
        }
    for (int r = 0; r < *nrhs; ++r)
        for (int k = 0; k < *n; ++k) {
            int i = *trans == 'N' ? *n - 1 - k : k;
            double s = b[i + r * (*ldb)];
            if (*trans == 'N')
                for (int j = i + 1; j < *n; ++j)
                    s -= a[i + j * (*ld)] * b[j + r * (*ldb)];
            else
                for (int j = 0; j < i; ++j)
                    s -= a[j + i * (*ld)] * b[j + r * (*ldb)];
            b[i + r * (*ldb)] = *diag == 'U' ? s : s / a[i + i * (*ld)];
        }
}
} // namespace small_linalg
} // namespace arms
