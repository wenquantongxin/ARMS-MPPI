#pragma once
#include "wheel/small_linalg.hpp"

// Dense, bounded 3 x n (n <= 4) path adapted from SciPy 1.15.2
// optimize/_lsq/{trf_linear,common}.py. BSD-3-Clause; copyright and terms
// are reproduced in lbfgsb.hpp and THIRD_PARTY_NOTICES.md. No LSMR path.
namespace arms {
namespace wheel_trf {
using fixed_steer::finite;
ARMS_FIXED_HD inline double minv(double a, double b) { return a < b ? a : b; }
ARMS_FIXED_HD inline double maxv(double a, double b) { return a > b ? a : b; }
ARMS_FIXED_HD inline bool inside(int n, const double *x, const double *lo,
                                const double *hi) {
  for (int i = 0; i < n; ++i)
    if (x[i] < lo[i] || x[i] > hi[i])
      return false;
  return true;
}
ARMS_FIXED_HD inline void strict(int n, double *x, const double *lo,
                                const double *hi, double step) {
  for (int i = 0; i < n; ++i) {
    double l = x[i] - lo[i], u = hi[i] - x[i];
    int active = 0;
    if (step == 0) {
      if (x[i] <= lo[i])
        active = -1;
      if (x[i] >= hi[i])
        active = 1;
    } else {
      if (l <= minv(u, step * maxv(1, ::fabs(lo[i]))))
        active = -1;
      if (u <= minv(l, step * maxv(1, ::fabs(hi[i]))))
        active = 1;
    }
    if (active == -1)
      x[i] = step == 0 ? ::nextafter(lo[i], hi[i])
                       : lo[i] + step * maxv(1, ::fabs(lo[i]));
    if (active == 1)
      x[i] = step == 0 ? ::nextafter(hi[i], lo[i])
                       : hi[i] - step * maxv(1, ::fabs(hi[i]));
    if (x[i] < lo[i] || x[i] > hi[i])
      x[i] = 0.5 * (lo[i] + hi[i]);
  }
}
ARMS_FIXED_HD inline void reflect(int n, double *x, const double *lo,
                                 const double *hi) {
  if (inside(n, x, lo, hi))
    return;
  for (int i = 0; i < n; ++i) {
    double width = hi[i] - lo[i], t = ::fmod(x[i] - lo[i], 2 * width);
    if (t < 0)
      t += 2 * width;
    x[i] = lo[i] + minv(t, 2 * width - t);
  }
}
ARMS_FIXED_HD inline double bound_step(int n, const double *x, const double *p,
                                      const double *lo, const double *hi,
                                      int *hits = nullptr) {
  double steps[4], s = fixed_steer::infinity_value();
  for (int i = 0; i < n; ++i) {
    steps[i] = p[i] == 0 ? fixed_steer::infinity_value()
                         : maxv((lo[i] - x[i]) / p[i], (hi[i] - x[i]) / p[i]);
    s = minv(s, steps[i]);
  }
  if (hits)
    for (int i = 0; i < n; ++i)
      hits[i] = steps[i] == s ? (p[i] > 0 ? 1 : (p[i] < 0 ? -1 : 0)) : 0;
  return s;
}
ARMS_FIXED_HD inline void line_quadratic(int n, const double A[3][4],
                                        const double *g, const double *d,
                                        const double *s, const double *s0,
                                        double &a, double &b, double &c) {
  a = b = c = 0;
  double v[3]{}, u[3]{};
  for (int r = 0; r < 3; ++r)
    for (int i = 0; i < n; ++i) {
      v[r] += A[r][i] * s[i];
      if (s0)
        u[r] += A[r][i] * s0[i];
    }
  for (int r = 0; r < 3; ++r) {
    a += v[r] * v[r];
    if (s0) {
      b += u[r] * v[r];
      c += 0.5 * u[r] * u[r];
    }
  }
  for (int i = 0; i < n; ++i) {
    a += d[i] * s[i] * s[i];
    b += g[i] * s[i];
    if (s0) {
      b += s0[i] * d[i] * s[i];
      c += g[i] * s0[i] + 0.5 * s0[i] * d[i] * s0[i];
    }
  }
  a *= 0.5;
}
ARMS_FIXED_HD inline double quadratic(int n, const double A[3][4],
                                     const double *g, const double *d,
                                     const double *s) {
  double a, b, c;
  line_quadratic(n, A, g, d, s, nullptr, a, b, c);
  return a + b;
}
ARMS_FIXED_HD inline double minimize_line(double a, double b, double lo,
                                         double hi, double c, double &value) {
  double t[3]{lo, hi, 0};
  int count = 2;
  if (a != 0) {
    double q = -0.5 * b / a;
    if (lo < q && q < hi)
      t[count++] = q;
  }
  int best = 0;
  value = t[0] * (a * t[0] + b) + c;
  for (int i = 1; i < count; ++i) {
    double v = t[i] * (a * t[i] + b) + c;
    if (v < value) {
      value = v;
      best = i;
    }
  }
  return t[best];
}
// Householder QR with column pivoting; Q^T is explicitly small (3 x 3).
ARMS_FIXED_HD inline void qr(int n, const double A[3][4], double R[4][4],
                            double QT[3][3], int perm[4]) {
  for (int i = 0; i < 3; ++i) {
    QT[i][i] = 1;
    for (int j = 0; j < n; ++j)
      R[i][j] = A[i][j];
  }
  for (int j = 0; j < n; ++j)
    perm[j] = j;
  for (int k = 0; k < 3 && k < n; ++k) {
    int pivot = k;
    double largest = -1;
    for (int j = k; j < n; ++j) {
      double z = 0;
      for (int i = k; i < 3; ++i)
        z = ::hypot(z, R[i][j]);
      if (z > largest) {
        largest = z;
        pivot = j;
      }
    }
    if (pivot != k) {
      int t = perm[k];
      perm[k] = perm[pivot];
      perm[pivot] = t;
      for (int i = 0; i < 3; ++i) {
        double z = R[i][k];
        R[i][k] = R[i][pivot];
        R[i][pivot] = z;
      }
    }
    double norm = 0;
    for (int i = k; i < 3; ++i)
      norm = ::hypot(norm, R[i][k]);
    if (norm == 0 || k == 2)
      continue;
    double beta = -::copysign(norm, R[k][k]), tau = (beta - R[k][k]) / beta,
           v[3]{};
    v[k] = 1;
    for (int i = k + 1; i < 3; ++i)
      v[i] = R[i][k] / (R[k][k] - beta);
    for (int j = k + 1; j < n; ++j) {
      double dot = 0;
      for (int i = k; i < 3; ++i)
        dot += v[i] * R[i][j];
      for (int i = k; i < 3; ++i)
        R[i][j] -= tau * v[i] * dot;
    }
    for (int j = 0; j < 3; ++j) {
      double dot = 0;
      for (int i = k; i < 3; ++i)
        dot += v[i] * QT[i][j];
      for (int i = k; i < 3; ++i)
        QT[i][j] -= tau * v[i] * dot;
    }
    R[k][k] = beta;
    for (int i = k + 1; i < 3; ++i)
      R[i][k] = 0;
  }
}
ARMS_FIXED_HD inline bool regularized(int n, const double R[4][4],
                                     const int *perm, const double *d,
                                     const double *root, const double *rhs,
                                     double *out) {
  double U[4][4]{}, v[4]{};
  for (int i = 0; i < n; ++i) {
    v[i] = rhs[i];
    for (int j = i; j < n; ++j)
      U[i][j] = R[i][j] * d[perm[j]];
    out[i] = 0;
  }
  for (int k = 0; k < n; ++k) {
    double row[4]{}, y = 0;
    row[k] = root[perm[k]];
    for (int j = k; j < n; ++j)
      if (row[j] != 0) {
        double a = U[j][j], b = row[j], r = ::hypot(a, b);
        r = ::copysign(r, a == 0 ? b : a);
        double cs = a / r, sn = b / r;
        for (int c = j; c < n; ++c) {
          double t = cs * U[j][c] + sn * row[c];
          row[c] = -sn * U[j][c] + cs * row[c];
          U[j][c] = t;
        }
        double t = cs * v[j] + sn * y;
        y = -sn * v[j] + cs * y;
        v[j] = t;
      }
  }
  double largest = 0;
  for (int i = 0; i < n; ++i)
    largest = maxv(largest, ::fabs(U[i][i]));
  double cutoff = DBL_EPSILON * maxv(3, n) * largest, z[4]{};
  for (int i = n - 1; i >= 0; --i)
    if (::fabs(U[i][i]) > cutoff) {
      double b = v[i];
      for (int j = i + 1; j < n; ++j)
        b -= U[i][j] * z[j];
      z[i] = b / U[i][i];
    }
  for (int i = 0; i < n; ++i) {
    out[perm[i]] = z[i];
    if (!finite(z[i]))
      return false;
  }
  return true;
}
ARMS_FIXED_HD inline void select_step(int n, const double *x,
                                     const double A[3][4], const double *gh,
                                     const double *ch, double *p, double *ph,
                                     const double *d, const double *lo,
                                     const double *hi, double theta) {
  double trial[4];
  for (int i = 0; i < n; ++i)
    trial[i] = x[i] + p[i];
  if (inside(n, trial, lo, hi))
    return;
  int hits[4];
  double stride = bound_step(n, x, p, lo, hi, hits), rh[4], r[4], xb[4];
  for (int i = 0; i < n; ++i) {
    rh[i] = hits[i] ? -ph[i] : ph[i];
    r[i] = d[i] * rh[i];
    p[i] *= stride;
    ph[i] *= stride;
    xb[i] = x[i] + p[i];
  }
  double ru = bound_step(n, xb, r, lo, hi), rl = (1 - theta) * ru;
  ru *= theta;
  double rv = fixed_steer::infinity_value(), a, b, c;
  if (ru > 0) {
    line_quadratic(n, A, gh, ch, rh, ph, a, b, c);
    double rs = minimize_line(a, b, rl, ru, c, rv);
    for (int i = 0; i < n; ++i)
      r[i] = d[i] * (ph[i] + rh[i] * rs);
  }
  for (int i = 0; i < n; ++i) {
    ph[i] *= theta;
    p[i] *= theta;
  }
  double pv = quadratic(n, A, gh, ch, ph), agh[4], ag[4];
  for (int i = 0; i < n; ++i) {
    agh[i] = -gh[i];
    ag[i] = d[i] * agh[i];
  }
  double au = bound_step(n, x, ag, lo, hi) * theta, av;
  line_quadratic(n, A, gh, ch, agh, nullptr, a, b, c);
  double as = minimize_line(a, b, 0, au, 0, av);
  if (pv < rv && pv < av)
    return;
  for (int i = 0; i < n; ++i)
    p[i] = rv < pv && rv < av ? r[i] : ag[i] * as;
}
// x is returned even at the iteration limit, as in the Python reference.
ARMS_FIXED_HD inline bool solve(int n, const double A[3][4], const double *b,
                               const double *lo, const double *hi, double *x,
                               int &iterations, int &status) {
  double packed[12]{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < n; ++j)
      packed[4 * i + j] = A[i][j];
  fixed_steer::Svd43 svd;
  // NumPy rcond=-1 delegates to LAPACK DLAMCH('E'), i.e. eps/2 in FP64.
  const bool svd_ok = fixed_steer::svd_transpose_3x4(packed, svd);
  if (!svd_ok) { status = -11; return false; }
  if (!fixed_steer::minimum_norm(svd, b, x, 0.5 * DBL_EPSILON)) {
    status = -15; return false;
  }
  iterations = 0;
  status = 3;
  if (inside(n, x, lo, hi))
    return true;
  reflect(n, x, lo, hi);
  strict(n, x, lo, hi, 0.1);
  double R[4][4]{}, QT[3][3]{};
  int perm[4];
  qr(n, A, R, QT, perm);
  double r[3], g[4], cost = 0;
  status = 0;
  for (int it = 0; it < 100; ++it) {
    iterations = it + 1;
    cost = 0;
    for (int k = 0; k < 3; ++k) {
      r[k] = -b[k];
      for (int j = 0; j < n; ++j)
        r[k] += A[k][j] * x[j];
      cost += 0.5 * r[k] * r[k];
    }
    double d[4], gh[4], ch[4], root[4], gnorm = 0;
    for (int j = 0; j < n; ++j) {
      g[j] = 0;
      for (int k = 0; k < 3; ++k)
        g[j] += A[k][j] * r[k];
      double v = g[j] < 0 ? hi[j] - x[j] : (g[j] > 0 ? x[j] - lo[j] : 1);
      ch[j] = g[j] * (g[j] < 0 ? -1 : (g[j] > 0 ? 1 : 0));
      root[j] = ::sqrt(ch[j]);
      d[j] = ::sqrt(v);
      gh[j] = d[j] * g[j];
      gnorm = maxv(gnorm, ::fabs(g[j] * v));
    }
    if (gnorm < 1e-10) {
      status = 1;
      return true;
    }
    double qtr[4]{}, ph[4], p[4], Ah[3][4]{};
    for (int i = 0; i < n && i < 3; ++i)
      for (int k = 0; k < 3; ++k)
        qtr[i] += QT[i][k] * r[k];
    if (!regularized(n, R, perm, d, root, qtr, ph))
      { status = -12; return false; }
    double pg = 0;
    for (int j = 0; j < n; ++j) {
      ph[j] = -ph[j];
      p[j] = d[j] * ph[j];
      pg += p[j] * g[j];
      for (int k = 0; k < 3; ++k)
        Ah[k][j] = A[k][j] * d[j];
    }
    double theta = 1 - minv(0.005, gnorm), zero[4]{};
    select_step(n, x, Ah, gh, ch, p, ph, d, lo, hi, theta);
    double change = -quadratic(n, A, g, zero, p);
    if (change <
        0) { // Same reflective backtracking branch as scipy.trf_linear.
      double alpha = 1, trial[4], step[4];
      bool done = false;
      for (int k = 0; k < 1075; ++k) {
        for (int j = 0; j < n; ++j)
          trial[j] = x[j] + alpha * p[j];
        reflect(n, trial, lo, hi);
        for (int j = 0; j < n; ++j)
          step[j] = trial[j] - x[j];
        change = -quadratic(n, A, g, zero, step);
        if (change > -0.1 * alpha * pg) {
          done = true;
          break;
        }
        alpha *= 0.5;
      }
      if (!done)
        { status = -13; return false; }
      bool active = false;
      for (int j = 0; j < n; ++j)
        if (trial[j] - lo[j] <=
                minv(hi[j] - trial[j], 1e-10 * maxv(1, ::fabs(lo[j]))) ||
            hi[j] - trial[j] <=
                minv(trial[j] - lo[j], 1e-10 * maxv(1, ::fabs(hi[j]))))
          active = true;
      if (active) {
        for (int j = 0; j < n; ++j)
          trial[j] = x[j] + theta * alpha * p[j];
        reflect(n, trial, lo, hi);
        strict(n, trial, lo, hi, 0);
        for (int j = 0; j < n; ++j)
          step[j] = trial[j] - x[j];
        change = -quadratic(n, A, g, zero, step);
      }
      // SciPy 1.15.2 returns the original x from backtracking; retain that
      // behavior.
    } else {
      for (int j = 0; j < n; ++j)
        x[j] += p[j];
      strict(n, x, lo, hi, 0);
    }
    for (int j = 0; j < n; ++j)
      if (!finite(x[j]))
        { status = -14; return false; }
    if (change < 1e-10 * cost) {
      status = 2;
      return true;
    }
    if (pg > 0) {
      status = -1;
      return true;
    }
  }
  return true;
}
} // namespace wheel_trf
} // namespace arms
