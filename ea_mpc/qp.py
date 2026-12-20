# SPDX-License-Identifier: Apache-2.0
"""Active-set least squares subject to the command and rate bounds of Eq. (B2).

The working set holds active constraints as equalities. Signed differences
link variables in a chain, so each unpinned chain gives a null-space direction.
A QR solve minimizes the error on that face. The ratio test adds a blocking
bound and a wrong-signed multiplier releases a bound. A separate KKT check
uses compensated gradients for the final decision.
"""

import numpy as np
from scipy.linalg import lstsq, qr, solve_triangular
from scipy.optimize import nnls

_EPS = float(np.finfo(float).eps)
MULT_TOL = 1e-7
COND_TOL = 1e-2
_FAST_MARGIN = 1e3


def _two_product(A, x):
    """Split each product into a binary64 value and its exact rounding remainder."""
    splitter = 134217729.0  # 2**27 + 1
    ac, xc = splitter * A, splitter * x
    ah, xh = ac - (ac - A), xc - (xc - x)
    al, xl = A - ah, x - xh
    p = A * x
    err = ((ah * xh - p) + ah * xl + al * xh) + al * xl
    return p, err


def _compensated_rowsum(T):
    """Row sums of T with the TwoSum errors of the sequential accumulation added back
    (Ogita-Rump-Oishi Sum2, vectorised over rows): error O(eps |sum| + n^2 eps^2 sum|T|)."""
    s = np.cumsum(T, axis=1)
    sp = np.empty_like(s)
    sp[:, 0] = 0.0
    sp[:, 1:] = s[:, :-1]
    bv = s - sp
    e = (sp - (s - bv)) + (T - bv)
    return s[:, -1] + e.sum(axis=1)


def _accurate_matvec(A, x, offset=None):
    """A @ x (+ offset) with compensated products and sums, ~double-double accuracy.

    Needed because with the hinge rows the gradient A^T (A x - b) is a sum of terms that cancel
    over many orders of magnitude."""
    p, err = _two_product(A, x)
    parts = [p, err] if offset is None else [p, err, np.asarray(offset, float).reshape(-1, 1)]
    return _compensated_rowsum(np.concatenate(parts, axis=1))


def _gradient(A, b, x):
    return _accurate_matvec(A.T, _accurate_matvec(A, x, -b))


def _gradient_plain_with_bound(A, absA, b, absb, x):
    """Bound the floating-point error in each gradient component.
    |fl(A x - b) - (A x - b)| <= gamma_{n+1} (|A||x| + |b|) and the second product adds gamma_m
    of |A|^T of that, so (n + m + 3) eps |A|^T (|A||x| + |b|) covers both (any summation order)."""
    g = A.T @ (A @ x - b)
    bound = (_EPS * (A.shape[0] + A.shape[1] + 3)) * (absA.T @ (absA @ np.abs(x) + absb))
    return g, bound


def _stack(A, lb, ub, G, lo, hi):
    n = A.shape[1]
    C = np.vstack([np.eye(n), np.asarray(G, float)])
    L = np.concatenate([np.asarray(lb, float).ravel(), np.asarray(lo, float).ravel()])
    U = np.concatenate([np.asarray(ub, float).ravel(), np.asarray(hi, float).ravel()])
    return C, L, U


def _chain_null_space(n, rows):
    """Build a unit vector for each chain that has no active absolute bound."""
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pinned = []
    for r in rows:
        if r < n:
            pinned.append(r)
        elif r - n < 6:
            pinned.append(r - n)  # The first rate interval pins a single variable.
        else:
            a, c = find(r - n), find(r - n - 6)
            if a != c:
                parent[a] = c
    roots = np.array([find(i) for i in range(n)])
    uniq, col, size = np.unique(roots, return_inverse=True, return_counts=True)
    keep = np.ones(uniq.size, bool)
    if pinned:
        keep[np.unique(col[np.asarray(pinned)])] = False
    newcol = np.cumsum(keep) - 1  # column index of every kept component
    var = np.flatnonzero(keep[col])
    Z = np.zeros((n, int(keep.sum())))
    Z[var, newcol[col[var]]] = 1.0 / np.sqrt(size[col[var]])
    return Z


def _kkt_residual(A, b, x, C, L, U, span, tol=1e-7) -> float:
    """Combine primal infeasibility and the scaled distance of the gradient
    from the cone spanned by active constraint normals.
    """
    Cx = C @ x
    infeas = float(max(np.max(Cx - U - tol * span, initial=0.0), np.max(L - Cx - tol * span, initial=0.0)))
    if not np.all(np.isfinite(x)):
        return float("inf")
    g = _gradient(A, b, x)
    g_scale = max(1.0, float(np.linalg.norm(A.T @ b)), float(np.linalg.norm(A.T @ (A @ x))))
    up = np.where(U - Cx <= tol * span)[0]
    lo_ = np.where(Cx - L <= tol * span)[0]
    cols = []
    if up.size:
        cols.append(-C[up].T)  # g = -mu C_up, mu >= 0
    if lo_.size:
        cols.append(C[lo_].T)  # g = +mu C_lo, mu >= 0
    if not cols:
        return max(infeas, float(np.linalg.norm(g)) / g_scale)
    _, res = nnls(np.hstack(cols), g)
    return max(infeas, float(res) / g_scale)


def solve_ls_qp(A, b, lb, ub, G, lo, hi, x0, max_iter=5000, tol=1e-10):
    """Solve Eq. (B1) from a feasible plan with six commands per cycle.

    G is the block first-difference operator. The first six rows are the
    identity so that the caller can offset the first interval by u_{-1}.
    """
    A = np.asarray(A, float)
    b = np.asarray(b, float).ravel()
    n = A.shape[1]
    C, L, U = _stack(A, lb, ub, G, lo, hi)
    m = C.shape[0]
    lb_, ub_ = L[:n], U[:n]
    span = np.maximum(U - L, 1.0)
    atol = tol * span
    g_scale0 = max(1.0, float(np.linalg.norm(A.T @ b)))
    absA, absb = np.abs(A), np.abs(b)
    ratio_floor = 1e-14 * span
    # Factor A once. Each active face then uses the smaller R1 @ Z system.
    Q1, R1 = qr(A, mode="economic")

    def cost_of(x):
        return float(np.sum((A @ x - b) ** 2))

    def null_basis(rows):
        if not rows:
            return np.eye(n)
        return _chain_null_space(n, rows)

    def start(xs):
        xs = np.clip(np.asarray(xs, float).ravel().copy(), lb_, ub_)
        Cx = C @ xs
        if np.any(Cx > U + 1e3 * atol) or np.any(Cx < L - 1e3 * atol):
            raise ValueError("The initial plan violates the rate bounds")
        up = U - Cx <= atol
        dn = (Cx - L <= atol) & ~up
        W = {int(i): +1 for i in np.flatnonzero(up)}
        W.update({int(i): -1 for i in np.flatnonzero(dn)})
        return xs, Cx, W

    x, Cx, W = start(x0)
    x_init = x.copy()
    best_x, best_cost = x.copy(), cost_of(x)
    seen_min = set()  # working sets already visited as equality-constrained minimisers
    locked = set()  # Constraints reactivated immediately after a drop at zero step.
    last_dropped = None
    bland = False
    restarted = False
    converged = False
    refined_faces = {}
    for _ in range(max_iter):
        rows = sorted(W)
        Z = null_basis(rows)
        CW = C[rows] if rows else np.zeros((0, n))
        r = b - A @ x
        if Z.shape[1] > 0:
            v, *_ = lstsq(R1 @ Z, Q1.T @ r, cond=None, lapack_driver="gelsy")
            d = Z @ v
        else:
            d = np.zeros(n)
        small_step = np.linalg.norm(d) <= 1e-12 * max(1.0, float(np.linalg.norm(x)))
        if small_step:
            # Use a compensated gradient near the floating-point error bound.
            g, g_err = _gradient_plain_with_bound(A, absA, b, absb, x)
            g_scale = max(g_scale0, float(np.linalg.norm(A.T @ (A @ x))))
            err_rel = _FAST_MARGIN * float(np.linalg.norm(g_err)) / g_scale
            fast_drop = None
            if rows:
                lam, *_ = lstsq(CW.T, g, cond=None, lapack_driver="gelsy")
                wrong = np.array([(lam[k] if W[i] > 0 else -lam[k]) for k, i in enumerate(rows)])
                wrong = np.maximum(wrong, 0.0) / g_scale
                cand = np.array([i not in locked for i in rows])
                w_free = np.where(cand, wrong, 0.0)
                if w_free.max() > MULT_TOL + err_rel:
                    fast_drop = w_free  # clearly not optimal on this face: drop without refinement
            if fast_drop is None:
                g = _gradient(A, b, x)
                face = tuple(sorted(W.items()))
                pg = Z.T @ g
                if (
                    Z.shape[1]
                    and np.linalg.norm(pg) > MULT_TOL * g_scale
                    and refined_faces.get(face, 0) < 2
                ):
                    # QR solves R.T R v = -Z.T g, without squaring A into an explicit
                    # Hessian. The regular blocking line search below still enforces
                    # every box/rate constraint even for a sub-micro-unit correction.
                    _, R = qr(A @ Z, mode="economic")
                    if R.shape[0] == R.shape[1] and np.all(np.abs(np.diag(R)) > _EPS * np.linalg.norm(R)):
                        v = solve_triangular(R, solve_triangular(R.T, -pg, lower=True))
                    else:
                        y, *_ = lstsq(R.T, -pg, lapack_driver="gelsd")
                        v, *_ = lstsq(R, y, lapack_driver="gelsd")
                    d = Z @ v
                    refined_faces[face] = refined_faces.get(face, 0) + 1
                    small_step = np.array_equal(x + d, x)
                if small_step:
                    if not rows:
                        converged = float(np.linalg.norm(g)) / g_scale <= COND_TOL
                        break
                    lam, *_ = lstsq(CW.T, g, cond=None, lapack_driver="gelsy")
                    resid = float(np.linalg.norm(CW.T @ lam - g)) / g_scale
                    wrong = np.array([(lam[k] if W[i] > 0 else -lam[k]) for k, i in enumerate(rows)])
                    wrong = np.maximum(wrong, 0.0) / g_scale
                    cand = np.array([i not in locked for i in rows])
                    w_free = np.where(cand, wrong, 0.0)
                    if w_free.max() <= MULT_TOL:
                        converged = max(resid, float(wrong.max())) <= COND_TOL
                        break
            else:
                w_free = fast_drop
            if small_step:
                # A repeated face signals cycling. Try Bland's rule, then restart once.
                key = frozenset(W.items())
                if key in seen_min:
                    if not bland:
                        bland = True
                        seen_min = set()
                    elif not restarted:
                        restarted = True
                        bland = False
                        x, Cx, W = start(x_init)
                        seen_min = set()
                        continue
                    else:
                        break
                seen_min.add(key)
                k = int(np.argmax(w_free > MULT_TOL)) if bland else int(np.argmax(w_free))
                last_dropped = rows[k]
                del W[rows[k]]
                continue
        # Break ties in the ratio test by the smallest row index.
        Cd = C @ d
        free = np.ones(m, bool)
        if rows:
            free[rows] = False
        pos = free & (Cd > ratio_floor)
        neg = free & (Cd < -ratio_floor)
        a = np.full(m, np.inf)
        a[pos] = (U[pos] - Cx[pos]) / Cd[pos]
        a[neg] = (L[neg] - Cx[neg]) / Cd[neg]
        a = np.maximum(a, 0.0)
        amin = float(a.min()) if m else np.inf
        alpha, block = 1.0, None
        if amin < 1.0 - 1e-15:
            i = int(np.flatnonzero(a <= amin + 1e-15)[0])
            alpha, block = amin, (i, +1 if pos[i] else -1)
        x = x + alpha * d
        if block is not None:
            W[block[0]] = block[1]
            if block[0] < n:
                x[block[0]] = U[block[0]] if block[1] > 0 else L[block[0]]
            if alpha <= 1e-14 and last_dropped is not None and block[0] == last_dropped:
                locked.add(last_dropped)
        last_dropped = None
        x = np.clip(x, lb_, ub_)
        Cx = C @ x
        c = cost_of(x)
        if c < best_cost:
            best_x, best_cost = x.copy(), c
            if alpha > 1e-14:
                locked.clear()
    if not converged:
        x = best_x
    x = np.clip(x, lb_, ub_)
    # Check the actual returned point, including primal feasibility.
    kkt_val = _kkt_residual(A, b, x, C, L, U, span)
    if kkt_val <= COND_TOL and np.isfinite(cost_of(x)) and np.isfinite(x).all():
        return x
    return None
