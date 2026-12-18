#pragma once
// Kraft Algorithm 733, adapted from SciPy 1.15.2 optimize/slsqp/slsqp_optmz.f.
// Original ACM algorithm released under BSD by permission of its author/ACM
// (2007-09-14); SciPy license: see THIRD_PARTY_NOTICES.md.
// Mechanical f2c translation was converted to zero-based C++ indexing. All
// state is caller-owned, constants automatic, no libf2c/Fortran/BLAS runtime.
// ACC>0 Armijo path only; unsupported exact line search reports mode 12.
// Source: https://raw.githubusercontent.com/scipy/scipy/v1.15.2/scipy/optimize/slsqp/slsqp_optmz.f
#include "wheel/fixed_steer.hpp"
namespace arms { namespace slsqp {
template<class T> ARMS_FIXED_HD inline T sl_abs(T x) { return x>=0 ? x : -x; }
template<class A,class B> ARMS_FIXED_HD inline auto sl_min(A a,B b)->decltype(a+b) { return a<b?a:b; }
template<class A,class B> ARMS_FIXED_HD inline auto sl_max(A a,B b)->decltype(a+b) { return a>b?a:b; }
ARMS_FIXED_HD inline double d_sign(double *a,double *b) { return *b>=0 ? ::fabs(*a) : -::fabs(*a); }
ARMS_FIXED_HD inline int slsqp_(int *m, int *meq, int *la, int *n,
	 double *x, double *xl, double *xu, double *f,
	double *c__, double *g, double *a, double *acc,
	int *iter, int *mode, double *w, int *l_w__, int *
	jw, int *l_jw__, double *alpha, double *f0, double *
	gs, double *h1, double *h2, double *h3, double *h4,
	double *t, double *t0, double *tol, int *iexact,
	int *incons, int *ireset, int *itermx, int *line,
	int *n1, int *n2, int *n3, int *factor_resets);
ARMS_FIXED_HD inline int slsqpb_(int *m, int *meq, int *la, int *
	n, double *x, double *xl, double *xu, double *f,
	double *c__, double *g, double *a, double *acc,
	int *iter, int *mode, double *r__, double *l,
	double *x0, double *mu, double *s, double *u,
	double *v, double *w, int *iw, double *alpha,
	double *f0, double *gs, double *h1, double *h2,
	double *h3, double *h4, double *t, double *t0,
	double *tol, int *iexact, int *incons, int *ireset,
	int *itermx, int *line, int *n1, int *n2, int *n3, int *factor_resets);
ARMS_FIXED_HD inline int lsq_(int *m, int *meq, int *n, int *nl,
	int *la, double *l, double *g, double *a, double *
	b, double *xl, double *xu, double *x, double *y,
	double *w, int *jw, int *mode);
ARMS_FIXED_HD inline int lsei_(double *c__, double *d__, double *e,
	double *f, double *g, double *h__, int *lc, int *
	mc, int *le, int *me, int *lg, int *mg, int *n,
	double *x, double *xnrm, double *w, int *jw, int *
	mode);
ARMS_FIXED_HD inline int lsi_(double *e, double *f, double *g,
	double *h__, int *le, int *me, int *lg, int *mg,
	int *n, double *x, double *xnorm, double *w, int *
	jw, int *mode);
ARMS_FIXED_HD inline int ldp_(double *g, int *mg, int *m, int *n,
	double *h__, double *x, double *xnorm, double *w,
	int *index, int *mode);
ARMS_FIXED_HD inline int nnls_(double *a, int *mda, int *m, int *
	n, double *b, double *x, double *rnorm, double *w,
	double *z__, int *index, int *mode);
ARMS_FIXED_HD inline int hfti_(double *a, int *mda, int *m, int *
	n, double *b, int *mdb, int *nb, double *tau, int
	*krank, double *rnorm, double *h__, double *g, int *
	ip);
ARMS_FIXED_HD inline int h12_(int *mode, int *lpivot, int *l1,
	int *m, double *u, int *iue, double *up, double *
	c__, int *ice, int *icv, int *ncv);
ARMS_FIXED_HD inline int ldl_(int *n, double *a, double *z__,
	double *sigma, double *w);
ARMS_FIXED_HD inline int daxpy_sl__(int *n, double *da, double *dx,
	int *incx, double *dy, int *incy);
ARMS_FIXED_HD inline int dcopy___(int *n, double *dx, int *incx,
	double *dy, int *incy);
ARMS_FIXED_HD inline double ddot_sl__(int *n, double *dx, int *incx, double *
	dy, int *incy);
ARMS_FIXED_HD inline double dnrm1_(int *n, double *x, int *i__, int *j);
ARMS_FIXED_HD inline double dnrm2___(int *n, double *dx, int *incx);
ARMS_FIXED_HD inline int dsrot_(int *n, double *dx, int *incx,
	double *dy, int *incy, double *c__, double *s);
ARMS_FIXED_HD inline int dsrotg_(double *da, double *db, double *c__,
	double *s);
ARMS_FIXED_HD inline int dscal_sl__(int *n, double *da, double *dx,
	int *incx);
ARMS_FIXED_HD inline int bound_(int *n, double *x, double *xl,
	double *xu);

ARMS_FIXED_HD inline int slsqp_(int *m, int *meq, int *la, int *n,
	 double *x, double *xl, double *xu, double *f,
	double *c__, double *g, double *a, double *acc,
	int *iter, int *mode, double *w, int *l_w__, int *
	jw, int *l_jw__, double *alpha, double *f0, double *
	gs, double *h1, double *h2, double *h3, double *h4,
	double *t, double *t0, double *tol, int *iexact,
	int *incons, int *ireset, int *itermx, int *line,
	int *n1, int *n2, int *n3, int *factor_resets)
{



    int a_dim1, a_offset, i__1, i__2;

    int il, im, ir, is, iu, iv, iw, ix, mineq;

    a_dim1 = *la;
    a_offset = 1 + a_dim1;

    *n1 = *n + 1;
    mineq = *m - *meq + *n1 + *n1;
    il = (*n1 * 3 + *m) * (*n1 + 1) + (*n1 - *meq + 1) * (mineq + 2) + (mineq
	    << 1) + (*n1 + mineq) * (*n1 - *meq) + (*meq << 1) + *n1 * *n / 2
	    + (*m << 1) + *n * 3 + (*n1 << 2) + 1;

    i__1 = mineq, i__2 = *n1 - *meq;
    im = sl_max(i__1,i__2);
    if (*l_w__ < il || *l_jw__ < im) {
	*mode = sl_max(10,il) * 1000;
	*mode += sl_max(10,im);
	return 0;
    }

    im = 1;
    il = im + sl_max(1,*m);
    il = im + *la;
    ix = il + *n1 * *n / 2 + 1;
    ir = ix + *n;
    is = ir + *n + *n + sl_max(1,*m);
    is = ir + *n + *n + *la;
    iu = is + *n1;
    iv = iu + *n1;
    iw = iv + *n1;
    slsqpb_(m, meq, la, n, &x[(1) - (1)], &xl[(1) - (1)], &xu[(1) - (1)], f, &c__[(1) - (1)], &g[(1) - (1)], &a[(
	    a_offset) - (a_offset)], acc, iter, mode, &w[(ir) - (1)], &w[(il) - (1)], &w[(ix) - (1)], &w[(im) - (1)], &w[(is) - (1)]
	    , &w[(iu) - (1)], &w[(iv) - (1)], &w[(iw) - (1)], &jw[(1) - (1)], alpha, f0, gs, h1, h2, h3, h4,
	    t, t0, tol, iexact, incons, ireset, itermx, line, n1, n2, n3, factor_resets);
    return 0;

}

ARMS_FIXED_HD inline int slsqpb_(int *m, int *meq, int *la, int *
	n, double *x, double *xl, double *xu, double *f,
	double *c__, double *g, double *a, double *acc,
	int *iter, int *mode, double *r__, double *l,
	double *x0, double *mu, double *s, double *u,
	double *v, double *w, int *iw, double *alpha,
	double *f0, double *gs, double *h1, double *h2,
	double *h3, double *h4, double *t, double *t0,
	double *tol, int *iexact, int *incons, int *ireset,
	int *itermx, int *line, int *n1, int *n2, int *n3, int *factor_resets)
{
    int c__0=0, c__1=1;


    double zero = 0.;
    double one = 1.;
    double alfmin = .1;
    double hun = 100.;
    double ten = 10.;
    double two = 2.;

    int a_dim1, a_offset, i__1, i__2;
    double d__1, d__2;

    int i__, j, k;

    bool badlin;

    a_dim1 = *la;
    a_offset = 1 + a_dim1;

    badlin = false;
    if (*mode < 0) {
	goto L260;
    } else if (*mode == 0) {
	goto L100;
    } else {
	goto L220;
    }
L100:
    *itermx = *iter;
    if (*acc >= zero) {
	*iexact = 0;
    } else {
	*iexact = 1;
    }
    *acc = sl_abs(*acc);
    *tol = ten * *acc;
    *iter = 0;
    *ireset = 0;
    *n1 = *n + 1;
    *n2 = *n1 * *n / 2;
    *n3 = *n2 + 1;
    s[(1) - (1)] = zero;
    mu[(1) - (1)] = zero;
    dcopy___(n, &s[(1) - (1)], &c__0, &s[(1) - (1)], &c__1);
    dcopy___(m, &mu[(1) - (1)], &c__0, &mu[(1) - (1)], &c__1);

L110:
    ++(*ireset);
    if (*ireset > 5) {
	goto L255;
    }
    l[(1) - (1)] = zero;
    dcopy___(n2, &l[(1) - (1)], &c__0, &l[(1) - (1)], &c__1);
    j = 1;
    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {
	l[(j) - (1)] = one;
	j = j + *n1 - i__;

    }

L130:
    ++(*iter);
    *mode = 9;
    if (*iter > *itermx) {
	goto L330;
    }

    dcopy___(n, &xl[(1) - (1)], &c__1, &u[(1) - (1)], &c__1);
    dcopy___(n, &xu[(1) - (1)], &c__1, &v[(1) - (1)], &c__1);
    d__1 = -one;
    daxpy_sl__(n, &d__1, &x[(1) - (1)], &c__1, &u[(1) - (1)], &c__1);
    d__1 = -one;
    daxpy_sl__(n, &d__1, &x[(1) - (1)], &c__1, &v[(1) - (1)], &c__1);
    *h4 = one;
    lsq_(m, meq, n, n3, la, &l[(1) - (1)], &g[(1) - (1)], &a[(a_offset) - (a_offset)], &c__[(1) - (1)], &u[(1) - (1)], &v[(1) - (1)],
	     &s[(1) - (1)], &r__[(1) - (1)], &w[(1) - (1)], &iw[(1) - (1)], mode);

    badlin = false;
    if (*mode == 6) {
	if (*n == *meq) {
	    *mode = 4;
	}
    }
    if (*mode == 4) {
	badlin = true;
	i__1 = *m;
	for (j = 1; j <= i__1; ++j) {
	    if (j <= *meq) {
		a[(j + *n1 * a_dim1) - (a_offset)] = -c__[(j) - (1)];
	    } else {

		d__1 = -c__[(j) - (1)];
		a[(j + *n1 * a_dim1) - (a_offset)] = sl_max(d__1,zero);
	    }

	}
	s[(1) - (1)] = zero;
	dcopy___(n, &s[(1) - (1)], &c__0, &s[(1) - (1)], &c__1);
	*h3 = zero;
	g[(*n1) - (1)] = zero;
	l[(*n3) - (1)] = hun;
	s[(*n1) - (1)] = one;
	u[(*n1) - (1)] = zero;
	v[(*n1) - (1)] = one;
	*incons = 0;
L150:
	lsq_(m, meq, n1, n3, la, &l[(1) - (1)], &g[(1) - (1)], &a[(a_offset) - (a_offset)], &c__[(1) - (1)], &u[(1) - (1)], &
		v[(1) - (1)], &s[(1) - (1)], &r__[(1) - (1)], &w[(1) - (1)], &iw[(1) - (1)], mode);
	*h4 = one - s[(*n1) - (1)];
	if (*mode == 4) {
	    l[(*n3) - (1)] = ten * l[(*n3) - (1)];
	    ++(*incons);
	    if (*incons > 5) {
		goto L330;
	    }
	    goto L150;
	} else if (*mode != 1) {
	    goto L330;
	}
    } else if (*mode != 1) {
	goto L330;
    }

    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {
	v[(i__) - (1)] = g[(i__) - (1)] - ddot_sl__(m, &a[(i__ * a_dim1 + 1) - (a_offset)], &c__1, &r__[(1) - (1)], &
		c__1);

    }
    *f0 = *f;
    dcopy___(n, &x[(1) - (1)], &c__1, &x0[(1) - (1)], &c__1);
    *gs = ddot_sl__(n, &g[(1) - (1)], &c__1, &s[(1) - (1)], &c__1);
    *h1 = sl_abs(*gs);
    *h2 = zero;
    i__1 = *m;
    for (j = 1; j <= i__1; ++j) {
	if (j <= *meq) {
	    *h3 = c__[(j) - (1)];
	} else {
	    *h3 = zero;
	}

	d__1 = -c__[(j) - (1)];
	*h2 += sl_max(d__1,*h3);
	*h3 = (d__1 = r__[(j) - (1)], sl_abs(d__1));

	d__1 = *h3, d__2 = (mu[(j) - (1)] + *h3) / two;
	mu[(j) - (1)] = sl_max(d__1,d__2);
	*h1 += *h3 * (d__1 = c__[(j) - (1)], sl_abs(d__1));

    }

    *mode = 0;
    if (*h1 < *acc && *h2 < *acc && ! badlin && *f == *f) {
	goto L330;
    }
    *h1 = zero;
    i__1 = *m;
    for (j = 1; j <= i__1; ++j) {
	if (j <= *meq) {
	    *h3 = c__[(j) - (1)];
	} else {
	    *h3 = zero;
	}

	d__1 = -c__[(j) - (1)];
	*h1 += mu[(j) - (1)] * sl_max(d__1,*h3);

    }
    *t0 = *f + *h1;
    *h3 = *gs - *h1 * *h4;
    *mode = 8;
    if (*h3 >= zero) {
	goto L110;
    }

    *line = 0;
    *alpha = one;
    if (*iexact == 1) {
	goto L210;
    }

L190:
    ++(*line);
    *h3 = *alpha * *h3;
    dscal_sl__(n, alpha, &s[(1) - (1)], &c__1);
    dcopy___(n, &x0[(1) - (1)], &c__1, &x[(1) - (1)], &c__1);
    daxpy_sl__(n, &one, &s[(1) - (1)], &c__1, &x[(1) - (1)], &c__1);
    *mode = 1;
    goto L330;
L200:
    if (*h1 <= *h3 / ten || *line > 10) {
	goto L240;
    }

    d__1 = *h3 / (two * (*h3 - *h1));
    *alpha = sl_max(d__1,alfmin);
    goto L190;

L210:
    // The production wrapper always uses positive ACC (Armijo line search).
    *mode = 12;
    goto L330;

L220:
    *t = *f;
    i__1 = *m;
    for (j = 1; j <= i__1; ++j) {
	if (j <= *meq) {
	    *h1 = c__[(j) - (1)];
	} else {
	    *h1 = zero;
	}

	d__1 = -c__[(j) - (1)];
	*t += mu[(j) - (1)] * sl_max(d__1,*h1);

    }
    *h1 = *t - *t0;
    switch (*iexact + 1) {
	case 1:  goto L200;
	case 2:  goto L210;
    }

L240:
    *h3 = zero;
    i__1 = *m;
    for (j = 1; j <= i__1; ++j) {
	if (j <= *meq) {
	    *h1 = c__[(j) - (1)];
	} else {
	    *h1 = zero;
	}

	d__1 = -c__[(j) - (1)];
	*h3 += sl_max(d__1,*h1);

    }
    if (((d__1 = *f - *f0, sl_abs(d__1)) < *acc || dnrm2___(n, &s[(1) - (1)], &c__1) < *
	    acc) && *h3 < *acc && ! badlin && *f == *f) {
	*mode = 0;
    } else {
	*mode = -1;
    }
    goto L330;

L255:
    *h3 = zero;
    i__1 = *m;
    for (j = 1; j <= i__1; ++j) {
	if (j <= *meq) {
	    *h1 = c__[(j) - (1)];
	} else {
	    *h1 = zero;
	}

	d__1 = -c__[(j) - (1)];
	*h3 += sl_max(d__1,*h1);

    }
    if (((d__1 = *f - *f0, sl_abs(d__1)) < *tol || dnrm2___(n, &s[(1) - (1)], &c__1) < *
	    tol) && *h3 < *tol && ! badlin && *f == *f) {
	*mode = 0;
    } else {
	*mode = 8;
    }
    goto L330;

L260:
    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {
	u[(i__) - (1)] = g[(i__) - (1)] - ddot_sl__(m, &a[(i__ * a_dim1 + 1) - (a_offset)], &c__1, &r__[(1) - (1)], &
		c__1) - v[(i__) - (1)];

    }

    k = 0;
    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {
	*h1 = zero;
	++k;
	i__2 = *n;
	for (j = i__ + 1; j <= i__2; ++j) {
	    ++k;
	    *h1 += l[(k) - (1)] * s[(j) - (1)];

	}
	v[(i__) - (1)] = s[(i__) - (1)] + *h1;

    }

    k = 1;
    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {
	v[(i__) - (1)] = l[(k) - (1)] * v[(i__) - (1)];
	k = k + *n1 - i__;

    }

    for (i__ = *n; i__ >= 1; --i__) {
	*h1 = zero;
	k = i__;
	i__1 = i__ - 1;
	for (j = 1; j <= i__1; ++j) {
	    *h1 += l[(k) - (1)] * v[(j) - (1)];
	    k = k + *n - j;

	}
	v[(i__) - (1)] += *h1;

    }
    *h1 = ddot_sl__(n, &s[(1) - (1)], &c__1, &u[(1) - (1)], &c__1);
    *h2 = ddot_sl__(n, &s[(1) - (1)], &c__1, &v[(1) - (1)], &c__1);
    *h3 = *h2 * .2;
    if (*h1 < *h3) {
	*h4 = (*h2 - *h3) / (*h2 - *h1);
	*h1 = *h3;
	dscal_sl__(n, h4, &u[(1) - (1)], &c__1);
	d__1 = one - *h4;
	daxpy_sl__(n, &d__1, &v[(1) - (1)], &c__1, &u[(1) - (1)], &c__1);
    }
    if (*h1 == 0. || *h2 == 0.) {

	goto L110;
    }
    d__1 = one / *h1;
    ldl_(n, &l[(1) - (1)], &u[(1) - (1)], &d__1, &v[(1) - (1)]);
    d__1 = -one / *h2;
    ldl_(n, &l[(1) - (1)], &v[(1) - (1)], &d__1, &u[(1) - (1)]);

    // At nearly singular steering geometry the rank-one LDL downdate can
    // lose positive definiteness (or divide by a rounded zero pivot). Do not
    // send that factor to the next constrained least-squares subproblem.
    // Use Kraft's existing bounded identity-Hessian restart, not a different
    // candidate/solver or a relaxed feasibility test. The event is observable.
    j = 0;
    for (i__ = 0; i__ < *n2; ++i__) {
        if (!fixed_steer::finite(l[i__])) { j = 1; break; }
    }
    k = 0;
    for (i__ = 0; i__ < *n; ++i__) {
        if (!(l[k] > 0.)) j = 1;
        k += *n - i__;
    }
    if (j) {
        ++(*factor_resets);
        // Exhaustion remains an explicit numerical fault, never infeasibility.
        if (*ireset >= 5) { *mode = 13; goto L330; }
        goto L110;
    }

    goto L130;

L330:
    return 0;

}

ARMS_FIXED_HD inline int lsq_(int *m, int *meq, int *n, int *nl,
	int *la, double *l, double *g, double *a, double *
	b, double *xl, double *xu, double *x, double *y,
	double *w, int *jw, int *mode)
{
    int c__0=0, c__1=1;


    double zero = 0.;
    double one = 1.;

    int a_dim1, a_offset, i__1, i__2;
    double d__1;

    int i__, j, i1, i2, i3, i4, m1, n1, n2, n3, ic, id, ie, if__, ig, ih,
	    il, ip, iw;
    double diag;

    int mineq;
    double xnorm;

    int nancnt;

    a_dim1 = *la;
    a_offset = 1 + a_dim1;

    n1 = *n + 1;
    mineq = *m - *meq;
    m1 = mineq + *n + *n;

    n2 = n1 * *n / 2 + 1;
    if (n2 == *nl) {
	n2 = 0;
    } else {
	n2 = 1;
    }
    n3 = *n - n2;

    i2 = 1;
    i3 = 1;
    i4 = 1;
    ie = 1;
    if__ = *n * *n + 1;
    i__1 = n3;
    for (i__ = 1; i__ <= i__1; ++i__) {
	i1 = n1 - i__;
	diag = sqrt(l[(i2) - (1)]);
	w[(i3) - (1)] = zero;
	dcopy___(&i1, &w[(i3) - (1)], &c__0, &w[(i3) - (1)], &c__1);
	i__2 = i1 - n2;
	dcopy___(&i__2, &l[(i2) - (1)], &c__1, &w[(i3) - (1)], n);
	i__2 = i1 - n2;
	dscal_sl__(&i__2, &diag, &w[(i3) - (1)], n);
	w[(i3) - (1)] = diag;
	i__2 = i__ - 1;
	w[(if__ - 1 + i__) - (1)] = (g[(i__) - (1)] - ddot_sl__(&i__2, &w[(i4) - (1)], &c__1, &w[(if__) - (1)]
		, &c__1)) / diag;
	i2 = i2 + i1 - n2;
	i3 += n1;
	i4 += *n;

    }
    if (n2 == 1) {
	w[(i3) - (1)] = l[(*nl) - (1)];
	w[(i4) - (1)] = zero;
	dcopy___(&n3, &w[(i4) - (1)], &c__0, &w[(i4) - (1)], &c__1);
	w[(if__ - 1 + *n) - (1)] = zero;
    }
    d__1 = -one;
    dscal_sl__(n, &d__1, &w[(if__) - (1)], &c__1);
    ic = if__ + *n;
    id = ic + *meq * *n;
    if (*meq > 0) {

	i__1 = *meq;
	for (i__ = 1; i__ <= i__1; ++i__) {
	    dcopy___(n, &a[(i__ + a_dim1) - (a_offset)], la, &w[(ic - 1 + i__) - (1)], meq);

	}

	dcopy___(meq, &b[(1) - (1)], &c__1, &w[(id) - (1)], &c__1);
	d__1 = -one;
	dscal_sl__(meq, &d__1, &w[(id) - (1)], &c__1);
    }
    ig = id + *meq;

    if (mineq > 0) {
	i__1 = mineq;
	for (i__ = 1; i__ <= i__1; ++i__) {
	    dcopy___(n, &a[(*meq + i__ + a_dim1) - (a_offset)], la, &w[(ig - 1 + i__) - (1)], &m1);

	}
    }
    ih = ig + m1 * *n;
    iw = ih + mineq + (*n << 1);
    if (mineq > 0) {

	dcopy___(&mineq, &b[(*meq + 1) - (1)], &c__1, &w[(ih) - (1)], &c__1);
	d__1 = -one;
	dscal_sl__(&mineq, &d__1, &w[(ih) - (1)], &c__1);
    }

    ip = ig + mineq;
    il = ih + mineq;
    nancnt = 0;
    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {
	if (xl[(i__) - (1)] == xl[(i__) - (1)]) {
	    w[(il) - (1)] = xl[(i__) - (1)];
	    i__2 = *n;
	    for (j = 1; j <= i__2; ++j) {
		w[(ip + m1 * (j - 1)) - (1)] = 0.;

	    }
	    w[(ip + m1 * (i__ - 1)) - (1)] = 1.;
	    ++ip;
	    ++il;
	} else {
	    ++nancnt;
	}

    }
    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {
	if (xu[(i__) - (1)] == xu[(i__) - (1)]) {
	    w[(il) - (1)] = -xu[(i__) - (1)];
	    i__2 = *n;
	    for (j = 1; j <= i__2; ++j) {
		w[(ip + m1 * (j - 1)) - (1)] = 0.;

	    }
	    w[(ip + m1 * (i__ - 1)) - (1)] = -1.;
	    ++ip;
	    ++il;
	} else {
	    ++nancnt;
	}

    }
    i__1 = sl_max(1,*meq);
    i__2 = m1 - nancnt;
    lsei_(&w[(ic) - (1)], &w[(id) - (1)], &w[(ie) - (1)], &w[(if__) - (1)], &w[(ig) - (1)], &w[(ih) - (1)], &i__1, meq, n, n,
	    &m1, &i__2, n, &x[(1) - (1)], &xnorm, &w[(iw) - (1)], &jw[(1) - (1)], mode);
    if (*mode == 1) {

	dcopy___(m, &w[(iw) - (1)], &c__1, &y[(1) - (1)], &c__1);

	if (n3 > 0) {
	    y[(*m + 1) - (1)] = 0.;
	    y[(*m + 1) - (1)] = 0 / y[(*m + 1) - (1)];
	    i__1 = *m + n3 + n3;
	    for (i__ = *m + 2; i__ <= i__1; ++i__) {
		y[(i__) - (1)] = y[(*m + 1) - (1)];

	    }
	}
    }
    bound_(n, &x[(1) - (1)], &xl[(1) - (1)], &xu[(1) - (1)]);

    return 0;

}

ARMS_FIXED_HD inline int lsei_(double *c__, double *d__, double *e,
	double *f, double *g, double *h__, int *lc, int *
	mc, int *le, int *me, int *lg, int *mg, int *n,
	double *x, double *xnrm, double *w, int *jw, int *
	mode)
{
    int c__0=0, c__1=1, c__2=2;


    double epmach = 2.22e-16;
    double zero = 0.;

    int c_dim1, c_offset, e_dim1, e_offset, g_dim1, g_offset, i__1, i__2,
	    i__3;
    double d__1;

    int i__, j, k, l;
    double t;

    int ie, if__, ig, iw, mc1;

    int krank;
    double rnorm[1];

    g_dim1 = *lg;
    g_offset = 1 + g_dim1;

    e_dim1 = *le;
    e_offset = 1 + e_dim1;

    c_dim1 = *lc;
    c_offset = 1 + c_dim1;

    *mode = 2;
    if (*mc > *n) {
	goto L75;
    }
    l = *n - *mc;
    mc1 = *mc + 1;
    iw = (l + 1) * (*mg + 2) + (*mg << 1) + *mc;
    ie = iw + *mc + 1;
    if__ = ie + *me * l;
    ig = if__ + *me;

    i__1 = *mc;
    for (i__ = 1; i__ <= i__1; ++i__) {

	i__2 = i__ + 1;
	j = sl_min(i__2,*lc);
	i__2 = i__ + 1;
	i__3 = *mc - i__;
	h12_(&c__1, &i__, &i__2, n, &c__[(i__ + c_dim1) - (c_offset)], lc, &w[(iw + i__) - (1)], &
		c__[(j + c_dim1) - (c_offset)], lc, &c__1, &i__3);
	i__2 = i__ + 1;
	h12_(&c__2, &i__, &i__2, n, &c__[(i__ + c_dim1) - (c_offset)], lc, &w[(iw + i__) - (1)], &e[(
		e_offset) - (e_offset)], le, &c__1, me);

	i__2 = i__ + 1;
	h12_(&c__2, &i__, &i__2, n, &c__[(i__ + c_dim1) - (c_offset)], lc, &w[(iw + i__) - (1)], &g[(
		g_offset) - (g_offset)], lg, &c__1, mg);
    }

    *mode = 6;
    i__2 = *mc;
    for (i__ = 1; i__ <= i__2; ++i__) {
	if ((d__1 = c__[(i__ + i__ * c_dim1) - (c_offset)], sl_abs(d__1)) < epmach) {
	    goto L75;
	}
	i__1 = i__ - 1;
	x[(i__) - (1)] = (d__[(i__) - (1)] - ddot_sl__(&i__1, &c__[(i__ + c_dim1) - (c_offset)], lc, &x[(1) - (1)], &
		c__1)) / c__[(i__ + i__ * c_dim1) - (c_offset)];

    }
    *mode = 1;
    w[(mc1) - (1)] = zero;
    i__2 = *mg - *mc;
    dcopy___(&i__2, &w[(mc1) - (1)], &c__0, &w[(mc1) - (1)], &c__1);
    if (*mc == *n) {
	goto L50;
    }
    i__2 = *me;
    for (i__ = 1; i__ <= i__2; ++i__) {

	w[(if__ - 1 + i__) - (1)] = f[(i__) - (1)] - ddot_sl__(mc, &e[(i__ + e_dim1) - (e_offset)], le, &x[(1) - (1)]
		, &c__1);
    }

    i__2 = *me;
    for (i__ = 1; i__ <= i__2; ++i__) {

	dcopy___(&l, &e[(i__ + mc1 * e_dim1) - (e_offset)], le, &w[(ie - 1 + i__) - (1)], me);
    }
    i__2 = *mg;
    for (i__ = 1; i__ <= i__2; ++i__) {

	dcopy___(&l, &g[(i__ + mc1 * g_dim1) - (g_offset)], lg, &w[(ig - 1 + i__) - (1)], mg);
    }
    if (*mg > 0) {
	goto L40;
    }

    *mode = 7;
    k = sl_max(*le,*n);
    t = sqrt(epmach);
    hfti_(&w[(ie) - (1)], me, me, &l, &w[(if__) - (1)], &k, &c__1, &t, &krank, rnorm, &w[(1) - (1)], &
	    w[(l + 1) - (1)], &jw[(1) - (1)]);

    *xnrm = rnorm[0];
    dcopy___(&l, &w[(if__) - (1)], &c__1, &x[(mc1) - (1)], &c__1);
    if (krank != l) {
	goto L75;
    }
    *mode = 1;
    goto L50;

L40:
    i__2 = *mg;
    for (i__ = 1; i__ <= i__2; ++i__) {

	h__[(i__) - (1)] -= ddot_sl__(mc, &g[(i__ + g_dim1) - (g_offset)], lg, &x[(1) - (1)], &c__1);
    }
    lsi_(&w[(ie) - (1)], &w[(if__) - (1)], &w[(ig) - (1)], &h__[(1) - (1)], me, me, mg, mg, &l, &x[(mc1) - (1)], xnrm,
	     &w[(mc1) - (1)], &jw[(1) - (1)], mode);
    if (*mc == 0) {
	goto L75;
    }
    t = dnrm2___(mc, &x[(1) - (1)], &c__1);
    *xnrm = sqrt(*xnrm * *xnrm + t * t);
    if (*mode != 1) {
	goto L75;
    }

L50:
    i__2 = *me;
    for (i__ = 1; i__ <= i__2; ++i__) {

	f[(i__) - (1)] = ddot_sl__(n, &e[(i__ + e_dim1) - (e_offset)], le, &x[(1) - (1)], &c__1) - f[(i__) - (1)];
    }
    i__2 = *mc;
    for (i__ = 1; i__ <= i__2; ++i__) {

	d__[(i__) - (1)] = ddot_sl__(me, &e[(i__ * e_dim1 + 1) - (e_offset)], &c__1, &f[(1) - (1)], &c__1) -
		ddot_sl__(mg, &g[(i__ * g_dim1 + 1) - (g_offset)], &c__1, &w[(mc1) - (1)], &c__1);
    }
    for (i__ = *mc; i__ >= 1; --i__) {

	i__2 = i__ + 1;
	h12_(&c__2, &i__, &i__2, n, &c__[(i__ + c_dim1) - (c_offset)], lc, &w[(iw + i__) - (1)], &x[(
		1) - (1)], &c__1, &c__1, &c__1);
    }
    for (i__ = *mc; i__ >= 1; --i__) {

	i__2 = i__ + 1;
	j = sl_min(i__2,*lc);
	i__2 = *mc - i__;
	w[(i__) - (1)] = (d__[(i__) - (1)] - ddot_sl__(&i__2, &c__[(j + i__ * c_dim1) - (c_offset)], &c__1, &
		w[(j) - (1)], &c__1)) / c__[(i__ + i__ * c_dim1) - (c_offset)];

    }

L75:
    return 0;

}

ARMS_FIXED_HD inline int lsi_(double *e, double *f, double *g,
	double *h__, int *le, int *me, int *lg, int *mg,
	int *n, double *x, double *xnorm, double *w, int *
	jw, int *mode)
{
    int c__1=1, c__2=2;


    double epmach = 2.22e-16;
    double one = 1.;

    int e_dim1, e_offset, g_dim1, g_offset, i__1, i__2, i__3;
    double d__1;

    int i__, j;
    double t;

    g_dim1 = *lg;
    g_offset = 1 + g_dim1;

    e_dim1 = *le;
    e_offset = 1 + e_dim1;

    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {

	i__2 = i__ + 1;
	j = sl_min(i__2,*n);
	i__2 = i__ + 1;
	i__3 = *n - i__;
	h12_(&c__1, &i__, &i__2, me, &e[(i__ * e_dim1 + 1) - (e_offset)], &c__1, &t, &e[(j *
		e_dim1 + 1) - (e_offset)], &c__1, le, &i__3);

	i__2 = i__ + 1;
	h12_(&c__2, &i__, &i__2, me, &e[(i__ * e_dim1 + 1) - (e_offset)], &c__1, &t, &f[(1) - (1)], &
		c__1, &c__1, &c__1);
    }

    *mode = 5;
    i__2 = *mg;
    for (i__ = 1; i__ <= i__2; ++i__) {
	i__1 = *n;
	for (j = 1; j <= i__1; ++j) {
	    if (! ((d__1 = e[(j + j * e_dim1) - (e_offset)], sl_abs(d__1)) >= epmach)) {
		goto L50;
	    }

	    i__3 = j - 1;
	    g[(i__ + j * g_dim1) - (g_offset)] = (g[(i__ + j * g_dim1) - (g_offset)] - ddot_sl__(&i__3, &g[(
		    i__ + g_dim1) - (g_offset)], lg, &e[(j * e_dim1 + 1) - (e_offset)], &c__1)) / e[(j + j *
		     e_dim1) - (e_offset)];
	}

	h__[(i__) - (1)] -= ddot_sl__(n, &g[(i__ + g_dim1) - (g_offset)], lg, &f[(1) - (1)], &c__1);
    }

    ldp_(&g[(g_offset) - (g_offset)], lg, mg, n, &h__[(1) - (1)], &x[(1) - (1)], xnorm, &w[(1) - (1)], &jw[(1) - (1)], mode);
    if (*mode != 1) {
	goto L50;
    }

    daxpy_sl__(n, &one, &f[(1) - (1)], &c__1, &x[(1) - (1)], &c__1);
    for (i__ = *n; i__ >= 1; --i__) {

	i__2 = i__ + 1;
	j = sl_min(i__2,*n);

	i__2 = *n - i__;
	x[(i__) - (1)] = (x[(i__) - (1)] - ddot_sl__(&i__2, &e[(i__ + j * e_dim1) - (e_offset)], le, &x[(j) - (1)], &
		c__1)) / e[(i__ + i__ * e_dim1) - (e_offset)];
    }

    i__2 = *n + 1;
    j = sl_min(i__2,*me);
    i__2 = *me - *n;
    t = dnrm2___(&i__2, &f[(j) - (1)], &c__1);
    *xnorm = sqrt(*xnorm * *xnorm + t * t);

L50:
    return 0;

}

ARMS_FIXED_HD inline int ldp_(double *g, int *mg, int *m, int *n,
	double *h__, double *x, double *xnorm, double *w,
	int *index, int *mode)
{
    int c__0=0, c__1=1;


    double zero = 0.;
    double one = 1.;

    int g_dim1, g_offset, i__1, i__2;
    double d__1;

    int i__, j, n1, if__, iw, iy, iz;
    double fac;

    double rnorm;

    int iwdual;

    g_dim1 = *mg;
    g_offset = 1 + g_dim1;

    *mode = 2;
    if (*n <= 0) {
	goto L50;
    }

    *mode = 1;
    x[(1) - (1)] = zero;
    dcopy___(n, &x[(1) - (1)], &c__0, &x[(1) - (1)], &c__1);
    *xnorm = zero;
    if (*m == 0) {
	goto L50;
    }
    iw = 0;
    i__1 = *m;
    for (j = 1; j <= i__1; ++j) {
	i__2 = *n;
	for (i__ = 1; i__ <= i__2; ++i__) {
	    ++iw;

	    w[(iw) - (1)] = g[(j + i__ * g_dim1) - (g_offset)];
	}
	++iw;

	w[(iw) - (1)] = h__[(j) - (1)];
    }
    if__ = iw + 1;
    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {
	++iw;

	w[(iw) - (1)] = zero;
    }
    w[(iw + 1) - (1)] = one;
    n1 = *n + 1;
    iz = iw + 2;
    iy = iz + n1;
    iwdual = iy + *m;

    nnls_(&w[(1) - (1)], &n1, &n1, m, &w[(if__) - (1)], &w[(iy) - (1)], &rnorm, &w[(iwdual) - (1)], &w[(iz) - (1)], &
	    index[(1) - (1)], mode);
    if (*mode != 1) {
	goto L50;
    }
    *mode = 4;
    if (rnorm <= zero) {
	goto L50;
    }

    fac = one - ddot_sl__(m, &h__[(1) - (1)], &c__1, &w[(iy) - (1)], &c__1);
    d__1 = one + fac;
    if (! (d__1 - one > zero)) {
	goto L50;
    }
    *mode = 1;
    fac = one / fac;
    i__1 = *n;
    for (j = 1; j <= i__1; ++j) {

	x[(j) - (1)] = fac * ddot_sl__(m, &g[(j * g_dim1 + 1) - (g_offset)], &c__1, &w[(iy) - (1)], &c__1);
    }
    *xnorm = dnrm2___(n, &x[(1) - (1)], &c__1);

    w[(1) - (1)] = zero;
    dcopy___(m, &w[(1) - (1)], &c__0, &w[(1) - (1)], &c__1);
    daxpy_sl__(m, &fac, &w[(iy) - (1)], &c__1, &w[(1) - (1)], &c__1);

L50:
    return 0;

}

ARMS_FIXED_HD inline int nnls_(double *a, int *mda, int *m, int *
	n, double *b, double *x, double *rnorm, double *w,
	double *z__, int *index, int *mode)
{
    int c__0=0, c__1=1, c__2=2;


    double zero = 0.;
    double one = 1.;
    double factor = .01;

    int a_dim1, a_offset, i__1, i__2;
    double d__1;

    double c__;
    int i__, j, k, l;
    double s, t;

    int ii, jj=0, ip, iz, jz;
    double up;
    int iz1, iz2, npp1, iter;
    double wmax, alpha, asave;
    int itmax, izmax=0, nsetp;

    double unorm;

    a_dim1 = *mda;
    a_offset = 1 + a_dim1;

    *mode = 2;
    if (*m <= 0 || *n <= 0) {
	goto L290;
    }
    *mode = 1;
    iter = 0;
    itmax = *n * 3;

    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {

	index[(i__) - (1)] = i__;
    }
    iz1 = 1;
    iz2 = *n;
    nsetp = 0;
    npp1 = 1;
    x[(1) - (1)] = zero;
    dcopy___(n, &x[(1) - (1)], &c__0, &x[(1) - (1)], &c__1);

L110:
    if (iz1 > iz2 || nsetp >= *m) {
	goto L280;
    }
    i__1 = iz2;
    for (iz = iz1; iz <= i__1; ++iz) {
	j = index[(iz) - (1)];

	i__2 = *m - nsetp;
	w[(j) - (1)] = ddot_sl__(&i__2, &a[(npp1 + j * a_dim1) - (a_offset)], &c__1, &b[(npp1) - (1)], &c__1)
		;
    }

L130:
    wmax = zero;
    i__2 = iz2;
    for (iz = iz1; iz <= i__2; ++iz) {
	j = index[(iz) - (1)];
	if (w[(j) - (1)] <= wmax) {
	    goto L140;
	}
	wmax = w[(j) - (1)];
	izmax = iz;
L140:
	;
    }

    if (wmax <= zero) {
	goto L280;
    }
    iz = izmax;
    j = index[(iz) - (1)];

    asave = a[(npp1 + j * a_dim1) - (a_offset)];
    i__2 = npp1 + 1;
    h12_(&c__1, &npp1, &i__2, m, &a[(j * a_dim1 + 1) - (a_offset)], &c__1, &up, &z__[(1) - (1)], &
	    c__1, &c__1, &c__0);
    unorm = dnrm2___(&nsetp, &a[(j * a_dim1 + 1) - (a_offset)], &c__1);
    t = factor * (d__1 = a[(npp1 + j * a_dim1) - (a_offset)], sl_abs(d__1));
    d__1 = unorm + t;
    if (d__1 - unorm <= zero) {
	goto L150;
    }
    dcopy___(m, &b[(1) - (1)], &c__1, &z__[(1) - (1)], &c__1);
    i__2 = npp1 + 1;
    h12_(&c__2, &npp1, &i__2, m, &a[(j * a_dim1 + 1) - (a_offset)], &c__1, &up, &z__[(1) - (1)], &
	    c__1, &c__1, &c__1);
    if (z__[(npp1) - (1)] / a[(npp1 + j * a_dim1) - (a_offset)] > zero) {
	goto L160;
    }
L150:
    a[(npp1 + j * a_dim1) - (a_offset)] = asave;
    w[(j) - (1)] = zero;
    goto L130;

L160:
    dcopy___(m, &z__[(1) - (1)], &c__1, &b[(1) - (1)], &c__1);
    index[(iz) - (1)] = index[(iz1) - (1)];
    index[(iz1) - (1)] = j;
    ++iz1;
    nsetp = npp1;
    ++npp1;
    i__2 = iz2;
    for (jz = iz1; jz <= i__2; ++jz) {
	jj = index[(jz) - (1)];

	h12_(&c__2, &nsetp, &npp1, m, &a[(j * a_dim1 + 1) - (a_offset)], &c__1, &up, &a[(jj *
		a_dim1 + 1) - (a_offset)], &c__1, mda, &c__1);
    }
    k = sl_min(npp1,*mda);
    w[(j) - (1)] = zero;
    i__2 = *m - nsetp;
    dcopy___(&i__2, &w[(j) - (1)], &c__0, &a[(k + j * a_dim1) - (a_offset)], &c__1);

L180:
    for (ip = nsetp; ip >= 1; --ip) {
	if (ip == nsetp) {
	    goto L190;
	}
	d__1 = -z__[(ip + 1) - (1)];
	daxpy_sl__(&ip, &d__1, &a[(jj * a_dim1 + 1) - (a_offset)], &c__1, &z__[(1) - (1)], &c__1);
L190:
	jj = index[(ip) - (1)];

	z__[(ip) - (1)] /= a[(ip + jj * a_dim1) - (a_offset)];
    }
    ++iter;
    if (iter <= itmax) {
	goto L220;
    }
L210:
    *mode = 3;
    goto L280;

L220:
    alpha = one;
    jj = 0;
    i__2 = nsetp;
    for (ip = 1; ip <= i__2; ++ip) {
	if (z__[(ip) - (1)] > zero) {
	    goto L230;
	}
	l = index[(ip) - (1)];
	t = -x[(l) - (1)] / (z__[(ip) - (1)] - x[(l) - (1)]);
	if (alpha < t) {
	    goto L230;
	}
	alpha = t;
	jj = ip;
L230:
	;
    }
    i__2 = nsetp;
    for (ip = 1; ip <= i__2; ++ip) {
	l = index[(ip) - (1)];

	x[(l) - (1)] = (one - alpha) * x[(l) - (1)] + alpha * z__[(ip) - (1)];
    }

    if (jj == 0) {
	goto L110;
    }

    i__ = index[(jj) - (1)];
L250:
    x[(i__) - (1)] = zero;
    ++jj;
    i__2 = nsetp;
    for (j = jj; j <= i__2; ++j) {
	ii = index[(j) - (1)];
	index[(j - 1) - (1)] = ii;
	dsrotg_(&a[(j - 1 + ii * a_dim1) - (a_offset)], &a[(j + ii * a_dim1) - (a_offset)], &c__, &s);
	t = a[(j - 1 + ii * a_dim1) - (a_offset)];
	dsrot_(n, &a[(j - 1 + a_dim1) - (a_offset)], mda, &a[(j + a_dim1) - (a_offset)], mda, &c__, &s);
	a[(j - 1 + ii * a_dim1) - (a_offset)] = t;
	a[(j + ii * a_dim1) - (a_offset)] = zero;

	dsrot_(&c__1, &b[(j - 1) - (1)], &c__1, &b[(j) - (1)], &c__1, &c__, &s);
    }
    npp1 = nsetp;
    --nsetp;
    --iz1;
    index[(iz1) - (1)] = i__;
    if (nsetp <= 0) {
	goto L210;
    }
    i__2 = nsetp;
    for (jj = 1; jj <= i__2; ++jj) {
	i__ = index[(jj) - (1)];
	if (x[(i__) - (1)] <= zero) {
	    goto L250;
	}

    }
    dcopy___(m, &b[(1) - (1)], &c__1, &z__[(1) - (1)], &c__1);
    goto L180;

L280:
    k = sl_min(npp1,*m);
    i__2 = *m - nsetp;
    *rnorm = dnrm2___(&i__2, &b[(k) - (1)], &c__1);
    if (npp1 > *m) {
	w[(1) - (1)] = zero;
	dcopy___(n, &w[(1) - (1)], &c__0, &w[(1) - (1)], &c__1);
    }

L290:
    return 0;

}

ARMS_FIXED_HD inline int hfti_(double *a, int *mda, int *m, int *
	n, double *b, int *mdb, int *nb, double *tau, int
	*krank, double *rnorm, double *h__, double *g, int *
	ip)
{
    int c__1=1, c__2=2;


    double zero = 0.;
    double factor = .001;

    int a_dim1, a_offset, b_dim1, b_offset, i__1, i__2, i__3;
    double d__1;

    int i__, j, k, l;

    int jb, kp1;
    double tmp, hmax=0;
    int lmax, ldiag;

    a_dim1 = *mda;
    a_offset = 1 + a_dim1;

    b_dim1 = *mdb;
    b_offset = 1 + b_dim1;

    k = 0;
    ldiag = sl_min(*m,*n);
    if (ldiag <= 0) {
	goto L270;
    }

    i__1 = ldiag;
    for (j = 1; j <= i__1; ++j) {
	if (j == 1) {
	    goto L20;
	}
	lmax = j;
	i__2 = *n;
	for (l = j; l <= i__2; ++l) {

	    d__1 = a[(j - 1 + l * a_dim1) - (a_offset)];
	    h__[(l) - (1)] -= d__1 * d__1;

	    if (h__[(l) - (1)] > h__[(lmax) - (1)]) {
		lmax = l;
	    }
	}
	d__1 = hmax + factor * h__[(lmax) - (1)];
	if (d__1 - hmax > zero) {
	    goto L50;
	}
L20:
	lmax = j;
	i__2 = *n;
	for (l = j; l <= i__2; ++l) {
	    h__[(l) - (1)] = zero;
	    i__3 = *m;
	    for (i__ = j; i__ <= i__3; ++i__) {

		d__1 = a[(i__ + l * a_dim1) - (a_offset)];
		h__[(l) - (1)] += d__1 * d__1;
	    }

	    if (h__[(l) - (1)] > h__[(lmax) - (1)]) {
		lmax = l;
	    }
	}
	hmax = h__[(lmax) - (1)];

L50:
	ip[(j) - (1)] = lmax;
	if (ip[(j) - (1)] == j) {
	    goto L70;
	}
	i__2 = *m;
	for (i__ = 1; i__ <= i__2; ++i__) {
	    tmp = a[(i__ + j * a_dim1) - (a_offset)];
	    a[(i__ + j * a_dim1) - (a_offset)] = a[(i__ + lmax * a_dim1) - (a_offset)];

	    a[(i__ + lmax * a_dim1) - (a_offset)] = tmp;
	}
	h__[(lmax) - (1)] = h__[(j) - (1)];

L70:

	i__2 = j + 1;
	i__ = sl_min(i__2,*n);
	i__2 = j + 1;
	i__3 = *n - j;
	h12_(&c__1, &j, &i__2, m, &a[(j * a_dim1 + 1) - (a_offset)], &c__1, &h__[(j) - (1)], &a[(i__ *
		 a_dim1 + 1) - (a_offset)], &c__1, mda, &i__3);

	i__2 = j + 1;
	h12_(&c__2, &j, &i__2, m, &a[(j * a_dim1 + 1) - (a_offset)], &c__1, &h__[(j) - (1)], &b[(
		b_offset) - (b_offset)], &c__1, mdb, nb);
    }

    i__2 = ldiag;
    for (j = 1; j <= i__2; ++j) {

	if ((d__1 = a[(j + j * a_dim1) - (a_offset)], sl_abs(d__1)) <= *tau) {
	    goto L100;
	}
    }
    k = ldiag;
    goto L110;
L100:
    k = j - 1;
L110:
    kp1 = k + 1;

    i__2 = *nb;
    for (jb = 1; jb <= i__2; ++jb) {

	i__1 = *m - k;
	rnorm[(jb) - (1)] = dnrm2___(&i__1, &b[(kp1 + jb * b_dim1) - (b_offset)], &c__1);
    }
    if (k > 0) {
	goto L160;
    }
    i__1 = *nb;
    for (jb = 1; jb <= i__1; ++jb) {
	i__2 = *n;
	for (i__ = 1; i__ <= i__2; ++i__) {

	    b[(i__ + jb * b_dim1) - (b_offset)] = zero;
	}
    }
    goto L270;
L160:
    if (k == *n) {
	goto L180;
    }

    for (i__ = k; i__ >= 1; --i__) {

	i__2 = i__ - 1;
	h12_(&c__1, &i__, &kp1, n, &a[(i__ + a_dim1) - (a_offset)], mda, &g[(i__) - (1)], &a[(
		a_offset) - (a_offset)], mda, &c__1, &i__2);
    }
L180:
    i__2 = *nb;
    for (jb = 1; jb <= i__2; ++jb) {

	for (i__ = k; i__ >= 1; --i__) {

	    i__1 = i__ + 1;
	    j = sl_min(i__1,*n);

	    i__1 = k - i__;
	    b[(i__ + jb * b_dim1) - (b_offset)] = (b[(i__ + jb * b_dim1) - (b_offset)] - ddot_sl__(&i__1, &
		    a[(i__ + j * a_dim1) - (a_offset)], mda, &b[(j + jb * b_dim1) - (b_offset)], &c__1)) /
		    a[(i__ + i__ * a_dim1) - (a_offset)];
	}

	if (k == *n) {
	    goto L240;
	}
	i__1 = *n;
	for (j = kp1; j <= i__1; ++j) {

	    b[(j + jb * b_dim1) - (b_offset)] = zero;
	}
	i__1 = k;
	for (i__ = 1; i__ <= i__1; ++i__) {

	    h12_(&c__2, &i__, &kp1, n, &a[(i__ + a_dim1) - (a_offset)], mda, &g[(i__) - (1)], &b[(jb *
		     b_dim1 + 1) - (b_offset)], &c__1, mdb, &c__1);
	}

L240:
	for (j = ldiag; j >= 1; --j) {
	    if (ip[(j) - (1)] == j) {
		goto L250;
	    }
	    l = ip[(j) - (1)];
	    tmp = b[(l + jb * b_dim1) - (b_offset)];
	    b[(l + jb * b_dim1) - (b_offset)] = b[(j + jb * b_dim1) - (b_offset)];
	    b[(j + jb * b_dim1) - (b_offset)] = tmp;
L250:
	    ;
	}
    }
L270:
    *krank = k;
    return 0;

}

ARMS_FIXED_HD inline int h12_(int *mode, int *lpivot, int *l1,
	int *m, double *u, int *iue, double *up, double *
	c__, int *ice, int *icv, int *ncv)
{



    double one = 1.;
    double zero = 0.;

    int u_dim1, u_offset, i__1, i__2;
    double d__1;

    double b;
    int i__, j, i2, i3, i4;
    double cl, sm;
    int incr;
    double clinv;

    u_dim1 = *iue;
    u_offset = 1 + u_dim1;

    if (0 >= *lpivot || *lpivot >= *l1 || *l1 > *m) {
	goto L80;
    }
    cl = (d__1 = u[(*lpivot * u_dim1 + 1) - (u_offset)], sl_abs(d__1));
    if (*mode == 2) {
	goto L30;
    }

    i__1 = *m;
    for (j = *l1; j <= i__1; ++j) {
	sm = (d__1 = u[(j * u_dim1 + 1) - (u_offset)], sl_abs(d__1));

	cl = sl_max(sm,cl);
    }
    if (cl <= zero) {
	goto L80;
    }
    clinv = one / cl;

    d__1 = u[(*lpivot * u_dim1 + 1) - (u_offset)] * clinv;
    sm = d__1 * d__1;
    i__1 = *m;
    for (j = *l1; j <= i__1; ++j) {

	d__1 = u[(j * u_dim1 + 1) - (u_offset)] * clinv;
	sm += d__1 * d__1;
    }
    cl *= sqrt(sm);
    if (u[(*lpivot * u_dim1 + 1) - (u_offset)] > zero) {
	cl = -cl;
    }
    *up = u[(*lpivot * u_dim1 + 1) - (u_offset)] - cl;
    u[(*lpivot * u_dim1 + 1) - (u_offset)] = cl;
    goto L40;

L30:
    if (cl <= zero) {
	goto L80;
    }
L40:
    if (*ncv <= 0) {
	goto L80;
    }
    b = *up * u[(*lpivot * u_dim1 + 1) - (u_offset)];
    if (b >= zero) {
	goto L80;
    }
    b = one / b;
    i2 = 1 - *icv + *ice * (*lpivot - 1);
    incr = *ice * (*l1 - *lpivot);
    i__1 = *ncv;
    for (j = 1; j <= i__1; ++j) {
	i2 += *icv;
	i3 = i2 + incr;
	i4 = i3;
	sm = c__[(i2) - (1)] * *up;
	i__2 = *m;
	for (i__ = *l1; i__ <= i__2; ++i__) {
	    sm += c__[(i3) - (1)] * u[(i__ * u_dim1 + 1) - (u_offset)];

	    i3 += *ice;
	}
	if (sm == zero) {
	    goto L70;
	}
	sm *= b;
	c__[(i2) - (1)] += sm * *up;
	i__2 = *m;
	for (i__ = *l1; i__ <= i__2; ++i__) {
	    c__[(i4) - (1)] += sm * u[(i__ * u_dim1 + 1) - (u_offset)];

	    i4 += *ice;
	}
L70:
	;
    }
L80:
    return 0;

}

ARMS_FIXED_HD inline int ldl_(int *n, double *a, double *z__,
	double *sigma, double *w)
{



    double zero = 0.;
    double one = 1.;
    double four = 4.;
    double epmach = 2.22e-16;

    int i__1, i__2;

    int i__, j;
    double t, u, v;
    int ij;
    double tp=0, beta, gamma, alpha, delta;

    if (*sigma == zero) {
	goto L280;
    }
    ij = 1;
    t = one / *sigma;
    if (*sigma > zero) {
	goto L220;
    }

    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {

	w[(i__) - (1)] = z__[(i__) - (1)];
    }
    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {
	v = w[(i__) - (1)];
	t += v * v / a[(ij) - (1)];
	i__2 = *n;
	for (j = i__ + 1; j <= i__2; ++j) {
	    ++ij;

	    w[(j) - (1)] -= v * a[(ij) - (1)];
	}

	++ij;
    }
    if (t >= zero) {
	t = epmach / *sigma;
    }
    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {
	j = *n + 1 - i__;
	ij -= i__;
	u = w[(j) - (1)];
	w[(j) - (1)] = t;

	t -= u * u / a[(ij) - (1)];
    }
L220:

    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {
	v = z__[(i__) - (1)];
	delta = v / a[(ij) - (1)];
	if (*sigma < zero) {
	    tp = w[(i__) - (1)];
	}
	if (*sigma > zero) {
	    tp = t + delta * v;
	}
	alpha = tp / t;
	a[(ij) - (1)] = alpha * a[(ij) - (1)];
	if (i__ == *n) {
	    goto L280;
	}
	beta = delta / tp;
	if (alpha > four) {
	    goto L240;
	}
	i__2 = *n;
	for (j = i__ + 1; j <= i__2; ++j) {
	    ++ij;
	    z__[(j) - (1)] -= v * a[(ij) - (1)];

	    a[(ij) - (1)] += beta * z__[(j) - (1)];
	}
	goto L260;
L240:
	gamma = t / tp;
	i__2 = *n;
	for (j = i__ + 1; j <= i__2; ++j) {
	    ++ij;
	    u = a[(ij) - (1)];
	    a[(ij) - (1)] = gamma * u + beta * z__[(j) - (1)];

	    z__[(j) - (1)] -= v * u;
	}
L260:
	++ij;

	t = tp;
    }
L280:
    return 0;


}

ARMS_FIXED_HD inline int daxpy_sl__(int *n, double *da, double *dx,
	int *incx, double *dy, int *incy)
{



    int i__1;

    int i__, m, ix, iy, mp1;

    if (*n <= 0) {
	return 0;
    }
    if (*da == 0.) {
	return 0;
    }
    if (*incx == 1 && *incy == 1) {
	goto L20;
    }

    ix = 1;
    iy = 1;
    if (*incx < 0) {
	ix = (-(*n) + 1) * *incx + 1;
    }
    if (*incy < 0) {
	iy = (-(*n) + 1) * *incy + 1;
    }
    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {
	dy[(iy) - (1)] += *da * dx[(ix) - (1)];
	ix += *incx;
	iy += *incy;

    }
    return 0;

L20:
    m = *n % 4;
    if (m == 0) {
	goto L40;
    }
    i__1 = m;
    for (i__ = 1; i__ <= i__1; ++i__) {
	dy[(i__) - (1)] += *da * dx[(i__) - (1)];

    }
    if (*n < 4) {
	return 0;
    }
L40:
    mp1 = m + 1;
    i__1 = *n;
    for (i__ = mp1; i__ <= i__1; i__ += 4) {
	dy[(i__) - (1)] += *da * dx[(i__) - (1)];
	dy[(i__ + 1) - (1)] += *da * dx[(i__ + 1) - (1)];
	dy[(i__ + 2) - (1)] += *da * dx[(i__ + 2) - (1)];
	dy[(i__ + 3) - (1)] += *da * dx[(i__ + 3) - (1)];

    }
    return 0;

}

ARMS_FIXED_HD inline int dcopy___(int *n, double *dx, int *incx,
	double *dy, int *incy)
{



    int i__1;

    int i__, m, ix, iy, mp1;

    if (*n <= 0) {
	return 0;
    }
    if (*incx == 1 && *incy == 1) {
	goto L20;
    }

    ix = 1;
    iy = 1;
    if (*incx < 0) {
	ix = (-(*n) + 1) * *incx + 1;
    }
    if (*incy < 0) {
	iy = (-(*n) + 1) * *incy + 1;
    }
    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {
	dy[(iy) - (1)] = dx[(ix) - (1)];
	ix += *incx;
	iy += *incy;

    }
    return 0;

L20:
    m = *n % 7;
    if (m == 0) {
	goto L40;
    }
    i__1 = m;
    for (i__ = 1; i__ <= i__1; ++i__) {
	dy[(i__) - (1)] = dx[(i__) - (1)];

    }
    if (*n < 7) {
	return 0;
    }
L40:
    mp1 = m + 1;
    i__1 = *n;
    for (i__ = mp1; i__ <= i__1; i__ += 7) {
	dy[(i__) - (1)] = dx[(i__) - (1)];
	dy[(i__ + 1) - (1)] = dx[(i__ + 1) - (1)];
	dy[(i__ + 2) - (1)] = dx[(i__ + 2) - (1)];
	dy[(i__ + 3) - (1)] = dx[(i__ + 3) - (1)];
	dy[(i__ + 4) - (1)] = dx[(i__ + 4) - (1)];
	dy[(i__ + 5) - (1)] = dx[(i__ + 5) - (1)];
	dy[(i__ + 6) - (1)] = dx[(i__ + 6) - (1)];

    }
    return 0;

}

ARMS_FIXED_HD inline double ddot_sl__(int *n, double *dx, int *incx, double *
	dy, int *incy)
{



    int i__1;
    double ret_val;

    int i__, m, ix, iy, mp1;
    double dtemp;

    ret_val = 0.;
    dtemp = 0.;
    if (*n <= 0) {
	return ret_val;
    }
    if (*incx == 1 && *incy == 1) {
	goto L20;
    }

    ix = 1;
    iy = 1;
    if (*incx < 0) {
	ix = (-(*n) + 1) * *incx + 1;
    }
    if (*incy < 0) {
	iy = (-(*n) + 1) * *incy + 1;
    }
    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {
	dtemp += dx[(ix) - (1)] * dy[(iy) - (1)];
	ix += *incx;
	iy += *incy;

    }
    ret_val = dtemp;
    return ret_val;

L20:
    m = *n % 5;
    if (m == 0) {
	goto L40;
    }
    i__1 = m;
    for (i__ = 1; i__ <= i__1; ++i__) {
	dtemp += dx[(i__) - (1)] * dy[(i__) - (1)];

    }
    if (*n < 5) {
	goto L60;
    }
L40:
    mp1 = m + 1;
    i__1 = *n;
    for (i__ = mp1; i__ <= i__1; i__ += 5) {
	dtemp = dtemp + dx[(i__) - (1)] * dy[(i__) - (1)] + dx[(i__ + 1) - (1)] * dy[(i__ + 1) - (1)] + dx[(
		i__ + 2) - (1)] * dy[(i__ + 2) - (1)] + dx[(i__ + 3) - (1)] * dy[(i__ + 3) - (1)] + dx[(i__ +
		4) - (1)] * dy[(i__ + 4) - (1)];

    }
L60:
    ret_val = dtemp;
    return ret_val;

}

ARMS_FIXED_HD inline double dnrm1_(int *n, double *x, int *i__, int *j)
{
    (void)n; // Original vector extent; this routine uses the inclusive i/j slice.



    double zero = 0.;
    double one = 1.;

    int i__1;
    double ret_val, d__1, d__2, d__3;

    int k;
    double sum, temp, scale, snormx;

    snormx = zero;
    i__1 = *j;
    for (k = *i__; k <= i__1; ++k) {

	d__2 = snormx, d__3 = (d__1 = x[(k) - (1)], sl_abs(d__1));
	snormx = sl_max(d__2,d__3);
    }
    ret_val = snormx;
    if (snormx == zero) {
	return ret_val;
    }
    scale = snormx;
    if (snormx >= one) {
	scale = sqrt(snormx);
    }
    sum = zero;
    i__1 = *j;
    for (k = *i__; k <= i__1; ++k) {
	temp = zero;
	if ((d__1 = x[(k) - (1)], sl_abs(d__1)) + scale != scale) {
	    temp = x[(k) - (1)] / snormx;
	}
	if (one + temp != one) {
	    sum += temp * temp;
	}

    }
    sum = sqrt(sum);
    ret_val = snormx * sum;
    return ret_val;

}

ARMS_FIXED_HD inline double dnrm2___(int *n, double *dx, int *incx)
{



    double zero = 0.;
    double one = 1.;
    double cutlo = 8.232e-11;
    double cuthi = 1.304e19;

    int i__1, i__2;
    double ret_val, d__1;

    int i__, j, nn;
    double sum, xmax=0;
    int next;
    double hitest;

    if (*n > 0) {
	goto L10;
    }
    ret_val = zero;
    goto L300;
L10:
    next = 0;

    sum = zero;
    nn = *n * *incx;

    i__ = 1;
L20:
    switch (next) {
	case 0: goto L30;
	case 1: goto L50;
	case 2: goto L70;
	case 3: goto L110;
    }
L30:
    if ((d__1 = dx[(i__) - (1)], sl_abs(d__1)) > cutlo) {
	goto L85;
    }
    next = 1;

    xmax = zero;

L50:
    if (dx[(i__) - (1)] == zero) {
	goto L200;
    }
    if ((d__1 = dx[(i__) - (1)], sl_abs(d__1)) > cutlo) {
	goto L85;
    }

    next = 2;

    goto L105;

L100:
    i__ = j;
    next = 3;

    sum = sum / dx[(i__) - (1)] / dx[(i__) - (1)];
L105:
    xmax = (d__1 = dx[(i__) - (1)], sl_abs(d__1));
    goto L115;

L70:
    if ((d__1 = dx[(i__) - (1)], sl_abs(d__1)) > cutlo) {
	goto L75;
    }

L110:
    if ((d__1 = dx[(i__) - (1)], sl_abs(d__1)) <= xmax) {
	goto L115;
    }

    d__1 = xmax / dx[(i__) - (1)];
    sum = one + sum * (d__1 * d__1);
    xmax = (d__1 = dx[(i__) - (1)], sl_abs(d__1));
    goto L200;
L115:

    d__1 = dx[(i__) - (1)] / xmax;
    sum += d__1 * d__1;
    goto L200;

L75:
    sum = sum * xmax * xmax;

L85:
    hitest = cuthi / (float) (*n);

    i__1 = nn;
    i__2 = *incx;
    for (j = i__; i__2 < 0 ? j >= i__1 : j <= i__1; j += i__2) {
	if ((d__1 = dx[(j) - (1)], sl_abs(d__1)) >= hitest) {
	    goto L100;
	}

	d__1 = dx[(j) - (1)];
	sum += d__1 * d__1;
    }
    ret_val = sqrt(sum);
    goto L300;
L200:
    i__ += *incx;
    if (i__ <= nn) {
	goto L20;
    }

    ret_val = xmax * sqrt(sum);
L300:
    return ret_val;

}

ARMS_FIXED_HD inline int dsrot_(int *n, double *dx, int *incx,
	double *dy, int *incy, double *c__, double *s)
{



    int i__1;

    int i__, ix, iy;
    double dtemp;

    if (*n <= 0) {
	return 0;
    }
    if (*incx == 1 && *incy == 1) {
	goto L20;
    }

    ix = 1;
    iy = 1;
    if (*incx < 0) {
	ix = (-(*n) + 1) * *incx + 1;
    }
    if (*incy < 0) {
	iy = (-(*n) + 1) * *incy + 1;
    }
    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {
	dtemp = *c__ * dx[(ix) - (1)] + *s * dy[(iy) - (1)];
	dy[(iy) - (1)] = *c__ * dy[(iy) - (1)] - *s * dx[(ix) - (1)];
	dx[(ix) - (1)] = dtemp;
	ix += *incx;
	iy += *incy;

    }
    return 0;

L20:
    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {
	dtemp = *c__ * dx[(i__) - (1)] + *s * dy[(i__) - (1)];
	dy[(i__) - (1)] = *c__ * dy[(i__) - (1)] - *s * dx[(i__) - (1)];
	dx[(i__) - (1)] = dtemp;

    }
    return 0;

}

ARMS_FIXED_HD inline int dsrotg_(double *da, double *db, double *c__,
	double *s)
{



    double one = 1.;
    double zero = 0.;

    double d__1, d__2;

    double r__, z__, roe, scale;

    roe = *db;
    if (sl_abs(*da) > sl_abs(*db)) {
	roe = *da;
    }
    scale = sl_abs(*da) + sl_abs(*db);
    if (scale != zero) {
	goto L10;
    }
    *c__ = one;
    *s = zero;
    r__ = zero;
    goto L20;
L10:

    d__1 = *da / scale;

    d__2 = *db / scale;
    r__ = scale * sqrt(d__1 * d__1 + d__2 * d__2);
    r__ = d_sign(&one, &roe) * r__;
    *c__ = *da / r__;
    *s = *db / r__;
L20:
    z__ = *s;
    if (sl_abs(*c__) > zero && sl_abs(*c__) <= *s) {
	z__ = one / *c__;
    }
    *da = r__;
    *db = z__;
    return 0;

}

ARMS_FIXED_HD inline int dscal_sl__(int *n, double *da, double *dx,
	int *incx)
{



    int i__1, i__2;

    int i__, m, mp1, nincx;

    if (*n <= 0) {
	return 0;
    }
    if (*incx == 1) {
	goto L20;
    }

    nincx = *n * *incx;
    i__1 = nincx;
    i__2 = *incx;
    for (i__ = 1; i__2 < 0 ? i__ >= i__1 : i__ <= i__1; i__ += i__2) {
	dx[(i__) - (1)] = *da * dx[(i__) - (1)];

    }
    return 0;

L20:
    m = *n % 5;
    if (m == 0) {
	goto L40;
    }
    i__2 = m;
    for (i__ = 1; i__ <= i__2; ++i__) {
	dx[(i__) - (1)] = *da * dx[(i__) - (1)];

    }
    if (*n < 5) {
	return 0;
    }
L40:
    mp1 = m + 1;
    i__2 = *n;
    for (i__ = mp1; i__ <= i__2; i__ += 5) {
	dx[(i__) - (1)] = *da * dx[(i__) - (1)];
	dx[(i__ + 1) - (1)] = *da * dx[(i__ + 1) - (1)];
	dx[(i__ + 2) - (1)] = *da * dx[(i__ + 2) - (1)];
	dx[(i__ + 3) - (1)] = *da * dx[(i__ + 3) - (1)];
	dx[(i__ + 4) - (1)] = *da * dx[(i__ + 4) - (1)];

    }
    return 0;

}

ARMS_FIXED_HD inline int bound_(int *n, double *x, double *xl,
	double *xu)
{



    int i__1;

    int i__;

    i__1 = *n;
    for (i__ = 1; i__ <= i__1; ++i__) {

	if (xl[(i__) - (1)] == xl[(i__) - (1)] && x[(i__) - (1)] < xl[(i__) - (1)]) {
	    x[(i__) - (1)] = xl[(i__) - (1)];
	} else if (xu[(i__) - (1)] == xu[(i__) - (1)] && x[(i__) - (1)] > xu[(i__) - (1)]) {
	    x[(i__) - (1)] = xu[(i__) - (1)];
	}
    }
    return 0;

}
}}
