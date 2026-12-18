# Third-party notices

## JSON

[JSON for Modern C++ 3.12.0](https://github.com/nlohmann/json/releases/tag/v3.12.0)
is included as a single header. The [MIT license](third_party/nlohmann/LICENSE.MIT)
and the embedded notices apply.

## Wheel allocation

The three solvers in [third_party/scipy](third_party/scipy) are C++/CUDA adaptations
of [SciPy 1.15.2 optimize](https://github.com/scipy/scipy/tree/v1.15.2/scipy/optimize).
They use fixed workspaces, double precision and local small-matrix operations.
See the [BSD 3-Clause license](third_party/scipy/LICENSE) and the notices in the source files.

- L-BFGS-B derives from `__lbfgsb.c`, the C translation of L-BFGS-B 3.0.
- SLSQP derives from Kraft's Algorithm 733 in `slsqp/slsqp_optmz.f`. The original
  algorithm was released under BSD terms by permission of the author and ACM in 2007.
  The translation uses zero-based indexing and the Armijo line search.
- The dense trust-region reflective solver follows `_lsq/trf_linear.py` and `_lsq/common.py`.

## SIMPACK

SIMPACK and the Realtime API are supplied by the user's licensed SIMPACK installation.
The C++ communication wrapper in `cosim/` is distributed under Apache-2.0 with the
copyright holder's permission.
