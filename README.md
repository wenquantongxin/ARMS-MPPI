# ARMS-MPPI

Articulation-reaction-aware motion-subspace MPPI for obstacle avoidance by a
three-module virtual track train. The Linux host exchanges 18 commands and
132 feedback channels with SIMPACK Realtime every 5 ms. SIMPACK integrates
at 1 ms. MPPI updates every 100 ms and EA-MPC every 10 ms.

## Requirements

- Linux x86-64, GCC 13 or newer with C++20, CMake 3.20 or newer, Make and Bash.
- NVIDIA GPU and driver, `nvidia-smi`, and a compatible CUDA Toolkit with
  `nvcc` and cuRAND development headers.
- Licensed SIMPACK 2021x with the solver and Linux Realtime API installed.
- For EA-MPC only, `python3` on PATH must be Python 3.13 with
  [NumPy 2.1.3 and SciPy 1.15.3](ea_mpc/requirements.txt) installed.

## Build

From the repository root, pass the SIMPACK installation directory containing
`run/` as the only argument. The build uses the local Realtime headers and
static library. It downloads no dependencies.

```sh
./build.sh "$SIMPACK_ROOT"
```

## Run

Select a scenario and method. Each invocation prepares its own copy of the
vehicle model, imports the corresponding rolling equilibrium and starts the
local SIMPACK solver.

```sh
./build/arms_mppi single_stationary ARMS-MPPI --seed 1
```

| Scenario | Obstacles | Initial speed |
| --- | --- | --- |
| `single_stationary` | Single stationary obstacle | 6 m/s |
| `single_moving` | Single moving obstacle | 8 m/s |
| `successive_straight` | Successive obstacles on a straight road | 6 m/s |
| `successive_curve` | Successive obstacles on a curve | 8 m/s |

| Method argument | Options |
| --- | --- |
| `MPPI`, `MSS-MPPI`, `PRS-MPPI`, `ARMS-MPPI` | `--seed` from 1 to 5, default 1 |
| `"MPPI with ARF penalty"` | Same seeds and a required `--weight` of 1000, 3000, 10000, 30000 or 100000 |
| `EA-MPC` | Required `--weight` of 0, 1e-5, 1e-4, 1e-3 or 0.1 |

```sh
./build/arms_mppi successive_straight "MPPI with ARF penalty" --seed 1 --weight 10000
./build/arms_mppi successive_curve EA-MPC --weight 1e-4
```

Runs use the [scenario files](config/scenarios), [method presets](config/methods.json)
and [equilibria](simpack/equilibrium). Each writes `feedback.csv` and `commands.csv`
to a new directory under `runs/`. Use `--output DIR` to specify a new directory.
Commands include both controller targets and the inputs applied after wheel-load
and rate limits. The [interface definition](simpack/io_contract.json) lists the channels.

## Licensing

The code is licensed under [Apache-2.0](LICENSE). The vehicle and tire models,
equilibria, interface data and scenario and method parameters in `simpack/`
and `config/` are licensed under [CC BY 4.0](LICENSES/CC-BY-4.0.txt).
The preparation script is code. See [third-party notices](THIRD_PARTY_NOTICES.md).
