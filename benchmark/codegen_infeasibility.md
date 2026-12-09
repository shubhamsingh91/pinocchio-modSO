# Why the CasADi-codegen baselines cannot be evaluated at humanoid scale

Measured on the paper's benchmark machine: Intel Core i5-12400, 31 GB RAM,
Ubuntu 22.04, gcc 11 `-O3 -march=native`, Pinocchio 4.1.0, CasADi 3.6.3.

The three AD baselines (case1 = AD Hessian of `lambda^T tau`, case2a = AD over
the full first-order algorithm, case2b = AD over the modified first-order
algorithm) are evaluated by generating C with CasADi and compiling it to a
shared library. The analytical algorithm has no such step.

## Generated code size (measured)

| model            |  n | ID C (MB) | FD C (MB) | FD/ID |
|------------------|---:|----------:|----------:|------:|
| double_pendulum  |  2 |      0.04 |      0.06 | 1.77x |
| ur3_robot        |  6 |       1.6 |       3.6 | 2.19x |
| hyq_f            | 18 |       9.7 |      40.3 | 4.17x |
| atlas_f          | 36 |      39.7 |  ~166 (*) |     - |
| talos_full_v2_f  | 50 |      77.0 |  ~321 (*) |     - |

(*) projected: measured ID size x the measured FD/ID ratio at hyq (4.17x).
Not generated, because the compile step below is already infeasible.

## Compile cost (measured)

| unit                        | C size  | gcc -O3 wall time | peak cc1 RSS |
|-----------------------------|--------:|------------------:|-------------:|
| hyq_f  ID   case1           |  1.5 MB |            1 m 37 |            - |
| talos  ID   case2a          | 42.9 MB |           10 m 52 |            - |
| hyq_f  FD   case1           | 11.9 MB |          **47 m** |            - |
| hyq_f  FD   case2a          | 20.7 MB |         > 54 m    |  **8.56 GB** |

Full ID codegen across all five models: **30 min 6 s**.
FD codegen for hyq alone (n=18) exceeds **1 h 40 m**.

## The memory wall

From the hyq FD case2a measurement, gcc `-O3` peak memory scales at

    ~0.41 GB of RAM per MB of generated C

The largest single FD translation unit is case2a, which is ~51% of a model's
generated FD code (20.7 / 40.3 MB at hyq). Projecting:

| model           |  n | projected FD case2a C | projected peak RSS | machine |
|-----------------|---:|----------------------:|-------------------:|--------:|
| atlas_f         | 36 |                ~85 MB |            ~35 GB  |   31 GB |
| talos_full_v2_f | 50 |               ~165 MB |            ~68 GB  |   31 GB |

Both exceed the available 31 GB, atlas marginally and talos by ~2.2x. This is
why the AD-codegen entries for atlas_f and talos_full_v2_f are recorded as -1
(unavailable) in `data/modFD_SO/`, and why the corresponding bars are absent
from the FD figure.

## Why this matters for the comparison

The runtime bars understate the practical gap. The analytical algorithm
requires no code generation, no compilation, and no additional memory: it is a
direct function call valid for any model. The AD-codegen baselines require a
per-model offline step costing tens of minutes to many hours, and at humanoid
scale that step cannot complete at all on a normal workstation.
