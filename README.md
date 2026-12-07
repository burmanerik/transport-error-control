# Adaptive error control for transport equations

Reproducibility code and data for Erik Burman's review, **Adaptive error control
for transport equations: saturation, stabilization, and residual certification**,
prepared for *Advances in Applied Mechanics*, volume 64.

The examples use continuous piecewise affine finite elements with continuous
interior penalty (CIP) stabilization. They examine transverse resolution,
saturation, residual scaling, noncoercive transport, convection–diffusion layers,
and certification using conforming quadratic reconstruction or a global
residual-minimizing auxiliary solve.

## Quick start

Python 3.13 is the locally tested interpreter. From this directory:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py verify
python reproduce.py smoke
python reproduce.py figures --workdir runs/figures
```

On Windows, activate with `.venv\Scripts\activate`. The numerical dependencies
are NumPy and SciPy; plotting also uses Matplotlib and Pillow. No external
finite element library or LaTeX installation is required.

`verify` checks the supplied files against their hashes. `smoke` runs small
manufactured-solution, energy, penalty-scaling, reconstruction, and kernel
checks. `figures` recreates all six chapter figures from the saved results,
including EPS and 600-dpi TIFF in color and black and white. The output is
`runs/figures/figures/`. All runner commands use a working copy, preserving the
reference supplement. An existing runner workspace can be reused explicitly.

## Chapter-to-code map

| Chapter material | Main programs | Saved inputs/results |
|---|---|---|
| Transverse resolution and saturation; Figure 1 | `transport_experiments.py` | `results.json`, `scalar.csv` |
| Direct/weighted residuals; Figure 2 | `cip_certification.py` | `cip_certification_results.json`, `cip_runs.csv` |
| Certification and reconstruction; Figure 3 | `cip_certification.py` | `cip_certification_results.json`, `cip_certificates.csv` |
| Pure advection and negative reaction | `cip_certification.py` | Runs with reaction 0 and -1 in the same JSON |
| Convection–diffusion layer; Figure 4 | `convection_diffusion.py`, `halfplane_layer.py` | `convection_diffusion_results.json`, corresponding CSV |
| Curved layer and adaptation; Figure 5 | `curved_layer.py` | `curved_layer_results.json`, 130 mesh/solution NPZ files, corresponding CSV |
| Curved-layer certification discussion | `curved_certification/` programs | Local recovery, uniform/adaptive P2 results, fields and validation records |
| Residual/error relations; Figure 6 | `MakeResidualFigure.py` | Analytical schematic |

All programs in this table are under `supplementary/`. JSON files retain the
recorded measurements and checks; CSV files are convenient extracts. The
existing solvers write JSON and NPZ; CSV extracts are not refreshed by reruns.
Plotting reads JSON/NPZ, so rerun figures use the recomputed quantities.

## Rerun experiments

```sh
python reproduce.py run all --workdir runs/full
python reproduce.py validate all --workdir runs/full
python reproduce.py figures --workdir runs/full
```

For individual groups, replace `all` in the run command with `transport`,
`cip`, `layer`, `curved`, or `certification`. Validation targets are `layer`,
`curved`, and `certification`. Full runs and high-order certification checks
can take substantial time. The short smoke checks provide an installation
check; they do not recompute the full chapter.

The complete run includes 56 convection–diffusion cases and 130 curved-layer
CIP computations. The adaptive P2 certificate stops on successful half
contraction, after 20 solves, or after a solve reaches at least 30,000
auxiliary unknowns. The last mesh can exceed that threshold: the recorded
sharp-layer run has 35,929 unknowns. Detailed commands and interpretation
are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Interpretation

The tests use floating-point arithmetic and numerical quadrature. The
mathematical bounds depend on the continuous stability and discretization
hypotheses stated in the chapter. The saturation estimator has conditional
reliability. The convection–diffusion weight comparison is a numerical
diagnostic. The smooth curved-layer certificate passes within the recorded
budget; the sharp-layer certificate remains inconclusive at that budget.
In this curved transport example, epsilon denotes layer width; in the
convection–diffusion example it denotes diffusion.

## Citation and release

Citation metadata is in [CITATION.cff](CITATION.cff). The associated chapter is
in preparation; publication identifiers can be added when assigned.
[Provenance](docs/PROVENANCE.md) records the source and scope of this package.
[Publishing instructions](docs/PUBLISHING.md) give the GitHub upload commands
and code-availability wording. The repository owner, public release, and
code/data licence remain author choices; no licence has been assigned in
this prepared package.
