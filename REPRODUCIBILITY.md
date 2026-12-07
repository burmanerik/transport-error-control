# Reproducing the numerical examples

## Three levels of reproduction

1. **Inspect and replot recorded results.** Run `python reproduce.py verify`,
   then `python reproduce.py figures --workdir runs/figures`. Figure generation
   reads the supplied JSON and NPZ files and performs no finite element solves.
2. **Check installation and representative identities.** Run
   `python reproduce.py smoke --workdir runs/smoke`. The output JSON records
   package versions and numerical defects. This includes affine consistency
   for positive, zero and negative reaction; the correction equation; quadratic
   reconstruction; convection–diffusion consistency including zero diffusion;
   half-plane kernel quadrature; and a curved P2 manufactured-solution solve.
3. **Recompute the experiment sequences.** Run `run all`, then `validate all`,
   then `figures`, with a common new `--workdir` as shown in README.md.

Reference files remain under `supplementary/`. Every computation runs in a
copy below the selected workspace. The runner checks the reference hashes
before and after execution. Reusing a workspace intentionally replaces that
workspace's earlier result files. A failed process returns a nonzero exit
status and leaves its partial results available for inspection.

## Full run order

| Runner group | Programs, in order | Main output |
|---|---|---|
| `transport` | `transport_experiments.py` | `results.json` |
| `cip` | `cip_certification.py` | `cip_certification_results.json` |
| `layer` | `convection_diffusion.py` | `convection_diffusion_results.json` |
| `curved` | `curved_layer.py` | `curved_layer_results.json` and 130 NPZ files |
| `certification` | `run_certification.py`, `residual_minimization.py`, `adaptive_certification.py` | Three result JSONs and auxiliary-field NPZ files |

The curved run copies the required recomputed meshes into the certification
input directory. Running certification alone starts from the saved meshes
already supplied in that directory. A common workspace links a recomputed
curved run to subsequent certification. Figure generation reads that same
workspace's result files. The earlier system cases retained in the transport
driver are ancillary to this scalar review.

## More demanding validation

`validate layer` compares exact-solution quadrature and a finite-difference
PDE defect, then repeats representative assemblies and measurements at higher
order. It writes `reproduced_layer_validation.json`.

`validate curved` checks mesh nesting and geometry, higher-order error
quadrature and assembly. It updates the copied `curved_layer_results.json`.

`validate certification` checks quadratic polynomial reproduction and
re-evaluates the final adaptive certificates and representative local
recoveries at higher quadrature order. It writes
`curved_certification/validation_results.json`. These high-order checks can
be expensive, particularly for the sharp-layer case.

The recorded results include validation from the original experiments. The
repository-preparation check is documented separately in VALIDATION.md.

## Files and interpretation

NPZ archives contain NumPy arrays. Curved CIP archives include coordinates
`pts`, connectivity `tri`, nodal values `u`, and local squared indicators
`eta`. Adaptive certificate archives include `pts`, `tri`, the quadratic
local field `local`, global coefficients `z`, the companion `cip` field, and
`indicator`. Load with `numpy.load(path, allow_pickle=False)`.

The smooth curved-layer final auxiliary field has 11,710 unknowns and
relative defect about 0.265. Transfer to the CIP field with 3,048 unknowns
has relative defect about 0.309. Both pass the threshold 1/3 for certified
half contraction. The sharp-layer field has 35,929 auxiliary unknowns and
relative defect about 0.903, so the test is inconclusive within this budget.
These are L2 certificates. The graph-norm saturation assertion has its own
additional requirements in the chapter.

In the convection–diffusion benchmark, the literal discontinuous inflow has
infinite global gradient error for positive diffusion. Its gradient-based
entries are represented by null. The shifted smooth-inflow companion uses
exactly sqrt(epsilon) times the gradient-error norm plus the field-error norm.
Timing fields depend on the computer and sparse solver. Small numerical
changes across platforms and dependency versions are expected.
