Curved-layer transport benchmark (Burman 2009, Section 5)

From this supplementary directory, using Python with NumPy, SciPy, Matplotlib
and Pillow:
  python curved_layer.py --output curved_layer_results.json
  python ValidateCurvedLayer.py
  python MakeCurvedLayerFigure.py

The default run gives five uniform meshes and 60 adaptive meshes for each
width 0.01 and 1e-8, starting with 81 nodal unknowns. All h_T < 1.
The JSON and CSV contain all scalar measurements. The 130 NPZ files contain
coordinates, connectivity, nodal values and local squared indicators; they
also allow independent quadrature checks without rerunning the full sequence.

The velocity has unit magnitude and zero divergence. Reaction is 0.1, the
volume source is zero, and inflow data come from the analytic solution.
No diffusion is present: epsilon in this experiment is the layer width.
The penalty coefficient is 0.01 (beta dot n)^2 with face-length-squared weight.
The reported error norms omit the penalty, as in manuscript equation (3.3).
Contraction compares both errors with the same fine-mesh diameter weights.

Marking uses eta_T^2 >= 0.5 max eta_K^2; face penalties are divided equally
between neighboring triangles. Marked edges are refined with conforming
longest-edge bisection closure. Each recorded triangle has minimum angle 45 deg.
Degrees of freedom compare spatial efficiency, not cumulative solver runtime.

Error quadrature splits the polar radius at the prescribed layer. The 1e-8
layer is not replaced by a discontinuity or a mesh-dependent transition.
The validation section in the JSON records four higher-order checks, mesh
consistency, an affine patch check and algebraic residuals. These checks are
floating-point diagnostics, not rigorous quadrature error enclosures.
