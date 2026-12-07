# Repository preparation checks

Checked on 6 December 2026 using Python 3.13.12 on macOS/Apple silicon,
NumPy 2.4.2, SciPy 1.18.0, Matplotlib 3.10.8, and Pillow 12.1.1.

- All 222 reference files match their SHA-256 manifest.
- All packaged Python sources parse and saved JSON files load.
- The runner's smoke checks pass. The affine checks are below 1e-14;
  correction-equation and energy defects are below 1e-14. The curved P2
  manufactured-solution error is about 4.6e-13, with algebraic residual
  4.7e-14. Full recorded values are in `docs/smoke-results.json`.
- All six figures regenerate from saved data in both color and black and
  white, producing 12 EPS and 12 TIFF files. Every TIFF is 600 dpi.
- The generated TIFFs for Figures 1, 2, 3 and 6 are pixel-identical to the
  submission artwork. Figures 4 and 5 were compared visually: the plotted
  fields, curves and labels agree, with minor rendering/layout differences.
  File dimensions and pixel-comparison outcomes are in `docs/figure-check.json`.
- Reference hashes are unchanged after the smoke and figure-generation runs.

The full expensive experiment sequences and high-order validation were not
rerun during repository preparation. Their saved numerical and validation
records are included, with commands for repeating them. Passing a smoke check
verifies representative implementation properties; the chapter supplies the
mathematical assumptions for interpreting an error bound.
