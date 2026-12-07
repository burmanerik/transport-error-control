# Provenance and scope

This repository accompanies Erik Burman's chapter, *Adaptive error control for
transport equations: saturation, stabilization, and residual certification*,
prepared for Advances in Applied Mechanics, volume 64.

The `supplementary/` tree is a byte-for-byte copy of the numerical supplement
of the separate-figure manuscript package as prepared on 6 December 2026.
Python caches are excluded. `REFERENCE_SHA256.json` records each file's hash.
The publication scripts and recorded numerical values have not been changed
when preparing this repository. The new runner, smoke checks, and documentation
provide a portable entry point to those scripts.

The saved results originate from the chapter's computations. The dependency
versions in requirements.txt describe the environment used to validate this
repository preparation; they are not a claim about every earlier computation.
The recorded wall-clock times are hardware-dependent.

The transport driver also includes earlier system/kernel experiments. The
chapter uses its scalar results. The separate exploratory DG comparison is
outside this repository's scope. Curved-layer certification uses the supplied
continuous P2 auxiliary fields and corresponding CIP fields.

OpenAI Codex assisted with the original scripts, experiment design and
manuscript, and with repository preparation. The chapter contains the fuller
AI-use declaration. Mathematical interpretation and review remain the author's
responsibility. Quadrature and algebraic checks are floating-point diagnostics;
certificates use the continuous stability estimates with numerically evaluated
residuals. No interval-arithmetic implementation is supplied.

No manuscript PDF, publisher guideline document, private contact sheet, or
account credentials are included in this repository.
