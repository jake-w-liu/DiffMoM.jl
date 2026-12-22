# DiffMoM.jl Documentation

Welcome to the full user manual and API reference for `DiffMoM.jl`.

This documentation is structured for readers with a basic electromagnetics
background who are new to computational methods. It covers scattered
near-field, total-field, and far-field postprocessing alongside the core EFIE
solve.

## How to Use This Manual

1. Start from **Getting Started** for setup and conventions.
2. Study **Part I–III** in order to build theory + implementation understanding.
3. Use **Tutorials** for runnable workflows.
4. Use **API Reference** as the function-level lookup.
5. Use **Appendices** for quick reminders and symbols.

## Table of Contents

- **Getting Started**
  - [Installation](getting-started/installation.md)
  - [Quickstart](getting-started/quickstart.md)
  - [Conventions and Units](getting-started/conventions.md)
- **Part I — Foundations**
  - [Why Integral Equations](fundamentals/01-why-integral-equations.md)
  - [EFIE and Boundary Conditions](fundamentals/02-efie-boundary-conditions.md)
  - [MoM and RWG Discretization](fundamentals/03-mom-rwg-discretization.md)
  - [Singular Integration](fundamentals/04-singular-integration.md)
  - [Conditioning and Preconditioning](fundamentals/05-conditioning-preconditioning.md)
  - [Excitation Theory and Usage](fundamentals/06-excitation-theory-and-usage.md)
- **Part II — Package Fundamentals**
  - [Mesh Pipeline](package-basics/01-mesh-pipeline.md)
  - [Forward Pipeline](package-basics/02-forward-pipeline.md)
  - [Field Postprocessing, Q, and RCS](package-basics/03-farfield-q-rcs.md)
  - [Visualization](package-basics/04-visualization.md)
- **Part III — Differentiable Design**
  - [Adjoint Method](differentiable-design/01-adjoint-method.md)
  - [Impedance Sensitivities](differentiable-design/02-impedance-sensitivities.md)
  - [Ratio Objectives](differentiable-design/03-ratio-objectives.md)
  - [Optimization Workflow](differentiable-design/04-optimization-workflow.md)
  - [Multi-Angle RCS](differentiable-design/05-multiangle-rcs.md)
- **Part IV — Methods**
  - [GMRES and Near-Field Preconditioning](methods/01-gmres-and-nf-preconditioning.md)
  - [ACA H-Matrix Compression](methods/02-aca-hmatrix-compression.md)
  - [Physical Optics](methods/03-physical-optics.md)
  - [Matrix-Free Operators](methods/04-matrix-free-operators.md)
  - [solve_scattering Workflow](methods/05-solve-scattering-workflow.md)
  - [MLFMA](methods/06-mlfma.md)
  - [Periodic EFIE and Floquet Metrics](methods/07-periodic-efie-and-floquet-metrics.md)
  - [Density Topology Optimization Implementation](methods/08-density-topology-optimization.md)
- **Part V — Alternative Formulations and Material Solvers**
  - [2D Volume Integral Equation (TM Polarization)](formulations/01-2d-volume-ie.md)
  - [3D Volume Material Scattering (DDA / VIE)](formulations/02-3d-volume-dda.md)
  - [Material Models: Dispersive and Anisotropic Media](formulations/03-material-models.md)
  - [Dielectric Surface Integral Equations (PMCHWT / Müller)](formulations/04-dielectric-sie.md)
  - [Grounded (Half-Space) EFIE via Image Theory](formulations/05-grounded-efie.md)
  - [Shielded Planar Spectral-Domain MoM](formulations/06-planar-spectral-mom.md)
  - [PEC MFIE and CFIE (Closed Surfaces)](formulations/07-pec-mfie-cfie.md)
- **Part VI — Validation**
  - [Internal Consistency](validation/01-internal-consistency.md)
  - [Gradient Verification](validation/02-gradient-verification.md)
  - [Bempp Cross-Validation](validation/03-bempp-cross-validation.md)
  - [Sphere-vs-Mie Benchmark](validation/04-sphere-mie-benchmark.md)
  - [Meep Open-Source Cross-Validation](validation/05-meep-cross-validation.md)
  - [Near/Total-Field Rayleigh Sphere](validation/06-near-total-field-rayleigh-sphere.md)
- **Part VII — Advanced Workflows**
  - [Complex OBJ Platforms](advanced/01-complex-obj-platforms.md)
  - [Large-Problem Strategy](advanced/02-large-problem-strategy.md)
  - [Robustness Studies](advanced/03-robustness-studies.md)
  - [Debugging Playbook](advanced/04-debugging-playbook.md)
  - [Sonnet Parity Ledger](advanced/sonnet-parity.md)
  - [Sonnet Parity — Numerics](advanced/sonnet-parity-numerics.md)
  - [Checked Planar Currents and Numerical Bounds](advanced/planar-wide-currents.md)
  - [Planar TOML Projects](advanced/planar-projects.md)
  - [Planar Fabrication Artwork](advanced/planar-artwork.md)
- **Tutorials**
  - [First PEC Plate](tutorials/01-first-pec-plate.md)
  - [Adjoint Gradient Check](tutorials/02-adjoint-gradient-check.md)
  - [Beam Steering Design](tutorials/03-beam-steering-design.md)
  - [Sphere-Mie RCS](tutorials/04-sphere-mie-rcs.md)
  - [Airplane RCS](tutorials/05-airplane-rcs.md)
  - [OBJ Repair Workflow](tutorials/06-obj-repair-workflow.md)
- **API Reference**
  - [Overview](api/overview.md)
  - [Types](api/types.md)
  - [Mesh Utilities](api/mesh.md)
  - [RWG Utilities](api/rwg.md)
  - [Excitation](api/excitation.md)
  - [Assembly and Solve](api/assembly-solve.md)
  - [ACA Workflow](api/aca-workflow.md)
  - [Octree](api/octree.md)
  - [MLFMA](api/mlfma.md)
  - [Fields and RCS](api/farfield-rcs.md)
  - [Finite-Space Error and RCS Screening](api/discretization-error.md)
  - [2D Volume Integral Equation (TM)](api/vie-2d.md)
  - [3D Volume Material Solver (DDA / VIE-style)](api/dda-volume-3d.md)
  - [3D Material Models](api/material-models-3d.md)
  - [Dielectric Surface Integral Equation (3D)](api/dielectric-sie-3d.md)
  - [Periodic Methods](api/periodic-methods.md)
  - [Grounded (Half-Space) EFIE](api/grounded-efie.md)
  - [Composite Operators](api/composite-operators.md)
  - [Planar Spectral-Domain MoM](api/planar.md)
  - [Planar Artwork](api/planar-artwork.md)
  - [Planar Native Projects](api/planar-native.md)
  - [Planar Networks and Outputs](api/planar-networks.md)
  - [Planar Rational Models](api/planar-rational.md)
  - [Spatial Patches](api/spatial-patches.md)
  - [Adjoint and Optimization](api/adjoint-optimize.md)
  - [Density Topology](api/density-topology.md)
  - [Verification](api/verification.md)
  - [Visualization](api/visualization.md)
  - [Physical Optics](api/physical-optics.md)
  - [Exported Docstrings](api/exported-docstrings.md)
- **Appendices**
  - [Units and Conventions](appendices/units-conventions.md)
  - [Mathematical Prerequisites](appendices/mathematical-prerequisites.md)
  - [Symbol Glossary](appendices/symbol-glossary.md)
  - [Suggested Reading Paths](appendices/reading-path.md)
  - [FAQ](appendices/faq.md)
