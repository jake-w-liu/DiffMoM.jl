# Validation Workflows

This directory contains the public reproducibility and cross-validation scripts
for `DiffMoM.jl`.

Most programs need CSV and DataFrames in your default environment:

```bash
julia -e 'import Pkg; Pkg.add(["CSV", "DataFrames"])'
```

Run these workflows from the package root in the following order:

```bash
# Analytical / standalone validation
julia --project=. validation/mie/validate_mie_rcs.jl
julia --project=. validation/mie/validate_dielectric_mie_dda.jl
julia --project=. validation/po/validate_po_vs_pofacets.jl

# Paper data drivers
julia --project=. validation/paper/run_convergence_study.jl
julia --project=. validation/paper/run_beam_steering_case.jl
julia --project=. validation/scaling/run_cost_scaling.jl
julia --project=. --startup-file=no validation/scaling/run_hotpath_resources.jl
julia --project=. validation/robustness/run_robustness_sweep.jl

# External cross-validation
python validation/bempp/run_pec_cross_validation.py
python validation/bempp/compare_pec_to_julia.py
python validation/bempp/run_impedance_validation_matrix.py

# Aggregated consistency snapshot
julia --project=. validation/paper/generate_consistency_report.jl
```

`DDA_MIE_EFFECTIVE_A` accepts `1/true/yes/on` or `0/false/no/off`
(case-insensitive). Any other value is a configuration error.

The **Examples** workflow on GitHub runs the Julia programs of this list and
those in `bempp/`, `meep/`, `grounded/` and `planar_audit/` that need no other
software. It leaves out the program with the aircraft and the consistency
snapshot, which needs the results of BEMPP.

Outputs are written to `data/`. Set `DIFFMOM_VALIDATION_OUTPUT_DIR` to route
the Mie CSV and figure artifacts to another directory without changing the
validator sources.

The hot-path resource runner measures warmed CPU time and cumulative Julia
allocations for reusable operators, topology filtering/projection, DDA, 2D VIE,
Mie, and network conversion. Set `JULIA_NUM_THREADS=1` and
`OPENBLAS_NUM_THREADS=1` for comparable single-thread measurements. It writes
`data/hotpath_resources.toml`; an optional argument selects another report
path. These samples exclude peak process RSS and native-library allocations.
