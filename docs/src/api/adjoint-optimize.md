# API: Adjoint and Optimization

Byte-budget defaults on this page query the process's OS-reported available memory at each call, clamped only to Julia's `Int` capacity. An explicit byte budget keeps the original operation-owned raw-array accounting and rejection checks. The default is a snapshot, not a reservation or a bound on total process memory; if the OS reports zero, provide an explicit budget.

## Purpose

Reference for adjoint sensitivity analysis and optimization. This page covers:
1. **Adjoint primitives** -- the building blocks for computing gradients of far-field objectives with respect to impedance parameters.
2. **Optimizers** -- projected L-BFGS routines that use the adjoint gradient to optimize surface impedance distributions.

For a single quadratic objective, the adjoint method computes the discrete
gradient with one adjoint solve in addition to the forward solve, independent
of the number of parameters. The result remains subject to discretization,
quadrature, and linear-solve error.

---

## Adjoint Primitives

### `compute_objective(I, Q)`

Compute the quadratic far-field objective:

```
J = Re(I' * Q * I)
```

where `I` is the current coefficient vector and `Q` is a Hermitian positive-semidefinite matrix built from far-field operators (see `build_Q` in [farfield-rcs.md](farfield-rcs.md)).

Adjoint and optimizer entry points reject a non-Hermitian `Q`: for
`J = Re(I' * Q * I)`, the derivative would otherwise depend on the Hermitian
part of `Q`, not on `Q * I`. Use `build_Q` or explicitly symmetrize a custom
objective matrix before passing it to these APIs.

**Parameters:**
- `I::Vector{<:Number}`: MoM current coefficients (length N).
- `Q::Matrix{<:Number}`: Hermitian PSD objective matrix (N x N).

**Returns:** `Float64` objective value `J`.

**Physical meaning:** `J = Re(I' Q I)` represents a weighted integral of the far-field pattern. For example:
- `Q = Q_total` (all directions, all polarizations): `J` is proportional to total radiated power.
- `Q = Q_target` (mask to broadside cone, x-polarization): `J` is proportional to power radiated in the target direction with the desired polarization.

---

### `solve_adjoint(Z, Q, I; solver=:direct, preconditioner=nothing, gmres_precond_side=:left, gmres_tol=1e-8, gmres_maxiter=200, gmres_memory=20, check_gmres_convergence=true, check_true_residual=true, true_residual_factor=100.0)`

Solve the adjoint system:

```
Z' * lambda = Q * I
```

where `Z'` is the conjugate transpose of the system matrix. The adjoint variable `lambda` is used to compute the gradient without forming the full Jacobian.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `Z` | `AbstractMatrix{<:Number}` | -- | System matrix (same Z used in the forward solve). |
| `Q` | `Matrix{<:Number}` | -- | Objective matrix. |
| `I` | `AbstractVector{<:Number}` | -- | Current coefficients from the forward solve. |
| `solver` | `Symbol` | `:direct` | `:direct` for a verified dense factorization, `:gmres` for GMRES. Same choice as the forward solve. |
| `preconditioner` | `Nothing` or `AbstractPreconditionerData` | `nothing` | Near-field preconditioner for GMRES. When provided, the **adjoint** preconditioner `Z_nf^{-H}` is automatically applied. |
| `gmres_precond_side` | `Symbol` | `:left` | Preconditioner application side (`:left` or `:right`). |
| `gmres_tol` | `Float64` | `1e-8` | GMRES relative tolerance. |
| `gmres_maxiter` | `Int` | `200` | Maximum GMRES iterations. |
| `gmres_memory` | `Int` | `20` | Krylov restart/memory parameter for GMRES. |
| `check_gmres_convergence` | `Bool` | `true` | If `true`, an unconverged GMRES solve throws instead of returning an unverified adjoint vector. |
| `check_true_residual` | `Bool` | `true` | Verify the true relative residual after the GMRES solve without an absolute denominator floor. |
| `true_residual_factor` | `Float64` | `100.0` | Allowed true-residual multiple of `gmres_tol` when `check_true_residual=true`. |

**Returns:** `Vector{ComplexF64}` adjoint variable `lambda`.

**Note on GMRES:** When `solver=:gmres`, uses `solve_gmres_adjoint` internally, which applies the adjoint (conjugate-transpose) preconditioner `Z_nf^{-H}`. This ensures the preconditioned adjoint system is consistent with the preconditioned forward system.

---

### `solve_adjoint_rhs(Z, rhs; solver=:direct, preconditioner=nothing, gmres_precond_side=:left, gmres_tol=1e-8, gmres_maxiter=200, gmres_memory=20, check_gmres_convergence=true, check_true_residual=true, true_residual_factor=100.0)`

Solve the adjoint system with a pre-computed right-hand side:

```
Z' * lambda = rhs
```

Unlike `solve_adjoint(Z, Q, I)` which internally computes `rhs = Q * I`, this function accepts the RHS directly. This is useful when:
- Using `apply_Q` for matrix-free Q application (avoids forming the dense N x N Q matrix).
- Computing the adjoint RHS from multiple sources (e.g., multi-angle objectives).
- Working with `ImpedanceLoadedOperator` where Q*I is computed per-angle in the outer loop.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `Z` | `AbstractMatrix{<:Number}` | -- | System matrix (same Z used in the forward solve). |
| `rhs` | `AbstractVector{<:Number}` | -- | Pre-computed right-hand side vector (e.g., `Q * I` or output of `apply_Q`). |
| `solver` | `Symbol` | `:direct` | `:direct` for a verified dense factorization, `:gmres` for GMRES. |
| `preconditioner` | `Nothing` or `AbstractPreconditionerData` | `nothing` | Near-field preconditioner for GMRES. |
| `gmres_precond_side` | `Symbol` | `:left` | Preconditioner application side (`:left` or `:right`). |
| `gmres_tol` | `Float64` | `1e-8` | GMRES relative tolerance. |
| `gmres_maxiter` | `Int` | `200` | Maximum GMRES iterations. |
| `gmres_memory` | `Int` | `20` | Krylov restart/memory parameter for GMRES. |
| `check_gmres_convergence` | `Bool` | `true` | If `true`, an unconverged GMRES solve throws instead of returning an unverified adjoint vector. |
| `check_true_residual` | `Bool` | `true` | Verify the true relative residual after the GMRES solve without an absolute denominator floor. |
| `true_residual_factor` | `Float64` | `100.0` | Allowed true-residual multiple of `gmres_tol` when `check_true_residual=true`. |

**Returns:** `Vector{ComplexF64}` adjoint variable `lambda`.

**Example:**

```julia
# Standard usage: equivalent to solve_adjoint(Z, Q, I)
rhs = Q * I
lambda = solve_adjoint_rhs(Z, rhs)

# Matrix-free Q application (large N)
rhs = apply_Q(G_mat, grid, pol, I; mask=mask)
lambda = solve_adjoint_rhs(Z, rhs; solver=:gmres, preconditioner=P_nf)

# With ImpedanceLoadedOperator
Z_op = ImpedanceLoadedOperator(Z_base, Mp, theta)
lambda = solve_adjoint_rhs(Z_op, rhs; solver=:gmres, preconditioner=P_nf)
```

---

### `gradient_impedance(Mp, I, lambda; reactive=false)`

Compute the adjoint gradient of the objective with respect to impedance parameters:

```
g[p] = -2 Re{ lambda' * (dZ/d(theta_p)) * I }
```

This is the key formula: the gradient for **all** P parameters is computed from a single inner product per parameter, using the already-computed forward solution `I` and adjoint variable `lambda`.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `Mp` | `Vector{<:AbstractMatrix}` | -- | Patch mass matrices from `precompute_patch_mass`. |
| `I` | `Vector{<:Number}` | -- | Current coefficients from forward solve. |
| `lambda` | `Vector{<:Number}` | -- | Adjoint variable from `solve_adjoint`. |
| `reactive` | `Bool` | `false` | Must match the `reactive` flag used in `assemble_full_Z`. |

**Returns:** `Vector{Float64}` gradient vector `g` of length `P`.

**Formulas by loading mode:**

| Mode | Derivative | Gradient formula |
|------|-----------|-----------------|
| Resistive (`reactive=false`) | `dZ/d(theta_p) = -Mp[p]` | `g[p] = +2 Re{ lambda' * Mp[p] * I }` |
| Reactive (`reactive=true`) | `dZ/d(theta_p) = -i*Mp[p]` | `g[p] = -2 Im{ lambda' * Mp[p] * I }` |

---

## Optimizers

### `optimize_lbfgs(Z_efie, Mp, v, Q, theta0; kwargs...)`

Projected L-BFGS optimization for a single quadratic objective `J = Re(I' Q I)`. This is the main optimization entry point for impedance design problems.

**Required parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `Z_efie` | `Matrix{ComplexF64}` | EFIE matrix (PEC part, without impedance loading). |
| `Mp` | `Vector{<:AbstractMatrix}` | Patch mass matrices from `precompute_patch_mass`. |
| `v` | `Vector{ComplexF64}` | Excitation vector (from any excitation type). |
| `Q` | `Matrix{ComplexF64}` | Objective matrix (Hermitian PSD, from `build_Q`). |
| `theta0` | `Vector{Float64}` | Initial parameter vector (length P). |

**Optimization options:**

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `reactive` | `Bool` | `false` | If `true`, impedance is `Z_s = i*theta` (reactive/lossless). If `false`, `Z_s = theta` (resistive/lossy). |
| `maximize` | `Bool` | `false` | If `true`, maximize `J` instead of minimizing. Internally minimizes `-J`. |
| `lb` | real scalar, real vector, or `nothing` | `nothing` | Lower bounds applied by projection. A scalar applies to every parameter; `nothing` means no lower bound. |
| `ub` | real scalar, real vector, or `nothing` | `nothing` | Upper bounds on `theta`. A scalar applies to every parameter; `nothing` means no upper bound. |
| `maxiter` | `Int` | `100` | Maximum accepted L-BFGS update steps. If the final step is accepted, its gradient is evaluated as well for the last record. With `0`, nothing is solved and the trace is empty. |
| `tol` | `Float64` or `nothing` | `nothing` | Norm of the box-projected gradient that ends the run, in units of the objective per ohm. With no bounds this is the ordinary gradient norm. The default is `1e-7` of the first norm in the trace, so it suits every wavelength and field strength. |
| `m_lbfgs` | `Int` | `10` | Number of past gradient pairs retained. Larger values use more storage and can change convergence; compare traces on the target objective. |
| `alpha0` | `Float64` or `nothing` | `nothing` | Factor of the gradient in steps without curvature information. By default such a step changes the parameter with the largest slope by a tenth of the largest parameter, and by at least 10 Ω. Each backtracking search starts with step length 1. |
| `verbose` | `Bool` | `true` | Print iteration progress (iteration number, objective value, gradient norm). |

**Solver options (controls how the forward and adjoint systems are solved):**

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `solver` | `Symbol` | `:direct` | `:direct` for a verified dense factorization (O(N^3) per factorization), `:gmres` for iterative GMRES. |
| `nf_preconditioner` | `Nothing` or `AbstractPreconditionerData` | `nothing` | Near-field preconditioner for GMRES. Build once with `build_nearfield_preconditioner` and pass here. Ignored when `solver=:direct`. |
| `gmres_tol` | `Float64` | `1e-8` | GMRES relative tolerance. |
| `gmres_maxiter` | `Int` | `200` | Maximum GMRES iterations per solve. |
| `gmres_memory` | `Int` | `20` | Krylov restart/memory parameter for GMRES. |
| `max_workspace_bytes` | `Integer` | `Sys.free_memory()` | Aggregate raw-payload ceiling for optimizer-owned matrices, factors and pivots, field and objective buffers, parameter work vectors, and conditional exact direct solves. |

**Mass-based conditioning options (advanced):**

These options apply a mass-based left transformation `M` to the system
`Z_eff = M^{-1} Z`. This is separate from the GMRES near-field preconditioner;
compare condition estimates, solve residuals, and optimization traces for the
target problem.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `regularization_alpha` | `Float64` | `0.0` | Regularization coefficient. Subtracts `alpha * R` from the system matrix. With the default `R = sum(Mp)`, this adds a resistance of `alpha` ohms to every patch. |
| `regularization_R` | Matrix or `nothing` | `nothing` | Custom regularization matrix. Default: `sum(Mp)` when alpha > 0. |
| `preconditioner_M` | Matrix or `nothing` | `nothing` | Explicit left preconditioner matrix. Takes precedence over `preconditioning` mode. |
| `preconditioning` | `Symbol` | `:off` | `:off` (disabled), `:on` (always), or `:auto` (enable when `iterative_solver=true` or N reaches the configured threshold). |
| `auto_precondition_n_threshold` | `Int` | `256` | System size threshold for `:auto` mode. |
| `iterative_solver` | `Bool` | `false` | If `true`, enables preconditioning in `:auto` mode. |
| `auto_precondition_eps_rel` | `Float64` | `1e-6` | Relative diagonal shift for auto-built preconditioner. |

**Returns:** Tuple `(theta_opt, trace)` where:
- `theta_opt::Vector{Float64}`: Optimized parameter vector.
- `trace::Vector{NamedTuple}`: Evaluated accepted states with fields `(iter, J, gnorm, n_fwd, n_adj)`. The last record represents `theta_opt`. `n_fwd` and `n_adj` count all solves up to that record, including those of rejected line-search trials. A run that accepts all `maxiter` updates has `maxiter + 1` records.

If the adjoint system of a later design cannot be solved, the run ends with a warning and returns this design, the best one so far, with `gnorm = NaN` in its record.

---

### `optimize_directivity(Z_efie, Mp, v, Q_target, Q_total, theta0; kwargs...)`

Maximize the directivity ratio:

```
J = (I' * Q_target * I) / (I' * Q_total * I)
```

using projected L-BFGS. `Q_target` selects far-field power in the target region,
and `Q_total` represents total radiated power.

**Required parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `Z_efie` | `Matrix{ComplexF64}` | EFIE matrix. |
| `Mp` | `Vector{<:AbstractMatrix}` | Patch mass matrices. |
| `v` | `Vector{ComplexF64}` | Excitation vector. |
| `Q_target` | `Matrix{ComplexF64}` | Objective matrix for numerator (target region). |
| `Q_total` | `Matrix{ComplexF64}` | Objective matrix for denominator (total radiated power). |
| `theta0` | `Vector{Float64}` | Initial parameter vector. |

**Options:** Same as `optimize_lbfgs` (including all solver, NF preconditioner,
conditioning, and `max_workspace_bytes` options), except `maximize` is
implicitly true for the ratio (there is no `maximize` keyword) and `tol`
defaults to `1e-6`. The routine internally minimizes `-J`.

**Returns:** Tuple `(theta_opt, trace)` where `theta_opt::Vector{Float64}` is the optimized parameter vector and `trace::Vector{NamedTuple}` records evaluated accepted states as `(iter, J, gnorm)`. The last record represents `theta_opt`; `gnorm` is the box-projected gradient norm, and a run that accepts all `maxiter` updates has `maxiter + 1` records. A failed adjoint solve ends the run as in `optimize_lbfgs`.

**How to build Q_target and Q_total:**
```julia
grid = make_sph_grid(90, 36)
G_mat = radiation_vectors(mesh, rwg, grid, k)
pol = pol_copolar(grid, Vec3(0.0, 0.0, 1.0), Vec3(1.0, 0.0, 0.0))
mask = cap_mask(grid; theta_max=pi/18)   # 10-degree cone around broadside

Q_target = build_Q(G_mat, grid, pol; mask=mask)       # co-polar power in the target cone
Q_total  = build_Q(G_mat, grid, pol_linear_x(grid)) + # total radiated power,
           build_Q(G_mat, grid, pol_linear_y(grid))   # both polarizations
```

---

### `optimize_multiangle_rcs(Z_base, Mp, configs, theta0; kwargs...)`

Minimize total weighted backscatter RCS over multiple incidence angles using projected L-BFGS. This optimizer supports any `AbstractMatrix{ComplexF64}` as the base operator (MLFMA, ACA, dense) via `ImpedanceLoadedOperator`.

**Required parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `Z_base` | `AbstractMatrix{ComplexF64}` | Base EFIE operator (MLFMAOperator, ACAOperator, or dense Matrix). |
| `Mp` | `Vector{<:AbstractMatrix}` | Patch mass matrices from `precompute_patch_mass`. |
| `configs` | `Vector{AngleConfig}` | Per-angle configurations from `build_multiangle_configs`. |
| `theta0` | `Vector{Float64}` | Initial parameter vector (length P). |

Every `Q` stored in an `AngleConfig` must be Hermitian. Built-in dense and
matrix-free far-field Q builders satisfy this contract.

**Keyword arguments:**

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `maxiter` | `Int` | `100` | Maximum accepted L-BFGS update steps. If the final step is accepted, its gradient is evaluated as well for the last record. With `0`, nothing is solved and the trace is empty. |
| `tol` | `Float64` or `nothing` | `nothing` | Norm of the box-projected gradient that ends the run. The default is `1e-7` of the first norm in the trace, as in `optimize_lbfgs`. |
| `m_lbfgs` | `Int` | `10` | L-BFGS memory length. |
| `alpha0` | `Float64` or `nothing` | `nothing` | Factor of the gradient in steps without curvature information, chosen as in `optimize_lbfgs` by default. |
| `verbose` | `Bool` | `true` | Print iteration progress. |
| `reactive` | `Bool` | `false` | Impedance mode: `false` = resistive, `true` = reactive. |
| `lb` | real scalar, real vector, or `nothing` | `nothing` | Lower bounds on theta. A scalar applies to every parameter. |
| `ub` | real scalar, real vector, or `nothing` | `nothing` | Upper bounds on theta. A scalar applies to every parameter. |
| `preconditioner` | `AbstractPreconditionerData` or `nothing` | `nothing` | GMRES preconditioner; compare iteration count and true residual for the target system. |
| `preconditioner_builder` | function or `nothing` | `nothing` | Optional `theta -> preconditioner` builder for design-dependent preconditioners (cached for unchanged `theta`). |
| `trial_preconditioner_mode` | `Symbol` | `:rebuild` | Line-search preconditioner policy: `:rebuild`, `:current`, or `:current_then_rebuild`. |
| `gmres_precond_side` | `Symbol` | `:left` | Preconditioner application side (`:left` or `:right`). |
| `fallback_to_steepest` | `Bool` | `true` | Retry projected steepest descent after a failed L-BFGS line search before stopping. |
| `lbfgs_line_search_maxiter` | `Int` | `20` | Max Armijo backtracking trials for the L-BFGS direction. |
| `steepest_line_search_maxiter` | `Int` | `20` | Max Armijo backtracking trials for the fallback steepest direction. |
| `gmres_tol` | `Float64` | `1e-6` | GMRES relative tolerance. |
| `gmres_maxiter` | `Int` | `300` | Maximum GMRES iterations per solve. |
| `gmres_memory` | `Int` | `20` | Krylov restart/memory parameter for GMRES. |
| `check_gmres_true_residual` | `Bool` | `true` | Verify true physical residuals for GMRES solves. |
| `gmres_true_residual_factor` | `Float64` | `100.0` | Allowed true-residual multiple of `gmres_tol`. |
| `objective` | `Symbol` | `:linear` | Scalarization: `:linear` (Σ w_a J_a), `:sum_log` (Σ w_a log(J_a/J_ref,a)), or `:smoothmax_log` (smooth worst-angle normalized log). |
| `reference_objectives` | `Vector{Float64}` or `nothing` | `nothing` | Positive per-angle reference values for normalized objectives, such as values computed for a PEC reference. |
| `smooth_beta` | `Float64` | `8.0` | Sharpness parameter for `:smoothmax_log`. |
| `max_workspace_bytes` | `Integer` | `Sys.free_memory()` | Aggregate raw-payload ceiling for dense optimization, including factors and pivots, per-angle fields and objective buffers, parameter work vectors, and conditional exact solves. Matrix-free ACA/MLFMA paths do not allocate this dense workspace. |

**Returns:** Tuple `(theta_opt, trace)` where:
- `theta_opt::Vector{Float64}`: Optimized parameter vector.
- `trace::Vector{NamedTuple}`: Evaluated accepted states with fields `(iter, J, gnorm, n_fwd, n_adj)`. The last record represents `theta_opt` and can be record `maxiter + 1` after the last permitted update. `n_fwd` and `n_adj` count all solves up to that record, including those of rejected line-search trials.

**End of the run:** The gradient norm reaches `tol`, `maxiter` steps are done, no step improves the objective, or the last ten steps have changed the RCS by less than 0.1 % (for the logarithmic objectives, the power ratio inside the logarithm). A failed adjoint solve ends the run as in `optimize_lbfgs`.

**Per-iteration cost:** M adjoint solves + M forward solves per line-search trial. The accepted trial is the next iterate and is not solved again. When `Z_base` is a dense `Matrix{ComplexF64}`, one verified dense factorization per design serves all of its solves; for matrix-free operators (MLFMA, ACA) the composite `ImpedanceLoadedOperator` is solved with GMRES.

**Objective (default `:linear`):** `J(theta) = sum_a w_a * Re(I_a' Q_a I_a)` where `I_a = Z(theta)^{-1} v_a`. The `:sum_log` and `:smoothmax_log` objectives reweight the per-angle terms `J_a`.

The logarithmic objectives preserve every positive representable `Float64`
per-angle objective, including subnormal values. A zero or negative value from
quadratic-form roundoff is floored only to the least positive `Float64` and has
zero local derivative. An overflowing logarithmic derivative scale is rejected
instead of being silently flattened.

**Gradient (default `:linear`):** `g[p] = sum_a w_a * gradient_impedance(Mp, I_a, lambda_a)` where `Z(theta)' lambda_a = Q_a I_a`. For normalized objectives the per-angle weights `w_a` are replaced by the objective's effective scalarization weights.

See the [Multi-Angle RCS chapter](../differentiable-design/05-multiangle-rcs.md) for a detailed walkthrough and examples.

---

## Solver and Conditioning Options

Both optimizers support two independent preconditioning mechanisms:

### 1. GMRES with near-field preconditioner (for the linear solves)

When `solver=:gmres`, each forward and adjoint solve uses GMRES instead of LU
factorization. The `nf_preconditioner` provides a sparse near-field
approximation. Its effect on iteration count is problem-dependent; verify the
reported true residual and compare iterations for the target system.

```julia
P_nf = build_nearfield_preconditioner(Z_efie, mesh, rwg, 1.0 * lambda0)
theta_opt, trace = optimize_lbfgs(Z_efie, Mp, v, Q, theta0;
    solver=:gmres, nf_preconditioner=P_nf,
    gmres_tol=1e-8, gmres_maxiter=300)
```

**Note:** The preconditioner is built from the PEC EFIE matrix `Z_efie` and
reused as the impedance loading changes. Because it does not include the
changing load, compare iteration counts and checked true residuals over the
intended parameter range.

### 2. Mass-based conditioning (for the optimization problem)

The conditioning options (`regularization_alpha`, `preconditioning`,
`preconditioner_M`) transform the linear system. Left preconditioning does not
change the objective or its gradient; regularization does. This path is
independent of the GMRES near-field preconditioner; measure both effects
separately.

These two mechanisms are independent and can be combined.

---

## Minimal Usage

### Direct solver (default)
```julia
theta_opt, trace = optimize_lbfgs(
    Z_efie, Mp, v, Q, theta0;
    reactive=true, maximize=true, maxiter=100
)
```

### GMRES with near-field preconditioner
```julia
P_nf = build_nearfield_preconditioner(Z_efie, mesh, rwg, 1.0 * lambda0)
theta_opt, trace = optimize_lbfgs(
    Z_efie, Mp, v, Q, theta0;
    solver=:gmres, nf_preconditioner=P_nf,
    gmres_tol=1e-8, gmres_maxiter=300,
    reactive=true, maximize=true, maxiter=100
)
```

### Directivity optimization
```julia
theta_opt, trace = optimize_directivity(
    Z_efie, Mp, v, Q_target, Q_total, theta0;
    reactive=true, maxiter=300
)
```

### Inspecting convergence
```julia
# Plot objective vs iteration
using PlotlySupply
fig = plot_scatter([t.iter for t in trace], [t.J for t in trace];
                   xlabel="Iteration", ylabel="Objective J", title="Convergence")
savefig(fig, "convergence.pdf")

# Check final gradient norm
println("Final gradient norm: ", trace[end].gnorm)
```

---

## Code Mapping

| File | Contents |
|------|----------|
| `src/optimization/Adjoint.jl` | `compute_objective`, `solve_adjoint`, `solve_adjoint_rhs`, `gradient_impedance` |
| `src/optimization/Optimize.jl` | `optimize_lbfgs`, `optimize_directivity` |
| `src/optimization/MultiAngleRCS.jl` | `AngleConfig`, `build_multiangle_configs`, `optimize_multiangle_rcs` |
| `src/assembly/CompositeOperator.jl` | `ImpedanceLoadedOperator` (composite operator for fast-operator optimization) |
| `src/solver/Solve.jl` | Conditioning helpers used by optimizers |

---

## Exercises

- **Basic:** Run one `optimize_lbfgs` case and inspect the trace length and final objective value.
- **Practical:** Compare optimization convergence with `:direct` vs `:gmres` + NF preconditioner for the same problem. Verify the optimal `theta` vectors agree.
- **Challenge:** Compare `:off` vs `:auto` mass-based preconditioning traces for the same problem. Does preconditioning improve convergence rate?
