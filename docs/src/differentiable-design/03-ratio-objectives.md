# Ratio Objectives

## Purpose

This chapter covers ratio objectives of the form $J=f/g$, where $f$ is power
radiated into a target angular region and $g$ is total radiated power. The
ratio is invariant to a common scaling of the current. The chapter derives the
quotient-rule gradient and describes the two-adjoint Float64 path and the
high-precision fallback used by `optimize_directivity`.

---

## Learning Goals

After this chapter, you should be able to:

1. Write the ratio objective $J = f/g$ in terms of Hermitian positive‑semidefinite matrices $\mathbf{Q}_t$ and $\mathbf{Q}_{\mathrm{tot}}$.
2. Derive the quotient‑rule gradient $\partial J/\partial \theta_p = (g \partial f/\partial \theta_p - f \partial g/\partial \theta_p)/g^2$.
3. Compare the algebraically equivalent one- and two-adjoint gradient forms used by the implementation.
4. Use `optimize_directivity` for beam‑steering design with box constraints.
5. Interpret optimization traces and adjust target‑region parameters to control sidelobes.

---

## 1. Motivation for Ratio Objectives

### 1.1 Limitations of Absolute Power Objectives

Consider optimizing the power radiated into a target angular region $\mathcal{D}_t$:

```math
J_{\mathrm{abs}}(\boldsymbol{\theta}) = \mathbf{I}^\dagger \mathbf{Q}_t \mathbf{I}.
```

Maximizing $J_{\mathrm{abs}}$ alone can lead to trivial solutions: simply **increasing the input power** (e.g., by reducing impedance everywhere) raises $J_{\mathrm{abs}}$ without improving directivity. Moreover, $J_{\mathrm{abs}}$ depends on the absolute scale of the incident field, making comparisons across different excitations difficult.

### 1.2 Directivity as a Ratio

The directivity toward a direction $\hat{\mathbf{r}}_0$ is defined as

```math
D(\hat{\mathbf{r}}_0) = \frac{4\pi\,U(\hat{\mathbf{r}}_0)}{P_{\mathrm{rad}}},
```

where $U$ is radiation intensity and $P_{\mathrm{rad}}$ is total radiated power. This is intrinsically a **ratio** of target power to total power. Generalizing to an angular region $\mathcal{D}_t$, we define

```math
J(\boldsymbol{\theta}) = \frac{f(\boldsymbol{\theta})}{g(\boldsymbol{\theta})},
\qquad
f(\boldsymbol{\theta}) = \mathbf{I}^\dagger \mathbf{Q}_t \mathbf{I},\;
g(\boldsymbol{\theta}) = \mathbf{I}^\dagger \mathbf{Q}_{\mathrm{tot}} \mathbf{I},
\tag{1}\label{eq:ratio_obj}
```

where $\mathbf{Q}_t$ and $\mathbf{Q}_{\mathrm{tot}}$ are Hermitian positive‑semidefinite matrices that project onto the target region and the whole radiation sphere (or a selected polarization channel), respectively.

### 1.3 Benefits of Ratio Objectives

1. **Scale invariance**: Multiplying $\mathbf{I}$ by a constant leaves $J$ unchanged. This eliminates trivial scaling solutions.
2. **Physical meaning**: $J$ approximates the fraction of total radiated power that goes into the target region—a direct measure of beam concentration.
3. **Automatic sidelobe suppression**: Maximizing $J$ implicitly penalizes power radiated outside $\mathcal{D}_t$, because increasing $g$ (total power) decreases $J$.
4. **Robustness to incident‑field magnitude**: $J$ is independent of the incident‑field amplitude, facilitating comparisons across different excitation scenarios.

---

## 2. Mathematical Formulation

### 2.1 Matrix Definitions

Let $\mathcal{D}_t \subset \mathbb{S}^2$ be the target angular region (e.g., a conical sector around a desired steering angle) and $\mathbf{p}(\hat{\mathbf{r}})$ a unit polarization vector. The target power matrix $\mathbf{Q}_t$ has entries (see Chapter 3 of Part II)

```math
[\mathbf{Q}_t]_{mn}
=
\int_{\mathcal{D}_t}
\bigl[ \mathbf{p}^\dagger(\hat{\mathbf{r}}) \mathbf{g}_m(\hat{\mathbf{r}}) \bigr]^*
\bigl[ \mathbf{p}^\dagger(\hat{\mathbf{r}}) \mathbf{g}_n(\hat{\mathbf{r}}) \bigr]
\, d\Omega,
\tag{2}\label{eq:Q_target}
```

where $\mathbf{g}_n$ are the radiation patterns of the RWG basis functions. The total‑power matrix $\mathbf{Q}_{\mathrm{tot}}$ is defined similarly but integrated over the entire sphere (or over a prescribed solid angle that defines the "total" channel, e.g., the forward hemisphere).

By construction, $\mathbf{Q}_t, \mathbf{Q}_{\mathrm{tot}} \succeq 0$ and $\mathbf{Q}_t \preceq \mathbf{Q}_{\mathrm{tot}}$ if $\mathcal{D}_t$ is a subset of the total region and both use the same polarization. This is an inequality of the quadratic forms, $\mathbf{I}^\dagger\mathbf{Q}_t\mathbf{I} \le \mathbf{I}^\dagger\mathbf{Q}_{\mathrm{tot}}\mathbf{I}$ for every $\mathbf{I}$, not of the matrix entries.

### 2.2 Gradient via the Quotient Rule

Differentiate $J = f/g$ using the quotient rule:

```math
\frac{\partial J}{\partial \theta_p}
=
\frac{
g \frac{\partial f}{\partial \theta_p}
- f \frac{\partial g}{\partial \theta_p}
}{g^2},
\qquad p = 1,\dots,P.
\tag{3}\label{eq:quotient_rule}
```

Both $f$ and $g$ are quadratic forms, so their derivatives follow the adjoint formula derived in Chapter 1:

```math
\frac{\partial f}{\partial \theta_p}
=
-2\,\Re\!\left\{
\boldsymbol{\lambda}_f^\dagger
\left(
\frac{\partial \mathbf{Z}}{\partial \theta_p}
\right)
\mathbf{I}
\right\},
\qquad
\frac{\partial g}{\partial \theta_p}
=
-2\,\Re\!\left\{
\boldsymbol{\lambda}_g^\dagger
\left(
\frac{\partial \mathbf{Z}}{\partial \theta_p}
\right)
\mathbf{I}
\right\},
\tag{4}\label{eq:deriv_fg}
```

where $\boldsymbol{\lambda}_f$ and $\boldsymbol{\lambda}_g$ satisfy the respective adjoint equations

```math
\mathbf{Z}^\dagger \boldsymbol{\lambda}_f = \mathbf{Q}_t \mathbf{I},
\qquad
\mathbf{Z}^\dagger \boldsymbol{\lambda}_g = \mathbf{Q}_{\mathrm{tot}} \mathbf{I}.
\tag{5}\label{eq:adjoints_fg}
```

Substituting $\eqref{eq:deriv_fg}$ into $\eqref{eq:quotient_rule}$ yields the complete ratio gradient.

### 2.3 Efficient Gradient Assembly

Because $\partial \mathbf{Z}/\partial \theta_p = -\mathbf{M}_p$ (resistive) or $-i\mathbf{M}_p$ (reactive), the contractions in $\eqref{eq:deriv_fg}$ reduce to inner products involving $\mathbf{M}_p$. Let's derive these expressions step by step.

First, recall the adjoint gradient formula from Chapter 1:
```math
\frac{\partial f}{\partial \theta_p} = -2\,\Re\!\left\{
\boldsymbol{\lambda}_f^\dagger
\left(
\frac{\partial \mathbf{Z}}{\partial \theta_p}
\right)
\mathbf{I}
\right\}.
```

**Resistive case** ($\partial \mathbf{Z}/\partial \theta_p = -\mathbf{M}_p$):
```math
\frac{\partial f}{\partial \theta_p}
= -2\,\Re\!\left\{
\boldsymbol{\lambda}_f^\dagger (-\mathbf{M}_p) \mathbf{I}
\right\}
= +2\,\Re\!\left\{
\boldsymbol{\lambda}_f^\dagger \mathbf{M}_p \mathbf{I}
\right\}.
```

**Reactive case** ($\partial \mathbf{Z}/\partial \theta_p = -i\mathbf{M}_p$):
```math
\frac{\partial f}{\partial \theta_p}
= -2\,\Re\!\left\{
\boldsymbol{\lambda}_f^\dagger (-i\mathbf{M}_p) \mathbf{I}
\right\}
= +2\,\Re\!\left\{
i\,\boldsymbol{\lambda}_f^\dagger \mathbf{M}_p \mathbf{I}
\right\}
= -2\,\Im\!\left\{
\boldsymbol{\lambda}_f^\dagger \mathbf{M}_p \mathbf{I}
\right\},
```
where we used the identity $\Re\{i z\} = -\Im\{z\}$. The same steps apply to $\partial g/\partial \theta_p$ with $\boldsymbol{\lambda}_g$.

Define the scalar overlaps

```math
l_p^{(f)} = \boldsymbol{\lambda}_f^\dagger \mathbf{M}_p \mathbf{I},
\qquad
l_p^{(g)} = \boldsymbol{\lambda}_g^\dagger \mathbf{M}_p \mathbf{I}.
```

Then we can summarize:

**Resistive sheets**:
```math
\frac{\partial f}{\partial \theta_p} = +2\,\Re\{l_p^{(f)}\},\quad
\frac{\partial g}{\partial \theta_p} = +2\,\Re\{l_p^{(g)}\}.
```

**Reactive sheets**:
```math
\frac{\partial f}{\partial \theta_p} = -2\,\Im\{l_p^{(f)}\},\quad
\frac{\partial g}{\partial \theta_p} = -2\,\Im\{l_p^{(g)}\}.
```

Now substitute these into the quotient rule $\eqref{eq:quotient_rule}$:

**Resistive case**:
```math
\frac{\partial J}{\partial \theta_p}
=
\frac{1}{g^2}
\Bigl(
g \bigl[+2\Re\{l_p^{(f)}\}\bigr]
- f \bigl[+2\Re\{l_p^{(g)}\}\bigr]
\Bigr)
=
\frac{2}{g^2}
\Bigl(
g \,\Re\{l_p^{(f)}\} - f \,\Re\{l_p^{(g)}\}
\Bigr).
```

**Reactive case**:
```math
\frac{\partial J}{\partial \theta_p}
=
\frac{1}{g^2}
\Bigl(
g \bigl[-2\Im\{l_p^{(f)}\}\bigr]
- f \bigl[-2\Im\{l_p^{(g)}\}\bigr]
\Bigr)
=
-\frac{2}{g^2}
\Bigl(
g \,\Im\{l_p^{(f)}\} - f \,\Im\{l_p^{(g)}\}
\Bigr).
```

These formulas are implemented in `optimize_directivity` (Section 5).

---

## 3. Adjoint Forms Used by the Implementation

### 3.1 Equivalent Single-Adjoint Form

The quotient-rule gradient can be written with an effective matrix

```math
\mathbf{Q}_{\mathrm{eff}} = \mathbf{Q}_t - J \mathbf{Q}_{\mathrm{tot}}.
```

The corresponding adjoint equation is

```math
\mathbf{Z}^\dagger \boldsymbol{\lambda}_{\mathrm{eff}} = \mathbf{Q}_{\mathrm{eff}} \mathbf{I}
```

yields the equivalent gradient

```math
\frac{\partial J}{\partial \theta_p}
=
-\frac{2}{g}\,\Re\!\left\{
\boldsymbol{\lambda}_{\mathrm{eff}}^\dagger
\left(
\frac{\partial \mathbf{Z}}{\partial \theta_p}
\right)
\mathbf{I}
\right\}.
```

This form requires one adjoint solve. The factor $1/g$ follows from the
quotient-rule differential $\partial J=(\partial f-J\partial g)/g$.

### 3.2 Ordinary Float64 Path

The ordinary path computes $\mathbf{Q}_t\mathbf{I}$ and
$\mathbf{Q}_{\mathrm{tot}}\mathbf{I}$ separately, solves for
$\boldsymbol{\lambda}_f$ and $\boldsymbol{\lambda}_g$, and combines the two
parameter gradients as

```math
\frac{\partial J}{\partial \theta_p}
=
\frac{\partial f/\partial\theta_p-J\,\partial g/\partial\theta_p}{g}.
```

`_combine_directivity_gradient!` uses a fused multiply-add for the Float64
combination and recomputes extreme-range scalar combinations in `BigFloat`.
The matrix-vector products use the package's guarded finite-reduction path.

### 3.3 High-Precision Fallback

If the ordinary accepted-iterate path raises an `OverflowError`,
`_directivity_ratio_gradient_bigfloat` recomputes the objective products and
forms the normalized effective right-hand side

```math
\frac{(\mathbf{Q}_t-J\mathbf{Q}_{\mathrm{tot}})\mathbf{I}}{g}
```

in `BigFloat`, then performs one high-precision adjoint solve. A gradient
component that cannot be represented as `Float64` is rejected with an
`OverflowError` instead of being clamped.

### 3.4 Solve Count

The ordinary ratio path uses one forward solve and two adjoint solves per
accepted iteration, independent of the parameter count $P$. The forward solve is
that of the accepted line-search trial, and every rejected trial adds one. The
high-precision overflow path replaces the two
Float64 adjoint solves for that gradient evaluation with one `BigFloat` solve.

---

## 4. Implementation in `optimize_directivity`

### 4.1 Function Signature

The main ratio‑optimization entry point is

```julia
function optimize_directivity(
    Z_efie, Mp, v, Q_target, Q_total, theta0;
    reactive=false,
    maxiter=100,
    tol=1e-6,
    m_lbfgs=10,
    alpha0=nothing,
    lb=nothing,
    ub=nothing,
    regularization_alpha=0.0,
    regularization_R=nothing,
    preconditioner_M=nothing,
    preconditioning=:off,
    auto_precondition_n_threshold=256,
    iterative_solver=false,
    auto_precondition_eps_rel=1e-6,
    solver=:direct,
    nf_preconditioner=nothing,
    gmres_tol=1e-8,
    gmres_maxiter=200,
    verbose=true
)
```

**Arguments**:
- `Z_efie`: The EFIE matrix $\mathbf{Z}_{\mathrm{EFIE}}$ (independent of $\boldsymbol{\theta}$).
- `Mp`: Precomputed patch mass matrices.
- `v`: Right‑hand side vector (tested incident field).
- `Q_target`, `Q_total`: Target and total power matrices $\mathbf{Q}_t$, $\mathbf{Q}_{\mathrm{tot}}$.
- `theta0`: Initial design vector $\boldsymbol{\theta}^{(0)}$.
- `reactive`: `false` for resistive design (default), `true` for reactive.
- `maxiter`: Maximum iterations (default 100).
- `tol`: Gradient‑norm tolerance (default 1e-6).
- `m_lbfgs`: L‑BFGS memory size (default 10).
- `alpha0`: Factor of the gradient in steps without curvature information. By default (`nothing`), such a step changes the parameter with the largest slope by a tenth of the largest parameter, and by at least 10 Ω.
- `lb`, `ub`: Box constraints (lower and upper bounds); `nothing` for unconstrained (default).
- `regularization_alpha`: Tikhonov regularization parameter (default 0.0). Non‑zero values subtract $\alpha \mathbf{R}$ from the system matrix. The default $\mathbf{R}$ then adds a resistance of $\alpha$ ohms to every patch.
- `regularization_R`: Custom regularization matrix; if `nothing` (default), a mass‑based regularizer is used when `regularization_alpha > 0`.
- `preconditioner_M`: Matrix $\mathbf{M}$ of the left preconditioner $\mathbf{M}^{-1}\mathbf{Z}$ (default `nothing`).
- `preconditioning`: `:off` (default), `:on`, or `:auto`. Builds $\mathbf{M}$ from the patch mass matrices (see Chapter 5).
- `auto_precondition_n_threshold`: Number of unknowns from which `:auto` switches the preconditioner on (default 256).
- `iterative_solver`: Boolean flag that influences auto‑preconditioning decisions in `select_preconditioner` (default `false`). Does **not** switch the solver; use `solver` for that.
- `auto_precondition_eps_rel`: Relative diagonal shift of the automatically built preconditioner (default 1e-6).
- `solver`: Solver dispatch -- `:direct` (LU, default) or `:gmres`.
- `nf_preconditioner`: Near‑field preconditioner for GMRES (default `nothing`).
- `gmres_tol`: GMRES convergence tolerance (default 1e-8).
- `gmres_maxiter`: Maximum GMRES iterations (default 200).
- `verbose`: Print progress information.

**Returns**: A tuple `(theta_opt, trace)`, where `theta_opt` is the optimized parameter vector and `trace` is a `Vector{NamedTuple{(:iter, :J, :gnorm)}}` recording each evaluated accepted state. The last record represents `theta_opt`, and `gnorm` is the box-projected gradient norm. It is `NaN` if an adjoint solve failed and ended the run at this design.

### 4.2 Internal Steps per Iteration

For each L‑BFGS iteration $k$, `optimize_directivity` performs:

1. **Assemble** $\mathbf{Z}^{(k)} = \mathbf{Z}_{\mathrm{EFIE}} + \mathbf{Z}_{\mathrm{imp}}(\boldsymbol{\theta}^{(k)})$.
2. **Forward solve** $\mathbf{Z}^{(k)} \mathbf{I}^{(k)} = \mathbf{v}$.
3. **Compute** $f^{(k)} = (\mathbf{I}^{(k)})^\dagger \mathbf{Q}_t \mathbf{I}^{(k)}$, $g^{(k)} = (\mathbf{I}^{(k)})^\dagger \mathbf{Q}_{\mathrm{tot}} \mathbf{I}^{(k)}$, $J^{(k)} = f^{(k)}/g^{(k)}$.
4. **Adjoint solves** $\mathbf{Z}^{(k)\dagger} \boldsymbol{\lambda}_f = \mathbf{Q}_t \mathbf{I}^{(k)}$ and $\mathbf{Z}^{(k)\dagger} \boldsymbol{\lambda}_g = \mathbf{Q}_{\mathrm{tot}} \mathbf{I}^{(k)}$.
5. **Gradient assembly** using $\eqref{eq:quotient_rule}$ and the formulas in Section 2.3.
6. **L‑BFGS update** with projection onto $[\mathtt{lb}, \mathtt{ub}]$.

After the first iteration, steps 1 to 3 are those of the trial that the line search accepted.

### 4.3 Box Constraints and Projection

The optimizers enforce simple bounds $\theta_p \in [\mathtt{lb}_p, \mathtt{ub}_p]$ via **projected L‑BFGS**: after each L‑BFGS step, parameters that violate bounds are clipped to the nearest bound. This is crucial for physical realizability (e.g., passive sheets require $\theta_p \ge 0$ for resistive sheets) and to prevent runaway numerical values.

---

## 5. Practical Usage Example

### 5.1 Setting Up a Beam‑Steering Problem

The following script sets up and solves a reactive beam‑steering problem for a $2\lambda \times 2\lambda$ plate. It needs about 1 GB of memory:

```julia
using DiffMoM

# ------------------------------
# Geometry and discretization
# ------------------------------
λ = 1.0
k = 2π / λ
mesh = make_rect_plate(2λ, 2λ, 20, 20)   # 20×20 cells, 800 triangles
rwg = build_rwg(mesh)
N = rwg.nedges
println("Number of unknowns N = ", N)

# ------------------------------
# Patch partition (one patch per triangle for fine control)
# ------------------------------
ntri = ntriangles(mesh)
partition = PatchPartition(collect(1:ntri), ntri)
Mp = precompute_patch_mass(mesh, rwg, partition; quad_order=3)
P = length(Mp)
println("Number of patches P = ", P)

# ------------------------------
# Incident plane wave (broadside)
# ------------------------------
E0 = 1.0
k_vec = Vec3(0.0, 0.0, -k)
pol = Vec3(1.0, 0.0, 0.0)
v = assemble_v_plane_wave(mesh, rwg, k_vec, E0, pol; quad_order=3)

# ------------------------------
# EFIE matrix (parameter‑independent part)
# ------------------------------
Z_efie = assemble_Z_efie(mesh, rwg, k)

# ------------------------------
# Q matrices: cone of ±10° around the steering direction (θ, φ) = (30°, 0°)
# ------------------------------
steering = Vec3(sind(30.0), 0.0, cosd(30.0))
grid = make_sph_grid(48, 96)
G = radiation_vectors(mesh, rwg, grid, k; quad_order=3)
pol_ff = pol_copolar(grid, steering, pol)
mask_target = direction_mask(grid, steering; half_angle=deg2rad(10.0))
Q_target = build_Q(G, grid, pol_ff; mask=mask_target)
Q_total = build_Q(G, grid, pol_linear_x(grid)) +
          build_Q(G, grid, pol_linear_y(grid))   # whole sphere, both polarizations

# ------------------------------
# Initial parameters (zero reactance → PEC reference)
# ------------------------------
theta0 = zeros(P)

# ------------------------------
# Run optimization
# ------------------------------
theta_opt, trace = optimize_directivity(
    Z_efie, Mp, v, Q_target, Q_total, theta0;
    reactive=true,
    maxiter=100,
    tol=1e-6,
    lb=fill(-500.0, P),   # capacitive/inductive limits
    ub=fill( 500.0, P),
    verbose=true
)

# ------------------------------
# Post‑processing
# ------------------------------
println("Final directivity ratio J = ", trace[end].J)
println("Final gradient norm = ", trace[end].gnorm)
```

### 5.2 Interpreting Results

- **Optimization trace**: The `trace` is a `Vector{NamedTuple{(:iter, :J, :gnorm)}}`. Access objective values as `[t.J for t in trace]` and gradient norms as `[t.gnorm for t in trace]`. Plotting `J` vs. iteration shows whether convergence is monotonic or oscillatory.
- **Final pattern**: Re‑assemble $\mathbf{Z}$ with `theta_opt`, solve for $\mathbf{I}$, and compute the far‑field pattern to verify beam steering and sidelobe levels.
- **Parameter distribution**: Visualize `theta_opt` on the mesh to see the resulting reactance distribution (periodic phase‑gradient patterns are typical for beam steering).

---

## 6. Numerical Stability Considerations

### 6.1 Regularization for Ill‑Conditioned Systems

When the EFIE matrix is ill‑conditioned (low frequencies, fine meshes), both forward and adjoint solves benefit from the regularization and preconditioning techniques described in Chapter 5. The same conditioned operator must be used for all three solves (forward + two adjoint) to maintain gradient consistency.

### 6.2 Avoiding Division by Zero

The denominator $g$ must be finite and strictly positive. A nonzero current
does not establish that condition for an arbitrary positive-semidefinite
`Q_total`, because the current can lie in its null space. The implementation
checks the computed denominator and throws `DomainError` when the ratio is
undefined; it does not replace $g$ with an epsilon floor.

### 6.3 Scaling of $f$ and $g$

The implementation forms $f$ and $g$ from checked matrix-vector products and
quadratic reductions. Ordinary finite inputs stay on the `Float64` path;
range-sensitive products and reductions use the package's exact or
high-precision fallback before the representable ratio is converted back to
`Float64`. An unrepresentable result raises an error instead of being reported
as a finite objective.

---

## 7. Advanced Topics

### 7.1 Multi‑Objective Ratio Goals

More complex design targets can be expressed as weighted sums of ratios:

```math
J_{\text{multi}} = \alpha \frac{f_1}{g_1} + \beta \frac{f_2}{g_2},
```

where $f_1, g_1$ might correspond to a main‑beam region and $f_2, g_2$ to a sidelobe region (with negative $\beta$ to suppress sidelobes). Each ratio requires its own pair of adjoint solves, increasing the cost linearly with the number of ratio terms.

### 7.2 Constrained Ratio Optimization

Instead of a pure ratio, one may want to maximize $f$ subject to $g \le G_{\max}$ (total‑power constraint). This can be solved via the method of Lagrange multipliers, which again leads to two adjoint solves per iteration.

### 7.3 Relation to Generalized Eigenvalue Problems

Maximizing $J = f/g$ is equivalent to maximizing the Rayleigh quotient

```math
\frac{\mathbf{I}^\dagger \mathbf{Q}_t \mathbf{I}}{\mathbf{I}^\dagger \mathbf{Q}_{\mathrm{tot}} \mathbf{I}},
```

which is a generalized eigenvalue problem. The gradient‑based approach iteratively improves the current distribution $\mathbf{I}$ while respecting the EFIE constraint, effectively solving a constrained generalized eigenvalue problem.

---

## 8. Summary of Key Formulas

| Quantity | Expression |
|----------|------------|
| Ratio objective | $\displaystyle J = \frac{\mathbf{I}^\dagger \mathbf{Q}_t \mathbf{I}}{\mathbf{I}^\dagger \mathbf{Q}_{\mathrm{tot}} \mathbf{I}}$ |
| Quotient‑rule gradient | $\displaystyle \frac{\partial J}{\partial \theta_p} = \frac{g \partial f/\partial \theta_p - f \partial g/\partial \theta_p}{g^2}$ |
| Adjoint equations | $\mathbf{Z}^\dagger \boldsymbol{\lambda}_f = \mathbf{Q}_t \mathbf{I}$, $\quad \mathbf{Z}^\dagger \boldsymbol{\lambda}_g = \mathbf{Q}_{\mathrm{tot}} \mathbf{I}$ |
| Gradient (resistive) | $\displaystyle \frac{\partial J}{\partial \theta_p} = \frac{2}{g^2}\bigl(g \Re\{l_p^{(f)}\} - f \Re\{l_p^{(g)}\}\bigr)$ |
| Gradient (reactive) | $\displaystyle \frac{\partial J}{\partial \theta_p} = -\frac{2}{g^2}\bigl(g \Im\{l_p^{(f)}\} - f \Im\{l_p^{(g)}\}\bigr)$ |

---

## 9. Code Mapping

- **`src/optimization/Optimize.jl`** – Ratio optimizer `optimize_directivity`.
- **`src/optimization/Adjoint.jl`** – Adjoint solves `solve_adjoint` and gradient assembly utilities.
- **`src/optimization/QMatrix.jl`** – Construction of $\mathbf{Q}_t$ and $\mathbf{Q}_{\mathrm{tot}}$ matrices (`build_Q`, masks via `cap_mask` or custom logical masks).
- **`src/solver/Solve.jl`** – Forward solve and conditioned system preparation.
- **`examples/03_beamsteering_physical_unitcell.jl`** – Complete beam‑steering example.
- **`test/test_patch_preconditioning.jl`** – Comparison of ratio‑objective gradients with finite differences.

---

## 10. Exercises

### 10.1 Conceptual Questions

1. **Scale invariance**: Prove that the ratio objective $J = f/g$ is invariant under scaling $\mathbf{I} \to \alpha \mathbf{I}$ for any non‑zero complex scalar $\alpha$. Why is this property desirable for beam‑steering optimization?
2. **Cancellation analysis**: Suppose $f = 1.0$ and $g = 2.0$, so $J = 0.5$. If $\mathbf{Q}_t \mathbf{I}$ and $\mathbf{Q}_{\mathrm{tot}} \mathbf{I}$ are computed with relative error $10^{-8}$, estimate the error in $\mathbf{Q}_{\mathrm{eff}} \mathbf{I} = \mathbf{Q}_t \mathbf{I} - J \mathbf{Q}_{\mathrm{tot}} \mathbf{I}$. Compare with the error in the two‑solve approach.
3. **Physical interpretation**: What does a negative gradient component $\partial J/\partial \theta_p$ indicate for a reactive sheet? Should you increase or decrease $\theta_p$ to improve directivity?

### 10.2 Derivation Tasks

1. **Derive the quotient‑rule gradient**: Start from $J = f/g$ and apply the chain rule together with the adjoint gradient formula for $f$ and $g$. Obtain the final expressions for resistive and reactive sheets.
2. **Generalized eigenvalue connection**: Show that maximizing $J = \mathbf{I}^\dagger \mathbf{Q}_t \mathbf{I} / \mathbf{I}^\dagger \mathbf{Q}_{\mathrm{tot}} \mathbf{I}$ subject to $\mathbf{Z} \mathbf{I} = \mathbf{v}$ is equivalent to solving a constrained generalized eigenvalue problem. What is the Lagrangian?

### 10.3 Coding Exercises

1. **Basic ratio optimization**: Run the example from Section 5.1 and visualize the optimization trace. Does the directivity ratio converge monotonically?
2. **Target‑region sweep**: Vary the target cone half‑width (5°, 10°, 20°) and run optimizations for each. Compare the final directivity values and far‑field patterns. Explain the trade‑off between beam width and peak directivity.
3. **Gradient verification**: Write a finite‑difference check for the ratio gradient. Perturb each parameter by $\epsilon = 10^{-4}\,\Omega$ and compare the norm of the result with `gnorm` in the first trace entry of `optimize_directivity` without bounds. Ensure relative error $< 10^{-5}$.

### 10.4 Advanced Challenges

1. **Sidelobe suppression**: Design a ratio objective that maximizes power in a main‑beam cone while suppressing power in a sidelobe region. Implement this as $J = f_{\mathrm{main}}/g_{\mathrm{total}} - \beta f_{\mathrm{sidelobe}}/g_{\mathrm{total}}$ and optimize for $\beta = 0.1, 0.5, 1.0$. Compare the resulting patterns.
2. **Multi‑frequency ratio optimization**: Extend the ratio objective to average performance over a band of frequencies: $J_{\mathrm{band}} = \frac{1}{K} \sum_{k=1}^K J(\omega_k)$. Implement frequency‑looping inside `optimize_directivity` and test on a small bandwidth (e.g., $0.95f_0$ to $1.05f_0$).

---

## 11. Chapter Checklist

After studying this chapter, you should be able to:

- [ ] **Write** the ratio objective $J = f/g$ in terms of target‑ and total‑power matrices $\mathbf{Q}_t$, $\mathbf{Q}_{\mathrm{tot}}$.
- [ ] **Derive** the quotient‑rule gradient formula and explain why it requires derivatives of both $f$ and $g$.
- [ ] **Compare** the ordinary two-adjoint path with the equivalent high-precision single-adjoint fallback.
- [ ] **Use** `optimize_directivity` with appropriate box constraints and conditioning options.
- [ ] **Interpret** optimization traces and adjust target‑region parameters to control beam width and sidelobe levels.
- [ ] **Verify** ratio‑objective gradients with finite‑difference checks.

If you can confidently check all items, you have mastered ratio‑objective optimization in `DiffMoM.jl` and are ready to proceed to Chapter 4 (Optimization Workflow).

---

## 12. Further Reading

1. **Directivity and ratio objectives in antenna design**:
   - Balanis, C. A. (2016). *Antenna theory: analysis and design* (4th ed.). Wiley. (Chapter 2 covers directivity definitions.)
   - Haupt, R. L., & Werner, D. H. (2007). *Genetic algorithms in electromagnetics*. Wiley.

2. **Ratio objectives and adjoint gradients**:
   - Dinkelbach, W. (1967). *On nonlinear fractional programming*. Management Science, 13(7), 492–498. (Replaces the ratio by a sequence of differences.)
   - Lalau-Keraly, C. M., et al. (2013). *Adjoint shape optimization applied to electromagnetic design*. Optics Express, 21(18), 21693.

3. **Beam‑steering metasurfaces**:
   - Yu, N., et al. (2011). *Light propagation with phase discontinuities: generalized laws of reflection and refraction*. Science, 334(6054), 333–337.
   - Pfeiffer, C., & Grbic, A. (2013). *Metamaterial Huygens' surfaces: tailoring wave fronts with reflectionless sheets*. Physical Review Letters, 110(19), 197401.

4. **Continuous and discrete adjoint methods**:
   - Giles, M. B., & Pierce, N. A. (2000). *An introduction to the adjoint approach to design*. Flow, Turbulence and Combustion, 65(3–4), 393–415.
   - Nadarajah, S. K., & Jameson, A. (2000). *A comparison of the continuous and discrete adjoint approach to automatic aerodynamic optimization*. AIAA Paper 2000–0667.

---

*Next: Chapter 4, "Optimization Workflow," provides an end‑to‑end practical guide for inverse design, covering objective setup, solver calls, line‑search behavior, diagnostic checks, and post‑optimization validation.*
