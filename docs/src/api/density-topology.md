# API: Density Topology

Byte-budget defaults on this page query the process's OS-reported available memory at each call, clamped only to Julia's `Int` capacity. An explicit byte budget keeps the original operation-owned raw-array accounting and rejection checks. The default is a snapshot, not a reservation or a bound on total process memory; if the OS reports zero, provide an explicit budget.

## Purpose

Reference for the density-based topology optimization API:

- Per-triangle material interpolation (SIMP-style impedance penalty).
- Density filtering and Heaviside projection.
- Adjoint gradients through the full chain `rho -> rho_tilde -> rho_bar -> J`.

This API is intended for design problems where each triangle carries a scalar density variable `rho_t in [0,1]`.

---

## `DensityConfig`

Configuration type for density interpolation and penalty scaling.

```julia
struct DensityConfig
    p::Float64          # SIMP penalization power
    Z_max::ComplexF64   # void penalty impedance (real = resistive, imaginary = reactive)
    vf_target::Float64  # target metal volume fraction
end
```

### Constructor

```julia
DensityConfig(; p=3.0, Z_max_factor=1000.0, eta0=376.730313668, vf_target=0.5, reactive=false)
```

Constructs:

- `p`: SIMP power.
- `Z_max = Z_max_factor * eta0`. With `reactive=true`, `Z_max` is purely imaginary
  (`Z_max = im * Z_max_factor * eta0`, a `jX` reactive penalty) which preserves power
  conservation; with `reactive=false` (default) `Z_max` is real (resistive penalty,
  which introduces artificial absorption).
- `vf_target`: target volume fraction.

`p` must be finite and at least `1`; `Z_max_factor` and `eta0` must be finite
and positive; and `vf_target` must be finite and lie in `[0, 1]`. Direct
three-argument construction likewise requires finite, nonzero `Z_max`.

---

## Density-Interpolated Penalty Assembly

### `precompute_triangle_mass(mesh, rwg; quad_order=3, max_work_bytes=536_870_912, max_terms=200_000_000)`

Precompute per-triangle mass matrices:

```
M_t[m,n] = integral_t f_m . f_n dS
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mesh` | `TriMesh` | -- | Geometry mesh. |
| `rwg` | `RWGData` | -- | RWG basis data. |
| `quad_order` | `Int` | `3` | Triangle quadrature order. |
| `max_work_bytes` | `Integer` | `536_870_912` | Raw-payload ceiling for quadrature/support workspaces, triplet builders, compact results, and constructor transients. |
| `max_terms` | `Integer` | `200_000_000` | Ceiling for local basis-pair/quadrature evaluations. |

**Returns:** `Vector{LocalMassMatrix{T}}` of length `Nt`, one compact local matrix per
triangle. The element type `T` is `Float64` for real RWG coefficients and `ComplexF64`
when the RWG coefficients are complex. `LocalMassMatrix` is an `AbstractMatrix` of size
`N x N` (`N = rwg.nedges`) stored in compact triplet form.

Only basis functions supported on triangle `t` contribute to `M_t`.

---

### `assemble_Z_penalty(Mt, rho_bar, config; max_output_bytes=Sys.free_memory())`

Assemble the density penalty matrix:

```
Z_penalty = -sum_t (1 - rho_bar[t]^p) * Z_max * M_t
```

with `p = config.p`, `Z_max = config.Z_max`. Triangle `t` is a sheet of
impedance `(1 - rho_bar[t]^p) * Z_max`. The minus sign is that of
`assemble_Z_impedance`, because the EFIE matrix tests the scattered field and
`E_inc + E_sca = Z_s J` holds on the sheet. A `Z_max` with positive real part
absorbs power, and a positive imaginary part is inductive.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `Mt` | `Vector{<:AbstractMatrix}` | -- | Triangle mass matrices from `precompute_triangle_mass`. |
| `rho_bar` | `AbstractVector{<:Real}` | -- | Projected densities, length `Nt`. |
| `config` | `DensityConfig` | -- | Density optimization configuration. |
| `max_output_bytes` | `Integer` | `Sys.free_memory()` | Raw-payload ceiling for the dense penalty matrix, checked before allocation. |

**Returns:** `Matrix{ComplexF64}` dense penalty matrix.

Behavior:
- `rho_bar[t] = 1`: no penalty on triangle `t`.
- `rho_bar[t] = 0`: maximum penalty `-Z_max * M_t`.

The density count must equal the mass-matrix count, all mass matrices must
have one common square shape, and every density must be finite and lie in
`[0, 1]`.

---

### `assemble_dZ_drhobar(Mt, rho_bar, config, t)`

Derivative of the penalty matrix with respect to one projected density:

```
dZ/drho_bar[t] = p * rho_bar[t]^(p-1) * Z_max * M_t
```

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `Mt` | `Vector{<:AbstractMatrix}` | Triangle mass matrices. |
| `rho_bar` | `AbstractVector{<:Real}` | Projected densities. |
| `config` | `DensityConfig` | Density configuration. |
| `t` | `Int` | Triangle index (1-based). |

**Returns:** Matrix with the same shape as `M_t`.

---

## Filtering and Projection

### `build_filter_weights(mesh, r_min; max_triplet_bytes=536_870_912)`

Build the sparse conic filter weights:

```
W[t,s] = A_s * max(0, r_min - ||c_t - c_s||)
```

where `c_t` are triangle centroids and `A_s` triangle areas. A common factor of
all weights cancels in the filter: the areas are relative to the largest one, and
weights above 1 are scaled down.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `mesh` | `TriMesh` | Mesh with `Nt` triangles. |
| `r_min` | `Float64` | Filter radius (meters). |
| `max_triplet_bytes` | `Integer` | Maximum raw payload of the temporary row, column, and value triplet arrays. The exact triplet count is checked before those arrays are allocated. |

**Returns:** Tuple `(W, w_sum)` where:
- `W::SparseMatrixCSC{Float64,Int}` (size `Nt x Nt`)
- `w_sum::Vector{Float64}` with `w_sum[t] = sum_s W[t,s]`

`r_min` must be finite and positive.

---

### `apply_filter(W, w_sum, rho)`

Apply density filtering:

```
rho_tilde = (W * rho) ./ w_sum
```

**Returns:** Filtered density vector `rho_tilde`.

The vector dimensions must match the filter, and every entry of `w_sum` must be finite and positive.

---

### `apply_filter_transpose(W, w_sum, g_rho_tilde)`

Adjoint (transpose) of the filtering map, used in gradient backpropagation:

```
g_rho = W' * (g_rho_tilde ./ w_sum)
```

**Returns:** Gradient with respect to raw densities `rho`.

The vector dimensions must match the filter, and every entry of `w_sum` must be finite and positive.

---

### `heaviside_project(rho_tilde, beta, eta=0.5)`

Smooth Heaviside projection:

```
rho_bar = [tanh(beta*eta) + tanh(beta*(rho_tilde - eta))] /
          [tanh(beta*eta) + tanh(beta*(1-eta))]
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `rho_tilde` | `AbstractVector` | -- | Filtered densities. |
| `beta` | `Real` | -- | Sharpness parameter. |
| `eta` | `Real` | `0.5` | Threshold parameter. |

**Returns:** Projected densities `rho_bar`.

`beta` must be finite and positive; `eta` must be finite and lie in `[0, 1]`.

---

### `heaviside_derivative(rho_tilde, beta, eta=0.5)`

Derivative of the smooth Heaviside map:

```
dH/drho_tilde =
beta * (1 - tanh(beta*(rho_tilde-eta))^2) /
[tanh(beta*eta) + tanh(beta*(1-eta))]
```

**Returns:** Vector of elementwise derivatives.

---

### `filter_and_project(W, w_sum, rho, beta, eta=0.5)`

Run the full pipeline:

```
rho_tilde = apply_filter(W, w_sum, rho)
rho_bar   = heaviside_project(rho_tilde, beta, eta)
```

**Returns:** Tuple `(rho_tilde, rho_bar)`.

---

### `gradient_chain_rule(g_rho_bar, rho_tilde, W, w_sum, beta, eta=0.5)`

Backpropagate a gradient through projection and filtering:

```
g_rho_tilde = g_rho_bar .* heaviside_derivative(rho_tilde, beta, eta)
g_rho       = apply_filter_transpose(W, w_sum, g_rho_tilde)
```

**Returns:** Gradient with respect to raw design variables `rho`.

---

## Adjoint Gradients for Density Designs

### `gradient_density(Mt, I, lambda, rho_bar, config)`

Compute gradient with respect to projected densities:

```
g[t] = -2 * Re( lambda' * (dZ/drho_bar[t]) * I )
```

with `dZ/drho_bar[t]` from `assemble_dZ_drhobar`.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `Mt` | `Vector{<:AbstractMatrix}` | Triangle mass matrices. |
| `I` | `Vector{<:Number}` | Forward current coefficients. |
| `lambda` | `Vector{<:Number}` | Adjoint variable. |
| `rho_bar` | `AbstractVector{<:Real}` | Projected densities. |
| `config` | `DensityConfig` | Density configuration. |

**Returns:** `Vector{Float64}` with one entry per triangle.

---

### `gradient_density_full(Mt, I, lambda, rho_tilde, rho_bar, config, W, w_sum, beta; eta=0.5)`

Full gradient with chain rule to raw densities:

1. `g_rho_bar = gradient_density(...)`
2. `g_rho = gradient_chain_rule(g_rho_bar, rho_tilde, W, w_sum, beta, eta)`

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `Mt` | `Vector{<:AbstractMatrix}` | Triangle mass matrices. |
| `I` | `Vector{<:Number}` | Forward coefficients. |
| `lambda` | `Vector{<:Number}` | Adjoint coefficients. |
| `rho_tilde` | `AbstractVector{<:Real}` | Filtered densities. |
| `rho_bar` | `AbstractVector{<:Real}` | Projected densities. |
| `config` | `DensityConfig` | Density configuration. |
| `W` | `AbstractSparseMatrix` | Filter matrix. |
| `w_sum` | `AbstractVector` | Filter row sums. |
| `beta` | `Real` | Projection sharpness. |
| `eta` | `Real` | Projection threshold (`0.5` default). |

**Returns:** `Vector{Float64}` gradient with respect to raw `rho`.

---

## Typical Pipeline

```julia
cfg = DensityConfig(; p=3.0, Z_max_factor=1000.0, vf_target=0.5)

Mt = precompute_triangle_mass(mesh, rwg)
W, w_sum = build_filter_weights(mesh, r_min)

rho_tilde, rho_bar = filter_and_project(W, w_sum, rho, beta, eta)
Z_pen = assemble_Z_penalty(Mt, rho_bar, cfg)
Z = Z_efie + Z_pen

I = solve_forward(Z, v)
lambda = solve_adjoint(Z, Q, I)

g_rho = gradient_density_full(Mt, I, lambda, rho_tilde, rho_bar, cfg, W, w_sum, beta; eta=eta)
```

---

## Notes

- `build_filter_weights` buckets triangle centroids into a uniform spatial grid (cell size `r_min`) and searches only the 3x3x3 neighbour stencil, so it is ~O(`Nt`) average for quasi-uniform meshes while producing the same weights as a brute-force pair loop.
- `precompute_triangle_mass` returns one compact `LocalMassMatrix` per triangle; memory grows with both RWG count and local support overlap.
- The penalty model uses a complex `Z_max` (`ComplexF64`): a real value gives a resistive penalty (artificial absorption), while `reactive=true` gives a purely imaginary `jX` penalty that preserves power conservation. Large magnitudes improve material contrast but can worsen conditioning.
- `gradient_density_full` assumes `rho_tilde` and `rho_bar` come from the same `W`, `w_sum`, `beta`, `eta` pipeline used in the forward pass.

---

## Code Mapping

| File | Contents |
|------|----------|
| `src/assembly/DensityInterpolation.jl` | `DensityConfig`, `precompute_triangle_mass`, `assemble_Z_penalty`, `assemble_dZ_drhobar` |
| `src/optimization/DensityFiltering.jl` | `build_filter_weights`, `apply_filter`, `apply_filter_transpose`, `heaviside_project`, `heaviside_derivative`, `filter_and_project`, `gradient_chain_rule` |
| `src/optimization/DensityAdjoint.jl` | `gradient_density`, `gradient_density_full` |

---

## Exercises

- **Basic:** Build `W, w_sum` for a small mesh and verify `filter_and_project` returns vectors of length `ntriangles(mesh)`.
- **Practical:** For a fixed `rho`, sweep `beta = 1, 4, 16, 64` and confirm `rho_bar` becomes increasingly binary.
- **Challenge:** Verify `gradient_density_full` against central finite differences on 5--10 random density variables and report max relative error.
