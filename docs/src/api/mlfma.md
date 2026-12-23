# API: MLFMA (Multi-Level Fast Multipole Algorithm)

Byte-budget defaults on this page query the process's OS-reported available memory at each call, clamped only to Julia's `Int` capacity. An explicit byte budget keeps the original operation-owned raw-array accounting and rejection checks. The default is a snapshot, not a reservation or a bound on total process memory; if the OS reports zero, provide an explicit budget.

## Purpose

The MLFMA module provides a hierarchical EFIE matrix-vector product with an
expected `O(N log N)` cost under its sampling and tree-balance assumptions. It
integrates with the GMRES/preconditioner infrastructure.
`solve_scattering(method=:auto)` can select MLFMA through configurable
unknown-count thresholds. The `solve_scattering` docstring owns the exact
branch conditions and defaults; they are dispatch rules, not
hardware-independent crossover measurements.

---

## Types

### `SphereSampling`

Spherical sampling grid for MLFMA plane-wave representation at a given truncation order.

```julia
struct SphereSampling
    L::Int                    # truncation order
    ntheta::Int
    nphi::Int
    npts::Int                 # = ntheta * nphi
    theta::Vector{Float64}
    phi::Vector{Float64}
    weights::Vector{Float64}
    khat::Matrix{Float64}     # (3, npts) unit direction vectors
end
```

**Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `L` | `Int` | Truncation order for the multipole expansion. |
| `ntheta` | `Int` | Number of theta (polar) sampling points (`L + 1`). |
| `nphi` | `Int` | Number of phi (azimuthal) sampling points (`2L + 2`). |
| `npts` | `Int` | Total sample points (`ntheta * nphi`). |
| `theta` | `Vector{Float64}` | Polar angles in radians (from Gauss-Legendre nodes). |
| `phi` | `Vector{Float64}` | Azimuthal angles in radians (uniform grid). |
| `weights` | `Vector{Float64}` | Quadrature weights (GL weight * dphi). |
| `khat` | `Matrix{Float64}` | `(3, npts)` unit direction vectors `[sin(theta)cos(phi), sin(theta)sin(phi), cos(theta)]`. |

---

### `MLFMAOperator <: AbstractMatrix{ComplexF64}`

Matrix-free operator that computes matrix-vector products of the EFIE, MFIE, or CFIE using the MLFMA algorithm. Supports `size`, `eltype`, `mul!`, `*`, `adjoint`, and element access `A[i,j]`. Scalar indexing evaluates the complete MLFMA response to the corresponding basis vector. Its preallocated workspace is lock-protected so the same operator can be shared safely across threads.

```julia
struct MLFMAOperator <: AbstractMatrix{ComplexF64}
    octree::Octree
    Z_near::SparseMatrixCSC{ComplexF64,Int}
    k::Float64
    eta0::Float64
    prefactor::ComplexF64
    samplings::Vector{SphereSampling}
    trans_factors::Vector{Dict{NTuple{3,Int}, Vector{ComplexF64}}}
    trans_plans::Vector{TranslationPlan}
    bf_patterns::Array{ComplexF64,3}
    interp_theta::Vector{Matrix{Float64}}
    interp_phi::Vector{Matrix{Float64}}
    agg_filters::Vector{Vector{Matrix{Float64}}}
    disagg_filters::Vector{Vector{Matrix{Float64}}}
    N::Int
    workspace::MLFMAWorkspace
    max_matvec_scratch_bytes::Int
    max_exact_combine_work::Int
    rx_patterns::Array{ComplexF64,3}
    formulation::Symbol
end
```

**Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `octree` | `Octree` | Octree spatial decomposition. See [octree.md](octree.md). |
| `Z_near` | `SparseMatrixCSC{ComplexF64,Int}` | Sparse near-field matrix (neighbor interactions), in original BF ordering. |
| `k` | `Float64` | Wavenumber (rad/m). |
| `eta0` | `Float64` | Free-space impedance used during assembly. |
| `prefactor` | `ComplexF64` | Far-field scaling factor `-k^2 * eta0 / (16π^2)` applied to the disaggregated result. |
| `samplings` | `Vector{SphereSampling}` | Per-level spherical sampling grids for levels `2:nLevels`, indexed by `level - 1`. |
| `trans_factors` | `Vector{Dict{NTuple{3,Int}, Vector{ComplexF64}}}` | Per-level precomputed translation factors keyed by relative box position, indexed by `level - 1`. |
| `trans_plans` | `Vector{TranslationPlan}` | *(internal)* Per-level flattened translation schedule that replaces the per-interaction `Dict` lookup in the matvec hot loop. Built from `trans_factors`. |
| `bf_patterns` | `Array{ComplexF64,3}` | `(4, npts_leaf, N)` radiation patterns per BF: components 1:3 = vector, 4 = scalar (div/k). |
| `interp_theta` | `Vector{Matrix{Float64}}` | *(internal, unused)* Kept empty for compatibility; the matvec uses the per-m spectral filters instead of dense Lagrange θ interpolation. |
| `interp_phi` | `Vector{Matrix{Float64}}` | *(internal, unused)* Kept empty for compatibility; see `interp_theta`. |
| `agg_filters` | `Vector{Vector{Matrix{Float64}}}` | Per-level per-m θ filters for aggregation (child to parent), indexed `[level][m+1]`. |
| `disagg_filters` | `Vector{Vector{Matrix{Float64}}}` | Per-level per-m θ filters for disaggregation (parent to child), indexed `[level][m+1]`. |
| `N` | `Int` | Number of RWG unknowns. |
| `workspace` | `MLFMAWorkspace` | *(internal)* Pre-allocated ordinary-path buffers reused by `mul!`; exceptional exponent-banded products use bounded temporary storage. `workspace.work_lock` serializes forward and adjoint access. |
| `max_matvec_scratch_bytes` | `Int` | Maximum raw temporary payload allowed for one exceptional exponent-banded matvec. |
| `max_exact_combine_work` | `Int` | Limit of the high-precision work in one matvec. Only an input with components outside `2^±500` needs such work. Beyond the limit it raises an error. |
| `rx_patterns` | `Array{ComplexF64,3}` | `(4, npts_leaf, N)` receive patterns of the leaf boxes. The EFIE uses `bf_patterns` for this. |
| `formulation` | `Symbol` | `:efie`, `:mfie`, or `:cfie`. |

**Supported operations:**

- `size(A)` returns `(N, N)`
- `A * x` and `mul!(y, A, x)` compute the MLFMA matvec in O(N log N). With more than
  1000 unknowns, this and the near-field assembly use all threads of Julia. The result
  does not depend on their number.
- `A * X` with a matrix `X` takes one product for each column. `Matrix(A)` takes `N` of
  them and `N^2` complex numbers of memory, so it serves tests of small problems.
- `adjoint(A)` returns an `MLFMAAdjointOperator`
- `A[i, j]` evaluates the complete near- and far-field operator entry

---

### `MLFMAAdjointOperator <: AbstractMatrix{ComplexF64}`

Hermitian adjoint of `MLFMAOperator`. Obtained via `adjoint(A)`. Uses conjugated translation factors and swapped aggregation/disaggregation roles.

```julia
struct MLFMAAdjointOperator <: AbstractMatrix{ComplexF64}
    op::MLFMAOperator
end
```

---

## Functions

### `build_mlfma_operator(mesh, rwg, k; kwargs...)`

Build an MLFMA operator for the EFIE system. This is the main entry point for constructing the fast solver.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mesh` | `TriMesh` | -- | Triangle mesh. |
| `rwg` | `RWGData` | -- | RWG basis data. |
| `k` | `Real` | -- | Wavenumber (rad/m). |
| `leaf_lambda` | `Real` | `0.25` | Leaf box edge length in wavelengths. Controls octree depth. |
| `quad_order` | `Int` | `3` | Surface quadrature order for radiation patterns and near-field. |
| `precision` | `Int` | `3` | Constant `p` of the truncation order, see [MLFMA](../methods/06-mlfma.md). A larger value reduces the error, but it is not the number of correct digits. With the default leaves, products for plates and strips had a relative error of 5e-4 to 3e-3 for `precision = 3` and 2e-5 to 1e-4 for `precision = 10`. For plane waves near grazing incidence, whose products are small, it was up to 1.5e-2 and 3e-4. With `leaf_lambda = 0.5` it was 1e-5 to 1e-4 for `precision = 3`, at the cost of a larger near field. |
| `eta0` | `Real` | `376.730313668` | Free-space impedance. |
| `max_sampling_points` | `Int` | `2_100_000` | Maximum spherical-grid points at any level. |
| `max_setup_bytes` | `Int` | `Sys.free_memory()` | Maximum estimated bytes for the octree plus MLFMA sampling, translation, filter, pattern, and workspace storage. |
| `max_nearfield_entries` | `Int` | `50_000_000` | Maximum exact count of leaf-neighbor matrix entries. |
| `max_nearfield_bytes` | `Int` | `Sys.free_memory()` | Maximum raw payload of the near-field CSC arrays. |
| `max_adjacency_pairs` | `Int` | `20_000_000` | Maximum edge-derived triangle-pair records in the near-field EFIE cache. |
| `max_translation_terms` | `Int` | `50_000_000` | Maximum Legendre recurrence terms for one unique translation offset. |
| `max_matvec_scratch_bytes` | `Int` | `536_870_912` | Maximum raw temporary payload for an exceptional exponent-banded matvec. |
| `max_exact_combine_work` | `Int` | `2_000_000` | Limit of the high-precision work in one matvec. Only an input with components outside `2^±500` needs such work. Beyond the limit it raises an error. |
| `verbose` | `Bool` | `false` | Print progress messages. |

**Returns:** `MLFMAOperator`.

The setup, near-field, and translation-work limits are checked before the
corresponding allocation or recurrence work. Translation evaluation uses an
in-place three-term Legendre recurrence, so its temporary storage is O(1) per
sample direction. The other resource limits are checked before near-field
assembly or spherical sampling allocation. Increase them explicitly only
after budgeting memory for the target geometry. Direct calls to
`make_sphere_sampling` use the same `2_100_000`-point default and accept a
`max_points` override.

**Choosing `leaf_lambda`:**

`leaf_lambda` changes octree depth, near-field storage, sampling work, and
translation accuracy. No single value is reliable across geometries and
frequencies. Sweep candidate values on a representative problem and record
matvec or RCS error against a trusted reference together with build time,
solve time, and peak memory. Reject settings that fail the required observable
tolerance even when their solver residual is small.

**Example:**

```julia
k = 2pi * freq / c0
A_mlfma = build_mlfma_operator(mesh, rwg, k; leaf_lambda=1.0, verbose=true)

# Build preconditioner and solve
P = build_mlfma_preconditioner(A_mlfma; ilu_tau=1e-3)
I, stats = solve_gmres(A_mlfma, v; preconditioner=P)
println("GMRES iters: ", stats.niter)
```

---

### `assemble_mlfma_nearfield(octree, mesh, rwg, k; quad_order=3, eta0=376.730313668, max_nearfield_entries=50_000_000, max_nearfield_bytes=Sys.free_memory(), max_cache_bytes=Sys.free_memory(), max_adjacency_pairs=20_000_000, formulation=:efie, cfie_alpha=0.5, near_quad_order=7, singular_quad_points=8)`

Assemble the near-field (neighbor interaction) sparse matrix for MLFMA. Only computes entries `Z[m,n]` for BF pairs `(m, n)` that belong to neighboring leaf boxes in the octree. Returns a CSC sparse matrix in the original BF ordering.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `octree` | `Octree` | -- | Octree spatial decomposition. |
| `mesh` | `TriMesh` | -- | Triangle mesh. |
| `rwg` | `RWGData` | -- | RWG basis data. |
| `k` | `Real` | -- | Wavenumber (rad/m). |
| `quad_order` | `Int` | `3` | Quadrature order of the entries. |
| `eta0` | `Real` | `376.730313668` | Free-space impedance. |
| `max_nearfield_entries` | `Int` | `50_000_000` | Maximum exact leaf-neighbor entry count. |
| `max_nearfield_bytes` | `Int` | `Sys.free_memory()` | Maximum raw CSC-array payload. |
| `max_cache_bytes` | `Integer` | `Sys.free_memory()` | Estimated EFIE quadrature/RWG/adjacency cache ceiling. |
| `max_adjacency_pairs` | `Integer` | `20_000_000` | Maximum edge-derived triangle-pair records. |
| `formulation` | `Symbol` | `:efie` | Integral equation: `:efie`, `:mfie`, or `:cfie`. |
| `cfie_alpha` | `Real` | `0.5` | Weight of the EFIE in the CFIE. |
| `near_quad_order` | `Int` | `7` | Inner rule for close triangles of the MFIE, as in `assemble_Z_mfie`. |
| `singular_quad_points` | `Int` | `8` | Points per direction of the outer rule for close triangles of the MFIE, as in `assemble_Z_mfie`. |

**Returns:** `SparseMatrixCSC{ComplexF64, Int}` of size `(N, N)`.

**Note:** Resource limits are checked before the EFIE cache or CSC arrays
are allocated. The matrix is assembled directly in column-major order without
a triplet intermediate. This is called internally by `build_mlfma_operator`;
direct custom workflows receive the same fail-closed limits.

---

## MLFMA Algorithm Overview

The MLFMA matvec `y = A * x` computes:

1. **Near-field:** `y = Z_near * x` (sparse matvec)
2. **Leaf aggregation:** Compute plane-wave radiation patterns weighted by `x`
3. **Bottom-up aggregation:** Interpolate child-level patterns to parent sampling using per-m spectral filters (associated Legendre `P_l^m` band-limiting), then apply phase shift for center translation
4. **Translation:** At each level, multiply aggregated patterns by precomputed translation operators for interaction-list box pairs
5. **Top-down disaggregation:** Phase shift parent incoming fields to child centers, then apply per-m spectral filter to child sampling
6. **Leaf disaggregation:** Project incoming fields onto BF receiving patterns and accumulate into `y`

### Radiation patterns

Each BF has a 4-component radiation pattern `(fx, fy, fz, div/k)` at the leaf-level sampling points. The vector components represent the surface-current contribution; the scalar component (divergence/k) represents the charge contribution. This 4-component representation is equivalent to the standard 2-component `(theta-hat, phi-hat)` representation but avoids coordinate singularities at the poles.

### Per-m spectral filters

Aggregation and disaggregation use per-azimuthal-mode (`m`) spectral filters based on associated Legendre functions `P_l^m`. This correctly band-limits all azimuthal modes, unlike separated Lagrange interpolation which fails for odd `m` near the poles.

---

## Preconditioners for MLFMA

See [assembly-solve.md](assembly-solve.md) for the full preconditioner API.
MLFMA-compatible options include:

| Builder | Type | When to use |
|---------|------|-------------|
| `build_mlfma_preconditioner(A; ilu_tau=1e-3)` | `PermutedPrecondData` wrapping `ILUPreconditionerData` | Reorders `Z_near` before ILU; compare fill, setup, and iterations. |
| `build_block_diag_preconditioner(A; max_storage_bytes=536_870_912)` | `BlockDiagPrecondData` | Independently factors leaf blocks; dense leaf-factor storage is preflighted. |
| `build_nearfield_preconditioner(A.Z_near; factorization=:ilu)` | `ILUPreconditionerData` | Direct ILU on Z_near without reordering. |

---

## Code Mapping

| File | Contents |
|------|----------|
| `src/fast/MLFMA.jl` | `MLFMAOperator`, `MLFMAAdjointOperator`, `build_mlfma_operator`, `SphereSampling`, `assemble_mlfma_nearfield`, translation operators, spectral filters, matvec |
| `src/fast/Octree.jl` | Octree data structures used by MLFMA. See [octree.md](octree.md). |
| `src/solver/NearFieldPreconditioner.jl` | `build_mlfma_preconditioner`, `build_block_diag_preconditioner` |
