# API: Dielectric Surface Integral Equation (3D)

Byte-budget defaults on this page query the process's OS-reported available memory at each call, clamped only to Julia's `Int` capacity. An explicit byte budget keeps the original operation-owned raw-array accounting and rejection checks. The default is a snapshot, not a reservation or a bound on total process memory; if the OS reports zero, provide an explicit budget.

## Purpose

Reference for the closed-surface dielectric surface integral equation (SIE) solver for homogeneous isotropic bodies. Two formulations are supported: the first-kind **PMCHWT** (Poggio-Miller-Chang-Harrington-Wu-Tsai) system and the second-kind **Müller** system. PMCHWT is more accurate on the same mesh. Müller needs far fewer GMRES iterations, and their number hardly grows on a finer mesh ([comparison](../formulations/04-dielectric-sie.md)). Both equivalent-current formulations solve for the tangential electric and magnetic surface currents `[J; M]` on the closed boundary between an exterior and an interior medium, using RWG basis functions on a closed triangle mesh.

The electric-current blocks of PMCHWT reuse the package's singularity-treated EFIE
assembly (see [assembly-solve.md](assembly-solve.md)). The magnetic-field `K`
operator takes the singular part of touching and close panel pairs in closed
form, as the MFIE does. The PMCHWT/Müller sphere comparison
and its current tolerances live in the `PMCHWT vs Muller currents agree
(dielectric sphere)` testset.

All routines require a **closed** mesh: build the RWG basis with `build_rwg(mesh; allow_boundary=false, require_closed=true)` (see [rwg.md](rwg.md) and [types.md](types.md)). Both dense and matrix-free assembly are available; the matrix-free path is used by `solver=:gmres`.

This subsystem lives in `src/mom3d/SurfaceIE3D.jl`.

**See also:** for the theory and a worked walkthrough, see
[Dielectric Surface Integral Equations (PMCHWT / Müller)](../formulations/04-dielectric-sie.md).

---

## Media

### `struct DielectricMedium3D`

Holds the constitutive parameters and derived wave constants for one homogeneous isotropic region.

```julia
struct DielectricMedium3D
    eps_r::ComplexF64
    mu_r::ComplexF64
    k::ComplexF64
    eta::ComplexF64
end
```

**Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `eps_r` | `ComplexF64` | Relative permittivity of the medium. |
| `mu_r` | `ComplexF64` | Relative permeability of the medium. |
| `k` | `ComplexF64` | Wavenumber in the medium, `k = k0 * sqrt(eps_r * mu_r)`. |
| `eta` | `ComplexF64` | Wave impedance in the medium, `eta = eta0 * sqrt(mu_r / eps_r)`. |

Construct with `dielectric_medium_3d` rather than by calling the constructor directly, so that `k` and `eta` are computed consistently.

---

### `dielectric_medium_3d(k0, eps_r=1.0 + 0im, mu_r=1.0 + 0im; eta0=376.730313668)`

Build a `DielectricMedium3D` from the free-space wavenumber and relative material parameters. The medium wavenumber and impedance are derived as `k = k0 * sqrt(eps_r * mu_r)` and `eta = eta0 * sqrt(mu_r / eps_r)`.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `k0` | `Real` | -- | Free-space wavenumber (rad/m). Must be positive. |
| `eps_r` | Real or Complex | `1.0 + 0im` | Relative permittivity. Must be finite and nonzero. |
| `mu_r` | Real or Complex | `1.0 + 0im` | Relative permeability. Must be finite and nonzero. |
| `eta0` | `Real` | `376.730313668` | Free-space impedance (Ohm). Must be positive. |

**Returns:** `DielectricMedium3D` with computed `k` and `eta`.

**Example:**

```julia
k0 = 1.0
ext = dielectric_medium_3d(k0)                 # vacuum (eps_r = mu_r = 1)
int = dielectric_medium_3d(k0, 2.5 + 0im)      # dielectric, eps_r = 2.5
```

---

## Magnetic-Field (K) Operator

### `assemble_magnetic_field_operator_3d(mesh, rwg, k; quad_order=3, singular_quad_order=7, mesh_precheck=true, area_tol_rel=1e-12, max_output_bytes=Sys.free_memory(), max_cache_bytes=Sys.free_memory(), max_near_pairs=20_000_000)`

Assemble the dense magnetic-field principal-value operator

```
K[m,n] = <f_m, PV integral{ grad(G(r,r')) x f_n(r') dS' }>
```

where `G` is the homogeneous-medium Green function at wavenumber `k`. This is the off-diagonal surface-current coupling block used in the PMCHWT system. The Müller system tests the same integrals with `f_m x nhat`. Triangles that touch or lie closer than their own size take the part of the source integral that is not smooth in closed form, and a rule graded towards the common edge or vertex integrates it over the test triangle. `singular_quad_order` integrates the smooth rest over both triangles. All other pairs use the product rule `quad_order`. The matrix is exactly symmetric.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mesh` | `TriMesh` | -- | Closed triangle mesh. |
| `rwg` | `RWGData` | -- | RWG basis data (must be non-periodic, built from `mesh`). |
| `k` | Real or Complex | -- | Wavenumber in the medium (rad/m). |
| `quad_order` | `Int` | `3` | Quadrature order for separated triangle pairs. |
| `singular_quad_order` | `Int` | `7` | Order of the rule on both triangles for the smooth part of the kernel of touching and close pairs. |
| `mesh_precheck` | `Bool` | `true` | If `true`, assert mesh quality with `allow_boundary=false, require_closed=true`. |
| `area_tol_rel` | `Float64` | `1e-12` | Relative tolerance for degenerate-triangle detection in the precheck. |
| `max_output_bytes` | `Integer` | `Sys.free_memory()` | Raw-payload ceiling for the dense `N x N` result, checked before mesh and quadrature work. |
| `max_cache_bytes` | `Integer` | `Sys.free_memory()` | Estimated peak ceiling for quadrature and near-pair cache construction. |
| `max_near_pairs` | `Integer` | `20_000_000` | Maximum vertex-derived triangle-pair records before deduplication. |

**Returns:** `Matrix{ComplexF64}` `K` of size `N x N`, where `N = rwg.nedges`.

**Example:**

```julia
rwg = build_rwg(mesh; allow_boundary=false, require_closed=true)
K = assemble_magnetic_field_operator_3d(mesh, rwg, k0)
```

---

### `matrixfree_magnetic_field_operator_3d(mesh, rwg, k; quad_order=3, singular_quad_order=7, mesh_precheck=true, area_tol_rel=1e-12, max_cache_bytes=Sys.free_memory(), max_near_pairs=20_000_000)`

Build a matrix-free version of the magnetic-field `K` operator. Parameters are identical to `assemble_magnetic_field_operator_3d`; no dense `N x N` matrix is allocated. Instead, the returned `MatrixFreeMagneticFieldOperator3D` keeps the geometry and the quadrature points of the triangles and computes entries on demand.

**Returns:** `MatrixFreeMagneticFieldOperator3D`.

**Example:**

```julia
K_mf = matrixfree_magnetic_field_operator_3d(mesh, rwg, k0)
y = K_mf * x                # matrix-vector product, length-N x and y
```

---

### `struct MatrixFreeMagneticFieldOperator3D`

Matrix-free wrapper for the magnetic-field `K` operator. It is an `AbstractMatrix{ComplexF64}` of size `(N, N)` and supports `size`, `eltype`, `getindex` (single entry via `A[i,j]`), `mul!`, and `*`.

```julia
struct MatrixFreeMagneticFieldOperator3D{TRWG<:RWGData} <: AbstractMatrix{ComplexF64}
    mesh::TriMesh
    rwg::TRWG
    k::ComplexF64
    wq::Vector{Float64}
    pts::Vector{Vector{Vec3}}
    areas::Vector{Float64}
    wq_hi::Vector{Float64}
    pts_hi::Vector{Vector{Vec3}}
    areas_hi::Vector{Float64}
    near_pairs::TriangleAdjacency
    cache::MFIEApplyCache
end
```

**Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `mesh` | `TriMesh` | The closed mesh. |
| `rwg` | `RWGData` | RWG basis data. |
| `k` | `ComplexF64` | Wavenumber in the medium. |
| `wq` | `Vector{Float64}` | Quadrature weights for the far (coarse) rule. |
| `pts` | `Vector{Vector{Vec3}}` | Coarse-rule quadrature points per triangle. |
| `areas` | `Vector{Float64}` | Triangle areas (m^2). |
| `wq_hi` | `Vector{Float64}` | Quadrature weights for the smooth part of the kernel on touching and close pairs. |
| `pts_hi` | `Vector{Vector{Vec3}}` | High-order quadrature points per triangle. |
| `areas_hi` | `Vector{Float64}` | The same array as `areas`. |
| `near_pairs` | `TriangleAdjacency` | Compact-row Boolean matrix; `near_pairs[ti, tj] = true` if distinct triangles `ti`, `tj` share at least one vertex. Storage is `O(Nt + Nnear)` rather than `O(Nt^2)`. |
| `cache` | `MFIEApplyCache` | Internal geometry shared with the MFIE. It owns the arrays above. |

Construct with `matrixfree_magnetic_field_operator_3d`.

---

## RHS Assembly

### `assemble_dielectric_sie_rhs_3d(mesh, rwg, excitation, exterior; quad_order=3, formulation=:pmchwt, interior=nothing)`

Assemble the stacked right-hand side `[v_E; v_H]` for a plane-wave incident field in the **exterior** medium. The incident field lives only in the exterior region, so `v_E` tests the incident electric field and `v_H` tests the incident magnetic field `H_inc = (k_hat x E_inc) / eta_ext`.

Because `PlaneWaveExcitation.k_vec` is real, the exterior wavenumber must have
a positive real part and an imaginary part no larger than `1e-10` of that real
part. Use a field model that supports spatial attenuation for a genuinely
lossy exterior medium.

For `formulation=:pmchwt` the RHS is `[v_E; v_H]` with `v_E[n] = -<f_n, E_inc>` and `v_H[n] = -<f_n, H_inc>`. For `formulation=:muller` the test functions are `f_n x nhat`, and the exterior row weights give `[c_ze_ext * v_E; c_zh_ext * v_H]`; this requires the `interior` medium so the Müller weights can be computed.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mesh` | `TriMesh` | -- | Closed triangle mesh. |
| `rwg` | `RWGData` | -- | RWG basis data. |
| `excitation` | `PlaneWaveExcitation` | -- | Incident plane wave (see [excitation.md](excitation.md)). |
| `exterior` | `DielectricMedium3D` | -- | The exterior (background) medium. |
| `quad_order` | `Int` | `3` | Quadrature order for the testing integrals. |
| `formulation` | `Symbol` | `:pmchwt` | `:pmchwt` or `:muller`. |
| `interior` | `Nothing` or `DielectricMedium3D` | `nothing` | Interior medium. Required when `formulation=:muller`. |

**Returns:** `Vector{ComplexF64}` of length `2N`.

**Example:**

```julia
ext = dielectric_medium_3d(k0)
int = dielectric_medium_3d(k0, 2.5 + 0im)
pw  = make_plane_wave(Vec3(0.0, 0.0, k0), 1.0, Vec3(1.0, 0.0, 0.0))
rhs = assemble_dielectric_sie_rhs_3d(mesh, rwg, pw, ext)               # PMCHWT
rhs_mu = assemble_dielectric_sie_rhs_3d(mesh, rwg, pw, ext;
                                        formulation=:muller, interior=int)
```

---

## Dense System Assembly

### `assemble_dielectric_sie_3d(mesh, rwg, k0, epsr_in=1.0 + 0im; mur_in=1.0 + 0im, epsr_ext=1.0 + 0im, mur_ext=1.0 + 0im, formulation=:pmchwt, quad_order=3, singular_quad_order=7, eta0=376.730313668, mesh_precheck=true, area_tol_rel=1e-12, max_work_bytes=Sys.free_memory(), max_cache_bytes=Sys.free_memory(), max_adjacency_pairs=20_000_000, max_near_pairs=20_000_000)`

Assemble the dense `2N x 2N` dielectric SIE matrix for an isotropic homogeneous body. Unknowns are stacked RWG coefficients `[J; M]` (electric current `J`, then magnetic current `M`). The block structure is

```
A = [ A11  A12 ;
      A21  A22 ]
```

where `A11`/`A22` are the (row-weighted) EFIE `T` blocks for the electric/magnetic rows and `A12`/`A21` carry the magnetic-field `K` operator (with sign `-` on the E-row, `+` on the H-row). For `:muller`, all blocks are differences of the two regions weighted with `eps` (E-row) and `mu` (H-row) and tested with `f_m x nhat`. Their off-diagonal blocks include the `nhat x` Gram identity residue that the principal-value `K` operator omits; this term cancels identically in PMCHWT.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mesh` | `TriMesh` | -- | Closed triangle mesh. |
| `rwg` | `RWGData` | -- | RWG basis data (non-periodic, closed). |
| `k0` | `Real` | -- | Free-space wavenumber (rad/m). |
| `epsr_in` | Real or Complex | `1.0 + 0im` | Interior relative permittivity. |
| `mur_in` | Real or Complex | `1.0 + 0im` | Interior relative permeability. |
| `epsr_ext` | Real or Complex | `1.0 + 0im` | Exterior relative permittivity. |
| `mur_ext` | Real or Complex | `1.0 + 0im` | Exterior relative permeability. |
| `formulation` | `Symbol` | `:pmchwt` | `:pmchwt` or `:muller`. |
| `quad_order` | `Int` | `3` | Quadrature order for separated panel pairs. |
| `singular_quad_order` | `Int` | `7` | Rule on both triangles for the smooth part of `grad(G)` of touching and close pairs. |
| `eta0` | `Real` | `376.730313668` | Free-space impedance (Ohm). |
| `mesh_precheck` | `Bool` | `true` | Assert closed-surface mesh quality before assembly. |
| `area_tol_rel` | `Float64` | `1e-12` | Relative degenerate-triangle tolerance. |
| `max_work_bytes` | `Integer` | `Sys.free_memory()` | Raw-payload ceiling for the returned `2N x 2N` matrix and one regional `N x N` matrix at a time (`5 N^2` complex numbers), checked before assembly. |
| `max_cache_bytes` | `Integer` | `Sys.free_memory()` | Estimated per-cache peak ceiling for regional EFIE and magnetic-field quadrature caches. |
| `max_adjacency_pairs` | `Integer` | `20_000_000` | Maximum edge-derived EFIE triangle-pair records. |
| `max_near_pairs` | `Integer` | `20_000_000` | Maximum vertex-derived magnetic-field triangle-pair records. |

**Returns:** `Matrix{ComplexF64}` `A` of size `(2N, 2N)`.

**Example:**

```julia
A = assemble_dielectric_sie_3d(mesh, rwg, k0, 2.5 + 0im; mur_in=1.6 + 0im)
```

---

### `assemble_pmchwt_3d(mesh, rwg, k0, epsr_in=1.0 + 0im; kwargs...)`

Assemble the dense first-kind **PMCHWT** system. Equivalent to `assemble_dielectric_sie_3d(mesh, rwg, k0, epsr_in; formulation=:pmchwt, kwargs...)`. All keyword arguments of `assemble_dielectric_sie_3d` (except `formulation`) are forwarded.

PMCHWT uses unit row weights, so its diagonal `T` blocks combine the exterior and interior EFIE blocks with equal weight and the `nhat x` Gram identity term cancels.

**Returns:** `Matrix{ComplexF64}` `A` of size `(2N, 2N)`.

**Example:**

```julia
rwg_closed = build_rwg(mesh_closed; allow_boundary=false, require_closed=true)
A = assemble_pmchwt_3d(mesh_closed, rwg_closed, k, 2.5 + 0im)
```

---

### `assemble_muller_3d(mesh, rwg, k0, epsr_in=1.0 + 0im; kwargs...)`

Assemble the dense second-kind **Müller** system. Equivalent to `assemble_dielectric_sie_3d(mesh, rwg, k0, epsr_in; formulation=:muller, kwargs...)`. All keyword arguments of `assemble_dielectric_sie_3d` (except `formulation`) are forwarded.

The Müller formulation subtracts the equations of the two regions with the
weights `eps/(eps_ext + eps_in)` and `mu/(mu_ext + mu_in)`, so that their
strongest singularities cancel. It tests them with `f_m x nhat`, and the Gram
matrix `<f_m, f_n>` remains as the identity of a second-kind system. The normal
points from the interior into the exterior medium, whatever the winding of the
triangles. A closed surface inside another one is taken as a cavity that the
exterior medium fills. The condition number of the matrix stays small on fine
meshes and at low frequency. The solution needs a finer mesh than that of PMCHWT
for the same accuracy; assess both under refinement. Lengths, wavenumbers and
material constants of extreme size throw an `ArgumentError`; PMCHWT accepts them.

**Returns:** `Matrix{ComplexF64}` `A` of size `(2N, 2N)`.

**Example:**

```julia
A_mu = assemble_muller_3d(mesh, rwg, k0, 2.5 + 0im; mur_in=1.6 + 0im)
```

---

## Matrix-Free System Operator

### `matrixfree_dielectric_sie_operator_3d(mesh, rwg, k0, epsr_in=1.0 + 0im; mur_in=1.0 + 0im, epsr_ext=1.0 + 0im, mur_ext=1.0 + 0im, formulation=:pmchwt, quad_order=3, singular_quad_order=7, eta0=376.730313668, mesh_precheck=true, area_tol_rel=1e-12, max_gram_storage_bytes=Sys.free_memory(), max_cache_bytes=Sys.free_memory(), max_adjacency_pairs=20_000_000, max_near_pairs=20_000_000)`

Build a matrix-free `2N x 2N` dielectric SIE operator without forming any dense block. The returned `MatrixFreeDielectricSIE3D` wraps matrix-free EFIE operators (`Ze`/`Zh` for exterior/interior) and matrix-free magnetic-field operators (`K`), applies the formulation-specific row weights and test functions, and (for Müller) precomputes a compact local Gram matrix. The four EFIE blocks share one geometry cache, and the two magnetic-field blocks share another. The integrals over close triangle pairs are evaluated once and kept, about 2 kB per edge on a smooth surface. `max_cache_bytes` is an aggregate estimated ceiling for the two geometry caches, these integrals and the reusable work arrays. `max_gram_storage_bytes` independently bounds the optional Müller Gram triplets. Other parameters match `assemble_dielectric_sie_3d`.

**Returns:** `MatrixFreeDielectricSIE3D`.

**Example:**

```julia
A = matrixfree_dielectric_sie_operator_3d(mesh, rwg, k0, 2.5 + 0im;
                                          mur_in=1.6 + 0im, formulation=:pmchwt)
x, stats = Krylov.gmres(A, rhs)
```

---

### `struct MatrixFreeDielectricSIE3D`

Matrix-free `2N x 2N` dielectric SIE operator. It is a `mutable struct <: AbstractMatrix{ComplexF64}` and supports `size`, `eltype`, `getindex` (single entry via `A[row,col]`), `mul!` (including the 5-argument `mul!(y, A, x, alpha, beta)` form), and `*`. It carries preallocated work buffers protected by a lock, so it can be reused across matvecs and shared safely across threads.

```julia
mutable struct MatrixFreeDielectricSIE3D{TZe,TZh,TK,TG} <: AbstractMatrix{ComplexF64}
    formulation::Symbol
    exterior::DielectricMedium3D
    interior::DielectricMedium3D
    Ze_ext::TZe
    Ze_int::TZe
    Zh_ext::TZh
    Zh_int::TZh
    K_ext::TK
    K_int::TK
    c_ze_ext::ComplexF64
    c_ze_int::ComplexF64
    c_zh_ext::ComplexF64
    c_zh_int::ComplexF64
    Gram::TG
    c_g_e::ComplexF64
    c_g_h::ComplexF64
    work_J::Vector{ComplexF64}
    work_M::Vector{ComplexF64}
    tmp1::Vector{ComplexF64}
    tmp2::Vector{ComplexF64}
    tmp3::Vector{ComplexF64}
    tmp4::Vector{ComplexF64}
    row_sizes::Vector{Float64}
    product::Union{Nothing,_DielectricSIEProduct3D}
    work_lock::ReentrantLock
end
```

**Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `formulation` | `Symbol` | `:pmchwt` or `:muller`. |
| `exterior` | `DielectricMedium3D` | Exterior medium. |
| `interior` | `DielectricMedium3D` | Interior medium. |
| `Ze_ext`, `Ze_int` | `MatrixFreeEFIEOperator` | Electric-row EFIE `T` operators (exterior/interior), tested with `f_m`. Müller takes only their constants and quadrature. |
| `Zh_ext`, `Zh_int` | `MatrixFreeEFIEOperator` | The same for the magnetic row. |
| `K_ext`, `K_int` | `MatrixFreeMagneticFieldOperator3D` | Magnetic-field `K` operators (exterior/interior), tested with `f_m`. |
| `c_ze_ext`, `c_ze_int` | `ComplexF64` | Electric-row exterior/interior block weights. |
| `c_zh_ext`, `c_zh_int` | `ComplexF64` | Magnetic-row exterior/interior block weights. |
| `Gram` | `AbstractMatrix{ComplexF64}` | Compact `LocalMassMatrix` with the entries `<f_m x nhat, nhat x f_n> = -<f_m, f_n>` for Müller; empty `0 x 0` dense matrix for PMCHWT. |
| `c_g_e` | `ComplexF64` | E-row off-diagonal Gram coefficient `-(c_ze_ext - c_ze_int) * 0.5`: `-0.5` for Müller, `0` for PMCHWT. |
| `c_g_h` | `ComplexF64` | H-row off-diagonal Gram coefficient `(c_zh_ext - c_zh_int) * 0.5`: `0.5` for Müller, `0` for PMCHWT. |
| `work_J`, `work_M` | `Vector{ComplexF64}` | Length-`N` input buffers for the `J`/`M` sub-blocks. |
| `tmp1`-`tmp4` | `Vector{ComplexF64}` | Length-`N` scratch buffers for the matvec. |
| `row_sizes` | `Vector{Float64}` | Length-`N` workspace of the `K` products. |
| `product` | `Union{Nothing,_DielectricSIEProduct3D}` | Integrals over close triangle pairs and workspaces of the matvec. `nothing` for material constants or lengths of extreme size, where each matvec of PMCHWT evaluates and guards all entries and is far slower. Müller always has it. |
| `work_lock` | `ReentrantLock` | Serializes access to the reusable work buffers for thread-safe shared use. |

Construct with `matrixfree_dielectric_sie_operator_3d`. For PMCHWT the weights are all `1` and the Gram term is skipped; for Müller they are those of `assemble_muller_3d` and the Gram term is active.

---

## Solve

### `solve_dielectric_sie_3d(mesh, rwg, k0, epsr_in, rhs; mur_in=1.0 + 0im, epsr_ext=1.0 + 0im, mur_ext=1.0 + 0im, formulation=:pmchwt, solver=:direct, quad_order=3, singular_quad_order=7, eta0=376.730313668, mesh_precheck=true, area_tol_rel=1e-12, tol=1e-8, maxiter=200, memory=100, verbose=false, check_gmres_convergence=true, max_work_bytes=Sys.free_memory(), max_gram_storage_bytes=Sys.free_memory(), max_cache_bytes=Sys.free_memory(), max_adjacency_pairs=20_000_000, max_near_pairs=20_000_000)`

Solve a closed-surface PMCHWT/Müller dielectric SIE system and return the split surface currents plus solver metadata. The `rhs` argument may be either a length-`2N` vector or a `PlaneWaveExcitation`; in the latter case the RHS is assembled internally via `assemble_dielectric_sie_rhs_3d` for the given formulation (with the exterior/interior media built from the supplied parameters).

With `solver=:direct` the dense `2N x 2N` matrix is assembled and LU-factorized. With `solver=:gmres` the matrix-free operator is used and the system is solved with `Krylov.gmres` (no dense matrix is formed).

The two currents and the two halves of the system differ by the wave impedance. GMRES therefore works with `M` and the magnetic rows in units of the geometric mean of the two wave impedances. `tol` and the residuals in `stats` belong to this balanced system, so `tol` limits the error of both currents. With PMCHWT the number of iterations grows when the mesh is refined. For a sphere with `k0*a = 1` and a relative permittivity of 4, the default call needs 54 iterations with 120 edges and 104 with 480 edges. With `formulation=:muller` it needs 16 and 17, but the far field errs by 1.9 % and 0.5 % instead of 0.15 % and 0.03 %. PMCHWT needs more iterations for thin bodies. For a plate with 288 edges whose thickness is a tenth of its side, the default limits are too low. Raise `maxiter` and `memory` there, or use `formulation=:muller`.

A `rhs` vector belongs to one formulation, because the two use different test functions and weights. `assemble_dielectric_sie_rhs_3d` shows the rules of both.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mesh` | `TriMesh` | -- | Closed triangle mesh. |
| `rwg` | `RWGData` | -- | RWG basis data (non-periodic, closed). |
| `k0` | `Real` | -- | Free-space wavenumber (rad/m). |
| `epsr_in` | Real or Complex | -- | Interior relative permittivity. |
| `rhs` | `AbstractVector{<:Number}` or `PlaneWaveExcitation` | -- | Length-`2N` RHS vector, or a plane-wave excitation. |
| `mur_in` | Real or Complex | `1.0 + 0im` | Interior relative permeability. |
| `epsr_ext` | Real or Complex | `1.0 + 0im` | Exterior relative permittivity. |
| `mur_ext` | Real or Complex | `1.0 + 0im` | Exterior relative permeability. |
| `formulation` | `Symbol` | `:pmchwt` | `:pmchwt` or `:muller`. |
| `solver` | `Symbol` | `:direct` | `:direct` (dense LU) or `:gmres` (matrix-free Krylov). |
| `quad_order` | `Int` | `3` | Quadrature order for separated panel pairs. |
| `singular_quad_order` | `Int` | `7` | Rule on both triangles for the smooth part of `grad(G)` of touching and close pairs. |
| `eta0` | `Real` | `376.730313668` | Free-space impedance (Ohm). |
| `mesh_precheck` | `Bool` | `true` | Assert closed-surface mesh quality before assembly. |
| `area_tol_rel` | `Float64` | `1e-12` | Relative degenerate-triangle tolerance. |
| `tol` | `Float64` | `1e-8` | GMRES relative tolerance (`rtol`); used only for `solver=:gmres`. |
| `maxiter` | `Int` | `200` | GMRES maximum iterations (`itmax`); used only for `solver=:gmres`. |
| `memory` | `Int` | `100` | GMRES restart memory; used only for `solver=:gmres`. |
| `verbose` | `Bool` | `false` | If `true`, print GMRES progress; used only for `solver=:gmres`. |
| `check_gmres_convergence` | `Bool` | `true` | Reject Krylov failure, non-finite currents, or an excessive unpreconditioned true residual instead of returning partial surface currents. |
| `max_work_bytes` | `Integer` | `Sys.free_memory()` | Raw-payload ceiling for the matrix and its LU factors with `solver=:direct` (`8 N^2` complex numbers); ignored by `:gmres`. |
| `max_gram_storage_bytes` | `Integer` | `Sys.free_memory()` | Compact Müller Gram triplet-payload ceiling for `solver=:gmres`; PMCHWT does not construct it. |
| `max_cache_bytes` | `Integer` | `Sys.free_memory()` | Estimated per-transient-cache ceiling for `:direct`; aggregate shared-cache and work-vector ceiling for `:gmres`. |
| `max_adjacency_pairs` | `Integer` | `20_000_000` | Maximum edge-derived EFIE triangle-pair records. |
| `max_near_pairs` | `Integer` | `20_000_000` | Maximum vertex-derived magnetic-field triangle-pair records. |

**Returns:** `DielectricSIEResult3D` with the solved currents `J`, `M` and solver metadata.

**Example:**

```julia
rwg_closed = build_rwg(mesh_closed; allow_boundary=false, require_closed=true)

# Solve from a precomputed RHS vector (length 2N) with GMRES
res_sie = solve_dielectric_sie_3d(mesh_closed, rwg_closed, k, 2.5 + 0im, rhs;
                                  solver=:gmres)

# Or solve directly from a plane-wave excitation
pw  = make_plane_wave(Vec3(0.0, 0.0, k), 1.0, Vec3(1.0, 0.0, 0.0))
res = solve_dielectric_sie_3d(mesh_closed, rwg_closed, k, 2.5 + 0im, pw;
                              mur_in=1.6 + 0im, formulation=:muller)
J, M = res.J, res.M
```

---

### `struct DielectricSIEResult3D`

Output of `solve_dielectric_sie_3d`. Bundles the split surface currents with the system operator, RHS, solver choice, and per-solver metadata.

```julia
struct DielectricSIEResult3D{TA<:AbstractMatrix{ComplexF64},TLU,TStats}
    J::Vector{ComplexF64}
    M::Vector{ComplexF64}
    A::TA
    rhs::Vector{ComplexF64}
    A_LU::TLU
    solver::Symbol
    stats::TStats
    formulation::Symbol
    exterior::DielectricMedium3D
    interior::DielectricMedium3D
end
```

**Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `J` | `Vector{ComplexF64}` | Electric surface-current RWG coefficients (length `N`). |
| `M` | `Vector{ComplexF64}` | Magnetic surface-current RWG coefficients (length `N`). |
| `A` | `AbstractMatrix{ComplexF64}` | The system operator: a dense `Matrix{ComplexF64}` for `solver=:direct`, or a `MatrixFreeDielectricSIE3D` for `solver=:gmres`. |
| `rhs` | `Vector{ComplexF64}` | The right-hand side used (length `2N`). |
| `A_LU` | Dense factorization or `Nothing` | Verified reusable factorization of `A` for `solver=:direct`; `nothing` for `solver=:gmres`. |
| `solver` | `Symbol` | `:direct` or `:gmres`. |
| `stats` | Krylov stats or `Nothing` | `Krylov.gmres` statistics for `solver=:gmres`; `nothing` for `solver=:direct`. |
| `formulation` | `Symbol` | `:pmchwt` or `:muller`. |
| `exterior` | `DielectricMedium3D` | Exterior medium used in the solve. |
| `interior` | `DielectricMedium3D` | Interior medium used in the solve. |

The stacked solution is `vcat(res.J, res.M)`, which satisfies `res.A * vcat(res.J, res.M) ~ res.rhs`.

---

## Fields and Power

The solved currents `J = n̂ × H` and `M = -n̂ × E` give all fields. The result
does not store the mesh, so pass the `mesh` and `rwg` used in the solve.

| Function | Result |
|----------|--------|
| `farfield_dielectric_sie_3d(mesh, rwg, res, grid)` | Scattered far field, a `3 x NΩ` matrix in the convention of `compute_farfield`. `bistatic_rcs`, `backscatter_rcs`, and `radiated_power` accept it. |
| `scattered_fields_dielectric_sie_3d(mesh, rwg, res, points)` | Scattered `(E, H)` outside the body. |
| `interior_fields_dielectric_sie_3d(mesh, rwg, res, points)` | Total `(E, H)` inside the body. |
| `absorbed_power_dielectric_sie_3d(mesh, rwg, res)` | Time-average power that enters the body. |

`points` is one `Vec3`, a vector of `Vec3`, or a real `3 x Nobs` matrix. The
keywords are those of [`compute_nearfield`](farfield-rcs.md).

```julia
grid = make_sph_grid(36, 72)
far  = farfield_dielectric_sie_3d(mesh_closed, rwg_closed, res, grid)
rcs  = bistatic_rcs(far)                       # m² for a 1 V/m incident wave
P_sca = radiated_power(far, grid)
P_abs = absorbed_power_dielectric_sie_3d(mesh_closed, rwg_closed, res)
E_in, H_in = interior_fields_dielectric_sie_3d(
    mesh_closed, rwg_closed, res, Vec3(0.0, 0.0, 0.0))
```

Near a body much smaller than the wavelength, the scattered magnetic field of a
dielectric body is a small remainder of large currents. For a sphere with 120 edges
and a relative permittivity of 4, PMCHWT gives it with an error of 1 % at
`k0*a = 0.01` and of 24 % at `0.001`. Far fields and scattered electric fields keep
their accuracy. For a magnetic body the two fields exchange their roles. With
`formulation=:muller` this error is much larger
([table](../formulations/04-dielectric-sie.md)).

Two checks need no reference solution. Extinction from the forward far field
equals `P_sca + P_abs`, and the scattered fields evaluated inside the body
equal minus the incident field. The testset `Fields of electric and magnetic
surface currents` applies both to lossless and lossy spheres and compares the
far field with the Mie series.

---

## Code Mapping

| File | Contents |
|------|----------|
| `src/mom3d/SurfaceIE3D.jl` | `DielectricMedium3D`, `DielectricSIEResult3D`, `dielectric_medium_3d`, `assemble_magnetic_field_operator_3d`, `MatrixFreeMagneticFieldOperator3D`, `matrixfree_magnetic_field_operator_3d`, `assemble_dielectric_sie_rhs_3d`, `assemble_dielectric_sie_3d`, `assemble_pmchwt_3d`, `assemble_muller_3d`, `matrixfree_dielectric_sie_operator_3d`, `MatrixFreeDielectricSIE3D`, `solve_dielectric_sie_3d` |

See also [assembly-solve.md](assembly-solve.md) (EFIE `T` blocks and matrix-free EFIE operators), [excitation.md](excitation.md) (`PlaneWaveExcitation`, `make_plane_wave`), [rwg.md](rwg.md) (closed-surface RWG construction), and [types.md](types.md) (`TriMesh`, `RWGData`, `Vec3`).
