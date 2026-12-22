# API: Periodic Methods

Byte-budget defaults on this page query the process's OS-reported available memory at each call, clamped only to Julia's `Int` capacity. An explicit byte budget keeps the original operation-owned raw-array accounting and rejection checks. The default is a snapshot, not a reservation or a bound on total process memory; if the OS reports zero, provide an explicit budget.

## Purpose

Reference for 2D-periodic scattering APIs:

- Ewald-accelerated periodic Green's correction.
- Periodic EFIE assembly.
- Floquet-mode post-processing for periodic unit cells.

These APIs are intended for unit-cell metasurface analyses with Bloch-periodic phase shift.

---

## `PeriodicLattice`

Lattice/incident-wave parameters used by periodic Green's and periodic EFIE.

```julia
struct PeriodicLattice
    dx::Float64
    dy::Float64
    kx_bloch::Float64
    ky_bloch::Float64
    k::Float64
    E::Float64
    N_spatial::Int
    N_spectral::Int
end
```

### Constructor

```julia
PeriodicLattice(dx, dy, theta_inc, phi_inc, k; N_spatial=4, N_spectral=4)
```

Inputs:

- `dx`, `dy`: finite, positive unit-cell periods (meters).
- `theta_inc`, `phi_inc`: finite incident angles (radians).
- `k`: finite, positive free-space wavenumber.
- `N_spatial`, `N_spectral`: minimum truncation orders for Ewald sums, each in
  `0:499` (at most one million two-dimensional lattice terms).

Constructor behavior:
- Computes Bloch transverse wavenumbers `kx_bloch`, `ky_bloch`.
- Auto-selects Ewald splitting `E` for numerical stability.
- Enlarges `N_spectral` when needed, so that it includes all propagating Floquet
  modes and the evanescent ones that matter.
- Enlarges `N_spatial` for elongated cells, whose images lie close together along the
  short period.
- Rejects invalid physical parameters before evaluating Ewald formulas. The full
  eight-field constructor enforces the same finite/positive/truncation invariants.

---

## Periodic Green's Correction

### `greens_periodic_correction(r, rp, k, lattice)`

Compute periodic correction:

```
DeltaG(r,rp) = G_per(r,rp) - G_0(r,rp)
```

using Helmholtz-Ewald decomposition (self-correction + spatial images + spectral sum).

Supported scope:
- Supports both coplanar point pairs and finite vertical separation `z-z'`; the
  grounded-EFIE image block uses the latter path.
- For periodic EFIE/Floquet postprocessing with boundary-touching conductors, use
  `build_rwg_periodic(mesh, lattice; ...)`; non-Bloch RWG input is rejected.
- `_validated_lattice_wavenumber` requires `k` to match `lattice.k`. A lattice
  stores Bloch phases, Ewald splitting, and spectral truncation derived from
  its construction wavenumber, so reusing it at another frequency is invalid.
- All point coordinates must be finite.
- If a Floquet order travels along the array (`|kz| < 1e-6 k`), the Green function
  is infinite. The function then returns the sum of all other terms. The matrix
  assembly treats such orders separately, because the current stays finite.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `r` | `SVector{3}` | Observation point. |
| `rp` | `SVector{3}` | Source point. |
| `k` | Real | Positive wavenumber (rad/m); must match `lattice.k`. |
| `lattice` | `PeriodicLattice` | Periodic lattice setup. |

**Returns:** `ComplexF64` correction value.

---

## Periodic EFIE Assembly

### `assemble_Z_efie_periodic(mesh, rwg, k, lattice; quad_order=3, eta0=376.730313668, max_work_bytes=Sys.free_memory(), max_cache_bytes=Sys.free_memory(), max_adjacency_pairs=20_000_000, max_green_terms=20_000_000_000)`

Assemble periodic EFIE matrix:

```
Z_per = Z_free + Z_corr
```

where:
- `Z_free`: free-space EFIE from `assemble_Z_efie`.
- `Z_corr`: periodic image correction using `greens_periodic_correction`.

`DeltaG` has no singularity inside the cell, so `Z_corr` uses product quadrature for almost all triangle pairs. Metal that reaches the cell edge touches its own periodic images there. For those pairs the image term is integrated with the same rules as neighboring triangles in one mesh. Moving a pattern across the cell edge therefore leaves the result unchanged.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mesh` | `TriMesh` | -- | Geometry mesh. |
| `rwg` | `RWGData` | -- | RWG basis data. |
| `k` | Real | -- | Positive wavenumber (rad/m); must match `lattice.k`. |
| `lattice` | `PeriodicLattice` | -- | Unit-cell periodic setup. |
| `quad_order` | `Int` | `3` | Triangle quadrature order. |
| `eta0` | `Float64` | `376.730313668` | Free-space impedance. |
| `max_work_bytes` | `Integer` | `Sys.free_memory()` | Maximum combined raw payload of the free-space matrix, correction matrix, and returned sum, checked before assembly. |
| `max_cache_bytes` | `Integer` | `Sys.free_memory()` | Estimated peak ceiling for boundary-edge validation, EFIE quadrature/adjacency data, the lists of images and Floquet orders with their transforms, periodic quadrature data, row locks, and per-task scratch. The dense matrices are governed separately by `max_work_bytes`. |
| `max_adjacency_pairs` | `Integer` | `20_000_000` | Maximum edge-derived triangle-pair records while constructing the free-space EFIE cache. |
| `max_green_terms` | `Integer` | `20_000_000_000` | Maximum work of the Ewald sums. One term is one periodic image for one pair of quadrature points, or one Floquet order at one quadrature point. |

The assembly uses the structure of the two Ewald sums. The spatial part depends on
the distance to an image alone and is read from a table that is exact to rounding.
The Floquet part is added as a product of small matrices. Images and orders that are
too weak to change a result are left out. The
[methods page](../methods/07-periodic-efie-and-floquet-metrics.md) explains both parts.

**Returns:** Dense periodic matrix `Matrix{ComplexF64}`.

---

## Floquet Post-Processing Types

### `FloquetMode`

One diffraction order `(m,n)` in Floquet decomposition.

```julia
struct FloquetMode
    m::Int
    n::Int
    kx::Float64
    ky::Float64
    kz::ComplexF64
    propagating::Bool
    theta_r::Float64
    phi_r::Float64
end
```

Fields:
- `propagating == true`: `kz` is real and the mode carries power.
- `propagating == false`: evanescent mode (`kz` imaginary), `theta_r` and `phi_r` are `NaN`.

---

## Floquet Metrics

### `floquet_modes(k, lattice; N_orders=3)`

Enumerate modes `(m,n)` for `m,n in [-N_orders, N_orders]` and classify each as propagating or evanescent. A mode that travels along the array (`|kz| < 1e-6 k`) counts as evanescent.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `k` | `Real` | -- | Positive free-space wavenumber; must match `lattice.k`. |
| `lattice` | `PeriodicLattice` | -- | Periodic lattice and Bloch setup. |
| `N_orders` | `Int` | `3` | Truncation order in each lattice direction (`0:499`; at most one million modes). |

**Returns:** `Vector{FloquetMode}`.

---

### `reflection_coefficients(mesh, rwg, I_coeffs, k, lattice; quad_order=3, N_orders=3, E0=1.0, pol=SVector(1.0, 0.0, 0.0), eta0=376.730313668, max_work_bytes=536_870_912, max_fourier_terms=200_000_000, max_exact_fourier_terms=2_000_000)`

Compute the co-polar reflection coefficient of each propagating Floquet mode from the Fourier coefficient of the current in the unit cell.

`pol` is the polarization `p` of the incident wave, for example the one given to `make_plane_wave`. Only its part across the direction of incidence counts, and a vector along this direction raises an error. The co-polar vector of the incident order is the mirror image `(px, py, -pz)`. A perfectly conducting sheet therefore has `R_00 = -1` at every angle and for both polarizations. For the other orders, the co-polar vector is the part of the mirror image across their direction.

All amplitudes on this page hold at the plane of the metal, whatever its height `z`. Moving the metal along this plane by `(sx, sy)` multiplies the amplitude of order `(m,n)` by `exp(2πi (m sx/dx + n sy/dy))`. The specular amplitude and the power of every order stay the same.

Orders beyond `N_orders` are left out. A warning appears if one of them propagates, because its power is then missing in every power balance. The default covers periods up to four wavelengths at normal incidence and up to two near grazing incidence.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mesh` | `TriMesh` | -- | Unit-cell mesh. |
| `rwg` | `RWGData` | -- | RWG basis data. |
| `I_coeffs` | `Vector{<:Number}` | -- | Solved current coefficients. |
| `k` | `Real` | -- | Wavenumber. |
| `lattice` | `PeriodicLattice` | -- | Periodic setup. |
| `quad_order` | `Int` | `3` | Quadrature order for current integration. |
| `N_orders` | `Int` | `3` | Floquet order truncation. |
| `E0` | `Float64` | `1.0` | Incident field amplitude. |
| `pol` | `SVector{3,Float64}` | `SVector(1.0, 0.0, 0.0)` | Polarization of the incident wave. |
| `eta0` | `Float64` | `376.730313668` | Free-space impedance. |
| `max_work_bytes` | `Integer` | `536_870_912` | Maximum raw payload for modes, outputs, and retained Fourier-integration workspaces. |
| `max_fourier_terms` | `Integer` | `200_000_000` | Maximum ordinary current-integration terms, including current samples and all propagating modes. |
| `max_exact_fourier_terms` | `Integer` | `2_000_000` | Maximum terms of an exact current-integration retry. Beyond it, components that cancel to rounding level keep their double-precision value. |

**Returns:** `(modes, R_coeffs)`:
- `modes::Vector{FloquetMode}`
- `R_coeffs::Vector{ComplexF64}` with the same length/order as `modes` (evanescent-mode entries remain zero)

---

### `reflection_coefficient_vectors(mesh, rwg, I_coeffs, k, lattice; quad_order=3, N_orders=3, E0=1.0, eta0=376.730313668, max_work_bytes=536_870_912, max_fourier_terms=200_000_000, max_exact_fourier_terms=2_000_000)`

Compute the full mode-transverse reflected electric-field amplitude vector for each
propagating Floquet order. Unlike `reflection_coefficients`, which reports one scalar
co-polar projection per order, this vector form retains both orthogonal transverse
polarizations and is therefore the correct quantity for total reflected-power budgets.

Note that this function has no `pol` keyword: it does not project onto an incident
polarization but instead removes only the component parallel to each mode's propagation
direction.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mesh` | `TriMesh` | -- | Unit-cell mesh. |
| `rwg` | `RWGData` | -- | RWG basis data. |
| `I_coeffs` | `Vector{<:Number}` | -- | Solved current coefficients. |
| `k` | `Real` | -- | Wavenumber. |
| `lattice` | `PeriodicLattice` | -- | Periodic setup. |
| `quad_order` | `Int` | `3` | Quadrature order for current integration. |
| `N_orders` | `Int` | `3` | Floquet order truncation. |
| `E0` | `Float64` | `1.0` | Incident field amplitude. |
| `eta0` | `Float64` | `376.730313668` | Free-space impedance. |
| `max_work_bytes` | `Integer` | `536_870_912` | Maximum raw payload for modes, outputs, and retained Fourier-integration workspaces. |
| `max_fourier_terms` | `Integer` | `200_000_000` | Maximum ordinary current-integration terms, including current samples and all propagating modes. |
| `max_exact_fourier_terms` | `Integer` | `2_000_000` | Maximum terms of an exact current-integration retry. Beyond it, components that cancel to rounding level keep their double-precision value. |

**Returns:** `(modes, R_vecs)`:
- `modes::Vector{FloquetMode}`
- `R_vecs::Vector{SVector{3,ComplexF64}}` with the same length/order as `modes`; each entry is a three-component complex vector normalized by `E0` (evanescent-mode entries remain the zero vector).

```julia
modes, R_vecs = reflection_coefficient_vectors(mesh, rwg, I, k, lattice; N_orders=3)
```

---

### `reflected_power_fractions(modes, R_vecs, k; incident_order=(0, 0))`

Return the fraction of the incident power that each Floquet order reflects, from the
vectors of `reflection_coefficient_vectors`. The powers are those through the plane
of the array, so the fraction of order `(m,n)` is `|R_mn|^2 kz_mn / kz_inc`. The
total reflected fraction is `sum(p)`.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `modes` | `Vector{FloquetMode}` | -- | Floquet mode list. |
| `R_vecs` | `Vector{SVector{3,ComplexF64}}` | -- | Vector reflection amplitudes aligned with `modes`. |
| `k` | `Real` | -- | Free-space wavenumber. |
| `incident_order` | `Tuple{Int,Int}` | `(0, 0)` | Which order carries the incident field. |

**Returns:** `Vector{Float64}`, one per mode (evanescent-mode entries are zero).

```julia
modes, R_vecs = reflection_coefficient_vectors(mesh, rwg, I, k, lattice)
p = reflected_power_fractions(modes, R_vecs, k)
total_refl = sum(p)
```

---

### `transmission_coefficients(modes, R_coeffs; incident_order=(0, 0))`

Convert reflection amplitudes to transmitted Floquet amplitudes for the free-standing sheet model used by this module.

Convention:
- Incident order `(m,n) = incident_order`: uses the exact thin-sheet relation `T = 1 + R`
  (no branch selection).
- Other orders: `T = R`.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `modes` | `Vector{FloquetMode}` | -- | Floquet mode list. |
| `R_coeffs` | `Vector{ComplexF64}` | -- | Reflection amplitudes aligned with `modes`. |
| `incident_order` | `Tuple{Int,Int}` | `(0, 0)` | Which order carries the incident field. |

**Returns:** `Vector{ComplexF64}` transmission amplitudes with the same ordering as `modes`.

---

### `transmission_coefficient_vectors(modes, R_vecs, k; pol=SVector(1.0, 0.0, 0.0), incident_order=(0, 0))`

Transmitted field vector of each Floquet order behind a free-standing sheet, from the vectors of `reflection_coefficient_vectors`.

A sheet of electric current radiates mirror-symmetric fields. The scattered wave behind the sheet is therefore the mirror image `(Rx, Ry, -Rz)` of the reflected wave. The incident order adds the incident wave with the polarization `pol`.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `modes` | `Vector{FloquetMode}` | -- | Floquet mode list. |
| `R_vecs` | `Vector{SVector{3,ComplexF64}}` | -- | Vector reflection amplitudes aligned with `modes`. |
| `k` | `Real` | -- | Free-space wavenumber. |
| `pol` | `SVector{3,Float64}` | `SVector(1.0, 0.0, 0.0)` | Polarization of the incident wave. |
| `incident_order` | `Tuple{Int,Int}` | `(0, 0)` | Which order carries the incident field. |

**Returns:** `Vector{SVector{3,ComplexF64}}` with the same ordering as `modes`.

---

### `specular_rcs_objective(mesh, rwg, grid, k, lattice; quad_order=3, half_angle=pi/18, polarization=:x)`

Build a quadratic objective matrix `Q` that integrates scattered power inside a cone around the specular reflection direction.

Implementation details:
- Specular direction is derived from Bloch wavevector in `lattice`.
- Uses `direction_mask` to define the cone. A cone that holds no direction of `grid` is an error; use a finer grid or a larger `half_angle`.
- Uses `radiation_vectors` + `build_Q` for the directions of the cone.
- The symbols name the field component at the specular direction. `pol_copolar` carries it to the rest of the cone:
  - `:x`, `:y`: the part of this axis across the specular direction
  - `:theta`, `:tm`: `theta_hat`, in the plane of incidence
  - `:phi`, `:te`: `phi_hat`, across the plane of incidence
- At normal incidence `:theta` and `:tm` equal `:x`, and `:phi` and `:te` equal `:y`.
- You may also pass a custom polarization matrix of size `(3, NΩ)`.

**Returns:** `Matrix{ComplexF64}` objective matrix.

---

### `power_balance(I_coeffs, Z_pen, A_cell, k, modes, R; eta0=376.730313668, E0=1.0, transmission=:none, T_coeffs=nothing, incident_order=(0, 0), pol=SVector(1.0, 0.0, 0.0))`

Compute periodic-cell power accounting. `R` holds the reflected amplitudes of the orders in `modes`. Pass the vectors of `reflection_coefficient_vectors` to count the complete power of each order. The scalars of `reflection_coefficients` count its co-polar part only, so the cross-polarized power is missing in `P_refl` and appears in `P_resid`.

- `P_inc`: incident power through the cell area.
- `P_refl`: sum of propagating reflected Floquet powers.
- `P_abs`: power absorbed in the sheet, `-0.5 * Re(I' * Z_pen * I)`, with `Z_pen` from `assemble_Z_penalty` or `assemble_Z_impedance`.
- `P_trans`: transmitted power (mode-dependent, via `transmission` option).
- `P_resid = P_inc - P_refl - P_abs - P_trans`.

**Returns:** Named tuple:

`(P_inc, P_refl, P_abs, P_trans, P_resid, refl_frac, abs_frac, trans_frac, resid_frac)`.

`transmission` options:
- `:none`: set `P_trans = 0`.
- `:closure`: infer `P_trans` from conservation residual (clamped to `[0, P_inc]`).
- `:floquet`: compute `P_trans` from the transmitted amplitudes. Without `T_coeffs`, they follow from `R` for a free-standing sheet. With vectors, this needs the polarization `pol` of the incident wave. `T_coeffs` must have the same form as `R`, scalars or vectors.

---

## Typical Pattern

```julia
lattice = PeriodicLattice(dx, dy, theta_inc, phi_inc, k)
rwg = build_rwg_periodic(mesh, lattice;
                         precheck=true, allow_boundary=true, require_closed=false)

Z_per = assemble_Z_efie_periodic(mesh, rwg, k, lattice)
I = solve_forward(Z_per, v)

# pol is the polarization of the incident wave.
modes, R = reflection_coefficients(mesh, rwg, I, k, lattice; N_orders=3, pol=pol)
modes, R_vecs = reflection_coefficient_vectors(mesh, rwg, I, k, lattice; N_orders=3)

# SIMP penalty impedance Z_pen (used for P_abs in power_balance).
# See the topology-optimization API for precompute_triangle_mass / DensityConfig / assemble_Z_penalty.
Mt = precompute_triangle_mass(mesh, rwg)
config = DensityConfig(; p=3.0, Z_max_factor=10.0, vf_target=0.5, reactive=true)
Z_pen = assemble_Z_penalty(Mt, rho_bar, config)   # rho_bar: filtered/projected densities, length = ntriangles(mesh)

pb = power_balance(I, Z_pen, lattice.dx * lattice.dy, k, modes, R_vecs;
                   transmission=:floquet, pol=pol)

Q_spec = specular_rcs_objective(mesh, rwg, grid, k, lattice; half_angle=pi/18)
```

---

## Notes

- `assemble_Z_efie_periodic` forms a dense matrix; for large RWG counts, memory scales as O(`N^2`) like dense free-space EFIE.
- `reflection_coefficients`/`power_balance` assume consistent normalization (`E0`, `eta0`, and unit-cell area) across all calls.
- `transmission_coefficients` applies the free-standing sheet convention used in this module; use explicit `T_coeffs` in `power_balance(...; transmission=:floquet)` when a different transmission model is required.
- In `power_balance`, `transmission=:closure` is an energy-closure estimate, not a mode-resolved transmission decomposition.
- For meshes with conductor edges on unit-cell boundaries, periodic EFIE and reflection extraction require Bloch-paired RWG data from `build_rwg_periodic(mesh, lattice; ...)`; non-Bloch RWG input is rejected with `ArgumentError`.

---

## Code Mapping

| File | Contents |
|------|----------|
| `src/basis/PeriodicGreens.jl` | `PeriodicLattice`, `greens_periodic_correction` |
| `src/assembly/PeriodicEFIE.jl` | `assemble_Z_efie_periodic` |
| `src/postprocessing/PeriodicMetrics.jl` | `FloquetMode`, `floquet_modes`, `reflection_coefficients`, `reflection_coefficient_vectors`, `reflected_power_fractions`, `transmission_coefficients`, `transmission_coefficient_vectors`, `specular_rcs_objective`, `power_balance` |

---

## Exercises

- **Basic:** Construct `PeriodicLattice(dx, dy, theta_inc, phi_inc, k)` and inspect how `N_spectral` changes as `dx` and `dy` increase.
- **Practical:** Solve one periodic case, compute `(modes, R_vecs)`, then compare `power_balance` with `transmission=:none` and `transmission=:floquet`.
- **Challenge:** Build `Q = specular_rcs_objective(...)` for two incidence angles and verify the selected specular cone shifts consistently with Bloch phase (`kx_bloch`, `ky_bloch`).
