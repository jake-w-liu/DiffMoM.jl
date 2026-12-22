# Periodic EFIE and Floquet Metrics

## Purpose

This chapter explains the periodic-scattering implementation added to `DiffMoM.jl`:

1. Ewald-accelerated periodic Green's correction (`PeriodicLattice`, `greens_periodic_correction`),
2. periodic EFIE assembly (`assemble_Z_efie_periodic`),
3. Floquet-mode postprocessing (`floquet_modes`, `reflection_coefficients`, `transmission_coefficients`, `power_balance`, `specular_rcs_objective`).

The focus is code-level correctness and formulation correspondence: each formula in this chapter maps directly to the implementation in `src/basis/PeriodicGreens.jl`, `src/assembly/PeriodicEFIE.jl`, and `src/postprocessing/PeriodicMetrics.jl`.

---

## Learning Goals

After this chapter, you should be able to:

1. Construct a `PeriodicLattice` and explain how Bloch wavenumbers and Ewald truncation parameters are set.
2. Write the decomposition `Z_per = Z_free + Z_corr` and identify where singular treatment is required (and where it is not).
3. Derive Floquet mode indices and classify propagating vs. evanescent orders.
4. Interpret the package's reflection/transmission amplitude conventions and power-balance modes.
5. Build a specular-direction objective matrix for periodic optimization workflows.
6. Trace each formula to concrete code lines and validation tests.

---

## 1. Periodic Lattice Model

### 1.1 Bloch Phase Parameters

For a 2D periodic lattice with periods `(dx, dy)` and incidence angles `(theta_inc, phi_inc)`, the code sets:

```math
k_x^{\text{Bloch}} = k \sin\theta_{\text{inc}} \cos\phi_{\text{inc}}, \qquad
k_y^{\text{Bloch}} = k \sin\theta_{\text{inc}} \sin\phi_{\text{inc}}.
```

This is implemented in `PeriodicLattice(dx, dy, theta_inc, phi_inc, k; ...)`.
The constructor requires finite positive periods and wavenumber, finite angles,
and nonnegative truncation orders. It rejects invalid values before evaluating
the Ewald formulas.

### 1.2 Ewald Splitting and Stability Clamp

The constructor chooses:

```math
E = \max\!\left(\sqrt{\frac{\pi}{dx\,dy}}, \frac{k}{2\sqrt{\alpha_{\max}}}\right), \qquad \alpha_{\max}=2.
```

The lower bound prevents catastrophic cancellation in the Ewald decomposition (large nearly-canceling spatial/spectral terms).

### 1.3 Automatic Truncation

Both truncation orders are enlarged when needed and never reduced. With the margin
$M=5.5$, for which $\operatorname{erfc}(M)\approx 7\times10^{-15}$, the spectral sum
needs the orders

```math
N_{f,x} = \left\lceil \frac{dx}{2\pi}\sqrt{k^2 + 4E^2 M^2} \right\rceil, \qquad
N_{f,y} = \left\lceil \frac{dy}{2\pi}\sqrt{k^2 + 4E^2 M^2} \right\rceil,
```

and the stored truncation is:

```math
N_{\text{spectral}} = \max(N_{\text{spectral,input}}, N_{f,x}, N_{f,y}).
```

The spatial kernel decays as $\exp(k^2/4E^2-E^2R^2)$ with the distance $R$ to an
image. $E$ follows from the area of the cell. In an elongated cell, the images along
the short period therefore lie closer together than $1/E$, and more of them are
needed:

```math
N_{\text{spatial}} = \max\!\left(N_{\text{spatial,input}},
\left\lfloor 1+\frac{\sqrt{k^2/4E^2+M^2}}{E\,\min(dx,dy)}\right\rfloor\right).
```

A square cell keeps the default of 4. A cell ten times as long as wide needs 10.

---

## 2. Periodic Green's Correction

### 2.1 Correction Definition

The periodic kernel contribution used by the assembly is:

```math
\Delta G(\mathbf{r},\mathbf{r}') = G_{\text{per}}(\mathbf{r},\mathbf{r}') - G_0(\mathbf{r},\mathbf{r}').
```

`greens_periodic_correction(r, rp, k, lattice)` computes this using a Helmholtz-Ewald split:

1. self-correction at `(m,n)=(0,0)`,
2. spatial image sum over `(m,n) != (0,0)`,
3. Floquet/spectral sum.

Supported scope:
- The kernel supports both coplanar point pairs and finite vertical separation;
  the grounded-EFIE image interaction uses the vertical-separation path.
- For boundary-touching periodic conductors, assembly/postprocessing require
  Bloch-paired RWG data from `build_rwg_periodic(mesh, lattice; ...)` and reject
  non-Bloch RWG input with `ArgumentError`.
- Every API that accepts both `k` and `lattice` validates them with
  `_validated_lattice_wavenumber`. The stored Bloch phase, Ewald split, and
  spectral truncation were derived from that construction wavenumber and
  cannot be reused at another frequency.

### 2.2 Orders at Grazing (Wood Anomalies)

The term of an order in the Green function is proportional to $1/k_{z,mn}$. If an
order travels along the array, the Green function is infinite, but the current
and the fields of the array stay finite. An example is a square cell with a period
of one wavelength at normal incidence.

`greens_periodic_correction` leaves out the terms of orders with
`|kz| < 1e-6 k` and returns the sum of all others. The matrix assembly does not
use this shortcut. It treats all orders close to grazing as described in
Section 3.3. `floquet_modes` counts an order with `|kz| < 1e-6 k` as evanescent,
because it carries no power away from the array.

---

## 3. Periodic EFIE Assembly

### 3.1 Matrix Decomposition

The periodic EFIE matrix is built as:

```math
\mathbf{Z}_{\text{per}} = \mathbf{Z}_{\text{free}} + \mathbf{Z}_{\text{corr}}.
```

- `Z_free` is assembled by existing `assemble_Z_efie(...)`.
- `Z_corr` is assembled with `DeltaG`, which has no singularity inside the cell, so product quadrature is used for almost all triangle pairs. Where metal reaches the cell edge, a triangle touches the images of others and `DeltaG` is as singular there as `G0`. Those image terms use the integrals of neighboring triangles in one mesh.

### 3.2 Mixed-Potential Form in Code

For each entry:

```math
Z_{mn}^{\text{corr}} = -i\omega\mu_0 \left[
\iint \mathbf{f}_m\!\cdot\!\mathbf{f}_n \,\Delta G \,dS\,dS'
-\frac{1}{k^2}\iint (\nabla\!\cdot\!\mathbf{f}_m)(\nabla'\!\cdot\!\mathbf{f}_n)\,\Delta G \,dS\,dS'
\right].
```

with `omega_mu0 = k * eta0` in implementation.

`greens_periodic_correction` evaluates $\Delta G$ for one pair of points. The
assembler needs the same two Ewald sums for all pairs of quadrature points and uses
their structure:

- **Spatial sum.** Its terms depend only on the distance $R$ to an image. The wave
  number and the splitting parameter are the same for the whole matrix, so the
  numerator $\Re[e^{-ikR}\operatorname{erfc}(ER-ik/2E)]$ is tabulated once, as
  polynomials of degree 9 on short intervals. The table is exact to rounding, and one
  value costs a few nanoseconds. Images beyond the reach of the kernel are skipped.
- **Floquet sum.** Every order is a function of $\mathbf r$ times a function of
  $\mathbf r'$. Its share of the matrix is a product of the transforms
  $\mathbf a_n$ of Section 3.3 and of the corresponding transforms of the charge.
  The assembler computes these transforms once per triangle and adds the orders as a
  matrix product.

The spatial part streams one `Nq × Nq` slab at a time into the dense result. Each
worker keeps only the rows for the RWGs incident on its current source triangle. Its
scratch memory is therefore `O(nthreads * (Nq^2 + dmax * N))`, in addition to the
required `O(N^2)` result, rather than one `N × N` accumulator per worker. The Floquet
part holds two matrices with three rows for each of at most 64 orders. At normal
incidence with real RWG coefficients, reciprocity permits a half triangle-pair sweep.
Oblique Bloch phase or complex coefficients select the full sweep.

`max_work_bytes` bounds dense matrices; `max_cache_bytes` bounds auxiliary geometry,
adjacency, the lists of images and orders, their transforms, locks, and task scratch;
`max_adjacency_pairs` bounds free-space adjacency records; and `max_green_terms`
bounds the work of the Ewald sums. One term is one image for one pair of quadrature
points, or one order at one quadrature point.

### 3.3 Orders Close to Grazing

The large part $1/(2ik_z)$ of an order close to grazing appears in the vector
potential and in the scalar potential. Along the direction of travel, the two
cancel except for the factor $(k_z/k)^2$. Product quadrature misses this
cancellation slightly, and $1/k_z$ would magnify the difference. For every order
with $|k_z|<0.1k$, the assembler therefore takes $1/(2ik_z)$ out of the kernel
and adds its exact contribution. With the transform of each basis function,

```math
\mathbf a_n=\int \mathbf f_n(\mathbf r)\,e^{i\boldsymbol\kappa\cdot\mathbf r}\,dS,
```

this contribution is

```math
\frac{-i\omega\mu_0}{dx\,dy}\,\frac{1}{2ik_z}
\left[\overline{a_{m,\perp}}\,a_{n,\perp}
+\frac{k_z^2}{k^2}\,\overline{a_{m,\parallel}}\,a_{n,\parallel}\right],
```

where $\parallel$ and $\perp$ denote the components along and across
$\boldsymbol\kappa$. An order with $|k_z|<10^{-6}k$ is computed with
$k_z=-10^{-6}ik$. This changes the solution by a relative amount of the same size.
The test `test/test_periodic_orders.jl` compares cells of exactly one wavelength
with slightly smaller and larger ones.

---

## 4. Floquet Mode Enumeration

### 4.1 Mode Equations

`floquet_modes(k, lattice; N_orders=3)` enumerates:

```math
k_{x,mn} = k_x^{\text{Bloch}} + \frac{2\pi m}{dx}, \qquad
k_{y,mn} = k_y^{\text{Bloch}} + \frac{2\pi n}{dy},
```

```math
k_{z,mn}^2 = k^2 - k_{x,mn}^2 - k_{y,mn}^2.
```

- `kz2 > 0`: propagating (`propagating=true`),
- otherwise evanescent (`kz = i*sqrt(-kz2)`, `propagating=false`).

An order propagates only if $|m|\le(k+|k_x^{\text{Bloch}}|)\,dx/2\pi$, and likewise for
$n$. The default `N_orders=3` therefore covers periods up to four wavelengths at normal
incidence and up to two near grazing incidence. The functions for reflected amplitudes
warn when they leave out an order that propagates, because its power is then missing in
the balance of Section 6.

### 4.2 Stored Metadata

Each `FloquetMode` stores `(m,n,kx,ky,kz,propagating,theta_r,phi_r)` where angles are set only for propagating modes.

---

## 5. Reflection and Transmission Amplitudes

### 5.1 Reflection Coefficients

`reflection_coefficients(...)` computes current Fourier coefficients and applies:

```math
R_{mn} = -\frac{\eta_0 k}{2\,k_{z,mn}\,E_0}\,(\hat{\mathbf e}_{mn} \cdot \tilde{\mathbf{J}}_{mn}).
```

$\tilde{\mathbf J}_{mn}$ is the Fourier coefficient of the current with the phase of
the incident wave taken in the plane of the metal. All amplitudes hold at this plane and
do not depend on its height. Moving the metal along the plane by $(s_x,s_y)$ multiplies
the amplitude of order $(m,n)$ by $e^{2\pi i(m s_x/dx+n s_y/dy)}$. The specular amplitude
and the power of every order stay the same.

The keyword `pol` is the polarization $\mathbf p$ of the incident wave, for
example the one given to `make_plane_wave`. The co-polar vector of the incident
order, $\hat{\mathbf e}_{00}$, is its mirror image $(p_x,p_y,-p_z)$. A perfectly
conducting sheet therefore gives $R_{00}=-1$ at every angle and for both
polarizations. For another order, $\hat{\mathbf e}_{mn}$ is the normalized part of
the mirror image across the direction of this order.

These scalars contain the co-polar part only. `reflection_coefficient_vectors`
returns the complete field vector of each order, which power budgets need.

Implementation detail:
- `R_coeffs` is allocated for all modes and aligned with `modes`,
- only propagating modes are explicitly filled; evanescent entries remain zero.

### 5.2 Transmission Convention

A flat sheet of electric current radiates the same wave to both sides, up to a
reflection in the plane of the sheet. For a free-standing sheet,
`transmission_coefficients(modes, R_coeffs; incident_order=(0,0))` therefore uses:

- incident order: `T = 1 + R`,
- other orders: `T = R`.

`transmission_coefficient_vectors(modes, R_vecs, k; pol)` does the same for field
vectors. The scattered wave behind the sheet is the mirror image
$(R_x,R_y,-R_z)$ of the reflected wave, and the incident order adds the incident
polarization.

---

## 6. Power Balance Modes

`power_balance(...)` returns:

`(P_inc, P_refl, P_abs, P_trans, P_resid, refl_frac, abs_frac, trans_frac, resid_frac)`

with:

```math
P_{\text{inc}} = \frac{|E_0|^2 A_{\text{cell}}}{2\eta_0}\,\frac{k_{z,\text{inc}}}{k},
```

```math
P_{\text{refl}} = P_{\text{inc}} \sum_{\text{prop. }mn} |R_{mn}|^2\,\frac{\Re(k_{z,mn})}{k_{z,\text{inc}}},
```

For the scalars of `reflection_coefficients`, $|R_{mn}|^2$ is the co-polar part
only. The cross-polarized power is then missing in `P_refl` and appears in
`P_resid`. Pass the vectors of `reflection_coefficient_vectors` to count the
complete power.

```math
P_{\text{abs}} = -\frac{1}{2}\Re(\mathbf{I}^\dagger \mathbf{Z}_{\text{pen}}\mathbf{I}).
```

`Z_pen` is the matrix from `assemble_Z_penalty` or `assemble_Z_impedance`. It is
$-Z_s$ times a mass matrix, so a resistive sheet gives a positive `P_abs`.

Transmission options in implementation:

- `transmission=:none`: `P_trans = 0`,
- `transmission=:closure`: `P_trans = clamp(P_inc - P_refl - P_abs, 0, P_inc)`,
- `transmission=:floquet`: power from `T_coeffs`, or inferred from the reflected
  amplitudes of a free-standing sheet. With vectors, the keyword `pol` must be the
  polarization of the incident wave.

Residual is always:

```math
P_{\text{resid}} = P_{\text{inc}} - P_{\text{refl}} - P_{\text{abs}} - P_{\text{trans}}.
```

---

## 7. Specular Objective Construction

`specular_rcs_objective(...)` computes specular direction from Bloch components:

```math
\theta_{\text{spec}} = \arcsin\!\left(\frac{\sqrt{k_x^2 + k_y^2}}{k}\right), \qquad
\phi_{\text{spec}} = \operatorname{atan2}(k_y, k_x).
```

The reflected wave keeps the component of the wave vector along the plane, so its
azimuth is the azimuth of the Bloch vector.

Then:

1. builds `spec_dir`,
2. creates `mask = direction_mask(grid, spec_dir; half_angle=...)` and keeps
   the directions of this cone,
3. builds `G_mat = radiation_vectors(...)`,
4. chooses the field component with `pol_copolar(grid, spec_dir, vector)`: the
   vector is $\hat{\mathbf x}$ or $\hat{\mathbf y}$ for `:x` and `:y`,
   $\hat{\boldsymbol\theta}$ of the specular direction for `:theta` and `:tm`, and
   $\hat{\boldsymbol\phi}$ for `:phi` and `:te`,
5. returns `Q = build_Q(G_mat, cone_grid, pol[:, mask])`.

---

## 8. Implementation Walkthrough

### 8.1 Build and Solve

```julia
lattice = PeriodicLattice(dx, dy, theta_inc, phi_inc, k)
rwg = build_rwg_periodic(mesh, lattice;
                         precheck=true, allow_boundary=true, require_closed=false)
Z_per = assemble_Z_efie_periodic(mesh, rwg, k, lattice; quad_order=3)
I = solve_forward(Z_per, v)
```

### 8.2 Floquet Metrics

```julia
# pol is the polarization of the incident wave.
modes, R = reflection_coefficients(mesh, rwg, I, k, lattice; N_orders=3, pol=pol)
T = transmission_coefficients(modes, R; incident_order=(0, 0))

# Both polarizations of every order count in the power balance.
modes, R_vecs = reflection_coefficient_vectors(mesh, rwg, I, k, lattice; N_orders=3)
pb = power_balance(I, Z_pen, lattice.dx * lattice.dy, k, modes, R_vecs;
                   transmission=:floquet, pol=pol)
```

### 8.3 Specular Objective

```julia
Q_spec = specular_rcs_objective(mesh, rwg, grid, k, lattice;
                                half_angle=pi/18, polarization=:x)
```

---

## 9. Validation and Correspondence Checks

`test/test_periodic_orders.jl` compares uniform sheets, free-standing and above a
ground plane, with their exact reflection coefficients at several angles and for
both polarizations. It also checks the power balance and cells with orders at
grazing. Further regression checks live in `test/test_periodic_topology.jl` under
these named sections:

- `PeriodicGreens (Helmholtz-Ewald)`: kernel behavior and convergence,
- `PeriodicEFIE`: periodic assembly checks,
- `PeriodicMetrics`: `floquet_modes`, `power_balance`, and transmission modes.

The same file checks that boundary-touching periodic meshes use Bloch-paired
RWG data from `build_rwg_periodic`. `test/test_periodic_cells.jl` compares the
assembled image interaction with direct sums of `greens_periodic_correction`, moves
cells along and away from their plane, and checks elongated cells.

---

## 10. Code Mapping

| Concept | Source file | Key function / type |
|---------|-------------|---------------------|
| Lattice parameters and Ewald setup | `src/basis/PeriodicGreens.jl` | `PeriodicLattice` |
| Periodic Green correction | `src/basis/PeriodicGreens.jl` | `greens_periodic_correction` |
| Periodic EFIE matrix assembly | `src/assembly/PeriodicEFIE.jl` | `assemble_Z_efie_periodic` |
| Floquet mode struct/enumeration | `src/postprocessing/PeriodicMetrics.jl` | `FloquetMode`, `floquet_modes` |
| Spatial and Floquet parts of the matrix | `src/assembly/PeriodicEFIE.jl` | `_add_periodic_images!`, `_add_periodic_orders!` |
| Reflection amplitudes | `src/postprocessing/PeriodicMetrics.jl` | `reflection_coefficients`, `reflection_coefficient_vectors` |
| Transmission amplitudes | `src/postprocessing/PeriodicMetrics.jl` | `transmission_coefficients`, `transmission_coefficient_vectors` |
| Power accounting | `src/postprocessing/PeriodicMetrics.jl` | `power_balance` |
| Specular objective matrix | `src/postprocessing/PeriodicMetrics.jl` | `specular_rcs_objective` |

---

## 11. Exercises

### Conceptual

1. Explain why `DeltaG` stays finite where `G0` is singular, and which triangle pairs still need singular integration when metal reaches the cell edge.
2. Derive the propagating/evanescent criterion from `kz^2 = k^2 - kx^2 - ky^2`.
3. Compare `transmission=:closure` vs. `:floquet` in `power_balance` and explain when they should differ most.

### Coding

1. Sweep `N_orders = 1..5` and inspect how many propagating modes appear at fixed `(dx, dy, k)`.
2. For a fixed solved current `I`, evaluate `power_balance` with all transmission modes and compare `(trans_frac, resid_frac)`.
3. Build `Q_spec` for two incidence angles and verify the mask center rotates consistently with `(kx_bloch, ky_bloch)`.

---

## 12. Chapter Checklist

- [ ] Build `PeriodicLattice` from `(dx, dy, theta_inc, phi_inc, k)` and interpret its fields.
- [ ] Explain the Ewald stability clamp and spectral-order auto-expansion.
- [ ] Assemble `Z_per = Z_free + Z_corr` and identify where singular extraction is required.
- [ ] Enumerate Floquet modes and classify propagating/evanescent orders.
- [ ] Compute `R`, `T`, and `power_balance` with the correct convention for incident order.
- [ ] Build specular objective `Q_spec` and verify polarization handling.
- [ ] Trace all formulas to source files and periodic test blocks.

---

## 13. Further Reading

- Jordan, K. E., Richter, G. R., & Sheng, P. (1986). An efficient numerical evaluation of the Green's function for the Helmholtz operator on periodic structures. *Journal of Computational Physics*, 63(1), 222-235.
- Capolino, F., Wilton, D. R., & Johnson, W. A. (2005). Efficient computation of the 2-D Green's function for 1-D periodic structures using the Ewald method. *IEEE Transactions on Antennas and Propagation*, 53(9), 2977-2984.
- Bhattacharyya, A. K. (2006). *Phased Array Antennas: Floquet Analysis, Synthesis, BFNs, and Active Array Systems*. Wiley.

---

*Next: [Density Topology Optimization Implementation](08-density-topology-optimization.md) derives the SIMP/filter/adjoint pipeline used by the density modules.*
