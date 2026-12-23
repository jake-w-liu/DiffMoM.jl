# Checked planar currents and low frequencies

`solve_planar` and `solve_planar_contracted` check each solution before they
return it. This page explains the two checks and how the solver computes currents
that pass them at low frequencies. The solvers for triangles do the same. The
iterative solvers can only warn.

## Why low frequencies are difficult

The moment matrix is the sum of two kinds of reactions:

```math
\mathbf Z = \underbrace{\mathbf D^{\mathsf T}\mathbf P\,\mathbf D + \mathbf C}_{\propto\,1/f}
\;+\; \underbrace{\mathbf R}_{\propto\, f}
```

- ``\mathbf D`` holds the charges that each current leaves at its ends, and
  ``\mathbf P`` the potentials of these charges.
- ``\mathbf C`` belongs to the polarization currents in dielectric bricks.
- ``\mathbf R`` is the reaction of the vector potential. Losses of the metal
  add a part that hardly depends on the frequency.

The ratio of the second kind to the first is about ``(k_0 d)^2`` for cells of
the size ``d``. For cells of 1 µm at 4.8 MHz this is ``10^{-14}``. A `Float64`
number has 16 digits, so that only two digits of ``\mathbf R`` survive in the
stored sum.

A current around a loop leaves no charge. Only ``\mathbf R`` acts on it. The
inductance of loops therefore suffers first, together with the current maps.
Capacitances and the port currents of open circuits stay accurate.

The example is a flat loop of 1 µm cells, a strip above ground with a wide via
at each end. The errors refer to its inductance at the lowest frequency, computed
with the separate parts. Between magnetic walls this inductance is known, and
the result differs from the exact value by 1e-4 with two modes per cell.

| Frequency | ``k_0 d`` | Error with the stored sum | Error with separate parts |
|---:|---:|---:|---:|
| 48 MHz | 1e-6 | 3e-6 | below 1e-9 |
| 4.8 MHz | 1e-7 | 2e-4 | below 1e-9 |
| 0.48 MHz | 1e-8 | 0.34 | below 1e-9 |
| 48 kHz | 1e-9 | 24 | below 1e-9 |

Narrow loops lose more digits: a strip that is three cells wide was wrong by
0.3 % at 4.8 MHz.

## The two checks

The first solution uses the stored matrix in `Float64`. It must pass both checks:

1. **Voltages.** The residual is computed with twice the digits of `Float64`.
   Each equation is divided by the width of its edge, or by the cross-section
   of its via, so that it measures a voltage. For each port, the residual may be
   1e-9 of the applied voltage. In `solve_planar_contracted`, `rtol` sets this limit.
2. **Currents.** From the LU factors, the solver estimates how much the rounding
   of the matrix changes the currents. The limit is about 1e-6. This check is
   needed because the voltages of an open strip can agree to 15 digits
   although its currents are wrong.

If a check fails, the solver computes ``\mathbf D``, ``\mathbf P``,
``\mathbf C`` and ``\mathbf R`` separately. Each has its own closed modal sum,
so that no large terms are subtracted. `Float64` factors of a matrix in which
the charges are scaled down then correct the currents, until the voltages meet
the limit and the last correction was below 1e-12. The currents need more digits
than `Float64`, because the charge of a loop current must cancel almost completely.

The result differs from an ordinary one in three points:

- `currents` has the element type `Complex{BigFloat}`. The admittance, the
  S-parameters and the current maps remain `ComplexF64`.
- `relative_residuals` belongs to the separate parts. The residual of the
  rounded sum `z_mom` can be much larger.
- `lu_fact` still holds the `Float64` factors of `z_mom`. Solving with them
  repeats the errors of the stored sum.

The separate parts need up to three more matrices of the size of `z_mom`, and
two to three times the time of the ordinary solution. `max_bytes` covers them.
The error `planar split solve` tells that they do not fit.

If the frequency is too low even for the separate parts, the solver stops with
`planar currents do not converge`. This was seen at ``k_0 d = 10^{-11}`` for
thick copper, which is 480 Hz for cells of 1 µm. A frequency at a box resonance
has the same effect.

Currents in vias and in thick metal have other units than those in sheets. The
pivots of the factorization are therefore chosen in a balanced matrix.

## Derivatives

`planar_objective_gradient` differentiates the separate parts wherever the
solution needs them. The derivative of an inductance with respect to a layer
thickness is then the same at 480 kHz and at 480 MHz, to seven digits or more,
and agrees with finite differences.

A complex step of the frequency, as in
`solve_planar(problem, ComplexF64(f, 1e-30 * f))`, works at low frequencies, too.

## Triangles

`solve_planar_conformal`, for sheets of triangles, and `solve_planar_hybrid`, for
such sheets with vias and thick metal, make the second check with the same limit.
If it fails, they compute the currents from the separate parts. Each triangle
then holds one charge. The inductance of a ring, and of loops through vias, is
the same at ``k_0 d = 10^{-6}`` and ``10^{-9}`` to ten digits. The results round
`currents` to `ComplexF64`, and `relative_residuals` belongs to the separate parts.

The edges of a via cell must be edges of triangles, as in the meshes of
[`build_planar_conformal_layout`](@ref). Otherwise the current leaves some charge
between the via and the triangles, and the contact acts like a capacitor in series. A strip
of 50 µm cells that ended at a grounded via had an impedance of 0.13j Ω at
100 MHz, and of −5400j Ω with triangles across the edges of the via cells.
`PlanarHybridProblem` warns of such contacts.

## Iterative solvers

`method=:ufft` only knows the sum of both parts. For sheets on the grid it
estimates the change of the currents by rounding and warns if it exceeds
about 1e-3. The warning names the frequency above which the change is smaller.
The iterative solvers for triangles do not have this estimate; they stop with
an error if the voltages do not converge.

For sheets on the grid, `method=:ufft` cannot reach a residual of 1e-9 in loops at low frequencies. By
default it accepts up to 1e-6 where rounding permits no less, and otherwise
stops with an error that recommends `method=:dense_fft`.

## Port combinations

`solve_planar_contracted` applies the port voltages `C*V` directly, instead of
combining solutions for single ports. This avoids solutions in which
large loop currents cancel later. The caller's `rtol` is a requirement: a
solution that misses it raises an error. `relative_residuals` measures
voltages, and `galerkin_relative_residuals` the equations without the division
by widths and areas.

`planar_contract_ports`, `planar_current_maps` and the far field of a result
multiply the currents with all their digits and round only the result. They do not
depend on the precision or the rounding mode that the caller has set for
`BigFloat`, and leave both unchanged.

`retain_matrix=false` returns `z_mom=nothing`. With the modal sum the
factorization then takes the place of the matrix, and the check uses the real and
imaginary arrays of the assembly. With `:dense_fft` the matrix is kept until the
check is finished.

The byte counts cover the numerical arrays of an operation. They do not include
memory of the compiler, of external libraries, or garbage that awaits collection.

## Range of radiated fields

The intensity is computed from each component of the electric field divided by
`sqrt(2eta)`. The squares then do not overflow unless the intensity does. A field or an
intensity beyond the range of `Float64` raises an `ArgumentError`.

## Element types of coefficients

`PlanarResult` converts real, integer and `Float32` coefficients to
`ComplexF64`. A matrix of `ComplexF64` or `Complex{BigFloat}` is kept as it
is, and a view is copied. The element type of `PlanarSourceResult` is a
parameter. Its constructor with explicit parameters stores `ComplexF64`.

## Saved results

Files written with Julia's `Serialization` contain the types of the version that
wrote them. Another version may be unable to read them, because the fields of the
results change. Read such a file with the version that wrote it and export the
network as a Touchstone file, or solve the circuit again.
A Touchstone file holds no geometry and no currents. See
[Saved Julia objects and portable data](../api/types.md#Saved-Julia-objects-and-portable-data).

## Tests

`test/test_planar_low_frequency.jl` compares the separate parts with the
assembled matrix, inductances and their derivatives at frequencies far apart, and
the flat loop with its exact inductance. The circuits have
tapered vias, thick metal, bricks, losses, triangles, and electric or magnetic walls.
`test/test_planar_wide_currents.jl` and
`test/test_planar_contracted_source_accuracy.jl` verify the residuals with
256-bit and with exact rational arithmetic.
