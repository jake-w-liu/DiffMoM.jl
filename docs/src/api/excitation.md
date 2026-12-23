# Excitation API

Byte-budget defaults on this page query the process's OS-reported available memory at each call, clamped only to Julia's `Int` capacity. An explicit byte budget keeps the original operation-owned raw-array accounting and rejection checks. The default is a snapshot, not a reservation or a bound on total process memory; if the OS reports zero, provide an explicit budget.

Excitations produce the right-hand side in the MoM system

```math
\mathbf Z\mathbf I=\mathbf v,\qquad
v_m=-\int_{S_m}\mathbf f_m(\mathbf r)\mathbin{\cdot}
\mathbf E^{\mathrm{inc}}(\mathbf r)\,\mathrm dS.
```

Use a source constructor, then pass the source to `assemble_excitation`:

```julia
using DiffMoM

freq = 1.0e9
k = 2pi * freq / 299792458.0
source = make_plane_wave(
    Vec3(0.0, 0.0, -k),
    1.0,
    Vec3(1.0, 0.0, 0.0),
)
v = assemble_excitation(mesh, rwg, source; quad_order=3)
```

The public concrete source types are exported. Their common abstract base is an
implementation detail, so application code should use the constructors and
`assemble_excitation` instead of extending that base.

## Source models

| Model | Construction | RHS model |
|---|---|---|
| Plane wave | `make_plane_wave(k_vec, E0, pol)` | Quadrature of `E0 * pol * exp(-im * dot(k_vec, r))` |
| Delta gap | `make_delta_gap(edge, voltage, gap_length)` | One entry, `-voltage * rwg.len[edge]` |
| Port | `PortExcitation(edges, voltage, impedance)` | `-voltage * rwg.len[e]` on each listed edge, with the sign that aligns it with the first one |
| Electric or magnetic dipole | `make_dipole(position, moment, orientation, type, frequency)` | Dipole electric field evaluated at quadrature points |
| Current loop | `make_loop(center, normal, radius, current, frequency)` | Magnetic-dipole field with moment `current * pi * radius^2 * normal` |
| Monopole | `make_monopole(position, axis, height, amplitude, frequency; include_image=true)` | Exact field of a sinusoidal wire current |
| Imported field | `make_imported_excitation(source_func; ...)` | User function evaluated at quadrature points |
| Pattern feed | `make_pattern_feed(...)` | Interpolated complex spherical far-field coefficients |
| Weighted sum | `make_multi_excitation(sources, weights)` | Weighted sum of child right-hand sides |

Constructors validate finite values, dimensions, supported symbols, and
source-specific invariants before assembly. The
[assembly docstrings](exported-assembly-1.md) own their exact signatures and
defaults.

### Plane waves

`k_vec` points in the propagation direction and has magnitude in rad/m. `pol`
must be transverse to `k_vec`. The package uses the `exp(+iwt)` convention, so
the spatial phase is `exp(-im * dot(k_vec, r))`.

Evaluate the same field away from assembly points with:

```julia
Einc = plane_wave_field(r, source.k_vec, source.E0, source.pol)
```

`assemble_v_plane_wave(mesh, rwg, k_vec, E0, pol; quad_order=3)` remains a
supported convenience wrapper. Constructing a source object is preferable when
the same incident field will later be passed to `compute_total_field`.

### Delta gaps and ports

A delta gap puts a voltage across one RWG edge. A port puts the same voltage
across a connected line of edges, such as the feed line of a strip antenna. The
gap field `V/g` fills a strip of width `g` along each edge, where the RWG
function of that edge has unit normal component. The entry therefore tends to
`-V * rwg.len[e]` as the gap vanishes. This limit is what the assembler uses, so
`gap_length` has no effect.

A positive voltage drives current from `T+` to `T-` of the edge. Which triangle
is `T+` depends on the triangle numbering of the mesh. A port takes its
direction from the first listed edge and changes the sign of the entries of all
edges that point the other way. This needs one unbranched line or closed loop of
edges, listed in any order. Other sets of edges raise an `ArgumentError`.

Both sources act only in the gap. They define no incident field at other points,
so `compute_total_field` does not accept them.

Three functions evaluate the solution at such a source:

| Function | Result |
|---|---|
| `port_current(rwg, I, source)` | Current through the gap in amperes |
| `input_impedance(rwg, I, source)` | Voltage over current in ohms |
| `port_reflection(rwg, I, port)` | Reflection coefficient for the reference impedance `port.impedance` |

The stored impedance is only this reference. It does not load the port.

```julia
# Strip dipole, half a wavelength long at 300 MHz, with a feed line at y = 0.
mesh = make_rect_plate(0.01, 0.5, 2, 24)
rwg = build_rwg(mesh)
feed = findall(1:rwg.nedges) do edge
    all(vertex -> abs(mesh.xyz[2, vertex]) < 1e-9, rwg.evert[:, edge])
end
port = PortExcitation(feed, 1.0 + 0im, 50.0 + 0im)

k = 2pi * 300e6 / 299792458.0
Z = assemble_Z_efie(mesh, rwg, k)
I = solve_forward(Z, assemble_excitation(mesh, rwg, port))
Zin = input_impedance(rwg, I, port)
S11 = port_reflection(rwg, I, port)
```

`make_delta_gap(edge, voltage, gap_length)` works the same way for a feed line
that is a single edge.

Where three or more surfaces meet, for example at the foot of a tab on a ground
plane, several functions belong to the same edge. The gap then lies between the
tab and the other surfaces. List every function at the foot that contains a
triangle of the tab:

```julia
rwg = build_rwg(mesh; allow_junctions=true)
feed = filter(at_foot) do n
    in_tab(rwg.tplus[n]) || in_tab(rwg.tminus[n])
end
```

### Dipoles and loops

`make_dipole` accepts `type=:electric` or `type=:magnetic`. The moment units are
C m for an electric dipole and A m^2 for a magnetic dipole. `orientation` is
validated and stored as source metadata; the complex moment determines the
field.

```julia
dipole = make_dipole(
    Vec3(0.0, 0.0, 0.1),
    CVec3(1.0e-9 + 0im, 0im, 0im),
    Vec3(1.0, 0.0, 0.0),
    :electric,
    1.0e9,
)
v_dipole = assemble_excitation(mesh, rwg, dipole)
```

Dipole and loop fields are singular at their source location. For the right-hand side,
a triangle closer to a dipole, loop, or monopole than three times its own radius is
divided into parts that are small against their distance from the source. The source can
therefore stand at any distance from the metal. A dipole or loop on the metal itself, or
a monopole that lies along it, is an error.

The error of the mesh remains. The fields of a horizontal electric dipole close to the
metal and of the currents below it nearly cancel. To resolve the small remainder, the
triangles there must not be larger than about twice the distance of the dipole.

### Monopoles

With `include_image=true`, the monopole uses a wire-plus-image equivalent for an
infinite PEC ground and returns zero below the source ground plane. With
`include_image=false`, it uses the physical half-wire and radiates into free
space; use that mode when a finite ground plane is explicitly meshed.

```julia
monopole = make_monopole(
    Vec3(0.0, 0.0, 0.0),
    Vec3(0.0, 0.0, 1.0),
    0.075,
    1.0 + 0im,
    1.0e9;
    include_image=false,
)
Einc = monopole_incident_field(observation_point, monopole)
```

Without the image, the current $I(z)=I_0\sin(k(h-z))$ ends at the foot and leaves a point
charge there. If the foot stands on the meshed plate, the plate collects this charge.
Assembly integrates its potential instead of its field, so the foot can stand anywhere on
the plate, also inside a triangle.

The field is the closed form for this current, so it holds at every distance, also next
to the wire.
On the wire itself the function returns zero. Where the waves of a very short
wire or next to the axis cancel, the function repeats the evaluation in higher
precision. `max_exact_work` bounds this work. Its default is rendered from the
source in the [assembly docstrings](exported-assembly-1.md).

### Imported fields

The source function must return a finite three-component vector.

```julia
field(r) = CVec3(exp(-1im * k * r[3]), 0im, 0im)
imported = make_imported_excitation(
    field;
    kind=:electric_field,
    min_quad_order=3,
)
v_imported = assemble_excitation(mesh, rwg, imported)
```

Two interpretations are available:

- `kind=:electric_field` uses `source_func(r)` as the incident electric field.
- `kind=:surface_current_density` applies the local map
  `E_inc(r) = eta_equiv * source_func(r)`.

The surface-current mode is an equivalent-sheet RHS approximation, not a
Green-function radiation solve. If the incident field is available from an
external solver, import it as `kind=:electric_field`.

`min_quad_order` must be from 1 through 112. Assembly selects the smallest
supported rule in `(1, 3, 4, 7, 28, 112)` that is no lower than both the
caller's `quad_order` and `min_quad_order`.

### Pattern feeds

Pattern feeds store complex `Ftheta` and `Fphi` coefficients on strictly
increasing spherical grids. For the package convention,

```math
\mathbf E(\mathbf r)=\frac{e^{-ikR}}{R}
\left(F_\theta\hat{\boldsymbol\theta}+
F_\phi\hat{\boldsymbol\phi}\right).
```

The theta grid must lie in `[0, pi]`. The phi grid must span less than one full
period and must not repeat the endpoint. Both grids need at least two points.
Outside the theta samples the pattern keeps its edge value, and it is
interpolated across the open part of the phi circle. The constructor warns when
the samples leave more than about one step open there. Add samples, or zeros
where the source does not radiate.

```julia
theta_deg = collect(0.0:2.0:180.0)
phi_deg = collect(0.0:5.0:355.0)
Ftheta = zeros(ComplexF64, length(theta_deg), length(phi_deg))
Fphi = zero(Ftheta)

pattern = make_pattern_feed(
    theta_deg,
    phi_deg,
    Ftheta,
    Fphi,
    1.0e9;
    angles_in_degrees=true,
    convention=:exp_plus_iwt,
)
Einc = pattern_feed_field(observation_point, pattern)
```

Use `convention=:exp_minus_iwt` when imported coefficients use the opposite
time convention. The constructor converts angle arrays and coefficient matrices
to owned `Float64` and `ComplexF64` storage. `max_storage_bytes` bounds their raw
payload before allocation.

The pattern-object overload accepts two objects with matching `.x`, `.y`, and
`.U` fields. `make_analytic_dipole_pattern_feed` samples a `DipoleExcitation`
onto a pattern grid, with the phase that belongs to the chosen `phase_center`.
In either case, retain both complex polarizations; a power pattern does not
contain enough phase or polarization information.

The field is undefined at the phase center. `pattern_feed_field` returns the
zero vector there, matching the behavior used during assembly.

### Weighted sources

`MultiExcitation` assembles a complex weighted sum. If `weights` is omitted,
each child has weight `1 + 0im`.

```julia
combined = make_multi_excitation(
    [source, gap],
    ComplexF64[0.7, 0.3],
)
v_combined = assemble_excitation(mesh, rwg, combined)
```

Nested graphs must be acyclic and no deeper than 64 levels. Shared children in
separate branches are allowed. `max_exact_bytes` on `assemble_excitation`
bounds the high-precision accumulator, which is used only if a value leaves the
range of double precision before its weight is applied. Sources that cancel, as
on a plane of symmetry, leave the rounding error of their sum.

## Assembly functions

### `assemble_excitation`

```julia
v = assemble_excitation(
    mesh,
    rwg,
    source;
    quad_order=3,
    max_exact_bytes=536_870_912,
)
```

Supported quadrature orders are 1, 3, 4, 7, 28, and 112, the numbers of points
per triangle. Port and delta-gap models do not use surface quadrature. The function validates that `mesh` and `rwg` match and
that the returned vector is finite.

For closed PEC surfaces, `formulation=:mfie` returns
`v_m = -<f_m, n̂ × H^inc>` and `formulation=:cfie` returns
`cfie_alpha * v^EFIE + (1 - cfie_alpha) * eta0 * v^MFIE`, matching
`assemble_Z_mfie` and `assemble_Z_cfie`. These need the incident magnetic
field, which [`incident_magnetic_field`](@ref) provides for plane waves,
electric and magnetic dipoles, loops, and weighted combinations of them.

### `incident_magnetic_field`

```julia
H = incident_magnetic_field(source, r; eta0=376.730313668)
```

Returns the magnetic field paired with the source's electric field by
`∇ × E = -iωμ₀ H` (`H = k̂ × E/η` for a plane wave).

### `assemble_multiple_excitations`

```julia
V = assemble_multiple_excitations(
    mesh,
    rwg,
    [source_a, source_b];
    quad_order=3,
    max_output_bytes=Sys.free_memory(),
    max_work_bytes=536_870_912,
    max_terms=200_000_000,
)
```

The result has size `rwg.nedges x length(sources)`, with one RHS per column.
The batch path shares cached mesh quadrature between compatible sources.
Resource limits are checked before the dense output and retained quadrature
caches are allocated. They include the additional points on triangles close to
dipoles, loops, and monopoles.

## Total-field compatibility

`compute_total_field` can add incident fields from plane waves, dipoles, loops,
monopoles, pattern feeds, electric-field imports, and weighted combinations of
those models. It rejects ports, delta gaps, and surface-current-density imports
because those models do not define an incident electric field at arbitrary
observation points.

## Source map

| API | Source |
|---|---|
| Source types, constructors, field evaluation, and RHS assembly | `src/assembly/Excitation.jl` |
| Triangle quadrature rules | `src/basis/Quadrature.jl` |
| Total-field support | `src/postprocessing/NearField.jl` |
| Pattern-feed example | `examples/07_pattern_feed.jl` |
