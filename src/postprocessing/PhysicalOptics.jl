# PhysicalOptics.jl — Physical Optics (PO) high-frequency RCS solver
#
# Computes scattered far-field and bistatic RCS using the PO approximation:
#   Illuminated face: J_s = 2(n̂ × H_inc)
#   Shadow face:      J_s = 0
#
# Works directly on triangle meshes — no RWG basis functions needed.
# The phase is linear on each triangle, and its integral is exact.

export POResult, solve_po

const _PO_PHASE_FALLBACK_PRECISION = 4352
const _DEFAULT_MAX_PO_WORK_BYTES = 512 * 1024 * 1024

function _po_work_bytes(Nt::Int, Nv::Int, direction_count::Int)
    # Raw arrays owned by solve_po. `POResult` keeps E_ff, J_s, and illuminated. The
    # corners and weights of the lit triangles and the scaled vertices are workspaces,
    # and each thread has the phases of all vertices for one direction.
    total = BigInt(sizeof(NTuple{3,Int}) + sizeof(Vec3) + sizeof(CVec3) + sizeof(Bool)) * Nt
    total += (BigInt(sizeof(Int) + sizeof(Vec3)) + BigInt(
        sizeof(Float64) + sizeof(ComplexF64)) * Threads.nthreads()) * Nv
    total += BigInt(3 * sizeof(ComplexF64)) * direction_count
    total <= typemax(Int) ||
        throw(ArgumentError("PO raw-workspace estimate overflows Int"))
    return Int(total)
end

function _preflight_po_work(
        Nt::Int, Nv::Int, direction_count::Int, max_work_bytes::Integer)
    return _enforce_payload_limit(
        _po_work_bytes(Nt, Nv, direction_count), max_work_bytes,
        "PO output and workspace", "max_work_bytes")
end

@noinline function _po_surface_current_exact(
    amplitude::Float64,
    impedance::Float64,
    direction::Vec3,
    phase::ComplexF64,
    triangle::Int,
)
    return setprecision(BigFloat, _PO_PHASE_FALLBACK_PRECISION) do
        scale = 2 * BigFloat(amplitude) / BigFloat(impedance)
        phase_big = Complex{BigFloat}(phase)
        return CVec3(ntuple(component -> begin
            value = ComplexF64(
                scale * BigFloat(direction[component]) * phase_big)
            isfinite(value) ||
                throw(OverflowError(
                    "PO surface current is outside the ComplexF64 range " *
                    "on triangle $triangle"))
            value
        end, 3))
    end
end

@inline function _po_surface_current(
        amplitude::Float64,
        impedance::Float64,
        direction::Vec3,
        phase::ComplexF64,
        triangle::Int)
    (_ieee_dense_extreme_factor(amplitude, Float64) ||
     _ieee_dense_extreme_factor(impedance, Float64)) &&
        return _po_surface_current_exact(
            amplitude, impedance, direction, phase, triangle)
    scale = (2.0 * amplitude) / impedance
    value = CVec3(complex.(scale * direction * phase))
    all(isfinite, value) && return value
    return _po_surface_current_exact(
        amplitude, impedance, direction, phase, triangle)
end

"""
    POResult

Result from the PO solver containing far-field, surface currents,
illumination mask, and problem metadata.
"""
struct POResult
    E_ff::Matrix{ComplexF64}     # (3, NΩ) scattered far-field
    J_s::Vector{CVec3}           # (Nt,) PO surface current per triangle centroid
    illuminated::BitVector       # (Nt,) which triangles are illuminated
    grid::SphGrid
    freq_hz::Float64
    k::Float64
end

function _validate_po_inputs(grid::SphGrid, freq_hz::Real,
                             excitation::PlaneWaveExcitation,
                             c0::Float64, eta0::Float64)
    NΩ = _validate_sph_grid(grid)
    isfinite(freq_hz) && freq_hz > 0 ||
        throw(ArgumentError(
            "freq_hz must be finite and positive, got $freq_hz"))
    isfinite(c0) && c0 > 0 ||
        throw(ArgumentError("c0 must be finite and positive, got $c0"))
    isfinite(eta0) && eta0 > 0 ||
        throw(ArgumentError(
            "eta0 must be finite and positive, got $eta0"))
    plane_wave_geometry =
        _validate_plane_wave_excitation_geometry(excitation)
    k_norm = plane_wave_geometry.magnitude

    frequency = Float64(freq_hz)
    isfinite(frequency) && frequency > 0 ||
        throw(ArgumentError(
            "freq_hz must be representable as a finite positive Float64, got $freq_hz"))
    k = _frequency_to_wavenumber(
        frequency, c0, "Physical Optics wavenumber")
    isapprox(k_norm, k; rtol=1e-8, atol=0.0) ||
        throw(ArgumentError(
            "plane-wave |k_vec|=$k_norm does not match 2π*freq_hz/c0=$k"))

    return NΩ, frequency, k, plane_wave_geometry.direction
end

# ─── Integral of a linear phase over a triangle ───

# sin(x)/x for half the difference of two phases. `sine` is sin(x) from their factors.
@inline function _phase_sinc(x::Float64, sine::Float64)
    abs(x) < 0.125 || return sine / x
    return evalpoly(x * x, (1.0, -1 / 6, 1 / 120, -1 / 5040, 1 / 362_880, -1 / 39_916_800))
end

const _PHASE_SERIES_WIDTH = 0.5
const _PHASE_SERIES_COEFFICIENTS = ntuple(n -> 2 / factorial(n + 2), 12)

# Mean of exp(iφ) over a triangle, for the values `a`, `b`, `c` of the linear phase φ at
# its corners and the factors `ha = cis(a / 2)`, `hb`, and `hc`. It is -2 times the second
# divided difference of exp(ix) at a, b, and c.
@inline function _triangle_phase_mean(
        a::Float64, b::Float64, c::Float64,
        ha::ComplexF64, hb::ComplexF64, hc::ComplexF64)
    # Let a and c be the two values farthest apart.
    ab, bc, ca = abs(a - b), abs(b - c), abs(c - a)
    if ab > ca && ab >= bc
        b, c, hb, hc = c, b, hc, hb
    elseif bc > ca
        a, b, ha, hb = b, a, hb, ha
    end
    width = a - c
    abs(width) < _PHASE_SERIES_WIDTH && return ha * hc * _phase_mean_series(a, b, c)
    along_ab = (ha * hb) * _phase_sinc((a - b) / 2, imag(ha * conj(hb)))
    along_bc = (hb * hc) * _phase_sinc((b - c) / 2, imag(hb * conj(hc)))
    difference = along_ab - along_bc
    scale = 2 / width
    return complex(scale * imag(difference), -scale * real(difference))
end

# The mean for nearly equal phases, divided by exp(i(a + c)/2). The integral of a power of
# the phase over a triangle is a complete homogeneous polynomial h_n of the corner values.
# For the values d, -d, and e it follows from h_n = e h_{n-1} + d^n, with d^n only for even n.
@inline function _phase_mean_series(a::Float64, b::Float64, c::Float64)
    square = ((a - c) / 2)^2
    middle = ((b - a) + (b - c)) / 2
    moment = power = sign = real_sum = 1.0
    imag_sum = 0.0
    for order in 1:2:11
        moment *= middle
        imag_sum += sign * _PHASE_SERIES_COEFFICIENTS[order] * moment
        power *= square
        moment = middle * moment + power
        sign = -sign
        real_sum += sign * _PHASE_SERIES_COEFFICIENTS[order + 1] * moment
    end
    return complex(real_sum, imag_sum)
end

# Center of a mesh and the power of two near its size. In these units, all phases and
# products are ordinary numbers for a body of any size at any distance.
function _body_frame(mesh::TriMesh)
    ranges = ntuple(axis -> extrema(view(mesh.xyz, axis, :)), 3)
    center = Vec3(map(((low, high),) -> low / 2 + high / 2, ranges))
    half_size = maximum(((low, high),) -> high / 2 - low / 2, ranges)
    return center, exponent(half_size)
end

# The wavenumber in the units of `_body_frame`
function _body_wavenumber(k::Float64, shift::Int)
    scaled = ldexp(k, shift)
    scaled < 2.0^40 ||
        throw(ArgumentError(
            "the body measures more than 10^11 wavelengths, so its phases cannot be resolved"))
    return scaled
end

# `field * amplitude * 2^shift`, where only the complete product has to be in range
@inline function _scaled_field(field::CVec3, amplitude::Float64, shift::Int)
    iszero(amplitude) && return zero(CVec3)
    factor, power = significand(amplitude), exponent(amplitude) + shift
    return map(value -> _shifted(factor * value, power), field)
end

# Call `run` for ranges that together hold all directions. Every direction is a sum of
# its own, so large problems use all threads. Threads allocate, so small ones do not.
function _divide_directions(run::F, count::Int, terms_per_direction::Int) where {F}
    tasks = BigInt(count) * terms_per_direction > 100_000 ?
        min(Threads.nthreads(), count) : 1
    tasks == 1 && return run(1:count)
    Threads.@threads for task in 1:tasks
        run((task - 1) * count ÷ tasks + 1:task * count ÷ tasks)
    end
    return nothing
end

# A face within this angle of edge-on counts as exactly edge-on, and an edge-on
# face is lit. Otherwise the rounding of the wave direction and of the vertices,
# also those of single-precision mesh files, would decide which sides of a box
# carry current.
const _GRAZING_ANGLE = 1e-6

@inline function _grazing_cosine(k_hat::Vec3, n_hat::Vec3)
    value = dot(k_hat, n_hat)
    return abs(value) <= _GRAZING_ANGLE ? 0.0 : value
end

@inline _faces_source(k_hat::Vec3, n_hat::Vec3) =
    _grazing_cosine(k_hat, n_hat) <= 0.0

# Sum of `weights`, times the mean of the phase factor, over all lit triangles for one
# direction. `phases` and `factors` are workspaces for the vertices.
function _po_direction_sum!(
        phases::Vector{Float64}, factors::Vector{ComplexF64}, k::Float64, delta_k::Vec3,
        vertices::Vector{Vec3}, corners::Vector{NTuple{3,Int}}, weights::Vector{Vec3})
    @inbounds for vertex in eachindex(vertices, phases, factors)
        phase = k * dot(delta_k, vertices[vertex])
        phases[vertex] = phase
        factors[vertex] = cis(phase / 2)
    end
    total = zero(CVec3)
    @inbounds for t in eachindex(corners, weights)
        i, j, l = corners[t]
        total += weights[t] * _triangle_phase_mean(
            phases[i], phases[j], phases[l], factors[i], factors[j], factors[l])
    end
    return total
end

"""
    solve_po(mesh, freq_hz, excitation; grid, c0=299792458.0, eta0=376.730313668)

Compute the Physical Optics scattered far-field for a PEC body.

# Arguments
- `mesh::TriMesh`: triangle mesh of the scatterer
- `freq_hz`: frequency in Hz
- `excitation::PlaneWaveExcitation`: incident plane wave
- `grid::SphGrid`: spherical observation grid (default: 36×72)
- `c0, eta0`: physical constants
- `max_work_bytes=536_870_912`: positive raw-payload ceiling for retained
  outputs and construction workspaces; checked before solver-owned arrays

# Returns
`POResult` with far-field `E_ff`, surface currents `J_s`, illumination mask, etc.

# Physics
For a plane wave E_inc = E₀ pol exp(-jk·r), the PO surface current on
illuminated faces is J_s = 2(n̂ × H_inc), where H_inc = (k̂ × E_inc)/η₀. A
triangle is illuminated from the side of its normal only, or when it is edge-on
within 1e-6 rad. Point the normals of a body outward and those of an open sheet
toward the source.
The scattered far-field is computed using the analytical phase integral
over each triangle (exact for the linear phase exp(jk δk·r')).
"""
function solve_po(mesh::TriMesh, freq_hz::Real, excitation::PlaneWaveExcitation;
                  grid::SphGrid=make_sph_grid(36, 72),
                  c0::Real=299792458.0,
                  eta0::Real=376.730313668,
                  max_work_bytes::Integer=_DEFAULT_MAX_PO_WORK_BYTES)
    c0, eta0 = map(_float64, (c0, eta0))
    NΩ, frequency, k, k_hat =
        _validate_po_inputs(grid, freq_hz, excitation, c0, eta0)
    assert_mesh_quality(
        mesh; allow_boundary=true, require_closed=false, check_contacts=false)
    Nt = ntriangles(mesh)
    Nv = nvertices(mesh)
    _preflight_po_work(Nt, Nv, NΩ, max_work_bytes)
    k_vec = excitation.k_vec
    E0 = excitation.E0
    pol = excitation.pol
    center, shift = _body_frame(mesh)
    body_k = _body_wavenumber(k, shift)

    # H_inc polarization direction: (k̂ × pol)
    h_pol = cross(k_hat, Vec3(pol))

    # ─── Phase 1: Determine illumination and PO surface currents ───
    illuminated = falses(Nt)
    J_s = zeros(CVec3, Nt)
    # The lit triangles: corners, and current direction V_t = n̂ × (k̂ × pol) times area
    corners = NTuple{3,Int}[]
    weights = Vec3[]
    vertices = Vec3[]
    vertex_number = zeros(Int, Nv)

    for t in 1:Nt
        # Lit from the side of the normal, or edge-on.
        n_hat = triangle_normal(mesh, t)
        _faces_source(k_hat, n_hat) || continue
        illuminated[t] = true
        V_t = cross(n_hat, h_pol)
        phase = _source_phase(
            1.0, k_vec, triangle_center(mesh, t), -1.0, "PO incident field")
        J_s[t] = _po_surface_current(E0, eta0, V_t, phase, t)

        numbers = ntuple(3) do corner
            vertex = mesh.tri[corner, t]
            if iszero(vertex_number[vertex])
                push!(vertices, ldexp.(_mesh_vertex(mesh, vertex) - center, -shift))
                vertex_number[vertex] = length(vertices)
            end
            vertex_number[vertex]
        end
        first, second, third = vertices[numbers[1]], vertices[numbers[2]], vertices[numbers[3]]
        push!(corners, numbers)
        push!(weights, V_t * (norm(cross(second - first, third - first)) / 2))
    end
    any(illuminated) || @warn "solve_po: no triangle faces the source, so " *
        "the scattered field is zero. Turn the normals of a sheet toward " *
        "the source."

    # ─── Phase 2: Far-field integration ───
    # E_scat(r̂) = (+jk E₀ / 2π) r̂ × (r̂ × Σ_t V_t I_t)
    # where I_t = ∫_t exp(jk(r̂ - k̂)·r') dS'.
    # The +jk sign matches the package far-field convention E∞ = +jkη₀/(4π) r̂×(r̂×N)
    # (FarField.radiation_vectors, validated against the near-field propagator), so
    # po.E_ff can be combined coherently with MoM/PTD fields; RCS = |E|² is unchanged.
    # The phase of the center is a factor of its own, so distance costs no digits.
    incident_phase = _source_directional_phase(
        k, k_vec, k_hat, center, -1.0, "PO incident phase")
    E_ff = zeros(ComplexF64, 3, NΩ)
    _divide_directions(NΩ, length(corners)) do directions
        phases = Vector{Float64}(undef, length(vertices))
        factors = Vector{ComplexF64}(undef, length(vertices))
        for q in directions
            supplied = Vec3(grid.rhat[1, q], grid.rhat[2, q], grid.rhat[3, q])
            r_hat = _validated_farfield_direction(supplied)
            total = _po_direction_sum!(
                phases, factors, body_k, r_hat - k_hat, vertices, corners, weights)
            center_phase = incident_phase * _source_directional_phase(
                k, supplied, r_hat, center, 1.0, "PO scattered phase")
            # The double cross product keeps an exact null along the current.
            transverse = cross(r_hat, cross(r_hat, total)) / sum(abs2, r_hat)
            E_ff[1, q], E_ff[2, q], E_ff[3, q] = _scaled_field(
                CVec3((1im * body_k / 2π * center_phase) * transverse), E0, shift)
        end
    end
    all(isfinite, E_ff) ||
        throw(OverflowError("PO far field is outside the ComplexF64 range"))

    return POResult(E_ff, J_s, illuminated, grid, frequency, k)
end
