# GroundedEFIE.jl — periodic EFIE for a metasurface at height h above a PEC ground plane.
#
# Image theory for horizontal (coplanar) electric currents above an infinite PEC
# ground: the image of a horizontal current J at height h is -J at depth -h, and its
# associated charge images with the same -1 factor. Hence both the vector- and
# scalar-potential kernels acquire the image with a single -1, so the grounded EFIE
# is obtained from the free-standing one by replacing the scalar Green's function
#
#     G_per(Δρ, 0)  ->  G_grounded(Δρ) = G_per(Δρ, 0) - G_per(Δρ, 2h)
#
# in both the f·f and (∇·f)(∇·f) integrals. The image block uses the full periodic
# Green's function at vertical separation 2h. Triangles closer to the mirror layer
# than their own size are integrated as close neighbors (_correct_close_images!).
#
#   Z_grounded = Z_direct - Z_image
#
# Z_direct is the existing coplanar periodic EFIE; Z_image is assembled below.

export assemble_Z_efie_grounded, assemble_excitation_grounded
export reflection_coefficients_grounded, reflection_coefficient_vectors_grounded

@inline _validated_ground_height(height::Real) =
    _positive_periodic_parameter("ground-plane height", height)

# Mixed-potential EFIE block between the real layer and its mirror image at the
# distance `two_h`, with the full periodic Green's function.
_assemble_periodic_image_block(mesh::TriMesh, rwg::RWGData, k,
                               lattice::PeriodicLattice, two_h::Float64; options...) =
    _assemble_periodic_block(
        mesh, rwg, k, lattice,
        _positive_periodic_parameter("twice the ground-plane height", two_h);
        options...)

"""
    assemble_Z_efie_grounded(mesh, rwg, k, lattice; height, quad_order=3,
                             max_work_bytes=Sys.free_memory(),
                             max_cache_bytes=Sys.free_memory(),
                             max_adjacency_pairs=20_000_000,
                             max_green_terms=20_000_000_000)

Periodic EFIE impedance matrix for a coplanar metasurface a distance `height` (h) above
an infinite PEC ground plane, via image theory:

    Z_grounded = Z_direct - Z_image,

with `Z_direct` the free-standing coplanar periodic EFIE and `Z_image` the interaction
with the mirror currents at depth 2h (full periodic Green's function). Layers that lie
closer to the ground than one triangle size use the integrals for close triangles.

`max_work_bytes` bounds the three simultaneously resident dense matrices.
`max_cache_bytes` bounds each sequential auxiliary cache,
`max_adjacency_pairs` bounds free-space adjacency construction, and
`max_green_terms` bounds the aggregate direct-correction plus image Ewald work.
"""
function assemble_Z_efie_grounded(mesh::TriMesh, rwg::RWGData, k,
                                  lattice::PeriodicLattice; height::Real,
                                  quad_order::Int=3, eta0::Real=376.730313668,
                                  max_work_bytes::Integer=_default_max_dense_payload_bytes(),
                                  max_cache_bytes::Integer=
                                      _default_max_dense_payload_bytes(),
                                  max_adjacency_pairs::Integer=
                                      _DEFAULT_MAX_EFIE_ADJACENCY_PAIRS,
                                  max_green_terms::Integer=
                                      _DEFAULT_MAX_PERIODIC_GREEN_TERMS)
    eta0 = _float64(eta0)
    _validate_mesh_rwg_pair(mesh, rwg)
    work_bytes = _checked_array_payload_bytes(
        ComplexF64, 3, rwg.nedges, rwg.nedges;
        label="grounded EFIE dense work matrices")
    work_limit = _validated_resource_limit("max_work_bytes", max_work_bytes)
    _enforce_payload_limit(
        work_bytes, work_limit,
        "grounded EFIE dense work matrices", "max_work_bytes")
    cache_limit = _validated_resource_limit(
        "max_cache_bytes", max_cache_bytes)
    adjacency_limit = _validated_nonnegative_resource_limit(
        "max_adjacency_pairs", max_adjacency_pairs)
    green_limit = _validated_resource_limit(
        "max_green_terms", max_green_terms)
    tri_quad_rule(quad_order)

    kw = _validated_lattice_wavenumber(k, lattice)
    _validated_efie_prefactors(kw, eta0)
    h = _validated_ground_height(height)
    two_h = _positive_periodic_parameter("twice the ground-plane height", 2 * h)

    # The direct correction and the image block share the limit of the Ewald work.
    # Check both before either dense matrix is built.
    _, periodic_weights = tri_quad_rule(quad_order)
    Nq = length(periodic_weights)
    Nt = ntriangles(mesh)
    Tcoef = promote_type(eltype(rwg.coeff_plus), eltype(rwg.coeff_minus))
    TVec = SVector{3,Tcoef}
    ntasks = max(1, min(Threads.nthreads(), Nt))
    _enforce_periodic_efie_cache_limit(_periodic_efie_cache_bytes(
        rwg.nedges, Nt, Nq, ntasks, 0, Tcoef, TVec), cache_limit)
    incidence = _build_periodic_triangle_incidence(rwg, Nt)
    symmetric = _periodic_correction_is_symmetric(rwg, lattice)
    if incidence.active_triangles > 0
        green_terms = sum((0.0, two_h)) do depth
            images, orders = _periodic_images_and_orders(mesh, lattice, depth)
            _enforce_periodic_efie_cache_limit(_periodic_efie_cache_bytes(
                rwg.nedges, Nt, Nq, ntasks, incidence.max_incident, Tcoef, TVec;
                image_count=length(images), order_count=length(orders)), cache_limit)
            BigInt(_periodic_efie_green_terms(
                incidence.active_triangles, Nq, length(images), length(orders),
                symmetric))
        end
        green_terms <= green_limit ||
            throw(ArgumentError(
                "grounded EFIE assembly requires $green_terms Green-series " *
                "terms, exceeding max_green_terms=$green_limit"))
    end

    Z_direct = assemble_Z_efie_periodic(
        mesh, rwg, kw, lattice;
        quad_order=quad_order, eta0=eta0,
        max_work_bytes=work_limit,
        max_cache_bytes=cache_limit,
        max_adjacency_pairs=adjacency_limit,
        max_green_terms=green_limit)
    Z_image = _assemble_periodic_image_block(mesh, rwg, kw, lattice, two_h;
                                             quad_order=quad_order, eta0=eta0,
                                             max_cache_bytes=cache_limit,
                                             max_green_terms=green_limit)
    Z_grounded = Z_direct - Z_image
    _correct_close_images!(Z_grounded, mesh, rwg, kw, lattice;
                           depth=two_h, weight=-1,
                           quad_order=quad_order, eta0=eta0,
                           max_cache_bytes=cache_limit,
                           max_adjacency_pairs=adjacency_limit)
    all(isfinite, Z_grounded) ||
        throw(OverflowError(
            "grounded EFIE matrix contains entries outside the " *
            "representable ComplexF64 range"))
    return Z_grounded
end

# Incident vertical wavenumber of the specular order (= k cosθ_inc).
@inline function _kz_inc(k, lattice)
    magnitude, propagating = _periodic_longitudinal_magnitude(
        Float64(k), lattice.kx_bloch, lattice.ky_bloch,
        "incident longitudinal wavevector")
    (propagating || iszero(magnitude)) ||
        throw(ArgumentError(
            "incident Bloch wavevector ($(lattice.kx_bloch), " *
            "$(lattice.ky_bloch)) exceeds k=$k"))
    return magnitude
end

@noinline function _grounded_round_trip_phase_exact(
    vertical_wavenumber::Float64,
    height::Float64,
)
    return setprecision(BigFloat, _PERIODIC_RWG_PHASE_FALLBACK_PRECISION) do
        ComplexF64(cis(
            -2BigFloat(vertical_wavenumber) * BigFloat(height)))
    end
end

@inline function _grounded_round_trip_phase(
    vertical_wavenumber::Float64,
    height::Float64,
)
    product_hi = vertical_wavenumber * height
    if isfinite(product_hi)
        product_lo = fma(vertical_wavenumber, height, -product_hi)
        if isfinite(product_lo)
            reduced = rem2pi(
                2rem2pi(product_hi, RoundNearest) +
                2rem2pi(product_lo, RoundNearest),
                RoundNearest,
            )
            phase = cis(-reduced)
            isfinite(real(phase)) && isfinite(imag(phase)) &&
                return ComplexF64(phase)
        end
    end
    return _grounded_round_trip_phase_exact(vertical_wavenumber, height)
end

@noinline function _grounded_interference_factor_exact(
    vertical_wavenumber::Float64,
    height::Float64,
)
    return setprecision(BigFloat, _PERIODIC_RWG_PHASE_FALLBACK_PRECISION) do
        ComplexF64(-expm1(Complex{BigFloat}(
            0,
            -2BigFloat(vertical_wavenumber) * BigFloat(height),
        )))
    end
end

@inline function _grounded_interference_factor_state(
    vertical_wavenumber::Float64,
    height::Float64,
)
    iszero(vertical_wavenumber) &&
        return zero(ComplexF64), false
    phase = _grounded_round_trip_phase(vertical_wavenumber, height)
    factor = one(ComplexF64) - phase
    requires_primitive = _scaled_sum_requires_exact(
        one(ComplexF64), -phase, factor)
    factor = requires_primitive ?
        _grounded_interference_factor_exact(
            vertical_wavenumber, height) : factor
    return factor, requires_primitive
end

@inline function _grounded_interference_factor(
    vertical_wavenumber::Float64,
    height::Float64,
)
    factor, _ = _grounded_interference_factor_state(
        vertical_wavenumber, height)
    return factor
end

@noinline function _grounded_excitation_product_exact(
    vertical_wavenumber::Float64,
    height::Float64,
    incident::ComplexF64,
    index,
)
    return setprecision(BigFloat, _PERIODIC_RWG_PHASE_FALLBACK_PRECISION) do
        factor = -expm1(Complex{BigFloat}(
            0,
            -2BigFloat(vertical_wavenumber) * BigFloat(height),
        ))
        value = factor * Complex{BigFloat}(incident)
        _local_mass_convert_bigfloat(
            ComplexF64, value, "grounded excitation", index)
    end
end

@noinline function _grounded_reflection_component_exact(
    current::ComplexF64,
    vertical_wavenumber::Float64,
    height::Float64,
    background_phase::ComplexF64,
    background_projection::ComplexF64,
    index,
)
    return setprecision(BigFloat, _PERIODIC_RWG_PHASE_FALLBACK_PRECISION) do
        factor = -expm1(Complex{BigFloat}(
            0,
            -2BigFloat(vertical_wavenumber) * BigFloat(height),
        ))
        value = Complex{BigFloat}(current) * factor -
                Complex{BigFloat}(background_phase) *
                Complex{BigFloat}(background_projection)
        _local_mass_convert_bigfloat(
            ComplexF64, value, "grounded reflection coefficient", index)
    end
end

@inline function _grounded_reflection_component(
    current::ComplexF64,
    factor::ComplexF64,
    factor_requires_primitive::Bool,
    vertical_wavenumber::Float64,
    height::Float64,
    background_phase::ComplexF64,
    background_projection::ComplexF64,
    index,
)
    image = current * factor
    background = background_phase * background_projection
    value = image - background
    requires_exact =
        factor_requires_primitive ||
        !isfinite(value) ||
        _source_product_requires_exact(current, factor, image) ||
        _source_product_requires_exact(
            background_phase, background_projection, background) ||
        _scaled_sum_requires_exact(image, -background, value)
    return requires_exact ?
        _grounded_reflection_component_exact(
            current,
            vertical_wavenumber,
            height,
            background_phase,
            background_projection,
            index,
        ) : value
end

function _validated_grounded_plane_wave(
        pw,
        k::Float64,
        lattice::PeriodicLattice)
    pw isa PlaneWaveExcitation ||
        throw(ArgumentError(
            "assemble_excitation_grounded requires a PlaneWaveExcitation; " *
            "got $(typeof(pw)). Use assemble_excitation for other source models."))
    _validate_plane_wave_wavenumber(
        pw, k, "assemble_excitation_grounded")

    vertical_wavenumber = _kz_inc(k, lattice)
    expected = Vec3(
        lattice.kx_bloch,
        lattice.ky_bloch,
        -vertical_wavenumber,
    )
    normalized_actual = pw.k_vec / k
    normalized_expected = expected / k
    @inbounds for component in 1:3
        isapprox(
            normalized_actual[component],
            normalized_expected[component];
            rtol=0.0,
            atol=1e-8,
        ) || throw(ArgumentError(
            "assemble_excitation_grounded plane-wave k_vec=$(pw.k_vec) " *
            "does not match the lattice's down-going incident wavevector " *
            "$expected. Rebuild the plane wave from the lattice incidence " *
            "angles and wavenumber."))
    end
    return vertical_wavenumber
end

"""
    assemble_excitation_grounded(mesh, rwg, pw, k, lattice; height, quad_order=3)

Excitation vector for the grounded problem: the metasurface is illuminated by the
incident plane wave plus its bare-ground reflection. The ground lies at the distance
`height` below the metal, whatever the `z` coordinate of the mesh. For either
polarization, the total tangential drive is the one of the plane wave times
`(1 - exp(-2i kz_inc h))`, where `kz_inc` is the incident vertical wavenumber. `pw`
must be a down-going `PlaneWaveExcitation` whose wavevector matches the wavenumber and
Bloch components stored in `lattice`.
"""
function assemble_excitation_grounded(mesh::TriMesh, rwg::RWGData, pw, k,
                                      lattice::PeriodicLattice; height::Real, quad_order::Int=3)
    _validate_mesh_rwg_pair(mesh, rwg)
    kw = _validated_lattice_wavenumber(k, lattice)
    h = _validated_ground_height(height)
    vertical_wavenumber = _validated_grounded_plane_wave(pw, kw, lattice)
    v_inc = assemble_excitation(mesh, rwg, pw; quad_order=quad_order)
    factor, factor_requires_primitive =
        _grounded_interference_factor_state(vertical_wavenumber, h)
    v_grounded = similar(v_inc)
    @inbounds for index in eachindex(v_inc)
        v_grounded[index] = factor_requires_primitive ?
            _grounded_excitation_product_exact(
                vertical_wavenumber, h, v_inc[index], index) :
            _checked_number_product(
                ComplexF64,
                factor,
                v_inc[index],
                "grounded excitation",
                index,
            )
    end
    all(isfinite, v_grounded) ||
        throw(OverflowError(
            "grounded excitation contains entries outside the " *
            "representable ComplexF64 range"))
    return v_grounded
end

"""
    reflection_coefficients_grounded(mesh, rwg, I, k, lattice; height, kwargs...)

Floquet reflection coefficients for a metasurface a height `h` above a PEC ground.
Adds the image-current contribution and the bare-ground specular background to the
free-standing per-mode coefficients:

    R_mn^grounded = R_mn^cur (1 - e^{-2i kz_mn h}) - δ_{mn,(0,0)} e^{-2i kz_inc h}.

The amplitudes hold at the plane of the metal. Its `z` coordinate does not matter, because
`height` alone sets the distance to the ground.

Limits: an empty cell gives the bare-ground R_00 = -e^{-2i kz_inc h} (|R|=1); a full PEC
sheet gives R_00 = -1 for any h. Both hold for every angle and polarization.
"""
function reflection_coefficients_grounded(mesh::TriMesh, rwg::RWGData, I, k,
                                          lattice::PeriodicLattice; height::Real, kwargs...)
    _validate_mesh_rwg_pair(mesh, rwg)
    kw = _validated_lattice_wavenumber(k, lattice)
    h = _validated_ground_height(height)
    modes, R_cur = reflection_coefficients(mesh, rwg, I, kw, lattice; kwargs...)
    kzi = _kz_inc(kw, lattice)
    R_g = similar(R_cur)
    background_phase = _grounded_round_trip_phase(kzi, h)
    for (i, m) in enumerate(modes)
        # Use real(m.kz): evanescent orders store kz = i·β (positive imaginary), so
        # exp(-2im·kz·h) = exp(2βh) overflows and 0·Inf = NaN (R_cur is 0 there).
        # The image phase delay is governed by the real vertical wavenumber; this
        # matches reflection_coefficient_vectors_grounded.
        vertical_wavenumber = real(m.kz)
        factor, factor_requires_primitive =
            _grounded_interference_factor_state(
                vertical_wavenumber, h)
        background_projection = m.m == 0 && m.n == 0 ?
            one(ComplexF64) : zero(ComplexF64)
        R_g[i] = _grounded_reflection_component(
            R_cur[i],
            factor,
            factor_requires_primitive,
            vertical_wavenumber,
            h,
            background_phase,
            background_projection,
            i,
        )
    end
    all(isfinite, R_g) ||
        throw(OverflowError(
            "grounded reflection coefficients contain values outside the " *
            "representable ComplexF64 range"))
    return modes, R_g
end

"""
    reflection_coefficient_vectors_grounded(mesh, rwg, I, k, lattice; height, kwargs...)

Full vector Floquet reflection amplitudes for a grounded metasurface. This is
the energy-budget counterpart to `reflection_coefficients_grounded`: it retains
both transverse polarizations in every propagating order before applying the
image-current phase factor and bare-ground background. `pol` is the polarization
of the incident wave, as in `reflection_coefficients`.
"""
function reflection_coefficient_vectors_grounded(mesh::TriMesh, rwg::RWGData, I, k,
                                                 lattice::PeriodicLattice; height::Real,
                                                 pol::SVector{3,Float64}=SVector(1.0, 0.0, 0.0),
                                                 kwargs...)
    _validate_mesh_rwg_pair(mesh, rwg)
    kw = _validated_lattice_wavenumber(k, lattice)
    h = _validated_ground_height(height)
    kzi = _kz_inc(kw, lattice)
    # The bare ground returns the mirror image of the incident polarization.
    pol_ground = _mirrored(_incident_polarization(
        pol, lattice.kx_bloch, lattice.ky_bloch, kzi, kw))
    modes, R_cur = reflection_coefficient_vectors(mesh, rwg, I, kw, lattice; kwargs...)
    R_g = similar(R_cur)
    background_phase = _grounded_round_trip_phase(kzi, h)
    for (i, m) in enumerate(modes)
        vertical_wavenumber = real(m.kz)
        factor, factor_requires_primitive =
            _grounded_interference_factor_state(
                vertical_wavenumber, h)
        specular = m.m == 0 && m.n == 0
        R_g[i] = CVec3(ntuple(component ->
            _grounded_reflection_component(
                R_cur[i][component],
                factor,
                factor_requires_primitive,
                vertical_wavenumber,
                h,
                background_phase,
                specular ? ComplexF64(pol_ground[component]) : zero(ComplexF64),
                (i, component),
            ), 3))
    end
    all(vector -> all(isfinite, vector), R_g) ||
        throw(OverflowError(
            "grounded reflection vectors contain values outside the " *
            "representable ComplexF64 range"))
    return modes, R_g
end
