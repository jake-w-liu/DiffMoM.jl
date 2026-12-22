# SurfaceIE3D.jl -- Dense dielectric surface integral equations
#
# This file implements closed-surface PMCHWT and Muller block systems using RWG
# electric and magnetic equivalent surface currents. The electric-current EFIE
# blocks of PMCHWT reuse the package's singularity-treated EFIE assembly. The
# magnetic field K operator reuses the triangle-pair blocks of the MFIE with a
# different test vector (MFIE.jl). Touching and close pairs take the part of the
# source integral that is not smooth in closed form and a graded outer rule. The
# Muller equations are tested with f x n, and their T operators act on the
# difference of the two regions, which is integrated at the end of this file.

export DielectricMedium3D, DielectricSIEResult3D
export dielectric_medium_3d, assemble_magnetic_field_operator_3d
export MatrixFreeMagneticFieldOperator3D, MatrixFreeDielectricSIE3D
export matrixfree_magnetic_field_operator_3d, matrixfree_dielectric_sie_operator_3d
export assemble_dielectric_sie_rhs_3d, assemble_dielectric_sie_3d
export assemble_pmchwt_3d, assemble_muller_3d, solve_dielectric_sie_3d
export farfield_dielectric_sie_3d, scattered_fields_dielectric_sie_3d
export interior_fields_dielectric_sie_3d, absorbed_power_dielectric_sie_3d

"""
    DielectricMedium3D

Homogeneous medium with relative permittivity `eps_r`, relative permeability
`mu_r`, wavenumber `k`, and wave impedance `eta`. Create it with
[`dielectric_medium_3d`](@ref).
"""
struct DielectricMedium3D
    eps_r::ComplexF64
    mu_r::ComplexF64
    k::ComplexF64
    eta::ComplexF64
end

"""
    DielectricSIEResult3D

Result of [`solve_dielectric_sie_3d`](@ref). `J` and `M` are the coefficients of
the electric and magnetic surface currents. `A` is the system matrix or its
matrix-free operator, and `rhs` is the right-hand side. `A_LU` holds the
factorization of a direct solution and `stats` the statistics of GMRES; the other
one is `nothing`. `exterior` and `interior` describe the two media.
"""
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

"""
    MatrixFreeMagneticFieldOperator3D

Matrix-free form of the operator `K` of
[`assemble_magnetic_field_operator_3d`](@ref), built by
[`matrixfree_magnetic_field_operator_3d`](@ref).
"""
struct MatrixFreeMagneticFieldOperator3D{
        TRWG<:RWGData} <: AbstractMatrix{ComplexF64}
    mesh::TriMesh
    rwg::TRWG
    k::ComplexF64
    wq::Vector{Float64}
    pts::Vector{Vector{Vec3}}
    areas::Vector{Float64}
    wq_hi::Vector{Float64}
    pts_hi::Vector{Vector{Vec3}}
    areas_hi::Vector{Float64}
    near_pairs::TriangleAdjacency      # pairs that share a vertex
    cache::MFIEApplyCache              # owns the arrays above
end

function MatrixFreeMagneticFieldOperator3D(
        cache::MFIEApplyCache, rwg::RWGData, near_pairs::TriangleAdjacency)
    return MatrixFreeMagneticFieldOperator3D(
        cache.mesh, rwg, cache.k, cache.wq, cache.pts, cache.areas,
        cache.wq_hi, cache.pts_hi, cache.areas, near_pairs, cache)
end

# Matches the exact ComplexF64 row-reduction bound used by the matrix-free
# EFIE primitive. Only overflow, loss of small products and ill-conditioned
# finite reductions enter this path.
const _MFIE_MATVEC_FALLBACK_PRECISION_3D = 4352
const _DEFAULT_MAX_SURFACE_NEAR_PAIRS_3D = 20_000_000
const _SURFACE_EMPTY_VECTOR_BYTES_3D = Base.summarysize(Vec3[])

# Data of the product A [J; M]. The parts of close triangle pairs are kept as 2-by-2
# blocks that give E and H of a row from J and M of a column. All other pairs follow
# from the fields of the currents at the quadrature points, with one Green function
# per region for each pair of points.
struct _DielectricSIEProduct3D
    near::SparseMatrixCSC{SMatrix{2,2,ComplexF64,4},Int}
    # The test functions are f × n instead of f, and ∇G acts on div J and div M.
    second_kind::Bool
    # For each region the factors of G in E from J, E from div J, H from M and
    # H from div M, then the factors of ∇G × M in E and of ∇G × J in H.
    weights::NTuple{2,SVector{6,ComplexF64}}
    wavenumbers::NTuple{2,ComplexF64}
    # Workspaces
    input::Vector{SVector{2,ComplexF64}}
    output::Vector{SVector{2,ComplexF64}}
    currents::Vector{SVector{8,ComplexF64}}    # J, div J, M and div M at the points
    fields::Vector{SMatrix{2,3,ComplexF64,6}}  # tested E and H on each triangle
end

"""
    MatrixFreeDielectricSIE3D

Matrix-free form of the system matrix of [`assemble_dielectric_sie_3d`](@ref)
for the stacked coefficients `[J; M]`, built by
[`matrixfree_dielectric_sie_operator_3d`](@ref).
"""
mutable struct MatrixFreeDielectricSIE3D{
        TZe<:MatrixFreeEFIEOperator,
        TZh<:MatrixFreeEFIEOperator,
        TK<:MatrixFreeMagneticFieldOperator3D,
        TG<:AbstractMatrix{ComplexF64}} <: AbstractMatrix{ComplexF64}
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
    # Overlap <f_m x n, n x f_n> of the Muller equations, from the half jump that the
    # PV K operator omits. c_g_e/c_g_h are its coefficients in the E-/H-rows. For
    # PMCHWT they are zero, because the half jumps of the two regions cancel.
    Gram::TG
    c_g_e::ComplexF64
    c_g_h::ComplexF64
    work_J::Vector{ComplexF64}
    work_M::Vector{ComplexF64}
    tmp1::Vector{ComplexF64}
    tmp2::Vector{ComplexF64}
    tmp3::Vector{ComplexF64}
    tmp4::Vector{ComplexF64}
    row_sizes::Vector{Float64}   # workspace of the K products
    # `nothing` if the numbers are so large or small that the product needs the
    # region operators, which guard each entry
    product::Union{Nothing,_DielectricSIEProduct3D}
    work_lock::ReentrantLock
end

function MatrixFreeDielectricSIE3D(
        formulation::Symbol,
        exterior::DielectricMedium3D,
        interior::DielectricMedium3D,
        Ze_ext::TZe,
        Ze_int::TZe,
        Zh_ext::TZh,
        Zh_int::TZh,
        K_ext::TK,
        K_int::TK,
        c_ze_ext::ComplexF64,
        c_ze_int::ComplexF64,
        c_zh_ext::ComplexF64,
        c_zh_int::ComplexF64,
        Gram::TG,
        c_g_e::ComplexF64,
        c_g_h::ComplexF64,
        work_J::Vector{ComplexF64},
        work_M::Vector{ComplexF64},
        tmp1::Vector{ComplexF64},
        tmp2::Vector{ComplexF64},
        tmp3::Vector{ComplexF64},
        tmp4::Vector{ComplexF64},
    ) where {
        TZe<:MatrixFreeEFIEOperator,
        TZh<:MatrixFreeEFIEOperator,
        TK<:MatrixFreeMagneticFieldOperator3D,
        TG<:AbstractMatrix{ComplexF64},
    }
    return MatrixFreeDielectricSIE3D{TZe,TZh,TK,TG}(
        formulation, exterior, interior,
        Ze_ext, Ze_int, Zh_ext, Zh_int, K_ext, K_int,
        c_ze_ext, c_ze_int, c_zh_ext, c_zh_int,
        Gram, c_g_e, c_g_h,
        work_J, work_M, tmp1, tmp2, tmp3, tmp4,
        Vector{Float64}(undef, length(work_J)),
        nothing,
        ReentrantLock(),
    )
end

function _finite_complex_surface_3d(x, label::AbstractString)
    z = ComplexF64(x)
    isfinite(real(z)) && isfinite(imag(z)) ||
        error("$label must be finite, got $z.")
    return z
end

function _validated_surface_wavenumber_3d(k)
    k isa Number ||
        throw(ArgumentError(
            "magnetic-field wavenumber must be numeric, got $(typeof(k))"))
    kc = try
        ComplexF64(k)
    catch err
        err isa InexactError || rethrow()
        throw(ArgumentError(
            "magnetic-field wavenumber is outside the ComplexF64 range"))
    end
    isfinite(real(kc)) && isfinite(imag(kc)) ||
        throw(ArgumentError(
            "magnetic-field wavenumber must be finite, got $kc"))
    return kc
end

const _SURFACE_MEDIUM_FALLBACK_PRECISION = 256

# Root of a relative permittivity or permeability for the time factor
# exp(+iωt). Loss makes the imaginary part negative, and the root of such a
# value lies in the fourth quadrant. A negative real value is the limit of small
# loss, so its root is negative imaginary whatever the sign of its zero.
function _medium_root_3d(value::Complex)
    root = sqrt(value)
    return real(value) < 0 && iszero(imag(value)) ?
        complex(zero(real(root)), -abs(imag(root))) : root
end

# The separate roots keep k*eta equal to ω times the permeability. The roots of
# the product and of the quotient do not if the loss angles of the two
# parameters add up to more than 180 degrees.
function _dielectric_medium_bigfloat_3d(k0::Float64, eta0::Float64,
                                         eps_r::ComplexF64,
                                         mu_r::ComplexF64)
    return setprecision(BigFloat, _SURFACE_MEDIUM_FALLBACK_PRECISION) do
        eps_b = Complex{BigFloat}(eps_r)
        mu_b = Complex{BigFloat}(mu_r)
        eps_root, mu_root = _medium_root_3d(eps_b), _medium_root_3d(mu_b)
        k_medium = ComplexF64(BigFloat(k0) * eps_root * mu_root)
        eta_medium = ComplexF64(BigFloat(eta0) * mu_root / eps_root)
        return k_medium, eta_medium
    end
end

"""
    dielectric_medium_3d(k0, eps_r=1, mu_r=1; eta0=376.730313668)

Create a [`DielectricMedium3D`](@ref) with the wavenumber `k0*sqrt(eps_r*mu_r)`
and the wave impedance `eta0*sqrt(mu_r/eps_r)`. `k0` and `eta0` are those of free
space. In a lossy medium, `eps_r` and `mu_r` have negative imaginary parts, and
so has the wavenumber.
"""
function dielectric_medium_3d(k0::Real, eps_r=1.0 + 0im, mu_r=1.0 + 0im;
                              eta0::Real=_ETA0_DDA)
    k0f = Float64(k0)
    isfinite(k0f) && k0f > 0 ||
        error("k0 must be finite and positive.")
    eta0f = Float64(eta0)
    isfinite(eta0f) && eta0f > 0 ||
        error("eta0 must be finite and positive.")
    epsc = _finite_complex_surface_3d(eps_r, "eps_r")
    muc = _finite_complex_surface_3d(mu_r, "mu_r")
    abs(epsc) > 0 || error("eps_r must be nonzero.")
    abs(muc) > 0 || error("mu_r must be nonzero.")
    eps_root, mu_root = _medium_root_3d(epsc), _medium_root_3d(muc)
    k_medium = k0f * (eps_root * mu_root)
    eta_medium = eta0f * (mu_root / eps_root)
    if !(isfinite(k_medium) && !iszero(k_medium) &&
         isfinite(eta_medium) && !iszero(eta_medium))
        k_medium, eta_medium = _dielectric_medium_bigfloat_3d(
            k0f, eta0f, epsc, muc)
    end
    isfinite(k_medium) && !iszero(k_medium) ||
        error("derived medium wavenumber must be finite and nonzero; got $k_medium.")
    isfinite(eta_medium) && !iszero(eta_medium) ||
        error("derived medium wave impedance must be finite and nonzero; got $eta_medium.")
    return DielectricMedium3D(epsc, muc, k_medium, eta_medium)
end

function _assert_closed_surface_sie_3d(mesh::TriMesh, rwg::RWGData;
                                       mesh_precheck::Bool=true,
                                       area_tol_rel::Float64=1e-12)
    _validate_mesh_rwg_pair(mesh, rwg)
    rwg.has_periodic_bloch &&
        error("Dielectric 3D SIE requires non-periodic closed-surface RWG basis functions.")
    if mesh_precheck
        assert_mesh_quality(mesh;
            allow_boundary=false,
            require_closed=true,
            area_tol_rel=area_tol_rel,
        )
    end
    return nothing
end

# Upper bounds of the memory for the geometry of the K operator and for the list
# of triangle pairs that share a vertex.
function _surface_cache_work_bytes_3d(
        fixed_payload_bytes::Int,
        triangle_count::Int,
        pair_records::Int)
    fixed_payload_bytes >= 0 ||
        throw(ArgumentError("fixed surface-cache payload must be nonnegative"))
    triangle_count >= 0 ||
        throw(ArgumentError("triangle count must be nonnegative"))
    pair_records >= 0 ||
        throw(ArgumentError("near-pair record count must be nonnegative"))

    vertex_record_bytes = BigInt(3) * triangle_count *
                          sizeof(NTuple{2,Int})
    pair_bytes = BigInt(pair_records) * sizeof(NTuple{2,Int})
    degree_bytes = BigInt(triangle_count) * sizeof(Int)
    offset_bytes = (BigInt(triangle_count) + 1) * sizeof(Int)
    neighbor_bytes = BigInt(2) * pair_records * sizeof(Int)
    adjacency_peak = vertex_record_bytes + pair_bytes + degree_bytes +
                     offset_bytes + neighbor_bytes
    retained_peak = BigInt(fixed_payload_bytes) + offset_bytes +
                    neighbor_bytes
    estimated = cld(5 * max(adjacency_peak, retained_peak), 4)
    estimated <= typemax(Int) ||
        throw(ArgumentError("surface-cache storage estimate overflows Int"))
    return Int(estimated)
end

function _surface_cache_retained_bytes_3d(
        fixed_payload_bytes::Int,
        triangle_count::Int,
        near_pairs::Int)
    fixed_payload_bytes >= 0 ||
        throw(ArgumentError("fixed surface-cache payload must be nonnegative"))
    triangle_count >= 0 ||
        throw(ArgumentError("triangle count must be nonnegative"))
    near_pairs >= 0 ||
        throw(ArgumentError("near-pair count must be nonnegative"))
    raw_bytes = BigInt(fixed_payload_bytes) +
                (BigInt(triangle_count) + 1) * sizeof(Int) +
                BigInt(2) * near_pairs * sizeof(Int)
    estimated = cld(5 * raw_bytes, 4)
    estimated <= typemax(Int) ||
        throw(ArgumentError(
            "retained magnetic-field cache estimate overflows Int"))
    return Int(estimated)
end

function _triangle_near_pairs_3d(
        mesh::TriMesh;
        fixed_payload_bytes::Int=0,
        max_cache_bytes::Integer=_default_max_dense_payload_bytes(),
        max_near_pairs::Integer=_DEFAULT_MAX_SURFACE_NEAR_PAIRS_3D)
    Nt = ntriangles(mesh)
    cache_limit = _validated_resource_limit(
        "max_cache_bytes", max_cache_bytes)
    pair_limit = try
        Int(max_near_pairs)
    catch err
        err isa InexactError || rethrow()
        throw(ArgumentError("max_near_pairs is outside the Int range"))
    end
    pair_limit >= 0 ||
        throw(ArgumentError(
            "max_near_pairs must be nonnegative, got $max_near_pairs"))
    minimum_bytes = _surface_cache_work_bytes_3d(
        fixed_payload_bytes, Nt, 0)
    minimum_bytes <= cache_limit ||
        throw(ArgumentError(
            "magnetic-field cache requires at least $minimum_bytes " *
            "estimated bytes, exceeding max_cache_bytes=$cache_limit"))

    nrecords = Base.checked_mul(3, Nt)
    vertex_records = Vector{NTuple{2,Int}}(undef, nrecords)
    record_idx = 1
    for t in 1:Nt
        for iv in 1:3
            vertex_records[record_idx] = (mesh.tri[iv, t], t)
            record_idx += 1
        end
    end
    sort!(vertex_records)

    # Reserve the exact number of candidate pairs before cross-vertex
    # deduplication. Edge-sharing triangles appear once for each shared vertex.
    pair_capacity = 0
    first_record = 1
    while first_record <= nrecords
        next_vertex = first_record + 1
        @inbounds while next_vertex <= nrecords &&
                        vertex_records[next_vertex][1] == vertex_records[first_record][1]
            next_vertex += 1
        end
        degree = next_vertex - first_record
        first_factor, second_factor = iseven(degree) ?
            (degree ÷ 2, degree - 1) :
            (degree, (degree - 1) ÷ 2)
        remaining_pairs = pair_limit - pair_capacity
        if !iszero(first_factor) &&
           second_factor > remaining_pairs ÷ first_factor
            throw(ArgumentError(
                "triangle near-pair construction exceeds " *
                "max_near_pairs=$pair_limit"))
        end
        pair_capacity += first_factor * second_factor
        first_record = next_vertex
    end
    work_bytes = _surface_cache_work_bytes_3d(
        fixed_payload_bytes, Nt, pair_capacity)
    work_bytes <= cache_limit ||
        throw(ArgumentError(
            "magnetic-field cache requires at most $work_bytes estimated " *
            "bytes, exceeding max_cache_bytes=$cache_limit"))

    pairs = NTuple{2,Int}[]
    sizehint!(pairs, pair_capacity)
    first_record = 1
    while first_record <= nrecords
        next_vertex = first_record + 1
        @inbounds while next_vertex <= nrecords &&
                        vertex_records[next_vertex][1] == vertex_records[first_record][1]
            next_vertex += 1
        end
        @inbounds for i in first_record:(next_vertex - 1)
            for j in (i + 1):(next_vertex - 1)
                t1 = vertex_records[i][2]
                t2 = vertex_records[j][2]
                t1 == t2 && continue
                push!(pairs, t1 < t2 ? (t1, t2) : (t2, t1))
            end
        end
        first_record = next_vertex
    end

    return _triangle_adjacency_from_pairs!(pairs, Nt)
end

function _surface_cache_fixed_payload_bytes_3d(
        triangle_count::Int,
        quadrature_count::Int,
        singular_quadrature_count::Int)
    # A closed surface has three edges for every two triangles.
    _, gram_weights = tri_quad_rule(_MFIE_GRAM_QUAD_ORDER)
    return _mfie_cache_fixed_payload_bytes(
        cld(3 * triangle_count, 2), triangle_count, quadrature_count,
        singular_quadrature_count, length(gram_weights), _MFIE_SINGULAR_POINTS)
end

function _build_surface_operator_cache_3d(
        mesh::TriMesh,
        rwg::RWGData,
        kc::ComplexF64,
        quad_order::Int,
        singular_quad_order::Int;
        max_cache_bytes::Integer=_default_max_dense_payload_bytes(),
        max_near_pairs::Integer=_DEFAULT_MAX_SURFACE_NEAR_PAIRS_3D)
    _, wq = tri_quad_rule(quad_order)
    _, wq_hi = tri_quad_rule(singular_quad_order)
    near_pairs = _triangle_near_pairs_3d(
        mesh;
        fixed_payload_bytes=_surface_cache_fixed_payload_bytes_3d(
            ntriangles(mesh), length(wq), length(wq_hi)),
        max_cache_bytes=max_cache_bytes,
        max_near_pairs=max_near_pairs)
    cache = _build_magnetic_cache(
        mesh, rwg, kc;
        quad_order=quad_order,
        near_quad_order=singular_quad_order,
        max_cache_bytes=max_cache_bytes)
    return cache, near_pairs
end

# Solid angle of a triangle seen from `p`, positive when its vertices run
# counterclockwise around the direction that points away from `p`.
@inline function _triangle_solid_angle(p::Vec3, a::Vec3, b::Vec3, c::Vec3)
    u, v, w = a - p, b - p, c - p
    nu, nv, nw = norm(u), norm(v), norm(w)
    return 2 * atan(dot(u, cross(v, w)),
                    nu * nv * nw + dot(u, v) * nw + dot(u, w) * nv +
                    dot(v, w) * nu)
end

"""
    _dielectric_outward_normals_3d(mesh, rwg)

Unit normals that point from the interior into the exterior medium, whatever
the winding of the triangles. A surface inside another one bounds a cavity that
the exterior medium fills, so its normals point into the cavity. Each further
level of nesting reverses them again.
"""
function _dielectric_outward_normals_3d(mesh::TriMesh, rwg::RWGData)
    normals = _closed_surface_outward_normals(mesh, rwg)
    Nt = ntriangles(mesh)
    roots = _surface_component_roots(rwg, Nt)
    components = unique(roots)
    length(components) == 1 && return normals
    vertex(i, t) = _mesh_vertex(mesh, mesh.tri[i, t])
    inverted = falses(Nt)
    for component in components
        point = vertex(1, component)
        # Sum of the solid angles of every other component: 4π in magnitude
        # when the component encloses the point, zero otherwise.
        angles = Dict{Int,Float64}()
        for t in 1:Nt
            roots[t] == component && continue
            angles[roots[t]] = get(angles, roots[t], 0.0) +
                _triangle_solid_angle(point, vertex(1, t), vertex(2, t), vertex(3, t))
        end
        inverted[component] = isodd(count(>(2π) ∘ abs, values(angles)))
    end
    for t in 1:Nt
        inverted[roots[t]] && (normals[t] = -normals[t])
    end
    return normals
end

"""
    _ncross_gram_3d(mesh, rwg; quad_order=3, normals=nothing)

Assemble the overlap matrix
`G[m,n] = <f_m, nhat x f_n>` integrated over the surface. Because two RWG
functions overlap only on triangles they both support, the integral is taken
over the common triangle(s). `normals` holds the unit normal `nhat` of every
triangle. Without it, the winding of the triangles decides. The power that enters
a body follows from this matrix and the two surface currents.
"""
function _ncross_gram_3d(mesh::TriMesh, rwg::RWGData;
                         quad_order::Int=3,
                         normals::Union{Nothing,Vector{Vec3}}=nothing,
                         max_storage_bytes::Integer=_default_max_dense_payload_bytes())
    xi, wq = tri_quad_rule(quad_order)
    Nt = ntriangles(mesh)
    N = rwg.nedges
    pts = Vector{Vector{Vec3}}(undef, Nt)
    areas = Vector{Float64}(undef, Nt)
    for t in 1:Nt
        pts[t] = tri_quad_points(mesh, t, xi)
        areas[t] = triangle_area(mesh, t)
    end
    triangle_normals = normals === nothing ?
        [triangle_normal(mesh, t) for t in 1:Nt] : normals
    length(triangle_normals) == Nt ||
        throw(DimensionMismatch(
            "$(length(triangle_normals)) normals were given for $Nt triangles"))
    tri_to_basis = [Int[] for _ in 1:Nt]
    for n in 1:N
        push!(tri_to_basis[rwg.tplus[n]], n)
        push!(tri_to_basis[rwg.tminus[n]], n)
    end

    nentries = 0
    try
        for basis_on_t in tri_to_basis
            nentries = Base.Checked.checked_add(
                nentries,
                Base.Checked.checked_mul(length(basis_on_t), length(basis_on_t)))
        end
    catch err
        err isa OverflowError || rethrow()
        throw(ArgumentError("nhat x Gram triplet count overflows Int"))
    end
    index_bytes = _checked_array_payload_bytes(
        Int, 2, nentries; label="nhat x Gram row/column triplets")
    value_bytes = _checked_array_payload_bytes(
        ComplexF64, nentries; label="nhat x Gram value triplets")
    triplet_bytes = try
        Base.Checked.checked_add(index_bytes, value_bytes)
    catch err
        err isa OverflowError || rethrow()
        throw(ArgumentError("nhat x Gram triplet payload estimate overflows Int"))
    end
    _enforce_payload_limit(
        triplet_bytes, max_storage_bytes,
        "nhat x Gram triplets", "max_storage_bytes")

    rows = Vector{Int}(undef, nentries)
    cols = Vector{Int}(undef, nentries)
    vals = Vector{ComplexF64}(undef, nentries)
    entry = 1
    @inbounds for t in 1:Nt
        A = areas[t]
        nh = triangle_normals[t]
        ptst = pts[t]
        basis_on_t = tri_to_basis[t]
        for m in basis_on_t, n in basis_on_t
            acc = 0.0 + 0.0im
            if m != n
                twice_area = 2 * A
                if isfinite(twice_area)
                    for q in eachindex(wq)
                        r = ptst[q]
                        fm = eval_rwg(rwg, m, r, t)
                        fn = eval_rwg(rwg, n, r, t)
                        acc += wq[q] * dot(fm, cross(nh, fn)) * twice_area
                    end
                else
                    for q in eachindex(wq)
                        r = ptst[q]
                        fm = eval_rwg(rwg, m, r, t)
                        fn = eval_rwg(rwg, n, r, t)
                        acc += wq[q] * dot(fm, cross(nh, fn))
                    end
                    acc = _local_surface_mass_scale(acc, A, t, m, n)
                end
            end
            rows[entry] = m
            cols[entry] = n
            vals[entry] = acc
            entry += 1
        end
    end
    entry == nentries + 1 || error("internal nhat x Gram triplet count mismatch")
    return LocalMassMatrix(N, rows, cols, vals)
end

# Overlap <f_m × n̂, n̂ × f_n> = -<f_m, f_n> of the basis functions, which the half jump
# of the magnetic-field operator adds to the second-kind equations.
function _rotated_overlap_matrix_3d(cache::MFIEApplyCache;
                                    max_storage_bytes::Integer=
                                        _default_max_dense_payload_bytes())
    N, Nt = size(cache.tri_ids, 2), length(cache.areas)
    _enforce_payload_limit(
        _checked_array_payload_bytes(Int, 2, 9, Nt; label="Gram row/column triplets") +
        _checked_array_payload_bytes(ComplexF64, 9, Nt; label="Gram value triplets"),
        max_storage_bytes, "Gram triplets", "max_storage_bytes")
    rows, cols = zeros(Int, 3, 3, Nt), zeros(Int, 3, 3, Nt)
    values = zeros(ComplexF64, 3, 3, Nt)
    for t in 1:Nt
        bases = cache.tri_bases[:, t]
        rows[:, :, t] .= bases
        cols[:, :, t] .= transpose(bases)
        values[:, :, t] .= .-_mfie_gram_block(cache, t)
    end
    return LocalMassMatrix(N, vec(rows), vec(cols), vec(values))
end

# K is symmetric: exchanging the two triangles changes the sign of ∇G and the
# order of the cross product. Every pair is therefore integrated in one order,
# with the outer rule on the triangle of the smaller number. This keeps the
# matrix exactly symmetric. On a flat triangle ∇G × f is normal to the surface,
# so a triangle has no coupling with itself.
@inline function _magnetic_pair_block_3d(cache::MFIEApplyCache, tm::Int, tn::Int)
    return tm < tn ? _mfie_pair_block(cache, tm, tn, _DirectTest()) :
           transpose(_mfie_pair_block(cache, tn, tm, _DirectTest()))
end

@inline function _finalize_mfie_entry_3d(value, m::Int, n::Int)
    entry = ComplexF64(value)
    isfinite(entry) ||
        throw(OverflowError(
            "magnetic-field operator entry ($m, $n) is outside the " *
            "representable ComplexF64 range"))
    return entry
end

"""
    assemble_magnetic_field_operator_3d(mesh, rwg, k; quad_order=3,
                                        singular_quad_order=7,
                                        max_output_bytes=Sys.free_memory(),
                                        max_cache_bytes=Sys.free_memory(),
                                        max_near_pairs=20_000_000)

Assemble the dense magnetic-field principal-value operator
`K[m,n] = <f_m, PV ∫ grad(G) x f_n dS'>`. This is the off-diagonal surface
current coupling used in the PMCHWT system. The Muller system tests the same
integral with `f_m x n̂`.

Triangles that touch or lie closer than their own size take the part of the
source integral that is not smooth in closed form, and a rule graded towards the
common edge or vertex integrates it over the test triangle. `singular_quad_order`
integrates the smooth rest over both triangles. If the wave decays within such a
triangle, the closed form covers the whole kernel. All other pairs use the product
rule of order `quad_order`.
`max_near_pairs` limits the list of touching pairs.
"""
function assemble_magnetic_field_operator_3d(mesh::TriMesh, rwg::RWGData, k;
                                             quad_order::Int=3,
                                             singular_quad_order::Int=7,
                                             mesh_precheck::Bool=true,
                                             area_tol_rel::Float64=1e-12,
                                             max_output_bytes::Integer=_default_max_dense_payload_bytes(),
                                             max_cache_bytes::Integer=
                                                 _default_max_dense_payload_bytes(),
                                             max_near_pairs::Integer=
                                                 _DEFAULT_MAX_SURFACE_NEAR_PAIRS_3D)
    kc = _validated_surface_wavenumber_3d(k)
    output_bytes = _checked_array_payload_bytes(
        ComplexF64, rwg.nedges, rwg.nedges;
        label="magnetic-field operator matrix")
    _enforce_payload_limit(
        output_bytes, max_output_bytes,
        "magnetic-field operator matrix", "max_output_bytes")
    _assert_closed_surface_sie_3d(mesh, rwg;
                                  mesh_precheck=mesh_precheck,
                                  area_tol_rel=area_tol_rel)
    cache, _ = _build_surface_operator_cache_3d(
        mesh, rwg, kc, quad_order, singular_quad_order;
        max_cache_bytes=max_cache_bytes,
        max_near_pairs=max_near_pairs)
    N = rwg.nedges
    Nt = ntriangles(mesh)
    K = zeros(ComplexF64, N, N)

    # Triangles of one color share no basis function, so each thread writes its
    # own rows. The blocks with tm < tn fill K first. Adding the transpose
    # supplies the others.
    for class in _mfie_triangle_color_classes(cache)
        Threads.@threads for index in eachindex(class)
            tm = class[index]
            @inbounds for tn in (tm + 1):Nt
                block = _magnetic_pair_block_3d(cache, tm, tn)
                for ln in 1:3, lm in 1:3
                    K[cache.tri_bases[lm, tm], cache.tri_bases[ln, tn]] +=
                        block[lm, ln]
                end
            end
        end
    end
    @inbounds for n in 1:N, m in 1:n
        entry = _finalize_mfie_entry_3d(K[m, n] + K[n, m], m, n)
        K[m, n] = entry
        K[n, m] = entry
    end
    return K
end

"""
    matrixfree_magnetic_field_operator_3d(mesh, rwg, k; quad_order=3,
                                          singular_quad_order=7,
                                          max_cache_bytes=Sys.free_memory(),
                                          max_near_pairs=20_000_000)

Build the operator of [`assemble_magnetic_field_operator_3d`](@ref) without
storing its matrix. The keywords have the same meaning as in that function.
"""
function matrixfree_magnetic_field_operator_3d(mesh::TriMesh, rwg::RWGData, k;
                                               quad_order::Int=3,
                                               singular_quad_order::Int=7,
                                               mesh_precheck::Bool=true,
                                               area_tol_rel::Float64=1e-12,
                                               max_cache_bytes::Integer=
                                                   _default_max_dense_payload_bytes(),
                                               max_near_pairs::Integer=
                                                   _DEFAULT_MAX_SURFACE_NEAR_PAIRS_3D)
    kc = _validated_surface_wavenumber_3d(k)
    _assert_closed_surface_sie_3d(mesh, rwg;
                                  mesh_precheck=mesh_precheck,
                                  area_tol_rel=area_tol_rel)
    cache, near_pairs = _build_surface_operator_cache_3d(
        mesh, rwg, kc, quad_order, singular_quad_order;
        max_cache_bytes=max_cache_bytes,
        max_near_pairs=max_near_pairs)
    return MatrixFreeMagneticFieldOperator3D(cache, rwg, near_pairs)
end

_matrixfree_magnetic_field_operator_with_wavenumber_3d(
    base::MatrixFreeMagneticFieldOperator3D, k) =
    MatrixFreeMagneticFieldOperator3D(
        _magnetic_cache_with_wavenumber(
            base.cache, _validated_surface_wavenumber_3d(k)),
        base.rwg, base.near_pairs)

function _matrixfree_efie_operator_with_prefactors_3d(
        base::MatrixFreeEFIEOperator,
        k,
        eta0)
    cache = _efie_cache_with_prefactors(base.cache, k, eta0)
    return MatrixFreeEFIEOperator{ComplexF64,typeof(cache)}(cache, base.workspace)
end

function _estimated_surface_payload_bytes_3d(
        payload_bytes::Int,
        label::AbstractString)
    payload_bytes >= 0 ||
        throw(ArgumentError("$label payload must be nonnegative"))
    estimated = cld(5 * BigInt(payload_bytes), 4)
    estimated <= typemax(Int) ||
        throw(ArgumentError("$label payload estimate overflows Int"))
    return Int(estimated)
end

Base.size(A::MatrixFreeMagneticFieldOperator3D) = (A.rwg.nedges, A.rwg.nedges)
Base.eltype(::Type{<:MatrixFreeMagneticFieldOperator3D}) = ComplexF64
Base.eltype(::MatrixFreeMagneticFieldOperator3D) = ComplexF64

@inline function _mfie_entry_3d(A::MatrixFreeMagneticFieldOperator3D, m::Int, n::Int)
    1 <= m <= A.rwg.nedges || throw(BoundsError(A, (m, n)))
    1 <= n <= A.rwg.nedges || throw(BoundsError(A, (m, n)))
    cache = A.cache
    acc = 0.0 + 0.0im
    @inbounds for side_m in 1:2
        tm = cache.tri_ids[side_m, m]
        lm = _mfie_local_index(cache, tm, m)
        for side_n in 1:2
            tn = cache.tri_ids[side_n, n]
            tm == tn && continue
            ln = _mfie_local_index(cache, tn, n)
            acc += _magnetic_pair_block_3d(cache, tm, tn)[lm, ln]
        end
    end
    return _finalize_mfie_entry_3d(acc, m, n)
end

Base.getindex(A::MatrixFreeMagneticFieldOperator3D, i::Int, j::Int) =
    _mfie_entry_3d(A, i, j)

@noinline function _matrixfree_mfie_row_bigfloat_3d(
        A::MatrixFreeMagneticFieldOperator3D,
        x::AbstractVector,
        row::Int)
    return setprecision(BigFloat, _MFIE_MATVEC_FALLBACK_PRECISION_3D) do
        total = zero(Complex{BigFloat})
        @inbounds for column in axes(A, 2)
            total += Complex{BigFloat}(_mfie_entry_3d(A, row, column)) *
                     Complex{BigFloat}(x[column])
        end
        converted = ComplexF64(total)
        isfinite(converted) ||
            throw(OverflowError(
                "matrix-free magnetic-field operator output is outside " *
                "the representable ComplexF64 range at row $row."))
        return converted
    end
end

# Add `factor * input` to row `m` and keep the largest product of the row.
@inline function _add_magnetic_term_3d!(
        y::AbstractVector{ComplexF64}, sizes::Vector{Float64},
        m::Int, factor::ComplexF64, input::ComplexF64)
    (iszero(factor) || iszero(input)) && return nothing
    @inbounds begin
        y[m] += factor * input
        sizes[m] = _larger(sizes[m], _largest_component(factor) *
                                     _largest_component(input))
    end
    return nothing
end

function LinearAlgebra.mul!(y::AbstractVector{ComplexF64},
                            A::MatrixFreeMagneticFieldOperator3D,
                            x::AbstractVector)
    N = size(A, 1)
    length(x) == N || throw(DimensionMismatch("x length $(length(x)) != $N"))
    length(y) == N || throw(DimensionMismatch("y length $(length(y)) != $N"))
    xread = Base.mightalias(y, x) ? copy(x) : x
    return _magnetic_product_3d!(
        y, A, xread, Vector{Float64}(undef, N))
end

# y = K x for y that shares no memory with x. `sizes` is a workspace with one
# entry per row.
function _magnetic_product_3d!(
        y::AbstractVector{ComplexF64},
        A::MatrixFreeMagneticFieldOperator3D,
        xread::AbstractVector,
        sizes::Vector{Float64})
    cache = A.cache
    N = size(A, 1)
    Nt = length(cache.areas)
    fill!(sizes, 0.0)
    fill!(y, zero(ComplexF64))
    # K is symmetric, so the block of two triangles serves the rows of both.
    @inbounds for tn in 2:Nt, tm in 1:(tn - 1)
        block = _mfie_pair_block(cache, tm, tn, _DirectTest())
        for ln in 1:3
            n = cache.tri_bases[ln, tn]
            for lm in 1:3
                m = cache.tri_bases[lm, tm]
                factor = block[lm, ln]
                _add_magnetic_term_3d!(y, sizes, m, factor, ComplexF64(xread[n]))
                _add_magnetic_term_3d!(y, sizes, n, factor, ComplexF64(xread[m]))
            end
        end
    end
    # Repeat a row in high precision after an overflow, or when it is so small
    # that products below the normal range matter. A row that vanishes by
    # symmetry keeps its rounding error.
    @inbounds for m in 1:N
        if !isfinite(y[m]) || 0 < sizes[m] < _TINY_RESULT
            y[m] = _matrixfree_mfie_row_bigfloat_3d(A, xread, m)
        end
    end
    return y
end

function Base.:*(A::MatrixFreeMagneticFieldOperator3D, x::AbstractVector)
    y = zeros(ComplexF64, size(A, 1))
    mul!(y, A, x)
    return y
end

function _assemble_plane_wave_h_rhs_3d(mesh::TriMesh, rwg::RWGData,
                                       pw::PlaneWaveExcitation, eta::Complex;
                                       quad_order::Int=3)
    plane_wave_geometry = _validate_plane_wave_excitation_geometry(pw)
    isfinite(real(eta)) && isfinite(imag(eta)) && !iszero(eta) ||
        throw(ArgumentError(
            "exterior wave impedance must be finite and nonzero, got $eta."))
    N = rwg.nedges
    wq, quad_pts, areas = _excitation_quadrature_cache(mesh, quad_order)
    khat = plane_wave_geometry.direction
    rhs = zeros(ComplexF64, N)
    for n in 1:N
        for t in (rwg.tplus[n], rwg.tminus[n])
            A = areas[t]
            pts = quad_pts[t]
            for q in eachindex(wq)
                rq = pts[q]
                fn = eval_rwg(rwg, n, rq, t)
                Einc = _plane_wave_field_unchecked(
                    rq, pw.k_vec, pw.E0, pw.pol)
                Hinc = cross(khat, Einc) / eta
                rhs[n] += _excitation_surface_term(fn, Hinc, A, wq[q])
            end
        end
    end
    all(isfinite, rhs) ||
        throw(OverflowError(
            "magnetic plane-wave RHS contains entries outside the " *
            "representable ComplexF64 range"))
    return rhs
end

# -<f × n̂, E_inc> and -<f × n̂, H_inc>
function _assemble_rotated_plane_wave_rhs_3d(mesh::TriMesh, rwg::RWGData,
                                             pw::PlaneWaveExcitation, eta::ComplexF64;
                                             quad_order::Int=3)
    khat = _validate_plane_wave_excitation_geometry(pw).direction
    wq, quad_pts, areas = _excitation_quadrature_cache(mesh, quad_order)
    normals = _dielectric_outward_normals_3d(mesh, rwg)
    N = rwg.nedges
    rhs = zeros(ComplexF64, 2N)
    for n in 1:N, t in (rwg.tplus[n], rwg.tminus[n]), q in eachindex(wq)
        r = quad_pts[t][q]
        test = cross(eval_rwg(rwg, n, r, t), normals[t])
        E = _plane_wave_field_unchecked(r, pw.k_vec, pw.E0, pw.pol)
        rhs[n] += _excitation_surface_term(test, E, areas[t], wq[q])
        rhs[N + n] += _excitation_surface_term(
            test, cross(khat, E) / eta, areas[t], wq[q])
    end
    return rhs
end

@inline function _validated_surface_sie_formulation_3d(
        formulation::Symbol)
    formulation in (:pmchwt, :muller) ||
        throw(ArgumentError(
            "formulation must be :pmchwt or :muller, got $formulation."))
    return formulation
end

@inline function _validated_plane_wave_exterior_wavenumber_3d(
        wavenumber::ComplexF64)
    real_k = real(wavenumber)
    imag_k = imag(wavenumber)
    isfinite(real_k) && isfinite(imag_k) && real_k > 0.0 ||
        throw(ArgumentError(
            "PlaneWaveExcitation requires a finite exterior wavenumber " *
            "with positive real part; got $wavenumber."))
    if !iszero(imag_k)
        magnitude_scale = max(abs(real_k), abs(imag_k))
        relative_imaginary = abs(imag_k) / magnitude_scale
        relative_real = abs(real_k) / magnitude_scale
        relative_imaginary <= 1e-10 * relative_real ||
            throw(ArgumentError(
                "PlaneWaveExcitation uses a real k_vec and requires an " *
                "effectively real exterior wavenumber; got $wavenumber."))
    end
    return real_k
end

"""
    assemble_dielectric_sie_rhs_3d(mesh, rwg, excitation, exterior; quad_order=3,
                                   formulation=:pmchwt, interior=nothing)

Assemble the PMCHWT/Muller right-hand side `[v_E; v_H]` for a plane-wave
incident field in the exterior medium.

The incident field lives only in the exterior region, so the tested forcing is
`v_E[n] = -<f_n, E_inc>` and `v_H[n] = -<f_n, H_inc>` for PMCHWT. For Muller the
test functions are `f_n x n̂`, and the exterior row weights give
`[c_ze_ext*v_E; c_zh_ext*v_H]`, consistently with the block matrix. Pass the
`interior` medium to enable the Muller scaling.
"""
function assemble_dielectric_sie_rhs_3d(mesh::TriMesh, rwg::RWGData,
                                        excitation::PlaneWaveExcitation,
                                        exterior::DielectricMedium3D;
                                        quad_order::Int=3,
                                        formulation::Symbol=:pmchwt,
                                        interior::Union{Nothing,DielectricMedium3D}=nothing)
    _validated_surface_sie_formulation_3d(formulation)
    formulation == :muller && interior === nothing &&
        throw(ArgumentError(
            "Muller RHS scaling requires the interior medium."))
    exterior_real_k =
        _validated_plane_wave_exterior_wavenumber_3d(exterior.k)
    isfinite(real(exterior.eta)) && isfinite(imag(exterior.eta)) &&
        !iszero(exterior.eta) ||
        throw(ArgumentError(
            "exterior wave impedance must be finite and nonzero, got $(exterior.eta)."))
    _validate_plane_wave_wavenumber(
        excitation, exterior_real_k, "dielectric SIE")

    rhs = if formulation == :muller
        c_ze_ext, _, c_zh_ext, _ =
            _surface_sie_coefficients_3d(:muller, exterior, interior)
        repeat([c_ze_ext, c_zh_ext]; inner=rwg.nedges) .*
            _assemble_rotated_plane_wave_rhs_3d(
                mesh, rwg, excitation, exterior.eta; quad_order=quad_order)
    else
        vcat(assemble_excitation(mesh, rwg, excitation; quad_order=quad_order),
             _assemble_plane_wave_h_rhs_3d(mesh, rwg, excitation, exterior.eta;
                                           quad_order=quad_order))
    end
    all(isfinite, rhs) ||
        throw(OverflowError(
            "dielectric SIE RHS contains entries outside the " *
            "representable ComplexF64 range"))
    return rhs
end

function _validated_surface_sie_dense_work_3d(
        N::Int,
        matrix_count::Int,
        max_work_bytes::Integer,
        label::AbstractString)
    work_bytes = _checked_array_payload_bytes(
        ComplexF64, matrix_count, N, N;
        label="$label work matrices")
    work_limit = _validated_resource_limit(
        "max_work_bytes", max_work_bytes)
    _enforce_payload_limit(
        work_bytes, work_limit,
        "$label work matrices", "max_work_bytes")
    return work_limit
end

function _surface_sie_blocks_3d(mesh::TriMesh, rwg::RWGData, k0::Real,
                                epsr_in, mur_in, epsr_ext, mur_ext;
                                formulation::Symbol,
                                quad_order::Int=3,
                                singular_quad_order::Int=7,
                                eta0::Real=_ETA0_DDA,
                                mesh_precheck::Bool=true,
                                area_tol_rel::Float64=1e-12,
                                max_work_bytes::Integer=_default_max_dense_payload_bytes(),
                                max_cache_bytes::Integer=
                                    _default_max_dense_payload_bytes(),
                                max_adjacency_pairs::Integer=
                                    _DEFAULT_MAX_EFIE_ADJACENCY_PAIRS,
                                max_near_pairs::Integer=
                                    _DEFAULT_MAX_SURFACE_NEAR_PAIRS_3D)
    _validated_surface_sie_formulation_3d(formulation)
    work_limit = _validated_surface_sie_dense_work_3d(
        rwg.nedges, 5, max_work_bytes,
        "dense dielectric SIE assembly")
    _assert_closed_surface_sie_3d(mesh, rwg;
                                  mesh_precheck=mesh_precheck,
                                  area_tol_rel=area_tol_rel)

    if formulation == :muller
        operator = matrixfree_dielectric_sie_operator_3d(
            mesh, rwg, k0, epsr_in;
            mur_in, epsr_ext, mur_ext, formulation, quad_order,
            singular_quad_order, eta0, mesh_precheck=false,
            max_gram_storage_bytes=work_limit, max_cache_bytes,
            max_adjacency_pairs, max_near_pairs)
        return _second_kind_matrix_3d(operator), operator.exterior, operator.interior
    end

    exterior = dielectric_medium_3d(k0, epsr_ext, mur_ext; eta0=eta0)
    interior = dielectric_medium_3d(k0, epsr_in, mur_in; eta0=eta0)

    # The T and K matrices of both regions first take the four blocks of the result,
    # so that only one more N-by-N matrix exists at a time.
    N = rwg.nedges
    A = Matrix{ComplexF64}(undef, 2N, 2N)
    J, M = 1:N, (N + 1):(2N)
    for (medium, T_block, K_block) in ((exterior, (J, J), (J, M)),
                                       (interior, (M, M), (M, J)))
        A[T_block...] = assemble_Z_efie(
            mesh, rwg, medium.k;
            quad_order=quad_order,
            eta0=medium.eta,
            mesh_precheck=false,
            max_output_bytes=work_limit,
            max_cache_bytes=max_cache_bytes,
            max_adjacency_pairs=max_adjacency_pairs)
        A[K_block...] = assemble_magnetic_field_operator_3d(
            mesh, rwg, medium.k;
            quad_order=quad_order,
            singular_quad_order=singular_quad_order,
            mesh_precheck=false,
            max_output_bytes=work_limit,
            max_cache_bytes=max_cache_bytes,
            max_near_pairs=max_near_pairs)
    end

    # The T matrix of the magnetic rows is the electric one divided by eta^2.
    @inbounds for column in J, row in J
        Ze_ext, Ze_int = A[row, column], A[N + row, N + column]
        K = A[row, N + column] + A[N + row, column]
        A[row, column] = Ze_ext + Ze_int
        A[N + row, column] = K
        A[row, N + column] = -K
        A[N + row, N + column] = (Ze_ext / exterior.eta) / exterior.eta +
                                 (Ze_int / interior.eta) / interior.eta
    end
    all(isfinite, A) ||
        throw(OverflowError(
            "dielectric SIE matrix contains entries outside the " *
            "representable ComplexF64 range"))
    return A, exterior, interior
end

@inline function _surface_sie_pair_weights_3d(exterior::ComplexF64,
                                              interior::ComplexF64,
                                              singular_message::String)
    scale = max(abs(real(exterior)), abs(imag(exterior)),
                abs(real(interior)), abs(imag(interior)))
    scale > 0 || error(singular_message)
    exterior_scaled = exterior / scale
    interior_scaled = interior / scale
    sum_scaled = exterior_scaled + interior_scaled
    iszero(sum_scaled) && error(singular_message)
    interior_weight = interior_scaled / sum_scaled
    exterior_weight = exterior_scaled / sum_scaled
    isfinite(interior_weight) && isfinite(exterior_weight) ||
        error("Muller formulation produced non-finite material weights.")
    return interior_weight, exterior_weight
end

function _surface_sie_coefficients_3d(formulation::Symbol,
                                      exterior::DielectricMedium3D,
                                      interior::DielectricMedium3D)
    if formulation == :pmchwt
        return (1.0 + 0im, 1.0 + 0im, 1.0 + 0im, 1.0 + 0im)
    elseif formulation == :muller
        # These weights cancel the static part of the hypersingular terms.
        c_eps_int, c_eps_ext = _surface_sie_pair_weights_3d(
            exterior.eps_r, interior.eps_r,
            "Muller formulation is singular for eps_ext + eps_in = 0.")
        c_mu_int, c_mu_ext = _surface_sie_pair_weights_3d(
            exterior.mu_r, interior.mu_r,
            "Muller formulation is singular for mu_ext + mu_in = 0.")
        return c_eps_ext, -c_eps_int, c_mu_ext, -c_mu_int
    else
        _validated_surface_sie_formulation_3d(formulation)
        error("unreachable dielectric SIE formulation branch")
    end
end

"""
    matrixfree_dielectric_sie_operator_3d(mesh, rwg, k0, epsr_in; mur_in=1,
                                          epsr_ext=1, mur_ext=1,
                                          formulation=:pmchwt, ...)

Build the operator of [`assemble_dielectric_sie_3d`](@ref) without storing its
matrix. The media, the formulation, and the quadrature orders are given as in
that function. `solve_dielectric_sie_3d` uses the operator with `solver=:gmres`.
"""
function matrixfree_dielectric_sie_operator_3d(mesh::TriMesh, rwg::RWGData,
                                               k0::Real, epsr_in=1.0 + 0im;
                                               mur_in=1.0 + 0im,
                                               epsr_ext=1.0 + 0im,
                                               mur_ext=1.0 + 0im,
                                               formulation::Symbol=:pmchwt,
                                               quad_order::Int=3,
                                               singular_quad_order::Int=7,
                                               eta0::Real=_ETA0_DDA,
                                               mesh_precheck::Bool=true,
                                               area_tol_rel::Float64=1e-12,
                                               max_gram_storage_bytes::Integer=_default_max_dense_payload_bytes(),
                                               max_cache_bytes::Integer=
                                                   _default_max_dense_payload_bytes(),
                                               max_adjacency_pairs::Integer=
                                                   _DEFAULT_MAX_EFIE_ADJACENCY_PAIRS,
                                               max_near_pairs::Integer=
                                                   _DEFAULT_MAX_SURFACE_NEAR_PAIRS_3D)
    _validated_surface_sie_formulation_3d(formulation)
    _assert_closed_surface_sie_3d(mesh, rwg;
                                  mesh_precheck=mesh_precheck,
                                  area_tol_rel=area_tol_rel)
    exterior = dielectric_medium_3d(k0, epsr_ext, mur_ext; eta0=eta0)
    interior = dielectric_medium_3d(k0, epsr_in, mur_in; eta0=eta0)
    c_ze_ext, c_ze_int, c_zh_ext, c_zh_int =
        _surface_sie_coefficients_3d(formulation, exterior, interior)

    N = rwg.nedges
    cache_limit = _validated_resource_limit(
        "max_cache_bytes", max_cache_bytes)
    # Six complex vectors and the real vector `row_sizes`, which is rounded up
    # to one complex vector here.
    workspace_payload = _checked_array_payload_bytes(
        ComplexF64, 7, N;
        label="matrix-free dielectric SIE work vectors")
    workspace_bytes = _estimated_surface_payload_bytes_3d(
        workspace_payload, "matrix-free dielectric SIE work vectors")
    workspace_bytes < cache_limit ||
        throw(ArgumentError(
            "matrix-free dielectric SIE work vectors require an estimated " *
            "$workspace_bytes bytes, exceeding max_cache_bytes=$cache_limit"))

    # All four EFIE blocks have identical geometric quadrature/RWG data. Build
    # that data once, then replace only the validated medium prefactors.
    Ze_ext = matrixfree_efie_operator(mesh, rwg, exterior.k;
                                      quad_order=quad_order,
                                      eta0=exterior.eta,
                                      mesh_precheck=false,
                                      max_cache_bytes=
                                          cache_limit - workspace_bytes,
                                      max_adjacency_pairs=max_adjacency_pairs)
    Ze_int = _matrixfree_efie_operator_with_prefactors_3d(
        Ze_ext, interior.k, interior.eta)
    Zh_ext = _matrixfree_efie_operator_with_prefactors_3d(
        Ze_ext, exterior.k, 1 / exterior.eta)
    Zh_int = _matrixfree_efie_operator_with_prefactors_3d(
        Ze_ext, interior.k, 1 / interior.eta)

    efie_cache = Ze_ext.cache
    efie_vector_type = eltype(efie_cache.rwg_vals)
    efie_fixed_payload = _efie_cache_fixed_payload_bytes(
        N,
        ntriangles(mesh),
        efie_cache.Nq,
        length(efie_cache.wq_hi),
        eltype(efie_cache.div_vals),
        efie_vector_type)
    efie_cache_bytes = _efie_cache_retained_bytes(
        efie_fixed_payload,
        ntriangles(mesh),
        _adjacent_pair_count(efie_cache.adjacent))
    reserved_bytes = try
        Base.Checked.checked_add(workspace_bytes, efie_cache_bytes)
    catch err
        err isa OverflowError || rethrow()
        throw(ArgumentError(
            "matrix-free dielectric SIE cache estimate overflows Int"))
    end
    reserved_bytes < cache_limit ||
        throw(ArgumentError(
            "matrix-free dielectric SIE EFIE cache and work vectors require " *
            "an estimated $reserved_bytes bytes, exceeding " *
            "max_cache_bytes=$cache_limit"))

    # The two K blocks likewise differ only in wavenumber. Charge the retained
    # EFIE cache and reusable work vectors before building their shared geometry.
    K_ext = matrixfree_magnetic_field_operator_3d(
        mesh, rwg, exterior.k;
        quad_order=quad_order,
        singular_quad_order=singular_quad_order,
        mesh_precheck=false,
        max_cache_bytes=cache_limit - reserved_bytes,
        max_near_pairs=max_near_pairs,
    )
    magnetic_fixed_payload = _surface_cache_fixed_payload_bytes_3d(
        ntriangles(mesh), length(K_ext.wq), length(K_ext.wq_hi))
    magnetic_cache_bytes = _surface_cache_retained_bytes_3d(
        magnetic_fixed_payload,
        ntriangles(mesh),
        _adjacent_pair_count(K_ext.near_pairs))
    total_cache_bytes = try
        Base.Checked.checked_add(reserved_bytes, magnetic_cache_bytes)
    catch err
        err isa OverflowError || rethrow()
        throw(ArgumentError(
            "matrix-free dielectric SIE cache estimate overflows Int"))
    end
    total_cache_bytes <= cache_limit ||
        throw(ArgumentError(
            "matrix-free dielectric SIE caches and work vectors require an " *
            "estimated $total_cache_bytes bytes, exceeding " *
            "max_cache_bytes=$cache_limit"))
    K_int = _matrixfree_magnetic_field_operator_with_wavenumber_3d(
        K_ext, interior.k)

    # The half jumps of the PV K operator. In the Muller equations those of the two
    # regions add up to 1/2, in PMCHWT they cancel.
    Gram, c_g_e, c_g_h = if formulation == :muller
        _rotated_overlap_matrix_3d(
            K_ext.cache; max_storage_bytes=max_gram_storage_bytes), -0.5, 0.5
    else
        zeros(ComplexF64, 0, 0), 0.0, 0.0
    end
    A = MatrixFreeDielectricSIE3D(
        formulation, exterior, interior,
        Ze_ext, Ze_int, Zh_ext, Zh_int, K_ext, K_int,
        ComplexF64(c_ze_ext), ComplexF64(c_ze_int),
        ComplexF64(c_zh_ext), ComplexF64(c_zh_int),
        Gram, ComplexF64(c_g_e), ComplexF64(c_g_h),
        zeros(ComplexF64, N), zeros(ComplexF64, N),
        zeros(ComplexF64, N), zeros(ComplexF64, N),
        zeros(ComplexF64, N), zeros(ComplexF64, N),
    )
    A.product = _build_dielectric_sie_product_3d(A, cache_limit - total_cache_bytes)
    formulation == :muller && A.product === nothing &&
        throw(ArgumentError(
            "the Muller formulation needs lengths, wavenumbers and material " *
            "constants of moderate size; use formulation=:pmchwt"))
    return A
end

Base.size(A::MatrixFreeDielectricSIE3D) = (2 * A.Ze_ext.cache.rwg.nedges,
                                           2 * A.Ze_ext.cache.rwg.nedges)
Base.eltype(::Type{<:MatrixFreeDielectricSIE3D}) = ComplexF64
Base.eltype(::MatrixFreeDielectricSIE3D) = ComplexF64

@noinline function _surface_sie_pair_sum_bigfloat_3d(
        pairs::NTuple{L,Tuple{ComplexF64,ComplexF64}},
        row::Int,
        column::Int) where {L}
    return setprecision(BigFloat, _MFIE_MATVEC_FALLBACK_PRECISION_3D) do
        total = zero(Complex{BigFloat})
        @inbounds for (factor, primitive) in pairs
            total += Complex{BigFloat}(factor) *
                     Complex{BigFloat}(primitive)
        end
        converted = ComplexF64(total)
        if !isfinite(converted)
            location = iszero(column) ?
                "block output at row $row" : "entry ($row, $column)"
            throw(OverflowError(
                "matrix-free dielectric SIE $location is outside the " *
                "representable ComplexF64 range"))
        end
        return converted
    end
end

@inline function _surface_sie_pairs_are_exact_3d(
        pairs::NTuple{L,Tuple{ComplexF64,ComplexF64}},
        value::ComplexF64, real_magnitude::Float64,
        imag_magnitude::Float64) where {L}
    error_factor = min(1.0, 16eps(Float64) * Float64(max(L, 1)))
    check_real = _ieee_product_component_is_suspicious(
        real(value), real_magnitude, error_factor)
    check_imag = _ieee_product_component_is_suspicious(
        imag(value), imag_magnitude, error_factor)
    real_total = 0.0
    imag_total = 0.0
    @inbounds for (factor, primitive) in pairs
        fr, fi = real(factor), imag(factor)
        pr, pi = real(primitive), imag(primitive)
        if check_real
            real_total, exact = _ieee_add_product_with_exactness(
                real_total, fr, pr, 1.0)
            exact || return false
            real_total, exact = _ieee_add_product_with_exactness(
                real_total, fi, pi, -1.0)
            exact || return false
        end
        if check_imag
            imag_total, exact = _ieee_add_product_with_exactness(
                imag_total, fr, pi, 1.0)
            exact || return false
            imag_total, exact = _ieee_add_product_with_exactness(
                imag_total, fi, pr, 1.0)
            exact || return false
        end
    end
    return (!check_real || real_total == real(value)) &&
           (!check_imag || imag_total == imag(value))
end

@inline function _surface_sie_pair_sum_3d(
        pairs::NTuple{L,Tuple{ComplexF64,ComplexF64}},
        row::Int,
        column::Int) where {L}
    value = zero(ComplexF64)
    real_magnitude = 0.0
    imag_magnitude = 0.0
    extreme = false
    @inbounds for (factor, primitive) in pairs
        extreme |= !iszero(factor) && !iszero(primitive) &&
                   (_matrixfree_extreme_factor(factor) ||
                    _matrixfree_extreme_factor(primitive))
        term = factor * primitive
        next_value = value + term
        real_magnitude += abs(real(term))
        imag_magnitude += abs(imag(term))
        if !isfinite(next_value) || !isfinite(real_magnitude) ||
           !isfinite(imag_magnitude)
            return _surface_sie_pair_sum_bigfloat_3d(
                pairs, row, column)
        end
        value = next_value
    end
    if (extreme && min(real_magnitude, imag_magnitude) < _TINY_RESULT) ||
       _matrixfree_complex_reduction_requires_exact(
            value, real_magnitude, imag_magnitude, L)
        # Factors in the safe band keep product and TwoSum residuals normal.
        # Certify structural cancellations (for example identical media)
        # without allocating a wide accumulator. Any rounded operation
        # still follows the exact fallback.
        !extreme && _surface_sie_pairs_are_exact_3d(
            pairs, value, real_magnitude, imag_magnitude) && return value
        return _surface_sie_pair_sum_bigfloat_3d(pairs, row, column)
    end
    return value
end

function Base.getindex(A::MatrixFreeDielectricSIE3D, row::Int, col::Int)
    N = A.Ze_ext.cache.rwg.nedges
    1 <= row <= 2N || throw(BoundsError(A, (row, col)))
    1 <= col <= 2N || throw(BoundsError(A, (row, col)))
    if A.formulation == :muller
        block = _second_kind_entry_3d(A, mod1(row, N), mod1(col, N))
        return block[row > N ? 2 : 1, col > N ? 2 : 1]
    elseif row <= N && col <= N
        return _surface_sie_pair_sum_3d((
            (A.c_ze_ext, A.Ze_ext[row, col]),
            (A.c_ze_int, A.Ze_int[row, col]),
        ), row, col)
    elseif row <= N
        # E-row off-diagonal: -(c_ze_ext K_ext + c_ze_int K_int)
        c = col - N
        return _surface_sie_pair_sum_3d((
            (-A.c_ze_ext, A.K_ext[row, c]),
            (-A.c_ze_int, A.K_int[row, c]),
        ), row, col)
    elseif col <= N
        # H-row off-diagonal: c_zh_ext K_ext + c_zh_int K_int
        r = row - N
        return _surface_sie_pair_sum_3d((
            (A.c_zh_ext, A.K_ext[r, col]),
            (A.c_zh_int, A.K_int[r, col]),
        ), row, col)
    else
        r = row - N
        c = col - N
        return _surface_sie_pair_sum_3d((
            (A.c_zh_ext, A.Zh_ext[r, c]),
            (A.c_zh_int, A.Zh_int[r, c]),
        ), row, col)
    end
end

function _dielectric_sie_weights_3d(Ze, Zh, c_e::ComplexF64, c_h::ComplexF64,
                                    second_kind::Bool)
    electric = -1im * c_e * Ze.cache.omega_mu0
    magnetic = -1im * c_h * Zh.cache.omega_mu0
    # The gradient acts on G, or after an integration by parts on the test function.
    gradient = second_kind ? Ze.cache.inv_k2 : -Ze.cache.inv_k2
    return SVector(electric, electric * gradient,
                   magnetic, magnetic * gradient, -c_e, c_h)
end

# Factors of the fields of one region for two points at the distance `R`, where
# ∇G = D (r - r').
@inline function _dielectric_sie_kernel_3d(P::_DielectricSIEProduct3D,
                                           region::Int, R::Float64)
    phase = -1im * P.wavenumbers[region] * R
    G = exp(phase) / (4π * R)
    D = (phase - 1) / R^2 * G
    S = ifelse(P.second_kind, D, G)
    return P.weights[region] .* SVector(G, S, G, S, D, D)
end

# Memory for `pairs` close pairs of triangles that give `entries` blocks: the lists
# of the neighbors and of the rows, the matrix and the workspaces.
function _dielectric_sie_product_bytes_3d(edges::Int, triangles::Int, points::Int,
                                          pairs::Int, entries::Int)
    bytes = BigInt(pairs) * sizeof(Int) +
            BigInt(entries) * (sizeof(SMatrix{2,2,ComplexF64,4}) + 2sizeof(Int)) +
            BigInt(edges) * (2sizeof(SVector{2,ComplexF64}) + sizeof(Int) +
                             _SURFACE_EMPTY_VECTOR_BYTES_3D) +
            BigInt(triangles) * (points * sizeof(SVector{8,ComplexF64}) +
                                 sizeof(SMatrix{2,3,ComplexF64,6}) +
                                 _SURFACE_EMPTY_VECTOR_BYTES_3D)
    bytes <= typemax(Int) ||
        throw(ArgumentError("dielectric SIE product estimate overflows Int"))
    return Int(bytes)
end

function _build_dielectric_sie_product_3d(A::MatrixFreeDielectricSIE3D, max_bytes::Int)
    e, c = A.Ze_ext.cache, A.K_ext.cache
    N, Nt = size(c.tri_ids, 2), length(c.areas)
    second_kind = A.formulation == :muller
    weights = (_dielectric_sie_weights_3d(
                   A.Ze_ext, A.Zh_ext, A.c_ze_ext, A.c_zh_ext, second_kind),
               _dielectric_sie_weights_3d(
                   A.Ze_int, A.Zh_int, A.c_ze_int, A.c_zh_int, second_kind))
    if any(w -> any(_matrixfree_extreme_factor, w), weights) ||
       _outside_safe_scale(minimum(c.radii), _SAFE_LENGTH_EXPONENT) ||
       _outside_safe_scale(maximum(abs, c.mesh.xyz), _SAFE_LENGTH_EXPONENT)
        return nothing
    end

    check(pairs, entries) = _enforce_payload_limit(
        _dielectric_sie_product_bytes_3d(N, Nt, length(c.wq), pairs, entries),
        max_bytes, "dielectric SIE product", "remaining max_cache_bytes")
    check(sum(t -> count(s -> _near_panels(e, t, s), 1:Nt), 1:Nt), 0)
    near = [findall(s -> _near_panels(e, t, s), 1:Nt) for t in 1:Nt]
    rows = [sort!(unique!(vec(c.tri_bases[:, near[t1] ∪ near[t2]])))
            for (t1, t2) in eachcol(c.tri_ids)]
    check(sum(length, near), sum(length, rows))
    P = _DielectricSIEProduct3D(
        SparseMatrixCSC(N, N, cumsum([1; length.(rows)]), reduce(vcat, rows),
                        zeros(SMatrix{2,2,ComplexF64,4}, sum(length, rows))),
        second_kind, weights, (A.K_ext.k, A.K_int.k),
        zeros(SVector{2,ComplexF64}, N), zeros(SVector{2,ComplexF64}, N),
        zeros(SVector{8,ComplexF64}, Nt * length(c.wq)),
        zeros(SMatrix{2,3,ComplexF64,6}, Nt))

    # Triangles of one color share no basis function, so each thread writes its
    # own columns.
    for class in _mfie_triangle_color_classes(c)
        Threads.@threads for tn in class
            for tm in near[tn]
                block = second_kind ? _second_kind_near_block_3d(A, weights, tm, tn) :
                        _dielectric_sie_near_block_3d(A, weights, tm, tn)
                for ln in 1:3, lm in 1:3
                    _add_near_block_3d!(P.near, c.tri_bases[lm, tm],
                                        c.tri_bases[ln, tn], block[lm, ln])
                end
            end
        end
    end
    if second_kind
        for (m, n, value) in zip(A.Gram.rows, A.Gram.cols, A.Gram.vals)
            _add_near_block_3d!(P.near, m, n, SMatrix{2,2,ComplexF64,4}(
                0, A.c_g_h * value, A.c_g_e * value, 0))
        end
    end
    return P
end

function _add_near_block_3d!(near::SparseMatrixCSC, m::Int, n::Int, block)
    column = nzrange(near, n)
    position = searchsortedfirst(view(rowvals(near), column), m)
    nonzeros(near)[column[position]] += block
    return nothing
end

# Entries of the basis functions on the triangles `tm` (rows) and `tn` (columns)
function _dielectric_sie_near_block_3d(A::MatrixFreeDielectricSIE3D, weights,
                                       tm::Int, tn::Int)
    c = A.K_ext.cache
    block = zero(MMatrix{3,3,SMatrix{2,2,ComplexF64,4},9})
    for (w, e, k) in ((weights[1], A.Ze_ext.cache, A.K_ext.cache),
                      (weights[2], A.Ze_int.cache, A.K_int.cache))
        K = tm == tn ? zero(SMatrix{3,3,ComplexF64,9}) :
            _magnetic_pair_block_3d(k, tm, tn)
        moments = _efie_pair_moments(e, tm, tn)
        @inbounds for ln in 1:3, lm in 1:3
            m, itm = c.tri_bases[lm, tm], c.tri_sides[lm, tm]
            n, itn = c.tri_bases[ln, tn], c.tri_sides[ln, tn]
            T = _efie_pair_entry(e, moments, m, itm, n, itn)
            block[lm, ln] += SMatrix{2,2,ComplexF64,4}(
                w[1] * T, w[6] * K[lm, ln], w[5] * K[lm, ln], w[3] * T)
        end
    end
    return SMatrix(block)
end

# E and H at the point `r` of the triangle `tm` from the currents on all triangles
# that are not close to it, each followed by the number that belongs to the
# divergence of the test function.
@inline function _dielectric_sie_far_fields_3d(P::_DielectricSIEProduct3D,
                                               e::EFIEApplyCache, c::MFIEApplyCache,
                                               tm::Int, r::Vec3)
    E = H = zero(CVec3)
    phi_E = phi_H = zero(ComplexF64)
    Nq = length(c.wq)
    @inbounds for tn in eachindex(c.areas)
        _near_panels(e, tm, tn) && continue
        points = c.pts[tn]
        for q in 1:Nq
            s = P.currents[(tn - 1) * Nq + q]
            J, M = SVector(s[1], s[2], s[3]), SVector(s[5], s[6], s[7])
            d = r - points[q]
            R = sqrt(dot(d, d))
            g = _dielectric_sie_kernel_3d(P, 1, R) + _dielectric_sie_kernel_3d(P, 2, R)
            E += g[1] * J + g[5] * cross(d, M)
            H += g[3] * M + g[6] * cross(d, J)
            if P.second_kind
                E += (g[2] * s[4]) * d
                H += (g[4] * s[8]) * d
            else
                phi_E += g[2] * s[4]
                phi_H += g[4] * s[8]
            end
        end
    end
    return E, phi_E, H, phi_H
end

function _dielectric_sie_tested_fields_3d(P::_DielectricSIEProduct3D,
                                          e::EFIEApplyCache, c::MFIEApplyCache, tm::Int)
    tested = zero(MMatrix{2,3,ComplexF64,6})
    @inbounds for p in eachindex(c.wq)
        r = c.pts[tm][p]
        E, phi_E, H, phi_H = _dielectric_sie_far_fields_3d(P, e, c, tm, r)
        for l in 1:3
            m, side = c.tri_bases[l, tm], c.tri_sides[l, tm]
            scale = 2 * c.areas[tm] * c.wq[p] * c.half_scale[side, m]
            f = r - c.half_vertex[side, m]
            P.second_kind && (f = cross(f, c.normals[tm]))
            tested[1, l] += scale * (dot(f, E) + 2 * phi_E)
            tested[2, l] += scale * (dot(f, H) + 2 * phi_H)
        end
    end
    return SMatrix(tested)
end

# P.output = A P.input
function _apply_dielectric_sie_3d!(P::_DielectricSIEProduct3D,
                                   e::EFIEApplyCache, c::MFIEApplyCache)
    x, y, Nq = P.input, P.output, length(c.wq)
    @inbounds for t in eachindex(c.areas), q in 1:Nq
        r = c.pts[t][q]
        J = M = zero(CVec3)
        div_J = div_M = zero(ComplexF64)
        for l in 1:3
            n, side = c.tri_bases[l, t], c.tri_sides[l, t]
            scale = 2 * c.areas[t] * c.wq[q] * c.half_scale[side, n]
            f = scale * (r - c.half_vertex[side, n])
            J += x[n][1] * f
            M += x[n][2] * f
            div_J += 2 * scale * x[n][1]
            div_M += 2 * scale * x[n][2]
        end
        P.currents[(t - 1) * Nq + q] =
            SVector(J[1], J[2], J[3], div_J, M[1], M[2], M[3], div_M)
    end
    # Threads allocate, so small products run without them.
    if Threads.nthreads() > 1 && length(c.areas) > 200
        Threads.@threads for t in eachindex(c.areas)
            P.fields[t] = _dielectric_sie_tested_fields_3d(P, e, c, t)
        end
    else
        for t in eachindex(c.areas)
            P.fields[t] = _dielectric_sie_tested_fields_3d(P, e, c, t)
        end
    end
    mul!(y, P.near, x)
    @inbounds for t in eachindex(c.areas), l in 1:3
        y[c.tri_bases[l, t]] += P.fields[t][:, l]
    end
    return y
end

# Products of lengths and vector components in these ranges with operator factors in
# 2^±128 neither overflow nor lose digits to underflow.
const _SAFE_LENGTH_EXPONENT = 64
const _SAFE_CURRENT_EXPONENT = 500

# Leaves D A D x in the output of `A.product`, see below. Returns `false` if the
# numbers are too large or too small for this product.
function _scaled_dielectric_sie_product_3d!(A::MatrixFreeDielectricSIE3D,
                                            x::AbstractVector{ComplexF64},
                                            impedance::Float64)
    P = A.product
    if P === nothing ||
       _outside_safe_scale(_largest_component(x), _SAFE_CURRENT_EXPONENT)
        return false
    end
    N = length(P.input)
    @inbounds for n in 1:N
        P.input[n] = SVector(x[n], impedance * x[N + n])
    end
    _apply_dielectric_sie_3d!(P, A.Ze_ext.cache, A.K_ext.cache)
    return all(P.output) do row
        all(value -> isfinite(value) &&
                     !(0 < _largest_component(value) < _TINY_RESULT), row)
    end
end

# ∫ G dS', ∫ (r' - r) G dS' and ∇∫ G dS' over a flat triangle for G = e^{-ikR}/(4πR).
# In polar coordinates about the projection of `r` the radial integrals are
# elementary. The smooth integrals along the edges remain, however fast the wave
# decays. `normal` follows the order of the vertices.
function _triangle_wave_integrals_3d(r::Vec3, vertices::NTuple{3,Vec3}, normal::Vec3,
                                     k::ComplexF64)
    h = dot(r - vertices[1], normal)
    height = abs(h)
    shift = exp(-1im * k * height)
    potential = slope = zero(ComplexF64)
    moment = gradient = zero(CVec3)
    for j in 1:3
        edge = vertices[mod1(j + 1, 3)] - vertices[j]
        len = norm(edge)
        along = edge / len
        outward = cross(along, normal)
        offset = vertices[j] - r
        d, s = dot(offset, outward), dot(offset, along)
        # The point s = R0 sinh(u) of the edge has the distance R0 cosh(u) from `r`.
        R0 = hypot(d, h, eps(len))
        u0, u1 = asinh(s / R0), asinh((s + len) / R0)
        panels = max(1, ceil(Int, (u1 - u0) / 2))
        half = (u1 - u0) / (2panels)
        for panel in 1:panels, (node, weight) in _WAVE_EDGE_RULE_3D
            R = R0 * cosh(u0 + (2panel - 1 + node) * half)
            w = half * weight
            decay, mean = _wave_decay_3d(1im * k * (R - height))
            wave = shift * decay
            _, mean_edge = _wave_decay_3d(1im * k * R)
            potential += w * d * R / (R + height) * mean
            slope -= w * d / (R + height) * (1 + 1im * k * height * mean)
            moment += w * R^2 * mean_edge * outward
            gradient -= w * wave * outward
        end
    end
    potential *= shift / 4π
    return potential, moment / 4π - h * potential * normal,
           (gradient + sign(h) * shift * slope * normal) / 4π
end

const _WAVE_EDGE_RULE_3D = Tuple(zip(gauss_legendre(6)...))

# e^{-x} and its mean (1 - e^{-x})/x between 0 and x
@inline function _wave_decay_3d(x::ComplexF64)
    decay = exp(-x)
    abs2(x) > 0.01 && return decay, (1 - decay) / x
    return decay, evalpoly(-x, (1.0, 1 / 2, 1 / 6, 1 / 24, 1 / 120, 1 / 720,
                                1 / 5040, 1 / 40320))
end

# Entries of the second-kind system for the basis functions on the close triangles
# `tm` (rows) and `tn` (columns), without the Gram matrix. The gradients of both
# regions grow without bound at an edge of the source triangle. Their weighted sum
# does not, so few points per panel of the test triangle are enough.
function _second_kind_near_block_3d(A::MatrixFreeDielectricSIE3D, weights,
                                    tm::Int, tn::Int)
    c = A.K_ext.cache
    a, b = c.vertices[tm], c.vertices[tn]
    normal = triangle_normal(c.mesh, tn)
    nodes, rule = _CLOSE_CELL_RULES[1]
    none = zero(SMatrix{3,3,SMatrix{2,2,ComplexF64,4},9})
    block = _sum_close_panels(none, a, b, normal) do p, q, center, jac
        panel = zero(MMatrix{3,3,SMatrix{2,2,ComplexF64,4},9})
        @inbounds for i in eachindex(rule)
            r = p + nodes[i][1] * (q - p) + nodes[i][2] * (center - p)
            exterior = _triangle_wave_integrals_3d(r, b, normal, A.K_ext.k)
            interior = _triangle_wave_integrals_3d(r, b, normal, A.K_int.k)
            for ln in 1:3
                n, side_n = c.tri_bases[ln, tn], c.tri_sides[ln, tn]
                scale = rule[i] * jac * c.half_scale[side_n, n]
                E = H = zero(CVec3)
                for (w, (potential, moment, gradient)) in
                        ((weights[1], exterior), (weights[2], interior))
                    f = moment + potential * (r - c.half_vertex[side_n, n])
                    E += w[1] * f + 2 * w[2] * gradient
                    H += w[3] * f + 2 * w[4] * gradient
                end
                for lm in 1:3
                    m, side_m = c.tri_bases[lm, tm], c.tri_sides[lm, tm]
                    test = scale * c.half_scale[side_m, m] *
                           cross(r - c.half_vertex[side_m, m], c.normals[tm])
                    panel[lm, ln] += SMatrix{2,2,ComplexF64,4}(
                        dot(test, E), 0, 0, dot(test, H))
                end
            end
        end
        return SMatrix(panel)
    end
    tm == tn && return block
    for (w, k) in ((weights[1], A.K_ext.cache), (weights[2], A.K_int.cache))
        block += map(value -> SMatrix{2,2,ComplexF64,4}(0, w[6] * value, w[5] * value, 0),
                     _mfie_pair_block(k, tm, tn, _RotatedTest()))
    end
    return block
end

# The same entries for two triangles that are not close
function _second_kind_far_block_3d(P::_DielectricSIEProduct3D, c::MFIEApplyCache,
                                   tm::Int, tn::Int)
    block = zero(MMatrix{3,3,SMatrix{2,2,ComplexF64,4},9})
    @inbounds for p in eachindex(c.wq), q in eachindex(c.wq)
        r, source = c.pts[tm][p], c.pts[tn][q]
        d = r - source
        R = sqrt(dot(d, d))
        g = _dielectric_sie_kernel_3d(P, 1, R) + _dielectric_sie_kernel_3d(P, 2, R)
        weight = 4 * c.areas[tm] * c.areas[tn] * c.wq[p] * c.wq[q]
        for ln in 1:3, lm in 1:3
            m, side_m = c.tri_bases[lm, tm], c.tri_sides[lm, tm]
            n, side_n = c.tri_bases[ln, tn], c.tri_sides[ln, tn]
            test = weight * c.half_scale[side_m, m] * c.half_scale[side_n, n] *
                   cross(r - c.half_vertex[side_m, m], c.normals[tm])
            f = source - c.half_vertex[side_n, n]
            along, radial, turned = dot(test, f), 2 * dot(test, d), dot(test, cross(d, f))
            block[lm, ln] += SMatrix{2,2,ComplexF64,4}(
                g[1] * along + g[2] * radial, g[6] * turned,
                g[5] * turned, g[3] * along + g[4] * radial)
        end
    end
    return SMatrix(block)
end

# E and H of row m from J and M of column n
function _second_kind_entry_3d(A::MatrixFreeDielectricSIE3D, m::Int, n::Int)
    P, e, c = A.product::_DielectricSIEProduct3D, A.Ze_ext.cache, A.K_ext.cache
    block = P.near[m, n]
    for tn in c.tri_ids[:, n], tm in c.tri_ids[:, m]
        _near_panels(e, tm, tn) && continue
        lm = findfirst(==(m), c.tri_bases[:, tm])::Int
        ln = findfirst(==(n), c.tri_bases[:, tn])::Int
        block += _second_kind_far_block_3d(P, c, tm, tn)[lm, ln]
    end
    return block
end

function _second_kind_matrix_3d(A::MatrixFreeDielectricSIE3D)
    P, e, c = A.product::_DielectricSIEProduct3D, A.Ze_ext.cache, A.K_ext.cache
    N = length(A.work_J)
    Z = zeros(ComplexF64, 2N, 2N)
    function add!(m, n, block)
        @inbounds for j in 0:1, i in 0:1
            Z[m + i * N, n + j * N] += block[i + 1, j + 1]
        end
    end
    @inbounds for n in 1:N, position in nzrange(P.near, n)
        add!(rowvals(P.near)[position], n, nonzeros(P.near)[position])
    end
    # Triangles of one class share no basis function, hence no column.
    for class in _mfie_triangle_color_classes(c)
        Threads.@threads for tn in class
            for tm in eachindex(c.areas)
                _near_panels(e, tm, tn) && continue
                block = _second_kind_far_block_3d(P, c, tm, tn)
                for ln in 1:3, lm in 1:3
                    add!(c.tri_bases[lm, tm], c.tri_bases[ln, tn], block[lm, ln])
                end
            end
        end
    end
    return Z
end

@inline function _copy_block_inputs_3d!(J::Vector{ComplexF64}, M::Vector{ComplexF64},
                                       x::AbstractVector)
    N = length(J)
    @inbounds for j in 1:N
        J[j] = ComplexF64(x[j])
        M[j] = ComplexF64(x[N + j])
    end
    return nothing
end

@inline function _surface_sie_block_pairs_3d(
        A::MatrixFreeDielectricSIE3D,
        row::Int,
        electric_row::Bool)
    return if electric_row
        (
            (A.c_ze_ext, A.tmp1[row]),
            (A.c_ze_int, A.tmp2[row]),
            (-A.c_ze_ext, A.tmp3[row]),
            (-A.c_ze_int, A.tmp4[row]),
        )
    else
        (
            (A.c_zh_ext, A.tmp1[row]),
            (A.c_zh_int, A.tmp2[row]),
            (A.c_zh_ext, A.tmp3[row]),
            (A.c_zh_int, A.tmp4[row]),
        )
    end
end

@inline function _surface_sie_block_sum_3d(
        A::MatrixFreeDielectricSIE3D,
        row::Int,
        electric_row::Bool)
    pairs = _surface_sie_block_pairs_3d(A, row, electric_row)
    output_row = electric_row ? row : length(A.tmp1) + row
    return _surface_sie_pair_sum_3d(pairs, output_row, 0)
end

@noinline function _surface_sie_scaled_output_bigfloat_3d(
        value::ComplexF64,
        previous::ComplexF64,
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool,
        row::Int)
    return setprecision(BigFloat, _MFIE_MATVEC_FALLBACK_PRECISION_3D) do
        total = Complex{BigFloat}(alpha_scale) *
                Complex{BigFloat}(value)
        if !overwrite
            total += Complex{BigFloat}(beta_scale) *
                     Complex{BigFloat}(previous)
        end
        converted = ComplexF64(total)
        isfinite(converted) ||
            throw(OverflowError(
                "matrix-free dielectric SIE scaled output is outside the " *
                "representable ComplexF64 range at row $row."))
        return converted
    end
end

@inline function _surface_sie_scaled_output_3d(
        value::ComplexF64,
        previous::ComplexF64,
        alpha_scale::Number,
        beta_scale::Number,
        overwrite::Bool,
        row::Int)
    _dda_scaled_output_requires_exact_3d(
        value, previous, alpha_scale, beta_scale, overwrite) &&
        return _surface_sie_scaled_output_bigfloat_3d(
            value, previous, alpha_scale, beta_scale, overwrite, row)

    alpha_term = alpha_scale * value
    if overwrite
        converted = ComplexF64(alpha_term)
        return isfinite(converted) ? converted :
               _surface_sie_scaled_output_bigfloat_3d(
                   value, previous, alpha_scale, beta_scale, true, row)
    end

    beta_term = beta_scale * previous
    combined = alpha_term + beta_term
    magnitude_sum =
        max(abs(real(alpha_term)), abs(imag(alpha_term))) +
        max(abs(real(beta_term)), abs(imag(beta_term)))
    converted = ComplexF64(combined)
    if isfinite(converted) && isfinite(magnitude_sum) &&
       !_scaled_sum_requires_exact(alpha_term, beta_term, combined)
        return converted
    end
    return _surface_sie_scaled_output_bigfloat_3d(
        value, previous, alpha_scale, beta_scale, false, row)
end

@inline function _surface_sie_scale_output_only_3d!(
        output::AbstractVector{ComplexF64}, beta_scale::Number)
    if iszero(beta_scale)
        fill!(output, zero(ComplexF64))
    elseif beta_scale != one(beta_scale)
        @inbounds for row in eachindex(output)
            output[row] = _surface_sie_scaled_output_3d(
                zero(ComplexF64), output[row],
                zero(ComplexF64), beta_scale, false, row)
        end
    end
    return output
end

LinearAlgebra.mul!(y::AbstractVector{ComplexF64},
                   A::MatrixFreeDielectricSIE3D,
                   x::AbstractVector{ComplexF64},
                   alpha_scale::Number,
                   beta_scale::Number) =
    _dielectric_sie_product_3d!(y, A, x, alpha_scale, beta_scale, 1.0)

# y = alpha D A D x + beta y with D = 1 for J and the E-rows and D = impedance
# for M and the H-rows.
function _dielectric_sie_product_3d!(y::AbstractVector{ComplexF64},
                                     A::MatrixFreeDielectricSIE3D,
                                     x::AbstractVector{ComplexF64},
                                     alpha_scale::Number,
                                     beta_scale::Number,
                                     impedance::Float64)
    N2 = size(A, 1)
    N = div(N2, 2)
    length(x) == N2 || throw(DimensionMismatch("x length must be $N2."))
    length(y) == N2 || throw(DimensionMismatch("y length must be $N2."))

    if iszero(alpha_scale)
        return _surface_sie_scale_output_only_3d!(y, beta_scale)
    end

    # The region operators below belong to PMCHWT. The Muller equations take
    # currents of extreme size in another unit instead.
    if A.formulation == :muller
        largest = _largest_component(x)
        isfinite(largest) ||
            throw(OverflowError("matrix-free dielectric SIE input is not finite"))
        if _outside_safe_scale(largest, _SAFE_CURRENT_EXPONENT)
            unit = ldexp(1.0, exponent(largest))
            return _dielectric_sie_product_3d!(
                y, A, x ./ unit, alpha_scale * unit, beta_scale, impedance)
        end
    end

    overwrite = iszero(beta_scale)
    lock(A.work_lock)
    try
        if _scaled_dielectric_sie_product_3d!(A, x, impedance) ||
           A.formulation == :muller
            fields = (A.product::_DielectricSIEProduct3D).output
            @inbounds for j in 1:N
                E, H = fields[j]
                y[j] = _surface_sie_scaled_output_3d(
                    E, y[j], alpha_scale, beta_scale, overwrite, j)
                y[N + j] = _surface_sie_scaled_output_3d(
                    H, y[N + j], impedance * alpha_scale, beta_scale,
                    overwrite, N + j)
            end
            return y
        end

        _copy_block_inputs_3d!(A.work_J, A.work_M, x)
        isone(impedance) || (A.work_M .*= impedance)

        # E-row: c_ze_ext Ze_ext J + c_ze_int Ze_int J
        #        - (c_ze_ext K_ext + c_ze_int K_int) M
        mul!(A.tmp1, A.Ze_ext, A.work_J)
        mul!(A.tmp2, A.Ze_int, A.work_J)
        _magnetic_product_3d!(A.tmp3, A.K_ext, A.work_M, A.row_sizes)
        _magnetic_product_3d!(A.tmp4, A.K_int, A.work_M, A.row_sizes)
        @inbounds for j in 1:N
            v = _surface_sie_block_sum_3d(A, j, true)
            y[j] = _surface_sie_scaled_output_3d(
                v, y[j], alpha_scale, beta_scale, overwrite, j)
        end

        # H-row: (c_zh_ext K_ext + c_zh_int K_int) J
        #        + c_zh_ext Zh_ext M + c_zh_int Zh_int M
        _magnetic_product_3d!(A.tmp1, A.K_ext, A.work_J, A.row_sizes)
        _magnetic_product_3d!(A.tmp2, A.K_int, A.work_J, A.row_sizes)
        mul!(A.tmp3, A.Zh_ext, A.work_M)
        mul!(A.tmp4, A.Zh_int, A.work_M)
        @inbounds for j in 1:N
            v = _surface_sie_block_sum_3d(A, j, false)
            idx = N + j
            y[idx] = _surface_sie_scaled_output_3d(
                v, y[idx], impedance * alpha_scale, beta_scale, overwrite, idx)
        end
    finally
        unlock(A.work_lock)
    end
    return y
end

LinearAlgebra.mul!(y::AbstractVector{ComplexF64},
                   A::MatrixFreeDielectricSIE3D,
                   x::AbstractVector{ComplexF64}) =
    LinearAlgebra.mul!(y, A, x, one(ComplexF64), zero(ComplexF64))

function Base.:*(A::MatrixFreeDielectricSIE3D, x::AbstractVector)
    y = zeros(ComplexF64, size(A, 1))
    mul!(y, A, _complex_vector_input(x))
    return y
end

# M and the E-rows are larger than J and the H-rows by the wave impedance. GMRES
# takes one norm over all of them, so it solves this balanced system.
struct _BalancedDielectricSIE3D{TA<:MatrixFreeDielectricSIE3D} <: AbstractMatrix{ComplexF64}
    operator::TA
    impedance::Float64
end

_BalancedDielectricSIE3D(A::MatrixFreeDielectricSIE3D) = _BalancedDielectricSIE3D(
    A, sqrt(abs(A.exterior.eta)) * sqrt(abs(A.interior.eta)))

Base.size(A::_BalancedDielectricSIE3D) = size(A.operator)

function LinearAlgebra.mul!(y::AbstractVector{ComplexF64},
                            A::_BalancedDielectricSIE3D,
                            x::AbstractVector{ComplexF64})
    _dielectric_sie_product_3d!(y, A.operator, x, true, false, A.impedance)
    return _order_balanced_rows_3d!(y, A)
end

# The identity of the Muller equations couples E with M and H with J. With the rows
# -H and E it lies on the diagonal, and GMRES needs a third of the iterations.
function _order_balanced_rows_3d!(y::AbstractVector{ComplexF64},
                                  A::_BalancedDielectricSIE3D)
    A.operator.formulation == :muller || return y
    N = div(length(y), 2)
    @inbounds for n in 1:N
        y[n], y[N + n] = -y[N + n], y[n]
    end
    return y
end

"""
    assemble_dielectric_sie_3d(mesh, rwg, k0, epsr_in;
                               formulation=:pmchwt,
                               max_work_bytes=Sys.free_memory(), ...)

Assemble a dense closed-surface dielectric SIE matrix for isotropic homogeneous
interior/exterior media. Unknowns are stacked RWG coefficients `[J; M]`.
`formulation=:pmchwt` adds the equations of both media, and `:muller` takes their
weighted difference, a system of the second kind.
"""
function assemble_dielectric_sie_3d(mesh::TriMesh, rwg::RWGData, k0::Real,
                                    epsr_in=1.0 + 0im;
                                    mur_in=1.0 + 0im,
                                    epsr_ext=1.0 + 0im,
                                    mur_ext=1.0 + 0im,
                                    formulation::Symbol=:pmchwt,
                                    quad_order::Int=3,
                                    singular_quad_order::Int=7,
                                    eta0::Real=_ETA0_DDA,
                                    mesh_precheck::Bool=true,
                                    area_tol_rel::Float64=1e-12,
                                    max_work_bytes::Integer=_default_max_dense_payload_bytes(),
                                    max_cache_bytes::Integer=
                                        _default_max_dense_payload_bytes(),
                                    max_adjacency_pairs::Integer=
                                        _DEFAULT_MAX_EFIE_ADJACENCY_PAIRS,
                                    max_near_pairs::Integer=
                                        _DEFAULT_MAX_SURFACE_NEAR_PAIRS_3D)
    A, _, _ = _surface_sie_blocks_3d(
        mesh, rwg, k0, epsr_in, mur_in, epsr_ext, mur_ext;
        formulation=formulation,
        quad_order=quad_order,
        singular_quad_order=singular_quad_order,
        eta0=eta0,
        mesh_precheck=mesh_precheck,
        area_tol_rel=area_tol_rel,
        max_work_bytes=max_work_bytes,
        max_cache_bytes=max_cache_bytes,
        max_adjacency_pairs=max_adjacency_pairs,
        max_near_pairs=max_near_pairs,
    )
    return A
end

"""
    assemble_pmchwt_3d(mesh, rwg, k0, epsr_in; kwargs...)

[`assemble_dielectric_sie_3d`](@ref) with `formulation=:pmchwt`.
"""
assemble_pmchwt_3d(mesh::TriMesh, rwg::RWGData, k0::Real, epsr_in=1.0 + 0im; kwargs...) =
    assemble_dielectric_sie_3d(mesh, rwg, k0, epsr_in; formulation=:pmchwt, kwargs...)

"""
    assemble_muller_3d(mesh, rwg, k0, epsr_in; kwargs...)

[`assemble_dielectric_sie_3d`](@ref) with `formulation=:muller`. The equations of
both media are subtracted with the weights `ε/(ε_ext + ε_int)` and
`μ/(μ_ext + μ_int)` and tested with `f_m x n̂`, which gives a system of the second
kind.
"""
assemble_muller_3d(mesh::TriMesh, rwg::RWGData, k0::Real, epsr_in=1.0 + 0im; kwargs...) =
    assemble_dielectric_sie_3d(mesh, rwg, k0, epsr_in; formulation=:muller, kwargs...)

function _split_surface_currents_3d(x::AbstractVector{ComplexF64}, N::Int)
    length(x) == 2N || error("surface-current vector length ($(length(x))) must be 2N ($(2N)).")
    return x[1:N], x[(N + 1):(2N)]
end

"""
    solve_dielectric_sie_3d(mesh, rwg, k0, epsr_in, rhs; formulation=:pmchwt, solver=:direct, ...)

Solve a dense PMCHWT/Muller dielectric SIE system. `rhs` may be either a
length-`2N` vector or a `PlaneWaveExcitation`. Set `solver=:gmres` to use the
matrix-free operator instead of forming the dense matrix. GMRES measures `M` and
the magnetic rows in units of the wave impedance, so `tol` holds for both
currents. `formulation=:muller` needs far fewer iterations than `:pmchwt` on fine
meshes, but it is less accurate on the same mesh.
"""
function solve_dielectric_sie_3d(mesh::TriMesh, rwg::RWGData, k0::Real,
                                 epsr_in, rhs::AbstractVector{<:Number};
                                 mur_in=1.0 + 0im,
                                 epsr_ext=1.0 + 0im,
                                 mur_ext=1.0 + 0im,
                                 formulation::Symbol=:pmchwt,
                                 solver::Symbol=:direct,
                                 quad_order::Int=3,
                                 singular_quad_order::Int=7,
                                 eta0::Real=_ETA0_DDA,
                                 mesh_precheck::Bool=true,
                                 area_tol_rel::Float64=1e-12,
                                 tol::Float64=1e-8,
                                 maxiter::Int=200,
                                 memory::Int=100,
                                 verbose::Bool=false,
                                 check_gmres_convergence::Bool=true,
                                 max_work_bytes::Integer=_default_max_dense_payload_bytes(),
                                 max_gram_storage_bytes::Integer=_default_max_dense_payload_bytes(),
                                 max_cache_bytes::Integer=
                                     _default_max_dense_payload_bytes(),
                                 max_adjacency_pairs::Integer=
                                     _DEFAULT_MAX_EFIE_ADJACENCY_PAIRS,
                                 max_near_pairs::Integer=
                                     _DEFAULT_MAX_SURFACE_NEAR_PAIRS_3D)
    solver in (:direct, :gmres) ||
        error("Unsupported dielectric SIE solver: $solver (expected :direct or :gmres).")
    _validated_surface_sie_formulation_3d(formulation)
    if solver == :direct
        _validated_surface_sie_dense_work_3d(
            rwg.nedges, 8, max_work_bytes,
            "direct dielectric SIE solve")
    end
    rhsv = _copy_finite_complex_vector_3d(
        rhs, 2 * rwg.nedges, "rhs")
    if solver == :direct
        A, exterior, interior = _surface_sie_blocks_3d(
            mesh, rwg, k0, epsr_in, mur_in, epsr_ext, mur_ext;
            formulation=formulation,
            quad_order=quad_order,
            singular_quad_order=singular_quad_order,
            eta0=eta0,
            mesh_precheck=mesh_precheck,
            area_tol_rel=area_tol_rel,
            max_work_bytes=max_work_bytes,
            max_cache_bytes=max_cache_bytes,
            max_adjacency_pairs=max_adjacency_pairs,
            max_near_pairs=max_near_pairs,
        )
        fac = _factor_dense_linear_system(
            A, ComplexF64, "direct dielectric SIE factorization")
        x = _solve_factored_linear_system(
            fac, A, rhsv, "direct dielectric SIE solution")
        J, M = _split_surface_currents_3d(x, rwg.nedges)
        verified_factor = _ConditioningFactorization(fac, A)
        return DielectricSIEResult3D(
                                     copy(J), copy(M), A, rhsv, verified_factor,
                                     :direct, nothing,
                                     formulation, exterior, interior)
    elseif solver == :gmres
        A = matrixfree_dielectric_sie_operator_3d(
            mesh, rwg, k0, epsr_in;
            mur_in=mur_in,
            epsr_ext=epsr_ext,
            mur_ext=mur_ext,
            formulation=formulation,
            quad_order=quad_order,
            singular_quad_order=singular_quad_order,
            eta0=eta0,
            mesh_precheck=mesh_precheck,
            area_tol_rel=area_tol_rel,
            max_gram_storage_bytes=max_gram_storage_bytes,
            max_cache_bytes=max_cache_bytes,
            max_adjacency_pairs=max_adjacency_pairs,
            max_near_pairs=max_near_pairs,
        )
        balanced = _BalancedDielectricSIE3D(A)
        magnetic = (rwg.nedges + 1):(2 * rwg.nedges)
        balanced_rhs = copy(rhsv)
        balanced_rhs[magnetic] .*= balanced.impedance
        _order_balanced_rows_3d!(balanced_rhs, balanced)
        x, stats = solve_gmres(
            balanced, balanced_rhs;
            memory=memory,
            tol=tol,
            maxiter=maxiter,
            verbose=verbose,
            check_gmres_convergence=check_gmres_convergence,
            check_true_residual=check_gmres_convergence,
        )
        x[magnetic] .*= balanced.impedance
        _assert_finite_linear_vector(x, "dielectric SIE GMRES solution")
        J, M = _split_surface_currents_3d(x, rwg.nedges)
        return DielectricSIEResult3D(copy(J), copy(M), A, rhsv, nothing,
                                     :gmres, stats,
                                     formulation, A.exterior, A.interior)
    end
end

function solve_dielectric_sie_3d(mesh::TriMesh, rwg::RWGData, k0::Real,
                                 epsr_in, excitation::PlaneWaveExcitation;
                                 mur_in=1.0 + 0im,
                                 epsr_ext=1.0 + 0im,
                                 mur_ext=1.0 + 0im,
                                 formulation::Symbol=:pmchwt,
                                 solver::Symbol=:direct,
                                 quad_order::Int=3,
                                 singular_quad_order::Int=7,
                                 eta0::Real=_ETA0_DDA,
                                 mesh_precheck::Bool=true,
                                 area_tol_rel::Float64=1e-12,
                                 tol::Float64=1e-8,
                                 maxiter::Int=200,
                                 memory::Int=100,
                                 verbose::Bool=false,
                                 check_gmres_convergence::Bool=true,
                                 max_work_bytes::Integer=_default_max_dense_payload_bytes(),
                                 max_gram_storage_bytes::Integer=_default_max_dense_payload_bytes(),
                                 max_cache_bytes::Integer=
                                     _default_max_dense_payload_bytes(),
                                 max_adjacency_pairs::Integer=
                                     _DEFAULT_MAX_EFIE_ADJACENCY_PAIRS,
                                 max_near_pairs::Integer=
                                     _DEFAULT_MAX_SURFACE_NEAR_PAIRS_3D)
    solver in (:direct, :gmres) ||
        error("Unsupported dielectric SIE solver: $solver (expected :direct or :gmres).")
    _validated_surface_sie_formulation_3d(formulation)
    if solver == :direct
        _validated_surface_sie_dense_work_3d(
            rwg.nedges, 8, max_work_bytes,
            "direct dielectric SIE solve")
    end
    exterior = dielectric_medium_3d(k0, epsr_ext, mur_ext; eta0=eta0)
    interior = dielectric_medium_3d(k0, epsr_in, mur_in; eta0=eta0)
    rhs = assemble_dielectric_sie_rhs_3d(
        mesh, rwg, excitation, exterior;
        quad_order=quad_order,
        formulation=formulation,
        interior=interior,
    )
    return solve_dielectric_sie_3d(
        mesh, rwg, k0, epsr_in, rhs;
        mur_in=mur_in,
        epsr_ext=epsr_ext,
        mur_ext=mur_ext,
        formulation=formulation,
        solver=solver,
        quad_order=quad_order,
        singular_quad_order=singular_quad_order,
        eta0=eta0,
        mesh_precheck=mesh_precheck,
        area_tol_rel=area_tol_rel,
        tol=tol,
        maxiter=maxiter,
        memory=memory,
        verbose=verbose,
        check_gmres_convergence=check_gmres_convergence,
        max_work_bytes=max_work_bytes,
        max_gram_storage_bytes=max_gram_storage_bytes,
        max_cache_bytes=max_cache_bytes,
        max_adjacency_pairs=max_adjacency_pairs,
        max_near_pairs=max_near_pairs,
    )
end

function _validate_surface_result_3d(mesh::TriMesh, rwg::RWGData,
                                     result::DielectricSIEResult3D)
    _validate_mesh_rwg_pair(mesh, rwg)
    length(result.J) == rwg.nedges == length(result.M) ||
        throw(DimensionMismatch(
            "the result holds $(length(result.J)) electric and " *
            "$(length(result.M)) magnetic coefficients, but the basis has " *
            "$(rwg.nedges) edges."))
    return nothing
end

"""
    farfield_dielectric_sie_3d(mesh, rwg, result, grid; quad_order=3,
                               max_output_bytes=Sys.free_memory())

Scattered electric far field of a solved dielectric surface problem in the
directions of the `SphGrid` `grid`. Returns a `3 x NΩ` matrix of `r E exp(ikr)`,
the same quantity as [`compute_farfield`](@ref), so [`bistatic_rcs`](@ref),
[`backscatter_rcs`](@ref) and [`radiated_power`](@ref) apply to it. The exterior
medium must be lossless. Pass its real wave impedance as `eta0` to
`radiated_power` when it is not vacuum.
"""
function farfield_dielectric_sie_3d(mesh::TriMesh, rwg::RWGData,
                                    result::DielectricSIEResult3D,
                                    grid::SphGrid;
                                    quad_order::Int=3,
                                    max_output_bytes::Integer=
                                        _default_max_dense_payload_bytes())
    _validate_surface_result_3d(mesh, rwg, result)
    k = _validated_plane_wave_exterior_wavenumber_3d(result.exterior.k)
    eta = result.exterior.eta
    directions = _validate_sph_grid(grid)
    _enforce_payload_limit(
        _checked_array_payload_bytes(
            ComplexF64, 3, directions; label="dielectric far field"),
        max_output_bytes, "dielectric far field", "max_output_bytes")
    field = Matrix{ComplexF64}(undef, 3, directions)
    # A block of directions at a time keeps the radiation matrix below 64 MiB.
    block = max(1, (64 * 1024^2) ÷ (3 * sizeof(ComplexF64) * rwg.nedges))
    for first_index in 1:block:directions
        range = first_index:min(first_index + block - 1, directions)
        part = SphGrid(grid.rhat[:, range], grid.theta[range],
                       grid.phi[range], grid.w[range])
        G = radiation_vectors(mesh, rwg, part, k;
                              quad_order=quad_order, eta0=1.0)
        electric = compute_farfield(G, result.J, length(range))
        magnetic = compute_farfield(G, result.M, length(range))
        for (column, i) in enumerate(range)
            rhat = Vec3(grid.rhat[1, i], grid.rhat[2, i], grid.rhat[3, i])
            rhat /= norm(rhat)
            field[:, i] .= eta .* CVec3(electric[:, column]) .-
                           cross(rhat, CVec3(magnetic[:, column]))
        end
    end
    all(isfinite, field) ||
        throw(OverflowError(
            "dielectric far field is outside the representable ComplexF64 range"))
    return field
end

function _surface_current_fields_3d(mesh::TriMesh, rwg::RWGData,
                                    result::DielectricSIEResult3D,
                                    medium::DielectricMedium3D,
                                    observation_points, sign::Float64, kwargs)
    _validate_surface_result_3d(mesh, rwg, result)
    single = observation_points isa Vec3
    points = single ? [observation_points] : observation_points
    unit_field(I) = compute_nearfield(
        mesh, rwg, I, points, medium.k; eta0=1.0, kwargs...)
    curl_field(I) = compute_nearfield_h(
        mesh, rwg, I, points, medium.k; kwargs...)
    E = sign .* (medium.eta .* unit_field(result.J) .- curl_field(result.M))
    H = sign .* (curl_field(result.J) .+ unit_field(result.M) ./ medium.eta)
    all(isfinite, E) && all(isfinite, H) ||
        throw(OverflowError(
            "dielectric surface fields are outside the representable " *
            "ComplexF64 range"))
    return single ? (CVec3(E[:, 1]), CVec3(H[:, 1])) : (E, H)
end

"""
    scattered_fields_dielectric_sie_3d(mesh, rwg, result, observation_points; kwargs...)

Scattered electric and magnetic fields of a solved dielectric surface problem
at points outside the body. Returns `(E, H)`. Both are `CVec3` for one `Vec3`
and `3 x Nobs` matrices for a vector of points or a `3 x Nobs` matrix. Add the
incident field to get the total field. The keywords `quad_order`,
`check_surface`, `surface_tol`, `max_work_bytes`, `max_interaction_terms` and
`max_exact_work` have the meaning described in [`compute_nearfield`](@ref).

At a point inside the body the returned fields equal minus the incident field,
by the extinction theorem. This is a useful accuracy check. Use
[`interior_fields_dielectric_sie_3d`](@ref) for the fields inside.
"""
scattered_fields_dielectric_sie_3d(mesh::TriMesh, rwg::RWGData,
                                   result::DielectricSIEResult3D,
                                   observation_points; kwargs...) =
    _surface_current_fields_3d(mesh, rwg, result, result.exterior,
                               observation_points, 1.0, kwargs)

"""
    interior_fields_dielectric_sie_3d(mesh, rwg, result, observation_points; kwargs...)

Total electric and magnetic fields at points inside the body of a solved
dielectric surface problem. Return values and keywords are those of
[`scattered_fields_dielectric_sie_3d`](@ref). Points outside the body give a
field close to zero.
"""
interior_fields_dielectric_sie_3d(mesh::TriMesh, rwg::RWGData,
                                  result::DielectricSIEResult3D,
                                  observation_points; kwargs...) =
    _surface_current_fields_3d(mesh, rwg, result, result.interior,
                               observation_points, -1.0, kwargs)

"""
    absorbed_power_dielectric_sie_3d(mesh, rwg, result; quad_order=3)

Time-average power that enters the body of a solved dielectric surface problem,
`P = 1/2 Re ∮ (n̂ × M)·J* dS`. It is zero for a lossless body up to the
discretization error, which can be larger than the loss of a weakly absorbing
body.
"""
function absorbed_power_dielectric_sie_3d(mesh::TriMesh, rwg::RWGData,
                                          result::DielectricSIEResult3D;
                                          quad_order::Int=3)
    _validate_surface_result_3d(mesh, rwg, result)
    gram = _ncross_gram_3d(
        mesh, rwg;
        quad_order=quad_order,
        normals=_dielectric_outward_normals_3d(mesh, rwg))
    power = real(dot(result.J, gram * result.M)) / 2
    isfinite(power) ||
        throw(OverflowError("absorbed power is outside the Float64 range"))
    return power
end
