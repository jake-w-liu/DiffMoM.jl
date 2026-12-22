# PeriodicEFIE.jl — Periodic EFIE assembly via image correction
#
# Assembles Z_per = Z_free + Z_correction, where:
#   Z_free      = standard free-space EFIE (existing code, handles singularity)
#   Z_correction = contribution from periodic images (m,n) ≠ (0,0)
#
# The kernel of the correction, ΔG = G_per - G_0, has no singularity inside the
# cell, so product quadrature serves almost all entries. Metal that reaches the
# cell edge touches its own images there. _correct_close_images! integrates those
# pairs as neighboring triangles of one mesh.
#
# `greens_periodic_correction` evaluates ΔG for one pair of points. The assembly
# needs the same sums for all pairs and uses their structure. The spatial part
# depends on the distance alone and is read from a table. Every Floquet order is
# a function of r times a function of r', so the spectral part of the matrix is a
# product of two small matrices.

export assemble_Z_efie_periodic

const _DEFAULT_MAX_PERIODIC_GREEN_TERMS = 20_000_000_000

function _enforce_periodic_efie_cache_limit(
        estimated_bytes::Int,
        max_cache_bytes::Integer,
        label::AbstractString="periodic EFIE auxiliary storage")
    limit = _validated_resource_limit("max_cache_bytes", max_cache_bytes)
    estimated_bytes <= limit ||
        throw(ArgumentError(
            "$label requires at most $estimated_bytes estimated bytes, " *
            "exceeding max_cache_bytes=$limit"))
    return estimated_bytes
end

struct _PeriodicTriangleIncidence
    offsets::Vector{Int}
    entries::Vector{NTuple{2,Int}}
    max_incident::Int
    active_triangles::Int
end

# One periodic image of the metal, moved by (sx, sy), with its Bloch phase.
struct _PeriodicImage
    sx::Float64
    sy::Float64
    phase::ComplexF64
end

# One Floquet order. `weight` is its factor in the Ewald sum, per cell area. An
# order close to grazing has the part `singular`, which is 1/(2i kz) per cell area,
# taken out of `weight`. The matrix receives this part in another form.
struct _PeriodicOrder
    kappa_x::Float64
    kappa_y::Float64
    kz::ComplexF64
    weight::ComplexF64
    singular::ComplexF64
end

# The spatial kernel of the Ewald sum with s = ER and q = k/(2E) is
#     Re[exp(-ikR) erfc(s - iq)] / (4πR),
# and q is the same for the whole matrix. `cells` holds polynomials of the
# numerator on intervals of s of width 1/16, up to `reach`, the distance at which it
# has decayed by exp(-40). `origin` holds a polynomial in 8s² - 1 for
# [numerator - cos(kR)]/s up to s = 1/2, where the subtraction would lose digits.
struct _EwaldKernelTable
    k::Float64
    E::Float64
    reach::Float64
    cells::Vector{NTuple{10,Float64}}
    origin::NTuple{12,Float64}
end

struct _PeriodicEFIEGeometryCache{TD,TV}
    wq::Vector{Float64}
    Nq::Int
    quad_pts::Vector{Vector{Vec3}}
    areas::Vector{Float64}
    div_vals::Matrix{TD}
    rwg_vals::Vector{NTuple{2,Vector{TV}}}
    incidence::_PeriodicTriangleIncidence
    images::Vector{_PeriodicImage}
    orders::Vector{_PeriodicOrder}
    ntasks::Int
end

# Number of Floquet orders whose transforms are in memory at the same time.
const _PERIODIC_ORDER_BATCH = 64
const _EWALD_TABLE_CELLS_PER_UNIT = 16
# exp(q²) measures the cancellation between the two parts of the Ewald sum. Beyond
# this q fewer than six digits would remain. The constructor that takes the angles
# keeps q² ≤ _EWALD_MAX_EXP_ARG.
const _EWALD_MAX_PHASE_RATIO = 5.0

function _periodic_efie_cache_bytes(
        N::Int,
        Nt::Int,
        Nq::Int,
        ntasks::Int,
        max_incident::Int,
        ::Type{Tcoef},
        ::Type{TVec};
        image_count::Int=0,
        order_count::Int=0) where {Tcoef,TVec}
    all(>=(0), (N, Nt, Nq, ntasks, max_incident, image_count, order_count)) ||
        throw(ArgumentError(
            "periodic EFIE cache dimensions must be nonnegative"))

    point_payload = BigInt(Nt) * (
        sizeof(Vector{Vec3}) + _EFIE_EMPTY_VECTOR_BYTES +
        BigInt(Nq) * sizeof(Vec3))
    basis_payload = BigInt(N) * (
        2sizeof(Tcoef) +
        sizeof(NTuple{2,Vector{TVec}}) +
        2 * _EFIE_EMPTY_VECTOR_BYTES + 2BigInt(Nq) * sizeof(TVec))
    incidence_payload =
        BigInt(Nt) * sizeof(Int) +
        (BigInt(Nt) + 1) * sizeof(Int) +
        2BigInt(N) * sizeof(NTuple{2,Int})
    quadrature_payload =
        2 * _EFIE_EMPTY_VECTOR_BYTES +
        BigInt(Nq) * (sizeof(SVector{2,Float64}) + sizeof(Float64))
    task_payload = BigInt(ntasks) * (
        BigInt(Nq) * Nq * sizeof(ComplexF64) +
        BigInt(max_incident) * N * sizeof(ComplexF64))
    lock_payload = BigInt(N) * sizeof(Threads.SpinLock)
    batch = BigInt(min(order_count, _PERIODIC_ORDER_BATCH))
    ewald_payload =
        2 * _EFIE_EMPTY_VECTOR_BYTES +
        BigInt(image_count) * sizeof(_PeriodicImage) +
        BigInt(order_count) * sizeof(_PeriodicOrder) +
        batch * (6BigInt(N) + 1) * sizeof(ComplexF64)
    raw_bytes = point_payload + BigInt(Nt) * sizeof(Float64) +
                basis_payload + incidence_payload + quadrature_payload +
                task_payload + lock_payload + ewald_payload
    estimated = cld(5 * raw_bytes, 4)
    estimated <= typemax(Int) ||
        throw(ArgumentError(
            "periodic EFIE auxiliary-storage estimate overflows Int"))
    return Int(estimated)
end

# Distance beyond which the spatial kernel has decayed by exp(-40).
_ewald_reach(lattice::PeriodicLattice) =
    sqrt((lattice.k / lattice.E / 2)^2 + 40) / lattice.E

# Coefficients of the polynomial of degree `count` - 1 on [-1, 1] that agrees with
# `f` at the Chebyshev points.
function _chebyshev_fit(f, count::Int)
    points = [cospi((j - 0.5) / count) for j in 1:count]
    return [t^n for t in points, n in 0:(count - 1)] \ map(f, points)
end

function _EwaldKernelTable(lattice::PeriodicLattice)
    k, E = lattice.k, lattice.E
    q = (k / E) / 2
    q <= _EWALD_MAX_PHASE_RATIO ||
        throw(ArgumentError(
            "lattice.E=$E is too small for lattice.k=$k: the two parts of the " *
            "Ewald sum would cancel and leave no correct digits. Construct the " *
            "lattice from the angles of incidence, which selects E."))
    kernel(s) = exp(q^2 - s^2) * real(erfcx(complex(s, -q)))
    cell_count = floor(Int, _EWALD_TABLE_CELLS_PER_UNIT * sqrt(q^2 + 40)) + 2
    cells = map(1:cell_count) do cell
        NTuple{10,Float64}(_chebyshev_fit(10) do t
            kernel((cell - 0.5 + t / 2) / _EWALD_TABLE_CELLS_PER_UNIT)
        end)
    end
    origin = NTuple{12,Float64}(_chebyshev_fit(12) do t
        s = sqrt((t + 1) / 8)
        (kernel(s) - cos(2q * s)) / s
    end)
    return _EwaldKernelTable(k, E, _ewald_reach(lattice), cells, origin)
end

@inline function _ewald_table_value(table::_EwaldKernelTable, distance::Float64)
    position = _EWALD_TABLE_CELLS_PER_UNIT * (table.E * distance)
    cell = unsafe_trunc(Int, position)
    return evalpoly(2 * (position - cell) - 1, @inbounds table.cells[cell + 1])
end

# 4π times the spatial kernel minus the free-space function, for the distance R
# to the source itself.
@inline function _ewald_table_self(table::_EwaldKernelTable, R::Float64)
    sine, cosine = sincos(table.k * R)
    s = table.E * R
    if s < 0.5
        return complex(table.E * evalpoly(8 * s^2 - 1, table.origin),
                       iszero(R) ? table.k : sine / R)
    end
    damped = R < table.reach ? _ewald_table_value(table, R) : 0.0
    return complex(damped - cosine, sine) / R
end

# 4π times the spatial part of the Ewald sum for the horizontal displacement (x, y)
# and the squared vertical separation `z2`. In one plane it includes the source
# itself without its free-space function.
@inline function _ewald_spatial_sum(
        table::_EwaldKernelTable, images::Vector{_PeriodicImage},
        x::Float64, y::Float64, z2::Float64)
    reach2 = table.reach^2
    value = iszero(z2) ? _ewald_table_self(table, sqrt(x^2 + y^2)) :
            zero(ComplexF64)
    @inbounds for image in images
        distance2 = (x - image.sx)^2 + (y - image.sy)^2 + z2
        distance2 < reach2 || continue
        distance = sqrt(distance2)
        value += image.phase * (_ewald_table_value(table, distance) / distance)
    end
    return value
end

# Orders whose |kz| is below this multiple of k give up their part 1/(2i kz).
const _PERIODIC_NEAR_GRAZING = 0.1
# erfc(6) = 2e-17 bounds the weight of the orders that are left out.
const _PERIODIC_ORDER_REACH = 6.0

# Images and Floquet orders that matter for metal of the given extent at the
# distance `depth` from its own plane. In one plane the source itself is no image.
# An order at grazing is moved to the evanescent side by the grazing limit. This
# changes the solution by the same small relative amount.
function _periodic_images_and_orders(
        mesh::TriMesh, lattice::PeriodicLattice, depth::Float64)
    images = _PeriodicImage[]
    width_x, width_y = ntuple(2) do axis
        low, high = extrema(@view mesh.xyz[axis, :])
        high - low
    end
    reach = _ewald_reach(lattice)
    Ns, Nf = lattice.N_spatial, lattice.N_spectral
    for m in -Ns:Ns, n in -Ns:Ns
        iszero(m) && iszero(n) && iszero(depth) && continue
        sx, sy = m * lattice.dx, n * lattice.dy
        gap = hypot(max(abs(sx) - width_x, 0.0), max(abs(sy) - width_y, 0.0), depth)
        gap < reach || continue
        push!(images, _PeriodicImage(
            sx, sy, _periodic_spatial_image_phase(lattice, m, n, sx, sy)))
    end

    orders = _PeriodicOrder[]
    for p in -Nf:Nf, q in -Nf:Nf
        kappa_x = lattice.kx_bloch + 2π * p / lattice.dx
        kappa_y = lattice.ky_bloch + 2π * q / lattice.dy
        kz = _spectral_kz(lattice.k, kappa_x, kappa_y)
        -imag(kz) / (2 * lattice.E) > _PERIODIC_ORDER_REACH && continue
        if _periodic_is_wood_anomaly(kz, lattice.k)
            kz = ComplexF64(0.0, -_PERIODIC_GRAZING_LIMIT * lattice.k)
        end
        zk = (im * kz / lattice.E) / 2
        singular = abs(kz) < _PERIODIC_NEAR_GRAZING * lattice.k ?
            inv(2im * kz) : zero(ComplexF64)
        weight = _periodic_spectral_vertical_kernel(
            kz, zk, lattice.E, depth) - singular
        push!(orders, _PeriodicOrder(
            kappa_x, kappa_y, kz,
            _periodic_scale_by_cell_area(weight, lattice.dx, lattice.dy),
            _periodic_scale_by_cell_area(singular, lattice.dx, lattice.dy)))
    end
    return images, orders
end

# Work of the Ewald sums: the kernel of every image, and of the source itself, for
# every pair of quadrature points, and every order at every quadrature point.
function _periodic_efie_green_terms(
        active_triangles::Int,
        quadrature_count::Int,
        image_count::Int,
        order_count::Int,
        symmetric::Bool)
    all(>=(0), (active_triangles, quadrature_count, image_count, order_count)) ||
        throw(ArgumentError(
            "periodic EFIE work dimensions must be nonnegative"))
    triangle_pairs = symmetric ?
        BigInt(active_triangles) * (active_triangles + 1) ÷ 2 :
        BigInt(active_triangles)^2
    terms = triangle_pairs * quadrature_count^2 * (image_count + 1) +
            BigInt(active_triangles) * quadrature_count * order_count
    terms <= typemax(Int) ||
        throw(ArgumentError(
            "periodic EFIE Green-series work estimate overflows Int"))
    return Int(terms)
end

function _build_periodic_triangle_incidence(rwg::RWGData, Nt::Int)
    N = rwg.nedges
    N >= 0 || throw(ArgumentError("RWG edge count must be nonnegative"))
    length(rwg.tplus) >= N && length(rwg.tminus) >= N ||
        throw(DimensionMismatch(
            "RWG triangle-support arrays must contain nedges=$N entries"))

    counts = zeros(Int, Nt)
    @inbounds for n in 1:N
        tp = rwg.tplus[n]
        tm = rwg.tminus[n]
        1 <= tp <= Nt ||
            throw(ArgumentError(
                "RWG $n has out-of-range plus-triangle index $tp"))
        1 <= tm <= Nt ||
            throw(ArgumentError(
                "RWG $n has out-of-range minus-triangle index $tm"))
        counts[tp] = Base.checked_add(counts[tp], 1)
        counts[tm] = Base.checked_add(counts[tm], 1)
    end

    max_incident = maximum(counts; init=0)
    active_triangles = count(!iszero, counts)
    offsets = Vector{Int}(undef, Nt + 1)
    offsets[1] = 1
    @inbounds for t in 1:Nt
        offsets[t + 1] = Base.checked_add(offsets[t], counts[t])
        counts[t] = offsets[t]
    end
    entries = Vector{NTuple{2,Int}}(undef, offsets[end] - 1)
    @inbounds for n in 1:N
        tp = rwg.tplus[n]
        tm = rwg.tminus[n]
        entries[counts[tp]] = (n, 1)
        counts[tp] += 1
        entries[counts[tm]] = (n, 2)
        counts[tm] += 1
    end
    return _PeriodicTriangleIncidence(
        offsets, entries, max_incident, active_triangles)
end

@inline function _periodic_incidence_range(
        incidence::_PeriodicTriangleIncidence, triangle::Int)
    return incidence.offsets[triangle]:(incidence.offsets[triangle + 1] - 1)
end

function _build_periodic_efie_geometry_cache(
        mesh::TriMesh,
        rwg::RWGData,
        lattice::PeriodicLattice,
        depth::Float64;
        quad_order::Int,
        max_cache_bytes::Integer,
        max_green_terms::Integer)
    cache_limit = _validated_resource_limit(
        "max_cache_bytes", max_cache_bytes)
    term_limit = _validated_resource_limit(
        "max_green_terms", max_green_terms)
    N = rwg.nedges
    Nt = ntriangles(mesh)
    Tcoef = promote_type(eltype(rwg.coeff_plus), eltype(rwg.coeff_minus))
    TVec = SVector{3,Tcoef}
    xi, wq = tri_quad_rule(quad_order)
    Nq = length(wq)
    ntasks = max(1, min(Threads.nthreads(), Nt))

    # Reject from scalar dimensions before the first mesh-sized allocation.
    minimum_bytes = _periodic_efie_cache_bytes(
        N, Nt, Nq, ntasks, 0, Tcoef, TVec)
    _enforce_periodic_efie_cache_limit(minimum_bytes, cache_limit)

    incidence = _build_periodic_triangle_incidence(rwg, Nt)
    images, orders = iszero(incidence.active_triangles) ?
        (_PeriodicImage[], _PeriodicOrder[]) :
        _periodic_images_and_orders(mesh, lattice, depth)
    cache_bytes = _periodic_efie_cache_bytes(
        N, Nt, Nq, ntasks, incidence.max_incident, Tcoef, TVec;
        image_count=length(images), order_count=length(orders))
    _enforce_periodic_efie_cache_limit(cache_bytes, cache_limit)
    green_terms = _periodic_efie_green_terms(
        incidence.active_triangles, Nq, length(images), length(orders),
        _periodic_correction_is_symmetric(rwg, lattice))
    green_terms <= term_limit ||
        throw(ArgumentError(
            "periodic EFIE assembly requires $green_terms Green-series " *
            "terms, exceeding max_green_terms=$term_limit"))

    quad_pts = Vector{Vector{Vec3}}(undef, Nt)
    areas = Vector{Float64}(undef, Nt)
    @inbounds for t in 1:Nt
        quad_pts[t] = tri_quad_points(mesh, t, xi)
        areas[t] = triangle_area(mesh, t)
    end

    div_vals = zeros(Tcoef, 2, N)
    rwg_vals = Vector{NTuple{2,Vector{TVec}}}(undef, N)
    @inbounds for n in 1:N
        tp = rwg.tplus[n]
        tm = rwg.tminus[n]
        div_vals[1, n] = div_rwg(rwg, n, tp)
        div_vals[2, n] = div_rwg(rwg, n, tm)
        vals_p = [eval_rwg(rwg, n, quad_pts[tp][q], tp) for q in 1:Nq]
        vals_m = [eval_rwg(rwg, n, quad_pts[tm][q], tm) for q in 1:Nq]
        rwg_vals[n] = (vals_p, vals_m)
    end

    return _PeriodicEFIEGeometryCache(
        wq, Nq, quad_pts, areas, div_vals, rwg_vals,
        incidence, images, orders, ntasks)
end

function _assert_coplanar_periodic_mesh(mesh::TriMesh; atol::Float64=1e-12)
    isfinite(atol) && atol >= 0.0 ||
        throw(ArgumentError(
            "PeriodicEFIE coplanarity tolerance must be finite and " *
            "nonnegative, got $atol"))
    zvals = @view mesh.xyz[3, :]
    zmin = minimum(zvals)
    zmax = maximum(zvals)
    spread = abs(zmax - zmin)
    if !_periodic_coordinate_within(zmax, zmin, atol)
        throw(ArgumentError(
            "PeriodicEFIE requires a coplanar unit-cell mesh with z spread " *
            "<= $atol; got z spread=$spread. Project the mesh vertices " *
            "onto one z plane before assembly."
        ))
    end
end

# Does the metal meet its own image along an edge? Then the basis needs Bloch pairs.
function _mesh_has_unitcell_boundary_edges(mesh::TriMesh, lattice::PeriodicLattice;
                                           atol_abs::Float64=1e-12,
                                           atol_rel::Float64=1e-9,
                                           max_cache_bytes::Integer=
                                               _default_max_dense_payload_bytes())
    isfinite(atol_abs) && atol_abs >= 0.0 ||
        throw(ArgumentError(
            "atol_abs must be finite and nonnegative, got $atol_abs"))
    isfinite(atol_rel) && 0.0 <= atol_rel < 0.5 ||
        throw(ArgumentError(
            "atol_rel must be finite and in [0, 0.5), got $atol_rel"))
    absolute_tolerance = min(lattice.dx, lattice.dy) > 2atol_abs ?
        atol_abs : 0.0
    tol_x = max(absolute_tolerance, atol_rel * lattice.dx)
    tol_y = max(absolute_tolerance, atol_rel * lattice.dy)
    x_edges = _periodic_cell_edges(mesh, 1, lattice.dx, tol_x)
    y_edges = _periodic_cell_edges(mesh, 2, lattice.dy, tol_y)
    wide = _wider_than_period(mesh, 1, lattice.dx, tol_x) ||
           _wider_than_period(mesh, 2, lattice.dy, tol_y)
    isnothing(x_edges) && isnothing(y_edges) && !wide && return false

    Nt = ntriangles(mesh)
    edge_record_count = Base.checked_mul(3, Nt)
    BoundaryEdge = @NamedTuple{t::Int, r1::Vec3, r2::Vec3}
    raw_bytes = BigInt(edge_record_count) *
                (sizeof(NTuple{3,Int}) + 2 * sizeof(BoundaryEdge)) +
                BigInt(Nt) * 2 * sizeof(Vec3)
    estimated_bytes = cld(5 * raw_bytes, 4)
    estimated_bytes <= typemax(Int) ||
        throw(ArgumentError(
            "periodic boundary-edge workspace estimate overflows Int"))
    _enforce_periodic_efie_cache_limit(
        Int(estimated_bytes), max_cache_bytes,
        "periodic boundary-edge workspace")
    edge_records = Vector{NTuple{3,Int}}(undef, edge_record_count)
    record_idx = 1
    for t in 1:Nt
        for le in 1:3
            v1 = mesh.tri[le, t]
            v2 = mesh.tri[mod1(le + 1, 3), t]
            edge_records[record_idx] = (minmax(v1, v2)..., t)
            record_idx += 1
        end
    end
    sort!(edge_records)

    sides = ntuple(_ -> BoundaryEdge[], 4)
    open_edges = BoundaryEdge[]
    first_record = 1
    while first_record <= edge_record_count
        next_edge = first_record + 1
        @inbounds while next_edge <= edge_record_count &&
                        edge_records[next_edge][1:2] == edge_records[first_record][1:2]
            next_edge += 1
        end
        if next_edge != first_record + 1
            first_record = next_edge
            continue
        end

        va, vb, t = edge_records[first_record]
        edge = (; t, r1=_mesh_vertex(mesh, va), r2=_mesh_vertex(mesh, vb))
        flags = _boundary_side_flags(mesh, va, vb, x_edges, y_edges, tol_x, tol_y)
        foreach((side, on_side) -> on_side && push!(side, edge), sides, Tuple(flags))
        wide && push!(open_edges, edge)
        first_record = next_edge
    end

    wide && _assert_no_image_overlap(
        mesh, unique(edge.t for edge in open_edges), (lattice.dx, lattice.dy))
    xmin, xmax, ymin, ymax = sides
    return any(!isempty, _facing_boundary_edges(xmin, xmax, 2, tol_y)) ||
           any(!isempty, _facing_boundary_edges(ymin, ymax, 1, tol_x)) ||
           (wide && !isempty(_inner_image_contacts(
               open_edges, (lattice.dx, lattice.dy),
               max(tol_x, tol_y, _PERIOD_ROUNDING * min(lattice.dx, lattice.dy)))))
end

function _assert_boundary_touching_periodic_mesh_requires_bloch(mesh::TriMesh,
                                                                lattice::PeriodicLattice,
                                                                rwg::Union{Nothing,RWGData}=nothing;
                                                                max_cache_bytes::Integer=
                                                                    _default_max_dense_payload_bytes())
    isnothing(rwg) && return
    rwg.has_periodic_bloch && return
    _mesh_has_unitcell_boundary_edges(
        mesh, lattice; max_cache_bytes=max_cache_bytes) || return
    throw(ArgumentError(
        "Mesh has conductor boundary edges on the unit-cell boundary, but RWG basis " *
        "does not carry Bloch-periodic boundary pairing. Build RWG with " *
        "`build_rwg_periodic(mesh, lattice; ...)` for boundary-touching periodic cells."
    ))
end

"""
    assemble_Z_efie_periodic(mesh, rwg, k, lattice;
                             quad_order=3, eta0=376.730313668,
                             max_work_bytes=Sys.free_memory(),
                             max_cache_bytes=Sys.free_memory(),
                             max_adjacency_pairs=20_000_000,
                             max_green_terms=20_000_000_000)

Assemble the dense periodic EFIE matrix `Z_per ∈ C^{N×N}` for a unit cell
with 2D periodicity defined by `lattice::PeriodicLattice`.

Strategy:
  Z_per = Z_free + Z_correction

- Z_free: standard free-space EFIE (with singularity extraction for self-cells)
- Z_correction: image sum using ΔG = G_per - G_0. Triangles that touch the images
  of others across the cell edge are integrated as neighbors in one mesh

Both use the mixed-potential form:
  Z_mn = -iωμ₀ [ ∫∫ f_m·f_n G dS dS' - (1/k²) ∫∫ (∇·f_m)(∇'·f_n) G dS dS' ]

`max_work_bytes` bounds the three dense matrices. `max_cache_bytes` bounds
each sequential auxiliary cache and the boundary-edge validation workspace,
while `max_adjacency_pairs` bounds free-space triangle adjacency records.
`max_green_terms` bounds the work of the Ewald sums: one term is one periodic image
for one pair of quadrature points, or one Floquet order at one quadrature point.
Images and orders that are too weak to change a result are left out and not counted.
"""
function assemble_Z_efie_periodic(mesh::TriMesh, rwg::RWGData, k,
                                  lattice::PeriodicLattice;
                                  quad_order::Int=3,
                                  eta0::Float64=376.730313668,
                                  max_work_bytes::Integer=_default_max_dense_payload_bytes(),
                                  max_cache_bytes::Integer=
                                      _default_max_dense_payload_bytes(),
                                  max_adjacency_pairs::Integer=
                                      _DEFAULT_MAX_EFIE_ADJACENCY_PAIRS,
                                  max_green_terms::Integer=
                                      _DEFAULT_MAX_PERIODIC_GREEN_TERMS)
    _validate_mesh_rwg_pair(mesh, rwg)
    work_bytes = _checked_array_payload_bytes(
        ComplexF64, 3, rwg.nedges, rwg.nedges;
        label="periodic EFIE dense work matrices")
    work_limit = _validated_resource_limit("max_work_bytes", max_work_bytes)
    _enforce_payload_limit(
        work_bytes, work_limit,
        "periodic EFIE dense work matrices", "max_work_bytes")
    cache_limit = _validated_resource_limit(
        "max_cache_bytes", max_cache_bytes)
    adjacency_limit = _validated_nonnegative_resource_limit(
        "max_adjacency_pairs", max_adjacency_pairs)
    green_limit = _validated_resource_limit(
        "max_green_terms", max_green_terms)
    tri_quad_rule(quad_order)

    kw = _validated_lattice_wavenumber(k, lattice)
    _validated_efie_prefactors(kw, eta0)
    _assert_coplanar_periodic_mesh(mesh)
    _assert_boundary_touching_periodic_mesh_requires_bloch(
        mesh, lattice, rwg; max_cache_bytes=cache_limit)

    # Step 1: Free-space EFIE (handles self-cell singularity)
    Z_free = assemble_Z_efie(mesh, rwg, kw;
                             quad_order=quad_order, eta0=eta0,
                             mesh_precheck=false,
                             max_output_bytes=work_limit,
                             max_cache_bytes=cache_limit,
                             max_adjacency_pairs=adjacency_limit)

    # Step 2: Periodic image correction with product quadrature
    Z_corr = _assemble_periodic_correction(mesh, rwg, kw, lattice;
                                            quad_order=quad_order, eta0=eta0,
                                            max_cache_bytes=cache_limit,
                                            max_green_terms=green_limit)

    Z_periodic = Z_free + Z_corr

    # Step 3: Accurate integrals for images that touch across the cell edge
    _correct_close_images!(Z_periodic, mesh, rwg, kw, lattice;
                           quad_order=quad_order, eta0=eta0,
                           max_cache_bytes=cache_limit,
                           max_adjacency_pairs=adjacency_limit)
    all(isfinite, Z_periodic) ||
        throw(OverflowError(
            "periodic EFIE matrix contains entries outside the " *
            "representable ComplexF64 range"))
    return Z_periodic
end

"""
Return `true` when the assembled periodic correction `Z_corr` is provably
symmetric (`Z_corr[m,n] == Z_corr[n,m]`), so the assembly may compute only the
upper triangle and mirror it (matching `assemble_Z_efie`).

Symmetry requires BOTH:

1. Zero Bloch phase (`kx_bloch == ky_bloch == 0`): the quasi-periodic correction
   is then reciprocal, `ΔG(a,b) == ΔG(b,a)`, so the kernel is symmetric.
2. Real RWG coefficients: with real `f_m`/`∇·f_m` the entry kernel
   `dot(f_m,f_n) - conj(∇·f_m)(∇·f_n)/k²` is symmetric under `m↔n`.

Both are needed independently: a Bloch-paired RWG carrying complex coefficients
combined with a zero-phase lattice (a mismatched build) yields a reciprocal `ΔG`
but a *non*-symmetric `Z_corr`. Checking the coefficients directly guards that
case rather than trusting `kx_bloch/ky_bloch` alone. Boundary-paired RWGs built
at normal incidence have phase `exp(0)=1`, so their coefficients are real and the
fast path still applies.
"""
function _periodic_correction_is_symmetric(rwg::RWGData, lattice::PeriodicLattice)
    (iszero(lattice.kx_bloch) && iszero(lattice.ky_bloch)) || return false
    all(isreal, rwg.coeff_plus) || return false
    all(isreal, rwg.coeff_minus) || return false
    return true
end

# Merge the rows accumulated for one source triangle into the global matrix.
# A task holds each row lock only once per source triangle, rather than once per
# scalar contribution. This bounds synchronization overhead while keeping the
# per-task scratch proportional to the number of basis functions incident on one
# triangle.
function _merge_periodic_triangle_rows!(
        Z, row_locks, row_buffer,
        incidence::_PeriodicTriangleIncidence,
        incident_range::UnitRange{Int})
    N = size(Z, 2)
    @inbounds for (slot, incident_idx) in enumerate(incident_range)
        m_idx, _ = incidence.entries[incident_idx]
        row_lock = row_locks[m_idx]
        lock(row_lock)
        try
            for n_idx in 1:N
                Z[m_idx, n_idx] += row_buffer[slot, n_idx]
            end
        finally
            unlock(row_lock)
        end
    end
    return nothing
end

# The symmetric triangle-pair sweep stores half of every same-triangle block
# and one orientation of every distinct-triangle block. Reciprocity then makes
# P + transpose(P) the complete matrix. This in-place form avoids allocating a
# transposed copy.
function _complete_periodic_triangle_symmetry!(Z)
    N = size(Z, 1)
    @inbounds for m_idx in 1:N
        Z[m_idx, m_idx] += Z[m_idx, m_idx]
        for n_idx in (m_idx + 1):N
            z = Z[m_idx, n_idx] + Z[n_idx, m_idx]
            Z[m_idx, n_idx] = z
            Z[n_idx, m_idx] = z
        end
    end
    return Z
end

# The image of a triangle can touch or nearly touch another triangle. This
# happens where metal reaches the cell edge and where a layer lies closer to its
# mirror layer than one triangle size. The image kernel is then as singular as
# in free space. For these pairs replace the product quadrature of the image
# term by the rule that the free-space assembly uses for triangles that touch or
# lie close together.
#
# `depth` is the distance to the mirror layer, or zero for the images in the
# plane of the metal. `weight` is the sign of the image term in `Z`.
function _correct_close_images!(
        Z::Matrix{ComplexF64}, mesh::TriMesh, rwg::RWGData, k::Float64,
        lattice::PeriodicLattice;
        depth::Float64=0.0, weight::Int=1,
        quad_order::Int, eta0::Float64,
        max_cache_bytes::Integer, max_adjacency_pairs::Integer)
    Nt = ntriangles(mesh)
    incidence = _build_periodic_triangle_incidence(rwg, Nt)
    active = [t for t in 1:Nt if !isempty(_periodic_incidence_range(incidence, t))]
    isempty(active) && return Z
    centers = [triangle_center(mesh, t) for t in 1:Nt]
    radii = [_panel_radius(
        ntuple(i -> _mesh_vertex(mesh, mesh.tri[i, t]), 3), centers[t]) for t in 1:Nt]
    # Boxes around the spheres, with the margin of the sphere test.
    reach = _CLOSE_PAIR_MARGIN .* radii
    lower = reduce((a, b) -> min.(a, b), (centers[t] .- reach[t] for t in active))
    upper = reduce((a, b) -> max.(a, b), (centers[t] .+ reach[t] for t in active))
    reaches(t, shift) = all(centers[t] .+ shift .+ reach[t] .>= lower) &&
                        all(centers[t] .+ shift .- reach[t] .<= upper)

    # Pairs (observation, source) whose bounding spheres meet once the source
    # triangle is moved by `shift`.
    pairs = Tuple{Vec3,ComplexF64,Int,Int}[]
    Ns = lattice.N_spatial
    for m in -Ns:Ns, n in -Ns:Ns
        iszero(m) && iszero(n) && iszero(depth) && continue
        sx, sy = m * lattice.dx, n * lattice.dy
        shift = Vec3(sx, sy, -depth)
        all(isfinite, shift) || continue
        sources = [t for t in active if reaches(t, shift)]
        isempty(sources) && continue
        tests = [t for t in active if reaches(t, -shift)]
        phase = _periodic_spatial_image_phase(lattice, m, n, sx, sy)
        for tm in tests, tn in sources
            _panel_bounds_overlap(centers[tm] - shift, radii[tm],
                                  centers[tn], radii[tn]) &&
                push!(pairs, (shift, phase, tm, tn))
        end
    end
    isempty(pairs) && return Z

    c = _build_efie_cache(mesh, rwg, k; quad_order=quad_order, eta0=eta0,
                          max_cache_bytes=max_cache_bytes,
                          max_adjacency_pairs=max_adjacency_pairs)
    symmetric = _periodic_correction_is_symmetric(rwg, lattice)
    factor = -1im * c.omega_mu0 * weight
    for (shift, phase, tm, tn) in pairs
        points = [r - shift for r in c.quad_pts[tm]]
        area = (2 * c.areas[tm]) * (2 * c.areas[tn])
        for a in _periodic_incidence_range(incidence, tm)
            m, itm = incidence.entries[a]
            fm, fm_hi = _rwg_vals(c, m, itm), _rwg_vals_hi(c, m, itm)
            div_m = c.div_vals[itm, m]
            for b in _periodic_incidence_range(incidence, tn)
                n, itn = incidence.entries[b]
                symmetric && m > n && continue
                fn, fn_hi = _rwg_vals(c, n, itn), _rwg_vals_hi(c, n, itn)
                div_n = c.div_vals[itn, n]
                accurate = _close_cell(
                    c, tm, tn, fm_hi, fn_hi, div_m, div_n, shift)
                charge = conj(div_m) * div_n * c.inv_k2
                product = zero(ComplexF64)
                @inbounds for j in 1:c.Nq, i in 1:c.Nq
                    G = _greens_unchecked(points[i], c.quad_pts[tn][j], c.k)
                    product += (dot(fm[i], fn[j]) - charge) * G *
                               (c.wq[i] * c.wq[j] * area)
                end
                change = factor * phase * (accurate - product)
                Z[m, n] += change
                symmetric && m != n && (Z[n, m] += change)
            end
        end
    end
    return Z
end

# Transforms of the basis functions for a batch of Floquet orders,
#     a_n = ∫ f_n exp(iκ·r) dS   and   b_n = (1/k) ∫ ∇·f_n exp(iκ·r) dS,
# with the quadrature of the spatial part. Order j has a_n in the rows 3j - 2 and
# 3j - 1 and b_n in the row 3j.
function _periodic_transforms!(
        transforms, cache::_PeriodicEFIEGeometryCache, orders, k::Float64)
    fill!(transforms, zero(ComplexF64))
    phases = Vector{ComplexF64}(undef, length(orders))
    @inbounds for t in eachindex(cache.areas)
        incident = _periodic_incidence_range(cache.incidence, t)
        isempty(incident) && continue
        for q in 1:cache.Nq
            r = cache.quad_pts[t][q]
            weight = 2 * cache.areas[t] * cache.wq[q]
            for (j, order) in enumerate(orders)
                phases[j] = weight * conj(_periodic_transverse_phase(
                    order.kappa_x, order.kappa_y, r[1], r[2]))
            end
            for entry in incident
                n, side = cache.incidence.entries[entry]
                f = cache.rwg_vals[n][side][q]
                charge = cache.div_vals[side, n] / k
                for j in eachindex(phases)
                    transforms[3j - 2, n] += phases[j] * f[1]
                    transforms[3j - 1, n] += phases[j] * f[2]
                    transforms[3j, n] += phases[j] * charge
                end
            end
        end
    end
    return transforms
end

# Add `scale` times the spectral part of the Ewald sum. An order contributes
#     weight (conj(a_m)·a_n - conj(b_m) b_n).
#
# The part 1/(2i kz) of an order close to grazing needs another form. Along the
# direction of travel the vector and the scalar potential cancel up to the factor
# (kz/k)². Product quadrature misses this cancellation slightly, and 1/kz would
# magnify the difference. The transform gives the exact remainder: the component
# across the direction of travel, and (kz/k)² times the component along it. The
# metal is horizontal, so the part is the same for every distance of the layers.
function _add_periodic_orders!(
        Z::Matrix{ComplexF64}, cache::_PeriodicEFIEGeometryCache,
        k::Float64, scale::Float64)
    N = size(Z, 1)
    orders = cache.orders
    rows = 3 * min(length(orders), _PERIODIC_ORDER_BATCH)
    transforms = Matrix{ComplexF64}(undef, rows, N)
    weighted = Matrix{ComplexF64}(undef, rows, N)
    for start in 1:_PERIODIC_ORDER_BATCH:length(orders)
        batch = @view orders[start:min(start + _PERIODIC_ORDER_BATCH - 1, end)]
        A = @view transforms[1:(3 * length(batch)), :]
        W = @view weighted[1:(3 * length(batch)), :]
        _periodic_transforms!(A, cache, batch, k)
        for (j, order) in enumerate(batch)
            kappa = hypot(order.kappa_x, order.kappa_y)
            near_grazing = !iszero(order.singular)
            ux, uy = near_grazing ?
                (order.kappa_x / kappa, order.kappa_y / kappa) : (0.0, 0.0)
            @inbounds for n in 1:N
                ax, ay = A[3j - 2, n], A[3j - 1, n]
                wx, wy = order.weight * ax, order.weight * ay
                if near_grazing
                    along = (order.kz / k)^2 * (ux * ax + uy * ay)
                    across = ux * ay - uy * ax
                    wx += order.singular * (ux * along - uy * across)
                    wy += order.singular * (uy * along + ux * across)
                end
                W[3j - 2, n] = scale * wx
                W[3j - 1, n] = scale * wy
                W[3j, n] = -scale * order.weight * A[3j, n]
            end
        end
        mul!(Z, A', W, true, true)
    end
    return Z
end

# Add the spatial part of the Ewald sum by product quadrature over all pairs of
# triangles. With `symmetric`, only one orientation of every pair is added.
function _add_periodic_images!(
        Z::Matrix{ComplexF64}, cache::_PeriodicEFIEGeometryCache,
        table::_EwaldKernelTable, depth::Float64, inv_k2::Float64, symmetric::Bool)
    N = size(Z, 1)
    Nt = length(cache.areas)
    Nq = cache.Nq
    incidence = cache.incidence
    images = cache.images

    # Partition source triangles across tasks. Each task owns only a small
    # `max_incident×N` row buffer and one quadrature slab; completed rows are
    # merged under per-output-row locks. `@spawn` tasks may migrate between
    # threads, so scratch is bound to chunk index `c`, not `threadid()`.
    # Interleaved chunks balance the triangular symmetric sweep.
    row_locks = [Threads.SpinLock() for _ in 1:N]
    @sync for c in 1:cache.ntasks
        Threads.@spawn begin
            slab = Matrix{ComplexF64}(undef, Nq, Nq)
            row_buffer = zeros(ComplexF64, incidence.max_incident, N)
            for ts in c:cache.ntasks:Nt
                incident_s = _periodic_incidence_range(incidence, ts)
                isempty(incident_s) && continue
                fill!(row_buffer, zero(ComplexF64))
                points_s = cache.quad_pts[ts]

                @inbounds for tn in (symmetric ? ts : 1):Nt
                    incident_t = _periodic_incidence_range(incidence, tn)
                    isempty(incident_t) && continue
                    points_t = cache.quad_pts[tn]
                    # The pair of a triangle with itself occurs in P and in
                    # transpose(P) of the symmetry completion, so it counts half.
                    area = (2 * cache.areas[ts]) * (2 * cache.areas[tn]) / 4π *
                           (symmetric && tn == ts ? 0.5 : 1.0)
                    for qn in 1:Nq, qm in 1:Nq
                        displacement = points_s[qm] - points_t[qn]
                        slab[qm, qn] = area * cache.wq[qm] * cache.wq[qn] *
                            _ewald_spatial_sum(table, images,
                                displacement[1], displacement[2], depth^2)
                    end

                    for (source_slot, source_idx) in enumerate(incident_s)
                        m_idx, itm = incidence.entries[source_idx]
                        fm = cache.rwg_vals[m_idx][itm]
                        div_m = conj(cache.div_vals[itm, m_idx]) * inv_k2
                        for target_idx in incident_t
                            n_idx, itn = incidence.entries[target_idx]
                            fn = cache.rwg_vals[n_idx][itn]
                            charge = div_m * cache.div_vals[itn, n_idx]
                            value = zero(ComplexF64)
                            for qn in 1:Nq, qm in 1:Nq
                                value += (dot(fm[qm], fn[qn]) - charge) * slab[qm, qn]
                            end
                            row_buffer[source_slot, n_idx] += value
                        end
                    end
                end
                _merge_periodic_triangle_rows!(
                    Z, row_locks, row_buffer, incidence, incident_s)
            end
        end
    end
    return Z
end

"""
Assemble the interaction of the metal with its periodic images as the matrix of the
mixed-potential form. For `depth == 0` the kernel is ΔG = G_per - G_0, the correction to
the free-space matrix. For `depth > 0` it is the complete G_per at this distance, the
interaction with a mirror layer. Product quadrature serves all entries.
`_correct_close_images!` later corrects the pairs whose images touch or nearly touch.

Memory: each pair of triangles `(ts, tn)` is streamed through one `Nq×Nq` block and
scattered into one global `N×N` result through per-task row buffers. The scratch is
`O(nthreads·(Nq² + dmax·N))`, where `dmax` is the largest number of RWGs on one
triangle, plus two matrices with three rows for each of the
`_PERIODIC_ORDER_BATCH` Floquet orders in work.

The auxiliary-cache estimate includes quadrature geometry, compact
triangle-to-RWG incidence, the lists of images and orders, their transforms, row
locks, and all task slabs/row buffers. It excludes the dense result, which the
public entry point charges to `max_work_bytes`.

Symmetry: when `_periodic_correction_is_symmetric` holds, only the triangles
`tn ≥ ts` are evaluated. The other half follows from reciprocity after the
parallel sweep.
"""
function _assemble_periodic_block(mesh::TriMesh, rwg::RWGData, k,
                                  lattice::PeriodicLattice, depth::Float64;
                                  quad_order::Int=3,
                                  eta0::Float64=376.730313668,
                                  max_cache_bytes::Integer=
                                      _default_max_dense_payload_bytes(),
                                  max_green_terms::Integer=
                                      _DEFAULT_MAX_PERIODIC_GREEN_TERMS)
    kw = _validated_lattice_wavenumber(k, lattice)
    N = rwg.nedges
    _, inv_k2, omega_mu0 = _validated_efie_prefactors(kw, eta0)
    cache = _build_periodic_efie_geometry_cache(
        mesh, rwg, lattice, depth;
        quad_order=quad_order,
        max_cache_bytes=max_cache_bytes,
        max_green_terms=max_green_terms)
    Z = zeros(ComplexF64, N, N)
    iszero(cache.incidence.active_triangles) && return Z
    symmetric = _periodic_correction_is_symmetric(rwg, lattice)
    _add_periodic_images!(Z, cache, _EwaldKernelTable(lattice), depth, inv_k2, symmetric)
    _add_periodic_orders!(Z, cache, kw, symmetric ? 0.5 : 1.0)
    symmetric && _complete_periodic_triangle_symmetry!(Z)
    Z .*= -1im * omega_mu0
    all(isfinite, Z) ||
        throw(OverflowError(
            "periodic EFIE image interaction contains entries outside the " *
            "representable ComplexF64 range"))
    return Z
end

_assemble_periodic_correction(mesh::TriMesh, rwg::RWGData, k,
                              lattice::PeriodicLattice; options...) =
    _assemble_periodic_block(mesh, rwg, k, lattice, 0.0; options...)
