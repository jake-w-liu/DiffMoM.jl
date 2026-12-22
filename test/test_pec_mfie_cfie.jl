# PEC MFIE and CFIE: independent quadrature, Maxwell-consistency, Mie, resonance,
# fast-operator, and sensitivity checks.
module PECMFIECFIETests

using Test
using LinearAlgebra
using Random
using StaticArrays
using SpecialFunctions: sphericalbesselj
using DiffMoM

# ─── Geometry helpers ──────────────────────────────────────────────────────

# Subdivided icosahedron projected onto a sphere, faces oriented outward.
function icosphere(radius::Float64, nsub::Int)
    t = (1 + sqrt(5)) / 2
    verts = Vec3[
        Vec3(-1, t, 0), Vec3(1, t, 0), Vec3(-1, -t, 0), Vec3(1, -t, 0),
        Vec3(0, -1, t), Vec3(0, 1, t), Vec3(0, -1, -t), Vec3(0, 1, -t),
        Vec3(t, 0, -1), Vec3(t, 0, 1), Vec3(-t, 0, -1), Vec3(-t, 0, 1),
    ]
    faces = [
        (1, 12, 6), (1, 6, 2), (1, 2, 8), (1, 8, 11), (1, 11, 12),
        (2, 6, 10), (6, 12, 5), (12, 11, 3), (11, 8, 7), (8, 2, 9),
        (4, 10, 5), (4, 5, 3), (4, 3, 7), (4, 7, 9), (4, 9, 10),
        (5, 10, 6), (3, 5, 12), (7, 3, 11), (9, 7, 8), (10, 9, 2),
    ]
    vlist = [v / norm(v) for v in verts]
    index = Dict{Vec3,Int}(v => i for (i, v) in enumerate(vlist))
    function midpoint(a, b)
        m = (a + b) / 2
        m /= norm(m)
        haskey(index, m) && return index[m]
        push!(vlist, m)
        index[m] = length(vlist)
        return length(vlist)
    end
    for _ in 1:nsub
        refined = NTuple{3,Int}[]
        for (i1, i2, i3) in faces
            a, b, c = vlist[i1], vlist[i2], vlist[i3]
            m12 = midpoint(a, b); m23 = midpoint(b, c); m31 = midpoint(c, a)
            append!(refined, ((i1, m12, m31), (i2, m23, m12),
                              (i3, m31, m23), (m12, m23, m31)))
        end
        faces = refined
    end
    xyz = radius .* reduce(hcat, vlist)
    tri = zeros(Int, 3, length(faces))
    for (j, (i1, i2, i3)) in enumerate(faces)
        a, b, c = Vec3(xyz[:, i1]...), Vec3(xyz[:, i2]...), Vec3(xyz[:, i3]...)
        if dot(cross(b - a, c - a), (a + b + c) / 3) < 0
            i2, i3 = i3, i2
        end
        tri[:, j] = [i1, i2, i3]
    end
    return TriMesh(xyz, tri)
end

flipped(mesh::TriMesh) = TriMesh(copy(mesh.xyz), mesh.tri[[1, 3, 2], :])

# Axis-aligned box with each face split into 2n² triangles, outward winding.
function box_mesh(lx, ly, lz, n)
    points = Dict{NTuple{3,Int},Int}()
    xyz = Vec3[]
    tri = NTuple{3,Int}[]
    vid(i, j, l) = get!(points, (i, j, l)) do
        push!(xyz, Vec3(lx * i / n, ly * j / n, lz * l / n))
        length(xyz)
    end
    center = Vec3(lx, ly, lz) / 2
    for axis in 1:3, side in (0, n)
        for a in 0:n-1, b in 0:n-1
            corner(p, q) = axis == 1 ? vid(side, p, q) :
                           axis == 2 ? vid(p, side, q) : vid(p, q, side)
            quad = (corner(a, b), corner(a + 1, b), corner(a + 1, b + 1),
                    corner(a, b + 1))
            for (i1, i2, i3) in ((quad[1], quad[2], quad[3]),
                                 (quad[1], quad[3], quad[4]))
                p1, p2, p3 = xyz[i1], xyz[i2], xyz[i3]
                if dot(cross(p2 - p1, p3 - p1), (p1 + p2 + p3) / 3 - center) < 0
                    i2, i3 = i3, i2
                end
                push!(tri, (i1, i2, i3))
            end
        end
    end
    return TriMesh(reduce(hcat, xyz), reduce(hcat, [collect(t) for t in tri]))
end

# ─── Independent reference quadrature for touching triangle pairs ───────────
# Own Gauss-Legendre nodes, Green gradient, and geometry: polar coordinates
# about the closest point of the source triangle with a sinh radial map, and
# a geometrically graded outer rule toward the shared edge or vertex.

function gl01(n)
    F = eigen(SymTridiagonal(zeros(n), [i / sqrt(4.0i^2 - 1) for i in 1:n-1]))
    return (F.values .+ 1) ./ 2, F.vectors[1, :] .^ 2
end

function graded01(n, levels; left=true, right=false)
    x, w = gl01(n)
    breaks = [0.0, 1.0]
    left && append!(breaks, [2.0^-j for j in 1:levels])
    right && append!(breaks, [1 - 2.0^-j for j in 1:levels])
    breaks = sort(unique(breaks))
    nodes = Float64[]; weights = Float64[]
    for i in 1:length(breaks)-1
        a, b = breaks[i], breaks[i+1]
        append!(nodes, a .+ (b - a) .* x)
        append!(weights, (b - a) .* w)
    end
    return nodes, weights
end

ref_grad_green(r, rp, k) = (d = r - rp; R = norm(d);
    (-(1 + im * k * R) * exp(-im * k * R) / (4π * R^3)) * d)

function closest_point(p, a, b, c)
    ab = b - a; ac = c - a; ap = p - a
    d1 = dot(ab, ap); d2 = dot(ac, ap)
    (d1 <= 0 && d2 <= 0) && return a
    bp = p - b; d3 = dot(ab, bp); d4 = dot(ac, bp)
    (d3 >= 0 && d4 <= d3) && return b
    vc = d1 * d4 - d3 * d2
    (vc <= 0 && d1 >= 0 && d3 <= 0) && return a + (d1 / (d1 - d3)) * ab
    cp = p - c; d5 = dot(ab, cp); d6 = dot(ac, cp)
    (d6 >= 0 && d5 <= d6) && return c
    vb = d5 * d2 - d1 * d6
    (vb <= 0 && d2 >= 0 && d6 <= 0) && return a + (d2 / (d2 - d6)) * ac
    va = d3 * d6 - d5 * d4
    (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) &&
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b)
    s = 1 / (va + vb + vc)
    return a + ab * (vb * s) + ac * (vc * s)
end

# ∫_T ∇_r G(r,r') × (r' - p_j) dS' for the three free vertices p_j.
function ref_inner(r, V, ps, k; nt, ns)
    ν = normalize(cross(V[2] - V[1], V[3] - V[1]))
    ξ = r - dot(r - V[1], ν) * ν
    ξs = closest_point(ξ, V...)
    δ = norm(r - ξs)
    tx, tw = gl01(nt); sx, sw = gl01(ns)
    acc = [zero(SVector{3,ComplexF64}) for _ in 1:3]
    for (A, B) in ((V[1], V[2]), (V[2], V[3]), (V[3], V[1]))
        a = A - ξs; b = B - ξs
        J = dot(cross(a, b), ν)
        J <= 1e-14 * norm(a) * norm(b) && continue
        for (t, wt) in zip(tx, tw)
            d = (1 - t) * a + t * b
            ε = δ / norm(d)
            us, uw = if ε >= 1
                sx, sw
            else
                smax = asinh(1 / ε)
                ε .* sinh.(smax .* sx), ε .* cosh.(smax .* sx) .* smax .* sw
            end
            for (u, wu) in zip(us, uw)
                rp = ξs + u * d
                g = ref_grad_green(r, rp, k) * (wt * wu * J * u)
                for j in 1:3
                    acc[j] += cross(g, rp - ps[j])
                end
            end
        end
    end
    return acc
end

# Reference block B[lm, ln] = ∫_{tm} f_m · [n̂ × ∫_{tn} ∇G × f_n dS'] dS for
# f = s (r - p), from the RWG definitions (independent of the MFIE cache).
function reference_pair_block(mesh, rwg, tm, tn, bases_m, bases_n, k;
                              n=8, levels=16, nt=24, ns=32)
    vert(t) = ntuple(i -> Vec3(mesh.xyz[:, mesh.tri[i, t]]...), 3)
    half(b, t) = t == rwg.tplus[b] ?
        (rwg.len[b] / (2rwg.area_plus[b]), Vec3(mesh.xyz[:, rwg.vplus_opp[b]]...)) :
        (-rwg.len[b] / (2rwg.area_minus[b]), Vec3(mesh.xyz[:, rwg.vminus_opp[b]]...))
    Vm, Vn = vert(tm), vert(tn)
    hm = [half(b, tm) for b in bases_m]
    hn = [half(b, tn) for b in bases_n]
    nm = normalize(cross(Vm[2] - Vm[1], Vm[3] - Vm[1]))
    twice_area = norm(cross(Vm[2] - Vm[1], Vm[3] - Vm[1]))
    shared = [v for v in Vm if any(==(v), Vn)]
    points = Vec3[]; weights = Float64[]
    if length(shared) == 2
        P, Q = shared
        O = only([v for v in Vm if v != P && v != Q])
        xs, xw = graded01(n, levels; left=true, right=true)
        ys, yw = graded01(n, levels)
        for (x, wx) in zip(xs, xw), (y, wy) in zip(ys, yw)
            E = P + x * (Q - P)
            push!(points, E + y * (O - E)); push!(weights, wx * wy * twice_area * (1 - y))
        end
    else
        Vs = only(shared)
        A, B = [v for v in Vm if v != Vs]
        us, uw = graded01(n, levels)
        ts, tw = gl01(3n)
        for (u, wu) in zip(us, uw), (t, wt) in zip(ts, tw)
            push!(points, Vs + u * ((1 - t) * (A - Vs) + t * (B - Vs)))
            push!(weights, wu * wt * twice_area * u)
        end
    end
    block = zeros(ComplexF64, 3, 3)
    ps = Tuple(last.(hn))
    for (r, w) in zip(points, weights)
        I = ref_inner(r, Vn, ps, k; nt=nt, ns=ns)
        for ln in 1:3, lm in 1:3
            τ = first(hm[lm]) * cross(r - last(hm[lm]), nm)
            block[lm, ln] += w * first(hn[ln]) * sum(τ .* I[ln])
        end
    end
    return block
end

# ─── Mie reference in the package convention ───────────────────────────────
# Package Mie amplitudes use outgoing h^(2) (exp(+iωt)), S = -conj(S_BH); with
# E ~ E∞ exp(-ikr)/r the scattered far field is
#   E∞ = (i/k) E0 [S2 c_par e_par_s + S1 c_perp e_perp].
function mie_farfield(k, a, khat, pol, rhat)
    e_perp = cross(khat, rhat)
    norm(e_perp) < 1e-12 && (e_perp = cross(khat,
        abs(khat[1]) < 0.9 ? Vec3(1, 0, 0) : Vec3(0, 1, 0)))
    e_perp = normalize(e_perp)
    e_par_i = normalize(cross(e_perp, khat))
    e_par_s = normalize(cross(e_perp, rhat))
    S1, S2 = mie_s1s2_pec(k * a, clamp(dot(khat, rhat), -1.0, 1.0))
    return (im / k) * (S2 * dot(pol, e_par_i) * e_par_s +
                       S1 * dot(pol, e_perp) * e_perp)
end

function farfield_and_mie(mesh, rwg, k, a, I, khat, pol; grid=make_sph_grid(12, 24))
    NΩ = size(grid.rhat, 2)
    E = compute_farfield(radiation_vectors(mesh, rwg, grid, k), I, NΩ)
    Eref = reduce(hcat, [mie_farfield(k, a, khat, pol, Vec3(grid.rhat[:, q]...))
                         for q in 1:NΩ])
    return E, Eref, grid
end

relerr(x, y) = norm(x - y) / norm(y)

function solve_sphere(mesh, rwg, k, formulation, khat, pol; kwargs...)
    Z = assemble_Z_pec(mesh, rwg, k; formulation=formulation, kwargs...)
    v = assemble_excitation(mesh, rwg, make_plane_wave(k * khat, 1.0, pol);
                            formulation=formulation)
    return Z, v, Z \ v
end

# First zeros of j1 (TE-type) and d/dx[x j1(x)] = x j0 - j1 (TM-type).
function bessel_root(f, a, b)
    fa = f(a)
    for _ in 1:200
        m = (a + b) / 2
        fm = f(m)
        (fm == 0 || b - a <= 4eps(m)) && return m
        sign(fm) == sign(fa) ? (a = m; fa = fm) : (b = m)
    end
    return (a + b) / 2
end
const KA_TE = bessel_root(x -> sphericalbesselj(1, x), 4.0, 5.0)
const KA_TM = bessel_root(x -> x * sphericalbesselj(0, x) - sphericalbesselj(1, x), 2.5, 3.0)

function golden_min(f, a, b; iterations=GOLDEN_ITERATIONS)
    φ = (sqrt(5) - 1) / 2
    c = b - φ * (b - a); d = a + φ * (b - a)
    fc = f(c); fd = f(d)
    for _ in 1:iterations
        if fc < fd
            b, d, fd = d, c, fc
            c = b - φ * (b - a); fc = f(c)
        else
            a, c, fc = c, d, fd
            d = a + φ * (b - a); fd = f(d)
        end
    end
    return (a + b) / 2
end

# Tolerances (observed values from the calibration runs in parentheses):
# touching-pair blocks at the default rule (edge 1.9e-4, vertex 3.5e-6 for
# kh = 0.4 and 2.0e-5 for kh = 1.6) and with singular_quad_points=16,
# near_quad_order=28 (1.5e-5, 3.3e-6); the ungraded rule leaves 2.5e-2 on the
# edge pair.
const TOL_DEFAULT_BLOCK = 5e-4
const TOL_VERTEX_BLOCK = 5e-5
const TOL_FINE_BLOCK = 6e-5
# Sphere-vs-Mie (ka = 1, worst of two polarizations): at 1920 unknowns the
# errors are EFIE 5.51e-3, MFIE 5.65e-3, CFIE 5.55e-3, and halving h reduces
# them by 4.02, 3.99, and 4.01 (second order). The faceted shape causes most of
# this error.
const TOL_MIE = Dict(:efie => 7e-3, :mfie => 7e-3, :cfie => 7e-3)
const RATE_MIN = Dict(:efie => 3.5, :mfie => 3.5, :cfie => 3.5)
# Interior resonances on 480 unknowns: at the located discrete resonance the
# EFIE condition number grows by 1.1e4 (TM) and 1.0e3 (TE) relative to
# ka = 0.98 ka0, the MFIE one by 36 (TM) and 6.0e3 (TE); the CFIE condition
# number changes by less than 3%. The EFIE and CFIE currents differ by 7.7 (TM)
# and 0.74 (TE) there, by 0.028 and 0.064 at 0.98 ka0. The resonant EFIE current
# radiates 2.4e-4 (TM) and 6.9e-4 (TE) of the CFIE current's far field.
const EFIE_RESONANCE_COND_GROWTH = 100.0
const MFIE_RESONANCE_COND_GROWTH = 10.0
const GOLDEN_ITERATIONS = 24
# On 480 unknowns at ka = 1.1 the MFIE and CFIE far fields differ from the
# EFIE far field by 2.3e-3 and 1.5e-3 (their Mie errors are about 2e-2 and
# largely common, being dominated by the faceted geometry).
const TOL_CROSS_FORMULATION = 6e-3
# MLFMA (precision 3) matvec error against the dense operators on 480
# unknowns at k = 6 (4 levels): EFIE 1.0e-2, MFIE 1.6e-3, CFIE 7.6e-3 (on
# 1920 unknowns: 2.0e-3, 5.8e-4, 1.9e-3). The EFIE MLFMA reference test in
# the full suite uses 5e-2.
const MLFMA_TOL = 3e-2

@testset "PEC MFIE and CFIE" begin

@testset "MFIE graded-rule storage is checked before allocation" begin
    mesh = box_mesh(1., 1., 1., 1)
    rwg = build_rwg(mesh)
    # Both n×n rules contain three Float64 values per point.
    n = 128
    allowance = 2n^2 * sizeof(NTuple{3,Float64})
    @test_throws ArgumentError DiffMoM._build_mfie_cache(mesh, rwg, 1.25;
        singular_quad_points=n, max_cache_bytes=allowance)
    @test_throws ArgumentError DiffMoM._mfie_cache_fixed_payload_bytes(
        rwg.nedges, ntriangles(mesh), 3, 7, 3, typemax(Int))
end

@testset "Gram term equals the independently assembled RWG Gram matrix" begin
    mesh = icosphere(1.0, 1)
    rwg = build_rwg(mesh)
    cache = DiffMoM._build_mfie_cache(mesh, rwg, 1.0)
    G = zeros(rwg.nedges, rwg.nedges)
    for t in 1:ntriangles(mesh)
        B = DiffMoM._mfie_gram_block(cache, t)
        for ln in 1:3, lm in 1:3
            G[cache.tri_bases[lm, t], cache.tri_bases[ln, t]] += B[lm, ln]
        end
    end
    Gref = Matrix(assemble_rwg_gram(mesh, rwg))
    @test norm(G - Gref) <= 1e-13 * norm(Gref)
end

@testset "touching-pair blocks match an independent singular quadrature" begin
    # The 80-face sphere; the reference integrates the full kernel
    # (polar/sinh inner, graded outer) without any package routine.
    mesh = icosphere(1.0, 1)
    rwg = build_rwg(mesh)
    tm = 1
    shared(t) = length(intersect(mesh.tri[:, tm], mesh.tri[:, t]))
    edge_pair = findfirst(t -> t != tm && shared(t) == 2, 1:ntriangles(mesh))
    vertex_pair = findfirst(t -> t != tm && shared(t) == 1, 1:ntriangles(mesh))
    for k in (0.8, 3.0), tn in (edge_pair, vertex_pair)
        cache = DiffMoM._build_mfie_cache(mesh, rwg, k)
        fine = DiffMoM._build_mfie_cache(mesh, rwg, k;
            near_quad_order=28, singular_quad_points=16)
        ungraded = DiffMoM._build_mfie_cache(mesh, rwg, k; singular_grading=1)
        bases_m = Tuple(cache.tri_bases[:, tm])
        bases_n = Tuple(cache.tri_bases[:, tn])
        # Reference resolution: relative error ≈ 7e-6 (edge) and 3e-6
        # (vertex) against a 12/24/36/48 reference.
        reference = reference_pair_block(mesh, rwg, tm, tn, bases_m, bases_n, k;
                                         n=6, levels=12, nt=16, ns=24)
        @test relerr(Matrix(DiffMoM._mfie_pair_block(cache, tm, tn)), reference) <
              (tn == edge_pair ? TOL_DEFAULT_BLOCK : TOL_VERTEX_BLOCK)
        @test relerr(Matrix(DiffMoM._mfie_pair_block(fine, tm, tn)), reference) < TOL_FINE_BLOCK
        tn == edge_pair &&
            @test relerr(Matrix(DiffMoM._mfie_pair_block(ungraded, tm, tn)), reference) > 10 * TOL_DEFAULT_BLOCK
    end
    # Edges of 0.7 wavelengths, and edges of 7 and 26 skin depths. The magnetic term
    # is at most 2 % of the Gram term there, so its last digits do not matter.
    for (k, tolerance) in ((8.0, 5e-4), (12.0 - 12.0im, 5e-3), (48.0 - 48.0im, 2e-2)),
        tn in (edge_pair, vertex_pair)

        cache = DiffMoM._build_mfie_cache(mesh, rwg, k)
        reference = reference_pair_block(
            mesh, rwg, tm, tn, Tuple(cache.tri_bases[:, tm]),
            Tuple(cache.tri_bases[:, tn]), k; n=6, levels=12, nt=16, ns=24)
        @test relerr(Matrix(DiffMoM._mfie_pair_block(cache, tm, tn)), reference) < tolerance
    end
end

@testset "source integral of the whole wave" begin
    a, b, c = Vec3(0, 0, 0), Vec3(1, 0.1, 0), Vec3(0.3, 0.9, 0.2)
    normal = normalize(cross(b - a, c - a))
    # Points above the triangle, above an edge and beside the triangle
    for foot in ((a + b + c) / 3, 0.4a + 0.6b, 1.2b - 0.2c), h in (0.3, 1e-3, -1e-3, -0.3)
        r = foot + h * normal
        static = grad_analytical_integral_1overR(r, a, b, c)
        @test DiffMoM._wave_source_gradient(a - r, b - r, c - r, 0.0im) ≈ static rtol = 1e-6
        @test DiffMoM._analytical_integral_1overR_unchecked(
            zero(Vec3), a - r, b - r, c - r, Val(true))[4] ≈ static rtol = 1e-12
        # The three free vertices of `ref_inner` differ only in ∫ ∇G × p dS'.
        k = 6.0 - 9.0im
        gradient = DiffMoM._wave_source_gradient(a - r, b - r, c - r, k) / 4π
        expected = ref_inner(r, (a, b, c), (a, b, c), k; nt=40, ns=40)
        for (p, value) in zip((a, b, c), expected)
            @test norm(cross(gradient, r - p) - value) < 1e-4 * norm(gradient)
        end
    end
end

@testset "both orders of integration agree on the narrow walls of a thin body" begin
    # The walls have triangles of 0.4 by 0.002 or 0.5 by 0.002. One order puts the
    # graded rule on the wall and the other one on the face, along whose edge the
    # field of the wall varies on the scale of its height.
    for (height, tolerance) in ((0.5, 1e-3), (0.004, 0.03))
        body = box_mesh(1.0, 0.8, height, 2)
        cache = DiffMoM._build_mfie_cache(body, build_rwg(body; precheck=false), 2.0)
        block(t, r) = DiffMoM._mfie_pair_block(cache, t, r, DiffMoM._DirectTest())
        for t in 1:ntriangles(body), r in 1:t-1
            isempty(intersect(body.tri[:, t], body.tri[:, r])) && continue
            forward, backward = block(t, r), transpose(block(r, t))
            @test norm(forward - backward) <= tolerance * norm(forward)
        end
    end
end

@testset "a turned and shifted body has the same matrix" begin
    # The faces of the turned bodies do not lie in coordinate planes. Triangles on
    # one face have no interaction, and the two sheets of the flat body couple
    # through half of the current however close they are.
    c, s, u, v = cos(0.7), sin(0.7), sin(0.4), cos(0.4)
    turn = [1 0 0; 0 v -u; 0 u v] * [c -s 0; s c 0; 0 0 1]
    for (height, shift) in ((0.6, 30.0), (1e-5, 0.3))
        body = box_mesh(1.0, 0.8, height, 2)
        turned = TriMesh(turn * body.xyz .+ shift .* [1, -1, 2], body.tri)
        rwg, turned_rwg = build_rwg(body; precheck=false), build_rwg(turned; precheck=false)
        cache = DiffMoM._build_mfie_cache(body, rwg, 2.0)
        turned_cache = DiffMoM._build_mfie_cache(turned, turned_rwg, 2.0)
        same_face, facing = (
            [(t, r) for t in 1:ntriangles(body) for r in 1:ntriangles(body)
             if t != r && dot(cache.normals[t], cache.normals[r]) == side] for side in (1, -1))
        @test length(same_face) == 6 * 8 * 7
        @test all(((t, r),) -> iszero(DiffMoM._mfie_pair_block(turned_cache, t, r)), same_face)
        scale = maximum(norm(DiffMoM._mfie_pair_block(cache, t, r)) for (t, r) in facing)
        @test maximum(norm(DiffMoM._mfie_pair_block(turned_cache, t, r) -
                           DiffMoM._mfie_pair_block(cache, t, r)) for (t, r) in facing) <
              1e-9 * scale
        height > 0.1 && @test assemble_Z_mfie(turned, turned_rwg, 2.0) ≈
                              assemble_Z_mfie(body, rwg, 2.0) rtol = 1e-11
    end
end

@testset "flat neighbours, dense assembly, and entry evaluation agree" begin
    box = box_mesh(1.0, 0.8, 0.6, 2)
    rwg = build_rwg(box)
    cache = DiffMoM._build_mfie_cache(box, rwg, 2.0)
    normals = cache.normals
    centroid = sum(Vec3(box.xyz[:, i]...) for i in 1:size(box.xyz, 2)) / size(box.xyz, 2)
    @test all(t -> dot(normals[t], triangle_center(box, t) - centroid) > 0, 1:ntriangles(box))
    touching(t, s) = t != s && !isempty(intersect(box.tri[:, t], box.tri[:, s]))
    coplanar = [(t, s) for t in 1:ntriangles(box) for s in 1:ntriangles(box)
                if touching(t, s) && abs(dot(normals[t], normals[s])) == 1]
    folded = [(t, s) for t in 1:ntriangles(box) for s in 1:ntriangles(box)
              if touching(t, s) && abs(dot(normals[t], normals[s])) < 0.5]
    scale = maximum(maximum(abs, DiffMoM._mfie_pair_block(cache, t, s)) for (t, s) in folded)
    @test scale > 0
    @test all(((t, s),) -> maximum(abs, DiffMoM._mfie_pair_block(cache, t, s)) <= eps() * scale,
              coplanar)

    mesh = icosphere(1.0, 2)
    rwg = build_rwg(mesh)
    k = 1.3
    Z = assemble_Z_mfie(mesh, rwg, k)
    sphere_cache = DiffMoM._build_mfie_cache(mesh, rwg, k)
    rows = collect(1:17:rwg.nedges)
    cols = collect(2:13:rwg.nedges)
    entries = [DiffMoM._mfie_entry(sphere_cache, m, n) for m in rows, n in cols]
    @test maximum(abs, entries - Z[rows, cols]) <= 1e-13 * maximum(abs, Z)
    block = zeros(ComplexF64, length(rows), length(cols))
    DiffMoM._fill_mfie_block!(block, sphere_cache, rows, cols)
    @test block == entries
end

@testset "vectorized dense fill gives the entries of single pairs" begin
    arguments = vcat(range(-2.0^16, 2.0^16; length=20_001), (0:4000) .* (π / 4))
    @test all(arguments) do x
        s, c = DiffMoM._loop_sincos(x)
        max(abs(s - sin(big(x))), abs(c - cos(big(x)))) < 2.3e-16
    end

    # More triangles than one loop takes; a real, a decaying and a growing wave
    mesh = icosphere(1.0, 2)
    rwg = build_rwg(mesh)
    rows, columns = 1:5:rwg.nedges, 2:7:rwg.nedges
    for (k, quad_order) in ((1.3, 3), (9.0 - 0.4im, 7), (1.3 + 0.4im, 3))
        cache = DiffMoM._build_mfie_cache(mesh, rwg, k; quad_order)
        @test DiffMoM._mfie_loops_in_range(cache)
        Z = assemble_Z_mfie(mesh, rwg, k; quad_order)
        entries = [DiffMoM._mfie_entry(cache, m, n) for m in rows, n in columns]
        @test maximum(abs, entries - Z[rows, columns]) < 1e-14 * maximum(abs, Z)
    end

    # Lengths beyond the range of the loops. All entries grow with the square of them.
    tiny = TriMesh(ldexp.(mesh.xyz, -110), mesh.tri)
    tiny_rwg = build_rwg(tiny; precheck=false)
    tiny_k = ldexp(1.3, 110)
    @test !DiffMoM._mfie_loops_in_range(DiffMoM._build_mfie_cache(tiny, tiny_rwg, tiny_k))
    @test assemble_Z_mfie(tiny, tiny_rwg, tiny_k; mesh_precheck=false) ≈
          ldexp(1.0, -220) * assemble_Z_mfie(mesh, rwg, 1.3) rtol = 1e-13
end

@testset "outward normals do not depend on the triangle winding" begin
    mesh = icosphere(1.0, 1)
    inverted = flipped(mesh)
    rwg = build_rwg(mesh)
    rwg_inverted = build_rwg(inverted)
    k = 1.7
    pw = make_plane_wave(Vec3(0, 0, k), 1.0, Vec3(1, 0, 0))
    # Reversing the winding reorders the vertices, so the same quadrature
    # points are generated and summed in a different order; near the
    # logarithmically singular shared edges this rounding reaches ~5e-12.
    @test assemble_Z_mfie(inverted, rwg_inverted, k) ≈ assemble_Z_mfie(mesh, rwg, k) rtol = 1e-10
    @test assemble_excitation(inverted, rwg_inverted, pw; formulation=:mfie) ≈
          assemble_excitation(mesh, rwg, pw; formulation=:mfie) rtol = 1e-12
    @test_throws ArgumentError assemble_Z_mfie(make_rect_plate(1.0, 1.0, 2, 2),
        build_rwg(make_rect_plate(1.0, 1.0, 2, 2)), k)

    # Two disjoint bodies: each closed component is oriented on its own.
    unit = icosphere(0.4, 1)
    shift = Vec3(1.5, 0.2, -0.1)
    combine(a, b) = TriMesh(hcat(a.xyz, b.xyz), hcat(a.tri, b.tri .+ size(a.xyz, 2)))
    moved = TriMesh(unit.xyz .+ shift, copy(unit.tri))
    outward_pair = combine(unit, moved)
    mixed_pair = combine(unit, flipped(moved))
    rwg_out = build_rwg(outward_pair)
    rwg_mixed = build_rwg(mixed_pair)
    normals = DiffMoM._closed_surface_outward_normals(mixed_pair, rwg_mixed)
    centers = (Vec3(0, 0, 0), shift)
    nt = ntriangles(unit)
    @test all(t -> dot(normals[t], triangle_center(mixed_pair, t) -
                       centers[t <= nt ? 1 : 2]) > 0, 1:ntriangles(mixed_pair))
    @test assemble_Z_mfie(mixed_pair, rwg_mixed, k) ≈
          assemble_Z_mfie(outward_pair, rwg_out, k) rtol = 1e-10
end

@testset "incident magnetic fields satisfy Faraday's law" begin
    f = 3.0e8
    μ0 = 4π * 1e-7
    ω = 2π * f
    k = ω * sqrt(μ0 * 8.854187817e-12)
    kvec = k * normalize(Vec3(0.3, -0.4, 0.8))
    pol = normalize(cross(kvec, Vec3(1, 0, 0)))
    sources = (
        make_plane_wave(kvec, 2.0, pol) => r -> DiffMoM.plane_wave_field(r, kvec, 2.0, pol),
        make_dipole(Vec3(0.1, -0.2, 0.05), CVec3(1e-9, 2e-9im, -0.5e-9),
                    Vec3(0, 0, 1), :electric, f) => nothing,
        make_dipole(Vec3(-0.2, 0.1, 0.3), CVec3(0.3, -0.1im, 0.2),
                    Vec3(0, 0, 1), :magnetic, f) => nothing,
        make_loop(Vec3(0.05, 0.0, -0.1), normalize(Vec3(1, 1, 1)), 0.01, 2.0 + 1.0im, f) => nothing,
    )
    h = 1e-5
    for (source, plane_field) in sources
        E(r) = plane_field !== nothing ? plane_field(r) :
               source isa LoopExcitation ? DiffMoM.loop_incident_field(r, source) :
               DiffMoM.dipole_incident_field(r, source)
        for r in (Vec3(0.7, 0.4, -0.3), Vec3(0.25, -0.05, 0.12), Vec3(-1.3, 0.9, 2.1))
            d(i) = (E(r + h * Vec3(i == 1, i == 2, i == 3)) - E(r - h * Vec3(i == 1, i == 2, i == 3))) / (2h)
            Jx, Jy, Jz = d(1), d(2), d(3)
            curl = CVec3(Jy[3] - Jz[2], Jz[1] - Jx[3], Jx[2] - Jy[1])
            H_faraday = curl / (-im * ω * μ0)
            @test relerr(incident_magnetic_field(source, r), H_faraday) < 1e-7
        end
    end
    @test_throws ArgumentError incident_magnetic_field(make_delta_gap(1, 1.0, 0.01), Vec3(0, 0, 0))
end

@testset "multiple and combined sources, and orientation errors" begin
    mesh = icosphere(1.0, 1)
    rwg = build_rwg(mesh)
    k = 1.3
    pw1 = make_plane_wave(Vec3(0, 0, k), 1.0, Vec3(1, 0, 0))
    pw2 = make_plane_wave(Vec3(k, 0, 0), 2.0, Vec3(0, 1, 0))
    dipole = make_dipole(Vec3(2.0, 0.3, -0.1), CVec3(0, 0, 1e-9), Vec3(0, 0, 1),
                         :electric, k * 299792458.0 / (2π))
    for formulation in (:mfie, :cfie)
        V = assemble_multiple_excitations(mesh, rwg, [pw1, pw2, dipole];
                                          formulation=formulation, cfie_alpha=0.3)
        for (j, source) in enumerate((pw1, pw2, dipole))
            @test V[:, j] ≈ assemble_excitation(mesh, rwg, source; formulation=formulation,
                                                cfie_alpha=0.3) rtol = 1e-14
        end
        combined = make_multi_excitation([pw1, dipole], [0.5 + 0.2im, -1.5])
        @test assemble_excitation(mesh, rwg, combined; formulation=formulation, cfie_alpha=0.3) ≈
              (0.5 + 0.2im) .* V[:, 1] .- 1.5 .* V[:, 3] rtol = 1e-12
    end
    r = Vec3(0.3, 2.0, -1.0)
    @test incident_magnetic_field(make_multi_excitation([pw1, dipole], [2.0, 1.0im]), r) ≈
          2 .* incident_magnetic_field(pw1, r) .+ im .* incident_magnetic_field(dipole, r) rtol = 1e-14
    # One reversed facet: no single outward normal exists for the component.
    bad = TriMesh(copy(mesh.xyz), copy(mesh.tri))
    bad.tri[[2, 3], 5] = bad.tri[[3, 2], 5]
    bad_rwg = build_rwg(bad; precheck=false)
    @test_throws ArgumentError assemble_excitation(bad, bad_rwg, pw1; formulation=:mfie)
    @test_throws ArgumentError assemble_Z_mfie(bad, bad_rwg, k; mesh_precheck=false)
end

@testset "CFIE endpoints and combination are exact" begin
    mesh = icosphere(1.0, 2)
    rwg = build_rwg(mesh)
    k = 1.1
    η = 376.730313668
    pw = make_plane_wave(Vec3(k, 0, 0), 1.0, Vec3(0, 0, 1))
    ZE = assemble_Z_efie(mesh, rwg, k)
    ZM = assemble_Z_mfie(mesh, rwg, k)
    vE = assemble_excitation(mesh, rwg, pw)
    vM = assemble_excitation(mesh, rwg, pw; formulation=:mfie)
    @test assemble_Z_cfie(mesh, rwg, k; alpha=1.0) == ZE
    @test assemble_Z_cfie(mesh, rwg, k; alpha=0.0) == η .* ZM
    @test assemble_excitation(mesh, rwg, pw; formulation=:cfie, cfie_alpha=1.0) == vE
    @test assemble_excitation(mesh, rwg, pw; formulation=:cfie, cfie_alpha=0.0) == η .* vM
    @test assemble_Z_cfie(mesh, rwg, k; alpha=0.3) ≈ 0.3 .* ZE .+ 0.7η .* ZM rtol = 1e-13
    @test assemble_excitation(mesh, rwg, pw; formulation=:cfie, cfie_alpha=0.3) ≈
          0.3 .* vE .+ 0.7η .* vM rtol = 1e-13
    @test assemble_Z_pec(mesh, rwg, k; formulation=:efie) == ZE
    @test assemble_Z_pec(mesh, rwg, k; formulation=:mfie) == ZM
    @test assemble_Z_pec(mesh, rwg, k; formulation=:cfie, cfie_alpha=0.3) ==
          assemble_Z_cfie(mesh, rwg, k; alpha=0.3)
    @test_throws ArgumentError assemble_Z_pec(mesh, rwg, k; formulation=:tfie)
    @test_throws ArgumentError assemble_Z_cfie(mesh, rwg, k; alpha=1.5)
    @test_throws ArgumentError assemble_excitation(mesh, rwg, make_delta_gap(1, 1.0, 0.01);
                                                   formulation=:cfie)
    # Three formulations of one scattering problem agree within discretization error.
    currents = [M \ v for (M, v) in ((ZE, vE), (ZM, vM),
                                     (0.5 .* ZE .+ 0.5η .* ZM, 0.5 .* vE .+ 0.5η .* vM))]
    grid = make_sph_grid(10, 20)
    Gff = radiation_vectors(mesh, rwg, grid, k)
    fields = [compute_farfield(Gff, I, size(grid.rhat, 2)) for I in currents]
    @test relerr(fields[2], fields[1]) < TOL_CROSS_FORMULATION
    @test relerr(fields[3], fields[1]) < TOL_CROSS_FORMULATION
end

@testset "sphere far fields converge to Mie for all formulations" begin
    a = 1.0
    k = 1.0
    khat = Vec3(0, 0, 1)
    errors = Dict{Tuple{Symbol,Int},Float64}()
    for nsub in (2, 3)
        mesh = icosphere(a, nsub)
        rwg = build_rwg(mesh)
        ZE = assemble_Z_efie(mesh, rwg, k)
        ZM = assemble_Z_mfie(mesh, rwg, k)
        η = 376.730313668
        for (formulation, Z) in ((:efie, ZE), (:mfie, ZM), (:cfie, 0.5 .* ZE .+ 0.5η .* ZM))
            F = lu(Z)
            worst = 0.0
            for pol in (Vec3(1, 0, 0), Vec3(0, 1, 0))
                v = assemble_excitation(mesh, rwg, make_plane_wave(k * khat, 1.0, pol);
                                        formulation=formulation)
                E, Eref, _ = farfield_and_mie(mesh, rwg, k, a, F \ v, khat, pol)
                worst = max(worst, relerr(E, Eref))
            end
            errors[(formulation, nsub)] = worst
        end
    end
    for formulation in (:efie, :mfie, :cfie)
        @test errors[(formulation, 3)] < TOL_MIE[formulation]
        @test errors[(formulation, 2)] / errors[(formulation, 3)] > RATE_MIN[formulation]
    end
end

@testset "interior resonances: CFIE stays well conditioned and accurate" begin
    a = 1.0
    mesh = icosphere(a, 2)
    rwg = build_rwg(mesh)
    khat = Vec3(0, 0, 1)
    pol = Vec3(1, 0, 0)
    η = 376.730313668
    grid = make_sph_grid(8, 16)
    condition(Z) = (σ = svdvals(Z); σ[1] / σ[end])
    function systems(k)
        pw = make_plane_wave(k * khat, 1.0, pol)
        ZE = assemble_Z_efie(mesh, rwg, k)
        ZM = assemble_Z_mfie(mesh, rwg, k)
        vE = assemble_excitation(mesh, rwg, pw)
        vM = assemble_excitation(mesh, rwg, pw; formulation=:mfie)
        return ((ZE, vE), (ZM, vM), (0.5 .* ZE .+ 0.5η .* ZM, 0.5 .* vE .+ 0.5η .* vM))
    end
    function conditions_and_errors(k)
        conds = Float64[]
        errs = Float64[]
        currents = Vector{ComplexF64}[]
        for (Z, v) in systems(k)
            push!(conds, condition(Z))
            push!(currents, Z \ v)
            E, Eref, _ = farfield_and_mie(mesh, rwg, k, a, currents[end], khat, pol; grid=grid)
            push!(errs, relerr(E, Eref))
        end
        return conds, errs, relerr(currents[1], currents[3])
    end
    # Far field of the EFIE's resonant current relative to that of the CFIE's
    # current, for currents of the same norm.
    function resonant_radiation(k)
        (ZE, _), _, (ZC, vC) = systems(k)
        G = radiation_vectors(mesh, rwg, grid, k)
        farfield(I) = norm(compute_farfield(G, normalize(I), size(grid.rhat, 2)))
        return farfield(svd(ZE).V[:, end]) / farfield(ZC \ vC)
    end
    for ka0 in (KA_TM, KA_TE)
        # The inscribed faceted sphere resonates slightly above the exact
        # Bessel zero; locate the discrete EFIE and MFIE resonances.
        kE = golden_min(k -> svdvals(assemble_Z_efie(mesh, rwg, k))[end], ka0, 1.025ka0)
        kM = golden_min(k -> svdvals(assemble_Z_mfie(mesh, rwg, k))[end], ka0, 1.025ka0)
        c_off, e_off, d_off = conditions_and_errors(0.98ka0)
        c_E, e_E, d_E = conditions_and_errors(kE)
        c_M, e_M, _ = conditions_and_errors(kM)
        @test c_E[1] > EFIE_RESONANCE_COND_GROWTH * c_off[1]
        @test c_M[2] > MFIE_RESONANCE_COND_GROWTH * c_off[2]
        @test max(c_E[3], c_M[3]) < 1.1 * c_off[3]
        @test max(e_E[3], e_M[3]) < 1.2 * e_off[3]
        # At its resonance the EFIE has a wrong current, but the resonant part
        # of it does not radiate. The MFIE's far field is wrong as well.
        @test d_E > 3 * d_off
        @test resonant_radiation(kE) < 2e-3
        @test e_M[2] > 2 * e_M[3]
    end
end

@testset "ACA, MLFMA, and solve_scattering host the MFIE and CFIE" begin
    mesh = icosphere(1.0, 2)
    rwg = build_rwg(mesh)
    k = 3.0
    Random.seed!(7)
    x = randn(ComplexF64, rwg.nedges)
    for formulation in (:mfie, :cfie)
        Z = assemble_Z_pec(mesh, rwg, k; formulation=formulation)
        A = build_aca_operator(mesh, rwg, k; formulation=formulation,
                               leaf_size=16, aca_tol=1e-8, max_rank=60)
        @test !isempty(A.lowrank_blocks)
        @test relerr(A * x, Z * x) < 1e-6
        @test DiffMoM._aca_kernel_entry(A, 5, 9) ≈ Z[5, 9] rtol = 1e-13
        y = randn(ComplexF64, rwg.nedges)
        @test dot(y, A * x) ≈ dot(adjoint(A) * y, x) rtol = 1e-12
        P = build_nearfield_preconditioner(A; factorization=:diag)
        @test P isa DiffMoM.AbstractPreconditionerData
    end
    @test_throws MethodError efie_entry(
        build_aca_operator(mesh, rwg, k; formulation=:mfie, leaf_size=64), 1, 1)

    big = icosphere(1.0, 2)
    big_rwg = build_rwg(big)
    kb = 6.0
    xb = randn(ComplexF64, big_rwg.nedges)
    yb = randn(ComplexF64, big_rwg.nedges)
    for formulation in (:efie, :mfie, :cfie)
        Z = assemble_Z_pec(big, big_rwg, kb; formulation=formulation)
        M = build_mlfma_operator(big, big_rwg, kb; formulation=formulation, leaf_lambda=0.25)
        @test M.octree.nLevels >= 3
        @test M.formulation === formulation
        @test (M.rx_patterns === M.bf_patterns) == (formulation === :efie)
        err = relerr(M * xb, Z * xb)
        @test err < MLFMA_TOL
        @test abs(dot(yb, M * xb) - dot(adjoint(M) * yb, xb)) <= 1e-10 * abs(dot(yb, M * xb))
    end

    freq = 3.0 * 299792458.0 / (2π)
    pw = make_plane_wave(Vec3(0, 0, 3.0), 1.0, Vec3(1, 0, 0))
    reference = solve_scattering(mesh, freq, pw; method=:dense_direct, formulation=:cfie,
                                 check_resolution=false, verbose=false)
    @test reference.formulation === :cfie
    Zc = assemble_Z_cfie(mesh, rwg, 3.0)
    vc = assemble_excitation(mesh, rwg, pw; formulation=:cfie)
    @test reference.I_coeffs ≈ Zc \ vc rtol = 1e-10
    for method in (:dense_gmres, :aca_gmres)
        result = solve_scattering(mesh, freq, pw; method=method, formulation=:cfie,
                                  check_resolution=false, verbose=false, gmres_tol=1e-8,
                                  aca_tol=1e-8, aca_leaf_size=16)
        @test result.formulation === :cfie
        @test relerr(result.I_coeffs, reference.I_coeffs) < 1e-5
    end
    # MLFMA path on 480 unknowns at k = 3: current difference from the dense
    # CFIE solve 1.3e-3 (MFIE 5.0e-4).
    mlfma = solve_scattering(mesh, freq, pw; method=:mlfma, formulation=:cfie,
                             check_resolution=false, verbose=false, gmres_tol=1e-8,
                             return_state=true)
    @test mlfma.result.formulation === :cfie
    @test mlfma.state.operator.formulation === :cfie
    @test mlfma.state.operator.octree.nLevels >= 3
    @test relerr(mlfma.result.I_coeffs, reference.I_coeffs) < 1e-2
    @test_throws ErrorException solve_scattering(make_rect_plate(1.0, 1.0, 2, 2), freq, pw;
        formulation=:mfie, check_resolution=false, verbose=false)
end

@testset "complex wavenumbers and adjoint sensitivities" begin
    mesh = icosphere(1.0, 1)
    rwg = build_rwg(mesh)
    k0 = 1.4
    h = 1e-4
    for assemble in (assemble_Z_mfie, (m, r, k) -> assemble_Z_cfie(m, r, k; alpha=0.4))
        along_real = (assemble(mesh, rwg, k0 + h) - assemble(mesh, rwg, k0 - h)) / (2h)
        along_imag = (assemble(mesh, rwg, k0 + im * h) - assemble(mesh, rwg, k0 - im * h)) / (2im * h)
        @test relerr(along_imag, along_real) < 1e-6
    end

    mesh = icosphere(1.0, 2)
    rwg = build_rwg(mesh)
    k = 1.2
    η = 376.730313668
    pw = make_plane_wave(Vec3(0, 0, k), 1.0, Vec3(1, 0, 0))
    ZE = assemble_Z_efie(mesh, rwg, k)
    ZM = assemble_Z_mfie(mesh, rwg, k)
    vE = assemble_excitation(mesh, rwg, pw)
    vM = assemble_excitation(mesh, rwg, pw; formulation=:mfie)
    grid = make_sph_grid(4, 8)
    Gff = radiation_vectors(mesh, rwg, grid, k)
    Q = Matrix(Hermitian(Gff' * Gff))
    system(α) = (α .* ZE .+ (1 - α) * η .* ZM, α .* vE .+ (1 - α) * η .* vM)
    objective(α) = (S = system(α); I = S[1] \ S[2]; real(dot(I, Q * I)))
    α = 0.35
    Z, v = system(α)
    I = Z \ v
    λ = solve_adjoint(Z, Q, I)
    gradient = 2 * real(dot(λ, (vE .- η .* vM) .- (ZE .- η .* ZM) * I))
    finite_difference = (objective(α + 1e-4) - objective(α - 1e-4)) / 2e-4
    @test gradient ≈ finite_difference rtol = 1e-6
    @test gradient != 0
end

end


end # module
