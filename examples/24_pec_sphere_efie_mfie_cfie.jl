# 24_pec_sphere_efie_mfie_cfie.jl — EFIE, MFIE, and CFIE on a PEC sphere
#
# Compares the three closed-surface PEC formulations with the exact Mie
# series (complex far field, both incident polarizations) and shows the
# interior-resonance behavior near the first TM-type cavity resonance
# (first zero of d/dx[x j1(x)], ka ≈ 2.7437) for meshes up to 2000 unknowns.
#
# Run: julia --project=. examples/24_pec_sphere_efie_mfie_cfie.jl [subdivisions] [ka]

using DiffMoM
using LinearAlgebra
using Printf
using SpecialFunctions: sphericalbesselj

subdivisions = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 2
ka = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 1.0

# Subdivided icosahedron projected onto the unit sphere, outward winding.
function icosphere(nsub::Int)
    t = (1 + sqrt(5)) / 2
    vlist = [normalize(Vec3(v...)) for v in (
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
        (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1))]
    faces = [(1, 12, 6), (1, 6, 2), (1, 2, 8), (1, 8, 11), (1, 11, 12),
             (2, 6, 10), (6, 12, 5), (12, 11, 3), (11, 8, 7), (8, 2, 9),
             (4, 10, 5), (4, 5, 3), (4, 3, 7), (4, 7, 9), (4, 9, 10),
             (5, 10, 6), (3, 5, 12), (7, 3, 11), (9, 7, 8), (10, 9, 2)]
    index = Dict{Vec3,Int}(v => i for (i, v) in enumerate(vlist))
    midpoint(a, b) = get!(index, normalize((a + b) / 2)) do
        push!(vlist, normalize((a + b) / 2)); length(vlist)
    end
    for _ in 1:nsub
        faces = reduce(vcat, [begin
            a, b, c = vlist[i], vlist[j], vlist[k]
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            [(i, ab, ca), (j, bc, ab), (k, ca, bc), (ab, bc, ca)]
        end for (i, j, k) in faces])
    end
    xyz = reduce(hcat, vlist)
    tri = reduce(hcat, [begin
        a, b, c = vlist[i], vlist[j], vlist[k]
        dot(cross(b - a, c - a), a + b + c) > 0 ? [i, j, k] : [i, k, j]
    end for (i, j, k) in faces])
    return TriMesh(xyz, tri)
end

# Package Mie amplitudes use exp(+iωt); the scattered far field is
# E∞ = (i/k)[S2 c_par e_par + S1 c_perp e_perp] with E ~ E∞ exp(-ikr)/r.
function mie_farfield(k, khat, pol, rhat)
    e_perp = cross(khat, rhat)
    norm(e_perp) < 1e-12 && (e_perp = cross(khat, Vec3(1, 0, 0)))
    e_perp = normalize(e_perp)
    S1, S2 = mie_s1s2_pec(k, clamp(dot(khat, rhat), -1.0, 1.0))   # radius 1
    return (im / k) * (S2 * dot(pol, normalize(cross(e_perp, khat))) *
                       normalize(cross(e_perp, rhat)) + S1 * dot(pol, e_perp) * e_perp)
end

function compare(mesh, rwg, k; formulations=(:efie, :mfie, :cfie))
    grid = make_sph_grid(18, 36)
    G = radiation_vectors(mesh, rwg, grid, k)
    khat = Vec3(0, 0, 1)
    for formulation in formulations
        Z = assemble_Z_pec(mesh, rwg, k; formulation=formulation)
        # The 2-norm condition number needs a full SVD; skip it on large meshes.
        condition = rwg.nedges <= 2000 ? (σ = svdvals(Z); σ[1] / σ[end]) : NaN
        F = lu(Z)
        errors = map((Vec3(1, 0, 0), Vec3(0, 1, 0))) do pol
            v = assemble_excitation(mesh, rwg, make_plane_wave(k * khat, 1.0, pol);
                                    formulation=formulation)
            E = compute_farfield(G, F \ v, size(grid.rhat, 2))
            Eref = reduce(hcat, [mie_farfield(k, khat, pol, Vec3(grid.rhat[:, q]...))
                                 for q in axes(grid.rhat, 2)])
            norm(E - Eref) / norm(Eref)
        end
        @printf("  %-5s cond = %9.3e   far-field error (x-pol, y-pol) = %.3e, %.3e\n",
                formulation, condition, errors...)
    end
end

mesh = icosphere(subdivisions)
rwg = build_rwg(mesh)
println("Sphere with $(rwg.nedges) RWG unknowns, ka = $ka")
compare(mesh, rwg, ka)

function bisect(f, a, b)
    for _ in 1:200
        m = (a + b) / 2
        sign(f(m)) == sign(f(a)) ? (a = m) : (b = m)
    end
    return (a + b) / 2
end
function golden_min(f, a, b; iterations=24)
    φ = (sqrt(5) - 1) / 2
    c, d = b - φ * (b - a), a + φ * (b - a)
    fc, fd = f(c), f(d)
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

# The resonance search assembles about 26 EFIE matrices; it runs only on
# meshes with at most 2000 unknowns.
if rwg.nedges <= 2000
    ka_tm = bisect(x -> x * sphericalbesselj(0, x) - sphericalbesselj(1, x), 2.5, 3.0)
    # The inscribed faceted sphere resonates slightly above the exact value;
    # locate the discrete EFIE resonance by minimizing its smallest singular value.
    ka_faceted = golden_min(k -> svdvals(assemble_Z_efie(mesh, rwg, k))[end],
                            ka_tm, 1.025ka_tm)
    println("\nFirst TM-type interior resonance: exact ka = $(round(ka_tm; digits=5)), " *
            "discrete EFIE resonance ka = $(round(ka_faceted; digits=5))")
    for k in (0.98ka_tm, ka_faceted)
        println(" ka = $(round(k; digits=5))")
        compare(mesh, rwg, k)
    end
end
