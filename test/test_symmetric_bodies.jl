module SymmetricBodyTests

# On symmetric bodies many sums cancel, and turning a body leaves coordinates near 1e-40.
# Both must cost no more than ordinary numbers and must change results only by rounding.

using DiffMoM, LinearAlgebra, Random, SparseArrays, StaticArrays, Test

const C0 = 299792458.0
const K = 2π    # wavelength 1 m

# A plate with four triangles per square cell. It is its own mirror image about the
# planes x = 0 and y = 0.
function cross_plate(side, cells)
    points = [Vec3((2i - cells) * side / 2cells, (2j - cells) * side / 2cells, 0)
              for i in 0:cells for j in 0:cells]
    triangles = Vector{Int}[]
    corner(i, j) = 1 + j + i * (cells + 1)
    for i in 1:cells, j in 1:cells
        push!(points, Vec3((2i - 1 - cells) * side / 2cells, (2j - 1 - cells) * side / 2cells, 0))
        ring = (corner(i - 1, j - 1), corner(i, j - 1), corner(i, j), corner(i - 1, j))
        for s in 1:4
            push!(triangles, [ring[s], ring[mod1(s + 1, 4)], length(points)])
        end
    end
    return TriMesh(reduce(hcat, points), reduce(hcat, triangles))
end

function sphere_grid(directions)
    # Rounding can turn an azimuth just below zero into 2π.
    return SphGrid(reduce(hcat, directions), [acos(clamp(d[3], -1, 1)) for d in directions],
                   [mod2pi(atan(d[2], d[1])) for d in directions],
                   fill(4π / length(directions), length(directions)))
end

const VIEWS = [Vec3(sin(t) * cos(p), sin(t) * sin(p), cos(t))
               for t in range(0, π, 13) for p in range(0, 2π, 25)[1:24]]

quietly(f) = redirect_stdout(f, devnull)

function memory(f::F) where {F}
    quietly(f)
    return quietly(() -> @allocated f())
end

@testset "Cancelled sums cost no more than others" begin
    even = cross_plate(2.0, 7)
    # The same plate with vertices moved at random within its plane
    uneven = TriMesh(even.xyz + [0.03, 0.03, 0] .* randn(MersenneTwister(1), size(even.xyz)),
                     copy(even.tri))
    wave = make_plane_wave(Vec3(0, 0, -K), 1.0, Vec3(1, 0, 0))
    grid = sphere_grid(VIEWS)
    problems = map((even, uneven)) do mesh
        rwg = build_rwg(mesh)
        Z = assemble_Z_efie(mesh, rwg, K)
        v = assemble_excitation(mesh, rwg, wave)
        G = radiation_vectors(mesh, rwg, grid, K)
        patches = assign_patches_grid(mesh; nx=2, ny=2, nz=1)
        Mp = precompute_patch_mass(mesh, rwg, patches)
        Q = Matrix{ComplexF64}(build_Q(G, grid, pol_linear_x(grid);
                                       mask=cap_mask(grid; theta_max=π / 6)))
        (; mesh, rwg, Z, v, G, Mp, Q, I=Z \ v)
    end
    points = [Vec3(x, 0, z) for x in -1:0.5:1 for z in (0.4, 1.3)]
    count = length(VIEWS)
    tasks = (
        "excitation" => p -> assemble_excitation(p.mesh, p.rwg, wave),
        "radiation vectors" => p -> radiation_vectors(p.mesh, p.rwg, grid, K),
        "far field" => p -> compute_farfield(p.G, p.I, count),
        "output map" => p -> rcs_output_map(p.mesh, p.rwg, grid, K),
        "near field" => p -> compute_nearfield(p.mesh, p.rwg, p.I, points, K),
        "magnetic field" => p -> compute_nearfield_h(p.mesh, p.rwg, p.I, points, K),
        "total field" => p -> compute_total_field(p.mesh, p.rwg, p.I, wave, points, K),
        "physical optics" => p -> solve_po(p.mesh, C0, wave; grid),
        "edge diffraction" => p -> solve_ptd(p.mesh, C0, wave; grid),
        "adjoint" => p -> solve_adjoint(p.Z, p.Q, p.I),
    )
    for (name, task) in tasks
        used, usual = map(p -> memory(() -> task(p)), problems)
        @testset "$name" begin
            @test used <= 1.5 * usual + 100_000
        end
    end
    # An optimization takes a different number of steps on the two plates.
    used, usual = map(problems) do p
        memory(() -> optimize_lbfgs(p.Z, p.Mp, p.v, p.Q, fill(200.0, 4); maxiter=2))
    end
    @test used <= 4 * usual

    # The error estimate multiplies the matrix of a finer mesh with a symmetric current.
    states = map((even, uneven)) do mesh
        solve(mesh) = solve_scattering(mesh, C0, wave; method=:dense_direct, verbose=false,
                                       check_resolution=false, return_state=true).state
        pair = build_nested_rwg_pair(mesh)
        (; pair, coarse=solve(mesh), fine=solve(pair.fine_mesh))
    end
    used, usual = map(states) do s
        memory(() -> prepare_galerkin_error(s.coarse, s.pair, s.fine.operator, s.fine.rhs))
    end
    @test used <= 1.5 * usual + 100_000
end

# While a row is summed exactly, its sum consists of several parts. If they do not fit in the
# workspace, the row takes thousands of times longer.
@testset "Places for the parts of exact sums" begin
    rng = MersenneTwister(7)
    for spread in (0, 20, 60, 120), terms in (10, 300, 1500), trial in 1:5
        half = randn(rng, ComplexF64, 1, terms) .* exp2.(spread .* (2 .* rand(rng, 1, terms) .- 1))
        factors = randn(rng, ComplexF64, terms)
        counts = DiffMoM._row_expansions!(
            DiffMoM._expansion_parts()..., hcat(half, -half), 1, vcat(factors, factors))
        @test all(>=(0), counts)
    end
end

# Rows whose terms cancel are summed again, correctly rounded, and other rows keep the
# ordinary product.
@testset "Exact sums of cancelled rows" begin
    rng = MersenneTwister(4)
    oracle(A, x) = setprecision(() -> eltype(A).(big.(A) * big.(x)), BigFloat, 4352)
    for T in (Float64, ComplexF64), trial in 1:5
        A = randn(rng, T, 150, 37) .* exp.(6 .* randn(rng, 150, 37))
        x = randn(rng, T, 37)
        x[end] = 1
        cancelled = 3:7:150
        for row in cancelled
            A[row, end] -= sum(A[row, :] .* x)
        end
        for matrix in (A, copy(A')', sparse(A))
            product = DiffMoM._finite_matrix_vector_product(matrix, x, "product")
            @test product[cancelled] == oracle(A, x)[cancelled]
            @test product ≈ A * x rtol=1e-14
        end
        in_place = zeros(T, 150)
        @test DiffMoM._finite_matrix_vector_product_status!(in_place, A, x, "product")
        @test in_place == DiffMoM._finite_matrix_vector_product(A, x, "product")
        ordinary = randn(rng, T, 100, 37)
        @test !DiffMoM._finite_matrix_vector_product_status!(zeros(T, 100), ordinary, x, "product")
    end
    # Products outside the range of Float64 matter only without larger ones beside them.
    tiny, huge = 1e-300, 1e300
    A = [1.0 tiny; tiny tiny; huge huge; huge -huge; 0 0]
    x = [1.0, tiny]
    for matrix in (A, sparse(A), complex(A))
        @test DiffMoM._finite_matrix_vector_product(matrix, x, "product") ==
              oracle(matrix, x) == [1.0, tiny, huge, huge, 0]
    end
    @test_throws OverflowError DiffMoM._finite_matrix_vector_product(A, [huge, huge], "product")
end

# Turning a plate of 500 nm by right angles leaves coordinates of about 1e-40 m. They are
# far below the ordinary range of the number format, but beside the others they are zero.
@testset "Coordinates that rounding leaves" begin
    c, s = cos(π / 2), 1.0
    turn = SMatrix{3,3}(c, s, 0, -s, c, 0, 0, 0, 1) * SMatrix{3,3}(1, 0, 0, 0, c, s, 0, -s, c) *
           SMatrix{3,3}(c, 0, -s, 0, 1, 0, s, 0, c)
    unit = 5e-7
    large = cross_plate(1.0, 4)
    small = TriMesh(Matrix(turn * (unit .* large.xyz)), copy(large.tri))
    @test 0 < minimum(abs, filter(!iszero, small.xyz)) < 1e-38

    function fields(mesh, unit, turn)
        k, frequency = K / unit, C0 / unit
        rwg = build_rwg(mesh)
        wave = make_plane_wave(k * turn * Vec3(0, 0, -1), 1.0, turn * Vec3(1, 0, 0))
        grid = sphere_grid([Vec3(turn * view) for view in VIEWS])
        I = assemble_Z_efie(mesh, rwg, k) \ assemble_excitation(mesh, rwg, wave)
        points = [Vec3(turn * (unit * Vec3(x, 0.1, 0.4))) for x in -1:0.5:1]
        solvers = (
            () -> compute_farfield(radiation_vectors(mesh, rwg, grid, k), I, length(VIEWS)) ./ unit,
            () -> compute_nearfield(mesh, rwg, I, points, k),
            () -> compute_total_field(mesh, rwg, I, wave, points, k),
            () -> solve_po(mesh, frequency, wave; grid).E_ff ./ unit,
            () -> solve_ptd(mesh, frequency, wave; grid).E_ff ./ unit)
        return [turn' * solve() for solve in solvers], map(memory, solvers)
    end
    expected, usual = fields(large, 1.0, one(turn))
    found, used = fields(small, unit, turn)
    for index in eachindex(expected)
        @test found[index] ≈ expected[index] rtol=1e-11
        @test used[index] <= 1.5 * usual[index] + 100_000
    end
end

end # module
