using DiffMoM, LinearAlgebra, Test

# LinearAlgebra multiplies with several columns by single elements, which cost a complete
# product each in most operators. The package takes the columns one by one.
let
    k = 2pi
    mesh = make_rect_plate(1.0, 1.0, 4, 4)
    rwg = build_rwg(mesh)
    # A tetrahedron for the equations of closed bodies
    corners = [1.0 -1.0 -1.0 1.0; 1.0 -1.0 1.0 -1.0; 1.0 1.0 -1.0 -1.0] ./ 10
    body = TriMesh(corners, [1 1 1 2; 3 2 4 3; 2 4 3 4])
    body_rwg = build_rwg(body)
    partition = assign_patches_grid(mesh; nx=2, ny=2, nz=1)
    Mp = precompute_patch_mass(mesh, rwg, partition)
    mlfma, aca = build_mlfma_operator(mesh, rwg, k), build_aca_operator(mesh, rwg, k; leaf_size=8)
    loaded, free = ImpedanceLoadedOperator(mlfma, Mp, fill(100.0, 4)), matrixfree_efie_operator(mesh, rwg, k)
    voxels = make_voxel_grid_3d((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5), 2, 2, 2)
    dda = dda_operator_3d(voxels, k, 2.0)
    grid = CellGrid(0.01, 0.008, 6, 4)
    stack = PlanarStackup([PlanarLayer(2.0, 1.0, 0.0005), PlanarLayer(1.0, 1.0, 0.0005)],
                          TERM_GND, TERM_GND, grid.a, grid.b)
    sheet = sheet_level(1, 6, 4)
    foreach(cells -> fill!(cells, true), (sheet.mask, sheet.connect_west, sheet.connect_east))
    circuit = build_planar_problem(stack, grid, [sheet],
        [PlanarPort(1, :west, 1:4, 50.0), PlanarPort(1, :east, 1:4, 50.0)])
    sphere = make_sph_grid(6, 8)
    Q = FarFieldQMatrix(radiation_vectors(mesh, rwg, sphere, k), sphere.w,
                        pol_linear_x(sphere), nothing, rwg.nedges)
    operators = [mlfma, adjoint(mlfma), loaded, adjoint(loaded), free, adjoint(free), aca, adjoint(aca),
        matrixfree_magnetic_field_operator_3d(body, body_rwg, k),
        matrixfree_dielectric_sie_operator_3d(body, body_rwg, k, 2.0),
        dda, adjoint(dda), fft_dda_operator_3d(voxels, k, 2.0), em_dda_operator_3d(voxels, k, 2.0, 1.0),
        fft_em_dda_operator_3d(voxels, k, 2.0, 1.0), planar_ufft_operator(circuit, 1e9),
        Q, SumQMatrix(Q, Q), Mp[1]]

    @testset "Products with several columns" begin
        @testset "$(nameof(typeof(A)))" for A in operators
            N = size(A, 1)
            X = [cispi(m * n / 7) * (m + n) for m in 1:N, n in 1:3]
            columns = reduce(hcat, [A * X[:, n] for n in 1:3])
            @test A * X == columns
            @test A * transpose(permutedims(X)) == columns
            Y = [ComplexF64(m, n) for m in 1:N, n in 1:3]
            @test mul!(copy(Y), A, X, 2, 3im) ≈ 2columns + 3im * Y
            @test mul!(fill(ComplexF64(NaN), N, 3), A, X, 1, 0) == columns
            @test mul!(fill(ComplexF64(NaN), N), A, X[:, 1], true, false) == columns[:, 1]
            @test mul!(copy(X), A, X) == columns
            @test dot(X[:, 1], A, X[:, 2]) ≈ dot(X[:, 1], columns[:, 2])
            shared = copy(X)
            @test mul!(shared, A, shared) == columns
            @test_throws DimensionMismatch A * X[1:N-1, :]
            @test_throws DimensionMismatch mul!(zeros(ComplexF64, N, 2), A, X)
        end

        public_operators = filter(names(DiffMoM)) do name
            type = getglobal(DiffMoM, name)
            type isa Type && type <: AbstractMatrix
        end
        @test length(public_operators) > 20
        @test all(public_operators) do name
            type = getglobal(DiffMoM, name)
            columns = Matrix{ComplexF64}
            parentmodule(which(mul!, (columns, type, columns, Bool, Bool))) === DiffMoM
        end

        @testset "Dense copy of $(nameof(typeof(A)))" for A in (mlfma, loaded, planar_ufft_operator(circuit, 1e9))
            dense = Matrix(A)
            x = [cispi(n / 5) for n in axes(A, 2)]
            @test dense isa Matrix{ComplexF64}
            @test dense * x ≈ A * x
            @test Matrix{ComplexF32}(A) ≈ dense
            @test A[:, 3] == dense[:, 3]
            @test_throws BoundsError A[:, size(A, 2)+1]
        end
        @test Matrix(mlfma) == [mlfma[m, n] for m in axes(mlfma, 1), n in axes(mlfma, 2)]
    end
end
