using Test
using LinearAlgebra
using SparseArrays
using Random
using DiffMoM

struct _CollectionNearfieldFixture <: AbstractMatrix{ComplexF64}
    octree::NamedTuple{(:perm,),Tuple{Vector{Int}}}
    Z_near::SparseMatrixCSC{ComplexF64,Int}
end
Base.size(fixture::_CollectionNearfieldFixture) = size(fixture.Z_near)

@testset "MLFMA preconditioner collection preserves headroom and factor ownership" begin
    policy = DiffMoM._nearfield_can_defer_collection
    @test policy(5240, 1024, 6264)
    @test !policy(5240, 1024, 6263)
    @test !policy(5240, 1024, 0)
    @test !policy(5240, 1024, 1023)
    @test policy(typemax(Int) - 100, 100, typemax(UInt64))

    n = 64
    near = spdiagm(-1 => fill(-0.25 + 0.04im, n - 1),
        0 => fill(3.0 + 0.2im, n), 1 => fill(-0.3 + 0.1im, n - 1))
    fixture = _CollectionNearfieldFixture((perm=randperm(Xoshiro(74), n),), near)
    rhs = randn(Xoshiro(75), ComplexF64, n)
    original = copy(near)
    for kind in (:ilu, :lu)
        preconditioner = redirect_stdout(devnull) do
            build_mlfma_preconditioner(fixture; factorization=kind, ilu_tau=0.0)
        end
        # Sparse LU and ILU own their factors. Collecting any discarded
        # reordered input must not change forward or adjoint application.
        GC.gc()
        @test NearFieldOperator(preconditioner) * rhs ≈ near \ rhs rtol=1e-12
        @test NearFieldAdjointOperator(preconditioner) * rhs ≈ adjoint(near) \ rhs rtol=1e-12
        @test near == original
        @test preconditioner.perm == fixture.octree.perm
        @test preconditioner.iperm[preconditioner.perm] == collect(1:n)

        patch = LocalMassMatrix(n, collect(1:n), collect(1:n), fill(0.1, n))
        loaded = near - 0.5sparse(patch)
        loaded_preconditioner = redirect_stdout(devnull) do
            build_mlfma_preconditioner(fixture, [patch], [0.5];
                factorization=kind, ilu_tau=0.0)
        end
        GC.gc()
        @test NearFieldOperator(loaded_preconditioner) * rhs ≈ loaded \ rhs rtol=1e-12
        @test NearFieldAdjointOperator(loaded_preconditioner) * rhs ≈ adjoint(loaded) \ rhs rtol=1e-12
        @test near == original
    end
end

@testset "The ILU drop tolerance is relative to the diagonal" begin
    fill_of(P) = nnz(P.ilu_fac.L) + nnz(P.ilu_fac.U)
    reordered(A) = redirect_stdout(() -> build_mlfma_preconditioner(A), devnull)
    x = randn(Xoshiro(76), ComplexF64, 384)
    reference = nothing
    # The same plate of 1.2 wavelengths in kilometers, meters and micrometers
    for unit in (1e-3, 1.0, 1e6)
        mesh = make_rect_plate(1.2unit, 1.2unit, 11, 12)
        rwg = build_rwg(mesh)
        A = build_mlfma_operator(mesh, rwg, 2pi / unit)
        natural = build_nearfield_preconditioner(A.Z_near; factorization=:ilu)
        permuted = reordered(A)
        @test natural.tau == permuted.inner.tau == 1e-3
        v = assemble_v_plane_wave(mesh, rwg, Vec3(0, 0, -2pi / unit), 1.0, Vec3(1, 0, 0))
        solved = [solve_gmres(A, v; preconditioner=P, tol=1e-6)[2].niter for P in (natural, permuted)]
        products = [(NearFieldOperator(P) * x[1:rwg.nedges]) * unit^2 for P in (natural, permuted)]
        fills = (fill_of(natural), fill_of(permuted.inner))
        reference === nothing && (reference = (fills, products, solved))
        @test all(isapprox.(fills, reference[1]; rtol=0.01))
        @test all(isapprox.(products, reference[2]; rtol=1e-2))
        @test maximum(abs, solved .- reference[3]) <= 1 && maximum(solved) < 30
        @test 0.5 < fills[1] / nnz(A.Z_near) < 4
    end
    # A change of the basis normalization scales the factors in the same way.
    A = let mesh = make_rect_plate(1.2, 1.2, 11, 12)
        build_mlfma_operator(mesh, build_rwg(mesh), 2pi).Z_near
    end
    N = size(A, 1)
    scales = 2.0 .^ rand(Xoshiro(77), -9:9, N)
    P = build_nearfield_preconditioner(A; factorization=:ilu)
    scaled = build_nearfield_preconditioner(
        Diagonal(scales) * A * Diagonal(scales); factorization=:ilu)
    @test fill_of(scaled) == fill_of(P)
    @test scales .* (NearFieldOperator(scaled) * (scales .* x[1:N])) ≈
          NearFieldOperator(P) * x[1:N] rtol=1e-12
    # A body much smaller than the wavelength needs the small default.
    mesh = make_rect_plate(0.2, 0.1, 13, 6)
    rwg = build_rwg(mesh)
    A = build_mlfma_operator(mesh, rwg, 2pi)
    v = assemble_v_plane_wave(mesh, rwg, Vec3(0, 0, -2pi), 1.0, Vec3(1, 0, 0))
    @test solve_gmres(A, v; preconditioner=reordered(A), tol=1e-6)[2].niter < 60
end
