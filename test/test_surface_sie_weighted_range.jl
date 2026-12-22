using DiffMoM, LinearAlgebra, Test

@testset "Extreme material constants" begin
    vertices = Vec3[Vec3(1, 1, 1), Vec3(-1, -1, 1),
                    Vec3(-1, 1, -1), Vec3(1, -1, -1)]
    faces = ((1, 2, 3), (1, 4, 2), (1, 3, 4), (2, 4, 3))
    triangles = zeros(Int, 3, 4)
    for (triangle, face) in enumerate(faces)
        indices = collect(face)
        a, b, c = vertices[indices[1]], vertices[indices[2]], vertices[indices[3]]
        if dot(cross(b - a, c - a), (a + b + c) / 3) < 0
            indices[2], indices[3] = indices[3], indices[2]
        end
        triangles[:, triangle] = indices
    end
    mesh = TriMesh(hcat(vertices...), triangles)
    rwg = build_rwg(mesh)

    # The first media have almost opposite permeabilities, so large terms of the two
    # regions cancel. The second media have waves of ordinary length.
    for (k0, mur_ext, mur_in) in ((1e-296, 1e308, complex(-1e308, 1e292)),
                                  (1e-154, 1e308, complex(1e308, -1e307)))
        options = (; mur_ext, mur_in, eta0=1.0)
        operator = matrixfree_dielectric_sie_operator_3d(mesh, rwg, k0, 1.0; options...)
        dense = assemble_dielectric_sie_3d(mesh, rwg, k0, 1.0; options...)
        @test all(isfinite, dense)
        # E and H of the first current. Its H is small beside that of each triangle.
        for (rows, rtol) in ((1:3, 16eps(Float64)), (7:9, 1e-11))
            @test dense[rows, 1] ≈ [operator[row, 1] for row in rows] rtol=rtol
        end
        # The weights of the Muller equations leave the number range here.
        for assemble in (assemble_dielectric_sie_3d, matrixfree_dielectric_sie_operator_3d)
            @test_throws ArgumentError assemble(
                mesh, rwg, k0, 1.0; formulation=:muller, options...)
        end
        k0 == 1e-154 || continue
        x = [cis(n) for n in 1:size(dense, 2)]
        @test operator * x ≈ dense * x rtol=16eps(Float64)
    end
end
