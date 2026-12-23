using DiffMoM, LinearAlgebra, Test

# An argument may be any real number. Integers give the results of the equal decimal numbers.
let
    x, y, z = Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1)
    k = 3.0
    mesh = make_rect_plate(1.0, 1.0, 3, 3)
    rwg = build_rwg(mesh)
    wave = make_plane_wave(-k * z, 1.0, x)
    Z, v = assemble_Z_efie(mesh, rwg, k), assemble_excitation(mesh, rwg, wave)
    current = Z \ v
    grid = make_sph_grid(6, 8)
    patterns = radiation_vectors(mesh, rwg, grid, k)
    field = compute_farfield(patterns, current, length(grid.w))
    Q = build_Q(patterns, grid, pol_linear_x(grid))
    partition = assign_patches_grid(mesh; nx=2, ny=2, nz=1)
    Mp = precompute_patch_mass(mesh, rwg, partition)
    lattice = PeriodicLattice(2, 2, 0, 0, k)
    stack = PlanarStackup([PlanarLayer(2.0, 1.0, 0.0005)], TERM_GND, TERM_GND, 0.01, 0.01)
    points = [Vec2(2, 1), Vec2(-1, 3)]
    voxels = make_voxel_grid_3d((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5), 2, 2, 2)
    incident = planewave_dda_3d(voxels, k * z, 1.0, x)
    fields(result) = [getfield(result, name) for name in fieldnames(typeof(result))]
    square(theta) = sum(t -> t * t, theta)

    cases = [
        "sphere" => ((ka, mu) -> mie_s1s2_pec(ka, mu), (3, 0)),
        "dielectric sphere" => ((ka, mu, eps) -> mie_s1s2_dielectric(ka, mu, eps), (3, 1, 4)),
        "sphere RCS" => ((k, a, eps) -> (mie_bistatic_rcs_pec(k, a, z, x, y),
            mie_bistatic_rcs_dielectric(k, a, z, x, y, eps)), (3, 1, 4)),
        "cylinder" => ((k, a, eps, phi) -> (mie_coefficients_2d(k, a, eps),
            mie_scattered_field_2d(k, a, eps, points; phi_inc=phi),
            mie_total_field_2d(k, a, eps, points; phi_inc=phi)), (3, 1, 4, 1)),
        "two-dimensional body" => ((low, high, k, contrast, phi, amplitude) -> begin
            cells = Mesh2D((low, high), (low, high), 3, 3)
            E = planewave_2d(cells, k, phi; E0=amplitude)
            (solve_vie_2d(cells, k, fill(contrast, 9), E).E_total,
             solve_vie_2d(cells, k, fill(contrast, 9), fill(amplitude, 9)).E_total,
             linesource_2d(cells, k, Vec2(5, 0)), green_obs_matrix(points, cells, k),
             greens_2d(Vec2(1, 0), Vec2(0, 0), k), self_cell_integral_2d(k, high))
        end, (-1, 1, 3, 2, 1, 2)),
        "voxels" => ((tol,) -> solve_dda_3d(voxels, k, 2.0, incident; solver=:gmres, tol).E_exc,
            (1 // 10^6,)),
        "EFIE" => ((tol,) -> (assemble_Z_efie(mesh, rwg, k; area_tol_rel=tol),
            assemble_Z_pec(mesh, rwg, k; area_tol_rel=tol)), (0,)),
        "periodic EFIE" => ((eta, amplitude) -> (
            assemble_Z_efie_periodic(mesh, rwg, k, lattice; eta0=eta),
            reflection_coefficients(mesh, rwg, current, k, lattice; E0=amplitude, eta0=eta)[2]),
            (377, 2)),
        "near field" => ((eta, tol) -> compute_nearfield(mesh, rwg, current, z, k; eta0=eta,
            surface_tol=tol), (377, 0)),
        "radiated power" => ((eta,) -> radiated_power(field, grid; eta0=eta), (377,)),
        "physical optics" => ((c, eta, angle) -> (
            solve_po(mesh, k * c / 2pi, wave; grid, c0=c, eta0=eta).E_ff,
            solve_ptd(mesh, k * c / 2pi, wave; grid, c0=c, eta0=eta, min_dihedral_deg=angle).E_ff),
            (299792458, 377, 10)),
        "ACA" => ((eta,) -> build_aca_operator(mesh, rwg, k; eta, leaf_size=8) * v, (2,)),
        "MLFMA" => ((k, edge) -> build_mlfma_operator(mesh, rwg, k; leaf_lambda=edge) * v, (3, 1)),
        "preconditioner" => ((cutoff,) -> build_nearfield_preconditioner(Z, mesh, rwg,
            cutoff).nnz_ratio, (1,)),
        "GMRES" => ((factor,) -> solve_gmres(Z, v; true_residual_factor=factor)[1], (100,)),
        "workflow" => ((cutoff, eta) -> solve_scattering(mesh, k * 299792458 / 2pi, wave;
            method=:aca_gmres, nf_cutoff_lambda=cutoff, aca_eta=eta, verbose=false).I_coeffs, (1, 2)),
        "optimization" => ((start, first, penalty) -> (
            optimize_lbfgs(Z, Mp, v, Q, fill(start, 4); maxiter=2, alpha0=first,
                           regularization_alpha=penalty, verbose=false)[1],
            optimize_directivity(Z, Mp, v, Q, Q, fill(start, 4); maxiter=2, alpha0=first,
                                 regularization_alpha=penalty, verbose=false)[1]), (200, 1, 0)),
        "multi-angle design" => ((k, cone, start, reference) -> begin
            configs = build_multiangle_configs(mesh, rwg, k, [(theta_inc=0.0, phi_inc=0.0)];
                                               grid, backscatter_cone=cone)
            optimize_multiangle_rcs(Z, Mp, configs, fill(start, 4); maxiter=2, verbose=false,
                objective=:sum_log, reference_objectives=[reference])[1]
        end, (3, 60, 200, 1)),
        "gradient check" => ((first, second, step) -> (fd_grad(square, [first, second], 1; h=step),
            verify_gradient(square, [2first, 2second], [first, second]; h_fd=step)), (1, 2, 1)),
        "mesh tools" => ((size,) -> (cluster_mesh_vertices(mesh, size).xyz,
            build_filter_weights(mesh, size)), (1,)),
        "regions" => ((limit,) -> (region_halfspace(axis=:x, threshold=limit)(x),
            region_sphere(center=z, radius=limit)(x)), (1,)),
        "planar mode" => ((kc2,) -> fields(planar_mode_cascade(stack, 1e10, kc2, PlanarPol(0))),
            (100,)),
    ]
    @testset "Integers in place of decimal numbers" begin
        for (name, (calculate, numbers)) in cases
            @testset "$name" begin
                @test isequal(calculate(numbers...), calculate(map(float, numbers)...))
            end
        end
    end
end
