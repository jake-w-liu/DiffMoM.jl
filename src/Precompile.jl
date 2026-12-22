# Usual workflows on very small problems. They are compiled when the package is
# installed, so that the first solution of a session does not wait for the compiler.

function _usual_workflows()
    wavelength = 0.1
    frequency = _C0 / wavelength
    k = 2π / wavelength
    wave = make_plane_wave(Vec3(0.0, 0.0, -k), 1.0, Vec3(1.0, 0.0, 0.0))

    # Scattering by a plate, and patch loads that change its pattern
    plate = make_rect_plate(wavelength, wavelength, 3, 3)
    solve_scattering(plate, frequency, wave; verbose=false, check_resolution=false)
    solve_scattering(plate, frequency, wave; method=:aca_gmres, verbose=false,
                     check_resolution=false)
    rwg = build_rwg(plate)
    Z = assemble_Z_efie(plate, rwg, k)
    v = assemble_excitation(plate, rwg, wave)
    currents = solve_forward(Z, v)
    grid = make_sph_grid(6, 12)
    G = radiation_vectors(plate, rwg, grid, k)
    bistatic_rcs(compute_farfield(G, currents, length(grid.w)))
    compute_nearfield(plate, rwg, currents, [Vec3(0.0, 0.0, wavelength)], k)
    patches = PatchPartition(fill(1, ntriangles(plate)), 1)
    masses = precompute_patch_mass(plate, rwg, patches)
    cone = direction_mask(grid, Vec3(0.0, 0.0, 1.0); half_angle=0.5)
    Q = build_Q(G, grid, pol_linear_x(grid); mask=cone)
    optimize_lbfgs(Z, masses, v, Q, [100.0]; maxiter=2, reactive=true, verbose=false)

    # A dielectric body and a periodic surface
    tetrahedron = TriMesh(0.02 * [0.0 1 0 0; 0 0 1 0; 0 0 0 1], [1 1 1 2; 3 2 4 3; 2 4 3 4])
    body = build_rwg(tetrahedron; require_closed=true, allow_boundary=false)
    solve_dielectric_sie_3d(tetrahedron, body, k, 3.0, wave)
    lattice = PeriodicLattice(wavelength / 2, wavelength / 2, 0.0, 0.0, k)
    cell = make_rect_plate(wavelength / 2, wavelength / 2, 2, 2)
    assemble_Z_efie_periodic(cell, build_rwg_periodic(cell, lattice), k, lattice)

    # Materials in three and in two dimensions
    voxels = VoxelGrid3D((-0.01, 0.01), (-0.01, 0.01), (-0.01, 0.01), 2, 2, 2)
    solve_dda_3d(voxels, k, fill(2.5 + 0.0im, voxels.nvoxels),
                 planewave_dda_3d(voxels, Vec3(0.0, 0.0, k), 1.0 + 0.0im, Vec3(1.0, 0.0, 0.0)))
    square = Mesh2D((-0.01, 0.01), (-0.01, 0.01), 2, 2)
    solve_vie_2d(square, k, fill(1.5, square.ncells), planewave_2d(square, k, 0.0))

    # A microstrip line. A whole native project would double the time of the installation.
    cells = CellGrid(4e-3, 3e-3, 8, 6)
    stack = PlanarStackup(
        [PlanarLayer(4.0 - 0.02im, 1.0, 0.5e-3), PlanarLayer(1.0, 1.0, 2e-3)],
        TERM_GND, TERM_GND, cells.a, cells.b)
    sheet = sheet_level(1, 8, 6)
    sheet.mask[:, 3:4] .= true
    sheet.connect_west[3:4] .= true
    sheet.connect_east[3:4] .= true
    line = build_planar_problem(
        stack, cells, [sheet],
        [PlanarPort(1, :west, 3:4, 50.0), PlanarPort(1, :east, 3:4, 50.0)])
    for method in (:dense, :dense_fft, :ufft)
        solve_planar(line, 5e9; method)
    end
    return nothing
end

@setup_workload @compile_workload begin
    # The package must also load where a workflow stops, for example on a computer
    # that reports no free memory. The tests call the function without this guard.
    try
        _usual_workflows()
    catch
    end
end
