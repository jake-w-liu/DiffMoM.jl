# Workflow.jl — High-level scattering solve with automatic method selection
#
# Provides `solve_scattering` which validates mesh resolution, selects the
# solver method (dense direct / dense GMRES / ACA GMRES / MLFMA)
# based on problem size, and handles preconditioner setup automatically.

export solve_scattering

const C0_DEFAULT = 299792458.0

function _workflow_dense_direct_work_bytes(system_size::Int)
    field_payload = _checked_array_payload_bytes(
        ComplexF64, 2, system_size;
        label="solve_scattering direct field vectors")
    return _checked_dense_lu_work_bytes(
        ComplexF64,
        system_size,
        2,
        field_payload;
        label="solve_scattering dense direct solve",
    )
end

function _workflow_exact_dense_direct_work_bytes(system_size::Int)
    # The physical matrix, rejected IEEE factor/equilibration retries, input
    # and output vectors can coexist with the bounded exact factor and solve.
    return _checked_exact_dense_solve_work_bytes(
        ComplexF64,
        system_size,
        3,
        3,
        3;
        label="solve_scattering exact dense direct solve",
    )
end

# Share of the matrix entries within the near-field cutoff, from at most 100
# evenly spaced rows.
function _sampled_nearfield_fill(mesh::TriMesh, rwg::RWGData, cutoff::Float64)
    centers = rwg_centers(mesh, rwg)
    rows = 1:cld(length(centers), 100):length(centers)
    near = sum(rows) do row
        count(center -> _within_nearfield_cutoff(centers[row], center, cutoff), centers)
    end
    return near / (length(rows) * length(centers))
end

"""
    solve_scattering(mesh, freq_hz, excitation; kwargs...)

High-level scattering solve that selects a method from the configured problem-
size thresholds:

- **N <= dense_direct_limit** (default 2000): Dense EFIE assembly + LU direct solve
- **dense_direct_limit < N <= dense_gmres_limit** (default 10000): Dense + NF-preconditioned GMRES,
  or the direct solve if more than 30 % of the matrix lies within the near-field
  cutoff, because the preconditioner and the iterations then take longer
- **dense_gmres_limit < N <= mlfma_threshold** (default 50000): ACA H-matrix + NF-preconditioned GMRES
- **N > mlfma_threshold**: MLFMA O(N log N) + NF-preconditioned GMRES

Mesh resolution is validated against the frequency. Under-resolved meshes
produce a warning (or error if `error_on_underresolved=true`).

`formulation` selects the PEC integral equation solved by every method:
`:efie` (default; open or closed surfaces), `:mfie`, or `:cfie`
(`cfie_alpha * EFIE + (1 - cfie_alpha) * η * MFIE`, closed surfaces only).
The CFIE removes the interior resonances of closed bodies and gives a
second-kind, well-conditioned system; see [`assemble_Z_pec`](@ref). The
excitation vector is assembled for the same formulation, so a pre-assembled
`excitation::Vector` must already match it.

# Arguments
- `mesh::TriMesh`: triangle surface mesh
- `freq_hz::Real`: frequency in Hz
- `excitation`: either an `AbstractExcitation` or a pre-assembled
  `Vector{ComplexF64}` excitation vector. Frequency-bearing excitations must
  match `freq_hz` and `c0`; built-in dipole, loop, monopole, and pattern-feed
  source models use vacuum `c0`.

# Keyword Arguments
## Method selection
- `method=:auto`: one of `:auto`, `:dense_direct`, `:dense_gmres`, `:aca_gmres`, `:mlfma`
- `dense_direct_limit=2000`: N threshold below which dense direct is always used
- `dense_gmres_limit=10000`: N threshold below which dense GMRES is used (above → ACA)
- `mlfma_threshold=50000`: N threshold above which MLFMA is used instead of ACA

## Mesh validation
- `check_resolution=true`: run mesh resolution check
- `points_per_wavelength=10.0`: target mesh density
- `error_on_underresolved=false`: throw error instead of warning

## Solver settings
- `gmres_tol=1e-6`: GMRES relative tolerance, below 1
- `gmres_maxiter=300`: maximum GMRES iterations
- `gmres_memory=20`: restarted Krylov basis length; also retained for repeated solves
- `check_gmres_convergence=true`: reject unconverged or non-finite GMRES results
- `check_true_residual=true`: verify the residual against the selected operator
- `true_residual_factor=100.0`: allowed true-residual multiple of `gmres_tol`

## NF preconditioner
- `nf_cutoff_lambda=1.0`: near-field cutoff in wavelengths for dense GMRES;
  ACA and MLFMA use their stored near-field structures
- `preconditioner=:auto`: one of `:auto`, `:lu`, `:ilu` (MLFMA), `:diag`, `:none`.
  `:auto` takes `:ilu` for MLFMA systems with more than `dense_direct_limit`
  unknowns and `:lu` otherwise

## ACA settings
- `aca_tol=1e-6`: ACA low-rank approximation tolerance
- `aca_leaf_size=64`: cluster tree leaf size
- `aca_eta=1.5`: admissibility parameter
- `aca_max_rank=50`: maximum rank per low-rank block
- `max_aca_storage_bytes=Sys.free_memory()`: persistent ACA block-payload limit,
  including dense replacements of low-rank blocks

## Formulation
- `formulation=:efie`: `:efie`, `:mfie`, or `:cfie`
- `cfie_alpha=0.5`: CFIE weight `α` (`α = 1` is the EFIE, `α = 0` is η·MFIE)
- `near_quad_order=7`: MFIE inner rule for the bounded kernel remainder on
  triangle pairs sharing a vertex or an edge
- `singular_quad_points=8`: MFIE graded outer rule points per direction on
  those pairs
- `allow_junctions=false`: accept edges where three or more surfaces meet, only
  with `formulation=:efie`, see [`build_rwg`](@ref)

## General
- `verbose=true`: print progress info
- `quad_order=3`: quadrature order for EFIE entries
- `c0=299792458.0`: speed of light (m/s)
- `return_state=false`: return `(result, state)` when true; the state retains
  the assembled operator, checked factorization, preconditioner, and excitation
- `max_true_residual_exact_terms=2_000_000`: cancellation-sensitive work budget
  per true-residual evaluation, also inherited by a retained state
- `max_dense_matrix_bytes=Sys.free_memory()`: raw-payload ceiling for the dense
  EFIE matrix, and for the simultaneous matrix, factor, pivot, and field
  buffers on the dense-direct path

# Returns
A `ScatteringResult` with fields: `I_coeffs`, `method`, `N`, timing info,
GMRES stats, `mesh_report`, and `warnings`. For iterative methods,
`gmres_residual` is the unpreconditioned true relative residual against the
selected operator; it is `NaN` for a direct solve. With `return_state=true`,
return a named tuple with this `result` and a `RetainedScatteringState`.
The retained state's subsequent solve-workspace ceiling initially equals
`max_dense_matrix_bytes`; each repeated solve may set `max_work_bytes`.
"""
function solve_scattering(mesh::TriMesh, freq_hz::Real, excitation;
                          method::Symbol=:auto,
                          dense_direct_limit::Int=2000,
                          dense_gmres_limit::Int=10000,
                          mlfma_threshold::Int=50000,
                          check_resolution::Bool=true,
                          points_per_wavelength::Real=10.0,
                          error_on_underresolved::Bool=false,
                          gmres_tol::Real=1e-6,
                          gmres_maxiter::Int=300,
                          gmres_memory::Int=20,
                          check_gmres_convergence::Bool=true,
                          check_true_residual::Bool=true,
                          true_residual_factor::Real=100.0,
                          nf_cutoff_lambda::Real=1.0,
                          preconditioner::Symbol=:auto,
                          aca_tol::Real=1e-6,
                          aca_leaf_size::Int=64,
                          aca_eta::Real=1.5,
                          aca_max_rank::Int=50,
                          max_aca_storage_bytes::Integer=_default_max_dense_payload_bytes(),
                          verbose::Bool=true,
                          quad_order::Int=3,
                          c0::Real=C0_DEFAULT,
                          return_state::Bool=false,
                          max_true_residual_exact_terms::Integer=
                              _DEFAULT_MAX_TRUE_RESIDUAL_EXACT_TERMS,
                          max_dense_matrix_bytes::Integer=
                              _default_max_dense_payload_bytes(),
                          formulation::Symbol=:efie,
                          cfie_alpha::Real=_DEFAULT_CFIE_ALPHA,
                          near_quad_order::Int=7,
                          singular_quad_points::Int=8,
                          allow_junctions::Bool=false)
    gmres_tol, true_residual_factor, nf_cutoff_lambda, aca_tol, aca_eta =
        map(_float64, (gmres_tol, true_residual_factor, nf_cutoff_lambda, aca_tol,
            aca_eta))
    _validated_pec_formulation(formulation)
    # The MFIE and CFIE are valid only on closed surfaces without junctions.
    closed = formulation !== :efie
    allow_junctions && closed &&
        throw(ArgumentError(
            "solve_scattering: allow_junctions=true needs formulation=:efie"))
    formulation === :cfie && _validated_cfie_alpha(cfie_alpha)
    exact_term_limit = _validated_nonnegative_resource_limit(
        "max_true_residual_exact_terms", max_true_residual_exact_terms)
    aca_storage_limit = _validated_resource_limit("max_aca_storage_bytes", max_aca_storage_bytes)
    frequency = Float64(freq_hz)
    isfinite(frequency) && frequency > 0 ||
        throw(ArgumentError(
            "solve_scattering: freq_hz must be finite and positive, got $freq_hz"))
    propagation_speed = Float64(c0)
    isfinite(propagation_speed) && propagation_speed > 0 ||
        throw(ArgumentError(
            "solve_scattering: c0 must be finite and positive, got $c0"))
    method in (:auto, :dense_direct, :dense_gmres, :aca_gmres, :mlfma) ||
        error(
            "solve_scattering: method must be :auto, :dense_direct, " *
            ":dense_gmres, :aca_gmres, or :mlfma")
    preconditioner in (:auto, :lu, :ilu, :diag, :none) ||
        throw(ArgumentError(
            "solve_scattering: preconditioner must be :auto, :lu, :ilu, " *
            ":diag, or :none"))
    dense_direct_limit >= 0 ||
        throw(ArgumentError(
            "solve_scattering: dense_direct_limit must be nonnegative, got $dense_direct_limit"))
    dense_gmres_limit >= dense_direct_limit ||
        throw(ArgumentError(
            "solve_scattering: dense_gmres_limit ($dense_gmres_limit) must be at least " *
            "dense_direct_limit ($dense_direct_limit)"))
    mlfma_threshold >= dense_gmres_limit ||
        throw(ArgumentError(
            "solve_scattering: mlfma_threshold ($mlfma_threshold) must be at least " *
            "dense_gmres_limit ($dense_gmres_limit)"))
    if check_true_residual
        (isfinite(true_residual_factor) && true_residual_factor > 0.0) ||
            throw(ArgumentError(
                "solve_scattering: true_residual_factor must be finite and " *
                "positive, got $true_residual_factor"))
    end

    warnings = String[]
    lambda = propagation_speed / frequency
    k = _frequency_to_wavenumber(
        frequency, propagation_speed, "solve_scattering")
    excitation isa AbstractExcitation &&
        _validate_scattering_excitation_wavenumber(
            excitation, k, "solve_scattering")

    # ── Step 1: Mesh validation ──
    mesh_report = mesh_resolution_report(mesh, frequency;
                                          points_per_wavelength=Float64(points_per_wavelength),
                                          c0=propagation_speed)

    if check_resolution && !mesh_report.meets_target
        msg = "Mesh under-resolved: edge_max/lambda=" *
              "$(round(mesh_report.edge_max_over_lambda, digits=3)), " *
              "target <= $(round(1.0/points_per_wavelength, digits=3)). " *
              "Refine the mesh, lower the frequency, or disable the check " *
              "only for a deliberate coarse-mesh study."
        push!(warnings, msg)
        if error_on_underresolved
            error("solve_scattering: $msg")
        elseif verbose
            println("  WARNING: $msg")
        end
    end

    # ── Step 2: Build RWG ──
    quality = assert_mesh_quality(
        mesh; allow_boundary=!closed, require_closed=closed,
        allow_junctions=allow_junctions)
    if quality.n_unconnected_edges > 0
        msg = _unconnected_edge_message(quality)
        push!(warnings, msg)
        verbose && println("  WARNING: $msg")
    end
    rwg = build_rwg(mesh; precheck=false)
    N = rwg.nedges
    N >= 1 ||
        throw(ArgumentError(
            "solve_scattering: mesh produces no RWG unknowns; at least two " *
            "triangles sharing an edge are required"))
    verbose && println(
        "  N = $N RWG unknowns " *
        "($(round(estimate_dense_matrix_gib(N), sigdigits=3)) GiB " *
        "one-matrix payload)")

    # ── Step 3: Method selection ──
    selected_method = method
    if method == :auto
        if N <= dense_direct_limit
            selected_method = :dense_direct
        elseif N <= dense_gmres_limit
            # With a near field this full, the preconditioner and the iterations
            # take longer than the direct solve, and the factors are as large.
            direct_is_faster = preconditioner in (:auto, :lu) &&
                _workflow_dense_direct_work_bytes(N) <= max_dense_matrix_bytes &&
                _sampled_nearfield_fill(mesh, rwg, nf_cutoff_lambda * lambda) > 0.3
            selected_method = direct_is_faster ? :dense_direct : :dense_gmres
        elseif N <= mlfma_threshold
            selected_method = :aca_gmres
        else
            selected_method = :mlfma
        end
        verbose && println("  Auto-selected method: $selected_method (N=$N)")
    else
        verbose && println("  Method: $selected_method (user-specified)")
    end
    verbose && formulation !== :efie && println(
        "  Formulation: $formulation" *
        (formulation === :cfie ? " (alpha=$(Float64(cfie_alpha)))" : ""))
    if preconditioner == :ilu &&
       selected_method in (:dense_gmres, :aca_gmres)
        throw(ArgumentError(
            "solve_scattering: preconditioner=:ilu is supported only by the MLFMA path; " *
            "use :lu, :diag, :none, or :auto with $selected_method"))
    end

    if selected_method !== :dense_direct
        _validate_gmres_options(gmres_tol, gmres_maxiter, gmres_memory, :left)
        _preflight_gmres_workspace(N, gmres_memory, _DEFAULT_MAX_GMRES_WORKSPACE_BYTES)
    end

    if selected_method in (:dense_direct, :dense_gmres)
        dense_bytes = selected_method == :dense_direct ?
            _workflow_dense_direct_work_bytes(N) :
            _checked_array_payload_bytes(
                ComplexF64, N, N;
                label="solve_scattering dense EFIE matrix")
        _enforce_payload_limit(
            dense_bytes, max_dense_matrix_bytes,
            selected_method == :dense_direct ?
                "solve_scattering dense direct workspace" :
                "solve_scattering dense EFIE matrix",
            "max_dense_matrix_bytes")
    end

    # ── Step 4: Excitation vector ──
    local v::Vector{ComplexF64}
    if excitation isa AbstractVector
        length(excitation) == N ||
            throw(DimensionMismatch(
                "solve_scattering: excitation length " *
                "$(length(excitation)) != N=$N"))
        v = Vector{ComplexF64}(excitation)
    else
        v = assemble_excitation(mesh, rwg, excitation;
                                quad_order=quad_order,
                                formulation=formulation,
                                cfie_alpha=cfie_alpha)
    end
    length(v) == N ||
        throw(DimensionMismatch(
            "solve_scattering: excitation length $(length(v)) != N=$N"))
    all(isfinite, v) ||
        throw(ArgumentError(
            "solve_scattering: excitation vector must contain only finite values"))

    # ── Step 5: Assembly ──
    local A_mlfma
    t_assembly = @elapsed begin
        if selected_method == :dense_direct || selected_method == :dense_gmres
            Z = assemble_Z_pec(
                mesh, rwg, k;
                formulation=formulation,
                cfie_alpha=cfie_alpha,
                quad_order=quad_order,
                near_quad_order=near_quad_order,
                singular_quad_points=singular_quad_points,
                mesh_precheck=false,
                max_output_bytes=max_dense_matrix_bytes)
        elseif selected_method == :aca_gmres
            A_aca = build_aca_operator(mesh, rwg, k;
                                       leaf_size=aca_leaf_size, eta=aca_eta,
                                       aca_tol=aca_tol, max_rank=aca_max_rank,
                                       max_storage_bytes=aca_storage_limit,
                                       quad_order=quad_order, mesh_precheck=false,
                                       formulation=formulation,
                                       cfie_alpha=cfie_alpha,
                                       near_quad_order=near_quad_order,
                                       singular_quad_points=singular_quad_points)
        elseif selected_method == :mlfma
            A_mlfma = build_mlfma_operator(mesh, rwg, k;
                                            quad_order=quad_order, verbose=verbose,
                                            formulation=formulation,
                                            cfie_alpha=cfie_alpha,
                                            near_quad_order=near_quad_order,
                                            singular_quad_points=singular_quad_points)
        end
    end
    verbose && println("  Assembly: $(round(t_assembly, digits=3)) s")

    if selected_method == :aca_gmres
        n_dense = length(A_aca.dense_blocks)
        n_lr = length(A_aca.lowrank_blocks)
        verbose && println("  ACA: $n_dense dense blocks, $n_lr low-rank blocks")
        A_aca.rank_limited_blocks > 0 && push!(warnings, _aca_rank_limit_message(
            A_aca.rank_limited_blocks, n_lr, A_aca.rank_limited_error,
            aca_tol, aca_max_rank))
    end

    # ── Step 6: Preconditioner ──
    local P_nf
    t_precond = 0.0
    precond_used = preconditioner
    if selected_method == :dense_direct
        P_nf = nothing
        t_precond = 0.0
    elseif selected_method == :mlfma
        # MLFMA uses its built-in near-field matrix for preconditioning. Its
        # incomplete factors are too inaccurate for bodies much smaller than a
        # wavelength, and complete factors are cheap for small systems.
        if preconditioner == :auto
            precond_used = N <= dense_direct_limit ? :lu : :ilu
        end
        if precond_used == :none
            P_nf = nothing
        else
            factorization = precond_used == :diag ? :diag : (precond_used == :ilu ? :ilu : :lu)
            t_precond = @elapsed begin
                P_nf = build_nearfield_preconditioner(A_mlfma.Z_near;
                                                       factorization=factorization)
            end
            nnz_ratio = nnz(A_mlfma.Z_near) / N^2
            verbose && println("  Preconditioner ($precond_used): $(round(t_precond, digits=3)) s, " *
                               "nnz=$(round(nnz_ratio*100, digits=1))%")
        end
    else
        if preconditioner == :auto
            precond_used = :lu
        end

        if precond_used == :none
            P_nf = nothing
        else
            cutoff = nf_cutoff_lambda * lambda
            factorization = precond_used == :diag ? :diag : :lu
            t_precond = @elapsed begin
                if selected_method == :dense_gmres
                    P_nf = build_nearfield_preconditioner(Z, mesh, rwg, cutoff;
                                                           factorization=factorization)
                elseif selected_method == :aca_gmres
                    P_nf = build_nearfield_preconditioner(A_aca;
                                                           factorization=factorization)
                end
            end
            if verbose
                detail = selected_method == :dense_gmres ?
                    "cutoff=$(round(cutoff, sigdigits=3)) m " *
                    "(nf_cutoff_lambda=$(nf_cutoff_lambda))" :
                    "source=ACA inadmissible blocks"
                println(
                    "  Preconditioner ($precond_used): " *
                    "$(round(t_precond, digits=3)) s, $detail, " *
                    "nnz=$(round(P_nf.nnz_ratio * 100, digits=1))%")
            end
        end
    end

    # ── Step 7: Solve ──
    gmres_iters = -1
    gmres_residual = NaN
    local I_coeffs::Vector{ComplexF64}
    retained_factor = nothing

    t_solve = @elapsed begin
        if selected_method == :dense_direct
            exact_work_bytes =
                _workflow_exact_dense_direct_work_bytes(N)
            enforce_exact_work = () -> _enforce_payload_limit(
                exact_work_bytes,
                max_dense_matrix_bytes,
                "solve_scattering exact dense direct workspace",
                "max_dense_matrix_bytes",
            )
            factor = _factor_dense_linear_system(
                Z,
                ComplexF64,
                "solve_scattering direct factorization";
                exact_fallback_check=enforce_exact_work,
            )
            retained_factor = factor
            I_coeffs = _solve_factored_linear_system(
                factor,
                Z,
                v,
                "solve_scattering direct solution";
                exact_fallback_check=enforce_exact_work,
            )
        elseif selected_method == :dense_gmres
            I_coeffs, stats = solve_gmres(Z, v;
                                           preconditioner=P_nf,
                                           tol=gmres_tol, maxiter=gmres_maxiter,
                                           memory=gmres_memory,
                                           check_gmres_convergence=check_gmres_convergence,
                                           check_true_residual=false)
            gmres_iters = stats.niter
        elseif selected_method == :aca_gmres
            I_coeffs, stats = solve_gmres(A_aca, v;
                                           preconditioner=P_nf,
                                           tol=gmres_tol, maxiter=gmres_maxiter,
                                           memory=gmres_memory,
                                           check_gmres_convergence=check_gmres_convergence,
                                           check_true_residual=false)
            gmres_iters = stats.niter
        elseif selected_method == :mlfma
            I_coeffs, stats = solve_gmres(A_mlfma, v;
                                           preconditioner=P_nf,
                                           tol=gmres_tol, maxiter=gmres_maxiter,
                                           memory=gmres_memory,
                                           check_gmres_convergence=check_gmres_convergence,
                                           check_true_residual=false)
            gmres_iters = stats.niter
        end
    end

    selected_operator = if selected_method in (:dense_direct, :dense_gmres)
        Z
    elseif selected_method == :aca_gmres
        A_aca
    else
        A_mlfma
    end
    if selected_method != :dense_direct
        gmres_residual = if check_true_residual
            _assert_true_residual(
                selected_operator,
                I_coeffs,
                v,
                "solve_scattering";
                tol=gmres_tol,
                factor=true_residual_factor,
                max_true_residual_exact_terms=exact_term_limit,
            )
        else
            _true_residual_ratio(
                selected_operator, I_coeffs, v, "solve_scattering";
                decide_at=Inf,
                max_true_residual_exact_terms=exact_term_limit)
        end
    end
    verbose && println("  Solve: $(round(t_solve, digits=3)) s" *
                       (gmres_iters >= 0 ? " ($gmres_iters GMRES iters)" : " (direct LU)"))

    result = ScatteringResult(
        I_coeffs,
        selected_method,
        N,
        t_assembly,
        t_solve,
        t_precond,
        gmres_iters,
        gmres_residual,
        mesh_report,
        warnings,
        formulation,
    )
    return_state || return result
    state = _retain_scattering_state(
        mesh, rwg, selected_operator, retained_factor, P_nf, v, copy(I_coeffs),
        frequency, propagation_speed, quad_order, selected_method,
        (tol=gmres_tol, maxiter=gmres_maxiter, memory=gmres_memory,
         check_gmres_convergence=check_gmres_convergence,
         check_true_residual=check_true_residual,
         true_residual_factor=true_residual_factor,
         max_true_residual_exact_terms=exact_term_limit),
        max_dense_matrix_bytes;
        excitation=excitation isa AbstractExcitation ? excitation : nothing)
    return (result=result, state=state)
end
