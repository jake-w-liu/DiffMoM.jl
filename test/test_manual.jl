using DiffMoM
using LinearAlgebra
using Test

manual_pages = [
    joinpath(folder, file)
    for (folder, _, files) in walkdir(joinpath(@__DIR__, "..", "docs", "src"))
    for file in files if endswith(file, ".md")
]
manual_text = Dict(page => replace(read(page, String), "\r\n" => "\n")
                   for page in manual_pages)

# Documenter takes displayed formulas from ```math blocks only. MathJax shows a
# reference as "(???)" unless the same page has the label at a tagged equation.
# The manual loads the packages base and ams, which have these environments.
@testset "Formulas of the manual" begin
    environments = split("align aligned alignat alignedat array bmatrix Bmatrix " *
                         "cases equation flalign gather gathered matrix multline " *
                         "pmatrix smallmatrix split subarray vmatrix Vmatrix")
    raw_formulas = String[]
    lost_references = String[]
    unknown_environments = String[]
    for (page, text) in manual_text
        prose = replace(text, r"^ *```.*?^ *```"ms => "")
        occursin(r"^ *\\[\[\]]"m, prose) && push!(raw_formulas, page)
        labels = Set(match[1] for match in
                     eachmatch(r"\\tag\{[^}]*\}\s*\\label\{([^}]*)\}", text))
        for match in eachmatch(r"\\(?:eq)?ref\{([^}]*)\}", text)
            match[1] in labels || push!(lost_references, "$page: $(match[1])")
        end
        for match in eachmatch(r"\\begin\{([^}]*)\}", text)
            chopsuffix(match[1], "*") in environments ||
                push!(unknown_environments, "$page: $(match[1])")
        end
    end
    @test !isempty(manual_text)
    @test isempty(raw_formulas)
    @test isempty(lost_references)
    @test isempty(unknown_environments)
end

# A cell beyond the header of its table does not appear on the page.
@testset "Tables of the manual" begin
    uneven = String[]
    for (page, text) in manual_text
        prose = replace(text, r"^ *```.*?^ *```"ms => "")
        for table in eachmatch(r"^\|.*(\n\|.*)+"m, prose)
            bars = [count(r"(?<!\\)\|", row) for row in split(table.match, '\n')]
            allequal(bars) || push!(uneven, "$page: $(first(split(table.match, '\n')))")
        end
    end
    @test isempty(uneven)
end

# The start page lists every chapter, and the lists of docstrings with one entry.
@testset "Start page of the manual" begin
    start_page = manual_text[joinpath(@__DIR__, "..", "docs", "src", "index.md")]
    navigation = read(joinpath(@__DIR__, "..", "docs", "make.jl"), String)
    chapters = [match[1] for match in eachmatch(r"\"([^\"]+\.md)\"", navigation)
                if match[1] != "index.md" && !startswith(match[1], "api/exported-")]
    @test length(chapters) > 50
    @test filter(page -> !occursin("]($page)", start_page), chapters) == []
end

@testset "Struct definitions of the manual" begin
    outdated = String[]
    for (page, text) in manual_text,
        block in eachmatch(r"^```julia\n(.*?)^```"ms, text)

        occursin(r"^(mutable )?struct "m, block[1]) || continue
        for definition in Meta.parseall(block[1]).args
            Meta.isexpr(definition, :struct) || continue
            name = definition.args[2]
            while name isa Expr
                name = name.args[1]
            end
            type = Base.unwrap_unionall(getglobal(DiffMoM, name))
            fields = filter(field -> Meta.isexpr(field, :(::)),
                            definition.args[3].args)
            same_names = Tuple(field.args[1] for field in fields) == fieldnames(type)
            same_types = same_names && all(zip(fields, fieldtypes(type))) do (field, actual)
                # The parameters of a parametric type have no value here.
                shown = try
                    Core.eval(DiffMoM, field.args[2])
                catch
                    return true
                end
                shown == actual
            end
            same_types || push!(outdated, "$page: $name")
        end
    end
    @test isempty(outdated)
end

@testset "Keywords in the headings of the manual" begin
    # The mesh page describes its common limits once, and the check is internal.
    left_out = [:max_vertices, :max_triangles, :max_raw_bytes, :exact_fallback_check]
    keyword_name(shown) = shown isa Symbol ? shown : keyword_name(shown.args[1])
    outdated = String[]
    for (page, text) in manual_text,
        heading in eachmatch(r"^#+ `(\w+!?\(.*;.*\))`"m, text)

        occursin("...", heading[1]) && continue
        call = Meta.parse(heading[1])
        shown = map(keyword_name, call.args[2].args)
        found = any(methods(getglobal(DiffMoM, call.args[1]))) do method
            actual = Base.kwarg_decl(method)
            shown ⊆ actual && setdiff(actual, shown) ⊆ left_out
        end
        found || push!(outdated, "$page: $(call.args[1])")
    end
    @test isempty(outdated)
end

# An example starts at a block that loads DiffMoM and goes on in the blocks
# after it. It must also load LinearAlgebra before it calls norm or dot.
@testset "Examples of the manual load LinearAlgebra" begin
    functions = filter(setdiff(names(LinearAlgebra), names(Base), names(DiffMoM))) do name
        Base.isidentifier(name) && getglobal(LinearAlgebra, name) isa Function
    end
    call = Regex("(?<![\\w.])(" * join(functions, "|") * ")\\(")
    incomplete = String[]
    for (page, text) in manual_text
        loaded = true
        for block in eachmatch(r"^```julia\n(.*?)^```"ms, text)
            occursin(r"^using DiffMoM"m, block[1]) && (loaded = false)
            occursin(r"^using .*LinearAlgebra"m, block[1]) && (loaded = true)
            loaded || !occursin(call, block[1]) || push!(incomplete, page)
        end
    end
    @test isempty(incomplete)
end

# Runs the examples of a page from top to bottom in a module of its own, like a
# reader who copies them into a script. `given` defines what the page takes from
# the reader, and `smaller` replaces sizes that take too long for a test. The
# pictures of the mesh preview need a browser. Returns the variables by name.
function run_examples(name...; given="", smaller=())
    page = joinpath(@__DIR__, "..", "docs", "src", name...)
    text = manual_text[page]
    for (printed, changed) in smaller
        occursin(printed, text) || error("$page has no $printed")
        text = replace(text, printed => changed)
    end
    example = Module(:Example)
    redirect_stdout(devnull) do
        include_string(example, given, "given")
        for (i, block) in enumerate(eachmatch(r"^```julia\n(.*?)^```"ms, text))
            occursin("save_mesh_preview", block[1]) ||
                include_string(example, block[1], "$page, block $i")
        end
    end
    return variable -> Base.invokelatest(getglobal, example, variable)
end

@testset "Examples of the manual run as printed" begin
    mktempdir() do folder
        # A bent sheet in millimetres and a sphere, each with one triangle twice.
        # The sphere for the comparison with the Mie series is coarser than the
        # packaged one.
        twice(mesh) = TriMesh(mesh.xyz, hcat(mesh.tri, mesh.tri[:, 1]))
        sheet = make_rect_plate(120.0, 80.0, 8, 6)
        sheet.xyz[3, :] .= sheet.xyz[1, :] .^ 2 ./ 500
        sphere = read_stl_mesh(joinpath(
            @__DIR__, "..", "validation", "mie", "sphere_ka2.1.stl"))
        coarse = coarsen_mesh_to_target_rwg(
            sphere, 500; allow_boundary=false, require_closed=true).mesh
        cd(folder) do
            foreach(mkpath, ("examples", joinpath("validation", "mie")))
            write_obj_mesh("input.obj", twice(sphere))
            write_obj_mesh("platform.obj", twice(sheet))
            write_obj_mesh(joinpath("examples", "demo_aircraft.obj"), twice(sheet))
            write_stl_mesh(joinpath("validation", "mie", "sphere_ka2.1.stl"), coarse)

            start = run_examples("getting-started", "quickstart.md")
            @test start(:Prad) ≈ start(:Pin) rtol=0.02

            plate = run_examples("tutorials", "01-first-pec-plate.md")
            @test plate(:relative_residual) < 1e-10
            @test plate(:field_decomposition_error) < 1e-10
            @test plate(:ratio) ≈ 1 rtol=0.02

            gradient = run_examples("tutorials", "02-adjoint-gradient-check.md")
            @test maximum(row.error for row in gradient(:rows)) < 1e-6

            steering = run_examples("tutorials", "03-beam-steering-design.md"; smaller=(
                "Nx = Ny = 12" => "Nx = Ny = 4",
                "make_sph_grid(180, 72)" => "make_sph_grid(36, 24)",
                "maxiter=300" => "maxiter=10"))
            @test steering(:J_opt) > steering(:J_pec)

            for page in (("tutorials", "04-sphere-mie-rcs.md"),
                         ("validation", "04-sphere-mie-benchmark.md"))
                mie = run_examples(page...)
                @test maximum(abs, mie(:delta_db)) < 1
            end

            for page in (("tutorials", "05-airplane-rcs.md"),
                         ("tutorials", "06-obj-repair-workflow.md"),
                         ("advanced", "01-complex-obj-platforms.md"),
                         ("advanced", "02-large-problem-strategy.md"))
                platform = run_examples(page...)
                @test platform(:rwg).nedges > 0
            end

            checks = run_examples("advanced", "04-debugging-playbook.md"; given="""
                using DiffMoM
                freq_hz = 3.0e9
                k = 2π * freq_hz / 299792458.0
                mesh = make_rect_plate(0.1, 0.1, 4, 4)
                rwg = build_rwg(mesh)
                Z_efie = assemble_Z_efie(mesh, rwg, k)
                v = assemble_v_plane_wave(
                    mesh, rwg, Vec3(0.0, 0.0, -k), 1.0, Vec3(1.0, 0.0, 0.0))
                patches = PatchPartition(collect(1:ntriangles(mesh)), ntriangles(mesh))
                Mp = precompute_patch_mass(mesh, rwg, patches)
                theta0 = fill(50.0, ntriangles(mesh))
                Z = assemble_full_Z(Z_efie, Mp, theta0; reactive=true)
                I = solve_forward(Z, v)
                grid = make_sph_grid(18, 36)
                G_mat = radiation_vectors(mesh, rwg, grid, k)
                pol_mat = pol_linear_x(grid)
                adjoint = solve_adjoint(Z, build_Q(G_mat, grid, pol_mat), I)
                g_adj = gradient_impedance(Mp, I, adjoint; reactive=true)
                """)
            @test checks(:relative_residual) < 1e-10
            @test checks(:solution_difference) < 1e-6
            @test checks(:radial_error) < 1e-10
            @test checks(:relative_difference) < 1e-10
        end
    end
end
