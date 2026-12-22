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
