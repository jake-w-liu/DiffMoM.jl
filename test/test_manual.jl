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
@testset "Formulas of the manual" begin
    raw_formulas = String[]
    lost_references = String[]
    for (page, text) in manual_text
        prose = replace(text, r"^ *```.*?^ *```"ms => "")
        occursin(r"^ *\\[\[\]]"m, prose) && push!(raw_formulas, page)
        labels = Set(match[1] for match in
                     eachmatch(r"\\tag\{[^}]*\}\s*\\label\{([^}]*)\}", text))
        for match in eachmatch(r"\\(?:eq)?ref\{([^}]*)\}", text)
            match[1] in labels || push!(lost_references, "$page: $(match[1])")
        end
    end
    @test !isempty(manual_text)
    @test isempty(raw_formulas)
    @test isempty(lost_references)
end
