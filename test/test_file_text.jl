using DiffMoM, Test

# Files of other programs hold letters in Latin-1, byte-order marks and damaged numbers.
mktempdir() do folder
    latin(text) = UInt8.(collect(text))
    function read_text(reader, name, parts...)
        path = joinpath(folder, name)
        open(io -> foreach(part -> write(io, part), parts), path, "w")
        return reader(path)
    end
    row = "1 0.1 0 0.9 0 0.9 0 0.1 0\n"
    touchstone = "# GHZ S RI R 50\n" * row
    information(author) = "[Version] 2.0\n# GHZ S RI R 50\n[Number of Ports] 2\n" *
        "[Two-Port Data Order] 21_12\n[Number of Frequencies] 1\n[Begin Information]\n" *
        "[Author] $author\n[End Information]\n[Network Data]\n" * row * "[End]\n"
    spice(node) = ".subckt pad $node b\nR1 $node b 50\n.ends\n"
    spectre = "simulator lang=spectre\nsubckt pad (a b)\nR1 (a b) resistor r=50\nends pad\n"
    dxf(layer; flag=1) = "0\nSECTION\n2\nHEADER\n9\n\$INSUNITS\n70\n4\n0\nENDSEC\n0\nSECTION\n" *
        "2\nENTITIES\n0\nLWPOLYLINE\n8\n$layer\n90\n3\n70\n$flag\n10\n0\n20\n0\n10\n1\n20\n0\n" *
        "10\n0\n20\n1\n0\nENDSEC\n0\nEOF\n"
    gerber(aperture) = "G04 pad*\n%FSLAX26Y26*%\n%MOMM*%\n%ADD$(aperture)C,0.5*%\nD$aperture*\n" *
        "X0Y0D02*\nX1000000Y0D01*\nM02*\n"
    obj(corner) = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 $corner\n"
    msh(count) = "\$MeshFormat\n2.2 0 8\n\$EndMeshFormat\n\$Nodes\n$count\n1 0 0 0\n2 1 0 0\n" *
        "3 0 1 0\n\$EndNodes\n\$Elements\n1\n1 2 2 1 1 1 2 3\n\$EndElements\n"
    project = joinpath(folder, "line.toml")
    write_planar_project(project,
        load_planar_project(joinpath(pkgdir(DiffMoM), "examples", "planar_project_line.toml")))

    @testset "Files of other programs" begin
        @testset "byte-order mark: $name" for (name, reader, text) in (
                ("a.s2p", planar_read_touchstone, touchstone), ("a.cir", planar_read_spice, spice("a")),
                ("a.scs", planar_read_spectre, spectre), ("a.dxf", read_dxf, dxf("M1")),
                ("a.gbr", read_gerber, gerber(10)), ("a.obj", read_obj_mesh, obj(3)),
                ("a.msh", read_msh_mesh, msh(3)),
                ("a.toml", load_planar_project, read(project, String)))
            @test read_text(reader, name, "\ufeff", text) isa Any
        end

        @testset "Latin-1" begin
            network = read_text(planar_read_touchstone, "b.s2p", latin(information("Jörg")))
            @test network.frequencies == [1e9]
            layout = read_text(read_dxf, "b.dxf", latin(dxf("Kühlfläche")))
            @test only(layout.polygons).layer == "Kühlfläche"
            @test_throws "unsupported SPICE identifier ä" read_text(
                planar_read_spice, "b.cir", latin(spice("ä")))
        end

        @testset "integer with too many digits: $name" for (name, reader, text) in (
                ("c.dxf", read_dxf, dxf("M1"; flag="9"^20)), ("c.gbr", read_gerber, gerber("9"^20)),
                ("c.obj", read_obj_mesh, obj("9"^20)), ("c.msh", read_msh_mesh, msh("9"^20)),
                ("c.s2p", planar_read_touchstone,
                 replace(information("me"), "[Number of Ports] 2" => "[Number of Ports] " * "9"^20)))
            @test_throws "invalid integer" read_text(reader, name, text)
        end

        @testset "Spectre comments" begin
            header = "// Generated for: spectre\n* June\n; export\n"
            commented = replace(spectre, "r=50" => "r=50 // ohms", "ends" => "// end\nends")
            library = read_text(planar_read_spectre, "d.scs", header, commented)
            @test only(keys(library.definitions)) == "pad"
            @test length(only(values(library.definitions)).cards) == 1
            # Two slashes in a file name are no comment.
            @test DiffMoM._spectre_uncommented("n1 (a b) nport file=\"a//b.s2p\" // S") ==
                "n1 (a b) nport file=\"a//b.s2p\" "
        end

        damaged = joinpath(folder, "features.gz")
        write(damaged, UInt8[0x1f, 0x8b, 0x08, 0, 0, 0, 0, 0, 0, 3, 0xff, 0xff])
        @test_throws r"cannot read compressed file .*features.gz" read_odb_features(damaged)

        write(project, "[project\n")
        @test_throws "line.toml" load_planar_project(project)
    end
end
