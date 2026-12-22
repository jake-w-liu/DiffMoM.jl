# Native DRP1 wall de-embedding, independent port-row reference planes, and
# FLOAT/CUP pin reference planes: physical feed-line adapters verified against
# installed Sonnet Lite 18.53 run logs and documented in
# docs/src/advanced/sonnet-parity.md. Independent reference planes
# are Lite-license-blocked for ROW fields and CUP pins, so those paths anchor
# to Lite's verified feed-law structure plus internal consistency checks.

@testset "Native port-row independent reference planes" begin
    # A port electrical row can carry an independent reference plane in its
    # fields 8/9: <num> <z0> <r> <x> <l> <xp> <yp> [<type> <len>]. Lite 18.53
    # gates the feature on wall ports behind an independent-plane license but
    # the feed law is identical to DRP1 (verified on the probe matrix):
    # FIX removes the declared feed length, NONE only keeps the launch
    # discontinuity removal, bare/inert rows solve unchanged.
    fixture=joinpath(@__DIR__,"fixtures","native_drp_reference_planes")
    template=read(joinpath(fixture,"drp_base.son"),String)
    mktempdir() do dir
        variants=Dict(
            "row_fix" => replace(template,
                "1 50 0 0 0 0 10000" => "1 50 0 0 0 0 10000 FIX 700";count=1),
            "row_none" => replace(template,
                "1 50 0 0 0 0 10000" => "1 50 0 0 0 0 10000 NONE 700";count=1),
            "row_bare" => replace(template,
                "1 50 0 0 0 0 10000" => "1 50 0 0 0 0 10000 NONE";count=1),
            "row_fix0" => replace(template,
                "1 50 0 0 0 0 10000" => "1 50 0 0 0 0 10000 FIX 0";count=1))
        base_model=sonnet_planar_problem(read_sonnet_project(
            joinpath(fixture,"drp_base.son"));freq=2.5e9,_materials=true,_details=true)
        for (name,spec_expect) in (("row_fix",(:fix,700*2.54e-5)),
                ("row_none",(:none,0.0)),("row_bare",nothing),("row_fix0",nothing))
            path=joinpath(dir,name*".son");write(path,variants[name])
            model=sonnet_planar_problem(read_sonnet_project(path);
                freq=2.5e9,_materials=true,_details=true)
            spec=model.feed_drp[1]
            if spec_expect===nothing
                @test spec===nothing
            else
                @test spec!==nothing
                @test spec.mode==spec_expect[1]
                @test spec.length≈spec_expect[2]
                @test spec.calibration≈700*2.54e-5
                @test spec.kind==:wall
            end
        end
        # A wall DRP1 record and a row reference plane on the same wall
        # conflict loudly rather than silently choosing one.
        path=joinpath(dir,"conflict.son")
        write(path,replace(template,"1 50 0 0 0 0 10000" =>
            "1 50 0 0 0 0 10000 FIX 700";count=1) |> s->
            replace(s,"TMET" => "DRP1 LEFT FIX 1000\nTMET";count=1))
        e=try sonnet_planar_problem(read_sonnet_project(path);
                freq=2.5e9,_materials=true);nothing
            catch error;error end
        @test e isa ArgumentError
        @test occursin("conflicts with the DRP1 record",sprint(showerror,e))
        # Malformed tails reject instead of being silently ignored.
        for (tail,frag) in (("FIX","requires a length field"),
                ("REFP 700","unrecognized native port reference plane type"),
                ("FIX -1","nonnegative"),("X 1 2","trailing fields"))
            path=joinpath(dir,"bad.son")
            write(path,replace(template,"1 50 0 0 0 0 10000" =>
                "1 50 0 0 0 0 10000 $tail";count=1))
            e=try sonnet_planar_problem(read_sonnet_project(path);
                    freq=2.5e9,_materials=true);nothing
                catch error;error end
            @test e isa ArgumentError
            @test occursin(frag,sprint(showerror,e))
        end
    end
    # An interior (non-wall, non-CUP) port carrying a plane needs its own
    # adapter — `b_xyz.son` puts both ports on box walls, so moving port 1 to
    # the polygon's interior edge 0 gives a genuine interior gap port.
    gap_template=read(joinpath(@__DIR__,"fixtures","native_port_kind_token",
        "b_xyz.son"),String)
    mktempdir() do dir
        path=joinpath(dir,"gap.son")
        src=replace(gap_template,"POLY 1 1\n3\n1 50 0 0 0 0.0 0.5" =>
            "POLY 1 1\n0\n1 50 0 0 0 0.0 0.5 FIX 0.1";count=1)
        @test occursin("FIX 0.1",src)
        write(path,src)
        e=try sonnet_planar_problem(read_sonnet_project(path);
                freq=1e9,_materials=true);nothing
            catch error;error end
        @test e isa ArgumentError
        @test occursin("strip-feed adapter",sprint(showerror,e))
    end
    # Via-polygon ports have no feed adapter — a row plane tail must reject
    # loudly rather than being silently dropped.
    via_template=read(joinpath(@__DIR__,"fixtures","native_port_kind_token",
        "v_via.son"),String)
    mktempdir() do dir
        path=joinpath(dir,"via.son")
        write(path,replace(via_template,"1 50 0 0 0 9975 10000" =>
            "1 50 0 0 0 9975 10000 FIX 5";count=1))
        e=try sonnet_planar_problem(read_sonnet_project(path);
                freq=1e9,_materials=true);nothing
            catch error;error end
        @test e isa ArgumentError
        @test occursin("via-feed adapter",sprint(showerror,e))
    end
    # A grounded (number 0) wall port shorts out of the network — a plane on
    # its own row is meaningless and must reject; a wall DRP1 still applies
    # to the wall's other ports.
    mktempdir() do dir
        path=joinpath(dir,"grounded.son")
        write(path,replace(template,"1 50 0 0 0 0 10000" =>
            "0 50 0 0 0 0 10000 FIX 700";count=1))
        e=try sonnet_planar_problem(read_sonnet_project(path);
                freq=2.5e9,_materials=true);nothing
            catch error;error end
        @test e isa ArgumentError
        @test occursin("grounded port 0",sprint(showerror,e))
    end
end

@testset "Native wall DRP1 feed de-embedding (Lite oracle)" begin
    # Lite 18.53 solved these exact projects de-embedded at 2.5 and 3.5 GHz
    # (archived log_response.log). Their free-space cover is one sheet
    # impedance for every box mode. The standards of a wall are as long as its
    # plane (FIX) or its calibration length (NONE).
    fixture=joinpath(@__DIR__,"fixtures","native_drp_reference_planes")
    solved=Dict{Tuple{String,Float64},Matrix{ComplexF64}}()
    for name in ("drp_base","drp_fix1000","drp_none1000","drp_fixm500")
        project=read_sonnet_project(joinpath(fixture,name*".son"))
        for line in eachline(joinpath(fixture,name,"log_response.log"))
            row=tryparse.(Float64,split(line))
            length(row)==9 && row[1] in (2.5,3.5) || continue
            s=solve_sonnet_project(project,1e9row[1];method=:dense_fft).s
            native=[row[k]*cis(deg2rad(row[k+1])) for k in 2:2:8] # S11 S21 S12 S22
            @test vec(s)≈native atol=.003 norm=x->maximum(abs,x)
            solved[name,row[1]]=s
        end
    end
    @test length(solved)==8
    # `fixm500` (nonpositive FIX) is verified inert in Lite.
    @test solved["drp_fixm500",2.5]==solved["drp_base",2.5]
    # A calibrated line may be longer than half a wave. To continue it, its
    # whole turns must be known.
    project=read_sonnet_project(joinpath(fixture,"drp_base.son"))
    problem=sonnet_planar_problem(project;freq=3.5e9,_materials=true)
    mil=2.54e-5;zc=87-4im;gamma=.4+im*2π*3.5e9/299792458*sqrt(1.05)
    for calibrated in (1000mil,2000mil,5000mil),wanted in (.93calibrated,2100mil,9000mil)
        cal=DiffMoM.PlanarDoubleDelayCalibration(Matrix{ComplexF64}(I,2,2),
            planar_line_abcd(zc,gamma*calibrated),calibrated,0.)
        @test DiffMoM._sonnet_feed_line(problem,cal,wanted,3.5e9)≈
            planar_line_abcd(zc,gamma*wanted) rtol=1e-9
    end
    # De-embedded output still converges to the same raw solve: the raw
    # request must bypass every chain.
    r_raw=solve_sonnet_project(read_sonnet_project(
        joinpath(fixture,"drp_fix1000.son")),2.5e9;method=:dense_fft,raw=true)
    @test r_raw.s!=solved["drp_fix1000",2.5]
end

@testset "Native CUP pin independent reference planes" begin
    # A CUP port electrical row accepts the same <type> <len> tail: the pin's
    # plane shifts through the pad-edge strip while the group's
    # co-calibration standard removes the launch junction (E2 oracle).
    # Lite license-gates the whole feature, so the anchor is the verified
    # wall feed law plus internal consistency (NONE inert, FIX advances).
    fixture=joinpath(@__DIR__,"fixtures","native_cup_junction")
    template=read(joinpath(fixture,"cup.son"),String)
    mktempdir() do dir
        function staged(tail)
            path=joinpath(dir,replace(tail," "=>"_")*".son")
            write(path,replace(template,"1 50 0 0 0 0 0.5" =>
                "1 50 0 0 0 0 0.5 $tail";count=1))
            return path
        end
        r_base=solve_sonnet_project(read_sonnet_project(
            joinpath(fixture,"cup.son")),1e9;method=:dense)
        r_none=solve_sonnet_project(read_sonnet_project(staged("NONE 5")),1e9;method=:dense)
        r_fix=solve_sonnet_project(read_sonnet_project(staged("FIX 5")),1e9;method=:dense)
        @test r_none.s==r_base.s
        @test r_fix.s[1,1]!=r_base.s[1,1]
        # The FIX plane advances the solved phase like a feed unroll.
        @test angle(r_fix.s[1,1])!=angle(r_base.s[1,1])
        # The pin plane is intrinsic to the co-calibrated contract — it
        # applies even without `OPTIONS -d` (which gates only the wall
        # launch removal / DRP output stream).
        nodrp=replace(template,"OPTIONS  -d"=>"OPTIONS")
        @test !occursin("-d",nodrp)
        write(joinpath(dir,"nodrp.son"),nodrp)
        write(joinpath(dir,"nodrp_fix.son"),replace(nodrp,
            "1 50 0 0 0 0 0.5"=>"1 50 0 0 0 0 0.5 FIX 5";count=1))
        r_nodrp=solve_sonnet_project(read_sonnet_project(
            joinpath(dir,"nodrp_fix.son")),1e9;method=:dense)
        r_nodrp_base=solve_sonnet_project(read_sonnet_project(
            joinpath(dir,"nodrp.son")),1e9;method=:dense)
        @test r_nodrp.s[1,1]!=r_nodrp_base.s[1,1]
        # Malformed/unknown pin rows reject.
        e=try solve_sonnet_project(read_sonnet_project(staged("LINK")),1e9;
                method=:dense);nothing
            catch error;error end
        @test e isa ArgumentError
    end
end

@testset "Native FLOAT pin independent reference planes" begin
    # FLOAT CUP ports carry the same row tail. Paired rails must declare
    # matching planes (one per-label chain cannot express asymmetric feeds);
    # a single-sided declaration calibrates the shared differential feed.
    fixture=joinpath(@__DIR__,"fixtures","native_floating_power_waves")
    template=read(joinpath(fixture,"floating_raw.son"),String)
    mktempdir() do dir
        function staged(pos_tail,neg_tail="")
            src=replace(template,"1 50 0 0 0 .4375 .5" =>
                "1 50 0 0 0 .4375 .5 $pos_tail";count=1)
            isempty(neg_tail) || (src=replace(src,"-1 50 0 0 0 .5625 .5" =>
                "-1 50 0 0 0 .5625 .5 $neg_tail";count=1))
            path=joinpath(dir,replace("v_$(pos_tail)_$(neg_tail)"," "=>"_")*".son")
            write(path,src);return path
        end
        r_base=solve_sonnet_project(read_sonnet_project(
            joinpath(fixture,"floating_raw.son")),5e9;method=:dense)
        r_fix=solve_sonnet_project(read_sonnet_project(
            staged("FIX 2")),5e9;method=:dense)
        r_both=solve_sonnet_project(read_sonnet_project(
            staged("FIX 2","FIX 2")),5e9;method=:dense)
        r_none=solve_sonnet_project(read_sonnet_project(
            staged("NONE 2")),5e9;method=:dense)
        @test r_none.s==r_base.s
        @test r_fix.s!=r_base.s
        @test r_both.s==r_fix.s
        e=try solve_sonnet_project(read_sonnet_project(
                staged("FIX 2","FIX 4")),5e9;method=:dense);nothing
            catch error;error end
        @test e isa ArgumentError
        @test occursin("matching plane specs",sprint(showerror,e))
    end
end

# A native project of strips in a 1 mm air / 1 mm eps 2 box, 0.5 mm cells.
function strip_project(directory,polygons,ports;planes="",metal="",box="10 10 40 40")
    path=joinpath(directory,"strips.son")
    write(path,"FTYP SONPROJ 19 ! Sonnet Project File\nVER \"18.53\"\nHEADER\nEND HEADER\n"*
        "DIM\nANG DEG\nCAP PF\nCON /OH\nFREQ GHZ\nIND NH\nLNG MM\nRES OH\nEND DIM\n"*
        "CONTROL\nVARSWP\nOPTIONS -d\nSPEED 0\nEND CONTROL\nGEO\n"*planes*
        "TMET \"Lossless\" 0 SUP 0 0 0 0\nBMET \"Lossless\" 0 SUP 0 0 0 0\n"*metal*
        "BOX 1 $box 20 0\n1 1 1 0 0 0\n1 2 1 0 0 0\n"*join(ports)*
        "NUM $(length(polygons))\n"*join(polygons)*"END GEO\n")
    return read_sonnet_project(path)
end
strip_polygon(id,points;metal=-1)="0 $(length(points)+1) $metal N $id 1 1 100 100 0 0 0 Y\n"*
    join("$x $y\n" for (x,y) in vcat(points,points[1:1]))*"END\n"
strip_port(number,polygon,edge)="POR1 BOX\nPOLY $polygon 1\n$edge\n$number 50 0 0 0 0 0\n"

@testset "DRP1 names walls as the native box and polygons by their id" begin
    mktempdir() do directory
        # A stepped line along x, and the same line with x and y exchanged. The
        # y axis of a native file points down, so TOP is the wall at y=0.
        line=[(0,4),(0,5),(6,5),(6,6),(10,6),(10,3),(6,3),(6,4)]
        turned=[(y,x) for (x,y) in line]
        ports=[strip_port(1,5,0),strip_port(2,5,4)]
        for (along_x,along_y) in (("LEFT","TOP"),("RIGHT","BOTTOM"))
            sx=solve_sonnet_project(strip_project(directory,[strip_polygon(5,line)],ports;
                planes="DRP1 $along_x FIX 3\n"),3e9).s
            sy=solve_sonnet_project(strip_project(directory,[strip_polygon(5,turned)],ports;
                planes="DRP1 $along_y FIX 3\n"),3e9).s
            @test sx≈sy atol=1e-9
        end
        # LINK names a polygon by its id, whatever its place in the file.
        polygons=[strip_polygon(2,[(5,8),(5,9),(9,9),(9,8)]),strip_polygon(1,[(0,4),(0,5),(3,5),(3,4)]),
            strip_polygon(3,[(3,3),(3,6),(10,6),(10,3)])]
        ports=[strip_port(1,1,0),strip_port(2,3,2)]
        linked=strip_project(directory,polygons,ports;planes="DRP1 LEFT LINK\nPOLY 1 1\n2\n")
        @test sonnet_planar_problem(linked;freq=3e9,_materials=true,_details=true).feed_drp[1].length≈3e-3
        s=solve_sonnet_project(linked,3e9).s
        @test s==solve_sonnet_project(strip_project(directory,polygons,ports;planes="DRP1 LEFT FIX 3\n"),3e9).s
    end
    # The installed example links its left plane to vertex 3 of polygon 66, 180 mils from the wall.
    example=read_sonnet_project(joinpath(@__DIR__,"fixtures","native_sonnet_geometry_variables",
        "compatibility","trimmed_resistor.son"))
    model=sonnet_planar_problem(example;freq=1e9,_materials=true,_details=true)
    @test model.feed_drp[1].length≈180example.length_scale
end

@testset "Every wall port is de-embedded with its own feed" begin
    s_of(y)=(I-50y)/(I+50y)
    mktempdir() do directory
        # Two lines between opposite walls. Ports that share a number are the
        # separately numbered network with equal voltages; a negative number is
        # the return of its positive one, with a free common voltage.
        bars=[strip_polygon(k,[(0,y),(0,y+1),(10,y+1),(10,y)]) for (k,y) in ((1,9.5),(2,29.5))]
        ends=((1,0),(1,2),(2,0),(2,2))
        pair(numbers,planes)=strip_project(directory,bars,
            [strip_port(n,e...) for (n,e) in zip(numbers,ends)];planes,box="10 40 40 160")
        for planes in ("","DRP1 LEFT FIX 4\nDRP1 RIGHT FIX 2\n")
            four=solve_sonnet_project(pair((1,2,3,4),planes),6e9);y=four.y
            J=[1. 0;0 1;1 0;0 1];D=[.5 0;0 .5;-.5 0;0 -.5]
            common=-(transpose(J)*y*J)\(transpose(J)*y*D)
            joined=solve_sonnet_project(pair((1,2,1,2),planes),6e9)
            signed=solve_sonnet_project(pair((1,2,-1,-2),planes),6e9)
            @test joined.s≈s_of(transpose(J)*y*J) atol=1e-9
            @test signed.s≈s_of(transpose(D)*y*(D+J*common)) atol=1e-9
            # Voltages at the raw ports, which are sorted by number and whose
            # sign includes that of the number.
            sorted=[1,3,2,4]
            @test joined.voltage_transfer≈(four.voltage_transfer*J)[sorted,:] atol=1e-9
            @test signed.voltage_transfer≈
                [1,-1,1,-1].*(four.voltage_transfer*(D+J*common))[sorted,:] atol=1e-9
        end
        @test_throws ArgumentError solve_sonnet_project(pair((1,2,1,2),""),6e9;
            calibration=[Matrix{ComplexF64}(I,2,2) for _ in 1:2])
        # A line whose halves are lossless and resistive: the numbers of its
        # ports must not decide which metal calibrates them.
        halves=[strip_polygon(1,[(0,4),(0,5),(5,5),(5,4)]),strip_polygon(2,[(5,4),(5,5),(10,5),(10,4)];metal=0)]
        half(a,b)=solve_sonnet_project(strip_project(directory,halves,[strip_port(a,1,0),strip_port(b,2,2)];
            metal="MET \"Film\" 1 RES 100\n"),6e9).s
        @test half(1,2)≈half(2,1)[2:-1:1,2:-1:1] atol=1e-9
    end
end

@testset "Feed standards keep the surface impedance of the metal" begin
    # The native program prints the line parameters that it calibrates a wall port
    # with. Port 2 is a strip of a metal with skin effect at the right wall.
    fixture=joinpath(@__DIR__,"fixtures","native_cup_junction")
    number="([-+0-9.eE]+) - j([0-9.eE]+)"
    printed=Regex("! P2 F=([0-9.]+) Eeff=\\($number\\) Z0=\\($number\\)")
    rows=[parse.(Float64,m.captures) for m in eachmatch(printed,read(joinpath(fixture,"cup_response.log"),String))]
    @test length(rows)==3
    project=read_sonnet_project(joinpath(fixture,"cup.son"))
    for (gigahertz,er,ei,zr,zi) in rows
        f=1e9gigahertz
        model=sonnet_planar_problem(project;freq=f,_materials=true,_details=true)
        port=only(q for q in model.problem.ports if q.wall===:east)
        cal=DiffMoM._sonnet_feed_params(model.problem,port,f;nfeed=16,sheet_zs=model.sheet_zs)
        zc,gl=DiffMoM._line_params_of_abcd(cal.line)
        @test -(gl/cal.length*299792458/(2pi*f))^2≈er-ei*im rtol=5e-3
        @test zc≈zr-zi*im rtol=5e-3
    end
    # An inductive line has the same parameters along x and along y.
    mktempdir() do directory
        line=[(0,4),(0,5),(10,5),(10,4)];ports=[strip_port(1,5,0),strip_port(2,5,2)]
        metal="MET \"Thin\" 1 SUP 0 0 0 100\n"
        response(points,planes)=solve_sonnet_project(strip_project(directory,
            [strip_polygon(5,points;metal=0)],ports;planes,metal),3e9).s
        @test response(line,"DRP1 LEFT FIX 3\n")≈
            response([(y,x) for (x,y) in line],"DRP1 TOP FIX 3\n") atol=1e-9
    end
end

@testset "Feed standards without a declared length are not longer than needed" begin
    mktempdir() do directory
        line=[(0,4),(0,5),(10,5),(10,4)];ports=[strip_port(1,5,0),strip_port(2,5,2)]
        response(planes;kw...)=solve_sonnet_project(strip_project(directory,
            [strip_polygon(5,line)],ports;planes),1e7;kw...).s
        # Standards of 0.35 rad would be 25 and 50 times as long as the box here
        # and need 150 MB. Lines that are declared ten box widths long give the
        # same result.
        @test response("";max_bytes=2^24)≈
            response("DRP1 LEFT NONE 100\nDRP1 RIGHT NONE 100\n") atol=1e-8
    end
end
