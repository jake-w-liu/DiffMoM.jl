using DiffMoM,Test,LinearAlgebra

function _touchstone_budget_file(path,kind,n)
    open(path,"w") do io
        if kind in (:data,:reference)
            println(io,"[Version] 2.1\n# HZ S RI R 50\n[Number of Ports] ",n,"\n[Number of Frequencies] 1")
            kind==:reference && println(io,"[Reference] ",repeat("50 ",n))
            println(io,"[Network Data]\n1 ",repeat("0 0 ",n*n),"\n[End]")
        else
            println(io,kind==:options ? "# HZ S RI R "*repeat("50 ",n) :
                "# HZ S RI R 50\n! TERM "*repeat("50 0 ",n))
            print(io,"1 ")
            for p in 1:n
                p>1 && println(io)
                for q in 1:n
                    q>1 && (q-1)%4==0 && println(io)
                    print(io,"0 0 ")
                end
            end
            println(io)
        end
    end
end

@testset "Explicit empty Touchstone Reference rejects rather than using defaults" begin
    mktempdir() do directory
        for version in ("2.0","2.1"),n in (1,2),reference in ("[Reference]","[reference]   ","[Reference]\n! no values\n\t")
            path=joinpath(directory,"empty.s$(n)p")
            header="[Version] $version\n# HZ S RI R 50\n[Number of Ports] $n\n[Number of Frequencies] 1\n"*
                (n==2 ? "[Two-Port Data Order] 21_12\n" : "")
            response="[Network Data]\n1 "*repeat("0 0 ",n*n)*"\n[End]\n"
            original=header*reference*"\n"*response;write(path,original)
            error=try planar_read_touchstone(path);nothing catch e;e end
            @test error isa ArgumentError && occursin("[Reference]",sprint(showerror,error))
            @test read(path,String)==original
            # The optional keyword may be absent, or it may start a wrapped
            # set of values on the next line. Both retain valid defaults/data.
            write(path,header*response)
            @test planar_read_touchstone(path).z0==fill(50.,n)
            write(path,header*"[Reference]\n"*join(fill("75",n),"\n")*"\n"*response)
            @test planar_read_touchstone(path).z0==fill(75.,n)
        end
    end
end

@testset "Touchstone valid long records reject before numeric allocation" begin
    mktempdir() do directory
        for kind in (:data,:reference,:term,:options)
            path=joinpath(directory,"$(kind).s224p")
            _touchstone_budget_file(path,kind,224)
            accepted=planar_read_touchstone(path;max_bytes=32*1024^2)
            @test size(accepted.s[1])==(224,224) && iszero(norm(accepted.s[1]))
            @test_throws ArgumentError planar_read_touchstone(path;max_bytes=512)
            bytes=@allocated try planar_read_touchstone(path;max_bytes=512) catch;end
            @test bytes<50_000
            if kind in (:data,:reference)
                anonymous=joinpath(directory,"$(kind).ts");cp(path,anonymous)
                @test_throws ArgumentError planar_read_touchstone(anonymous;max_bytes=512)
                bytes=@allocated try planar_read_touchstone(anonymous;max_bytes=512) catch;end
                @test bytes<50_000
            end
        end
        # Triangular input still produces a dense output; its lower-bound
        # workspace check does not assume 2*n*n input fields.
        path=joinpath(directory,"triangle.s3p")
        write(path,"[Version] 2.1\n# HZ S RI R 50\n[Number of Ports] 3\n[Number of Frequencies] 1\n[Matrix Format] Lower\n[Network Data]\n1 0 0 .1 0 0 0 .2 0 .3 0 0 0\n[End]\n")
        @test planar_read_touchstone(path;max_bytes=4000).s[1]≈[0 .1 .2;.1 0 .3;.2 .3 0]
        # Long numerical precision is valid independently of the line length.
        path=joinpath(directory,"precision.s1p")
        write(path,"# HZ S RI R 50\n1 0."*repeat("0",100_000)*" 0\n")
        @test planar_read_touchstone(path;max_bytes=4000).s[1]==zeros(ComplexF64,1,1)
    end
end

@testset "Touchstone streaming numeric/options/termination preflight" begin
    line="1 "*repeat("0 0 ",224^2)
    target=Float64[]
    @test_throws ArgumentError DiffMoM._touchstone_append_numbers!(target,line,0,512)
    @test isempty(target)
    bytes=@allocated try DiffMoM._touchstone_append_numbers!(target,line,0,512) catch;end
    @test bytes<10_000
    DiffMoM._touchstone_append_numbers!(target,line,0,1_000_000)
    @test length(target)==100353 && target[1]==1 && all(iszero,view(target,2:length(target)))
    for (helper,text) in ((DiffMoM._touchstone_options,"HZ S RI R "*repeat("50 ",224)),
            (DiffMoM._touchstone_termination_values,repeat("50 0 ",224)))
        @test_throws ArgumentError helper(text;max_bytes=512)
        bytes=@allocated try helper(text;max_bytes=512) catch;end
        @test bytes<20_000
    end
    refs=Float64[]
    DiffMoM._touchstone_append_numbers!(refs,"50 75",0,16)
    @test_throws ArgumentError DiffMoM._touchstone_append_numbers!(refs,"100",0,16)
    @test refs==[50,75]
    @test DiffMoM._touchstone_options("HZ S RI R 50D0")[4]==[50.]
    @test DiffMoM._touchstone_termination_values("50 10 &")==([50.,10.],true)
    @test_throws ArgumentError DiffMoM._touchstone_termination_values("50 & 10")
end

@testset "Touchstone references, order and records stay unambiguous" begin
    mktempdir() do dir
        p=joinpath(dir,"data.s2p")
        header="[Version] 2.1\n# Hz S RI R 50\n[Number of Ports] 2\n[Two-Port Data Order] 21_12\n[Number of Frequencies] 1\n"
        matrix="[Network Data]\n1 1 0 2 0 3 0 4 0\n"
        noise="[Number of Noise Frequencies] 1\n"
        block="[Noise Data]\n1 0 0 0 1\n"
        for body in (header*"[Mixed-Mode Order]\n! empty\n"*matrix,
                header*"[Noise Data]\n"*matrix,header*matrix*"[Noise Data]\n",
                header*matrix*block,header*noise*matrix,
                header*replace(noise,"1"=>"0")*matrix,
                header*noise*matrix*replace(block,"1 0"=>"2 0"),
                header*matrix*"[Reference] 25 75\n",
                replace(header,"R 50"=>"R 50 75")*matrix,
                replace(header,"# Hz"=>"# MHz Hz")*matrix,
                replace(header,"S RI"=>"S Z RI")*matrix,
                replace(header,"S RI"=>"S RI MA")*matrix,
                replace(header,"R 50"=>"R 25 R 50")*matrix)
            write(p,body*"[End]\n")
            @test_throws ArgumentError planar_read_touchstone(p)
        end
        for order in ("[Mixed-Mode Order] D1,2 C1,2","[Mixed-Mode Order]\nD1,2\nC1,2")
            write(p,header*order*"\n"*matrix*"[End]\n")
            @test only(planar_read_touchstone(p).s)≈[5. 2.;1. 0.] atol=2e-15
        end
        # Noise is separate from the network and may follow Z data.
        for kind in ("S","Z")
            write(p,replace(header," S "=>" $kind ")*noise*matrix*block*"[End]\n")
            data=planar_read_touchstone(p)
            physical=[1. 3.;2. 4.]
            expected=kind=="S" ? physical : (physical-50I)/(physical+50I)
            @test only(data.s)≈expected atol=2e-15
        end
    end
end

@testset "Legacy normalized matrices avoid physical intermediate range loss" begin
    mktempdir() do dir
        for r in ("1e308","1e-308","5e-324"), kind in ("Y","Z","H","G")
            path=joinpath(dir,"example.s2p")
            # Normalized resistance 2 and conductance 2 give ±1/3.
            for refs in (r,"$r $r")
                write(path,"# Hz $kind RI R $refs\n1 2 0 0 0 0 0 2 0\n")
                data=planar_read_touchstone(path)
                @test data.z0==fill(parse(Float64,r),2)
                @test only(data.s)≈Diagonal([kind in ("Z","H") ? 1/3 : -1/3,
                    kind in ("Z","G") ? 1/3 : -1/3]) atol=3e-16
            end
        end
    end
end

@testset "Both public Touchstone exports preserve existing files on invalid input" begin
    mktempdir() do dir
        p=joinpath(dir,"output.s5p")
        matrix=[complex(i/100,j/100) for i in 1:5,j in 1:5]
        for writer in (write_touchstone,planar_write_touchstone)
            write(p,"existing")
            for freqs in ([1.,1.],[2.,1.],[big"1e500"],[big"1e-500"],
                    [big"1.0",1+eps(BigFloat)])
                @test_throws ArgumentError writer(p,freqs,fill(matrix,length(freqs)))
                @test read(p,String)=="existing"
            end
            for bad in (big"1e500",big"1e-500")
                @test_throws ArgumentError writer(p,[1.],[fill(bad,5,5)])
                @test read(p,String)=="existing"
                @test_throws ArgumentError write_touchstone(p,[1.],[matrix],bad)
                @test read(p,String)=="existing"
            end
            writer(p,[0.,1e9],[matrix,-matrix])
            @test planar_read_touchstone(p).s==[matrix,-matrix]
            if writer===write_touchstone
                fields=filter(line->!startswith(line,('!','#')),readlines(p))
                @test all(line->length(split(line))<=9,fields)
            end
        end
    end
end

@testset "Line endings and legacy noise preserve two-port data" begin
    mktempdir() do dir
        p=joinpath(dir,"response.s2p")
        rows=["# MHz S RI R 50","10 0 0 1 0 .5 0 0 0","20 0 0 .5 0 1 0 0 0",
            "1 0 0 0 0","10 0 0 0 0"]
        for eol in ("\n","\r","\r\n")
            write(p,join(rows,eol))
            data=planar_read_touchstone(p)
            @test data.frequencies==[1e7,2e7]
            @test data.s==[[0. .5;1. 0.],[0. 1.;.5 0.]]
            write(p,join([rows...,"2 0 0 0 0"],eol))
            @test_throws ArgumentError planar_read_touchstone(p)
        end
    end
end

@testset "Touchstone transmission survives the open and short limits" begin
    mktempdir() do dir
        path=joinpath(dir,"limits.s2p")
        for kind in ("Y","Z"), scale in (1e12,1e16,1e25)
            M=scale*[2. .3;.3 1.]
            fields=join(["$v 0" for v in vec(M)]," ")
            write(path,"[Version] 2.1\n# Hz $kind RI R 50\n[Number of Ports] 2\n"*
                "[Two-Port Data Order] 21_12\n[Reference] 50 75\n[Number of Frequencies] 1\n"*
                "[Network Data]\n1 $fields\n[End]\n")
            # Independently solve physical terminal equations for a unit
            # incident wave at port 1. No subtraction of nearly equal waves.
            transmission=setprecision(BigFloat,256) do
                Z=kind=="Z" ? BigFloat.(M) : inv(BigFloat.(M))
                current=(Z+Diagonal(BigFloat[50,75]))\BigFloat[2sqrt(big(50)),0]
                Float64(-sqrt(big(75))*current[2])
            end
            S=only(planar_read_touchstone(path).s)
            @test S[2,1]≈transmission rtol=4e-15
            @test S[1,2]≈transmission rtol=4e-15
        end
    end
end
