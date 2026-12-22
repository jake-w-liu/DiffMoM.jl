module PlanarCircuitOpenGaugeTests
using DiffMoM, Test, LinearAlgebra

@testset "Exact opens retain independent unused voltage coordinates" begin
    for topology in (:series,:parallel),(capacitance,frequency) in ((0.,1e9),(1e-12,0.))
        circuit=PlanarCircuit(2,[1]);circuit_add_rlc!(circuit,1,2;c=capacitance,topology)
        @test_throws ArgumentError solve_planar_circuit(circuit,frequency)
        result=solve_planar_circuit(circuit,frequency;floating_gauge=:auto)
        @test result.s==ones(ComplexF64,1,1)
        @test result.gauge_nodes==[2]
        @test result.voltages[2,:]==[0]
        @test all(iszero,result.currents)
    end
    for format in (:s,:y),n in (1,2,3),frequency in (0.,1e9)
        circuit=PlanarCircuit(n+1,[1])
        matrix=format===:s ? Matrix{ComplexF64}(I,n,n) : zeros(ComplexF64,n,n)
        circuit_add_network!(circuit,[(1,p+1) for p in 1:n],matrix;format,z0=50+20im)
        result=solve_planar_circuit(circuit,frequency;floating_gauge=:auto)
        @test result.s==ones(ComplexF64,1,1)
        @test result.gauge_nodes==collect(2:n+1)
        @test all(iszero,result.currents)
    end
    # The parallel resonance is an exact open, with its branch still present.
    circuit=PlanarCircuit(2,[1]);circuit_add_rlc!(circuit,1,2;l=1.,c=1.,topology=:parallel)
    result=solve_planar_circuit(circuit,1/(2pi);floating_gauge=:auto)
    @test result.s==ones(ComplexF64,1,1)
    @test result.gauge_nodes==[2]
end

@testset "Lines whose common return is connected nowhere else" begin
    # Such a section is a series impedance: twice that of its shorted half,
    # at zero frequency its resistance. The return keeps a free potential.
    zc,delay,len=50.,1e-10,.02
    expected(r,f)=(series=iszero(f) ? complex(r*len) : (z=r+2im*pi*f*zc*delay/len;y=2im*pi*f*delay/zc/len;
        2sqrt(z/y)*tanh(sqrt(z*y)*len/2));[series 100;100 series]/(series+100))
    model=".model m LTRA(L=2.5e-7 C=1e-10 LEN=.02"
    mktempdir() do directory
        path=joinpath(directory,"lines.cir")
        for (card,r) in (("T1 a r b r Z0=50 TD=.1n",0.),("O1 a r b r m\n$model)",0.),("O1 a r b r m\n$model R=5)",5.),
                ("W1 a r b r N=1 L=.02 RLGCMODEL=m\n.model m W(MODELTYPE=RLGC N=1 Lo=2.5e-7 Co=1e-10)",0.))
            write(path,".subckt line a b r\n$card\n.ends line\n")
            circuit=PlanarCircuit(3,[(1,0),(2,0)])
            circuit_add_spice!(circuit,[1,2,3],planar_spice_model(planar_read_spice(path),"line"))
            for (f,gauges) in ((0.,[3]),(1.,Int[]),(1e9,Int[]))
                result=solve_planar_circuit(circuit,f;floating_gauge=:auto)
                @test result.s≈expected(r,f) atol=1e-13
                @test result.gauge_nodes==gauges
            end
        end
    end
    circuit=PlanarCircuit(3,[(1,0),(2,0)])
    circuit_add_line!(circuit,[(1,3),(2,3)],zc,f->2im*pi*f*delay)
    for (f,gauges) in ((0.,[3]),(1e9,Int[]))
        result=solve_planar_circuit(circuit,f;floating_gauge=:auto)
        @test result.s≈expected(0.,f) atol=1e-13
        @test result.gauge_nodes==gauges
    end
    # A shunt conductance ties the return to the conductor.
    circuit=PlanarCircuit(3,[(1,0),(2,0)])
    circuit_add_line!(circuit,[(1,3),(2,3)],zc,.3)
    result=solve_planar_circuit(circuit,0.;floating_gauge=:auto)
    series=2zc*tanh(.15)
    @test result.s≈[series 100;100 series]/(series+100) atol=1e-13
    @test isempty(result.gauge_nodes)
end

@testset "SPICE inactive currents and zero voltage-control gains preserve gauges" begin
    mktempdir() do directory
        path=joinpath(directory,"opens.cir")
        for (card,frequency,gauges) in (("Copen a b 0",1e9,[2,3,4]),
                ("Copen a b 1p",0.,[2,3,4]),("Iopen a b DC 2",1e9,[2,3,4]),
                ("Gopen a b c d 0",1e9,[2,3,4]),("Gopen a b c c 2",1e9,[2,3,4]),
                ("Eshort a b c d 0",1e9,[3,4]))
            write(path,".subckt inactive a b c d\n"*card*"\n.ends inactive\n")
            model=planar_spice_model(planar_read_spice(path),"inactive")
            circuit=PlanarCircuit(4,[1]);circuit_add_spice!(circuit,[1,2,3,4],model)
            result=solve_planar_circuit(circuit,frequency;floating_gauge=:auto)
            @test result.s≈ones(ComplexF64,1,1) atol=1e-15
            @test result.gauge_nodes==gauges
            @test all(iszero,result.currents)
        end
    end
end
end
