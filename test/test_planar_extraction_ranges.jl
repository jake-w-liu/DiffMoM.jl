using Test, LinearAlgebra, DiffMoM

@testset "planar extraction retains finite admittance and angular-frequency ranges" begin
    # A nonzero finite admittance is a current path even when squaring its
    # magnitude (or its spacing) underflows or overflows.
    for scale in (1e-200, 1e200), phase in (1.0 + 0im, -1im, 1 - 1im)
        admittance = scale * phase
        for Y in (reshape([admittance], 1, 1),
                ComplexF64[admittance -admittance; -admittance admittance])
            extracted = planar_inductor(Y, 1e9)
            reference = inv(admittance)
            @test extracted.z == reference
            @test extracted.r == real(reference)
            @test extracted.l ≈ Float64(BigFloat(imag(reference)) /
                (2big(pi) * BigFloat(1e9))) rtol=4eps(Float64)
        end
    end
    @test_throws ArgumentError planar_inductor(zeros(ComplexF64, 1, 1), 1e9)
    @test_throws ArgumentError planar_inductor(reshape(ComplexF64[Inf], 1, 1), 1e9)

    # Both a huge angular frequency and a huge intermediate value/f are
    # avoidable. Compare each result with arithmetic that has wider range.
    for (reactance, frequency) in ((1e308, 1e308), (1., 1e308),
            (1e308, .1), (1e-308, 1e-308), (-1e308, 1e308))
        expected = Float64(BigFloat(reactance) /
            (2big(pi) * BigFloat(frequency)))
        for extracted in (planar_inductor(reshape(ComplexF64[inv(im * reactance)], 1, 1), frequency),
                DiffMoM._rlgc_of(1., im * reactance, frequency))
            @test extracted.l ≈ expected rtol=4eps(Float64) atol=nextfloat(0.)
            !iszero(expected) && @test !iszero(extracted.l)
        end
    end

    # Exercise the public single- and multiconductor line paths. The
    # measured electrical length is independent of the frequency metadata.
    gl, zc, length_m, frequency = .02 + .2im, 50., .1, 1e308
    a, b = coth(gl) / zc, -csch(gl) / zc
    Y = ComplexF64[a b; b a]
    scalar = planar_rlgc(Y, length_m, frequency)
    expected_l = Float64(imag(BigFloat(zc) * Complex{BigFloat}(gl) /
        BigFloat(length_m)) / (2big(pi) * BigFloat(frequency)))
    expected_c = Float64(imag(Complex{BigFloat}(gl) / BigFloat(zc) /
        BigFloat(length_m)) / (2big(pi) * BigFloat(frequency)))
    @test scalar.l ≈ expected_l rtol=1e-12 atol=nextfloat(0.)
    @test scalar.c ≈ expected_c rtol=1e-12 atol=nextfloat(0.)
    @test scalar.l > 0 && scalar.c > 0
    coupled = zeros(ComplexF64, 4, 4)
    coupled[[1, 3], [1, 3]] = Y
    coupled[[2, 4], [2, 4]] = Y
    multi = planar_rlgc(coupled, length_m, frequency)
    @test diag(multi.l) ≈ fill(expected_l, 2) rtol=1e-12 atol=nextfloat(0.)
    @test diag(multi.c) ≈ fill(expected_c, 2) rtol=1e-12 atol=nextfloat(0.)
    @test all(>(0), diag(multi.l)) && all(>(0), diag(multi.c))
end

@testset "planar extraction refuses an ambiguous line phase" begin
    f, len, zc, loss = 9e9, .02, 50., .005
    section(gl) = [coth(gl) -csch(gl); -csch(gl) coth(gl)] / zc
    phase(turns) = complex(loss, 2pi * turns)
    inductance(turns) = zc * turns / (len * f)
    for turns in (1e-3, .24, .26, .49)
        extracted = planar_rlgc(section(phase(turns)), len, f)
        @test extracted.l ≈ inductance(turns) rtol=1e-10
        @test extracted.c ≈ inductance(turns) / zc^2 rtol=1e-10
        @test extracted.r ≈ zc * loss / len rtol=1e-10
    end
    # Between half a wavelength and a whole one the phase in [-pi,pi] is
    # negative and would give a negative inductance and capacitance.
    for turns in (.51, .75, .98)
        Y, gl = section(phase(turns)), phase(turns)
        calibration = DoubleDelayCal(0, zc, gl - 2pi * im, len, 0)
        @test_throws r"phase_hint" planar_rlgc(Y, len, f)
        @test_throws r"phase_hint" planar_rlgc(calibration, f)
        @test_throws r"phase_hint" planar_rlgc_sweep([Y], len, [f])
        phase_hint = 2pi * turns + 2
        for extracted in (planar_rlgc(Y, len, f; phase_hint), planar_rlgc(calibration, f; phase_hint),
                only(planar_rlgc_sweep([Y], len, [f]; phase_hint)))
            @test extracted.l ≈ inductance(turns) rtol=1e-10
            @test extracted.c ≈ inductance(turns) / zc^2 rtol=1e-10
        end
    end
    # An explicit hint keeps lines with a backward wave, and rounding errors
    # of an almost resistive section are no ambiguity.
    @test planar_rlgc(section(complex(loss, -1)), len, f; phase_hint=-1).l < 0
    @test isfinite(planar_rlgc(section(complex(.1, -1e-9)), len, f).l)
    @test_throws ArgumentError planar_rlgc(section(phase(.2)), len, f; phase_hint=NaN)
end
