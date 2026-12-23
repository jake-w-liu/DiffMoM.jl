# Greens2D.jl — 2D scalar Green's function for Helmholtz equation
#
# Convention: exp(+iωt)
# G₂D(r,r') = (-i/4) H₀⁽²⁾(k|r-r'|)
# Satisfies: (∇² + k²) G = -δ(r-r')

export greens_2d, self_cell_integral_2d

const _SELF_CELL_SERIES_CUTOFF_2D = 0.5
const _GREENS_SERIES_CUTOFF_2D = 0.5
const _EULER_GAMMA_2D = Float64(Base.MathConstants.eulergamma)
const _SELF_CELL_FALLBACK_PRECISION_2D = 256
const _GREENS_EXACT_PHASE_THRESHOLD_2D = 128.0

@inline function _greens_phase_precision_2d(
        k::Float64, r::Vec2, rp::Vec2)
    return _source_radial_phase_precision(
        k,
        Vec3(r[1], r[2], 0.0),
        Vec3(rp[1], rp[2], 0.0),
    )
end

@noinline function _greens_2d_exact(r::Vec2, rp::Vec2, k::Float64)
    precision = _greens_phase_precision_2d(k, r, rp)
    return setprecision(BigFloat, precision) do
        dx = BigFloat(r[1]) - BigFloat(rp[1])
        dy = BigFloat(r[2]) - BigFloat(rp[2])
        distance = hypot(dx, dy)
        iszero(distance) && return zero(ComplexF64)
        argument = BigFloat(k) * distance

        value = if argument <= BigFloat(_GREENS_SERIES_CUTOFF_2D)
            argument2_over_4 = (argument / 2)^2
            term = one(BigFloat)
            j0_series = one(BigFloat)
            harmonic = zero(BigFloat)
            y0_correction = zero(BigFloat)
            for order in 1:128
                harmonic += inv(BigFloat(order))
                term *= -argument2_over_4 / BigFloat(order)^2
                j0_series += term
                y0_correction -= harmonic * term
                abs(term) <= eps(BigFloat) * abs(j0_series) && break
            end
            logarithmic_factor = log(argument) - log(BigFloat(2)) +
                                 BigFloat(Base.MathConstants.eulergamma)
            Complex{BigFloat}(
                -(logarithmic_factor * j0_series + y0_correction) /
                 (2 * BigFloat(pi)),
                -j0_series / 4,
            )
        elseif argument <= BigFloat(_GREENS_EXACT_PHASE_THRESHOLD_2D)
            converted_argument = Float64(argument)
            Complex{BigFloat}(
                (-im / 4) * besselh(0, 2, converted_argument))
        else
            # H_0^(2)(z) asymptotic expansion.  At z>128 the omitted term
            # after convergence is far below a Float64 ulp, while the phase is
            # reduced from the exact supplied coordinates and wavenumber.
            term = one(Complex{BigFloat})
            series = term
            for order in 1:24
                odd = BigFloat(2order - 1)
                term *= Complex{BigFloat}(0, -1) * (-odd^2) /
                        (BigFloat(order) * 8 * argument)
                series += term
                abs(term) <= eps(Float64) * abs(series) && break
            end
            phase = exp(Complex{BigFloat}(
                0, -(argument - BigFloat(pi) / 4)))
            (-Complex{BigFloat}(0, 1) / 4) *
            sqrt(2 / (BigFloat(pi) * argument)) * phase * series
        end

        converted = ComplexF64(value)
        isfinite(converted) ||
            throw(OverflowError(
                "greens_2d value is outside the representable ComplexF64 range."))
        return converted
    end
end

# Asymptotic series of H_0^(2) for k*R > 128.  The rounding error of a phase kept
# in one Float64 value grows with the distance, so the phase is a sum of two.
@inline function _large_greens_2d(
        r::Vec2, rp::Vec2, k::Float64, distance::Float64)
    dx, dx_low = _two_sum_2d(r[1], -rp[1])
    dy, dy_low = _two_sum_2d(r[2], -rp[2])
    x_square, y_square = dx * dx, dy * dy
    square, square_low = _two_sum_2d(x_square, y_square)
    distance_square = distance * distance
    distance_low = (
        (square - distance_square) + square_low +
        fma(dx, dx, -x_square) + fma(dy, dy, -y_square) -
        fma(distance, distance, -distance_square) +
        2 * (dx * dx_low + dy * dy_low)) / (2 * distance)
    phase = k * distance
    phase_low = fma(k, distance, -phase) + k * distance_low

    eighth = inv(8 * phase)
    term = one(ComplexF64)
    series = term
    for order in 1:24
        term *= complex(0.0, (2order - 1)^2 * eighth / order)
        series += term
        abs2(term) <= eps(Float64)^2 / 4 && break
    end
    return complex(0.25, -0.25) / sqrt(π * phase) *
           cis(-phase) * cis(-phase_low) * series
end

@inline function _two_sum_2d(first::Float64, second::Float64)
    total = first + second
    shifted = total - first
    return total, (first - (total - shifted)) + (second - shifted)
end

function _small_greens_2d(k::Float64, distance::Float64, phase::Float64)
    phase2_over_4 = (phase / 2)^2
    term = 1.0
    j0_series = 1.0
    harmonic = 0.0
    y0_correction = 0.0

    for order in 1:32
        harmonic += inv(Float64(order))
        term *= -phase2_over_4 / (order * order)
        j0_series += term
        y0_correction -= harmonic * term
        abs(term) <= eps(Float64) * abs(j0_series) && break
    end

    log_phase = iszero(phase) ? log(k) + log(distance) : log(phase)
    logarithmic_factor = log_phase - log(2.0) + _EULER_GAMMA_2D
    return ComplexF64(
        -(logarithmic_factor * j0_series + y0_correction) / (2π),
        -j0_series / 4,
    )
end

@inline function _scale_by_positive_square_2d(value::Float64, scale::Float64)
    iszero(value) && return value
    value_fraction, value_exponent = frexp(value)
    scale_fraction, scale_exponent = frexp(scale)
    return ldexp(
        value_fraction * scale_fraction * scale_fraction,
        value_exponent + 2 * scale_exponent,
    )
end

function _small_self_cell_normalized_2d(
        k::Float64, a_eq::Float64, ka::Float64)
    # Work with the finite ratios J₁(z)/z and
    # (zY₁(z) + 2/π)/z².  Evaluating zH₁⁽²⁾(z) - 2i/π directly loses the
    # logarithmic real part once z² approaches machine precision.
    z2_over_4 = (ka / 2)^2
    term = 1.0
    j_series = 1.0
    harmonic = 0.0
    y_series = 1.0 - 2 * _EULER_GAMMA_2D

    for order in 1:32
        harmonic += inv(Float64(order))
        term *= -z2_over_4 / (order * (order + 1))
        j_series += term
        digamma_sum = 2 * harmonic + inv(Float64(order + 1)) -
                       2 * _EULER_GAMMA_2D
        y_series += digamma_sum * term
        abs(term) <= eps(Float64) * abs(j_series) && break
    end

    j_ratio = j_series / 2
    log_ka = iszero(ka) ? log(k) + log(a_eq) : log(ka)
    y_ratio = (2 / π) * (log_ka - log(2.0)) * j_ratio -
              y_series / (2π)
    normalized_real = -(π / 2) * y_ratio
    normalized_imag = -(π / 2) * j_ratio
    return ComplexF64(normalized_real, normalized_imag)
end

function _small_self_cell_integral_2d(k::Float64, a_eq::Float64, ka::Float64)
    normalized = _small_self_cell_normalized_2d(k, a_eq, ka)
    value = ComplexF64(
        _scale_by_positive_square_2d(real(normalized), a_eq),
        _scale_by_positive_square_2d(imag(normalized), a_eq),
    )
    isfinite(value) ||
        throw(OverflowError(
            "self-cell integral is outside the representable ComplexF64 range."))
    return value
end

@noinline function _self_cell_integral_big_2d(
        k::Float64, ka::Float64, H1::ComplexF64)
    return setprecision(BigFloat, _SELF_CELL_FALLBACK_PRECISION_2D) do
        k_big = BigFloat(k)
        ka_big = BigFloat(ka)
        pi_big = BigFloat(π)
        imaginary_unit = Complex{BigFloat}(zero(BigFloat), one(BigFloat))
        value = (-imaginary_unit * pi_big / (2 * k_big^2)) *
                (ka_big * Complex{BigFloat}(H1) -
                 2 * imaginary_unit / pi_big)
        converted = ComplexF64(value)
        isfinite(converted) ||
            throw(OverflowError(
                "self-cell integral is outside the representable ComplexF64 range."))
        return converted
    end
end

@noinline function _self_cell_integral_large_exact_2d(
        k::Float64, a_eq::Float64, scaled::Bool=false)
    precision = _greens_phase_precision_2d(
        k, Vec2(a_eq, 0.0), Vec2(0.0, 0.0))
    return setprecision(BigFloat, precision) do
        k_big = BigFloat(k)
        argument = k_big * BigFloat(a_eq)
        term = one(Complex{BigFloat})
        series = term
        order_parameter = BigFloat(4)
        for order in 1:24
            odd = BigFloat(2order - 1)
            term *= Complex{BigFloat}(0, -1) *
                    (order_parameter - odd^2) /
                    (BigFloat(order) * 8 * argument)
            series += term
            abs(term) <= eps(Float64) * abs(series) && break
        end
        hankel = sqrt(2 / (BigFloat(pi) * argument)) *
                 exp(Complex{BigFloat}(
                     0, -(argument - 3BigFloat(pi) / 4))) * series
        value = (-Complex{BigFloat}(0, 1) * BigFloat(pi) / 2) *
                (argument * hankel -
                 2Complex{BigFloat}(0, 1) / BigFloat(pi))
        scaled || (value /= k_big^2)
        converted = ComplexF64(value)
        isfinite(converted) ||
            throw(OverflowError(
                "self-cell integral is outside the representable ComplexF64 range."))
        return converted
    end
end

"""
    greens_2d(r, rp, k)

2D scalar free-space Green's function:
  G(r,r') = (-i/4) H₀⁽²⁾(k|r-r'|)

Uses exp(+iωt) convention with outgoing H₀⁽²⁾.
"""
function greens_2d(r::Vec2, rp::Vec2, k::Real)
    k = _float64(k)
    _validate_finite_vec2_2d(r, "greens_2d observation point")
    _validate_finite_vec2_2d(rp, "greens_2d source point")
    _validate_positive_finite_2d(k, "greens_2d wavenumber")
    return _greens_2d_unchecked(r, rp, k)
end

@inline function _greens_2d_unchecked(r::Vec2, rp::Vec2, k::Float64)
    R_vec = r - rp
    R = hypot(R_vec[1], R_vec[2])
    isfinite(R) || return _greens_2d_exact(r, rp, k)
    if iszero(R)
        return zero(ComplexF64)
    end
    kR = k * R
    if kR > _GREENS_EXACT_PHASE_THRESHOLD_2D
        # The two-value phase needs squares and error terms inside the Float64
        # range and enough digits left after the whole periods.
        return kR < 0x1p40 && 1e-140 < R < 1e140 ?
            _large_greens_2d(r, rp, k, R) : _greens_2d_exact(r, rp, k)
    end
    if kR <= _GREENS_SERIES_CUTOFF_2D
        return _small_greens_2d(k, R, kR)
    end
    value = (-im / 4) * besselh(0, 2, kR)
    isfinite(value) ||
        error("greens_2d produced a non-finite Green's function value.")
    return value
end

"""
    self_cell_integral_2d(k, a_eq)

Analytical integral of G₂D over a circular cell of radius `a_eq`:

  ∫_{|r'|≤a_eq} G₂D(0, r') dA' = (-iπ/(2k²)) [k a_eq H₁⁽²⁾(k a_eq) - 2i/π]

Derived from: d/du[u H₁⁽²⁾(u)] = u H₀⁽²⁾(u).
"""
function self_cell_integral_2d(k::Real, a_eq::Real)
    k, a_eq = map(_float64, (k, a_eq))
    _validate_positive_finite_2d(k, "self-cell wavenumber")
    _validate_positive_finite_2d(a_eq, "self-cell equivalent radius")
    ka = k * a_eq
    (!isfinite(ka) || ka > _GREENS_EXACT_PHASE_THRESHOLD_2D) &&
        return _self_cell_integral_large_exact_2d(k, a_eq)
    if ka <= _SELF_CELL_SERIES_CUTOFF_2D
        return _small_self_cell_integral_2d(k, a_eq, ka)
    end
    H1 = besselh(1, 2, ka)
    isfinite(H1) ||
        error("self_cell_integral_2d produced a non-finite Hankel value.")
    k_squared = k^2
    if isfinite(k_squared) && !iszero(k_squared)
        value = (-im * π / (2 * k_squared)) * (ka * H1 - 2im / π)
        if isfinite(value) &&
           max(abs(real(value)), abs(imag(value))) >= floatmin(Float64)
            return value
        end
    end
    return _self_cell_integral_big_2d(k, ka, H1)
end

# Integral of log(r) over the rectangle between the origin and (x, y)
@inline function _log_rectangle_integral_2d(x::Float64, y::Float64)
    return x * y * (log(hypot(x, y)) - 1.5) +
           (x^2 * atan(y / x) + y^2 * atan(x / y)) / 2
end

# The disk of equal area and the midpoint rule suit square cells.  In a long
# cell they misjudge -log(r)/(2π), the singular part of G, in the cell itself
# and in its neighbours.  This is the difference to the mean value over the
# rectangle n, seen from the centre of cell m.  Square cells do without it.
function _cell_shape_correction_2d(mesh::Mesh2D, k::Float64, m::Int, n::Int)
    side = max(mesh.dx, mesh.dy)
    width, height = mesh.dx / side, mesh.dy / side
    area = width * height
    # A cell longer than a third of a wavelength does not resolve the field.
    floatmin(Float64) <= area < 0.999 && k * side <= 2.0 || return 0.0
    row_m, column_m = divrem(m - 1, mesh.nx)
    row_n, column_n = divrem(n - 1, mesh.nx)
    x, y = abs(column_m - column_n) * width, abs(row_m - row_n) * height
    distance = hypot(x, y)
    distance < 3.0 || return 0.0
    # The mean of log(r) over the disk of radius a is log(a) - 1/2.
    uncorrected = m == n ? (log(area / π) - 1) / 2 : log(distance)
    left, right = x - width / 2, x + width / 2
    lower, upper = y - height / 2, y + height / 2
    mean = (_log_rectangle_integral_2d(right, upper) -
            _log_rectangle_integral_2d(left, upper) -
            _log_rectangle_integral_2d(right, lower) +
            _log_rectangle_integral_2d(left, lower)) / area
    return (uncorrected - mean) / (2π)
end

# Mean value of G over cell n, seen from the centre of another cell m
@inline function _cell_mean_2d(mesh::Mesh2D, k::Float64, m::Int, n::Int)
    return _greens_2d_unchecked(mesh.centers[m], mesh.centers[n], k) +
           _cell_shape_correction_2d(mesh, k, m, n)
end

"""
    assemble_D_matrix(mesh::Mesh2D, k;
                      max_output_bytes=Sys.free_memory())

Assemble the Green's function integral matrix D where:
  D[m,n] = ∫_{cell_n} G₂D(r_m, r') dA'

For m ≠ n: midpoint approximation D[m,n] ≈ G₂D(r_m, r_n) × A_n
For m = n: analytical self-cell integral with equivalent circular cell.
Cells that are not square: the singular part of G₂D is integrated over the true
rectangle, in the cell itself and up to three times its longer side away.
"""
function assemble_D_matrix(
        mesh::Mesh2D, k::Float64;
        max_output_bytes::Integer=_default_max_dense_payload_bytes())
    _validate_mesh_2d(mesh)
    _validate_positive_finite_2d(k, "assemble_D_matrix wavenumber")
    payload_bytes = _checked_array_payload_bytes(
        ComplexF64, mesh.ncells, mesh.ncells;
        label="assemble_D_matrix output")
    _enforce_payload_limit(
        payload_bytes, max_output_bytes,
        "assemble_D_matrix output", "max_output_bytes")
    return _assemble_D_matrix_unchecked(mesh, k)
end

function _assemble_D_matrix_unchecked(mesh::Mesh2D, k::Float64)
    N, nx = mesh.ncells, mesh.nx
    A = mesh.cell_area
    a_eq = _equivalent_radius_unchecked(mesh)

    D = Matrix{ComplexF64}(undef, N, N)

    # Pairs of cells with the same offset have the same entry.  The first
    # column holds each of these values once.
    D[1, 1] = self_cell_integral_2d(k, a_eq) +
              _cell_shape_correction_2d(mesh, k, 1, 1) * A
    @inbounds for m in 2:N
        D[m, 1] = _cell_mean_2d(mesh, k, m, 1) * A
    end
    all(isfinite, view(D, :, 1)) ||
        error("assemble_D_matrix produced non-finite matrix entries.")
    @inbounds for n in 2:N
        source_row, source_column = divrem(n - 1, nx)
        m = 0
        for row in 0:(mesh.ny - 1)
            first_entry = abs(row - source_row) * nx + 1
            for column in 0:(nx - 1)
                m += 1
                D[m, n] = D[first_entry + abs(column - source_column), 1]
            end
        end
    end
    return D
end
