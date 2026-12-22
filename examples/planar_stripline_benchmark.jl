# Shielded stripline benchmark (standard problem of J. C. Rautio, "An ultra-high
# precision benchmark for validation of planar electromagnetic analyses," IEEE
# Trans. MTT-42(11), 1994):
# lossless air-filled stripline, ground-plane spacing h = 1 mm,
# strip width w = 1.4423896 mm -> characteristic impedance exactly 50 Ohm.
# Line length = quarter wavelength at 15 GHz (4.99654097 mm), so the line
# alone has |S11| = 0 and |S21| = 1 with -90 deg phase.
#
# Each gap port adds a shunt capacitance at the box wall. A second line of half
# the length separates this discontinuity from the line (double delay). The
# remaining error comes from the cells; the published error model predicts a
# few-percent impedance error for 6 cells across the strip.

using DiffMoM, Printf

const W_LINE = 1.4423896e-3   # 50-Ohm strip width for h=1mm, epsr=1
const H_GND = 1.0e-3          # ground-plane spacing
const L_LINE = 4.99654097e-3  # quarter wavelength at 15 GHz
const BW = 10.0e-3            # box width across the strip
const FREQ = 15e9

# Response of a line that crosses a box of length `len` with `nx` cells.
function solve_line(len, nx; ny = 42)
    stack = PlanarStackup(
        [PlanarLayer(1.0, 1.0, H_GND / 2), PlanarLayer(1.0, 1.0, H_GND / 2)],
        TERM_GND, TERM_GND, len, BW)
    grid = CellGrid(len, BW, nx, ny)
    s = sheet_level(1, nx, ny)
    rasterize_rect!(s, grid, 0.0, len, BW / 2 - W_LINE / 2, BW / 2 + W_LINE / 2)
    prow = findall(j -> any(s.mask[:, j]), 1:ny)
    s.connect_west[prow] .= true
    s.connect_east[prow] .= true
    ports = [PlanarPort(1, :west, prow[1]:prow[end], 50.0),
             PlanarPort(1, :east, prow[1]:prow[end], 50.0)]
    prob = build_planar_problem(stack, grid, [s], ports)
    println("basis functions: ", planar_basis_count(prob.basis))
    return solve_planar(prob, FREQ; mx = 4nx, my = 4ny)
end

half = solve_line(L_LINE / 2, 16)
full = solve_line(L_LINE, 32)

print_response(name, S) = @printf(
    "%s: S11 = %.4f  (%.1f deg), S21 = %.4f  (%.1f deg)\n", name,
    abs(S[1, 1]), rad2deg(angle(S[1, 1])), abs(S[2, 1]), rad2deg(angle(S[2, 1])))

cal = deembed_double_delay_calibrate(half.y, full.y; len = L_LINE / 2)
line = deembed_double_delay_apply(full.y, cal; line = false)
print_response("line with its ports ", full.s)
print_response("line without ports  ", planar_y_to_s(line, [50.0, 50.0]))
@printf("port capacitance = %.2f fF (deviation from a pure shunt %.1e)\n",
        1e15 * imag(cal.yd) / (2pi * FREQ), cal.residual)

# The calibrated half line gives the line constants.
check = planar_stripline_benchmark(
    deembed_double_delay_apply(half.y, cal; line = false), L_LINE / 2, FREQ;
    target_error = 0.05)
@printf("characteristic impedance = %.2f Ohm (exact 50)\n",
        real(check.characteristic_impedance_ohm))
@printf("electrical length        = %.2f deg (exact 90)\n",
        rad2deg(2 * imag(cal.gamma_l)))
@printf("error of impedance and velocity together = %.2f%%\n",
        100 * check.absolute_error)
check.passed || error("the stripline misses its error target of 5%")
