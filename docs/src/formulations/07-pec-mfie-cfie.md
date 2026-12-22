# PEC MFIE and CFIE (Closed Surfaces)

## Purpose

The electric-field integral equation (EFIE) applies to open and closed
perfectly conducting surfaces, but on a closed body it has two weaknesses:
its matrix becomes ill-conditioned as the mesh is refined, and it has no
unique solution at the resonant frequencies of the interior cavity. The
magnetic-field integral equation (MFIE) is a second-kind equation with a
well-conditioned matrix, but it fails at the same interior resonances and
applies only to closed surfaces. The combined-field integral equation (CFIE)
mixes the two and is free of interior resonances. `DiffMoM.jl` provides all
three for closed PEC surfaces with the same RWG basis, Galerkin testing, and
far-/near-field postprocessing.

| Formulation | Surfaces | Kind | Interior resonances |
|:------------|:---------|:-----|:--------------------|
| `:efie`     | open and closed | first | yes (closed bodies) |
| `:mfie`     | closed | second | yes |
| `:cfie`     | closed | second | no (`0 < α < 1`) |

---

## 1. Conventions

- Time convention $e^{+i\omega t}$ and $G(\mathbf r,\mathbf r') = e^{-ikR}/(4\pi R)$, $R = |\mathbf r - \mathbf r'|$.
- RWG basis functions $\mathbf f_n$ (Rao, Wilton & Glisson 1982) on a closed, orientable triangle mesh; the coefficients $I_n$ are the same current coefficients for all formulations.
- $\hat{\mathbf n}$ is the unit normal pointing out of the conductor into the field region. Each connected component of the mesh is treated as the boundary of a solid conductor, and its outward direction is taken from the sign of its enclosed volume, so the input triangle winding may point either way. Nested surfaces (cavities inside a conductor) are not supported.

Every PEC system in the package is written as $\mathbf Z \mathbf I = \mathbf v$ with $\mathbf Z$ the *tested scattered-field operator* and $\mathbf v$ *minus the tested incident field*:

```math
\begin{aligned}
\text{EFIE:}\quad & Z^E_{mn} = \langle \mathbf f_m, \mathbf E^s[\mathbf f_n]\rangle, &
v^E_m &= -\langle \mathbf f_m, \mathbf E^{\mathrm{inc}}\rangle, \\
\text{MFIE:}\quad & Z^M_{mn} = \langle \mathbf f_m, \hat{\mathbf n}\times\mathbf H^s_-[\mathbf f_n]\rangle
  = -\tfrac12\langle \mathbf f_m, \mathbf f_n\rangle + \langle \mathbf f_m, \hat{\mathbf n}\times\mathcal K[\mathbf f_n]\rangle, &
v^M_m &= -\langle \mathbf f_m, \hat{\mathbf n}\times\mathbf H^{\mathrm{inc}}\rangle, \\
\text{CFIE:}\quad & \mathbf Z^C = \alpha\,\mathbf Z^E + (1-\alpha)\,\eta\,\mathbf Z^M, &
\mathbf v^C &= \alpha\,\mathbf v^E + (1-\alpha)\,\eta\,\mathbf v^M,
\end{aligned}
```

with $\mathcal K[\mathbf J](\mathbf r) = \mathrm{PV}\!\int_S \nabla G(\mathbf r,\mathbf r')\times\mathbf J(\mathbf r')\,dS'$ and $\mathbf H^s_-$ the scattered magnetic field on the conductor side of $S$. The jump relation $\hat{\mathbf n}\times(\mathbf H^s_+ - \mathbf H^s_-) = \mathbf J$ gives $\hat{\mathbf n}\times\mathbf H^s_- = -\mathbf J/2 + \hat{\mathbf n}\times\mathcal K[\mathbf J]$, so $\mathbf Z^M\mathbf I = \mathbf v^M$ is $-1$ times the textbook MFIE

```math
\tfrac12\mathbf J - \hat{\mathbf n}\times\mathcal K[\mathbf J] = \hat{\mathbf n}\times\mathbf H^{\mathrm{inc}} .
```

Both $\mathbf Z^E\mathbf I = \mathbf v^E$ and $\mathbf Z^M\mathbf I = \mathbf v^M$ state that the total field vanishes inside the conductor (extinction), so their combination is consistent: $\alpha = 1$ returns the EFIE, $\alpha = 0$ returns $\eta$ times the MFIE, and $\eta$ makes the two rows dimensionally equal. For $0<\alpha<1$ a nonzero homogeneous CFIE solution would radiate an interior field with $\mathbf E_{\tan} + \frac{1-\alpha}{\alpha}\eta\,\hat{\mathbf n}\times\mathbf H = 0$ on $S$. That boundary absorbs power, so the source-free interior field and then the current vanish at every real frequency: the CFIE has no interior resonance (Mautz & Harrington 1978). The default $\alpha = 0.5$ weights the two $\eta$-scaled equations equally; `cfie_alpha` sets any value in $[0, 1]$. The accuracy of the CFIE depends on $\alpha$ (Gürel & Ergül 2009 compare $\alpha = 0.2$, $0.5$, and $0.8$), so studies that need the last digits should report the value used.

---

## 2. Discretization of the Magnetic-Field Term

The Gram term $\langle\mathbf f_m,\mathbf f_n\rangle$ is integrated exactly by the three-point degree-two rule. The magnetic-field term is evaluated triangle pair by triangle pair, $(t_m, t_n)$:

1. **Same triangle or same flat face.** $\mathbf f_m\cdot[\hat{\mathbf n}\times(\nabla G\times\mathbf f_n)] = 0$ identically, because $\nabla G \parallel \mathbf r-\mathbf r'$ and $\mathbf f_n$ both lie in the common plane. No integral remains.
2. **Triangles sharing a vertex or an edge.** Since $\nabla G \parallel \mathbf r-\mathbf r'$, the three functions $\mathbf f_n = s_n(\mathbf r' - \mathbf p_n)$ on $t_n$ need only one vector at each test point,
   ```math
   \int_{t_n}\nabla_{\mathbf r}G\times(\mathbf r'-\mathbf p_n)\,dS' = \mathbf A(\mathbf r)\times(\mathbf r-\mathbf p_n),
   \qquad \mathbf A(\mathbf r) = \int_{t_n}\nabla_{\mathbf r}G\,dS' .
   ```
   The parts $\frac{1}{4\pi R}$ and $-\frac{k^2R}{8\pi}$ of $G$ are not smooth at $R=0$. Their share of $\mathbf A$ is known in closed form (Graglia 1993, Wilton et al. 1984). With the projection $\boldsymbol\xi$ of $\mathbf r$ onto the plane of $t_n$ it is
   ```math
   \frac{1}{4\pi}\Big[\nabla S - \frac{k^2}{2}\big(S\,(\mathbf r-\boldsymbol\xi) - \mathbf M\big)\Big],
   \qquad S(\mathbf r) = \int_{t_n}\frac{dS'}{R}, \qquad
   \mathbf M(\mathbf r) = \int_{t_n}\frac{\mathbf r'-\boldsymbol\xi}{R}\,dS' .
   ```
   The rest of $G$ is smooth enough for the `near_quad_order` rule on both triangles. After the exact inner integration the outer integrand on $t_m$ is still logarithmically singular on the shared edge or vertex, so an ungraded outer rule converges only at first order. The outer integral therefore uses a tensor Gauss-Legendre rule with `singular_quad_points` points per direction, graded toward the shared edge or vertex by $y = u^3$, which turns $\log y\,dy$ into $9\,u^2\log u\,du$. When the projected panel interiors overlap at a fold, the polygon rule below also resolves the limiting jump across the source edges. The same rule is used if an angle below about 17° separates two triangles at their only common vertex, as on a thin plate whose walls are one cell high. A long flat wall triangle stays close to a face triangle along a whole edge.
3. **Close disjoint triangles.** A pair with no common vertex uses the same inner extraction when its bounding spheres intersect. Each sphere is centered at the triangle centroid and reaches the farthest vertex. The three source edge lines extend along the source normal to form planes that cut the test triangle into convex polygons. The outer rule divides each polygon into triangles about its vertex mean and grades the quadrature toward its edges. This resolves the magnetic half-jump over the overlapping footprint as a parallel gap closes.
4. **Large triangles and decaying waves.** The rest of $G$ in items 2 and 3 is smooth only if $|k|\sqrt A \le 1.5$ for the area $A$ of both triangles, that is for edges up to about a third of the wavelength or 1.6 skin depths. Above this limit the source integral covers the whole wave,
   ```math
   \int_{t_n}\nabla_{\mathbf r}\frac{e^{-ikR}}{R}\,dS' = -\oint\hat{\mathbf u}\,\frac{e^{-ikR}}{R}\,dl
   -\operatorname{sgn}(h)\,\hat{\boldsymbol\nu}\oint\Big[e^{-ik|h|}-\frac{|h|}{R}\,e^{-ikR}\Big]d\varphi ,
   ```
   with the outward normal $\hat{\mathbf u}$ of the edges in the plane of $t_n$, the height $h$ of $\mathbf r$ above this plane along its normal $\hat{\boldsymbol\nu}$, and the polar angle $\varphi$ about the projection of $\mathbf r$. At the distance $s = R_0\sinh u$ along an edge both integrands are smooth in $u$ however fast the wave decays. The graded outer rule covers the layer of eight skin depths next to the shared edge or vertex.
5. **Separated bounding spheres.** Disjoint triangles with separated spheres use product Gauss quadrature with `quad_order` points per triangle.

Each touching-pair block is checked in the test suite against an independent reference that integrates the full kernel with polar coordinates about the closest source point (sinh-mapped radius) and a geometrically graded outer rule.

The MFIE right-hand side needs $\mathbf H^{\mathrm{inc}}$, provided by [`incident_magnetic_field`](@ref) as the Maxwell partner ($\nabla\times\mathbf E = -i\omega\mu_0\mathbf H$) of the electric fields used by the EFIE: $\mathbf H = \hat{\mathbf k}\times\mathbf E/\eta$ for a plane wave, $\mathbf H = i\omega\nabla G\times\mathbf p$ for an electric dipole, $\mathbf H = \nabla\times\nabla\times(G\mathbf m)$ for a magnetic dipole, and the equivalent magnetic dipole for a small loop. Delta-gap, port, monopole, pattern-feed, and imported excitations define only an electric field and are rejected for the MFIE and CFIE.

---

## 3. Usage

```julia
using DiffMoM
mesh = read_obj_mesh("closed_body.obj")      # any closed surface
rwg  = build_rwg(mesh)
freq = 1.0e9
k    = 2π * freq / 299792458.0
pw   = make_plane_wave(Vec3(0, 0, -k), 1.0, Vec3(1, 0, 0))

Z = assemble_Z_pec(mesh, rwg, k; formulation=:cfie, cfie_alpha=0.5)
v = assemble_excitation(mesh, rwg, pw; formulation=:cfie, cfie_alpha=0.5)
I = Z \ v                                      # RWG current coefficients

# The same system through the workflow (dense, ACA, or MLFMA by size):
res = solve_scattering(mesh, freq, pw; formulation=:cfie)
res.I_coeffs ≈ I
```

[`assemble_Z_mfie`](@ref) and [`assemble_Z_cfie`](@ref) assemble the individual matrices. `build_aca_operator`, `build_mlfma_operator`, and `solve_scattering` accept `formulation`, `cfie_alpha`, `near_quad_order`, and `singular_quad_points`. The ACA operator compresses the chosen kernel directly. The MLFMA reuses the EFIE octree, translations, and radiation patterns: the far part of the magnetic-field term is $(-k^2/16\pi^2)\sum_q w_q T_q\,\overline{\mathbf Q_m}\cdot\mathbf S_n$ with $\mathbf Q_m(\hat{\mathbf k}) = \big[\int(\mathbf f_m\times\hat{\mathbf n})e^{ik\hat{\mathbf k}\cdot(\mathbf r-\mathbf r_c)}dS\big]\times\hat{\mathbf k}$, so only the leaf receive patterns and the near-field entries change. Far-field, near-field, and RCS postprocessing use the coefficients unchanged.

---

## 4. Accuracy and Limitations

- RWG-tested MFIE and CFIE solutions are generally less accurate than EFIE solutions on the same mesh; Ergül & Gürel attribute this mainly to the discretization of the identity operator (Ergül & Gürel 2009; Gürel & Ergül 2009). In the sphere benchmark below, the MFIE matches the EFIE at $ka = 1$ and has about 1.7 times its error at $ka = 3$. Accurate integration of the touching-pair terms matters: with an ungraded 7-point outer rule the MFIE error at $ka = 1$ on 480 and 1920 unknowns is $3.2\times10^{-2}$ and $1.1\times10^{-2}$ instead of $2.3\times10^{-2}$ and $5.6\times10^{-3}$.
- Only closed surfaces are accepted. Open surfaces, junctions, and impedance (IBC) loading are not part of the MFIE/CFIE path; use the EFIE for those, with `allow_junctions=true` where three or more surfaces meet at an edge. With `assemble_full_Z` it models thin resistive or reactive sheets, which transmit part of the wave. Opaque bodies with a surface impedance are not supported.

---

## 5. Validation

The tables use a unit PEC sphere meshed by subdivided icosahedra (480, 1920,
and 7680 RWG unknowns for 2, 3, and 4 subdivisions), plane-wave incidence
along $+\hat{\mathbf z}$, and the worst of the $\hat{\mathbf x}$ and
$\hat{\mathbf y}$ polarizations. The error is the relative $L^2$ norm of the
complex far field $\mathbf E^\infty$ over an $18\times36$ direction grid
against the exact Mie series. A row is reproduced by
`julia --project=. examples/24_pec_sphere_efie_mfie_cfie.jl <subdivisions> <ka>`.

| $ka$ | $N$ | EFIE | MFIE | CFIE |
|:-----|----:|-----:|-----:|-----:|
| 1   | 480  | 2.21e-2 | 2.25e-2 | 2.23e-2 |
| 1   | 1920 | 5.51e-3 | 5.65e-3 | 5.55e-3 |
| 1   | 7680 | 1.36e-3 | 1.41e-3 | 1.38e-3 |
| 3   | 480  | 3.82e-2 | 6.43e-2 | 4.74e-2 |
| 3   | 1920 | 9.39e-3 | 1.62e-2 | 1.18e-2 |
| 3   | 7680 | 2.30e-3 | 4.05e-3 | 2.91e-3 |
| 5.4 | 480  | 5.34e-2 | 1.28e-1 | 7.78e-2 |
| 5.4 | 1920 | 1.26e-2 | 3.23e-2 | 1.88e-2 |
| 5.4 | 7680 | 3.03e-3 | 8.07e-3 | 4.60e-3 |
| 5   | 480  | 4.85e-2 | 3.48e-1 | 6.99e-2 |
| 5   | 1920 | 1.15e-2 | 4.01e-1 | 1.69e-2 |
| 5   | 7680 | 2.79e-3 | 5.83e-2 | 4.12e-3 |

Halving the mesh size reduces the errors by factors of 4.02 to 4.25 (EFIE),
4.01 to 4.14 (CFIE) and, without the $ka = 5$ rows, 3.96 to 4.01 (MFIE). All
three converge with second order. At $ka = 1$ the faceted shape of the sphere
causes most of the error, so the three formulations agree. The $ka = 5$ rows lie
$0.5\%$ above the TM-type cavity resonance
$[x j_3(x)]'_{x = ka} = 0$ ($ka = 4.9734$): there the MFIE errors are
$3.5\times10^{-1}$, $4.0\times10^{-1}$, and $5.8\times10^{-2}$, while the CFIE
converges like the EFIE.

At the first interior resonances (zeros of $[x j_1(x)]'$ at $ka = 2.7437$ and
of $j_1$ at $ka = 4.4934$; Gallagher & Gallagher 1985), the faceted
480-unknown sphere resonates about $1\%$ higher. At the located discrete
resonances, compared with $ka = 0.98\,ka_0$:

| Resonance | EFIE cond (error) | MFIE cond (error) | CFIE cond (error) |
|:----------|:------------------|:------------------|:------------------|
| TM-type, $0.98\,ka_0$ | 26.9 (3.3e-2) | 13.7 (5.9e-2) | 3.40 (3.9e-2) |
| TM-type, at EFIE / MFIE resonance | 3.0e5 (3.5e-2) | 4.9e2 (5.7e-1) | 3.32 (4.2e-2) |
| TE-type, $0.98\,ka_0$ | 9.7 (4.6e-2) | 7.6 (9.6e-2) | 3.01 (6.4e-2) |
| TE-type, at EFIE / MFIE resonance | 1.0e4 (4.6e-2) | 4.6e4 (3.1) | 3.08 (6.6e-2) |

The EFIE's far field stays accurate at the resonance, although its current does
not. The resonant current is a solution for the closed cavity and does not
radiate: here its far field is below $0.1\%$ of that of an ordinary current of
the same norm. The EFIE current itself differs from the CFIE current by 7.7
(TM-type) and 0.7 (TE-type) times the norm of the latter, compared with 0.03 and
0.06 at $0.98\,ka_0$. Use the CFIE when currents or near fields matter, or when
an iterative solver is used. The MFIE's far field fails as well.

On 1920 unknowns the same behavior appears within $0.3\%$ of the exact
zeros. Across the TM-type resonance the MFIE error rises to $3.8\times10^{-1}$,
the EFIE error stays at $8.6\times10^{-3}$, and the CFIE keeps a condition number
of 7.1–7.2 and an error of $0.98$–$1.03\times10^{-2}$.

---

## References

- S. M. Rao, D. R. Wilton, and A. W. Glisson, "Electromagnetic scattering by surfaces of arbitrary shape," *IEEE Trans. Antennas Propag.*, vol. AP-30, no. 3, pp. 409–418, 1982, doi:10.1109/TAP.1982.1142818.
- J. R. Mautz and R. F. Harrington, "H-field, E-field, and combined-field solutions for conducting bodies of revolution," *AEÜ*, vol. 32, no. 4, pp. 157–164, 1978 (also Syracuse Univ. Interim Tech. Rep. No. 1, 1977, doi:10.21236/ADA040379).
- R. D. Graglia, "On the numerical integration of the linear shape functions times the 3-D Green's function or its gradient on a plane triangle," *IEEE Trans. Antennas Propag.*, vol. 41, no. 10, pp. 1448–1455, 1993, doi:10.1109/8.247786.
- D. R. Wilton, S. M. Rao, A. W. Glisson, D. H. Schaubert, O. M. Al-Bundak, and C. M. Butler, "Potential integrals for uniform and linear source distributions on polygonal and polyhedral domains," *IEEE Trans. Antennas Propag.*, vol. AP-32, no. 3, pp. 276–281, 1984, doi:10.1109/TAP.1984.1143304.
- P. Ylä-Oijala and M. Taskinen, "Calculation of CFIE impedance matrix elements with RWG and n×RWG functions," *IEEE Trans. Antennas Propag.*, vol. 51, no. 8, pp. 1837–1846, 2003, doi:10.1109/TAP.2003.814745.
- A. F. Peterson, S. L. Ray, and R. Mittra, *Computational Methods for Electromagnetics*, IEEE Press / Oxford University Press, 1998 (Chs. 6 and 10).
- W. C. Gibson, *The Method of Moments in Electromagnetics*, Chapman & Hall/CRC, 2008 (Ch. 7, §7.4 MFIE for three-dimensional conducting surfaces); 3rd ed., CRC Press, 2022.
- Ö. Ergül and L. Gürel, "Discretization error due to the identity operator in surface integral equations," *Comput. Phys. Commun.*, vol. 180, no. 10, pp. 1746–1752, 2009, doi:10.1016/j.cpc.2009.04.020.
- L. Gürel and Ö. Ergül, "Contamination of the accuracy of the combined-field integral equation with the discretization error of the magnetic-field integral equation," *IEEE Trans. Antennas Propag.*, vol. 57, no. 9, pp. 2650–2657, 2009, doi:10.1109/TAP.2009.2024529.
- S. Gallagher and W. J. Gallagher, "The spherical resonator," *IEEE Trans. Nucl. Sci.*, vol. NS-32, no. 5, pp. 2980–2982, 1985, doi:10.1109/TNS.1985.4334247 (cavity resonances $j_n(ka) = 0$ and $[x j_n(x)]'_{x=ka} = 0$).
- W. C. Chew, J.-M. Jin, E. Michielssen, and J. Song (eds.), *Fast and Efficient Algorithms in Computational Electromagnetics*, Artech House, 2001.
