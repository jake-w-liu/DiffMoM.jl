# Dielectric Surface Integral Equations (PMCHWT / Müller)

## Purpose

A perfect electric conductor scatters with a single equivalent electric current and one boundary integral equation. A *penetrable* dielectric body does not: the field exists on both sides of the boundary, so the scattering problem is governed by *two* equivalent currents (electric and magnetic) coupled across the surface. This chapter covers the closed-surface dielectric surface integral equation (SIE) solver in `DiffMoM.jl`, which discretizes a homogeneous isotropic body with stacked RWG electric and magnetic currents `[J; M]` and solves the resulting $2N \times 2N$ block system.

Two formulations of the same boundary-value problem are implemented.
**PMCHWT** (Poggio-Miller-Chang-Harrington-Wu-Tsai) is a first-kind system
whose blocks add the operators of the two regions. **Müller** is a second-kind
system. It takes weighted differences of the two regions, in which the strongest
singularities cancel, and an identity (Gram) term remains. PMCHWT is more accurate
on the same mesh. Müller needs far fewer GMRES iterations, and their number hardly
grows on a finer mesh. This chapter derives both, explains the principal-value
magnetic-field operator and its identity residue, and walks through a solve on a
closed mesh.

---

## Learning Goals

After this chapter, you should be able to:

1. State the surface-equivalence model that turns a penetrable dielectric into two equivalent currents `[J; M]` on the boundary.
2. Write the $2N \times 2N$ block system $A = \begin{bmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{bmatrix}$ and identify each block as a row-weighted EFIE $T$ operator or a magnetic-field $K$ operator.
3. Derive the medium wave constants $k = k_0\sqrt{\varepsilon_r \mu_r}$ and $\eta = \eta_0\sqrt{\mu_r/\varepsilon_r}$ and explain the $1/\eta$ scaling on the magnetic row.
4. Explain the principal-value magnetic-field operator $K$ and the $\hat{\mathbf{n}}\times$ Gram identity residue it omits.
5. Distinguish PMCHWT (unit row weights, Gram term cancels) from Müller ($\varepsilon$- and $\mu$-weighted differences, rotated test functions, active Gram term), and choose between them.
6. Use `solve_dielectric_sie_3d`, `assemble_pmchwt_3d`, and `assemble_muller_3d`, and choose the dense direct or matrix-free GMRES path.
7. Recognize the closed-surface, non-periodic mesh requirements and the singular cases that the code rejects.

---

## 1. From a Penetrable Body to Two Surface Currents

### 1.1 The Surface-Equivalence Principle

Consider a homogeneous isotropic dielectric body occupying an interior region (constants $\varepsilon_r^{\text{int}}, \mu_r^{\text{int}}$) embedded in an exterior background (typically vacuum, $\varepsilon_r^{\text{ext}} = \mu_r^{\text{ext}} = 1$). The incident plane wave excites fields on *both* sides of the closed boundary $\Gamma$.

The surface-equivalence theorem replaces the volumetric material contrast by a pair of equivalent currents living on $\Gamma$:

```math
\mathbf{J} = \hat{\mathbf{n}} \times \mathbf{H}, \qquad
\mathbf{M} = -\hat{\mathbf{n}} \times \mathbf{E},
```

an electric surface current $\mathbf{J}$ and a magnetic surface current $\mathbf{M}$. Each region's fields can then be reconstructed from $\mathbf{J}$ and $\mathbf{M}$ through that region's homogeneous Green function. Enforcing continuity of the tangential fields across $\Gamma$ — separately on the exterior side and the interior side — produces *two* coupled boundary integral equations in the *two* unknown currents. Both currents are expanded in the same RWG basis $\{\mathbf{f}_n\}_{n=1}^{N}$, so each carries $N$ = `rwg.nedges` coefficients.

### 1.2 The Stacked Block System

Stacking the electric-current coefficients on top of the magnetic-current coefficients, $\mathbf{x} = [\mathbf{J};\, \mathbf{M}]$, the discretized system is a $2N \times 2N$ block matrix:

```math
\begin{bmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{bmatrix}
\begin{bmatrix} \mathbf{J} \\ \mathbf{M} \end{bmatrix}
=
\begin{bmatrix} \mathbf{v}_E \\ \mathbf{v}_H \end{bmatrix}.
```

The two block rows are the *electric-field row* (E-row, top) and the *magnetic-field row* (H-row, bottom):

- $A_{11}, A_{22}$ — the **diagonal** $T$ blocks, built from the singularity-treated EFIE operator, acting on the like-kind current of each row.
- $A_{12}, A_{21}$ — the **off-diagonal** $K$ blocks, built from the magnetic-field operator, coupling each row to the opposite current.

The right-hand side $[\mathbf{v}_E;\, \mathbf{v}_H]$ tests the incident electric and magnetic fields, which live only in the exterior region. The rest of this chapter derives the entries of these four blocks.

---

## 2. Medium Constants and Time Convention

`DiffMoM.jl` uses the $e^{+i\omega t}$ time convention. With this choice the free-space scalar Green function and the incident plane wave are

```math
G(\mathbf{r}, \mathbf{r}') = \frac{e^{-ikR}}{4\pi R}, \quad R = |\mathbf{r} - \mathbf{r}'|, \qquad
\mathbf{E}^{\text{inc}}(\mathbf{r}) = \hat{\mathbf{p}}\, E_0\, e^{-i\mathbf{k}\cdot\mathbf{r}}.
```

(The convention is declared in `src/basis/Greens.jl` and the plane wave in `src/assembly/Excitation.jl`.) Each homogeneous region carries its own wave constants. For a region with relative parameters $\varepsilon_r, \mu_r$, the medium wavenumber and intrinsic impedance are

```math
k = k_0 \sqrt{\varepsilon_r \mu_r}, \qquad
\eta = \eta_0 \sqrt{\frac{\mu_r}{\varepsilon_r}},
```

where $k_0$ is the free-space wavenumber and $\eta_0 = 376.730313668\;\Omega$ is the free-space impedance. The helper `dielectric_medium_3d(k0, eps_r, mu_r)` packages these into a `DielectricMedium3D` struct with fields `eps_r`, `mu_r`, `k`, `eta`. It validates the inputs: `k0 > 0`, `eta0 > 0`, and both $\varepsilon_r$, $\mu_r$ finite and nonzero (a zero or infinite parameter makes $k$ or $\eta$ ill-defined and raises an error).

For a lossy interior the parameters are complex; the square roots above then carry the medium loss into both $k$ (attenuation) and $\eta$ (a complex wave impedance), as the worked example below shows.

---

## 3. The Diagonal $T$ Blocks (Row-Weighted EFIE)

### 3.1 Reusing the EFIE Operator

The diagonal blocks are the EFIE $T$ operator — the same singularity-treated impedance operator used for PEC scattering (see [Assembly and Solve](../api/assembly-solve.md)). For a region with wavenumber $k$ and impedance $\eta$ it is, symbolically,

```math
\big(T \mathbf{a}\big)_m = \Big\langle \mathbf{f}_m,\; -i k \eta \!\int_\Gamma \! \Big(\mathbf{f}_n + \tfrac{1}{k^2}\nabla(\nabla'\!\cdot\mathbf{f}_n)\Big) G\, dS' \Big\rangle,
```

assembled by `assemble_Z_efie` with built-in self/near singularity treatment. Each region contributes its own $T$ block (one for the exterior wavenumber/impedance, one for the interior), and the diagonal block of each row is a weighted sum of the two:

```math
A_{11} = c^{E}_{\text{ext}}\, T^{\text{ext}}_{E} + c^{E}_{\text{int}}\, T^{\text{int}}_{E}, \qquad
A_{22} = c^{H}_{\text{ext}}\, T^{\text{ext}}_{H} + c^{H}_{\text{int}}\, T^{\text{int}}_{H}.
```

The row weights $c$ and the test functions distinguish PMCHWT from Müller (Section 6). The formulas of Sections 3 and 4 use the test functions $\mathbf{f}_m$ of PMCHWT.

### 3.2 Why the Magnetic Row Uses $1/\eta$

The E-row diagonal is the ordinary EFIE $T$ operator built with the medium impedance $\eta$ (passed as `eta0=exterior.eta` / `eta0=interior.eta` in the assembly call). The H-row tests the magnetic field and acts on the *magnetic* current, which by electric-magnetic duality is governed by the *dual* operator. In the implementation this dual operator is produced by reusing the same EFIE assembly with the **inverse** impedance (`eta0 = 1/exterior.eta`, `1/interior.eta`):

```math
T^{\text{ext}}_{E} \;\propto\; \eta_{\text{ext}}, \qquad
T^{\text{ext}}_{H} \;\propto\; \frac{1}{\eta_{\text{ext}}}.
```

This $1/\eta$ scaling on the magnetic row is exactly what converts the electric $T$ operator into the correct magnetic-current $T$ operator. The same singularity-treated kernel is reused, so the magnetic row inherits the EFIE's accurate self-cell integration for free.

---

## 4. The Off-Diagonal $K$ Blocks (Magnetic-Field Operator)

### 4.1 The Principal-Value $K$ Operator

The off-diagonal blocks couple each row to the opposite current through the **magnetic-field operator** $K$, the tested principal-value integral of the magnetic field radiated by a surface current:

```math
K[m,n] = \Big\langle \mathbf{f}_m,\; \text{PV}\!\int_\Gamma \nabla G(\mathbf{r},\mathbf{r}') \times \mathbf{f}_n(\mathbf{r}')\, dS' \Big\rangle .
```

It is assembled by `assemble_magnetic_field_operator_3d` from integrals over pairs of triangles with

```math
\nabla G = \Big(-ik - \tfrac{1}{R}\Big) G\, \hat{\mathbf{R}}, \qquad \hat{\mathbf{R}} = \frac{\mathbf{r}-\mathbf{r}'}{R}.
```

Exchanging the two triangles changes the sign of $\nabla G$ and the order of the cross product, so $K$ is symmetric. The assembly integrates each pair once and keeps this symmetry exactly. On a flat triangle $\nabla G \times \mathbf{f}_n$ is normal to the surface, so a triangle does not couple with itself. As with the $T$ blocks, each region contributes a $K$ block at its own wavenumber.

### 4.2 Sign Convention on the Rows

The two off-diagonal blocks carry the weighted $K$ operator with opposite signs — **minus on the E-row, plus on the H-row**:

```math
A_{12} = -\big(c^{E}_{\text{ext}}K^{\text{ext}} + c^{E}_{\text{int}}K^{\text{int}}\big) + (\text{Gram}), \qquad
A_{21} = +\big(c^{H}_{\text{ext}}K^{\text{ext}} + c^{H}_{\text{int}}K^{\text{int}}\big) + (\text{Gram}),
```

where the Gram contribution is explained next.

### 4.3 Touching and Close Triangles

The kernel $\nabla G$ grows as $1/R^2$, so a product rule fails for triangles that touch, however many points it has. On a cube with a side of half a wavelength and 288 edges, a 7-point rule leaves an error of 16 % in $K$, and 112 points still leave 4 %. The assembly therefore uses the triangle blocks of the [MFIE](07-pec-mfie-cfie.md):

- The parts $1/(4\pi R)$ and $-k^2R/(8\pi)$ of $G$ are not smooth at $R = 0$. Their source integrals are known in closed form. For the first one, $\int \nabla\tfrac{1}{R} \times (\mathbf{r}'-\mathbf{p})\, dS' = \nabla S(\mathbf{r}) \times (\mathbf{r}-\mathbf{p})$ with $S(\mathbf{r}) = \int dS'/R$.
- These source integrals still have a logarithmic singularity at the common edge or vertex. The rule over the test triangle has 8 by 8 points that crowd there.
- The rule `singular_quad_order` (default 7) integrates the smooth rest of the kernel over both triangles. This rest is not smooth if $|k|\sqrt A$ exceeds 1.5 for a triangle of area $A$, for example in a strongly lossy body, where the wave decays within a fraction of a triangle. The source integral then covers the whole wave.

Triangles that do not touch but lie closer than their own size are treated in the same way, with a rule that is graded towards all edges of the test triangle. This rule also serves triangles with one common vertex and a gap of less than about 17° between them, as on the walls of a thin slab. All other pairs use the product rule `quad_order` (default 3). The available rules are restricted to the package's quadrature orders (1, 3, 4, 7, 28, 112).

### 4.4 Strongly Lossy Bodies

In a strongly lossy body the wave decays within a fraction of a triangle, and the kernel without its static part is no longer smooth there. If $-\operatorname{Im}(k)\sqrt{A}$ exceeds 0.3 for a triangle of area $A$, the $T$ blocks of touching and close triangles therefore integrate the whole wave $e^{-ikR}/R$ over the source triangle. In polar coordinates the radial integral is elementary, and smooth integrals along the three edges remain, whatever the decay is.

The mesh has to resolve the currents on the surface, but not the skin depth. For a sphere with $k_0 a = 1$ and 120 edges, the far field and the absorbed power of PMCHWT deviate from the Mie series as follows. The Müller option needs a finer mesh (Section 6.3).

| $\varepsilon_r$ | Edge length / skin depth | Far field | Absorbed power |
|---|---:|---:|---:|
| $1 - 30i$ | 2.5 | 0.2 % | 0.2 % |
| $1 - 300i$ | 7.9 | 0.2 % | 1.0 % |
| $1 - 10^4 i$ | 46 | 0.1 % | 1.9 % |

---

## 5. The Second-Kind Identity Residue ($\hat{\mathbf{n}}\times$ Gram)

### 5.1 The Principal Value Omits a Residue

When the field point $\mathbf{r}$ approaches the surface, the magnetic-field integral splits into a principal-value part plus a *residue* arising from the singular self-term. The operator $K$ above keeps only the principal value, so the discretization is missing this residue. The missing piece is a pure overlap term — the **$\hat{\mathbf{n}}\times$ Gram matrix**. With the test functions $\mathbf{t}_m$ it is

```math
G_{\hat{\mathbf{n}}}[m,n] = \big\langle \mathbf{t}_m,\; \hat{\mathbf{n}} \times \mathbf{f}_n \big\rangle
= \int_{\Gamma} \mathbf{t}_m \cdot (\hat{\mathbf{n}} \times \mathbf{f}_n)\, dS,
```

integrated only over the triangle(s) the two RWG functions *both* support. For the test functions $\mathbf{t}_m = \mathbf{f}_m \times \hat{\mathbf{n}}$ of the Müller equations it equals $-\langle \mathbf{f}_m, \mathbf{f}_n \rangle$. The normal $\hat{\mathbf{n}}$ points from the interior into the exterior medium. The solver finds this direction from the enclosed volume, so the winding of the triangles does not matter. A closed surface inside another one is taken as a cavity that the exterior medium fills. It is assembled by `_rotated_overlap_matrix_3d`. This is a sparse, well-conditioned overlap matrix — the hallmark of a second-kind operator.

### 5.2 Where It Enters

The residue appears on the off-diagonal blocks with coefficient $(c_{\text{ext}} - c_{\text{int}})\cdot\tfrac{1}{2}$ for each row:

```math
A_{12} = -\Big(K_E + (c^{E}_{\text{ext}} - c^{E}_{\text{int}})\,\tfrac{1}{2}\, G_{\hat{\mathbf{n}}}\Big),
\qquad
A_{21} = +\Big(K_H + (c^{H}_{\text{ext}} - c^{H}_{\text{int}})\,\tfrac{1}{2}\, G_{\hat{\mathbf{n}}}\Big).
```

The coefficient is a *difference* of the exterior and interior row weights. This is the crucial structural fact: **whether the residue survives depends entirely on the row weights**, which is precisely the difference between PMCHWT and Müller. When the two weights are equal the coefficient vanishes and the Gram matrix is skipped entirely.

---

## 6. PMCHWT vs Müller: Row Weights and Test Functions

The four row weights $c^{E}_{\text{ext}}, c^{E}_{\text{int}}, c^{H}_{\text{ext}}, c^{H}_{\text{int}}$ and the test functions select the formulation. They multiply *both* the diagonal $T$ block and the off-diagonal $K$ block of each region, and they control the Gram coefficient through their differences.

### 6.1 PMCHWT — First Kind

PMCHWT uses **unit row weights** and tests with the basis functions $\mathbf{f}_m$:

```math
c^{E}_{\text{ext}} = c^{E}_{\text{int}} = c^{H}_{\text{ext}} = c^{H}_{\text{int}} = 1.
```

The diagonal $T$ blocks add the exterior and interior EFIE blocks with equal weight, and — because the exterior and interior coefficients are *equal* in each row — the Gram coefficient $(c_{\text{ext}} - c_{\text{int}})\cdot\tfrac{1}{2}$ is **identically zero**. The implementation takes the equal-coefficient branch and skips the Gram matrix entirely. The off-diagonal blocks are then just $A_{12} = -K_E$, $A_{21} = +K_H$. No block of PMCHWT has an identity term — this is what makes PMCHWT a *first-kind* system.

### 6.2 Müller — Second Kind

Müller takes the **difference of the two regions, weighted with $\varepsilon$ in the E-row and with $\mu$ in the H-row**:

```math
c^{E}_{\text{ext}} = \frac{\varepsilon^{\text{ext}}_r}{\varepsilon^{\text{ext}}_r + \varepsilon^{\text{int}}_r}, \quad
c^{E}_{\text{int}} = \frac{-\varepsilon^{\text{int}}_r}{\varepsilon^{\text{ext}}_r + \varepsilon^{\text{int}}_r},
```
```math
c^{H}_{\text{ext}} = \frac{\mu^{\text{ext}}_r}{\mu^{\text{ext}}_r + \mu^{\text{int}}_r}, \quad
c^{H}_{\text{int}} = \frac{-\mu^{\text{int}}_r}{\mu^{\text{ext}}_r + \mu^{\text{int}}_r}.
```

In the E-row the gradient of the scalar potential carries the factor $1/\varepsilon$ in each region, so the weights turn it into a multiple of $\nabla (G^{\text{ext}} - G^{\text{int}})$. The strong singularity of the two regions is the same and cancels. In the H-row $\mu$ takes the part of $\varepsilon$.

The equations are tested with the rotated functions $\mathbf{t}_m = \mathbf{f}_m \times \hat{\mathbf{n}}$. The weights of each row differ by $c_{\text{ext}} - c_{\text{int}} = 1$, so the Gram term $\mp\tfrac{1}{2} G_{\hat{\mathbf{n}}} = \pm\tfrac{1}{2}\langle \mathbf{f}_m, \mathbf{f}_n \rangle$ of Section 5 stays in the off-diagonal blocks. The system is a *second-kind* (identity + compact) operator. Tests with $\mathbf{f}_m$ itself would give $\langle \mathbf{f}_m, \hat{\mathbf{n}} \times \mathbf{f}_n \rangle$ instead, which is no substitute for an identity: it vanishes for $m = n$.

The integrals of $G$ and $\nabla G$ over touching and close triangles are taken for the whole wave, by the edge integrals of Section 4.4. The right-hand side is tested with $\mathbf{t}_m$ and scaled by the exterior row weights, which is why the Müller RHS assembly requires the interior medium. The denominators $\mu^{\text{ext}}_r + \mu^{\text{int}}_r$ and $\varepsilon^{\text{ext}}_r + \varepsilon^{\text{int}}_r$ must be nonzero — the code raises an error if either vanishes (the Müller weights are singular there).

### 6.3 Which Formulation to Use

Both formulations discretize the same boundary-value problem, and their solutions approach one another on finer meshes. They differ in accuracy and in the effort of an iterative solution. The table shows a sphere with $k_0 a = 1$ and $\varepsilon_r = 4$: the error of the far field against the Mie series, the iterations of the default GMRES call, and the condition number of the balanced matrix (Section 8).

| Edges | PMCHWT error | Iterations | Condition | Müller error | Iterations | Condition |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 1.1 % | 20 | 9 | 8.3 % | 13 | 7 |
| 120 | 0.15 % | 54 | 35 | 1.9 % | 16 | 7 |
| 480 | 0.03 % | 104 | 155 | 0.5 % | 17 | 7 |

- **PMCHWT** is the default. On the same mesh it is roughly ten times more accurate, and the factor grows with the contrast. With $\varepsilon_r = 12$ and 120 edges the errors are 0.2 % and 6 %. In a strongly lossy body the absorbed power suffers most. For $\varepsilon_r = 1 - 10^4 i$, Müller gives 9 % too little with 120 edges and 2.6 % with 480, PMCHWT 1.9 % and 0.4 %.
- **Müller** suits iterative solutions on fine meshes, and bodies much smaller than the wavelength. For $k_0 a = 0.01$ and 120 edges its condition number is 2, that of PMCHWT is $4\cdot 10^5$. At $k_0 a = 10^{-6}$ PMCHWT loses the far field in rounding errors, and Müller still reaches 0.3 %. Plan a finer mesh than for PMCHWT, and compare two meshes.

Near a body much smaller than the wavelength, only the far field and one of the two near fields keep their accuracy. The table shows the error of the scattered magnetic field of the sphere with $\varepsilon_r = 4$ and 120 edges, at a distance of $1.6a$ to $2a$ from its centre. For a magnetic body the same holds for the electric field.

| $k_0 a$ | PMCHWT: part of the scattered field | part of the incident field | Müller: part of the incident field |
|---:|---:|---:|---:|
| 0.1 | 0.2 % | 0.003 % | 0.2 % |
| 0.01 | 1 % | 0.002 % | 2 % |
| 0.001 | 24 % | 0.004 % | 19 % |

This scattered field is a small remainder of large currents. PMCHWT leaves an error that hardly depends on the frequency in this range. In the Müller equations the divergence of $\mathbf{M}$ is not small enough at low frequency, and the magnetic charges that belong to it disturb the near field.

---

## 7. The Right-Hand Side

The incident plane wave exists only in the exterior region, so the forcing tests the incident exterior fields. In PMCHWT the E-row tests the incident electric field directly via `assemble_excitation`, giving $\mathbf{v}_E$. The H-row tests the incident magnetic field

```math
\mathbf{H}^{\text{inc}} = \frac{\hat{\mathbf{k}} \times \mathbf{E}^{\text{inc}}}{\eta_{\text{ext}}},
```

with a leading minus sign in the tested forcing, $\mathbf{v}_H[n] \mathrel{+}= -w_q\,\langle \mathbf{f}_n, \mathbf{H}^{\text{inc}}\rangle\, 2A$. For PMCHWT the RHS is $[\mathbf{v}_E;\, \mathbf{v}_H]$. For Müller the same fields are tested with $\mathbf{f}_n \times \hat{\mathbf{n}}$ and scaled by the exterior row weights, $[\,c^{E}_{\text{ext}}\,\mathbf{v}_E;\; c^{H}_{\text{ext}}\,\mathbf{v}_H\,]$ (Section 6.2). The plane-wave solve overload supplies the interior medium automatically so the Müller scaling can be computed. A right-hand side of your own has to follow the same rules.

---

## 8. Matrix-Free Operator

For iterative (GMRES) solves the system can be applied without forming any dense $N \times N$ block. `matrixfree_dielectric_sie_operator_3d` returns a `MatrixFreeDielectricSIE3D` that wraps matrix-free EFIE operators (`Ze`/`Zh` for exterior/interior) and matrix-free magnetic-field operators (`K`), applies the row weights, and supports the 5-argument `mul!`.

The integrals over touching and close triangles take most of the work of an assembly. The operator evaluates them once and keeps them as a sparse matrix. For all other triangles, each product computes the fields of the two currents at the quadrature points and tests them. One product therefore costs far less than an assembly, but both grow with $N^2$.

The off-diagonal Gram coefficients are stored as

```math
c_{g,E} = -\,(c^{E}_{\text{ext}} - c^{E}_{\text{int}})\cdot\tfrac{1}{2}, \qquad
c_{g,H} = +\,(c^{H}_{\text{ext}} - c^{H}_{\text{int}})\cdot\tfrac{1}{2},
```

matching the dense block signs of Section 5.2. They are $\mp\tfrac{1}{2}$ for
Müller and zero for PMCHWT, which stores a $0\times0$ placeholder instead of the
Gram matrix. The product keeps the Gram term together with the integrals over close
triangles. The `Dielectric 3D SIE assembly/solve` testset owns the current
dense/matrix-free comparison tolerance.

Because $\mathbf{M}$ is larger than $\mathbf{J}$ by about the wave impedance, a
residual in the original units says little about the magnetic current.
`solve_dielectric_sie_3d(...; solver=:gmres)` therefore iterates on
$D A D$ with $D = \operatorname{diag}(1, \sqrt{|\eta_{\text{ext}}\eta_{\text{int}}|})$ and
returns the currents and the operator in their original units. The identity of the
Müller system couples the E-row with $\mathbf{M}$ and the H-row with $\mathbf{J}$.
The solver exchanges the two rows, so that it lies on the diagonal. This halves the
number of iterations at least.

---

## 9. Worked Example

The script below solves a lossy dielectric body in vacuum with both PMCHWT and
Müller on a small closed tetrahedron (4 triangles, $N=6$, system size $2N=12$).
It demonstrates the full workflow: building a closed-surface RWG basis,
deriving the medium constants, solving both formulations, comparing their
matrices and currents, and matching the matrix-free GMRES path to the dense
direct solve.

No exported closed-mesh generator exists, so the helper `oriented_tetrahedron_mesh` is inlined verbatim; it orients every face outward so the surface is genuinely closed. For a quantitative accuracy study you would use a refined closed surface such as an icosphere — see Section 10.

Run it with `julia --project=/path/to/DiffMoM.jl thisfile.jl`.

```julia
using DiffMoM
using LinearAlgebra

# --- Closed-surface mesh helper (inlined; no exported generator exists) ---
function oriented_tetrahedron_mesh()
    verts = Vec3[
        Vec3(1.0, 1.0, 1.0), Vec3(-1.0, -1.0, 1.0),
        Vec3(-1.0, 1.0, -1.0), Vec3(1.0, -1.0, -1.0),
    ]
    faces = [(1, 2, 3), (1, 4, 2), (1, 3, 4), (2, 4, 3)]
    tri = zeros(Int, 3, length(faces))
    for (t, f) in enumerate(faces)
        inds = collect(f)
        a, bb, c = verts[inds[1]], verts[inds[2]], verts[inds[3]]
        n = cross(bb - a, c - a); center = (a + bb + c) / 3
        dot(n, center) < 0 && ((inds[2], inds[3]) = (inds[3], inds[2]))
        tri[:, t] .= inds
    end
    return TriMesh(hcat(verts...), tri)
end

# --- Build the closed mesh and RWG basis (must be closed, non-periodic) ---
mesh = oriented_tetrahedron_mesh()
rwg  = build_rwg(mesh; allow_boundary=false, require_closed=true)
N    = rwg.nedges
println("mesh: ", ntriangles(mesh), " triangles, RWG edges N = ", N,
        "  (system size 2N = ", 2N, ")")

# --- Problem: dielectric body in vacuum, plane wave incidence ---
k0     = 0.7                 # free-space wavenumber (rad/m)
eps_in = 2.2 - 0.03im        # interior relative permittivity (lossy)
mu_in  = 1.3 - 0.02im        # interior relative permeability (lossy)
pw     = make_plane_wave(Vec3(0.0, 0.0, k0), 1.0, Vec3(1.0, 0.0, 0.0))

# Derived medium constants: k = k0*sqrt(eps_r*mu_r), eta = eta0*sqrt(mu_r/eps_r)
ext = dielectric_medium_3d(k0)
int = dielectric_medium_3d(k0, eps_in, mu_in)
println("exterior k = ", round(ext.k, digits=4), ", eta = ", round(ext.eta, digits=2))
println("interior k = ", round(int.k, digits=4), ", eta = ", round(int.eta, digits=2))

# --- Solve BOTH formulations from the same plane wave ---
res_pm = solve_dielectric_sie_3d(mesh, rwg, k0, eps_in, pw;
                                 mur_in=mu_in, formulation=:pmchwt,
                                 quad_order=3, singular_quad_order=7)
res_mu = solve_dielectric_sie_3d(mesh, rwg, k0, eps_in, pw;
                                 mur_in=mu_in, formulation=:muller,
                                 quad_order=3, singular_quad_order=7)

println("PMCHWT: formulation=", res_pm.formulation,
        ", |J|=", round(norm(res_pm.J), digits=5),
        ", |M|=", round(norm(res_pm.M), digits=5))
println("Muller: formulation=", res_mu.formulation,
        ", |J|=", round(norm(res_mu.J), digits=5),
        ", |M|=", round(norm(res_mu.M), digits=5))

# --- The two systems are DIFFERENT matrices but solve the SAME BVP ---
A_pm = assemble_pmchwt_3d(mesh, rwg, k0, eps_in; mur_in=mu_in,
                          quad_order=3, singular_quad_order=7)
A_mu = assemble_muller_3d(mesh, rwg, k0, eps_in; mur_in=mu_in,
                          quad_order=3, singular_quad_order=7)
println("matrix difference ||A_pm - A_mu|| / ||A_pm|| = ",
        round(norm(A_pm - A_mu) / norm(A_pm), digits=4), " (distinct formulations)")

# Each solved current satisfies its own (weighted) system to solver tolerance.
resid_pm = norm(res_pm.A * vcat(res_pm.J, res_pm.M) - res_pm.rhs) / max(norm(res_pm.rhs), eps())
resid_mu = norm(res_mu.A * vcat(res_mu.J, res_mu.M) - res_mu.rhs) / max(norm(res_mu.rhs), eps())
println("PMCHWT relative residual = ", resid_pm)
println("Muller relative residual = ", resid_mu)

# --- Currents agree: PMCHWT vs Muller discretize the same BVP ---
relJ = norm(res_mu.J - res_pm.J) / norm(res_pm.J)
relM = norm(res_mu.M - res_pm.M) / norm(res_pm.M)
println("PMCHWT vs Muller current agreement: relJ = ", round(relJ, digits=4),
        ", relM = ", round(relM, digits=4))
println("Check current agreement over a mesh-refinement sequence.")

# --- Matrix-free GMRES path matches the dense direct solve ---
res_gmres = solve_dielectric_sie_3d(mesh, rwg, k0, eps_in, pw;
                                    mur_in=mu_in, formulation=:pmchwt,
                                    solver=:gmres, quad_order=3,
                                    singular_quad_order=7, tol=1e-12, maxiter=200)
gmres_match = norm(vcat(res_gmres.J, res_gmres.M) - vcat(res_pm.J, res_pm.M)) /
              norm(vcat(res_pm.J, res_pm.M))
println("GMRES vs direct (PMCHWT) relative difference = ", gmres_match,
        "  (A_LU===nothing: ", res_gmres.A_LU === nothing, ")")

println("DONE")
```

### 9.1 What the Output Shows

One run produced the output below; rerun the script for the current result:

```
mesh: 4 triangles, RWG edges N = 6  (system size 2N = 12)
exterior k = 0.7 + 0.0im, eta = 376.73 + 0.0im
interior k = 1.1838 - 0.0172im, eta = 289.6 - 0.25im
PMCHWT: formulation=pmchwt, |J|=0.00371, |M|=1.09052
Muller: formulation=muller, |J|=0.00399, |M|=1.29926
matrix difference ||A_pm - A_mu|| / ||A_pm|| = 1.0137 (distinct formulations)
PMCHWT relative residual = 4.04e-16
Muller relative residual = 1.78e-16
PMCHWT vs Muller current agreement: relJ = 0.151, relM = 0.2641
Check current agreement over a mesh-refinement sequence.
GMRES vs direct (PMCHWT) relative difference = 8.03e-13  (A_LU===nothing: true)
DONE
```

Key observations:

- The lossy interior produces a complex wavenumber and impedance; under the
  documented $e^{+i\omega t}$ convention, the negative imaginary part of $k$
  represents attenuation.
- The two formulations produce different matrices, and each printed solution
  has a small residual for this input.
- The two currents differ by 15 % and 26 %, because four triangles do not resolve
  the body. On a sphere with $k_0 a = 1$ and $\varepsilon_r = 2.5$, the difference
  falls to 2.4 % with 120 edges and to 0.8 % with 480.
- `A_LU === nothing` confirms that the matrix-free GMRES result did not retain
  a dense factorization.

---

## 10. Validation

This subsystem's regression checks live in `test/test_surface_ie3d.jl`, loaded
by `test/runtests.jl`. Read the named testsets for their current inputs and
tolerances:

**`Dielectric 3D SIE assembly/solve`** checks the algebraic machinery:

- Dense and matrix-free $K$ and PMCHWT operator correspondence.
- Distinct PMCHWT and Müller matrices.
- Zero-right-hand-side behavior and direct/GMRES correspondence.
- Plane-wave solve residuals for both formulations.
- An **open** mesh (a rectangular plate) makes `assemble_pmchwt_3d` throw, and `formulation=:cfie` throws.

**`PMCHWT vs Muller currents agree (dielectric sphere)`** compares the two
current solutions on a closed sphere, checks the Müller weighted-system
residual, and compares the dense and matrix-free Müller operators.

`test/test_dielectric_kernel.jl` compares blocks of touching triangles with
adaptive integration, checks the symmetry of $K$ and its accuracy on a cube and
on a thin plate, and shows that neither the winding of the triangles nor a
cavity changes the meaning of the result. `test/test_dielectric_solver.jl` checks
the GMRES solutions, bodies with a small skin depth, and that the condition number
of the Müller equations stays small on finer meshes and at low frequency.
`test/test_surface_fields.jl` compares the far field, the near fields and the
absorbed power of a sphere with the Mie series.

The worked example in Section 9 is the coarse-mesh counterpart. Its 4-triangle
tetrahedron reproduces the checked properties (distinct matrices, small
residuals, and GMRES agreement with the direct solve); the current agreement is
also checked on a refined mesh in the test suite.

---

## 11. When to Use / Limitations

**Use the dielectric SIE solver when** you scatter from a homogeneous,
isotropic, penetrable body bounded by a closed surface. Section 6.3 tells when
PMCHWT or Müller is the better choice.

**Hard requirements (the code enforces these):**

- **Closed surface, mandatory.** The mesh quality precheck runs with `allow_boundary=false, require_closed=true`; an open mesh (e.g. a plate) raises an error. Build the RWG basis the same way: `build_rwg(mesh; allow_boundary=false, require_closed=true)`.
- **Non-periodic, same-mesh RWG.** A periodic/Bloch basis (`rwg.has_periodic_bloch`) is rejected, and the RWG data must be built from the *same* `mesh` object passed to the solver (`mesh === rwg.mesh`).
- **Valid formulation symbol.** Only `:pmchwt` and `:muller` are accepted; anything else (e.g. `:cfie`) raises "Unsupported dielectric SIE formulation".
- **Müller-specific.** The Müller weights are singular when $\mu_{\text{ext}} + \mu_{\text{int}} = 0$ or $\varepsilon_{\text{ext}} + \varepsilon_{\text{int}} = 0$, and the code errors in those cases. Müller RHS assembly also requires the interior medium (the plane-wave overload supplies it automatically). Lengths, wavenumbers and material constants so large or small that the operator leaves the usual number range are accepted by PMCHWT only.
- **Finite, nonzero media.** `dielectric_medium_3d` requires `k0 > 0`, `eta0 > 0`, and both $\varepsilon_r, \mu_r$ finite and nonzero.

**Accuracy notes.** The table compares far fields at the default orders with
PMCHWT on the same mesh with 7 points for all separated triangles, for
$\varepsilon_r = 4$. The bodies have a side or diameter $a$ with $k_0 a = 1.5$
(cube and plates) or $k_0 a = 2$ (sphere).

| Body | Edges | PMCHWT | Iterations | Müller | Iterations |
|------|------:|-------:|-------:|-------:|-------:|
| Sphere | 480 | 0.01 % | 104 | 0.5 % | 17 |
| Cube | 288 | 0.01 % | 142 | 2.8 % | 23 |
| Plate, thickness $0.1a$ | 288 | 0.03 % | 178 | 3.3 % | 24 |
| Plate, thickness $0.03a$ | 288 | 0.03 % | 375 | 7.0 % | 43 |

The PMCHWT column is the error of the integration. The Müller column contains the
difference between the two formulations, which comes from the mesh. Its own error of
the integration stays below 0.1 %. Neither column shows the error of PMCHWT that
comes from the mesh, which needs a refinement study. The iterations are those of
GMRES without a restart for a tolerance of $10^{-8}$. Quadrature orders are restricted to the
package's available rules; read the function docstrings for the accepted values
and current defaults.

---

## 12. Code Mapping

| Concept | Exported symbol | Source file |
|---------|-----------------|-------------|
| Medium constants $k, \eta$ | `dielectric_medium_3d`, `DielectricMedium3D` | `src/mom3d/SurfaceIE3D.jl` |
| Magnetic-field $K$ operator (dense) | `assemble_magnetic_field_operator_3d` | `src/mom3d/SurfaceIE3D.jl` |
| Magnetic-field $K$ operator (matrix-free) | `matrixfree_magnetic_field_operator_3d`, `MatrixFreeMagneticFieldOperator3D` | `src/mom3d/SurfaceIE3D.jl` |
| Right-hand side $[\mathbf{v}_E;\,\mathbf{v}_H]$ | `assemble_dielectric_sie_rhs_3d` | `src/mom3d/SurfaceIE3D.jl` |
| Generic block-system assembly | `assemble_dielectric_sie_3d` | `src/mom3d/SurfaceIE3D.jl` |
| PMCHWT system (first kind) | `assemble_pmchwt_3d` | `src/mom3d/SurfaceIE3D.jl` |
| Müller system (second kind) | `assemble_muller_3d` | `src/mom3d/SurfaceIE3D.jl` |
| Matrix-free $2N\times2N$ operator | `matrixfree_dielectric_sie_operator_3d`, `MatrixFreeDielectricSIE3D` | `src/mom3d/SurfaceIE3D.jl` |
| Solve (direct or GMRES) | `solve_dielectric_sie_3d`, `DielectricSIEResult3D` | `src/mom3d/SurfaceIE3D.jl` |
| $\hat{\mathbf{n}}\times$ Gram residue (internal) | `_rotated_overlap_matrix_3d` | `src/mom3d/SurfaceIE3D.jl` |
| Row weights (internal) | `_surface_sie_coefficients_3d` | `src/mom3d/SurfaceIE3D.jl` |
| EFIE $T$ blocks (reused) | `assemble_Z_efie` | `src/assembly/` (see [Assembly and Solve](../api/assembly-solve.md)) |
| Scalar Green function / gradient | `greens`, `grad_greens` | `src/basis/Greens.jl` |
| Plane wave / excitation | `make_plane_wave`, `assemble_excitation` | `src/assembly/Excitation.jl` |

See the full API reference at [API: Dielectric Surface Integral Equation (3D)](../api/dielectric-sie-3d.md).

---

## 13. Exercises

### 13.1 Conceptual

1. **Two currents, one body.** Explain physically why a penetrable dielectric needs *both* an electric and a magnetic equivalent current, whereas a PEC needs only an electric current. Which boundary condition forces $\mathbf{M} = \mathbf{0}$ on a PEC?

2. **The $1/\eta$ row.** The H-row diagonal reuses the EFIE assembly with `eta0 = 1/eta` instead of `eta`. Argue from electric-magnetic duality why the inverse impedance produces the correct magnetic-current $T$ operator.

3. **Why the Gram term cancels for PMCHWT.** The off-diagonal Gram coefficient is $(c_{\text{ext}} - c_{\text{int}})/2$. Show that PMCHWT's unit weights make this zero, and derive the nonzero Müller coefficients and their block signs.

4. **First vs second kind.** Compare condition estimates for PMCHWT and Müller over a refinement sequence, then relate the observed spectra to the $\hat{\mathbf{n}}\times$ Gram term.

### 13.2 Numerical Experiments

5. **Refinement study.** Replace the tetrahedron with a sequence of refined closed meshes. Solve both formulations, plot `relJ`, `relM`, and the target observable, and report whether each quantity converges.

6. **Lossless vs lossy.** Re-run the worked example with a *lossless* interior (`eps_in = 2.2`, `mu_in = 1.3`, no imaginary part). Confirm that `int.k` and `int.eta` become real, and compare the currents to the lossy case.

7. **Integration of touching triangles.** Assemble the $K$ operator with `singular_quad_order = 3` and with `singular_quad_order = 7`, and compare the resulting matrices. Explain why the change is small although the kernel grows as $1/R^2$. Then change `quad_order` from 3 to 7 and find out which pairs of triangles limit the accuracy.

8. **GMRES conditioning.** Solve a moderately refined sphere with `solver=:gmres` for both PMCHWT and Müller at the same tolerance, and compare the GMRES iteration counts from `res.stats`. Does Müller converge in fewer iterations, consistent with its second-kind conditioning?

### 13.3 Error Handling

9. **Open mesh.** Build a rectangular plate, call `assemble_pmchwt_3d` on it, and confirm it throws. What single property of the mesh causes the failure?

10. **Singular Müller.** Construct media with $\varepsilon_{\text{ext}} + \varepsilon_{\text{int}} = 0$ (e.g. an idealized $\varepsilon_{\text{int}} = -1$ in vacuum) and confirm `assemble_muller_3d` raises the singular-weights error. Why is PMCHWT immune to this particular failure?

---

## 14. Further Reading

1. **Surface-equivalence and dielectric SIE formulations:**
   - Harrington, R. F. (1989). *Boundary integral formulations for homogeneous material bodies.* Journal of Electromagnetic Waves and Applications. The classic statement of PMCHWT.
   - Poggio, A. J., & Miller, E. K. (1973). *Integral equation solutions of three-dimensional scattering problems.* In Mittra, R. (Ed.), *Computer Techniques for Electromagnetics.*

2. **Müller formulation and conditioning:**
   - Müller, C. (1969). *Foundations of the Mathematical Theory of Electromagnetic Waves.* Springer. The original second-kind formulation.
   - Ylä-Oijala, P., & Taskinen, M. (2005). *Well-conditioned Müller formulation for electromagnetic scattering by dielectric objects.* IEEE Transactions on Antennas and Propagation.

3. **RWG basis and MoM:**
   - Rao, S. M., Wilton, D. R., & Glisson, A. W. (1982). *Electromagnetic scattering by surfaces of arbitrary shape.* IEEE Transactions on Antennas and Propagation.
   - Gibson, W. C. (2008). *The Method of Moments in Electromagnetics.* Chapman & Hall/CRC.

---

*See also: [API: Dielectric Surface Integral Equation (3D)](../api/dielectric-sie-3d.md) for full signatures, [Physical Optics Approximation](../methods/03-physical-optics.md) for the high-frequency PEC counterpart, and [Assembly and Solve](../api/assembly-solve.md) for the reused EFIE `T` blocks.*
