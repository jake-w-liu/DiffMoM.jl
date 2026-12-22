# Singular Integration

## Purpose

The EFIE assembly in `src/assembly/EFIE.jl` uses the Green kernels in
`src/basis/Greens.jl` and the static integrals in `src/assembly/SingularIntegrals.jl`.
The rule depends on both the shared vertices and the geometry of each panel pair.

---

## Learning Goals

After this chapter, you should be able to:

1. Explain why EFIE self terms and adjacent-cell terms need special treatment.
2. Derive the `G = G_smooth + 1/(4πR)` split used in code.
3. Describe how the scalar integral and the first moment of `1/R` give the static part of a close pair.
4. Identify the quadrature branches of `assemble_Z_efie`.
5. Identify which interaction classes use the generic quadrature path.

---

## 1. Where the Singularity Appears

In mixed-potential EFIE assembly, each entry uses integrals of the form

```math
\iint f_m(\mathbf r)\, f_n(\mathbf r')\, G(\mathbf r,\mathbf r')\, dS\, dS',
\qquad
G(\mathbf r,\mathbf r') = \frac{e^{-ikR}}{4\pi R},\; R=|\mathbf r-\mathbf r'|.
```

The singularity of `1/R` is integrable on a triangle. For disjoint
triangles across a narrow gap, corresponding quadrature nodes may be much
closer than the panel dimensions. The product rule can then overestimate
the interaction even though the source integral stays finite.

---

## 2. Kernel Splitting Used in Code

The Green kernel is split as

```math
G(\mathbf r,\mathbf r')
=
\underbrace{\frac{e^{-ikR}-1}{4\pi R}}_{G_{\text{smooth}}}
+
\underbrace{\frac{1}{4\pi R}}_{G_{\text{sing}}}.
```

### 2.1 Smooth Part

`greens_smooth(r, rp, k)` computes

```math
G_{\text{smooth}} = \frac{e^{-ikR}-1}{4\pi R},
\qquad
\lim_{R\to 0} G_{\text{smooth}} = -\frac{i k}{4\pi}.
```

At zero distance the kernel returns this limit directly. For small real
phases the identity $e^{-ix}-1=-2i\sin(x/2)e^{-ix/2}$ avoids cancellation.
Small complex phases use a compensated series and larger phases use `expm1`.

### 2.2 Singular Part

The singular part is handled through

```math
S(\mathbf P) = \int_T \frac{1}{|\mathbf P-\mathbf r'|}\, dS',
```

computed by `analytical_integral_1overR(P, V1, V2, V3)`.

---

## 3. Analytical Inner Integral `analytical_integral_1overR`

`analytical_integral_1overR` evaluates the triangle integral using the Graglia (1993) / Wilton et al. (1984) formula, which works for both coplanar and off-plane observation points:

```math
S(\mathbf P) = \sum_{\text{edges }i} d_i
\log\!\left(\frac{s_i^+ + R_i^+}{s_i^- + R_i^-}\right)
\;-\; |h| \sum_{\text{edges }i}
\left[\arctan\!\frac{d_i\, s_i^+}{R_{0i}^2 + |h|\, R_i^+}
     - \arctan\!\frac{d_i\, s_i^-}{R_{0i}^2 + |h|\, R_i^-}\right]
```

where $h = (\mathbf P - \mathbf V_1)\cdot\hat n_T$ is the signed height of $\mathbf P$ above the triangle plane, $R_{0i}^2 = d_i^2 + h^2$, and all in-plane quantities ($d_i$, $s_i^\pm$) are computed relative to the projection $\boldsymbol\xi = \mathbf P - h\,\hat n_T$.

When $h = 0$ (coplanar), the arctan term vanishes and the formula reduces to the pure edge-log expression.

The public static integral rejects degenerate triangles. Edge logarithms
use reversed endpoints or the identity `R² − s² = d² + h²` to avoid
cancellation in `R + s` near an edge. The scalar arctangent term vanishes
when the signed height or the edge distance is zero.

---

## 4. The Rule for Close Triangles

`assemble_Z_efie` treats two triangles as close if they coincide, touch, or
have overlapping bounding spheres. The sphere of a triangle extends from its
centroid to its farthest vertex. The test is conservative, so some separated
triangles also receive the more expensive treatment. All other pairs use product
quadrature with the full Green function.

For a close pair the two parts of the Green function are integrated separately.

### 4.1 Smooth Part

The smooth part uses the product rule with `max(7, quad_order)` points on both
triangles:

```math
I_{\text{smooth}}
=\sum_{q_m,q_n}
\left[f_m\cdot f_n - \frac{(\nabla\cdot f_m)(\nabla\cdot f_n)}{k^2}\right]
G_{\text{smooth}}\,
 w_{q_m}w_{q_n}(2A_m)(2A_n).
```

### 4.2 Static Part

An RWG function is affine on a triangle. With the projection $\boldsymbol\xi$ of
the observation point $\mathbf r$ onto the source plane it reads

```math
\mathbf f_n(\mathbf r') = \mathbf f_n(\boldsymbol\xi) +
\frac{\nabla_s\cdot\mathbf f_n}{2}(\mathbf r'-\boldsymbol\xi).
```

The source integral therefore needs only two closed forms. One is the scalar
integral $S=\int_T dS'/R$ of Section 3. The other is the first moment, which
follows from the divergence theorem in the source plane:

```math
\mathbf M = \int_T \frac{\mathbf r'-\boldsymbol\xi}{R}\,dS'
=\oint_{\partial T} R\,\hat{\mathbf n}_{\rm edge}\,dl.
```

The edge normal points outward in the source plane. The inner integral is then

```math
\frac{1}{4\pi}\left[
\mathbf f_m(\mathbf r)\cdot\left(\mathbf f_n(\boldsymbol\xi)\,S +
\frac{\nabla_s\cdot\mathbf f_n}{2}\,\mathbf M\right)
- \frac{(\nabla\cdot f_m)(\nabla\cdot f_n)}{k^2}\,S\right].
```

No sample of `1/R` remains. This matters most for triangles that share an edge.
There the distance falls to zero along the whole edge, and a product rule with
seven points per triangle misses several percent of the vector potential.

### 4.3 Outer Rule

If the test triangle lies close to the source plane, the potential bends sharply
where it crosses an edge of the source triangle. The source edge lines, extended
along the source normal, cut the test triangle into polygons. Each polygon is
covered with a fan of triangles about its vertex mean, and each of these gets a
rule with 7 points, or 28 and 112 points for a higher `quad_order`.

The polygons cover the test triangle exactly once. A test triangle that lies in
a cutting plane itself, for example in a wall that stands on the source triangle,
is not cut there. The line that leaves the least of the test triangle on its
inner side cuts first, so the polygons do not depend on the order of the vertices.

### 4.4 One Value for Each Pair

The rule treats the two triangles differently, so exchanging them changes the
result by the quadrature error. This error must not depend on the basis
functions. A current that flows in a closed loop carries no charge on any
triangle, and its charge terms have to cancel. They do so only if each pair of
triangles has one value for all basis functions. Any remainder is divided by
`k²` and dominates at low frequency.

`_close_moments` therefore returns the mean of both orders, weighted in favor of the
numerical integral over the smaller triangle. A pair and its copy across a thin
gap then also have the same error, even if the two sheets have opposite normals.
It cancels in the field of the gap. This requires equal meshes on both sheets,
because the basis functions of two different meshes cannot represent equal and
opposite currents.

### 4.5 Strongly Damped Waves

In a lossy medium the wave can decay within a triangle, and $G_{\text{smooth}}$ is
then not smooth. If $-\operatorname{Im}(k)\sqrt{A}$ exceeds 0.3 for the larger
triangle, the rule of Section 4.2 therefore takes the whole wave $e^{-ikR}/R$ in the
place of $1/R$, and nothing remains for Section 4.1. `_decaying_source_integrals`
reduces both source integrals to smooth integrals along the three edges.
[Dielectric surface equations](../formulations/04-dielectric-sie.md) lists the errors
for strongly lossy spheres.

---

## 5. Direct Calls

`self_cell_contribution(...)` and `adjacent_cell_contribution(...)` apply this
rule to one pair of basis functions on one pair of triangles. They return
`(vec_part - scl_part)` before the multiplication by `-iωμ0`. The assembly uses
the same rule for all basis functions on a pair at once.

---

## 6. How EFIE Assembly Uses It

A basis function is affine on a triangle, so its value at one point `r0` and its
divergence describe it completely:

```math
\mathbf{f}(\mathbf{r}) = \mathbf{f}(\mathbf{r}_0)
+ \tfrac{1}{2}(\nabla\cdot\mathbf{f})\,(\mathbf{r}-\mathbf{r}_0).
```

On a mesh without junctions, up to nine entries share a pair of triangles. They all
follow from eight numbers, the integrals of the Green function over the pair with the
weights

```math
1,\qquad \mathbf{r}-\mathbf{r}_0,\qquad \mathbf{r}'-\mathbf{s}_0,\qquad
(\mathbf{r}-\mathbf{r}_0)\cdot(\mathbf{r}'-\mathbf{s}_0),
```

where `r0` lies on the test triangle and `s0` on the source triangle.
`_efie_pair_moments` computes them with one of two rules:

1. Close pairs, selected by `_near_panels`, use `_close_moments`.
2. Remaining pairs use product quadrature with the full Green function.

`_moment_entry` turns the eight numbers into the part of one entry. Dense, ACA,
MLFMA near-field and preconditioner matrices evaluate each pair for all their entries
at once. They add the parts of an entry in the same order, so their entries agree to
the last bit.

Final scaling is applied after accumulation:

```math
Z_{mn} = -i\,\omega\mu_0\,(\text{accumulated }(\text{vec}-\text{scl})).
```

with `omega_mu0 = k * eta0`.

`EFIEApplyCache` also keeps the list of triangles that share an edge, in compact
rows with one `offsets` and one `neighbors` vector. Its size grows with the
number of triangles. The rule above does not need this list.

---

## 7. Accuracy

The table shows the relative error of the radar cross section of a conducting
sphere of radius `a` against the Mie series, over all directions. The faceted
sphere has the volume of the true one, and `quad_order` is 3.

| Triangles | Unknowns | `ka = 1` | `ka = 2.2` |
|---:|---:|---:|---:|
| 80 | 120 | 0.18 % | 1.8 % |
| 320 | 480 | 0.018 % | 0.18 % |
| 1280 | 1920 | 0.007 % | 0.019 % |

---

## 8. Practical Verification Checks

A minimal self-consistency workflow is:

```julia
using DiffMoM, LinearAlgebra

mesh = make_rect_plate(0.1, 0.1, 4, 4)
rwg = build_rwg(mesh)
k = 2π / 0.1

# Dense EFIE build should complete with finite values
Z = assemble_Z_efie(mesh, rwg, k; mesh_precheck=false)
@assert all(isfinite, real.(Z))
@assert all(isfinite, imag.(Z))

# The matrix of real basis functions is symmetric to the last bit
@assert Z == transpose(Z)
```

For package-level regression, use:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

---

## 9. Code Mapping

| Concept | Source | Function |
|---|---|---|
| Full free-space kernel | `src/basis/Greens.jl` | `greens` |
| Smooth split kernel | `src/basis/Greens.jl` | `greens_smooth` |
| Analytical `∫ 1/R` over triangle | `src/assembly/SingularIntegrals.jl` | `analytical_integral_1overR` |
| Integrals over a close pair | `src/assembly/SingularIntegrals.jl` | `_close_moments` |
| Source integrals of a damped wave | `src/assembly/SingularIntegrals.jl` | `_decaying_source_integrals` |
| Entry of two basis functions from these integrals | `src/assembly/SingularIntegrals.jl` | `_moment_entry` |
| The same for one pair of basis functions | `src/assembly/SingularIntegrals.jl` | `self_cell_contribution`, `adjacent_cell_contribution` |
| Selection of close pairs | `src/assembly/EFIE.jl` | `_near_panels`, `_efie_pair_moments` |
| Top-level dense EFIE assembly | `src/assembly/EFIE.jl` | `assemble_Z_efie` |

---

## 10. Exercises

1. Numerically verify `greens_smooth(r, rp, k)` approaches `-im*k/(4π)` as `|r-rp| -> 0`.
2. For a fixed triangle and point `P`, compare `analytical_integral_1overR` against high-order numerical integration with `P` slightly off-plane.
3. Measure how EFIE matrix entries change when increasing `quad_order` from `3` to `7` on a small mesh.

---

## 11. Chapter Checklist

- [ ] Explain why `1/R` needs special handling for self and adjacent terms.
- [ ] Derive and interpret `G = G_smooth + 1/(4πR)`.
- [ ] Map `analytical_integral_1overR` inputs to triangle geometry.
- [ ] Derive the first moment of `1/R` from the divergence theorem.
- [ ] Explain why the outer rule cuts the test triangle along the source edges.
- [ ] Locate the rules in `_efie_pair_moments` and the sphere test in `_near_panels`.
- [ ] Derive the nine entries of a pair of triangles from its eight integrals.
- [ ] Explain why each pair of triangles needs one value for all basis functions.

---

## 12. Further Reading

- Graglia, R. D. (1993). *On the numerical integration of the linear shape functions times the 3-D Green's function or its gradient on a plane triangle*. IEEE Transactions on Antennas and Propagation, 41(10), 1448–1455.
- Khayat, M. A., & Wilton, D. R. (2005). *Numerical evaluation of singular and near-singular potential integrals*. IEEE Transactions on Antennas and Propagation, 53(10), 3180–3190.
- Gibson, W. C. *The Method of Moments in Electromagnetics* (singular-integral treatment chapters).

---

*Next: [Conditioning and Preconditioning](05-conditioning-preconditioning.md) covers system conditioning diagnostics and solver preconditioning pathways.*
