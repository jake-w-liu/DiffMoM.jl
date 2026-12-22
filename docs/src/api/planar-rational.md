# Planar Rational Models

Shared-pole rational admittance models describe real, stable N-port
responses and export an equivalent linear SPICE subcircuit. See the
[planar formulation](../formulations/06-planar-spectral-mom.md) for
solver conventions and [Planar Networks and Outputs](planar-networks.md)
for native network and circuit APIs.

`planar_rational_passivity` reports the supplied frequency grid.
`planar_rational_certificate` checks sufficient global positive-real
conditions and, when needed, verifies a storage-energy inequality for
the original stored coefficients. A returned false certificate can
mean that the proof is inconclusive.

`planar_fit_rational` repairs a fit without a certificate. It compares two
passive models and returns the one closer to the data: the fitted residues
with added conductance, or residues whose pole terms are positive real one
by one. The second keeps the accuracy of high-Q and lossless responses. The
model records the conductance and capacitance changes and the resulting fit
error, and a warning tells when the repair costs much more than the fit.

The storage inequality follows the positive-real lemma in
[Boyd et al., section 2.7.2](https://stanford.edu/~boyd/lmibook/lmibook.pdf).
Potential crossing diagnostics follow the full Hamiltonian criterion in
[Semlyen and Gustavsen (2009)](https://doi.org/10.1109/TPWRD.2008.923406).
Numerical absence of a crossing alone cannot certify stored energy.
A Cholesky factorization in Float64 with a rigorous bound of its rounding
errors proves a clearly definite energy matrix, see
[Rump (2006)](https://doi.org/10.1007/s10543-006-0056-1). Exact integer
elimination decides the matrices that it leaves open.

```@docs
PlanarRationalModel
planar_fit_rational
planar_rational_eval
planar_write_spice
planar_rational_passivity
planar_rational_certificate
```
