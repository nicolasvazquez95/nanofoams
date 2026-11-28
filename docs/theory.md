# Theory

This page summarises the method of Soyarslan et al. (2018), following the
presentation of the thesis that this package grew out of.

## Gaussian random field

Cahn (1965) showed that the composition field of a spinodally decomposed alloy
is well approximated by a superposition of waves of fixed wavelength and random
direction. Soyarslan et al. use the truncated series

\[
f(\mathbf{x}) = \sqrt{\frac{2}{N}} \sum_{i=1}^{N} \cos\left(\mathbf{q}_i \cdot \mathbf{x} + \varphi_i\right),
\]

with \(N\) waves, all of the same wave number \(|\mathbf{q}_i| = q_0\), and phases
\(\varphi_i\) uniform in \([-\pi, \pi)\). For large \(N\), \(f\) is a Gaussian
random field with \(\langle f\rangle = 0\), \(\langle f^2\rangle = 1\) and
two-point correlation

\[
C_2(r) = \langle f(\mathbf{x}_1) f(\mathbf{x}_2)\rangle = \frac{\sin(q_0 r)}{q_0 r},
\qquad r = |\mathbf{x}_1 - \mathbf{x}_2|.
\]

## Level cut

The two phases are separated by a threshold \(\xi\):

\[
\mathbf{x} \in \text{solid} \iff f(\mathbf{x}) < \xi, \qquad
\mathbf{x} \in \text{pore} \iff f(\mathbf{x}) \ge \xi .
\]

Since \(f(\mathbf{x})\) is a standard normal variable, the solid volume fraction
\(\phi_B\) fixes the threshold:

\[
\xi = \sqrt{2}\,\operatorname{erf}^{-1}(2\phi_B - 1).
\]

## Periodicity

A box of side \(a\) is periodic if every wave vector is a reciprocal-lattice
vector of the box,

\[
\mathbf{q} = \frac{2\pi}{a}(h, k, l), \qquad h, k, l \in \mathbb{Z},
\]

and a constant \(|\mathbf{q}| = q_0\) means a constant

\[
H^2 = h^2 + k^2 + l^2, \qquad q_0 = \frac{2\pi H}{a}.
\]

The admissible directions are all integer vectors on the sphere of radius
\(H\). Since \(\mathbf{q}\) and \(-\mathbf{q}\) give the same waves when the
phases are uniform, only one vector of each pair is kept
([`miller_indices`][nanofoams.miller_indices]). Not every integer is a sum of three
squares (\(H^2 = 7, 15, 23, 28, \dots\) are not), and the number of directions
grows irregularly with \(H^2\): 48 for \(H^2 = 54\), 96 for \(H^2 = 161\). The
\(N\) waves are split evenly among the directions, \(N\) being rounded down to a
multiple of their number.

In `nanofoams` the box is a whole number of unit cells, and the field period can
be the whole box or a divisor of it (`period_cells`).

## Characteristic lengths

The first maximum of \(C_2\) gives the mean distance between neighbouring
ligament centres,

\[
\tilde{L} = 1.23\,\frac{2\pi}{q_0} = 1.23\,\frac{a}{H},
\]

and Soyarslan et al. fit the mean ligament diameter as

\[
L = \frac{a}{H}\left(0.53\,\phi_B + 0.41\right).
\]

## Morphology

For a level-cut Gaussian field the interface statistics have closed forms (they
follow from the expected Lipschitz-Killing curvatures of excursion sets; Adler &
Taylor, 2007). With \(S\) per unit total volume and curvatures averaged over the
interface:

| quantity | expression | Soyarslan eq. |
|---|---|---|
| surface density | \(S = \dfrac{2 q_0}{\pi\sqrt{3}}\, e^{-\xi^2/2}\) | 12 |
| per solid volume | \(S_B = S / \phi_B\) | 13 |
| Gaussian curvature | \(\langle \kappa_g\rangle = \dfrac{q_0^2}{6}(\xi^2 - 1)\) | 14 |
| mean curvature | \(\langle \kappa_m\rangle = -\dfrac{\xi q_0}{2}\sqrt{\dfrac{\pi}{6}}\) | 14 |
| genus density | \(G_V = \dfrac{q_0^3}{12\sqrt{3}\,\pi^2}(1 - \xi^2)\, e^{-\xi^2/2}\) | 15 |
| scaled genus | \(G_V \tilde{L}^3 = \dfrac{2\pi\,1.23^3}{3\sqrt{3}}(1 - \xi^2)\, e^{-\xi^2/2}\) | 16 |
| reduced genus | \(G_V S^{-3} = \dfrac{\pi}{32}(1 - \xi^2)\, e^{\xi^2}\) | from 12, 15 |

The mean curvature is positive for a convex solid, so \(\langle\kappa_m\rangle > 0\)
for \(\phi_B < 1/2\). The reduced genus \(G_V S^{-3}\) is the quantity measured by
Guillotte et al. (2019) on molecular-dynamics foams.

These predictions are available as
[`nanofoams.predict(params)`][nanofoams.predict] or `foam.morphology`.

## Percolation

The Gaussian curvature and the genus change sign at \(|\xi| = 1\), that is at
\(\phi_B \approx 0.159\) and \(\phi_B \approx 0.841\). Below the first value the
solid breaks into isolated clusters; above the second the pores become isolated
voids. Between them both phases percolate.

## References

- C. Soyarslan, S. Bargmann, M. Pradas, J. Weissmüller,
  *3D stochastic bicontinuous microstructures: Generation, topology and
  elasticity*, Acta Mater. 149 (2018) 326-340,
  [doi:10.1016/j.actamat.2018.01.005](https://doi.org/10.1016/j.actamat.2018.01.005).
- J. W. Cahn, *Phase separation by spinodal decomposition in isotropic systems*,
  J. Chem. Phys. 42 (1965) 93-99.
- R. J. Adler, J. E. Taylor, *Random Fields and Geometry*, Springer (2007).
- M. Guillotte, J. Godet, L. Pizzagalli, *A fully molecular dynamics-based method
  for modeling nanoporous gold*, Comput. Mater. Sci. 161 (2019) 135-142,
  [doi:10.1016/j.commatsci.2019.01.042](https://doi.org/10.1016/j.commatsci.2019.01.042).
