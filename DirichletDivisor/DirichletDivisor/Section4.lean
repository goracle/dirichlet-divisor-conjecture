import DirichletDivisor.ChebCoeff
import DirichletDivisor.Endpoint
import DirichletDivisor.Quad8
import DirichletDivisor.QuadFull
import DirichletDivisor.QuadUniform
import DirichletDivisor.QuadGeneric
import DirichletDivisor.QuadJH
import DirichletDivisor.QuadVk
import DirichletDivisor.QuadPerturb

/-! # §4 aggregator

Imports every file of the §4 (uniform quadrature) development so that `lake build` of
`Final` checks them.

* Fourier transform: `Endpoint`, `Quad8`, `QuadFull` (`quad_full`), `QuadUniform`
  (`quad_full_uniform`, `J = ⌈8(A+6) log N⌉` equal panels).
* Generic analytic amplitude: `QuadGeneric` (`gInt_interior`).
* Main term `J_H`: `QuadJH` (`hInt_full`, `phiJH_bound`, `JH_quad`).
* Local weights `V(k)`: `QuadVk` (`hInt_partial`, `Vk_quad`, `hInt_cap_case`, `hInt_tail_zero`).
* `E_GL`: `QuadPerturb` (`composite_perturb_bound`, `weight_enclosure`, `egl_numeric`).
* `ChebCoeff`: Chebyshev coefficient helpers.

Inputs not formalized: existence of the Gauss–Legendre `PosRule (2p-1)` (standard), Markov's
inequality, Sturm/bisection isolation, and the interval-arithmetic bit-precision claims.
-/
