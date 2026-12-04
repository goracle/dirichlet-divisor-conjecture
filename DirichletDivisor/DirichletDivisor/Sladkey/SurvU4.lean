import DirichletDivisor.Sladkey.EPlusMinus
import DirichletDivisor.Sladkey.EMinus

set_option linter.style.whitespace false

/-!
# Sladkey: survival test (a), `u₄ ≥ 1`  (`h0_proved` Prop. 3 (a))

`ε₁ ≤ 7.5 < z_T` with `z_T ≥ 9000`, where `z_T = T − 2√(pn)` and `T = (K+2p)√(n/D)` is the tangent
point.  Here the hypothesis `hz` is exactly `2√(pn) + 9000 ≤ T`.

* `u4_ge_one`  : `c₁ + 1 ≤ u₄raw`;
* `not_u4Left` : the code's first fallback test `u₄raw − c₁ ≤ 0` (in `stepCore`) does not fire.
-/

namespace DirichletDivisor
namespace Sladkey

theorem u4_ge_one (n : ℕ) (N2 : Node) (hD : 0 < N2.F.D)
    (he : eps1 n N2 ≤ 15 / 2)
    (hz : 2 * Real.sqrt ((N2.F.p : ℝ) * n) + 9000 ≤
      ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) :
    N2.c1 + 1 ≤ N2.u4Raw n := by
  obtain ⟨_, h2⟩ := u4Raw_bounds n N2 hD
  have h3 : ((N2.c1 : ℝ) + 1) < ((N2.u4Raw n : ℕ) : ℝ) := by
    unfold eps1 at he
    linarith
  have h4 : N2.c1 + 1 < N2.u4Raw n := by exact_mod_cast h3
  omega

theorem not_u4Left (n : ℕ) (N2 : Node) (hD : 0 < N2.F.D)
    (he : eps1 n N2 ≤ 15 / 2)
    (hz : 2 * Real.sqrt ((N2.F.p : ℝ) * n) + 9000 ≤
      ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) :
    ¬ ((N2.u4Raw n : ℤ) - N2.c1 ≤ 0) := by
  have h := u4_ge_one n N2 hD he hz
  omega


theorem u4_ge_one_wide (n : ℕ) (N2 : Node) (hD : 0 < N2.F.D)
    (he : eps1 n N2 ≤ 15 / 2)
    (hz : 2 * Real.sqrt ((N2.F.p : ℝ) * n) + 2000 ≤
      ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) :
    N2.c1 + 1 ≤ N2.u4Raw n := by
  obtain ⟨_, h2⟩ := u4Raw_bounds n N2 hD
  have h3 : ((N2.c1 : ℝ) + 1) < ((N2.u4Raw n : ℕ) : ℝ) := by
    unfold eps1 at he
    linarith
  have h4 : N2.c1 + 1 < N2.u4Raw n := by exact_mod_cast h3
  omega
end Sladkey
end DirichletDivisor
