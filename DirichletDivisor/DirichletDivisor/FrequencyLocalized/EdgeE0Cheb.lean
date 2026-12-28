module

public import DirichletDivisor.FrequencyLocalized.EdgeE0Series
public import DirichletDivisor.FrequencyLocalized.EdgePanelQuad

@[expose] public section

set_option linter.style.whitespace false

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- **Polylog dyadic-cell `e_0` evaluator**: `2θ ·` (composite Chebyshev panel quadrature on `[0,Y]`
with `P` panels of `n` nodes) approximates `e_0(σ,s)` within the exponential tail plus
`24 M 2^{-n} Y`, `M = exp(πσ·81/64 + 2πs·9/8)`. -/
theorem edgeE0_cheb_err (σ s Y : ℝ) (P n : ℕ) (hP : 0 < P) (hn : 0 < n) (hσ : 0 < σ) (hs : 0 < s)
    (hY : 0 < Y) (L0 : ℝ) (hL0 : 0 < L0) (hYP : Y / P ≤ L0) :
    ‖edgeEcoef σ s 0 - 2 * mordellTheta * compQuad σ s Y P n‖ ≤
      2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s * Y)) / (Real.pi * Real.sqrt 2 * s)) +
        2 * (12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * s * (L0 * (9 / 8))) *
          (1 / 2 : ℝ) ^ n * Y) := by
  rw [edgeE0_split σ s Y hσ hs hY.le]
  have h1 := edgeE0_tail_le σ s Y hσ.le hs hY.le
  have h2 := compQuad_err σ s Y P n hP hn hσ.le hs.le hY L0 hL0 hYP
  set A := ∫ y in (0 : ℝ)..Y, mordellNum σ s y
  set T := ∫ y in Set.Ioi Y, mordellNum σ s y
  set Q := compQuad σ s Y P n
  have e : (2 * mordellTheta * A + 2 * mordellTheta * T) - 2 * mordellTheta * Q =
      2 * mordellTheta * (A - Q) + 2 * mordellTheta * T := by ring
  rw [e]
  have hth : ‖2 * mordellTheta‖ = 2 := by rw [norm_mul, norm_mordellTheta_one]; simp
  have h3 : ‖2 * mordellTheta * (A - Q)‖ ≤ 2 * (12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * s * (L0 * (9 / 8))) *
          (1 / 2 : ℝ) ^ n * Y) := by
    rw [norm_mul, hth]; exact mul_le_mul_of_nonneg_left h2 (by norm_num)
  exact (norm_add_le _ _).trans (by linarith)

end ThreeTen
end DirichletDivisor
