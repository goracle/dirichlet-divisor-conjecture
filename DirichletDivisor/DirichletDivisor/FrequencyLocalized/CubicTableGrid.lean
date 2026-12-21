module

public import DirichletDivisor.FrequencyLocalized.CubicTableInterp

@[expose] public section

set_option linter.style.whitespace false

/-!
# Grid spacings for the cubic table (Hiary §4.4, WP C8)

If the grid spacings of `(β₁, β₂, β₃)` are `s/N, s/N², s/N³` (so the offset from the nearest
grid point satisfies `|δ_i| N^i ≤ s/2`), then `2π|δ₁k + δ₂k² + δ₃k³| ≤ 3π s` for `k < N`.
With `3π s ≤ 1/2` the interpolation error of `polyExpSum_interp_error` is at most
`N^{l+1} · 2 · (1/2)^D`.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- The offset polynomial `δ₁ X + δ₂ X² + δ₃ X³`. -/
noncomputable def cubicOffsetPoly (δ₁ δ₂ δ₃ : ℝ) : ℝ[X] :=
  Polynomial.C δ₁ * Polynomial.X + Polynomial.C δ₂ * Polynomial.X ^ 2 +
    Polynomial.C δ₃ * Polynomial.X ^ 3

theorem cubicOffsetPoly_eval (δ₁ δ₂ δ₃ x : ℝ) :
    (cubicOffsetPoly δ₁ δ₂ δ₃).eval x = δ₁ * x + δ₂ * x ^ 2 + δ₃ * x ^ 3 := by
  unfold cubicOffsetPoly
  simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_pow,
    Polynomial.eval_X]

theorem cubicOffset_phase_le (N : ℕ) (s δ₁ δ₂ δ₃ : ℝ)
    (h1 : |δ₁| * (N : ℝ) ≤ s / 2) (h2 : |δ₂| * (N : ℝ) ^ 2 ≤ s / 2)
    (h3 : |δ₃| * (N : ℝ) ^ 3 ≤ s / 2) :
    ∀ k ∈ Finset.range N,
      2 * Real.pi * |(cubicOffsetPoly δ₁ δ₂ δ₃).eval (k : ℝ)| ≤ 3 * Real.pi * s := by
  intro k hk
  have hkN : (k : ℝ) ≤ (N : ℝ) := by exact_mod_cast (Finset.mem_range.mp hk).le
  have hk0 : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
  rw [cubicOffsetPoly_eval]
  have a1 : |δ₁ * (k : ℝ)| ≤ s / 2 := by
    rw [abs_mul, abs_of_nonneg hk0]
    exact le_trans (mul_le_mul_of_nonneg_left hkN (abs_nonneg _)) h1
  have a2 : |δ₂ * (k : ℝ) ^ 2| ≤ s / 2 := by
    rw [abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ (k : ℝ) ^ 2)]
    exact le_trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hk0 hkN 2) (abs_nonneg _)) h2
  have a3 : |δ₃ * (k : ℝ) ^ 3| ≤ s / 2 := by
    rw [abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ (k : ℝ) ^ 3)]
    exact le_trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hk0 hkN 3) (abs_nonneg _)) h3
  have hsum : |δ₁ * (k : ℝ) + δ₂ * (k : ℝ) ^ 2 + δ₃ * (k : ℝ) ^ 3| ≤ 3 * s / 2 := by
    have := abs_add_three (δ₁ * (k : ℝ)) (δ₂ * (k : ℝ) ^ 2) (δ₃ * (k : ℝ) ^ 3)
    linarith
  calc 2 * Real.pi * |δ₁ * (k : ℝ) + δ₂ * (k : ℝ) ^ 2 + δ₃ * (k : ℝ) ^ 3|
      ≤ 2 * Real.pi * (3 * s / 2) :=
        mul_le_mul_of_nonneg_left hsum (by positivity)
    _ = 3 * Real.pi * s := by ring

/-- **Grid interpolation error.**  With offsets inside the grid cells and `3π s ≤ 1/2`, the
interpolation of `∑ k^l e(P(k))` from the grid polynomial `P₀` has error at most
`2 N^{l+1} (1/2)^D`. -/
theorem polyExpSum_grid_interp_error (N l D : ℕ) (P₀ : ℝ[X]) (s δ₁ δ₂ δ₃ : ℝ)
    (hs : 3 * Real.pi * s ≤ 1 / 2)
    (h1 : |δ₁| * (N : ℝ) ≤ s / 2) (h2 : |δ₂| * (N : ℝ) ^ 2 ≤ s / 2)
    (h3 : |δ₃| * (N : ℝ) ^ 3 ≤ s / 2) :
    ‖polyExpSum N l (P₀ + cubicOffsetPoly δ₁ δ₂ δ₃) -
        polyInterpApprox N l D P₀ (cubicOffsetPoly δ₁ δ₂ δ₃)‖ ≤
      2 * (N : ℝ) ^ (l + 1) * (1 / 2) ^ D := by
  have hρ : 3 * Real.pi * s / (D.succ : ℝ) ≤ 1 / 2 := by
    have hD : (1 : ℝ) ≤ (D.succ : ℝ) := by
      exact_mod_cast Nat.succ_pos D
    rcases le_or_gt 0 (3 * Real.pi * s) with h | h
    · calc 3 * Real.pi * s / (D.succ : ℝ) ≤ 3 * Real.pi * s / 1 :=
            div_le_div_of_nonneg_left h one_pos hD
        _ ≤ 1 / 2 := by simpa using hs
    · have : 3 * Real.pi * s / (D.succ : ℝ) ≤ 0 :=
        div_nonpos_of_nonpos_of_nonneg h.le (by positivity)
      linarith
  have herr := polyExpSum_interp_error N l D P₀ (cubicOffsetPoly δ₁ δ₂ δ₃) (3 * Real.pi * s)
    hρ (cubicOffset_phase_le N s δ₁ δ₂ δ₃ h1 h2 h3)
  refine le_trans herr ?_
  rcases Nat.eq_zero_or_pos N with hN | hN
  · subst hN
    simp
  · have hρ0 : 0 ≤ 3 * Real.pi * s :=
      le_trans (by positivity)
        (cubicOffset_phase_le N s δ₁ δ₂ δ₃ h1 h2 h3 0 (Finset.mem_range.mpr hN))
    have hpow : (3 * Real.pi * s) ^ D ≤ (1 / 2) ^ D := pow_le_pow_left₀ hρ0 hs D
    have hfac : (1 : ℝ) ≤ (D.factorial : ℝ) := Nat.one_le_cast.mpr (Nat.factorial_pos D)
    have hdiv : (3 * Real.pi * s) ^ D / (D.factorial : ℝ) ≤ (1 / 2) ^ D :=
      le_trans (div_le_self (pow_nonneg hρ0 D) hfac) hpow
    calc (N : ℝ) ^ (l + 1) * ((3 * Real.pi * s) ^ D / (D.factorial : ℝ) * 2)
        ≤ (N : ℝ) ^ (l + 1) * ((1 / 2) ^ D * 2) :=
          mul_le_mul_of_nonneg_left (by linarith) (by positivity)
      _ = 2 * (N : ℝ) ^ (l + 1) * (1 / 2) ^ D := by ring

end ThreeTen
end DirichletDivisor
