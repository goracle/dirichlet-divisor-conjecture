import DirichletDivisor.Sladkey.LamBound

set_option linter.style.whitespace false

/-!
# Sladkey: `Λ > 40` at every node of `A`, with no ratio hypotheses

`lam_gt_forty` (`LamBound`) needs `κ ≤ 12/25` and `m·o ≥ 50`, which on a spine come from the
entry ratio `400 p ≤ q`.  For a node of `A` (`m ≤ c·t`, `D ≤ 9·c·t`, `c ≤ 10⁻⁴`) neither is needed:
`γ = 1 + 1/(4 m o) ≤ 5/4` as soon as `m, o ≥ 1`, and `D ≤ 9·10⁻⁴ t`, `√m ≤ √t / 100` give
`4 γ D √m ≤ 4.5·10⁻⁵ · t √t`, so `Λ = t√t / (4 γ D √m) > 20000`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem lam_gt_forty_small (n : ℕ) (m o D t c : ℝ) (hm : 1 ≤ m) (ho : 1 ≤ o) (hD : 0 < D)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 10000) (hmt : m ≤ c * t)
    (hDt : D ≤ 9 * c * t) :
    40 < LamOf n m o D := by
  have hm0 : 0 < m := by linarith
  have ho0 : 0 < o := by linarith
  have hσ : 0 < Real.sqrt t := Real.sqrt_pos.2 ht
  have hσ2 : Real.sqrt t * Real.sqrt t = t := Real.mul_self_sqrt ht.le
  have hct : c * t ≤ 1 / 10000 * t := mul_le_mul_of_nonneg_right hc ht.le
  have hm' : m ≤ 1 / 10000 * t := by linarith
  have hD' : D ≤ 9 / 10000 * t := by nlinarith [hct, hDt]
  have hsn : Real.sqrt (n : ℝ) = t * Real.sqrt t := by
    have : (n : ℝ) = (t * Real.sqrt t) ^ 2 := by
      rw [ht3]; nlinarith [hσ2]
    rw [this, Real.sqrt_sq (by positivity)]
  have hsm : Real.sqrt m ≤ 1 / 100 * Real.sqrt t := by
    apply Real.sqrt_le_iff.2
    refine ⟨by positivity, ?_⟩
    nlinarith [hσ2]
  have hmo : 1 ≤ m * o := by nlinarith
  have hγ : 1 + 1 / (4 * m * o) ≤ 5 / 4 := by
    have : 1 / (4 * m * o) ≤ 1 / 4 :=
      one_div_le_one_div_of_le (by norm_num) (by nlinarith)
    linarith
  have hγ0 : 0 ≤ 1 + 1 / (4 * m * o) := by positivity
  unfold LamOf
  rw [hsn, lt_div_iff₀ (by positivity)]
  have key : (1 + 1 / (4 * m * o)) * D * Real.sqrt m ≤
      (5 / 4) * (9 / 10000 * t) * (1 / 100 * Real.sqrt t) := by
    gcongr
  nlinarith [key, mul_pos ht hσ]


/-- The same small-endpoint argument in the wider t/4000 window. -/
theorem lam_gt_forty_small_survival_wide
    (n : ℕ) (m o D t c : ℝ) (hm : 1 ≤ m) (ho : 1 ≤ o) (hD : 0 < D)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 3700)
    (hmt : m ≤ c * t) (hDt : D ≤ 9 * c * t) :
    40 < LamOf n m o D := by
  have hm0 : 0 < m := by linarith
  have ho0 : 0 < o := by linarith
  have hσ : 0 < Real.sqrt t := Real.sqrt_pos.2 ht
  have hσ2 : Real.sqrt t * Real.sqrt t = t := Real.mul_self_sqrt ht.le
  have hct : c * t ≤ 1 / 3700 * t := mul_le_mul_of_nonneg_right hc ht.le
  have hm' : m ≤ 1 / 3700 * t := by linarith
  have hD' : D ≤ 9 / 3700 * t := by nlinarith [hct, hDt]
  have hsn : Real.sqrt (n : ℝ) = t * Real.sqrt t := by
    have : (n : ℝ) = (t * Real.sqrt t) ^ 2 := by
      rw [ht3]
      nlinarith [hσ2]
    rw [this, Real.sqrt_sq (by positivity)]
  have hsm : Real.sqrt m ≤ 1 / 60 * Real.sqrt t := by
    apply Real.sqrt_le_iff.2
    refine ⟨by positivity, ?_⟩
    nlinarith [hσ2, hm']
  have hmo : 1 ≤ m * o := by nlinarith
  have hγ : 1 + 1 / (4 * m * o) ≤ 5 / 4 := by
    have : 1 / (4 * m * o) ≤ 1 / 4 :=
      one_div_le_one_div_of_le (by norm_num) (by nlinarith)
    linarith
  have hγ0 : 0 ≤ 1 + 1 / (4 * m * o) := by positivity
  unfold LamOf
  rw [hsn, lt_div_iff₀ (by positivity)]
  have key :
      (1 + 1 / (4 * m * o)) * D * Real.sqrt m ≤
        (5 / 4) * (9 / 3700 * t) * (1 / 60 * Real.sqrt t) := by
    gcongr
  nlinarith [key, mul_pos ht hσ]


end Sladkey
end DirichletDivisor
