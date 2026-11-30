import DirichletDivisor.Sladkey.Prop6Final

set_option linter.style.whitespace false

/-!
# Sladkey: `Λ > 40`  (`h1_removed` §4)

`c ≤ 10⁻⁴` (`m ≤ c·t`, `t = n^(1/3)`), `κ ≤ 0.48` (`D ≤ (12/25)·√(n/D)`) and `m·o ≥ 50`
(`γ ≤ 1.005`) give `Λ = √n/(4γ D √m) > 40`.  Stated with `t³ = n`, no `rpow`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem lam_gt_forty (n : ℕ) (m o D t : ℝ) (hm : 0 < m) (ho : 0 < o) (hD : 0 < D) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hmt : m ≤ 1 / 10000 * t) (hmo : 50 ≤ m * o)
    (hk : D ≤ (12 / 25 : ℝ) * Real.sqrt ((n : ℝ) / D)) :
    40 < LamOf n m o D := by
  have hσ : 0 < Real.sqrt t := Real.sqrt_pos.2 ht
  have hσ2 : Real.sqrt t * Real.sqrt t = t := Real.mul_self_sqrt ht.le
  have hsn : Real.sqrt (n : ℝ) = t * Real.sqrt t := by
    have : (n : ℝ) = (t * Real.sqrt t) ^ 2 := by
      rw [ht3]; nlinarith [hσ2]
    rw [this, Real.sqrt_sq (by positivity)]
  have hsm : Real.sqrt m ≤ 1 / 100 * Real.sqrt t := by
    apply Real.sqrt_le_iff.2
    refine ⟨by positivity, ?_⟩
    nlinarith [hσ2]
  have hD3 : D ^ 3 ≤ (144 / 625 : ℝ) * t ^ 3 := by
    have hnD : 0 < (n : ℝ) := by rw [ht3]; positivity
    have h0 : 0 ≤ Real.sqrt ((n : ℝ) / D) := Real.sqrt_nonneg _
    have h1 : D ^ 2 ≤ ((12 / 25 : ℝ) * Real.sqrt ((n : ℝ) / D)) ^ 2 :=
      pow_le_pow_left₀ hD.le hk 2
    have h2 : ((12 / 25 : ℝ) * Real.sqrt ((n : ℝ) / D)) ^ 2 = (144 / 625 : ℝ) * ((n : ℝ) / D) := by
      rw [mul_pow, Real.sq_sqrt (by positivity)]; norm_num
    rw [h2] at h1
    have h3 : D ^ 2 * D ≤ (144 / 625 : ℝ) * (n : ℝ) := by
      have := mul_le_mul_of_nonneg_right h1 hD.le
      have e : (144 / 625 : ℝ) * ((n : ℝ) / D) * D = (144 / 625 : ℝ) * (n : ℝ) := by
        field_simp
      linarith
    rw [ht3] at h3
    nlinarith [h3]
  have hDt : D ≤ 6132 / 10000 * t := by
    by_contra h
    push_neg at h
    have hp : 0 < D ^ 2 + 6132 / 10000 * t * D + (6132 / 10000 * t) ^ 2 := by positivity
    nlinarith [mul_pos (sub_pos.2 h) hp, pow_pos ht 3]
  have hγ : 1 + 1 / (4 * m * o) ≤ 1005 / 1000 := by
    have : 1 / (4 * m * o) ≤ 1 / 200 :=
      one_div_le_one_div_of_le (by norm_num) (by nlinarith)
    linarith
  have hγ0 : 0 ≤ 1 + 1 / (4 * m * o) := by positivity
  unfold LamOf
  rw [hsn, lt_div_iff₀ (by positivity)]
  have key : (1 + 1 / (4 * m * o)) * D * Real.sqrt m ≤
      (1005 / 1000) * (6132 / 10000 * t) * (1 / 100 * Real.sqrt t) := by
    gcongr
  nlinarith [key, mul_pos ht hσ]

end Sladkey
end DirichletDivisor
