import DirichletDivisor.FrequencyLocalized.EdgeQuadPolylog

/-!
# `mordellNmax` is linear in `lgu δ + lgu σ`

For `0 < σ ≤ 1`, `0 < δ`: `mordellNmax σ δ ≤ C (lgu δ + lgu σ + 1)` with an explicit constant.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem log_one_div_le_lgu (δ : ℝ) : Real.log (1 / δ) ≤ lgu δ := log_le_max_logb _

/-- `log(c·x/δ)` clipped at zero, with `x` measured through its own log. -/
theorem log_cdiv_le (c x δ : ℝ) (hc : 0 < c) (hx : 0 < x) (hδ : 0 < δ) :
    max 0 (Real.log (c * x / δ)) ≤ c + max 0 (Real.log x) + lgu δ := by
  have e : c * x / δ = c * x * (1 / δ) := by ring
  have hlc : Real.log c ≤ c := by have := Real.log_le_sub_one_of_pos hc; linarith
  have h1 : Real.log (c * x / δ) = Real.log c + Real.log x + Real.log (1 / δ) := by
    rw [e, Real.log_mul (by positivity) (by positivity), Real.log_mul hc.ne' hx.ne']
  have h2 := log_one_div_le_lgu δ
  have h3 : Real.log x ≤ max 0 (Real.log x) := le_max_right _ _
  have h4 := lgu_nonneg δ
  have h5 : 0 ≤ max 0 (Real.log x) := le_max_left _ _
  refine max_le (by linarith) (by linarith)

theorem log_inv_sqrt_le (σ : ℝ) (hσ : 0 < σ) : max 0 (Real.log (1 / Real.sqrt σ)) ≤ lgu σ / 2 := by
  have hs := Real.sqrt_pos.2 hσ
  have h : Real.log (1 / Real.sqrt σ) = Real.log (1 / σ) / 2 := by
    rw [show (1 : ℝ) / Real.sqrt σ = (1 / σ) ^ ((1 : ℝ) / 2) by
      rw [Real.sqrt_eq_rpow, one_div σ, Real.inv_rpow hσ.le]; simp]
    rw [Real.log_rpow (by positivity)]; ring
  have := log_one_div_le_lgu σ
  have := lgu_nonneg σ
  rw [h]; refine max_le (by linarith) (by linarith)

theorem c0_le : 15 * (112 / Real.pi) ≤ 560 := by
  have := Real.pi_gt_three
  rw [show 15 * (112 / Real.pi) = 1680 / Real.pi by ring, div_le_iff₀ (by linarith)]; nlinarith

theorem logA (δ y : ℝ) (hδ : 0 < δ) (hy : 1 ≤ y) :
    max 0 (Real.log (15 * (112 / Real.pi) / (3 * (δ / y) / 8))) ≤ 1500 + y + lgu δ := by
  have hp := Real.pi_gt_three
  have e : 15 * (112 / Real.pi) / (3 * (δ / y) / 8) = (15 * (112 / Real.pi) * (8 / 3) * y) / δ := by
    field_simp
  rw [e]
  have h := log_cdiv_le (15 * (112 / Real.pi) * (8 / 3)) y δ (by positivity) (by linarith) hδ
  have hy' : max 0 (Real.log y) ≤ y := max_le (by linarith) (by
    have := Real.log_le_sub_one_of_pos (by linarith : 0 < y); linarith)
  have := c0_le
  linarith

theorem logA1 (δ : ℝ) (hδ : 0 < δ) :
    max 0 (Real.log (15 * (112 / Real.pi) / δ)) ≤ 560 + lgu δ := by
  have h := log_cdiv_le (15 * (112 / Real.pi)) 1 δ (by positivity) one_pos hδ
  simp only [mul_one, Real.log_one, max_self, add_zero] at h
  have := c0_le
  linarith

theorem logA8 (δ : ℝ) (hδ : 0 < δ) :
    max 0 (Real.log (15 * (112 / Real.pi) / (3 * δ / 8))) ≤ 1500 + 1 + lgu δ := by
  have := logA δ 1 hδ le_rfl
  simpa using this

theorem logB (δ σ y : ℝ) (hδ : 0 < δ) (hσ : 0 < σ) (hy : 1 ≤ y) :
    max 0 (Real.log (12 / ((δ / y) * Real.sqrt σ))) ≤ 12 + y + lgu σ / 2 + lgu δ := by
  have hs := Real.sqrt_pos.2 hσ
  have e : 12 / ((δ / y) * Real.sqrt σ) = (12 * (y * (1 / Real.sqrt σ))) / δ := by
    field_simp
  rw [e]
  have h := log_cdiv_le 12 (y * (1 / Real.sqrt σ)) δ (by norm_num) (by positivity) hδ
  have hlog : Real.log (y * (1 / Real.sqrt σ)) = Real.log y + Real.log (1 / Real.sqrt σ) :=
    Real.log_mul (by linarith) (by positivity)
  have hy' : Real.log y ≤ y := by
    have := Real.log_le_sub_one_of_pos (by linarith : 0 < y); linarith
  have h2 := log_inv_sqrt_le σ hσ
  have h3 : max 0 (Real.log (y * (1 / Real.sqrt σ))) ≤ y + lgu σ / 2 := by
    refine max_le (by linarith [lgu_nonneg σ]) ?_
    rw [hlog]; linarith [le_max_right 0 (Real.log (1 / Real.sqrt σ))]
  linarith

theorem logC (δ σ : ℝ) (hδ : 0 < δ) (hσ : 0 < σ) :
    max 0 (Real.log (4 / (Real.pi * edgeA σ * (Real.sqrt 2 - 1 / 2) * δ)) / Real.log (5 / 3)) ≤
      3 * (30 + lgu σ / 2 + lgu δ) := by
  have hs := Real.sqrt_pos.2 hσ
  have hp := Real.pi_gt_three
  have h2 : (1.414 : ℝ) < Real.sqrt 2 := by rw [Real.lt_sqrt (by norm_num)]; norm_num
  have hq : 0 < Real.sqrt 2 - 1 / 2 := by linarith
  have e : 4 / (Real.pi * edgeA σ * (Real.sqrt 2 - 1 / 2) * δ) =
      ((64 / (Real.pi * (Real.sqrt 2 - 1 / 2))) * (1 / Real.sqrt σ)) / δ := by
    unfold edgeA; field_simp; ring
  have hc : 64 / (Real.pi * (Real.sqrt 2 - 1 / 2)) ≤ 30 := by
    rw [div_le_iff₀ (by positivity)]; nlinarith
  have hl53 : (2 : ℝ) / 5 ≤ Real.log (5 / 3) := by
    have := Real.one_sub_inv_le_log_of_pos (show (0:ℝ) < 5 / 3 by norm_num)
    norm_num at this; linarith
  have h := log_cdiv_le (64 / (Real.pi * (Real.sqrt 2 - 1 / 2))) (1 / Real.sqrt σ) δ (by positivity)
    (by positivity) hδ
  have h3 := log_inv_sqrt_le σ hσ
  rw [e]
  have hnum : Real.log (64 / (Real.pi * (Real.sqrt 2 - 1 / 2)) * (1 / Real.sqrt σ) / δ) ≤
      30 + lgu σ / 2 + lgu δ := by
    refine le_trans (le_max_right 0 _) (h.trans ?_); linarith
  have hl0 : 0 < Real.log (5 / 3) := by linarith
  refine max_le (by linarith [lgu_nonneg σ, lgu_nonneg δ]) ?_
  rw [div_le_iff₀ hl0]
  have h0 : 0 ≤ 30 + lgu σ / 2 + lgu δ := by linarith [lgu_nonneg σ, lgu_nonneg δ]
  nlinarith

theorem logb_c_div_le (c δ : ℝ) (hc : 1 ≤ c) (hδ : 0 < δ) :
    max 0 (Real.logb 2 (c / δ)) ≤ 2 * c + lgu δ := by
  have e : c / δ = c * (1 / δ) := by ring
  rw [e, Real.logb_mul (by positivity) (by positivity)]
  have h1 := logb_two_le_two_mul c (by linarith)
  have h2 : Real.logb 2 (1 / δ) ≤ lgu δ := le_max_right _ _
  have h3 : 0 ≤ Real.logb 2 c := Real.logb_nonneg (by norm_num) hc
  exact max_le (by linarith [lgu_nonneg δ]) (by linarith)

theorem poleCn_le_w (δ : ℝ) (hδ : 0 < δ) : (poleCn δ : ℝ) ≤ 2882 + lgu δ := by
  refine (poleCn_le δ).trans ?_
  have := logb_c_div_le 1440 δ (by norm_num) hδ
  have e : 1 / (δ / 1440) = 1440 / δ := by field_simp
  rw [e]; linarith

/-- **`mordellNmax` is linear in `lgu δ + lgu σ`.** -/
theorem mordellNmax_le_w (σ δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hδ : 0 < δ) :
    (mordellNmax σ δ : ℝ) ≤ 200000 * (lgu δ + lgu σ + 1) := by
  refine (mordellNmax_le σ δ hσ hδ).trans ?_
  have hD := lgu_nonneg δ
  have hS := lgu_nonneg σ
  have a1 := logA1 δ hδ
  have a8 := logA8 δ hδ
  have b1 : max 0 (Real.log (12 / (δ * Real.sqrt σ))) ≤ 12 + 1 + lgu σ / 2 + lgu δ := by
    have := logB δ σ 1 hδ hσ le_rfl
    simpa using this
  have cb := logb_c_div_le 768 δ (by norm_num) hδ
  have cc := logC δ σ hδ hσ
  have hP := poleCn_le_w δ hδ
  have hP1 : (1 : ℝ) ≤ poleCn δ := poleCn_pos' δ
  have a8P := logA δ (2 * (poleCn δ : ℝ) + 1) hδ (by linarith)
  have bP := logB δ σ (2 * (poleCn δ : ℝ) + 1) hδ hσ (by linarith)
  have hN := edgeNstarBound_le_w σ δ hσ hσ1 hδ
  unfold poleSelBound
  nlinarith

end ThreeTen
end DirichletDivisor
