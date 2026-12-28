import DirichletDivisor.FrequencyLocalized.EdgeQuadStar
import DirichletDivisor.FrequencyLocalized.MordellOps

/-!
# The uniform edge quadrature factor is polynomial in `log(1/δ), log(1/σ)`

With `u = max 0 (logb 2 (1/δ))`, `v = max 0 (logb 2 (1/σ))`, `w = u + v`: for `σ ≤ 1/2`,
`edgeQuadStar σ δ ≤ 100 (w + 600)²`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem logb_two_le_two_mul (y : ℝ) (hy : 0 < y) : Real.logb 2 y ≤ 2 * y := by
  have h1 : Real.log y ≤ y - 1 := Real.log_le_sub_one_of_pos hy
  have h2 : (1 / 2 : ℝ) ≤ Real.log 2 := by have := Real.log_two_gt_d9; linarith
  unfold Real.logb
  rw [div_le_iff₀ (by linarith)]
  nlinarith [Real.log_nonneg (show (1:ℝ) ≤ 2 by norm_num)]

theorem log_le_max_logb (x : ℝ) : Real.log x ≤ max 0 (Real.logb 2 x) := by
  by_cases hx : Real.log x ≤ 0
  · exact hx.trans (le_max_left _ _)
  · refine le_trans ?_ (le_max_right _ _)
    have h2 : Real.log 2 ≤ 1 := by have := Real.log_two_lt_d9; linarith
    have h0 : 0 < Real.log 2 := Real.log_pos (by norm_num)
    unfold Real.logb
    rw [le_div_iff₀ h0]
    nlinarith [not_le.1 hx]

/-- `logb 2 (1/δ)`, clipped at zero. -/
noncomputable def lgu (δ : ℝ) : ℝ := max 0 (Real.logb 2 (1 / δ))

theorem lgu_nonneg (δ : ℝ) : 0 ≤ lgu δ := le_max_left _ _

/-- `logb` of a product `2^k · (1/δ) · (1/√σ)` -/
theorem logb_prod_le (δ σ : ℝ) (k : ℝ) (hδ : 0 < δ) (hσ : 0 < σ) :
    Real.logb 2 (2 ^ k / (δ * Real.sqrt σ)) ≤ k + lgu δ + lgu σ / 2 := by
  have hs := Real.sqrt_pos.2 hσ
  have e1 : 2 ^ k / (δ * Real.sqrt σ) = 2 ^ k * (1 / δ) * (1 / Real.sqrt σ) := by field_simp
  rw [e1, Real.logb_mul (by positivity) (by positivity), Real.logb_mul (by positivity) (by positivity),
    Real.logb_rpow (by norm_num) (by norm_num)]
  have h1 : Real.logb 2 (1 / δ) ≤ lgu δ := le_max_right _ _
  have h2 : Real.logb 2 (1 / Real.sqrt σ) ≤ lgu σ / 2 := by
    have : Real.logb 2 (1 / Real.sqrt σ) = Real.logb 2 (1 / σ) / 2 := by
      rw [show (1 : ℝ) / Real.sqrt σ = (1 / σ) ^ ((1 : ℝ) / 2) by
        rw [Real.sqrt_eq_rpow, one_div σ, Real.inv_rpow hσ.le]; simp]
      rw [Real.logb_rpow_eq_mul_logb_of_pos (by positivity)]; ring
    rw [this]
    have : Real.logb 2 (1 / σ) ≤ lgu σ := le_max_right _ _
    linarith
  linarith

theorem edgeNstarBound_le_w (σ δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hδ : 0 < δ) :
    edgeNstarBound σ δ ≤ lgu δ + lgu σ + 14 := by
  unfold edgeNstarBound
  have hs := Real.sqrt_pos.2 hσ
  have hs1 : Real.sqrt σ ≤ 1 := by rw [Real.sqrt_le_one]; exact hσ1
  have harg : 1 / (δ / (48 * (30 + 32 / Real.sqrt σ))) ≤ 2 ^ ((12 : ℕ) : ℝ) / (δ * Real.sqrt σ) := by
    rw [one_div_div, Real.rpow_natCast]
    have h1 : 1 ≤ 1 / Real.sqrt σ := by rw [le_div_iff₀ hs]; linarith
    have h2 : 48 * (30 + 32 / Real.sqrt σ) ≤ 2 ^ 12 / Real.sqrt σ := by
      have : 30 ≤ 30 / Real.sqrt σ := by rw [le_div_iff₀ hs]; nlinarith
      have e : 2 ^ 12 / Real.sqrt σ = 4096 / Real.sqrt σ := by norm_num
      rw [e]
      have : (4096 : ℝ) / Real.sqrt σ = 4096 * (1 / Real.sqrt σ) := by ring
      have : 48 * (30 + 32 / Real.sqrt σ) = 1440 + 1536 * (1 / Real.sqrt σ) := by ring
      nlinarith
    rw [show (2 : ℝ) ^ 12 / (δ * Real.sqrt σ) = (2 ^ 12 / Real.sqrt σ) / δ by field_simp]
    exact div_le_div_of_nonneg_right h2 hδ.le
  have hlog := Real.logb_le_logb_of_le (by norm_num : (1 : ℝ) < 2)
    (by have := one_div_pos.2 (div_pos hδ (by positivity : (0:ℝ) < 48 * (30 + 32 / Real.sqrt σ))); exact this) harg
  have hp := logb_prod_le δ σ ((12 : ℕ) : ℝ) hδ hσ
  have hv := lgu_nonneg σ
  have hmax : max 0 (Real.logb 2 (1 / (δ / (48 * (30 + 32 / Real.sqrt σ))))) ≤ 12 + lgu δ + lgu σ / 2 := by
    refine max_le (by push_cast; linarith [lgu_nonneg δ]) ?_
    push_cast at hp hlog ⊢
    linarith
  linarith

theorem nstar_le_w (σ δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hδ : 0 < δ) :
    (edgeNstar σ δ : ℝ) ≤ lgu δ + lgu σ + 14 :=
  (edgeNstar_le σ δ).trans (edgeNstarBound_le_w σ δ hσ hσ1 hδ)

theorem edgeKap0_lower (σ : ℝ) (hσ : 0 < σ) :
    3 * Real.sqrt σ / 64 * 4 ≤ edgeKap0 σ := by
  unfold edgeKap0 edgeA
  have h1 : (1.414 : ℝ) < Real.sqrt 2 := by rw [Real.lt_sqrt (by norm_num)]; norm_num
  have h2 := Real.pi_gt_three
  have hs := Real.sqrt_pos.2 hσ
  nlinarith [mul_pos hs (by linarith : (0:ℝ) < Real.sqrt 2), mul_pos hs (by linarith : (0:ℝ) < Real.pi)]

theorem edgeX_le (σ δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hδ : 0 < δ) :
    Real.log (32 * (edgeNstar σ δ : ℝ) / (edgeKap0 σ * δ)) ≤ 3 * (lgu δ + lgu σ) + 36 := by
  have hN := nstar_le_w σ δ hσ hσ1 hδ
  have hN1 : (1 : ℝ) ≤ edgeNstar σ δ := by
    have : 0 < edgeNstar σ δ := by unfold edgeNstar; omega
    exact_mod_cast this
  have hs := Real.sqrt_pos.2 hσ
  have hk := edgeKap0_lower σ hσ
  have hk0 := edgeKap0_pos σ hσ
  refine (log_le_max_logb _).trans (max_le (by linarith [lgu_nonneg δ, lgu_nonneg σ]) ?_)
  have harg : 32 * (edgeNstar σ δ : ℝ) / (edgeKap0 σ * δ) ≤
      2 ^ ((8 : ℕ) : ℝ) * (edgeNstar σ δ : ℝ) / (δ * Real.sqrt σ) := by
    rw [Real.rpow_natCast, div_le_div_iff₀ (by positivity) (by positivity)]
    have : (32 : ℝ) * δ * Real.sqrt σ * 1 ≤ 0 + 2 ^ 8 * edgeKap0 σ * δ := by nlinarith
    nlinarith [mul_pos hδ hs, mul_le_mul_of_nonneg_left hk (by positivity : (0:ℝ) ≤ 2 ^ 8 * δ)]
  have hlog := Real.logb_le_logb_of_le (by norm_num : (1 : ℝ) < 2) (by positivity) harg
  have e1 : 2 ^ ((8 : ℕ) : ℝ) * (edgeNstar σ δ : ℝ) / (δ * Real.sqrt σ) =
      (2 ^ ((8 : ℕ) : ℝ) / (δ * Real.sqrt σ)) * (edgeNstar σ δ : ℝ) := by ring
  rw [e1, Real.logb_mul (by positivity) (by positivity)] at hlog
  have hp := logb_prod_le δ σ ((8 : ℕ) : ℝ) hδ hσ
  have hl := logb_two_le_two_mul (edgeNstar σ δ : ℝ) (by linarith)
  push_cast at hp hlog
  linarith [lgu_nonneg δ, lgu_nonneg σ]

theorem edgePstar_le (σ δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hδ : 0 < δ) :
    (edgePstar σ δ : ℝ) ≤ 3 * (lgu δ + lgu σ) + 37 := by
  have hX := edgeX_le σ δ hσ hσ1 hδ
  have hw := add_nonneg (lgu_nonneg δ) (lgu_nonneg σ)
  have hk1 : 1 ≤ edgeKap1 := by
    unfold edgeKap1
    have h1 : (1.414 : ℝ) < Real.sqrt 2 := by rw [Real.lt_sqrt (by norm_num)]; norm_num
    have h2 := Real.pi_gt_three
    nlinarith
  unfold edgePstar
  have hc := Nat.ceil_lt_add_one (show 0 ≤ max 1 (Real.log (32 * (edgeNstar σ δ : ℝ) / (edgeKap0 σ * δ)) / edgeKap1)
    from le_trans zero_le_one (le_max_left _ _))
  have hm : max 1 (Real.log (32 * (edgeNstar σ δ : ℝ) / (edgeKap0 σ * δ)) / edgeKap1) ≤ 3 * (lgu δ + lgu σ) + 36 := by
    refine max_le (by linarith) ?_
    by_cases hneg : Real.log (32 * (edgeNstar σ δ : ℝ) / (edgeKap0 σ * δ)) ≤ 0
    · exact (div_nonpos_of_nonpos_of_nonneg hneg (by linarith)).trans (by linarith)
    · push_neg at hneg
      calc _ ≤ Real.log (32 * (edgeNstar σ δ : ℝ) / (edgeKap0 σ * δ)) := div_le_self hneg.le hk1
        _ ≤ _ := hX
  linarith

theorem edgeCYstar_le (σ δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hδ : 0 < δ) :
    edgeCYstar σ δ ≤ 6 * (3 * (lgu δ + lgu σ) + 36) / Real.sqrt σ := by
  have hX := edgeX_le σ δ hσ hσ1 hδ
  have hw := add_nonneg (lgu_nonneg δ) (lgu_nonneg σ)
  have hs := Real.sqrt_pos.2 hσ
  have hs1 : Real.sqrt σ ≤ 1 := by rw [Real.sqrt_le_one]; exact hσ1
  have hk := edgeKap0_lower σ hσ
  have hk0 := edgeKap0_pos σ hσ
  unfold edgeCYstar
  refine max_le ?_ ?_
  · rw [le_div_iff₀ hs]; nlinarith
  · rw [div_le_div_iff₀ hk0 hs]
    by_cases hneg : Real.log (32 * (edgeNstar σ δ : ℝ) / (edgeKap0 σ * δ)) ≤ 0
    · nlinarith
    · push_neg at hneg
      have h1 : Real.log (32 * (edgeNstar σ δ : ℝ) / (edgeKap0 σ * δ)) * Real.sqrt σ ≤
          (3 * (lgu δ + lgu σ) + 36) * Real.sqrt σ := mul_le_mul_of_nonneg_right hX hs.le
      nlinarith [mul_le_mul_of_nonneg_left hk (by linarith : (0:ℝ) ≤ 3 * (lgu δ + lgu σ) + 36)]

theorem edgeBits_le (σ δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hδ : 0 < δ) :
    (bitsFor (δ / (384 * (edgeNstar σ δ : ℝ) * Real.exp 1030 * edgeCYstar σ δ)) : ℝ) ≤
      40 * (lgu δ + lgu σ) + 2541 := by
  have hN := nstar_le_w σ δ hσ hσ1 hδ
  have hN1 : (1 : ℝ) ≤ edgeNstar σ δ := by
    have : 0 < edgeNstar σ δ := by unfold edgeNstar; omega
    exact_mod_cast this
  have hY1 : 1 ≤ edgeCYstar σ δ := le_max_left _ _
  have hYb := edgeCYstar_le σ δ hσ hσ1 hδ
  have hw := add_nonneg (lgu_nonneg δ) (lgu_nonneg σ)
  have hs := Real.sqrt_pos.2 hσ
  refine (bitsFor_le_real _).trans ?_
  have hE := Real.exp_pos 1030
  set Cs := edgeCYstar σ δ
  have e1 : 1 / (δ / (384 * (edgeNstar σ δ : ℝ) * Real.exp 1030 * Cs)) =
      384 * (edgeNstar σ δ : ℝ) * Real.exp 1030 * Cs / δ := by field_simp
  rw [e1]
  have hnum : 0 < 384 * (edgeNstar σ δ : ℝ) * Real.exp 1030 * (6 * (3 * (lgu δ + lgu σ) + 36)) := by positivity
  have hlogs : Real.logb 2 (384 * (edgeNstar σ δ : ℝ) * Real.exp 1030 * Cs / δ) ≤
      Real.logb 2 ((384 * (edgeNstar σ δ : ℝ) * Real.exp 1030 * (6 * (3 * (lgu δ + lgu σ) + 36))) *
        (1 / δ) * (1 / Real.sqrt σ)) := by
    apply Real.logb_le_logb_of_le (by norm_num) (by positivity)
    have e3 : (384 * (edgeNstar σ δ : ℝ) * Real.exp 1030 * (6 * (3 * (lgu δ + lgu σ) + 36))) *
        (1 / δ) * (1 / Real.sqrt σ) =
        384 * (edgeNstar σ δ : ℝ) * Real.exp 1030 * ((6 * (3 * (lgu δ + lgu σ) + 36)) / Real.sqrt σ) / δ := by
      field_simp
    rw [e3]
    apply div_le_div_of_nonneg_right _ hδ.le
    exact mul_le_mul_of_nonneg_left hYb (by positivity)
  rw [Real.logb_mul (by positivity) (by positivity), Real.logb_mul hnum.ne' (by positivity)] at hlogs
  have hδ' : Real.logb 2 (1 / δ) ≤ lgu δ := le_max_right _ _
  have hσ' : Real.logb 2 (1 / Real.sqrt σ) ≤ lgu σ / 2 := by
    have := logb_prod_le 1 σ 0 one_pos hσ
    simp only [Real.rpow_zero, lgu, one_div, inv_one, Real.logb_one, max_self, zero_add] at this ⊢
    simpa [one_div] using this
  have h384 : Real.logb 2 (384 : ℝ) ≤ 9 := by
    rw [Real.logb_le_iff_le_rpow (by norm_num) (by norm_num)]; norm_num
  have hexp : Real.logb 2 (Real.exp 1030) ≤ 2060 := by
    have : Real.logb 2 (Real.exp 1030) = 1030 / Real.log 2 := by
      rw [Real.logb, Real.log_exp]
    rw [this, div_le_iff₀ (Real.log_pos (by norm_num))]
    have := Real.log_two_gt_d9; nlinarith
  have hN' := logb_two_le_two_mul (edgeNstar σ δ : ℝ) (by linarith)
  have hq := logb_two_le_two_mul (6 * (3 * (lgu δ + lgu σ) + 36)) (by positivity)
  have hA : Real.logb 2 (384 * (edgeNstar σ δ : ℝ) * Real.exp 1030 * (6 * (3 * (lgu δ + lgu σ) + 36))) ≤
      9 + 2 * (edgeNstar σ δ : ℝ) + 2060 + 2 * (6 * (3 * (lgu δ + lgu σ) + 36)) := by
    rw [Real.logb_mul (by positivity) (by positivity), Real.logb_mul (by positivity) (by positivity),
      Real.logb_mul (by positivity) (by positivity)]
    linarith
  have hmax : max 0 (Real.logb 2 (384 * (edgeNstar σ δ : ℝ) * Real.exp 1030 * Cs / δ)) ≤
      40 * (lgu δ + lgu σ) + 2540 := by
    refine max_le (by linarith) ?_
    linarith [lgu_nonneg σ, lgu_nonneg δ]
  linarith

/-- **The uniform edge quadrature factor is polynomial in `log(1/δ), log(1/σ)`.** -/
theorem edgeQuadStar_le (σ δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hδ : 0 < δ) :
    (edgeQuadStar σ δ : ℝ) ≤ 130 * (lgu δ + lgu σ + 800) ^ 2 := by
  have hP := edgePstar_le σ δ hσ hσ1 hδ
  have hB := edgeBits_le σ δ hσ hσ1 hδ
  have hw := add_nonneg (lgu_nonneg δ) (lgu_nonneg σ)
  unfold edgeQuadStar
  push_cast
  have h1 : ((edgePstar σ δ : ℝ) + 1) ≤ 3 * (lgu δ + lgu σ) + 38 := by linarith
  have h2 : ((bitsFor (δ / (384 * (edgeNstar σ δ : ℝ) * Real.exp 1030 * edgeCYstar σ δ)) : ℝ) + 1) ≤
      40 * (lgu δ + lgu σ) + 2542 := by linarith
  calc _ ≤ (3 * (lgu δ + lgu σ) + 38) * (40 * (lgu δ + lgu σ) + 2542) :=
        mul_le_mul h1 h2 (by positivity) (by positivity)
    _ ≤ _ := by nlinarith

end ThreeTen
end DirichletDivisor
