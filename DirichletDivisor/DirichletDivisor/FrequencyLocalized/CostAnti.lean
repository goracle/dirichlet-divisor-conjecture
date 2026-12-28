import DirichletDivisor.FrequencyLocalized.SchedPhaseBound
import DirichletDivisor.FrequencyLocalized.MordellOps

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem lgm_anti (C x y : ℝ) (hC : 0 < C) (hx : 0 < x) (hxy : x ≤ y) :
    max 0 (Real.log (C / y)) ≤ max 0 (Real.log (C / x)) := by
  apply max_le_max le_rfl
  exact Real.log_le_log (div_pos hC (lt_of_lt_of_le hx hxy)) (div_le_div_of_nonneg_left hC.le hx hxy)

theorem lgb_anti (C x y : ℝ) (hC : 0 < C) (hx : 0 < x) (hxy : x ≤ y) :
    max 0 (Real.logb 2 (C / y)) ≤ max 0 (Real.logb 2 (C / x)) := by
  apply max_le_max le_rfl
  exact Real.logb_le_logb_of_le (by norm_num) (div_pos hC (lt_of_lt_of_le hx hxy))
    (div_le_div_of_nonneg_left hC.le hx hxy)

theorem poleCnBound_anti (δ δ' : ℝ) (hδ : 0 < δ) (h : δ ≤ δ') : poleCnBound δ' ≤ poleCnBound δ := by
  unfold poleCnBound
  have := lgb_anti 1440 δ δ' (by norm_num) hδ h
  have e : ∀ d : ℝ, 1 / (d / 1440) = 1440 / d := fun d => by rw [one_div_div]
  simp only [e]
  linarith

theorem poleCnBound_pos (δ : ℝ) : 0 < poleCnBound δ := by
  unfold poleCnBound
  have := le_max_left 0 (Real.logb 2 (1 / (δ / 1440)))
  linarith

theorem edgeNstarBound_anti (σ δ δ' : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (h : δ ≤ δ') :
    edgeNstarBound σ δ' ≤ edgeNstarBound σ δ := by
  unfold edgeNstarBound
  have hc : 0 < 48 * (30 + 32 / Real.sqrt σ) := by positivity
  have := lgb_anti (48 * (30 + 32 / Real.sqrt σ)) δ δ' hc hδ h
  simp only [one_div_div]
  linarith

theorem polePg_mono (δ δ' : ℝ) (hδ : 0 < δ) (h : δ ≤ δ') :
    δ / (2 * poleCnBound δ + 1) ≤ δ' / (2 * poleCnBound δ' + 1) := by
  have h1 := poleCnBound_anti δ δ' hδ h
  have h2 := poleCnBound_pos δ'
  have h3 := poleCnBound_pos δ
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith

theorem poleSelBoundE_anti (σ δ δ' : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (h : δ ≤ δ') :
    poleSelBoundE σ δ' ≤ poleSelBoundE σ δ := by
  unfold poleSelBoundE
  have hg := polePg_mono δ δ' hδ h
  have hg0 : 0 < δ / (2 * poleCnBound δ + 1) := by have := poleCnBound_pos δ; positivity
  have hs : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hπ : 0 < 15 * (112 / Real.pi) := by positivity
  have a1 := lgm_anti (15 * (112 / Real.pi)) (3 * (δ / (2 * poleCnBound δ + 1)) / 8)
    (3 * (δ' / (2 * poleCnBound δ' + 1)) / 8) hπ (by positivity) (by linarith)
  have a2 := lgm_anti 12 ((δ / (2 * poleCnBound δ + 1)) * Real.sqrt σ)
    ((δ' / (2 * poleCnBound δ' + 1)) * Real.sqrt σ) (by norm_num) (by positivity)
    (mul_le_mul_of_nonneg_right hg hs.le)
  have a3 := poleCnBound_anti δ δ' hδ h
  linarith

/-- `mordellDegBound` with the explicit pole bound. -/
noncomputable def mordellDegBoundE (σ δ : ℝ) : ℝ :=
  ((5 * max 0 (Real.log (15 * (112 / Real.pi) / δ)) + 2) + (max 0 (Real.logb 2 (768 / δ)) + 2)) +
  (2 * (8 + (5 * max 0 (Real.log (15 * (112 / Real.pi) / (3 * δ / 8))) + 2) +
    (max 0 (Real.log (12 / (δ * Real.sqrt σ))) + 1)) +
  ((5 * max 0 (Real.log (15 * (112 / Real.pi) / (3 * δ / 8))) + 2) +
    (max 0 (Real.log (4 / (Real.pi * edgeA σ * (Real.sqrt 2 - 1 / 2) * δ)) / Real.log (5 / 3)) + 1))) +
  (poleSelBoundE σ δ + edgeNstarBound σ δ)

theorem mordellDegBound_le_E (σ δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) :
    mordellDegBound σ δ ≤ mordellDegBoundE σ δ := by
  unfold mordellDegBound mordellDegBoundE
  have := poleSelBound_le σ δ hσ hδ
  linarith

theorem mordellDegBoundE_anti (σ δ δ' : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (h : δ ≤ δ') :
    mordellDegBoundE σ δ' ≤ mordellDegBoundE σ δ := by
  unfold mordellDegBoundE
  have hπ : 0 < 15 * (112 / Real.pi) := by positivity
  have hs : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have b1 := lgm_anti (15 * (112 / Real.pi)) δ δ' hπ hδ h
  have b2 := lgb_anti 768 δ δ' (by norm_num) hδ h
  have b3 := lgm_anti (15 * (112 / Real.pi)) (3 * δ / 8) (3 * δ' / 8) hπ (by positivity) (by linarith)
  have b4 := lgm_anti 12 (δ * Real.sqrt σ) (δ' * Real.sqrt σ) (by norm_num) (by positivity)
    (mul_le_mul_of_nonneg_right h hs.le)
  have hA : 0 < edgeA σ := edgeA_pos σ hσ
  have hc : 0 < Real.sqrt 2 - 1 / 2 := by
    have : (1 : ℝ) < Real.sqrt 2 := by
      rw [show (1 : ℝ) = Real.sqrt 1 by simp]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
    linarith
  have hv : 0 < Real.log (5 / 3) := Real.log_pos (by norm_num)
  have b5 : max 0 (Real.log (4 / (Real.pi * edgeA σ * (Real.sqrt 2 - 1 / 2) * δ')) / Real.log (5 / 3)) ≤
      max 0 (Real.log (4 / (Real.pi * edgeA σ * (Real.sqrt 2 - 1 / 2) * δ)) / Real.log (5 / 3)) := by
    apply max_le_max le_rfl
    apply div_le_div_of_nonneg_right _ hv.le
    have hp : 0 < Real.pi * edgeA σ * (Real.sqrt 2 - 1 / 2) := mul_pos (mul_pos Real.pi_pos hA) hc
    apply Real.log_le_log (div_pos (by norm_num) (mul_pos hp (lt_of_lt_of_le hδ h)))
    apply div_le_div_of_nonneg_left (by norm_num) (mul_pos hp hδ)
    exact mul_le_mul_of_nonneg_left h hp.le
  have b6 := poleSelBoundE_anti σ δ δ' hσ hδ h
  have b7 := edgeNstarBound_anti σ δ δ' hσ hδ h
  linarith

theorem oracleNodeBound_anti (τ δ δ' : ℝ) (hδ : 0 < δ) (h : δ ≤ δ') :
    oracleNodeBound τ δ' ≤ oracleNodeBound τ δ := by
  unfold oracleNodeBound
  have b1 := lgb_anti 768 δ δ' (by norm_num) hδ h
  have hp : 0 ≤ max 0 (Real.logb 2 (768 / δ')) + 2 := by positivity
  have hl : 4 * (max 0 (Real.logb 2 (768 / δ')) + 2) / δ' ≤ 4 * (max 0 (Real.logb 2 (768 / δ)) + 2) / δ := by
    apply div_le_div₀ (by positivity) (by linarith) hδ h
  have hd : 0 < δ' := lt_of_lt_of_le hδ h
  have hnum : 0 < 4 * (max 0 (Real.logb 2 (768 / δ')) + 2) := by positivity
  have b2 : max 0 (Real.logb 2 (4 * (max 0 (Real.logb 2 (768 / δ')) + 2) / δ')) ≤
      max 0 (Real.logb 2 (4 * (max 0 (Real.logb 2 (768 / δ)) + 2) / δ)) :=
    max_le_max le_rfl (Real.logb_le_logb_of_le (by norm_num) (div_pos hnum hd) hl)
  have hN : 0 ≤ max 0 (Real.logb 2 (4 * (max 0 (Real.logb 2 (768 / δ')) + 2) / δ')) + 2 +
      (max 0 (Real.logb 2 (1 / (2 * τ))) + 1) + 7 := by positivity
  have : (max 0 (Real.logb 2 (4 * (max 0 (Real.logb 2 (768 / δ')) + 2) / δ')) + 2 +
      (max 0 (Real.logb 2 (1 / (2 * τ))) + 1) + 7) ≤
      (max 0 (Real.logb 2 (4 * (max 0 (Real.logb 2 (768 / δ)) + 2) / δ)) + 2 +
      (max 0 (Real.logb 2 (1 / (2 * τ))) + 1) + 7) := by linarith
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hN this 2) (by norm_num)

theorem edgeNodeBoundE_anti (σ δ δ' : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (h : δ ≤ δ') :
    edgeNodeBoundE σ δ' ≤ edgeNodeBoundE σ δ := by
  unfold edgeNodeBoundE
  have hd' : 0 < δ' := lt_of_lt_of_le hδ h
  have hP := poleCnBound_pos δ'
  have hP0 := poleCnBound_pos δ
  have hQ : ∀ d : ℝ, 0 < d → 0 < edgeNstarBound σ d := fun d _ => by
    unfold edgeNstarBound; positivity
  have c1 : max 0 (Real.logb 2 (1 / (δ' / (8 * poleCnBound δ')))) ≤
      max 0 (Real.logb 2 (1 / (δ / (8 * poleCnBound δ)))) := by
    simp only [one_div_div]
    apply max_le_max le_rfl
    apply Real.logb_le_logb_of_le (by norm_num) (div_pos (by linarith) hd')
    rw [div_le_div_iff₀ (by linarith) hδ]
    have := poleCnBound_anti δ δ' hδ h
    nlinarith
  have c2 : max 0 (Real.logb 2 (1 / (δ' / (8 * edgeNstarBound σ δ')))) ≤
      max 0 (Real.logb 2 (1 / (δ / (8 * edgeNstarBound σ δ)))) := by
    simp only [one_div_div]
    apply max_le_max le_rfl
    apply Real.logb_le_logb_of_le (by norm_num) (div_pos (by have := hQ δ' hd'; linarith) hd')
    rw [div_le_div_iff₀ (by linarith) hδ]
    have := edgeNstarBound_anti σ δ δ' hσ hδ h
    nlinarith [hQ δ hδ, hQ δ' (by linarith)]
  have hN : 0 ≤ max (max 0 (Real.logb 2 (1 / (δ' / (8 * poleCnBound δ')))) + 1)
        (max 0 (Real.logb 2 (1 / (δ' / (8 * edgeNstarBound σ δ')))) + 1) +
      (max 0 (Real.logb 2 (1 / (2 * (σ / 2)))) + 1) + 7 := by positivity
  have : max (max 0 (Real.logb 2 (1 / (δ' / (8 * poleCnBound δ')))) + 1)
        (max 0 (Real.logb 2 (1 / (δ' / (8 * edgeNstarBound σ δ')))) + 1) +
      (max 0 (Real.logb 2 (1 / (2 * (σ / 2)))) + 1) + 7 ≤
      max (max 0 (Real.logb 2 (1 / (δ / (8 * poleCnBound δ)))) + 1)
        (max 0 (Real.logb 2 (1 / (δ / (8 * edgeNstarBound σ δ)))) + 1) +
      (max 0 (Real.logb 2 (1 / (2 * (σ / 2)))) + 1) + 7 := by
    have := max_le_max (by linarith : max 0 (Real.logb 2 (1 / (δ' / (8 * poleCnBound δ')))) + 1 ≤
        max 0 (Real.logb 2 (1 / (δ / (8 * poleCnBound δ)))) + 1)
      (by linarith : max 0 (Real.logb 2 (1 / (δ' / (8 * edgeNstarBound σ δ')))) + 1 ≤
        max 0 (Real.logb 2 (1 / (δ / (8 * edgeNstarBound σ δ)))) + 1)
    linarith
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hN this 2) (by norm_num)

end ThreeTen
end DirichletDivisor
