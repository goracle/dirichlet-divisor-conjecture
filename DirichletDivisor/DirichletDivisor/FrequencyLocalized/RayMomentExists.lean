module

public import DirichletDivisor.FrequencyLocalized.RayMomentValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# Existence of ray-moment evaluator parameters for any target accuracy
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

theorem gInc_tendsto (a : ℝ) (ha : 0 < a) (k : ℕ) :
    Tendsto (fun T : ℝ => gInc a T k) atTop (𝓝 ((k.factorial : ℝ) / a ^ (k + 1))) := by
  have h := intervalIntegral_tendsto_integral_Ioi (μ := volume) (f := fun t : ℝ => t ^ k * Real.exp (-(a * t)))
    (0 : ℝ) (integrableOn_pow_mul_exp k a ha) tendsto_id
  rw [integral_pow_exp_neg_Ioi k a ha] at h
  refine h.congr (fun T => ?_)
  exact gInc_eq a T ha k

theorem ray_exists (β m : ℝ) (k : ℕ) (hm : 0 < m) (ε : ℝ) (hε : 0 < ε) :
    ∃ (T : ℝ) (P : ℕ), 0 ≤ T ∧ 2 * Real.pi * |β| * T ^ 2 / ((P : ℝ) + 1) ≤ 1 / 2 ∧
      2 * (2 * Real.pi * |β| * T ^ 2) ^ P / (P.factorial : ℝ) * gInc (2 * Real.pi * m) T k +
        ((k.factorial : ℝ) / (2 * Real.pi * m) ^ (k + 1) - gInc (2 * Real.pi * m) T k) ≤ ε := by
  set a := 2 * Real.pi * m with ha
  have hapos : 0 < a := by positivity
  set G := (k.factorial : ℝ) / a ^ (k + 1) with hG
  have hG0 : 0 ≤ G := by positivity
  have ht := gInc_tendsto a hapos k
  have hev : ∀ᶠ T : ℝ in atTop, |gInc a T k - G| < min (ε / 2) 1 :=
    (Metric.tendsto_nhds.1 ht (min (ε / 2) 1) (lt_min (by linarith) one_pos))
  obtain ⟨T0, hT0⟩ := eventually_atTop.1 hev
  set T := max T0 0 with hTd
  have hT : 0 ≤ T := le_max_right _ _
  have hTT : |gInc a T k - G| < min (ε / 2) 1 := hT0 T (le_max_left _ _)
  set x := 2 * Real.pi * |β| * T ^ 2 with hx
  have hx0 : 0 ≤ x := by positivity
  have hlim := FloorSemiring.tendsto_pow_div_factorial_atTop x
  have hev1 : ∀ᶠ P : ℕ in atTop, x ^ P / (P.factorial : ℝ) < ε / (4 * (G + 1)) :=
    hlim.eventually (gt_mem_nhds (by positivity))
  have hev2 : ∀ᶠ P : ℕ in atTop, x / ((P : ℝ) + 1) ≤ 1 / 2 := by
    have : Tendsto (fun P : ℕ => x / ((P : ℝ) + 1)) atTop (𝓝 0) :=
      tendsto_const_nhds.div_atTop (tendsto_atTop_add_const_right _ 1 tendsto_natCast_atTop_atTop)
    exact this.eventually (ge_mem_nhds (by norm_num))
  obtain ⟨P, hP1, hP2⟩ := (hev1.and hev2).exists
  refine ⟨T, P, hT, hP2, ?_⟩
  have hgi : gInc a T k ≤ G + 1 := by
    have := (abs_lt.1 (hTT.trans_le (min_le_right _ _))).2; linarith
  have hgi0 : G - gInc a T k ≤ ε / 2 := by
    have := (abs_lt.1 (hTT.trans_le (min_le_left _ _))).1; linarith
  have hg0 : 0 ≤ gInc a T k := by
    rw [← gInc_eq a T hapos k]
    exact intervalIntegral.integral_nonneg hT (fun t ht => by
      have := ht.1; positivity)
  have hfac : 0 < (G + 1) := by linarith
  have h1 : 2 * x ^ P / (P.factorial : ℝ) * gInc a T k ≤ ε / 2 := by
    have e : 2 * x ^ P / (P.factorial : ℝ) = 2 * (x ^ P / (P.factorial : ℝ)) := by ring
    rw [e]
    have : x ^ P / (P.factorial : ℝ) * (G + 1) ≤ ε / 4 := by
      have := mul_le_mul_of_nonneg_right hP1.le hfac.le
      calc _ ≤ ε / (4 * (G + 1)) * (G + 1) := this
        _ = ε / 4 := by field_simp
    have h2 : x ^ P / (P.factorial : ℝ) * gInc a T k ≤ x ^ P / (P.factorial : ℝ) * (G + 1) :=
      mul_le_mul_of_nonneg_left hgi (by positivity)
    nlinarith
  linarith


/-- Chosen ray-moment evaluator at accuracy `ρ0`. -/
noncomputable def rmfC (β ρ0 : ℝ) (m : ℝ) (k : ℕ) : ℂ :=
  if h : 0 < m ∧ 0 < ρ0 then
    rayVal β m k (Classical.choose (ray_exists β m k h.1 ρ0 h.2))
      (Classical.choose (Classical.choose_spec (ray_exists β m k h.1 ρ0 h.2)))
  else 0

theorem rmfC_spec (β ρ0 m : ℝ) (k : ℕ) (hm : 0 < m) (hρ : 0 < ρ0) :
    ‖rayMoment β m k - rmfC β ρ0 m k‖ ≤ ρ0 := by
  have h : 0 < m ∧ 0 < ρ0 := ⟨hm, hρ⟩
  unfold rmfC
  rw [dif_pos h]
  obtain ⟨hT, hP, hε⟩ := Classical.choose_spec (Classical.choose_spec (ray_exists β m k hm ρ0 hρ))
  exact (rayMoment_value β m _ k _ hm hT hP).trans hε

end ThreeTen
end DirichletDivisor
