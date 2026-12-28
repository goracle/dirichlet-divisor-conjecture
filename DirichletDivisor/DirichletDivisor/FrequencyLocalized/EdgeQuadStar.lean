import DirichletDivisor.FrequencyLocalized.EdgeSelCheb

/-!
# Uniform edge quadrature factor

The edge Chebyshev samples evaluate the singular part by a composite quadrature with
`edgeCPn c δ` panels of `edgeCnq c δ` nodes.  For every cell parameter `c > edgeA σ` this factor
`(edgeCPn + 1) * edgeCnq` is at most the `c`-free `edgeQuadStar σ δ`.
-/

namespace DirichletDivisor
namespace ThreeTen

noncomputable def edgeKap0 (σ : ℝ) : ℝ := Real.pi * Real.sqrt 2 * (3 * edgeA σ / 4)

theorem edgeKap0_pos (σ : ℝ) (hσ : 0 < σ) : 0 < edgeKap0 σ := by
  unfold edgeKap0
  have := edgeA_pos σ hσ
  positivity

theorem edgeKap0_le (σ c : ℝ) (hc : edgeA σ < c) : edgeKap0 σ ≤ edgeCkap c := by
  unfold edgeKap0 edgeCkap
  have : 0 < Real.pi * Real.sqrt 2 := by positivity
  nlinarith

noncomputable def edgeCYstar (σ δ : ℝ) : ℝ :=
  max 1 (Real.log (32 * (edgeNstar σ δ : ℝ) / (edgeKap0 σ * δ)) / edgeKap0 σ)

theorem edgeCY_le_star (σ δ c : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (hc : edgeA σ < c) :
    edgeCY c δ ≤ edgeCYstar σ δ := by
  have hA := edgeA_pos σ hσ
  have hk0 := edgeKap0_pos σ hσ
  have hk := edgeKap0_le σ c hc
  have hkp : 0 < edgeCkap c := lt_of_lt_of_le hk0 hk
  have hn : (edgeCn c δ : ℝ) ≤ edgeNstar σ δ := by exact_mod_cast edgeCn_le_star σ δ c hσ hδ hc
  have hn0 : (0 : ℝ) < edgeCn c δ := by exact_mod_cast edgeCn_pos c δ
  unfold edgeCY edgeCYstar
  have hL : Real.log (32 * (edgeCn c δ : ℝ) / (edgeCkap c * δ)) ≤
      Real.log (32 * (edgeNstar σ δ : ℝ) / (edgeKap0 σ * δ)) := by
    apply Real.log_le_log (by positivity)
    apply div_le_div₀ (by positivity) (by linarith) (by positivity)
    exact mul_le_mul_of_nonneg_right hk hδ.le |> fun h => by nlinarith
  refine max_le (le_max_left _ _) ?_
  set L1 := Real.log (32 * (edgeCn c δ : ℝ) / (edgeCkap c * δ))
  set L2 := Real.log (32 * (edgeNstar σ δ : ℝ) / (edgeKap0 σ * δ))
  by_cases h2 : 0 ≤ L2
  · refine le_trans ?_ (le_max_right _ _)
    by_cases h1 : 0 ≤ L1
    · calc L1 / edgeCkap c ≤ L1 / edgeKap0 σ := div_le_div_of_nonneg_left h1 hk0 hk
        _ ≤ L2 / edgeKap0 σ := div_le_div_of_nonneg_right hL hk0.le
    · exact (div_nonpos_of_nonpos_of_nonneg (by linarith) hkp.le).trans (div_nonneg h2 hk0.le)
  · have h1 : L1 < 0 := by linarith
    exact le_trans (div_nonpos_of_nonpos_of_nonneg h1.le hkp.le |>.trans zero_le_one) (le_max_left _ _)

noncomputable def edgeKap1 : ℝ := Real.pi * Real.sqrt 2 * (3 / 4)

theorem edgeKap1_pos : 0 < edgeKap1 := by unfold edgeKap1; positivity

theorem edgeCkap_eq (c : ℝ) : edgeCkap c = edgeKap1 * c := by unfold edgeCkap edgeKap1; ring

noncomputable def edgePstar (σ δ : ℝ) : ℕ :=
  ⌈max 1 (Real.log (32 * (edgeNstar σ δ : ℝ) / (edgeKap0 σ * δ)) / edgeKap1)⌉₊

theorem edgeCPn_le_star (σ δ c : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (hc : edgeA σ < c) (hc1 : c ≤ 1) :
    edgeCPn c δ ≤ edgePstar σ δ := by
  have hA := edgeA_pos σ hσ
  have hcpos : 0 < c := lt_trans hA hc
  have hk0 := edgeKap0_pos σ hσ
  have hk := edgeKap0_le σ c hc
  have hn : (edgeCn c δ : ℝ) ≤ edgeNstar σ δ := by exact_mod_cast edgeCn_le_star σ δ c hσ hδ hc
  have hn0 : (0 : ℝ) < edgeCn c δ := by exact_mod_cast edgeCn_pos c δ
  have hkp : 0 < edgeCkap c := lt_of_lt_of_le hk0 hk
  have hL : Real.log (32 * (edgeCn c δ : ℝ) / (edgeCkap c * δ)) ≤
      Real.log (32 * (edgeNstar σ δ : ℝ) / (edgeKap0 σ * δ)) := by
    apply Real.log_le_log (by positivity)
    apply div_le_div₀ (by positivity) (by linarith) (by positivity)
    nlinarith
  unfold edgeCPn edgePstar edgeCY
  apply Nat.ceil_mono
  rw [max_mul_of_nonneg _ _ hcpos.le]
  have e : Real.log (32 * (edgeCn c δ : ℝ) / (edgeCkap c * δ)) / edgeCkap c * c =
      Real.log (32 * (edgeCn c δ : ℝ) / (edgeCkap c * δ)) / edgeKap1 := by
    rw [edgeCkap_eq]; have := edgeKap1_pos; field_simp
  rw [e, one_mul]
  refine max_le (le_trans hc1 (le_max_left _ _)) (le_trans ?_ (le_max_right _ _))
  exact div_le_div_of_nonneg_right hL edgeKap1_pos.le

noncomputable def edgeQuadStar (σ δ : ℝ) : ℕ :=
  (edgePstar σ δ + 1) *
    (bitsFor (δ / (384 * (edgeNstar σ δ : ℝ) * Real.exp 1030 * edgeCYstar σ δ)) + 1)

theorem edgeQuad_le_star (σ δ c : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (hc : edgeA σ < c) (hc1 : c ≤ 1) :
    (edgeCPn c δ + 1) * edgeCnq c δ ≤ edgeQuadStar σ δ := by
  have hY := edgeCY_le_star σ δ c hσ hδ hc
  have hn : (edgeCn c δ : ℝ) ≤ edgeNstar σ δ := by exact_mod_cast edgeCn_le_star σ δ c hσ hδ hc
  have hn0 : (0 : ℝ) < edgeCn c δ := by exact_mod_cast edgeCn_pos c δ
  have hY1 := one_le_edgeCY c δ
  have hP := edgeCPn_le_star σ δ c hσ hδ hc hc1
  unfold edgeQuadStar edgeCnq
  refine Nat.mul_le_mul (by omega) ?_
  have hYs : 1 ≤ edgeCYstar σ δ := hY1.trans hY
  have hY0 : 0 < edgeCY c δ := by linarith
  have hE := Real.exp_pos 1030
  have : bitsFor (δ / (384 * (edgeCn c δ : ℝ) * Real.exp 1030 * edgeCY c δ)) ≤
      bitsFor (δ / (384 * (edgeNstar σ δ : ℝ) * Real.exp 1030 * edgeCYstar σ δ)) := by
    have hnS : (0 : ℝ) < edgeNstar σ δ := lt_of_lt_of_le hn0 hn
    apply bitsFor_anti (by positivity)
    apply div_le_div_of_nonneg_left hδ.le (by positivity)
    apply mul_le_mul (mul_le_mul_of_nonneg_right (by linarith) hE.le) hY (by linarith) (by positivity)
  omega

end ThreeTen
end DirichletDivisor
