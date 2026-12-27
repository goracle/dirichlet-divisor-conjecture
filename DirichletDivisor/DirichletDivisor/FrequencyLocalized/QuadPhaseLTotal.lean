module

public import DirichletDivisor.FrequencyLocalized.QuadPhaseLeadTotal
public import DirichletDivisor.FrequencyLocalized.QuadErrCont
public import DirichletDivisor.FrequencyLocalized.QuadPhase1Hand

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1 edge/mid lead integrals: explicit evaluation at any accuracy (route B)
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_L_total_edge (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ) (Kn j : ℕ) (c u v : ℝ) (huv : u ≤ v)
    (hτ : ∀ l < L, (schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l) ≠ 0)
    (hβ : 0 < schedB (phase1State a0 αG b0 i) L) (hK : 0 < (Kn : ℝ))
    (hL : 0 < schedLens (phase1State a0 αG b0 i) n0 L) (T : ℝ) (hT : 0 < T) :
    ∃ w : ℂ, ‖w - ∫ x in u..v, phase1G (thetaG0 n0 a0 αG b0) i x *
      (∫ y in (0 : ℝ)..(Kn : ℝ), cubicIntegrand Kn j x c y)‖ ≤ T := by
  set s0 := phase1State a0 αG b0 i with hs0
  set B : ℝ := ((Kn : ℝ) ^ j)⁻¹ * Real.sqrt ((n0 : ℝ) * (schedLens s0 n0 L : ℝ)) with hB
  have hB0 : 0 ≤ B := by rw [hB]; positivity
  set δ : ℝ := T / (2 * (B + 1)) with hδ
  have hδ0 : 0 < δ := by positivity
  set cj : ℝ := (1 / (Kn : ℝ)) ^ j with hcj
  have hcj0 : 0 < cj := by positivity
  obtain ⟨ε, εA, δ2, η2, hε, hεA, hδ2, hη2, hrem⟩ := schedRemErr_exists s0 n0 L 0 0 0 c (Kn : ℝ) u v j 0 0
    hK.le huv (T / (2 * cj)) (by positivity)
  refine ⟨(((1 / (Kn : ℝ) : ℝ) : ℂ) ^ j) * schedRemVal s0 n0 L 0 0 0 c (Kn : ℝ) u v ε εA δ2 η2 j 0 0 +
    phase1LeadValHP n0 a0 αG b0 i L u v c Kn j δ, ?_⟩
  rw [norm_sub_rev]
  refine (phase1_lead_total_value n0 a0 αG b0 i L hτ u v c Kn j δ ε εA δ2 η2 0 0 huv hβ hK hδ0 hε hεA
    hδ2 hη2 hL).trans ?_
  have h1 : B * δ ≤ T / 2 := by
    rw [hδ]
    calc B * (T / (2 * (B + 1))) = T / 2 * (B / (B + 1)) := by field_simp
      _ ≤ T / 2 * 1 := by
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        rw [div_le_one (by linarith)]; linarith
      _ = T / 2 := mul_one _
  have h2 : cj * schedRemErr s0 n0 L 0 0 0 c (Kn : ℝ) u v ε εA δ2 η2 j 0 0 ≤ T / 2 := by
    calc _ ≤ cj * (T / (2 * cj)) := mul_le_mul_of_nonneg_left hrem hcj0.le
      _ = T / 2 := by field_simp
  have e : ((Kn : ℝ) ^ j)⁻¹ * Real.sqrt ((n0 : ℝ) * (schedLens s0 n0 L : ℝ)) * δ = B * δ := by rw [hB]
  rw [e]
  have e2 : (1 / (Kn : ℝ)) ^ j = cj := rfl
  linarith [h1, h2]

end ThreeTen
end DirichletDivisor
