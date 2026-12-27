module

public import DirichletDivisor.FrequencyLocalized.QuadPhaseLeadExact

@[expose] public section

set_option linter.style.whitespace false

/-!
# Hand-off: the middle piece `L_i` exists at any accuracy (WP4 closure)

The hypothesis `hL` of `phase1_total_explicit` for the piece `[1/4, 3/4]` (`G_i(x - 1/2)`) is met at every
accuracy `δ > 0`, given a reciprocity depth `L` with non-degenerate `τ'`, positive final quadratic coefficient
and nonempty final sum.  The shift `x ↦ x - 1/2` is absorbed in `a₀`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_L_exists_mid (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ) (Kn j : ℕ) (c : ℝ)
    (hτ : ∀ l < L, (schedLevel (schedStates (phase1State (a0 - αG / 2 ^ (i + 1)) αG b0 i) l)).τ'
      (schedStates (phase1State (a0 - αG / 2 ^ (i + 1)) αG b0 i) l) ≠ 0)
    (hβ : 0 < schedB (phase1State (a0 - αG / 2 ^ (i + 1)) αG b0 i) L) (hK : 0 < (Kn : ℝ))
    (hL : 0 < schedLens (phase1State (a0 - αG / 2 ^ (i + 1)) αG b0 i) n0 L)
    (δ : ℝ) (hδ : 0 < δ) :
    ∃ w : ℂ, ‖w - ∫ x in (1 / 4 : ℝ)..(3 / 4), phase1G (thetaG0 n0 a0 αG b0) i (x - 1 / 2) *
      (∫ y in (0 : ℝ)..(Kn : ℝ), cubicIntegrand Kn j x c y)‖ ≤ δ := by
  set B : ℝ := ((Kn : ℝ) ^ j)⁻¹ *
    Real.sqrt ((n0 : ℝ) * (schedLens (phase1State (a0 - αG / 2 ^ (i + 1)) αG b0 i) n0 L : ℝ)) with hB
  have hB0 : 0 ≤ B := by rw [hB]; positivity
  set δ₁ : ℝ := δ / (2 * (B + 1)) with hδ₁
  have hδ₁0 : 0 < δ₁ := by positivity
  obtain ⟨w, hw⟩ := phase1_lead_eval_exact n0 (a0 - αG / 2 ^ (i + 1)) αG b0 i L hτ (1 / 4) (3 / 4) c Kn j
    δ₁ (δ / 2) (by norm_num) hβ hK hδ₁0 (by positivity) hL
  refine ⟨w, ?_⟩
  have hfun : (fun x : ℝ => phase1G (thetaG0 n0 a0 αG b0) i (x - 1 / 2) *
        (∫ y in (0 : ℝ)..(Kn : ℝ), cubicIntegrand Kn j x c y)) =
      fun x => phase1G (thetaG0 n0 (a0 - αG / 2 ^ (i + 1)) αG b0) i x *
        (∫ y in (0 : ℝ)..(Kn : ℝ), cubicIntegrand Kn j x c y) := by
    funext x
    unfold phase1G thetaG0
    congr 2
    rw [pow_succ]
    field_simp
    ring
  rw [hfun, norm_sub_rev]
  refine hw.trans ?_
  have : B * δ₁ ≤ δ / 2 := by
    rw [hδ₁]
    calc B * (δ / (2 * (B + 1))) = δ / 2 * (B / (B + 1)) := by field_simp
      _ ≤ δ / 2 * 1 := by
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        rw [div_le_one (by linarith)]; linarith
      _ = δ / 2 := mul_one _
  linarith

theorem phase1_L_exists_edge (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ) (Kn j : ℕ) (c u v : ℝ) (huv : u ≤ v)
    (hτ : ∀ l < L, (schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l) ≠ 0)
    (hβ : 0 < schedB (phase1State a0 αG b0 i) L) (hK : 0 < (Kn : ℝ))
    (hL : 0 < schedLens (phase1State a0 αG b0 i) n0 L)
    (δ : ℝ) (hδ : 0 < δ) :
    ∃ w : ℂ, ‖w - ∫ x in u..v, phase1G (thetaG0 n0 a0 αG b0) i x *
      (∫ y in (0 : ℝ)..(Kn : ℝ), cubicIntegrand Kn j x c y)‖ ≤ δ := by
  set B : ℝ := ((Kn : ℝ) ^ j)⁻¹ *
    Real.sqrt ((n0 : ℝ) * (schedLens (phase1State a0 αG b0 i) n0 L : ℝ)) with hB
  have hB0 : 0 ≤ B := by rw [hB]; positivity
  set δ₁ : ℝ := δ / (2 * (B + 1)) with hδ₁
  have hδ₁0 : 0 < δ₁ := by positivity
  obtain ⟨w, hw⟩ := phase1_lead_eval_exact n0 a0 αG b0 i L hτ u v c Kn j
    δ₁ (δ / 2) huv hβ hK hδ₁0 (by positivity) hL
  refine ⟨w, ?_⟩
  rw [norm_sub_rev]
  refine hw.trans ?_
  have : B * δ₁ ≤ δ / 2 := by
    rw [hδ₁]
    calc B * (δ / (2 * (B + 1))) = δ / 2 * (B / (B + 1)) := by field_simp
      _ ≤ δ / 2 * 1 := by
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        rw [div_le_one (by linarith)]; linarith
      _ = δ / 2 := mul_one _
  linarith

end ThreeTen
end DirichletDivisor
