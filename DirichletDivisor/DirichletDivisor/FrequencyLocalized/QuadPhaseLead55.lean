module

public import DirichletDivisor.FrequencyLocalized.QuadPhaseRecentre
public import DirichletDivisor.FrequencyLocalized.Lemma55FamilySum

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Phase 1 lead integral through the Lemma 5.5 family sum

`phase1_lead_outer_decomp` writes the lead y-integral as a weighted sum of `quadOuterTermLin`
integrals (linear phase `η = u`, slope `θ = -1`, width `w = v - u`) plus the `rem` integral.
`lemma55_large_band_family` (now η-general) evaluates the sum up to `Σ ‖C_k‖ · err`.  This file
joins the two: lead integral `=` computable `v` `+` rem integral `+` error, with the error
controlled by the Lemma 5.5 large-β budget.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- **Lead integral, evaluated up to the Lemma 5.5 budget and the `rem` integral.** -/
theorem phase1_lead_family_approx (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ) (K : ℕ → ℝ → ℂ)
    (hτ : ∀ l < L, (schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l) ≠ 0)
    (hD1 : ∀ l < L, MordellDiff1 (K l) |(schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l)|)
    (hD2 : ∀ l < L, MordellDiff2 (K l) |(schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l)|) (u v c : ℝ) (Kn j : ℕ) (ε εA : ℝ)
    (hβ : 0 < schedB (phase1State a0 αG b0 i) L) (hK : 0 < (Kn : ℝ)) (hw : 0 ≤ v - u)
    (hε : 0 < ε) (hεA : 0 < εA)
    (h4 : 4 * Real.sqrt (schedB (phase1State a0 αG b0 i) L) ≤ (Kn : ℝ) * |(-1 : ℝ)|)
    (hcond : 64 * (Kn : ℝ) ^ (2 * j + 6) ≤
      ε ^ 2 * ((Kn : ℝ) * Real.sqrt (schedB (phase1State a0 αG b0 i) L) * |(-1 : ℝ)|)) :
    let s0 := phase1State a0 αG b0 i
    ∃ g : ℕ → ℝ, (∀ k ∈ range (schedLens s0 n0 L), 0 < g k) ∧
      (∀ k ∈ range (schedLens s0 n0 L), quadBudgetOK (schedB s0 L) (-1) (Kn : ℝ) (g k) j ε) ∧ ∃ w : ℂ,
      ‖(∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
          l53G (phase1G (thetaG0 n0 a0 αG b0) i) 0 y u v) -
        (∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
          ∫ x in u..v, schedRem s0 n0 K L x * unitPhase (x * y)) - w‖ ≤
        ∑ k ∈ range (schedLens s0 n0 L),
          ‖(((Kn : ℂ) ^ j)⁻¹ *
            (schedD s0 L * unitPhase ((schedStates s0 L).1 * k + (schedStates s0 L).2.2 * (k : ℝ) ^ 2)) *
            unitPhase (((schedStates s0 L).2.1 * k - schedA1 s0 L) * u - schedB s0 L * u ^ 2))‖ *
          lemma55LargeErrAbs (schedB s0 L) (-1) (Kn : ℝ) (v - u) (g k) ε εA j := by
  intro s0
  obtain ⟨g, hg, hbud, w, hw'⟩ := lemma55_large_band_family (range (schedLens s0 n0 L))
    (fun _ => u) (fun k => ((schedStates s0 L).2.1 * k - schedA1 s0 L) - 2 * schedB s0 L * u)
    (fun _ => schedB s0 L) (fun _ => (-1 : ℝ)) (fun _ => c) (fun _ => (Kn : ℝ))
    (fun _ => v - u) (fun _ => ε) (fun _ => εA) (fun _ => j)
    (fun k => (((Kn : ℂ) ^ j)⁻¹ *
      (schedD s0 L * unitPhase ((schedStates s0 L).1 * k + (schedStates s0 L).2.2 * (k : ℝ) ^ 2)) *
      unitPhase (((schedStates s0 L).2.1 * k - schedA1 s0 L) * u - schedB s0 L * u ^ 2)))
    (fun _ _ => hβ) (fun _ _ => hK) (fun _ _ => by norm_num) (fun _ _ => hw)
    (fun _ _ => hε) (fun _ _ => hεA) (fun _ _ => h4) (fun _ _ => hcond)
  refine ⟨g, hg, hbud, w, ?_⟩
  have hd := phase1_lead_outer_decomp n0 a0 αG b0 i L K hτ hD1 hD2 u v c Kn j
  simp only at hd
  rw [hd, add_sub_cancel_right]
  exact hw'

end ThreeTen
end DirichletDivisor
