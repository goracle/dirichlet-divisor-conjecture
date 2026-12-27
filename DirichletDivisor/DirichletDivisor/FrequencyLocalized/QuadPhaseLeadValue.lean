module

public import DirichletDivisor.FrequencyLocalized.QuadPhaseLead55
public import DirichletDivisor.FrequencyLocalized.Lemma55FamilyValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1 lead integral, large `β`, with explicit value
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- The weight of the `k`-th Lemma 5.5 band in the lead decomposition. -/
noncomputable def leadWt (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ) (u : ℝ) (Kn j : ℕ) (k : ℕ) : ℂ :=
  let s0 := phase1State a0 αG b0 i
  ((Kn : ℂ) ^ j)⁻¹ *
      (schedD s0 L * unitPhase ((schedStates s0 L).1 * k + (schedStates s0 L).2.2 * (k : ℝ) ^ 2)) *
      unitPhase (((schedStates s0 L).2.1 * k - schedA1 s0 L) * u - schedB s0 L * u ^ 2)

/-- The explicit lead value: `Σ_k wt_k · lemma55BandVal`. -/
noncomputable def phase1LeadVal (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ) (u v c : ℝ) (Kn j : ℕ)
    (εA : ℝ) : ℂ :=
  let s0 := phase1State a0 αG b0 i
  ∑ k ∈ range (schedLens s0 n0 L),
    leadWt n0 a0 αG b0 i L u Kn j k *
      lemma55BandVal u (((schedStates s0 L).2.1 * k - schedA1 s0 L) - 2 * schedB s0 L * u)
        (schedB s0 L) (-1) c (Kn : ℝ) (v - u) εA j

theorem phase1_lead_value (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ) (K : ℕ → ℝ → ℂ)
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
    ‖(∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
          l53G (phase1G (thetaG0 n0 a0 αG b0) i) 0 y u v) -
        (∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
          ∫ x in u..v, schedRem s0 n0 K L x * unitPhase (x * y)) -
        phase1LeadVal n0 a0 αG b0 i L u v c Kn j εA‖ ≤
      ∑ k ∈ range (schedLens s0 n0 L),
        ‖leadWt n0 a0 αG b0 i L u Kn j k‖ *
          lemma55LargeErrAbs (schedB s0 L) (-1) (Kn : ℝ) (v - u)
            (quadCut (schedB s0 L) (-1) (Kn : ℝ)) ε εA j := by
  intro s0
  have hfam := lemma55_family_value (range (schedLens s0 n0 L))
    (fun _ => u) (fun k => ((schedStates s0 L).2.1 * k - schedA1 s0 L) - 2 * schedB s0 L * u)
    (fun _ => schedB s0 L) (fun _ => (-1 : ℝ)) (fun _ => c) (fun _ => (Kn : ℝ))
    (fun _ => v - u) (fun _ => ε) (fun _ => εA) (fun _ => j)
    (leadWt n0 a0 αG b0 i L u Kn j)
    (fun _ _ => hβ) (fun _ _ => hK) (fun _ _ => by norm_num) (fun _ _ => hw)
    (fun _ _ => hε) (fun _ _ => hεA) (fun _ _ => h4) (fun _ _ => hcond)
  have hd := phase1_lead_outer_decomp n0 a0 αG b0 i L K hτ hD1 hD2 u v c Kn j
  simp only at hd
  rw [hd, add_sub_cancel_right]
  exact hfam

end ThreeTen
end DirichletDivisor
