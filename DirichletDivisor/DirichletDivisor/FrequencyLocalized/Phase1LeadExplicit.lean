module

public import DirichletDivisor.FrequencyLocalized.KTermDispatch
public import DirichletDivisor.FrequencyLocalized.QuadPhaseLeadValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1 lead with explicit rem value
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem rem_double_eq_remI (c : ℝ) (Kn : ℕ) (j : ℕ) (u v : ℝ) (hK : 0 < (Kn : ℝ)) (G : ℝ → ℂ) :
    (∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
        ∫ x in u..v, G x * unitPhase (x * y)) =
      (((1 / (Kn : ℝ) : ℝ) : ℂ) ^ j) * remI c (Kn : ℝ) j u v 0 0 0 G := by
  unfold remI
  rw [← intervalIntegral.integral_const_mul]
  refine intervalIntegral.integral_congr (fun y _ => ?_)
  show _ = _
  unfold airyPhaseTerm
  have e1 : (∫ x in u..v, G x * unitPhase (x * y)) =
      ∫ x in u..v, unitPhase (0 + 0 * x + 0 * x ^ 2 + x * y) * G x := by
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    show _ = _
    simp [mul_comm]
  rw [e1]
  have e2 : unitPhase (c * y ^ 3) = Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      ((c : ℂ) * (y : ℂ) ^ 3 + ((0 : ℝ) : ℂ) * (y : ℂ) ^ 2 + ((0 : ℝ) : ℂ) * (y : ℂ) + ((0 : ℝ) : ℂ))) := by
    unfold unitPhase; push_cast; ring_nf
  rw [e2]
  push_cast
  rw [div_eq_mul_inv, mul_pow]
  ring


/-- **Phase 1 lead with an explicit rem value.** -/
theorem phase1_lead_explicit (n0 : ℕ) (a0 αG b0 : ℝ) (i L : ℕ)
    (hτ : ∀ l < L, (schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l) ≠ 0)
    (u v c : ℝ) (Kn j : ℕ) (ε εA ε2 εA2 δ2 η2 : ℝ) (R m : ℕ)
    (hβ : 0 < schedB (phase1State a0 αG b0 i) L) (hK : 0 < (Kn : ℝ)) (hw : 0 ≤ v - u)
    (hε : 0 < ε) (hεA : 0 < εA) (hε2 : 0 < ε2) (hεA2 : 0 < εA2) (hδ2 : 0 < δ2) (hη2 : 0 < η2)
    (h4 : 4 * Real.sqrt (schedB (phase1State a0 αG b0 i) L) ≤ (Kn : ℝ) * |(-1 : ℝ)|)
    (hcond : 64 * (Kn : ℝ) ^ (2 * j + 6) ≤
      ε ^ 2 * ((Kn : ℝ) * Real.sqrt (schedB (phase1State a0 αG b0 i) L) * |(-1 : ℝ)|)) :
    let s0 := phase1State a0 αG b0 i
    ‖(∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
          l53G (phase1G (thetaG0 n0 a0 αG b0) i) 0 y u v) -
        (((1 / (Kn : ℝ) : ℝ) : ℂ) ^ j) *
          schedRemVal s0 n0 L 0 0 0 c (Kn : ℝ) u v ε2 εA2 δ2 η2 j R m -
        phase1LeadVal n0 a0 αG b0 i L u v c Kn j εA‖ ≤
      (∑ k ∈ range (schedLens s0 n0 L),
        ‖leadWt n0 a0 αG b0 i L u Kn j k‖ *
          lemma55LargeErrAbs (schedB s0 L) (-1) (Kn : ℝ) (v - u)
            (quadCut (schedB s0 L) (-1) (Kn : ℝ)) ε εA j) +
        (1 / (Kn : ℝ)) ^ j * schedRemErr s0 n0 L 0 0 0 c (Kn : ℝ) u v ε2 εA2 δ2 η2 j R m := by
  intro s0
  simp only [s0]
  have hmain := phase1_lead_value n0 a0 αG b0 i L
    (fun l => mordellK |(schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l)|) hτ
    (fun l _ => mordellK_diff1 _ (abs_pos.2 (hτ l ‹_›)))
    (fun l _ => mordellK_diff2_of_pos _ (abs_pos.2 (hτ l ‹_›))) u v c Kn j ε εA hβ hK hw hε hεA h4 hcond
  have hrem := schedRem_value s0 n0 L 0 0 0 c (Kn : ℝ) u v ε2 εA2 δ2 η2 j R m
    (fun l hl => abs_pos.2 (hτ l hl)) hK (by linarith) hε2 hεA2 hδ2 hη2
  have hb := rem_double_eq_remI c Kn j u v hK
    (schedRem s0 n0 (fun l => mordellK |(schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ'
      (schedStates (phase1State a0 αG b0 i) l)|) L)
  simp only [] at hmain
  rw [hb] at hmain
  set A := ∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
          l53G (phase1G (thetaG0 n0 a0 αG b0) i) 0 y u v
  set Rm := remI c (Kn : ℝ) j u v 0 0 0 (schedRem s0 n0 (fun l => mordellK
    |(schedLevel (schedStates (phase1State a0 αG b0 i) l)).τ' (schedStates (phase1State a0 αG b0 i) l)|) L)
  set Vl := schedRemVal s0 n0 L 0 0 0 c (Kn : ℝ) u v ε2 εA2 δ2 η2 j R m
  set P := phase1LeadVal n0 a0 αG b0 i L u v c Kn j εA
  set cc : ℂ := (((1 / (Kn : ℝ) : ℝ) : ℂ) ^ j)
  have hcn : ‖cc‖ = (1 / (Kn : ℝ)) ^ j := by
    simp only [cc, norm_pow, Complex.norm_real, Real.norm_eq_abs]
    rw [abs_of_nonneg (by positivity)]
  calc ‖A - cc * Vl - P‖ = ‖(A - cc * Rm - P) + cc * (Rm - Vl)‖ := by congr 1; ring
    _ ≤ ‖A - cc * Rm - P‖ + ‖cc‖ * ‖Rm - Vl‖ := (norm_add_le _ _).trans (by rw [norm_mul])
    _ ≤ _ := by
      rw [hcn]
      exact add_le_add hmain (mul_le_mul_of_nonneg_left hrem (by positivity))

end ThreeTen
end DirichletDivisor
