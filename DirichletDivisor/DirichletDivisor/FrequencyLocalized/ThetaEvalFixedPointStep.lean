module

public import DirichletDivisor.FrequencyLocalized.MordellBoundaryConcreteFixedPoint
public import DirichletDivisor.FrequencyLocalized.ThetaEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# One fixed-point theta-reduction step

This module joins the already-certified prefactor word to a recursively
supplied fixed-point theta value and two fixed-point boundary values. The only
rounded operation in the step is the prefactor multiplication; Gaussian
addition/subtraction and optional conjugation are exact in the integer-word
representation.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The error bound already proved for the complete fixed-point theta prefactor. -/
noncomputable def thetaPrefactorFxTotalErrorBound
    (q P : ℕ) (τ : ℝ) : ℝ :=
  2 / 2 ^ (q + 2) +
    (1 / Real.sqrt (2 * τ) + 1 / 2 ^ (q + 2)) *
      thetaRationalPhaseError q P

theorem thetaPrefactorFxTotalErrorBound_nonneg
    (q P : ℕ) (τ : ℝ) (hτ : 0 < τ) :
    0 ≤ thetaPrefactorFxTotalErrorBound q P τ := by
  unfold thetaPrefactorFxTotalErrorBound thetaRationalPhaseError
  positivity

/-- One fixed-point step of the no-direct-sum theta recursion. The Boolean
records whether normalization asks us to conjugate the recursive value. -/
noncomputable def thetaEvalFixedPointStep
    (q P S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
    (hτpos : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (conjugate : Bool) (previous boundaryMN boundary00 : GFx) : GFx :=
  GFx.add
    (GFx.mulR (q + 2)
      (thetaPrefactorFx q P S D z τ hz hτRat hτpos hτ4)
      (if conjugate then mordellGFxConj previous else previous))
    (GFx.sub boundaryMN boundary00)

/-- The fixed-point step has the expected decoded algebraic form, with just
the one rounded prefactor product left visible. -/
theorem thetaEvalFixedPointStep_val
    (q P S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
    (hτpos : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (conjugate : Bool) (previous boundaryMN boundary00 : GFx) :
    GFx.val (q + 2)
        (thetaEvalFixedPointStep q P S D z τ hz hτRat hτpos hτ4
          conjugate previous boundaryMN boundary00) =
      GFx.val (q + 2)
          (GFx.mulR (q + 2)
            (thetaPrefactorFx q P S D z τ hz hτRat hτpos hτ4)
            (if conjugate then mordellGFxConj previous else previous)) +
        (GFx.val (q + 2) boundaryMN - GFx.val (q + 2) boundary00) := by
  simp [thetaEvalFixedPointStep, GFx.val_add, GFx.val_sub]

/-- Error propagation for one complete theta-reduction step.

The recursive value and the two boundary values are supplied with their
individual error and magnitude contracts. The concrete boundary-word theorem
can discharge the boundary contracts. -/
theorem thetaEvalFixedPointStep_error
    (q P S D : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
    (hτpos : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (conjugate : Bool) (previousHat boundaryMNHat boundary00Hat : GFx)
    (previous boundaryMN boundary00 : ℂ)
    (εprevious Bprevious εMN ε00 : ℝ)
    (hq : 5 ≤ q) (hP : 10 ≤ P)
    (hBprevious : 0 ≤ Bprevious)
    (hprevious :
      ‖GFx.val (q + 2) previousHat - previous‖ ≤ εprevious)
    (hpreviousNorm : ‖previous‖ ≤ Bprevious)
    (hboundaryMN :
      ‖GFx.val (q + 2) boundaryMNHat - boundaryMN‖ ≤ εMN)
    (hboundary00 :
      ‖GFx.val (q + 2) boundary00Hat - boundary00‖ ≤ ε00) :
    ‖GFx.val (q + 2)
        (thetaEvalFixedPointStep q P S D z τ hz hτRat hτpos hτ4
          conjugate previousHat boundaryMNHat boundary00Hat) -
        (thetaPrefactor z τ * thetaConjIf conjugate previous +
          (boundaryMN - boundary00))‖ ≤
      1 / 2 ^ (q + 2) +
        (1 / Real.sqrt (2 * τ) +
          thetaPrefactorFxTotalErrorBound q P τ) * εprevious +
        thetaPrefactorFxTotalErrorBound q P τ * Bprevious +
        εMN + ε00 := by
  let p : ℕ := q + 2
  let δ : ℝ := thetaPrefactorFxTotalErrorBound q P τ
  let prefWord : GFx :=
    thetaPrefactorFx q P S D z τ hz hτRat hτpos hτ4
  let prefVal : ℂ := GFx.val p prefWord
  let previousWord : GFx :=
    if conjugate then mordellGFxConj previousHat else previousHat
  let previousHatVal : ℂ := thetaConjIf conjugate (GFx.val p previousHat)
  let previousExactVal : ℂ := thetaConjIf conjugate previous
  have hδ : 0 ≤ δ := by
    exact thetaPrefactorFxTotalErrorBound_nonneg q P τ hτpos
  have hAδ : 0 ≤ 1 / Real.sqrt (2 * τ) + δ := by positivity
  have hroot : 0 < Real.sqrt (2 * τ) := Real.sqrt_pos.2 (by positivity)
  have hprefExactNorm :
      ‖thetaPrefactor z τ‖ = 1 / Real.sqrt (2 * τ) := by
    unfold thetaPrefactor
    rw [norm_div, unitPhase_norm]
    have hnr : ‖((Real.sqrt (2 * τ) : ℝ) : ℂ)‖ = Real.sqrt (2 * τ) := by
      first
        | exact Complex.norm_of_nonneg hroot.le
        | simp [abs_of_pos hroot]
    rw [hnr]
  have hpref0 :=
    thetaPrefactorFx_error q P S D z τ hz hτRat hτpos hτ4 hq hP
  have hpref : ‖prefVal - thetaPrefactor z τ‖ ≤ δ := by
    simpa [prefVal, prefWord, p, δ, thetaPrefactorFxTotalErrorBound] using hpref0
  have hprefNorm :
      ‖prefVal‖ ≤ 1 / Real.sqrt (2 * τ) + δ := by
    calc
      ‖prefVal‖ = ‖(prefVal - thetaPrefactor z τ) + thetaPrefactor z τ‖ := by
        congr 1
        ring
      _ ≤ ‖prefVal - thetaPrefactor z τ‖ + ‖thetaPrefactor z τ‖ :=
        norm_add_le _ _
      _ ≤ δ + 1 / Real.sqrt (2 * τ) :=
        add_le_add hpref (le_of_eq hprefExactNorm)
      _ = 1 / Real.sqrt (2 * τ) + δ := by ring
  have hpreviousHatVal :
      GFx.val p previousWord = previousHatVal := by
    cases conjugate <;>
      simp [previousWord, previousHatVal, thetaConjIf, mordellGFxConj_val]
  have hpreviousConj :
      ‖previousHatVal - previousExactVal‖ ≤ εprevious := by
    show ‖thetaConjIf conjugate (GFx.val p previousHat) - thetaConjIf conjugate previous‖ ≤
      εprevious
    rw [norm_thetaConjIf_sub]
    exact hprevious
  have hpreviousExactNorm :
      ‖previousExactVal‖ = ‖previous‖ := by
    cases conjugate <;> simp [previousExactVal, thetaConjIf]
  have hproduct :
      ‖prefVal * previousHatVal -
          thetaPrefactor z τ * previousExactVal‖ ≤
        (1 / Real.sqrt (2 * τ) + δ) * εprevious +
          δ * Bprevious := by
    have hsplit :
        prefVal * previousHatVal -
            thetaPrefactor z τ * previousExactVal =
          prefVal * (previousHatVal - previousExactVal) +
            (prefVal - thetaPrefactor z τ) * previousExactVal := by
      ring
    rw [hsplit]
    calc
      ‖prefVal * (previousHatVal - previousExactVal) +
          (prefVal - thetaPrefactor z τ) * previousExactVal‖
          ≤ ‖prefVal * (previousHatVal - previousExactVal)‖ +
              ‖(prefVal - thetaPrefactor z τ) * previousExactVal‖ :=
            norm_add_le _ _
      _ = ‖prefVal‖ * ‖previousHatVal - previousExactVal‖ +
            ‖prefVal - thetaPrefactor z τ‖ * ‖previousExactVal‖ := by
              rw [norm_mul, norm_mul]
      _ ≤ (1 / Real.sqrt (2 * τ) + δ) * εprevious +
            δ * Bprevious := by
              have h1 :=
                mul_le_mul hprefNorm hpreviousConj (norm_nonneg _)
                  hAδ
              have h2 :=
                mul_le_mul hpref hpreviousNorm (norm_nonneg _)
                  hδ
              rw [hpreviousExactNorm]
              exact add_le_add h1 h2
  have hround0 := GFx.mulR_error p prefWord previousWord
  have hround :
      ‖GFx.val p (GFx.mulR p prefWord previousWord) -
          prefVal * previousHatVal‖ ≤ 1 / 2 ^ p := by
    simpa [prefVal, previousHatVal, previousWord, p, hpreviousHatVal] using hround0
  have hmulCombined :
      ‖GFx.val p (GFx.mulR p prefWord previousWord) -
          thetaPrefactor z τ * previousExactVal‖ ≤
        1 / 2 ^ p +
          (1 / Real.sqrt (2 * τ) + δ) * εprevious +
          δ * Bprevious := by
    calc
      ‖GFx.val p (GFx.mulR p prefWord previousWord) -
          thetaPrefactor z τ * previousExactVal‖
          ≤ ‖GFx.val p (GFx.mulR p prefWord previousWord) -
                prefVal * previousHatVal‖ +
              ‖prefVal * previousHatVal -
                thetaPrefactor z τ * previousExactVal‖ :=
            norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ 1 / 2 ^ p +
            ((1 / Real.sqrt (2 * τ) + δ) * εprevious +
              δ * Bprevious) :=
        add_le_add hround hproduct
      _ = 1 / 2 ^ p +
            (1 / Real.sqrt (2 * τ) + δ) * εprevious +
            δ * Bprevious := by ring
  have hboundaryDifference :
      ‖(GFx.val p boundaryMNHat - GFx.val p boundary00Hat) -
          (boundaryMN - boundary00)‖ ≤ εMN + ε00 := by
    have hsplit :
        (GFx.val p boundaryMNHat - GFx.val p boundary00Hat) -
            (boundaryMN - boundary00) =
          (GFx.val p boundaryMNHat - boundaryMN) -
            (GFx.val p boundary00Hat - boundary00) := by
      ring
    rw [hsplit]
    exact (norm_sub_le _ _).trans (add_le_add hboundaryMN hboundary00)
  have hstepVal :
      GFx.val p
          (thetaEvalFixedPointStep q P S D z τ hz hτRat hτpos hτ4
            conjugate previousHat boundaryMNHat boundary00Hat) =
        GFx.val p (GFx.mulR p prefWord previousWord) +
          (GFx.val p boundaryMNHat - GFx.val p boundary00Hat) := by
    simp [thetaEvalFixedPointStep, p, prefWord, previousWord,
      GFx.val_add, GFx.val_sub]
  calc
    ‖GFx.val p
        (thetaEvalFixedPointStep q P S D z τ hz hτRat hτpos hτ4
          conjugate previousHat boundaryMNHat boundary00Hat) -
        (thetaPrefactor z τ * thetaConjIf conjugate previous +
          (boundaryMN - boundary00))‖
        =
      ‖(GFx.val p (GFx.mulR p prefWord previousWord) -
            thetaPrefactor z τ * previousExactVal) +
          ((GFx.val p boundaryMNHat - GFx.val p boundary00Hat) -
            (boundaryMN - boundary00))‖ := by
          have hE : previousExactVal = thetaConjIf conjugate previous := rfl
          rw [hstepVal, hE]
          congr 1
          ring
    _ ≤ ‖GFx.val p (GFx.mulR p prefWord previousWord) -
          thetaPrefactor z τ * previousExactVal‖ +
          ‖(GFx.val p boundaryMNHat - GFx.val p boundary00Hat) -
            (boundaryMN - boundary00)‖ := norm_add_le _ _
    _ ≤ 1 / 2 ^ p +
          (1 / Real.sqrt (2 * τ) + δ) * εprevious +
          δ * Bprevious + (εMN + ε00) :=
        add_le_add hmulCombined hboundaryDifference
    _ = 1 / 2 ^ (q + 2) +
          (1 / Real.sqrt (2 * τ) +
            thetaPrefactorFxTotalErrorBound q P τ) * εprevious +
          thetaPrefactorFxTotalErrorBound q P τ * Bprevious +
          εMN + ε00 := by
          simp [p, δ]
          <;> ring

end ThreeTen
end DirichletDivisor
