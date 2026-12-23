module

public import DirichletDivisor.FrequencyLocalized.MordellBoundarySignedConcreteFixedPoint
public import DirichletDivisor.FrequencyLocalized.ThetaEvalFixedPointStep
public import DirichletDivisor.FrequencyLocalized.ThetaZeroLeaf

@[expose] public section

set_option linter.style.whitespace false

/-!
# Concrete fixed-point one-step theta evaluator

This module feeds the two signed, concrete Mordell boundary words into the
fixed-point theta recursion. It extracts the rational representation of
2τ internally, bounds the exact recursive theta sum by its number of unit
phase terms, and identifies the exact one-step target with the Mordell
shortening identity.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The trivial length bound for a finite theta sum. -/
theorem thetaSum_norm_le_length (n : ℕ) (z τ : ℝ) :
    ‖thetaSum n z τ‖ ≤ (n : ℝ) := by
  unfold thetaSum
  calc
    ‖∑ k ∈ Finset.range n, unitPhase (z * (k : ℝ) + τ * (k : ℝ) ^ 2)‖
        ≤ ∑ k ∈ Finset.range n,
            ‖unitPhase (z * (k : ℝ) + τ * (k : ℝ) ^ 2)‖ :=
          norm_sum_le _ _
    _ = ∑ k ∈ Finset.range n, (1 : ℝ) := by
          apply Finset.sum_congr rfl
          intro k hk
          exact unitPhase_norm _
    _ = (n : ℝ) := by simp

/-- Concrete signed boundary word, with the rational representation of
2τ extracted from its ThetaTauRat witness. -/
noncomputable def thetaEvalFixedPointConcreteBoundaryWord
    (q P Q C N Jr K S D boundaryM boundaryN : ℕ)
    (z τ : ℝ) (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
    (hτpos : 0 < τ) (hτ4 : τ ≤ 1 / 4) : GFx :=
  let T := thetaTauRat_natRep D τ hτRat hτpos
  mordellThetaBoundarySignedConcreteWord
    q P Q C N Jr K S D boundaryM boundaryN z τ hz hτRat hτpos hτ4
    T.numerator T.denominator

/-- Error budget for one fully concrete boundary word. -/
noncomputable def thetaEvalFixedPointConcreteBoundaryErrorBound
    (q P Q C N Jr K S D boundaryM boundaryN : ℕ)
    (z τ : ℝ) (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
    (hτpos : 0 < τ) (Bhalf : ℝ) : ℝ :=
  let E := mordellKernelBoundarySignedConcreteErrorBound
    q P Q C N Jr K S D boundaryM boundaryN
      (thetaTauRat_natRep D τ hτRat hτpos).numerator
      (thetaTauRat_natRep D τ hτRat hτpos).denominator z τ hz hτRat Bhalf
  let B := mordellKernelBoundarySignedConcreteMagnitudeBound
    S D boundaryM boundaryN z τ hz hτRat Bhalf
  1 / 2 ^ (q + 2) +
    (1 / 2) *
      (1 / 2 ^ (q + 2) +
        (1 + thetaRationalPhaseError q P) * E +
        thetaRationalPhaseError q P * B)

/-- One fixed-point theta-reduction step whose two boundary terms are built
from the concrete centered half-line evaluator and its signed shifts. -/
noncomputable def thetaEvalFixedPointConcreteStep
    (q P Q C N Jr K S D n : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
    (hτpos : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (previousHat : GFx) : GFx :=
  thetaEvalFixedPointStep q P S D z τ hz hτRat hτpos hτ4
    (thetaNZ z τ).2.2 previousHat
    (thetaEvalFixedPointConcreteBoundaryWord
      q P Q C N Jr K S D (thetaDualLen n τ) n
      z τ hz hτRat hτpos hτ4)
    (thetaEvalFixedPointConcreteBoundaryWord
      q P Q C N Jr K S D 0 0 z τ hz hτRat hτpos hτ4)

/-- The two recursive parameters remain rational after the dual step:
the linear denominator grows by at most D, while the quadratic denominator
retains the same D bound. -/
theorem thetaEvalFixedPointConcreteStep_dualRationality
    (S D : ℕ) (z τ : ℝ) (hz : ThetaZRat S z)
    (hτRat : ThetaTauRat D τ) (hτpos : 0 < τ) (hτ4 : τ ≤ 1 / 4) :
    ThetaZRat (S * D) (thetaNZ z τ).1 ∧
      ThetaTauRat D (thetaNZ z τ).2.1 := by
  exact ⟨thetaZRat_dual hz hτRat hτpos hτ4,
    thetaTauRat_dual hτRat hτpos hτ4 z⟩

/-- The concrete one-step evaluator has the same exact target as thetaSum.
The only remaining inputs are the previous-level fixed-point error and the
two centered paired-half-line magnitude bounds. -/
theorem thetaEvalFixedPointConcreteStep_error
    (q P Q C N Jr K S D n : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
    (hτpos : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hq : 5 ≤ q) (hP : 10 ≤ P)
    (hK : 1 ≤ K) (hJr : Jr ≤ N)
    (hNprecision : 8 * (N : ℝ) ≤ 2 ^ (q + 2))
    (previousHat : GFx) (εprevious : ℝ)
    (hprevious :
      ‖GFx.val (q + 2) previousHat -
        thetaSum (thetaDualLen n τ)
          (thetaNZ z τ).1 (thetaNZ z τ).2.1‖ ≤ εprevious)
    (BhalfMN : ℝ)
    (hBhalfMN :
      ‖mordellHalf (2 * τ)
          (mordellCenteredRationalValue
            (mordellKernelBoundaryCenteredRep
              S D (thetaDualLen n τ) n z τ hz hτRat)) +
        mordellHalf (2 * τ)
          (-(mordellCenteredRationalValue
            (mordellKernelBoundaryCenteredRep
              S D (thetaDualLen n τ) n z τ hz hτRat)))‖ ≤ BhalfMN)
    (Bhalf00 : ℝ)
    (hBhalf00 :
      ‖mordellHalf (2 * τ)
          (mordellCenteredRationalValue
            (mordellKernelBoundaryCenteredRep S D 0 0 z τ hz hτRat)) +
        mordellHalf (2 * τ)
          (-(mordellCenteredRationalValue
            (mordellKernelBoundaryCenteredRep S D 0 0 z τ hz hτRat)))‖ ≤ Bhalf00) :
    ‖GFx.val (q + 2)
        (thetaEvalFixedPointConcreteStep q P Q C N Jr K S D n z τ
          hz hτRat hτpos hτ4 previousHat) -
      thetaSum n z τ‖ ≤
      1 / 2 ^ (q + 2) +
        (1 / Real.sqrt (2 * τ) +
          thetaPrefactorFxTotalErrorBound q P τ) * εprevious +
        thetaPrefactorFxTotalErrorBound q P τ * (thetaDualLen n τ : ℝ) +
        thetaEvalFixedPointConcreteBoundaryErrorBound
          q P Q C N Jr K S D (thetaDualLen n τ) n
          z τ hz hτRat hτpos BhalfMN +
        thetaEvalFixedPointConcreteBoundaryErrorBound
          q P Q C N Jr K S D 0 0 z τ hz hτRat hτpos Bhalf00 := by
  let T := thetaTauRat_natRep D τ hτRat hτpos
  let mDual := thetaDualLen n τ
  let previous : ℂ :=
    thetaSum mDual (thetaNZ z τ).1 (thetaNZ z τ).2.1
  let boundaryMN : ℂ := thetaBoundary (mordellK τ) z τ mDual n
  let boundary00 : ℂ := thetaBoundary (mordellK τ) z τ 0 0
  let boundaryMNHat : GFx :=
    thetaEvalFixedPointConcreteBoundaryWord
      q P Q C N Jr K S D mDual n z τ hz hτRat hτpos hτ4
  let boundary00Hat : GFx :=
    thetaEvalFixedPointConcreteBoundaryWord
      q P Q C N Jr K S D 0 0 z τ hz hτRat hτpos hτ4
  let εMN : ℝ :=
    thetaEvalFixedPointConcreteBoundaryErrorBound
      q P Q C N Jr K S D mDual n z τ hz hτRat hτpos BhalfMN
  let ε00 : ℝ :=
    thetaEvalFixedPointConcreteBoundaryErrorBound
      q P Q C N Jr K S D 0 0 z τ hz hτRat hτpos Bhalf00
  have hsn : 0 < T.numerator := T.numerator_pos
  have hsd : 0 < T.denominator := T.denominator_pos
  have hσrat : 2 * τ = (T.numerator : ℝ) / (T.denominator : ℝ) := by
    calc
      2 * τ =
          2 * ((T.numerator : ℝ) /
            (2 * (T.denominator : ℝ))) :=
        congrArg (fun x : ℝ => 2 * x) T.value_eq
      _ = (T.numerator : ℝ) / (T.denominator : ℝ) := by
        have hd : (T.denominator : ℝ) ≠ 0 := by
          exact_mod_cast T.denominator_pos.ne'
        field_simp [hd]
        <;> ring
  have hMNraw :=
    mordellThetaBoundarySignedConcreteWord_error
      q P Q C N Jr K S D mDual n z τ hz hτRat hτpos hτ4
      T.numerator T.denominator hsn hsd hσrat hq hP hK hJr hNprecision
      BhalfMN hBhalfMN
  have h00raw :=
    mordellThetaBoundarySignedConcreteWord_error
      q P Q C N Jr K S D 0 0 z τ hz hτRat hτpos hτ4
      T.numerator T.denominator hsn hsd hσrat hq hP hK hJr hNprecision
      Bhalf00 hBhalf00
  have hboundaryMN :
      ‖GFx.val (q + 2) boundaryMNHat - boundaryMN‖ ≤ εMN := by
    simpa [boundaryMNHat, εMN,
      thetaEvalFixedPointConcreteBoundaryWord,
      thetaEvalFixedPointConcreteBoundaryErrorBound, T, mDual] using hMNraw
  have hboundary00 :
      ‖GFx.val (q + 2) boundary00Hat - boundary00‖ ≤ ε00 := by
    simpa [boundary00Hat, ε00,
      thetaEvalFixedPointConcreteBoundaryWord,
      thetaEvalFixedPointConcreteBoundaryErrorBound, T] using h00raw
  have hBprevious : 0 ≤ (mDual : ℝ) := by positivity
  have hpreviousNorm : ‖previous‖ ≤ (mDual : ℝ) := by
    exact thetaSum_norm_le_length mDual (thetaNZ z τ).1 (thetaNZ z τ).2.1
  have hdual :
      thetaConjIf (thetaNZ z τ).2.2 previous =
        thetaSum mDual (z / (2 * τ)) (-1 / (4 * τ)) := by
    simpa [previous, thetaNZ] using
      (thetaSum_normalize' mDual (z / (2 * τ)) (-1 / (4 * τ))).symm
  have htarget :
      thetaPrefactor z τ * thetaConjIf (thetaNZ z τ).2.2 previous +
        (boundaryMN - boundary00) = thetaSum n z τ := by
    rw [hdual]
    exact (thetaSum_reduction (mordellK τ) τ hτpos
      (mordellK_diff1 τ hτpos) (mordellK_diff2_of_pos τ hτpos)
      z mDual n).symm
  have hstep :=
    thetaEvalFixedPointStep_error q P S D z τ hz hτRat hτpos hτ4
      (thetaNZ z τ).2.2 previousHat boundaryMNHat boundary00Hat
      previous boundaryMN boundary00 εprevious (mDual : ℝ) εMN ε00
      hq hP hBprevious hprevious hpreviousNorm hboundaryMN hboundary00
  change
    ‖GFx.val (q + 2)
        (thetaEvalFixedPointConcreteStep q P Q C N Jr K S D n z τ
          hz hτRat hτpos hτ4 previousHat) -
      thetaSum n z τ‖ ≤
      1 / 2 ^ (q + 2) +
        (1 / Real.sqrt (2 * τ) +
          thetaPrefactorFxTotalErrorBound q P τ) * εprevious +
        thetaPrefactorFxTotalErrorBound q P τ * (mDual : ℝ) +
        εMN + ε00
  rw [htarget] at hstep
  simpa [thetaEvalFixedPointConcreteStep,
    thetaEvalFixedPointConcreteBoundaryErrorBound,
    boundaryMNHat, boundary00Hat, εMN, ε00, mDual] using hstep

end ThreeTen
end DirichletDivisor
