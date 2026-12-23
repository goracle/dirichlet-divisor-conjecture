module

public import DirichletDivisor.FrequencyLocalized.MordellBoundaryCenteredRep
public import DirichletDivisor.FrequencyLocalized.MordellKernelNegativeShiftFixedPoint

@[expose] public section

set_option linter.style.whitespace false

/-!
# Signed fixed-point shifts from a centered Mordell boundary representative

The rational-centering layer produces u = u₀ + k with
|u₀| ≤ 1/2. This module turns that data into a certified fixed-point
kernel word for either sign of k, using the previously proved forward and
reverse shift evaluators.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The centered rational component of a representative. -/
noncomputable def mordellCenteredRationalValue
    {B : ℕ} {x : ℝ} (R : MordellCenteredRationalRep B x) : ℝ :=
  (R.numerator : ℝ) / (R.denominator : ℝ)

/-- The centered rational component has a ThetaZRat witness with the
same positive denominator bound. -/
theorem mordellCenteredRationalValue_thetaZRat
    {B : ℕ} {x : ℝ} (R : MordellCenteredRationalRep B x) :
    ThetaZRat B (mordellCenteredRationalValue R) := by
  let d : ℕ := Int.toNat R.denominator
  have hdZ : (d : ℤ) = R.denominator := by
    dsimp [d]
    exact Int.toNat_of_nonneg (le_of_lt R.denominator_pos)
  have hdR : (d : ℝ) = (R.denominator : ℝ) := by
    exact_mod_cast hdZ
  have hdPos : 0 < d := by
    have : (0 : ℤ) < (d : ℤ) := by rw [hdZ]; exact R.denominator_pos
    exact_mod_cast this
  have hdLe : d ≤ B := by
    have h : (d : ℤ) ≤ (B : ℤ) := by
      rw [hdZ]
      exact R.denominator_le
    exact_mod_cast h
  refine ⟨R.numerator, d, hdPos, hdLe, ?_⟩
  dsimp [mordellCenteredRationalValue]
  rw [hdR]

/-- Natural magnitude of a signed integer shift. -/
def mordellCenteredShiftMagnitude (k : ℤ) : ℕ :=
  Int.toNat (abs k)

/-- The natural magnitude decodes to the integer absolute value. -/
theorem mordellCenteredShiftMagnitude_cast (k : ℤ) :
    ((mordellCenteredShiftMagnitude k : ℕ) : ℤ) = abs k := by
  exact Int.toNat_of_nonneg (abs_nonneg k)

/-- For a nonnegative shift, its natural magnitude is exactly the shift. -/
theorem mordellCenteredShiftMagnitude_of_nonneg
    (k : ℤ) (hk : 0 ≤ k) :
    ((mordellCenteredShiftMagnitude k : ℕ) : ℝ) = (k : ℝ) := by
  have h := mordellCenteredShiftMagnitude_cast k
  rw [abs_of_nonneg hk] at h
  exact_mod_cast h

/-- For a negative shift, its natural magnitude is the negated shift. -/
theorem mordellCenteredShiftMagnitude_of_neg
    (k : ℤ) (hk : k < 0) :
    ((mordellCenteredShiftMagnitude k : ℕ) : ℝ) = -(k : ℝ) := by
  have h := mordellCenteredShiftMagnitude_cast k
  rw [abs_of_neg hk] at h
  exact_mod_cast h

/-- Fixed-point kernel word obtained by shifting a centered base word in
the direction indicated by the representative's integer quotient. -/
noncomputable def mordellKernelBoundaryCenteredShiftWord
    {B : ℕ} {x : ℝ} (q P D : ℕ) (τ : ℝ)
    (R : MordellCenteredRationalRep B x)
    (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (kHat : GFx) : GFx :=
  let v := mordellCenteredRationalValue R
  let hv := mordellCenteredRationalValue_thetaZRat R
  let b := mordellCenteredShiftMagnitude R.shift
  if hs : 0 ≤ R.shift then
    mordellKIntegerShiftFixedPointFx q P B D b τ v hv hτ hτ0 hτ4 kHat
  else
    mordellKIntegerShiftNegativeFixedPointFx q P B D b τ v hv hτ hτ0 hτ4 kHat

/-- Error theorem for the signed centered shift. The positive and negative
branches use their respective recurrence; both have the same linear error
bound in the absolute shift length. -/
theorem mordellKernelBoundaryCenteredShiftWord_error
    {B : ℕ} {x : ℝ} (q P D : ℕ) (τ : ℝ)
    (R : MordellCenteredRationalRep B x)
    (hτ : ThetaTauRat D τ) (hτ0 : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hq : 5 ≤ q) (hP : 10 ≤ P)
    (kHat : GFx) (εBase : ℝ)
    (hBase :
      ‖GFx.val (q + 2) kHat -
        mordellK τ (mordellCenteredRationalValue R)‖ ≤ εBase) :
    ‖GFx.val (q + 2)
        (mordellKernelBoundaryCenteredShiftWord q P D τ R hτ hτ0 hτ4 kHat) -
      mordellK τ x‖ ≤
      εBase + (mordellCenteredShiftMagnitude R.shift : ℝ) *
        mordellKShiftGaussianFxErrorBound q P τ := by
  let v := mordellCenteredRationalValue R
  let b := mordellCenteredShiftMagnitude R.shift
  have hv : ThetaZRat B v := mordellCenteredRationalValue_thetaZRat R
  by_cases hs : 0 ≤ R.shift
  · have hbR := mordellCenteredShiftMagnitude_of_nonneg R.shift hs
    have hx : x = v + (b : ℝ) := by
      rw [R.value_eq]
      dsimp [v]
      rw [hbR]
      simp only [mordellCenteredRationalValue]
    rw [mordellKernelBoundaryCenteredShiftWord, dif_pos hs]
    change
      ‖GFx.val (q + 2)
          (mordellKIntegerShiftFixedPointFx q P B D b τ v hv hτ hτ0 hτ4 kHat) -
        mordellK τ x‖ ≤
        εBase + (b : ℝ) * mordellKShiftGaussianFxErrorBound q P τ
    rw [hx]
    exact mordellKIntegerShiftFixedPointFx_error q P B D b τ v hv
      hτ hτ0 hτ4 hq hP kHat εBase hBase
  · have hsneg : R.shift < 0 := lt_of_not_ge hs
    have hbR := mordellCenteredShiftMagnitude_of_neg R.shift hsneg
    have hx : x = v - (b : ℝ) := by
      rw [R.value_eq]
      dsimp [v]
      rw [hbR]
      unfold mordellCenteredRationalValue
      ring
    rw [mordellKernelBoundaryCenteredShiftWord, dif_neg hs]
    change
      ‖GFx.val (q + 2)
          (mordellKIntegerShiftNegativeFixedPointFx
            q P B D b τ v hv hτ hτ0 hτ4 kHat) -
        mordellK τ x‖ ≤
        εBase + (b : ℝ) * mordellKShiftGaussianFxErrorBound q P τ
    rw [hx]
    exact mordellKIntegerShiftNegativeFixedPointFx_error q P B D b τ v hv
      hτ hτ0 hτ4 hq hP kHat εBase hBase


/-- Signed fixed-point shift word specialized to the actual theta-boundary
argument. The rational centering and its signed quotient are constructed
internally from z and τ. -/
noncomputable def mordellKernelBoundarySignedShiftWord
    (q P S D boundaryM boundaryN : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
    (hτ0 : 0 < τ) (hτ4 : τ ≤ 1 / 4) (kHat : GFx) : GFx :=
  mordellKernelBoundaryCenteredShiftWord q P D τ
    (mordellKernelBoundaryCenteredRep S D boundaryM boundaryN z τ hz hτ)
    hτ hτ0 hτ4 kHat

/-- End-to-end shift error for the actual Mordell boundary argument, given
a certified kernel word at its centered rational representative. -/
theorem mordellKernelBoundarySignedShiftWord_error
    (q P S D boundaryM boundaryN : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
    (hτ0 : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hq : 5 ≤ q) (hP : 10 ≤ P) (kHat : GFx) (εBase : ℝ)
    (hBase :
      ‖GFx.val (q + 2) kHat -
        mordellK τ
          (mordellCenteredRationalValue
            (mordellKernelBoundaryCenteredRep
              S D boundaryM boundaryN z τ hz hτ))‖ ≤ εBase) :
    ‖GFx.val (q + 2)
        (mordellKernelBoundarySignedShiftWord
          q P S D boundaryM boundaryN z τ hz hτ hτ0 hτ4 kHat) -
      mordellK τ (mordellKernelBoundaryArg boundaryM boundaryN z τ)‖ ≤
      εBase +
        (mordellCenteredShiftMagnitude
          (mordellKernelBoundaryCenteredRep
            S D boundaryM boundaryN z τ hz hτ).shift : ℝ) *
          mordellKShiftGaussianFxErrorBound q P τ := by
  exact mordellKernelBoundaryCenteredShiftWord_error
    q P D τ
    (mordellKernelBoundaryCenteredRep S D boundaryM boundaryN z τ hz hτ)
    hτ hτ0 hτ4 hq hP kHat εBase hBase

end ThreeTen
end DirichletDivisor
