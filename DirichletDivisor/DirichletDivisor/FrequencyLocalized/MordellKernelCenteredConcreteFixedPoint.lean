module

public import DirichletDivisor.FrequencyLocalized.MordellBoundaryConcreteFixedPoint
public import DirichletDivisor.FrequencyLocalized.MordellBoundarySignedShiftFixedPoint

@[expose] public section

set_option linter.style.whitespace false

/-!
# Concrete fixed-point Mordell kernel at a centered rational argument

The centered rational representative supplies the exact numerator and
denominator for the two half-line streams. This module assembles those streams
into a fixed-point Mordell-kernel word and proves its error directly from the
concrete positive and reflected half-line certificates.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Natural denominator extracted from a centered rational representative. -/
def mordellCenteredRationalDenominator
    {B : ℕ} {x : ℝ} (R : MordellCenteredRationalRep B x) : ℕ :=
  Int.toNat R.denominator

/-- The extracted natural denominator is positive and does not exceed B. -/
theorem mordellCenteredRationalDenominator_spec
    {B : ℕ} {x : ℝ} (R : MordellCenteredRationalRep B x) :
    0 < mordellCenteredRationalDenominator R ∧
      mordellCenteredRationalDenominator R ≤ B := by
  have hdZ :
      ((mordellCenteredRationalDenominator R : ℕ) : ℤ) = R.denominator := by
    exact Int.toNat_of_nonneg (le_of_lt R.denominator_pos)
  constructor
  · have hpos : (0 : ℤ) <
        ((mordellCenteredRationalDenominator R : ℕ) : ℤ) := by
      rw [hdZ]
      exact R.denominator_pos
    exact_mod_cast hpos
  · have hle : ((mordellCenteredRationalDenominator R : ℕ) : ℤ) ≤ B := by
      rw [hdZ]
      exact R.denominator_le
    exact_mod_cast hle

/-- The centered rational value is represented by the extracted natural
denominator, without changing its numerator. -/
theorem mordellCenteredRationalValue_natDen
    {B : ℕ} {x : ℝ} (R : MordellCenteredRationalRep B x) :
    mordellCenteredRationalValue R =
      (R.numerator : ℝ) / (mordellCenteredRationalDenominator R : ℝ) := by
  have hdZ :
      ((mordellCenteredRationalDenominator R : ℕ) : ℤ) = R.denominator := by
    exact Int.toNat_of_nonneg (le_of_lt R.denominator_pos)
  have hdR :
      (mordellCenteredRationalDenominator R : ℝ) =
        (R.denominator : ℝ) := by
    exact_mod_cast hdZ
  simp only [mordellCenteredRationalValue]
  rw [hdR]

/-- Fixed-point Mordell-kernel word at the centered rational point, built
from the concrete positive/reflected E streams and concrete remainders. -/
noncomputable def mordellKernelCenteredConcreteWord
    (q P Q m N Jr K B sn sd : ℕ) (τ : ℝ)
    {x : ℝ} (R : MordellCenteredRationalRep B x) : GFx :=
  let uDen := mordellCenteredRationalDenominator R
  mordellKPairEffectiveWord q P K
    (mordellHalfPositiveConcreteEStream
      (q + 2) P Q m N sn sd R.numerator uDen)
    (mordellHalfNegativeConcreteEStream
      (q + 2) P Q m N sn sd R.numerator uDen)
    (mordellHalfPositiveConcreteRemainder
      (q + 2) P Q Jr sn sd R.numerator uDen K)
    (mordellHalfNegativeConcreteRemainder
      (q + 2) P Q Jr sn sd R.numerator uDen K)

/-- Concrete centered-kernel error. Both half-line streams use the exact
rational numerator and denominator extracted from the centered representative.
The remaining analytic input is the bound B on the sum of the two exact
half-line integrals. -/
theorem mordellKernelCenteredConcreteWord_error
    (q P Q m N Jr K B sn sd : ℕ) (τ : ℝ)
    {x : ℝ} (R : MordellCenteredRationalRep B x)
    (hsn : 0 < sn) (hsd : 0 < sd)
    (hτpos : 0 < τ) (hq : 5 ≤ q) (hP : 10 ≤ P)
    (hσrat : 2 * τ = (sn : ℝ) / sd)
    (hK : 1 ≤ K) (hJr : Jr ≤ N)
    (hNprecision : 8 * (N : ℝ) ≤ 2 ^ (q + 2))
    (Bhalf : ℝ)
    (hBhalf :
      ‖mordellHalf (2 * τ) (mordellCenteredRationalValue R) +
        mordellHalf (2 * τ) (-mordellCenteredRationalValue R)‖ ≤ Bhalf) :
    ‖GFx.val (q + 2)
        (mordellKernelCenteredConcreteWord
          q P Q m N Jr K B sn sd τ R) -
      mordellK τ (mordellCenteredRationalValue R)‖ ≤
      1 / 2 ^ (q + 2) +
        (1 + thetaRationalPhaseError q P) *
          (mordellHalfPositiveConcreteErrorBound
              (q + 2) P Q m N Jr sn sd R.numerator
              (mordellCenteredRationalDenominator R)
              (2 * τ) (mordellCenteredRationalValue R) K +
           mordellHalfNegativeConcreteErrorBound
              (q + 2) P Q m N Jr sn sd R.numerator
              (mordellCenteredRationalDenominator R)
              (2 * τ) (mordellCenteredRationalValue R) K) +
        thetaRationalPhaseError q P * Bhalf := by
  let u : ℝ := mordellCenteredRationalValue R
  let uDen : ℕ := mordellCenteredRationalDenominator R
  have huDen : 0 < uDen :=
    (mordellCenteredRationalDenominator_spec R).1
  have huDenB : uDen ≤ B :=
    (mordellCenteredRationalDenominator_spec R).2
  have hu : u = (R.numerator : ℝ) / (uDen : ℝ) := by
    dsimp [u, uDen]
    exact mordellCenteredRationalValue_natDen R
  have habs : |u| ≤ 1 / 2 := by
    dsimp [u, mordellCenteredRationalValue]
    exact R.centered_abs_le
  have hulo : -(1 / 2 : ℝ) ≤ u := (abs_le.mp habs).1
  have huhi : u ≤ 1 / 2 := (abs_le.mp habs).2
  have hσpos : 0 < 2 * τ := by linarith
  have hσ : (2 * τ) = (sn : ℝ) / sd := hσrat
  have huK : 0 < u + K := by
    have hKreal : (1 : ℝ) ≤ K := by exact_mod_cast hK
    linarith
  have hnegK : 0 < -u + K := by
    have hKreal : (1 : ℝ) ≤ K := by exact_mod_cast hK
    linarith
  have hplusNum :=
    mordellHalfPositiveRemainderNumerator_spec R.numerator uDen K u
      huDen hu hulo hK
  have hminusNum :=
    mordellHalfNegativeRemainderNumerator_spec R.numerator uDen K u
      huDen hu huhi hK
  let vnPlus : ℤ :=
    (mordellHalfPositiveRemainderNumerator R.numerator uDen K : ℕ)
  let vnMinus : ℤ :=
    (mordellHalfNegativeRemainderNumerator R.numerator uDen K : ℕ)
  have hvnPlus : 0 < vnPlus := by
    dsimp [vnPlus]
    exact_mod_cast hplusNum.1
  have hvnMinus : 0 < vnMinus := by
    dsimp [vnMinus]
    exact_mod_cast hminusNum.1
  have hremainPlus : u + K = (vnPlus : ℝ) / (uDen : ℝ) := by
    dsimp [vnPlus]
    exact hplusNum.2.symm
  have hremainMinus : -u + K = (vnMinus : ℝ) / (uDen : ℝ) := by
    dsimp [vnMinus]
    exact hminusNum.2.symm
  let ePlus := mordellHalfPositiveConcreteEStream
    (q + 2) P Q m N sn sd R.numerator uDen
  let eMinus := mordellHalfNegativeConcreteEStream
    (q + 2) P Q m N sn sd R.numerator uDen
  let rPlus := mordellHalfPositiveConcreteRemainder
    (q + 2) P Q Jr sn sd R.numerator uDen K
  let rMinus := mordellHalfNegativeConcreteRemainder
    (q + 2) P Q Jr sn sd R.numerator uDen K
  let εPlus := mordellHalfPositiveConcreteErrorBound
    (q + 2) P Q m N Jr sn sd R.numerator uDen (2 * τ) u K
  let εMinus := mordellHalfNegativeConcreteErrorBound
    (q + 2) P Q m N Jr sn sd R.numerator uDen (2 * τ) u K
  have hPlus :=
    mordellHalfPositiveEffectiveFx_error_concreteRemainder
      (q + 2) P Q m N Jr sn sd R.numerator uDen K (2 * τ) u
      hσpos hσ hP hsn hsd huDen hu hulo huK hJr
      vnPlus uDen hvnPlus huDen hremainPlus hNprecision
  have hMinus :=
    mordellHalfNegativeEffectiveFx_error_concreteRemainder
      (q + 2) P Q m N Jr sn sd R.numerator uDen K (2 * τ) u
      hσpos hσ hP hsn hsd huDen hu huhi hnegK hJr
      vnMinus uDen hvnMinus huDen hremainMinus hNprecision
  have hPlus' :
      ‖mordellHalfEffectiveFx (q + 2) K ePlus rPlus -
          mordellHalf (2 * τ) u‖ ≤ εPlus := by
    first
      | exact hPlus
      | (simpa [ePlus, rPlus, εPlus,
              mordellHalfPositiveConcreteEStream,
              mordellHalfPositiveConcreteRemainder,
              mordellHalfPositiveConcreteErrorBound,
              vnPlus] using hPlus)
  have hMinus' :
      ‖mordellHalfEffectiveFx (q + 2) K eMinus rMinus -
          mordellHalf (2 * τ) (-u)‖ ≤ εMinus := by
    first
      | exact hMinus
      | (simpa [eMinus, rMinus, εMinus,
              mordellHalfNegativeConcreteEStream,
              mordellHalfNegativeConcreteRemainder,
              mordellHalfNegativeConcreteErrorBound,
              vnMinus] using hMinus)
  have hkernel :=
    mordellKPairEffectiveWord_error q P K τ u hτpos hq hP
      ePlus eMinus rPlus rMinus εPlus εMinus Bhalf
      (by simpa [u] using hPlus')
      (by simpa [u] using hMinus')
      (by simpa [u] using hBhalf)
  have hword :
      mordellKernelCenteredConcreteWord
          q P Q m N Jr K B sn sd τ R =
        mordellKPairEffectiveWord q P K ePlus eMinus rPlus rMinus := by
    rfl
  rw [hword]
  simpa [εPlus, εMinus, u, thetaRationalPhaseError] using hkernel

end ThreeTen
end DirichletDivisor
