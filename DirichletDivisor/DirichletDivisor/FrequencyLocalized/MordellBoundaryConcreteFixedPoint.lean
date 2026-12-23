module

public import DirichletDivisor.FrequencyLocalized.MordellKernelPairFixedPoint

@[expose] public section

set_option linter.style.whitespace false

/-!
# Concrete rational-stream Mordell boundary evaluator

This module removes the remaining abstract E-stream and remainder-word
inputs from the fixed-point boundary certificate. The two shifted E streams
and the factorial/reciprocal-rate remainder are assembled from their actual
integer constructors.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Numerator of u+K over u_d, in the natural representation used by the
positive half-line remainder word. -/
def mordellHalfPositiveRemainderNumerator (uNum : ℤ) (uDen K : ℕ) : ℕ :=
  Int.toNat (uNum + (K * uDen : ℕ))

/-- Numerator of -u+K over u_d, in the natural representation used by the
reflected half-line remainder word. -/
def mordellHalfNegativeRemainderNumerator (uNum : ℤ) (uDen K : ℕ) : ℕ :=
  Int.toNat (-uNum + (K * uDen : ℕ))

/-- The positive remainder numerator is strictly positive and represents
u+K whenever u is in the centered half-line interval and K is positive. -/
theorem mordellHalfPositiveRemainderNumerator_spec
    (uNum : ℤ) (uDen K : ℕ) (u : ℝ)
    (huDen : 0 < uDen) (hu : u = (uNum : ℝ) / uDen)
    (hulo : -(1 / 2 : ℝ) ≤ u) (hK : 1 ≤ K) :
    0 < mordellHalfPositiveRemainderNumerator uNum uDen K ∧
      (mordellHalfPositiveRemainderNumerator uNum uDen K : ℝ) /
          (uDen : ℝ) = u + K := by
  have huDenR : (0 : ℝ) < (uDen : ℝ) := by exact_mod_cast huDen
  have hratio : -(1 / 2 : ℝ) ≤ (uNum : ℝ) / (uDen : ℝ) := by
    rw [← hu]
    exact hulo
  have hmul := mul_le_mul_of_nonneg_right hratio huDenR.le
  have hcancel : (uNum : ℝ) / (uDen : ℝ) * (uDen : ℝ) = (uNum : ℝ) := by
    field_simp [huDenR.ne']
  rw [hcancel] at hmul
  have hbase : -(1 / 2 : ℝ) * (uDen : ℝ) ≤ (uNum : ℝ) := hmul
  have hKreal : (1 : ℝ) ≤ K := by exact_mod_cast hK
  have hnumR : 0 < (uNum : ℝ) + (K : ℝ) * (uDen : ℝ) := by
    nlinarith
  have hnumZ : 0 < uNum + (K * uDen : ℕ) := by
    have hnumR' :
        (0 : ℝ) < ((uNum + (K * uDen : ℕ) : ℤ) : ℝ) := by
      push_cast
      nlinarith [hnumR]
    exact_mod_cast hnumR'
  have htoNat :
      ((Int.toNat (uNum + (K * uDen : ℕ)) : ℕ) : ℤ) =
        uNum + (K * uDen : ℕ) :=
    Int.toNat_of_nonneg hnumZ.le
  have hpos : 0 < Int.toNat (uNum + (K * uDen : ℕ)) := by
    have hposZ : (0 : ℤ) < (Int.toNat (uNum + (K * uDen : ℕ)) : ℤ) := by
      rw [htoNat]
      exact hnumZ
    exact_mod_cast hposZ
  have hcast :
      (Int.toNat (uNum + (K * uDen : ℕ)) : ℝ) =
        (uNum : ℝ) + (K : ℝ) * (uDen : ℝ) := by
    exact_mod_cast htoNat
  constructor
  · simpa [mordellHalfPositiveRemainderNumerator] using hpos
  · rw [show mordellHalfPositiveRemainderNumerator uNum uDen K =
        Int.toNat (uNum + (K * uDen : ℕ)) by rfl, hcast, hu]
    field_simp [huDenR.ne']
    <;> ring

/-- The reflected remainder numerator is strictly positive and represents
-u+K whenever u is in the centered half-line interval and K is positive. -/
theorem mordellHalfNegativeRemainderNumerator_spec
    (uNum : ℤ) (uDen K : ℕ) (u : ℝ)
    (huDen : 0 < uDen) (hu : u = (uNum : ℝ) / uDen)
    (huhi : u ≤ 1 / 2) (hK : 1 ≤ K) :
    0 < mordellHalfNegativeRemainderNumerator uNum uDen K ∧
      (mordellHalfNegativeRemainderNumerator uNum uDen K : ℝ) /
          (uDen : ℝ) = -u + K := by
  have huDenR : (0 : ℝ) < (uDen : ℝ) := by exact_mod_cast huDen
  have hratio : (uNum : ℝ) / (uDen : ℝ) ≤ 1 / 2 := by
    rw [← hu]
    exact huhi
  have hmul := mul_le_mul_of_nonneg_right hratio huDenR.le
  have hcancel : (uNum : ℝ) / (uDen : ℝ) * (uDen : ℝ) = (uNum : ℝ) := by
    field_simp [huDenR.ne']
  rw [hcancel] at hmul
  have hbase : (uNum : ℝ) ≤ (1 / 2 : ℝ) * (uDen : ℝ) := hmul
  have hKreal : (1 : ℝ) ≤ K := by exact_mod_cast hK
  have hnumR : 0 < -(uNum : ℝ) + (K : ℝ) * (uDen : ℝ) := by
    nlinarith
  have hnumZ : 0 < -uNum + (K * uDen : ℕ) := by
    have hnumR' :
        (0 : ℝ) < ((-uNum + (K * uDen : ℕ) : ℤ) : ℝ) := by
      push_cast
      nlinarith [hnumR]
    exact_mod_cast hnumR'
  have htoNat :
      ((Int.toNat (-uNum + (K * uDen : ℕ)) : ℕ) : ℤ) =
        -uNum + (K * uDen : ℕ) :=
    Int.toNat_of_nonneg hnumZ.le
  have hpos : 0 < Int.toNat (-uNum + (K * uDen : ℕ)) := by
    have hposZ : (0 : ℤ) < (Int.toNat (-uNum + (K * uDen : ℕ)) : ℤ) := by
      rw [htoNat]
      exact hnumZ
    exact_mod_cast hposZ
  have hcast :
      (Int.toNat (-uNum + (K * uDen : ℕ)) : ℝ) =
        -(uNum : ℝ) + (K : ℝ) * (uDen : ℝ) := by
    exact_mod_cast htoNat
  constructor
  · simpa [mordellHalfNegativeRemainderNumerator] using hpos
  · rw [show mordellHalfNegativeRemainderNumerator uNum uDen K =
        Int.toNat (-uNum + (K * uDen : ℕ)) by rfl, hcast, hu]
    field_simp [huDenR.ne']
    <;> ring

/-- Concrete positive-shift E-word stream at the requested fixed-point scale. -/
def mordellHalfPositiveConcreteEStream
    (p P Q m N sn sd : ℕ) (uNum : ℤ) (uDen : ℕ) : ℕ → GFx :=
  fun l => mordellHalfPositiveEWord p P Q sn sd uNum uDen m N l

/-- Concrete reflected E-word stream at the requested fixed-point scale. -/
def mordellHalfNegativeConcreteEStream
    (p P Q m N sn sd : ℕ) (uNum : ℤ) (uDen : ℕ) : ℕ → GFx :=
  fun l => mordellHalfNegativeEWord p P Q sn sd uNum uDen m N l

/-- Concrete positive remainder word, using the rational rate u+K. -/
noncomputable def mordellHalfPositiveConcreteRemainder
    (p P Q Jr sn sd : ℕ) (uNum : ℤ) (uDen K : ℕ) : GFx :=
  mordellRapproxConcreteSumFx p P Jr sn sd
    (fun j => mordellRapproxWeightFxRat p P Q
      ((mordellHalfPositiveRemainderNumerator uNum uDen K : ℕ) : ℤ)
      uDen j)

/-- Concrete reflected remainder word, using the rational rate -u+K. -/
noncomputable def mordellHalfNegativeConcreteRemainder
    (p P Q Jr sn sd : ℕ) (uNum : ℤ) (uDen K : ℕ) : GFx :=
  mordellRapproxConcreteSumFx p P Jr sn sd
    (fun j => mordellRapproxWeightFxRat p P Q
      ((mordellHalfNegativeRemainderNumerator uNum uDen K : ℕ) : ℤ)
      uDen j)

/-- Explicit total error budget of the concrete positive half-line word. -/
noncomputable def mordellHalfPositiveConcreteErrorBound
    (p P Q m N Jr sn sd : ℕ) (uNum : ℤ) (uDen : ℕ)
    (σ u : ℝ) (K : ℕ) : ℝ :=
  2 * ∑ l ∈ Finset.range K,
      mordellHalfPositiveEErrorBound p P Q m N sn sd uNum uDen l +
    (Jr : ℝ) *
      (1 / 2 ^ p +
        mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd *
          mordellRapproxWeightFxRatNormSum Jr u K +
        (mordellCoefRecFiniteNormBound σ N +
          mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd) *
          mordellRapproxWeightFxRatErrorSum p P Q Jr u K) +
    RerrBd σ u K Jr

/-- Explicit total error budget of the concrete reflected half-line word. -/
noncomputable def mordellHalfNegativeConcreteErrorBound
    (p P Q m N Jr sn sd : ℕ) (uNum : ℤ) (uDen : ℕ)
    (σ u : ℝ) (K : ℕ) : ℝ :=
  2 * ∑ l ∈ Finset.range K,
      mordellHalfNegativeEErrorBound p P Q m N sn sd uNum uDen l +
    (Jr : ℝ) *
      (1 / 2 ^ p +
        mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd *
          mordellRapproxWeightFxRatNormSum Jr (-u) K +
        (mordellCoefRecFiniteNormBound σ N +
          mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd) *
          mordellRapproxWeightFxRatErrorSum p P Q Jr (-u) K) +
    RerrBd σ (-u) K Jr

/-- Fixed-point boundary word built from concrete positive/reflected
half-line streams. -/
noncomputable def mordellThetaBoundaryConcreteWord
    (q P Q m N Jr S D boundaryM boundaryN K : ℕ)
    (z τ : ℝ) (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
    (uNum : ℤ) (uDen : ℕ) (sn sd : ℕ) : GFx :=
  thetaBoundaryTermFx q P S D boundaryM boundaryN z τ hz hτ
    (mordellKPairEffectiveWord q P K
      (mordellHalfPositiveConcreteEStream (q + 2) P Q m N sn sd uNum uDen)
      (mordellHalfNegativeConcreteEStream (q + 2) P Q m N sn sd uNum uDen)
      (mordellHalfPositiveConcreteRemainder (q + 2) P Q Jr sn sd uNum uDen K)
      (mordellHalfNegativeConcreteRemainder (q + 2) P Q Jr sn sd uNum uDen K))

/-- Fully concrete rational-stream certificate for a theta boundary term.
The only remaining analytic side condition is the explicit bound B on the
sum of the two exact half-line integrals. -/
theorem mordellThetaBoundaryConcreteWord_error
    (q P Q m N Jr S D boundaryM boundaryN K : ℕ)
    (z τ u : ℝ) (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
    (sn sd : ℕ) (hsn : 0 < sn) (hsd : 0 < sd)
    (hτpos : 0 < τ) (hq : 5 ≤ q) (hP : 10 ≤ P)
    (hσrat : 2 * τ = (sn : ℝ) / sd)
    (uNum : ℤ) (uDen : ℕ) (huDen : 0 < uDen)
    (hu : u = (uNum : ℝ) / uDen)
    (hulo : -(1 / 2 : ℝ) ≤ u) (huhi : u ≤ 1 / 2)
    (huBoundary :
      u = z + (2 * (boundaryN : ℝ) - 1) * τ -
        (boundaryM : ℝ) + 1 / 2)
    (hK : 1 ≤ K) (hJr : Jr ≤ N)
    (hNprecision : 8 * (N : ℝ) ≤ 2 ^ (q + 2))
    (B : ℝ)
    (hB : ‖mordellHalf (2 * τ) u + mordellHalf (2 * τ) (-u)‖ ≤ B) :
    ‖GFx.val (q + 2)
        (mordellThetaBoundaryConcreteWord q P Q m N Jr S D
          boundaryM boundaryN K z τ hz hτ uNum uDen sn sd) -
        thetaBoundary (mordellK τ) z τ boundaryM boundaryN‖ ≤
      1 / 2 ^ (q + 2) +
        (1 / 2) *
          (1 / 2 ^ (q + 2) +
            (1 + thetaRationalPhaseError q P) *
              (1 / 2 ^ (q + 2) +
                (1 + thetaRationalPhaseError q P) *
                  (mordellHalfPositiveConcreteErrorBound
                    (q + 2) P Q m N Jr sn sd uNum uDen
                    (2 * τ) u K +
                   mordellHalfNegativeConcreteErrorBound
                    (q + 2) P Q m N Jr sn sd uNum uDen
                    (2 * τ) u K) +
                thetaRationalPhaseError q P * B) +
            thetaRationalPhaseError q P * B) := by
  have hσpos : 0 < 2 * τ := by linarith
  have hσ : (2 * τ) = (sn : ℝ) / sd := hσrat
  have huK : 0 < u + K := by
    have hKreal : (1 : ℝ) ≤ K := by exact_mod_cast hK
    linarith
  have hnegK : 0 < -u + K := by
    have hKreal : (1 : ℝ) ≤ K := by exact_mod_cast hK
    linarith
  have hplusNum :=
    mordellHalfPositiveRemainderNumerator_spec uNum uDen K u
      huDen hu hulo hK
  have hminusNum :=
    mordellHalfNegativeRemainderNumerator_spec uNum uDen K u
      huDen hu huhi hK
  let vnPlus : ℤ :=
    (mordellHalfPositiveRemainderNumerator uNum uDen K : ℕ)
  let vnMinus : ℤ :=
    (mordellHalfNegativeRemainderNumerator uNum uDen K : ℕ)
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
    (q + 2) P Q m N sn sd uNum uDen
  let eMinus := mordellHalfNegativeConcreteEStream
    (q + 2) P Q m N sn sd uNum uDen
  let rPlus := mordellHalfPositiveConcreteRemainder
    (q + 2) P Q Jr sn sd uNum uDen K
  let rMinus := mordellHalfNegativeConcreteRemainder
    (q + 2) P Q Jr sn sd uNum uDen K
  let εPlus := mordellHalfPositiveConcreteErrorBound
    (q + 2) P Q m N Jr sn sd uNum uDen (2 * τ) u K
  let εMinus := mordellHalfNegativeConcreteErrorBound
    (q + 2) P Q m N Jr sn sd uNum uDen (2 * τ) u K
  have hPlus :=
    mordellHalfPositiveEffectiveFx_error_concreteRemainder
      (q + 2) P Q m N Jr sn sd uNum uDen K (2 * τ) u
      hσpos hσ hP hsn hsd huDen hu hulo huK hJr
      vnPlus uDen hvnPlus huDen hremainPlus hNprecision
  have hMinus :=
    mordellHalfNegativeEffectiveFx_error_concreteRemainder
      (q + 2) P Q m N Jr sn sd uNum uDen K (2 * τ) u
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
  have hboundary :=
    mordellThetaBoundaryTermPairEffectiveFx_error
      q P S D boundaryM boundaryN K z τ hz hτ
      hτpos hq hP ePlus eMinus rPlus rMinus εPlus εMinus B
      (by simpa [huBoundary] using hPlus')
      (by simpa [huBoundary] using hMinus')
      (by simpa [huBoundary] using hB)
  simpa [mordellThetaBoundaryConcreteWord, ePlus, eMinus, rPlus, rMinus,
    εPlus, εMinus, mordellHalfPositiveConcreteEStream,
    mordellHalfNegativeConcreteEStream,
    mordellHalfPositiveConcreteRemainder,
    mordellHalfNegativeConcreteRemainder,
    mordellHalfPositiveRemainderNumerator,
    mordellHalfNegativeRemainderNumerator] using hboundary

end ThreeTen
end DirichletDivisor
