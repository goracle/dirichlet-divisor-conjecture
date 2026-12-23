module

public import DirichletDivisor.FrequencyLocalized.MordellKernelCenteredConcreteFixedPoint
public import DirichletDivisor.FrequencyLocalized.MordellKernelIntegerShift
public import DirichletDivisor.FrequencyLocalized.ThetaRationalPhase

@[expose] public section

set_option linter.style.whitespace false

/-!
# Fully concrete signed Mordell theta-boundary evaluator

The concrete paired half-line evaluator is first applied at the centered
rational representative. The exact integer-shift recurrence then transports
that word to the actual boundary argument, after which the fixed-point
boundary phase and amplitude are applied. The exact-kernel magnitude needed
by the outer multiplication theorem is propagated through the same recurrence.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The norm of one exact Gaussian correction in the Mordell shift recurrence. -/
theorem mordellKShiftGaussian_norm
    (τ x : ℝ) (hτ : 0 < τ) :
    ‖mordellKShiftGaussian τ x‖ = 2 / Real.sqrt (2 * τ) := by
  have hsqrt : 0 < Real.sqrt (2 * τ) :=
    Real.sqrt_pos.2 (by positivity)
  have hnum : ‖(2 : ℂ)‖ = 2 := by norm_num
  have hden :
      ‖(Real.sqrt (2 * τ) : ℂ)‖ = Real.sqrt (2 * τ) := by
    first
      | rw [Complex.norm_real, Real.norm_eq_abs, abs_of_pos hsqrt]
      | rw [Complex.norm_of_nonneg hsqrt.le]
      | simp [abs_of_pos hsqrt]
  rw [mordellKShiftGaussian, norm_mul, norm_div, unitPhase_norm,
    hnum, hden]
  norm_num

/-- A positive integer shift increases the exact kernel norm by at most one
Gaussian correction magnitude per recurrence step. -/
theorem mordellK_integerShift_norm_le
    (τ v : ℝ) (hτ : 0 < τ) (b : ℕ) :
    ‖mordellK τ (v + (b : ℝ))‖ ≤
      ‖mordellK τ v‖ + (b : ℝ) * (2 / Real.sqrt (2 * τ)) := by
  rw [mordellK_integerShift τ v hτ b]
  calc
    ‖(-1 : ℂ) ^ b * mordellK τ v +
        ∑ j ∈ Finset.range b,
          (-1 : ℂ) ^ (b - 1 - j) *
            mordellKShiftGaussian τ (v + j)‖
        ≤ ‖(-1 : ℂ) ^ b * mordellK τ v‖ +
            ‖∑ j ∈ Finset.range b,
              (-1 : ℂ) ^ (b - 1 - j) *
                mordellKShiftGaussian τ (v + j)‖ :=
          norm_add_le _ _ 
    _ ≤ ‖mordellK τ v‖ +
          ∑ j ∈ Finset.range b, (2 / Real.sqrt (2 * τ)) := by
          apply add_le_add
          · simp
          · calc
              ‖∑ j ∈ Finset.range b,
                  (-1 : ℂ) ^ (b - 1 - j) *
                    mordellKShiftGaussian τ (v + j)‖
                  ≤ ∑ j ∈ Finset.range b,
                    ‖(-1 : ℂ) ^ (b - 1 - j) *
                      mordellKShiftGaussian τ (v + j)‖ :=
                    norm_sum_le _ _
              _ = ∑ j ∈ Finset.range b,
                    (2 / Real.sqrt (2 * τ)) := by
                    apply Finset.sum_congr rfl
                    intro j hj
                    rw [norm_mul]
                    simp [mordellKShiftGaussian_norm, hτ]
    _ = ‖mordellK τ v‖ +
          (b : ℝ) * (2 / Real.sqrt (2 * τ)) := by simp

/-- The corresponding norm estimate for a negative integer shift. -/
theorem mordellK_integerShift_sub_norm_le
    (τ v : ℝ) (hτ : 0 < τ) (b : ℕ) :
    ‖mordellK τ (v - (b : ℝ))‖ ≤
      ‖mordellK τ v‖ + (b : ℝ) * (2 / Real.sqrt (2 * τ)) := by
  rw [mordellK_integerShift_sub τ v hτ b]
  calc
    ‖(-1 : ℂ) ^ b * mordellK τ v +
        ∑ j ∈ Finset.range b,
          (-1 : ℂ) ^ (b - 1 - j) *
            mordellKShiftGaussian τ (v - ((j : ℝ) + 1))‖
        ≤ ‖(-1 : ℂ) ^ b * mordellK τ v‖ +
            ‖∑ j ∈ Finset.range b,
              (-1 : ℂ) ^ (b - 1 - j) *
                mordellKShiftGaussian τ (v - ((j : ℝ) + 1))‖ :=
          norm_add_le _ _
    _ ≤ ‖mordellK τ v‖ +
          ∑ j ∈ Finset.range b, (2 / Real.sqrt (2 * τ)) := by
          apply add_le_add
          · simp
          · calc
              ‖∑ j ∈ Finset.range b,
                  (-1 : ℂ) ^ (b - 1 - j) *
                    mordellKShiftGaussian τ (v - ((j : ℝ) + 1))‖
                  ≤ ∑ j ∈ Finset.range b,
                    ‖(-1 : ℂ) ^ (b - 1 - j) *
                      mordellKShiftGaussian τ (v - ((j : ℝ) + 1))‖ :=
                    norm_sum_le _ _
              _ = ∑ j ∈ Finset.range b,
                    (2 / Real.sqrt (2 * τ)) := by
                    apply Finset.sum_congr rfl
                    intro j hj
                    rw [norm_mul]
                    simp [mordellKShiftGaussian_norm, hτ]
    _ = ‖mordellK τ v‖ +
          (b : ℝ) * (2 / Real.sqrt (2 * τ)) := by simp

/-- Error of the concrete centered kernel word, with the analytic half-line
magnitude as its sole non-arithmetic input. -/
noncomputable def mordellKernelCenteredConcreteErrorBound
    (q P Q m N Jr K B sn sd : ℕ) (τ : ℝ)
    {x : ℝ} (R : MordellCenteredRationalRep B x) (Bhalf : ℝ) : ℝ :=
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
    thetaRationalPhaseError q P * Bhalf

/-- Total kernel error after the centered word has been transported to the
actual boundary argument. -/
noncomputable def mordellKernelBoundarySignedConcreteErrorBound
    (q P Q m N Jr K S D boundaryM boundaryN sn sd : ℕ)
    (z τ : ℝ) (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
    (Bhalf : ℝ) : ℝ :=
  let R := mordellKernelBoundaryCenteredRep S D boundaryM boundaryN z τ hz hτ
  mordellKernelCenteredConcreteErrorBound
    q P Q m N Jr K (2 * S * D) sn sd τ R Bhalf +
    (mordellCenteredShiftMagnitude R.shift : ℝ) *
      mordellKShiftGaussianFxErrorBound q P τ

/-- Magnitude bound for the exact kernel at the actual boundary argument.
It follows from the centered half-line magnitude and the exact shift
recurrence; no independent boundary-kernel bound is assumed. -/
noncomputable def mordellKernelBoundarySignedConcreteMagnitudeBound
    (S D boundaryM boundaryN : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ) (Bhalf : ℝ) : ℝ :=
  let R := mordellKernelBoundaryCenteredRep S D boundaryM boundaryN z τ hz hτ
  Bhalf + (mordellCenteredShiftMagnitude R.shift : ℝ) *
    (2 / Real.sqrt (2 * τ))

/-- Complete signed-shift theta-boundary word. All half-line streams,
remainders, centered rational data, and signed shift corrections are
constructed internally. -/
noncomputable def mordellThetaBoundarySignedConcreteWord
    (q P Q m N Jr K S D boundaryM boundaryN : ℕ)
    (z τ : ℝ) (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
    (hτ0 : 0 < τ) (hτ4 : τ ≤ 1 / 4) (sn sd : ℕ) : GFx :=
  let R := mordellKernelBoundaryCenteredRep S D boundaryM boundaryN z τ hz hτ
  let kHat :=
    mordellKernelCenteredConcreteWord q P Q m N Jr K (2 * S * D)
      sn sd τ R
  thetaBoundaryTermFx q P S D boundaryM boundaryN z τ hz hτ
    (mordellKernelBoundarySignedShiftWord
      q P S D boundaryM boundaryN z τ hz hτ hτ0 hτ4 kHat)

/-- End-to-end signed concrete boundary certificate. The centered half-line
bound controls the centered kernel magnitude; the exact integer-shift
recurrence propagates that magnitude to the actual boundary argument. The
only analytic side condition is therefore the paired half-line bound at the
centered rational point. -/
theorem mordellThetaBoundarySignedConcreteWord_error
    (q P Q m N Jr K S D boundaryM boundaryN : ℕ)
    (z τ : ℝ) (hz : ThetaZRat S z) (hτ : ThetaTauRat D τ)
    (hτ0 : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (sn sd : ℕ) (hsn : 0 < sn) (hsd : 0 < sd)
    (hσrat : 2 * τ = (sn : ℝ) / sd)
    (hq : 5 ≤ q) (hP : 10 ≤ P)
    (hK : 1 ≤ K) (hJr : Jr ≤ N)
    (hNprecision : 8 * (N : ℝ) ≤ 2 ^ (q + 2))
    (Bhalf : ℝ)
    (hBhalf :
      ‖mordellHalf (2 * τ)
          (mordellCenteredRationalValue
            (mordellKernelBoundaryCenteredRep
              S D boundaryM boundaryN z τ hz hτ)) +
        mordellHalf (2 * τ)
          (-(mordellCenteredRationalValue
            (mordellKernelBoundaryCenteredRep
              S D boundaryM boundaryN z τ hz hτ)))‖ ≤ Bhalf) :
    ‖GFx.val (q + 2)
        (mordellThetaBoundarySignedConcreteWord
          q P Q m N Jr K S D boundaryM boundaryN z τ hz hτ
          hτ0 hτ4 sn sd) -
      thetaBoundary (mordellK τ) z τ boundaryM boundaryN‖ ≤
      1 / 2 ^ (q + 2) +
        (1 / 2) *
          (1 / 2 ^ (q + 2) +
            (1 + thetaRationalPhaseError q P) *
              mordellKernelBoundarySignedConcreteErrorBound
                q P Q m N Jr K S D boundaryM boundaryN sn sd
                z τ hz hτ Bhalf +
            thetaRationalPhaseError q P *
              mordellKernelBoundarySignedConcreteMagnitudeBound
                S D boundaryM boundaryN z τ hz hτ Bhalf) := by
  let R := mordellKernelBoundaryCenteredRep
    S D boundaryM boundaryN z τ hz hτ
  let u := mordellCenteredRationalValue R
  let b := mordellCenteredShiftMagnitude R.shift
  let kHat :=
    mordellKernelCenteredConcreteWord q P Q m N Jr K (2 * S * D)
      sn sd τ R
  let εCenter :=
    mordellKernelCenteredConcreteErrorBound
      q P Q m N Jr K (2 * S * D) sn sd τ R Bhalf
  let δK := εCenter +
    (b : ℝ) * mordellKShiftGaussianFxErrorBound q P τ
  let Bactual := Bhalf +
    (b : ℝ) * (2 / Real.sqrt (2 * τ))
  have hσpos : 0 < 2 * τ := by linarith
  have hCenter :=
    mordellKernelCenteredConcreteWord_error
      q P Q m N Jr K (2 * S * D) sn sd τ R
      hsn hsd hτ0 hq hP hσrat hK hJr hNprecision Bhalf
      (by simpa [R, u] using hBhalf)
  have hBase :
      ‖GFx.val (q + 2) kHat - mordellK τ u‖ ≤ εCenter := by
    simpa [kHat, εCenter, u,
      mordellKernelCenteredConcreteErrorBound] using hCenter
  have hShift :=
    mordellKernelBoundarySignedShiftWord_error
      q P S D boundaryM boundaryN z τ hz hτ hτ0 hτ4
      hq hP kHat εCenter hBase
  have hShiftBound :
      ‖GFx.val (q + 2)
          (mordellKernelBoundarySignedShiftWord
            q P S D boundaryM boundaryN z τ hz hτ hτ0 hτ4 kHat) -
        mordellK τ (mordellKernelBoundaryArg boundaryM boundaryN z τ)‖ ≤
      mordellKernelBoundarySignedConcreteErrorBound
        q P Q m N Jr K S D boundaryM boundaryN sn sd z τ hz hτ Bhalf := by
    change _ ≤ εCenter +
      (mordellCenteredShiftMagnitude R.shift : ℝ) *
        mordellKShiftGaussianFxErrorBound q P τ
    simpa [εCenter, b, R] using hShift
  have hKbase : ‖mordellK τ u‖ ≤ Bhalf := by
    unfold mordellK
    rw [mordellInt_split (2 * τ) u hσpos,
      RCLike.norm_conj, norm_mul, mordellTheta_eq_unitPhase_eighth,
      unitPhase_norm, one_mul]
    simpa [u] using hBhalf
  have hArgDef :
      mordellKernelBoundaryArg boundaryM boundaryN z τ =
        z + (2 * (boundaryN : ℝ) - 1) * τ -
          (boundaryM : ℝ) + 1 / 2 := rfl
  have hArgBase :
      mordellKernelBoundaryArg boundaryM boundaryN z τ =
        u + (R.shift : ℝ) := by
    dsimp [u, mordellCenteredRationalValue]
    exact mordellKernelBoundaryCenteredRep_decomp
      S D boundaryM boundaryN z τ hz hτ
  have hKactual :
      ‖mordellK τ (mordellKernelBoundaryArg boundaryM boundaryN z τ)‖ ≤
        mordellKernelBoundarySignedConcreteMagnitudeBound
          S D boundaryM boundaryN z τ hz hτ Bhalf := by
    change ‖mordellK τ (mordellKernelBoundaryArg boundaryM boundaryN z τ)‖ ≤
      Bhalf + (b : ℝ) * (2 / Real.sqrt (2 * τ))
    by_cases hs : 0 ≤ R.shift
    · have hbR :
          (b : ℝ) = (R.shift : ℝ) := by
        dsimp [b]
        exact mordellCenteredShiftMagnitude_of_nonneg R.shift hs
      have hx :
          mordellKernelBoundaryArg boundaryM boundaryN z τ =
            u + (b : ℝ) := by
        calc
          mordellKernelBoundaryArg boundaryM boundaryN z τ =
              u + (R.shift : ℝ) := hArgBase
          _ = u + (b : ℝ) := by rw [← hbR]
      calc
        ‖mordellK τ (mordellKernelBoundaryArg boundaryM boundaryN z τ)‖ =
            ‖mordellK τ (u + (b : ℝ))‖ := by rw [hx]
        _ ≤ ‖mordellK τ u‖ +
              (b : ℝ) * (2 / Real.sqrt (2 * τ)) :=
          mordellK_integerShift_norm_le τ u hτ0 b
        _ ≤ Bhalf + (b : ℝ) * (2 / Real.sqrt (2 * τ)) :=
          by nlinarith [hKbase]
    · have hsneg : R.shift < 0 := lt_of_not_ge hs
      have hbR :
          (b : ℝ) = -(R.shift : ℝ) := by
        dsimp [b]
        exact mordellCenteredShiftMagnitude_of_neg R.shift hsneg
      have hx :
          mordellKernelBoundaryArg boundaryM boundaryN z τ =
            u - (b : ℝ) := by
        calc
          mordellKernelBoundaryArg boundaryM boundaryN z τ =
              u + (R.shift : ℝ) := hArgBase
          _ = u - (b : ℝ) := by rw [hbR]; ring
      calc
        ‖mordellK τ (mordellKernelBoundaryArg boundaryM boundaryN z τ)‖ =
            ‖mordellK τ (u - (b : ℝ))‖ := by rw [hx]
        _ ≤ ‖mordellK τ u‖ +
              (b : ℝ) * (2 / Real.sqrt (2 * τ)) :=
          mordellK_integerShift_sub_norm_le τ u hτ0 b
        _ ≤ Bhalf + (b : ℝ) * (2 / Real.sqrt (2 * τ)) :=
          by nlinarith [hKbase]
  rw [hArgDef] at hShiftBound hKactual
  have hboundary :=
    thetaBoundaryTermFx_error q P S D boundaryM boundaryN z τ
      (mordellK τ)
      (mordellKernelBoundarySignedShiftWord
        q P S D boundaryM boundaryN z τ hz hτ hτ0 hτ4 kHat)
      hz hτ hq hP δK Bactual
      (by
        simpa [δK, εCenter, b, R,
          mordellKernelBoundarySignedConcreteErrorBound] using hShiftBound)
      (by
        simpa [Bactual, b, R,
          mordellKernelBoundarySignedConcreteMagnitudeBound] using hKactual)
  simpa [mordellThetaBoundarySignedConcreteWord, R, kHat,
    mordellKernelBoundarySignedConcreteErrorBound,
    mordellKernelCenteredConcreteErrorBound,
    mordellKernelBoundarySignedConcreteMagnitudeBound,
    δK, εCenter, Bactual, b] using hboundary

end ThreeTen
end DirichletDivisor
