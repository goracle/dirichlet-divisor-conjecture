module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderGInputWorkspaceProductReduction

@[expose] public section

set_option linter.style.whitespace false

/-!
# Remove the scaled Gaussian numerator range maximum

The constructor scales the already factor-reduced Gaussian numerator by
2^p before rounded division. This module bounds that product directly
from the reduced numerator width and the exact p+1-bit scale width, then
propagates the smaller G-input envelope through the persistent table
and complete remainder workspace. The rdiv workspace maximum is left
for its own reduction layer.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Uniform width of the scaled Gaussian numerator through Jr. -/
def mordellRemainderGScaledNumeratorRangeWidthBudget
    (p P sn Jr : ℕ) : ℕ :=
  mordellIntMulBitBudget
    (mordellRemainderGInputNumeratorRangeWidthBudget P sn Jr) (p + 1)

/-- Each scaled Gaussian numerator fits the product width of its
factor-reduced numerator and the exact power-of-two scale. -/
theorem mordellRemainderGScaledNumeratorBitWidth_le
    (k p P sn Jr : ℕ) (hk : k ≤ Jr) :
    mordellIntBitWidth
      (mordellGInputNumerator P sn k * (2 : ℤ) ^ p) ≤
    mordellRemainderGScaledNumeratorRangeWidthBudget p P sn Jr := by
  have hnumWidth :=
    mordellRemainderGInputNumeratorBitWidth_le k P sn Jr hk
  have hnumFit :
      (mordellGInputNumerator P sn k).natAbs <
        2 ^ mordellRemainderGInputNumeratorRangeWidthBudget P sn Jr := by
    exact (mordellIntBitWidth_spec _).trans_le
      (Nat.pow_le_pow_right (by norm_num) hnumWidth)
  have hscaleFit : ((2 : ℤ) ^ p).natAbs < 2 ^ (p + 1) := by
    rw [Int.natAbs_pow]
    norm_num
    have hp : 0 < 2 ^ p := by positivity
    rw [pow_succ]
    omega
  have hprod := mordellIntMul_fits
    (mordellGInputNumerator P sn k) ((2 : ℤ) ^ p)
    (mordellRemainderGInputNumeratorRangeWidthBudget P sn Jr)
    (p + 1) hnumFit hscaleFit
  have hne :
      mordellRemainderGScaledNumeratorRangeWidthBudget p P sn Jr ≠ 0 := by
    unfold mordellRemainderGScaledNumeratorRangeWidthBudget
      mordellIntMulBitBudget
    omega
  have hwidth := mordellNatBitWidth_le_of_lt_pow hne hprod
  unfold mordellRemainderGScaledNumeratorRangeWidthBudget
  exact hwidth

/-- The finite maximum of scaled Gaussian numerator widths is bounded
by the factorized numerator-times-scale budget. -/
theorem mordellRemainderIntRangeMax_gScaledNumerator_le
    (p P sn Jr : ℕ) :
    mordellRemainderIntRangeMax Jr
      (fun k => mordellGInputNumerator P sn k * (2 : ℤ) ^ p) ≤
    mordellRemainderGScaledNumeratorRangeWidthBudget p P sn Jr := by
  apply mordellRemainderIntRangeMax_le_of_forall Jr _
  intro k hk
  exact mordellRemainderGScaledNumeratorBitWidth_le k p P sn Jr hk

/-- G-input workspace after eliminating the scaled numerator range
maximum; only the rounded-division range maximum remains. -/
def mordellGaussCoefInputScaledNumeratorReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  mordellPiWorkspaceBitBudget P +
    mordellRemainderIntRangeMax Jr (fun k => (-1 : ℤ) ^ k) +
    mordellRemainderPiPowerRangeWidthBudget P Jr +
    mordellRemainderIntRangeMax Jr (fun k => (sn : ℤ) ^ k) +
    (P * Jr + 1) +
    mordellRemainderIntRangeMax Jr (fun k => (sd : ℤ) ^ k) +
    mordellRemainderFactorialRangeWidthBudget Jr +
    mordellRemainderSignPiProductRangeWidthBudget P Jr +
    mordellRemainderGInputNumeratorRangeWidthBudget P sn Jr +
    mordellRemainderDyadicSdProductRangeWidthBudget P sd Jr +
    mordellRemainderGInputDenominatorRangeWidthBudget P sd Jr +
    (p + 1) +
    mordellRemainderGScaledNumeratorRangeWidthBudget p P sn Jr +
    mordellRemainderNatRangeMax Jr (fun j =>
      let k := j / 2
      mordellRdivGWorkspaceBitBudget
        (mordellIntBitWidth
          (mordellGInputNumerator P sn k * (2 : ℤ) ^ p))
        (mordellIntBitWidth (mordellGInputDenominator P sd k)))

/-- The scaled-numerator-reduced G envelope dominates the previous
product-reduced G envelope. -/
theorem mordellGaussCoefInputProductReducedWorkspaceBitBudget_le_scaledNumeratorReduced
    (p P sn sd Jr : ℕ) :
    mordellGaussCoefInputProductReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellGaussCoefInputScaledNumeratorReducedWorkspaceBitBudget
      p P sn sd Jr := by
  have hscaled :=
    mordellRemainderIntRangeMax_gScaledNumerator_le p P sn Jr
  unfold mordellGaussCoefInputProductReducedWorkspaceBitBudget
    mordellGaussCoefInputScaledNumeratorReducedWorkspaceBitBudget
  omega

/-- Common H/G input envelope with the scaled numerator maximum removed. -/
def mordellRemainderCoefficientInputScaledNumeratorReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  max (mordellHCoefInputPiReducedWorkspaceBitBudget p P Jr)
    (mordellGaussCoefInputScaledNumeratorReducedWorkspaceBitBudget
      p P sn sd Jr)

theorem mordellRemainderCoefficientInputProductReducedWorkspaceBitBudget_le_scaledNumeratorReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderCoefficientInputProductReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderCoefficientInputScaledNumeratorReducedWorkspaceBitBudget
      p P sn sd Jr := by
  unfold mordellRemainderCoefficientInputProductReducedWorkspaceBitBudget
    mordellRemainderCoefficientInputScaledNumeratorReducedWorkspaceBitBudget
  exact max_le_max le_rfl
    (mordellGaussCoefInputProductReducedWorkspaceBitBudget_le_scaledNumeratorReduced
      p P sn sd Jr)

/-- Persistent coefficient-table workspace with the scaled numerator
maximum removed. -/
def mordellRemainderConcreteCoefficientTableScaledNumeratorReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  mordellRemainderCoefficientTableFullWorkspaceBitBudget p
    (mordellRemainderCoefficientInputScaledNumeratorReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderCoefficientInputScaledNumeratorReducedWorkspaceBitBudget
      p P sn sd Jr) Jr

theorem mordellRemainderConcreteCoefficientTableProductReducedWorkspaceBitBudget_le_scaledNumeratorReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderConcreteCoefficientTableProductReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderConcreteCoefficientTableScaledNumeratorReducedWorkspaceBitBudget
      p P sn sd Jr := by
  have hInput :=
    mordellRemainderCoefficientInputProductReducedWorkspaceBitBudget_le_scaledNumeratorReduced
      p P sn sd Jr
  change mordellRemainderCoefficientTableFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputProductReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputProductReducedWorkspaceBitBudget
        p P sn sd Jr) Jr ≤
    mordellRemainderCoefficientTableFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputScaledNumeratorReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputScaledNumeratorReducedWorkspaceBitBudget
        p P sn sd Jr) Jr
  exact mordellRemainderCoefficientTableFullWorkspaceBitBudget_mono_inputs
    p _ _ _ _ Jr hInput hInput

/-- Complete Wrem envelope after removing the scaled numerator maximum. -/
def mordellRemainderFullScaledNumeratorReducedWorkspaceBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderConcreteCoefficientTableScaledNumeratorReducedWorkspaceBitBudget
      p P sn sd Jr +
    mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderConcreteCoefficientTableScaledNumeratorReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
    (mordellGFxMulBitBudget
      (mordellRemainderConcreteCoefficientTableScaledNumeratorReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
      mordellNatBitWidth Jr)

theorem mordellRemainderFullProductReducedWorkspaceBitBudget_le_scaledNumeratorReduced
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullProductReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr ≤
    mordellRemainderFullScaledNumeratorReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr := by
  have hTable :=
    mordellRemainderConcreteCoefficientTableProductReducedWorkspaceBitBudget_le_scaledNumeratorReduced
      p P sn sd Jr
  have hMul :
      mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTableProductReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) ≤
        mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTableScaledNumeratorReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) :=
    mordellGFxMulRWorkspaceBitBudget_mono p hTable le_rfl
  have hTerm := mordellGFxMulBitBudget_mono
    (mordellRemainderConcreteCoefficientTableProductReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr)
    (mordellRemainderConcreteCoefficientTableScaledNumeratorReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr) hTable le_rfl
  unfold mordellRemainderFullProductReducedWorkspaceBitBudget
    mordellRemainderFullScaledNumeratorReducedWorkspaceBitBudget
  omega

/-- Original source-derived Wrem is bounded by the scaled-numerator-
reduced workspace. -/
theorem mordellRemainderFullWorkspaceBitBudget_le_scaledNumeratorReduced
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr ≤
    mordellRemainderFullScaledNumeratorReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr :=
  le_trans
    (mordellRemainderFullWorkspaceBitBudget_le_productReduced
      p P Q sn sd vn vd Jr)
    (mordellRemainderFullProductReducedWorkspaceBitBudget_le_scaledNumeratorReduced
      p P Q sn sd vn vd Jr)

end ThreeTen
end DirichletDivisor
