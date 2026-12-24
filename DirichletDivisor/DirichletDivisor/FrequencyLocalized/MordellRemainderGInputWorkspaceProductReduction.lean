module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderGInputProductRangeReduction

@[expose] public section

set_option linter.style.whitespace false

/-!
# Propagate the Gaussian product reductions through the Wrem workspace

This layer replaces the complete Gaussian numerator and denominator
range maxima in the mixed-reduced G-input envelope, then propagates the
smaller envelope through the common H/G input, persistent coefficient
table, and complete remainder workspace.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- G-input workspace after replacing the complete numerator and
denominator maxima by their factorized product budgets. -/
def mordellGaussCoefInputProductReducedWorkspaceBitBudget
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
    mordellRemainderIntRangeMax Jr
      (fun k => mordellGInputNumerator P sn k * (2 : ℤ) ^ p) +
    mordellRemainderNatRangeMax Jr (fun j =>
      let k := j / 2
      mordellRdivGWorkspaceBitBudget
        (mordellIntBitWidth
          (mordellGInputNumerator P sn k * (2 : ℤ) ^ p))
        (mordellIntBitWidth (mordellGInputDenominator P sd k)))

/-- The product-reduced G envelope dominates the earlier mixed envelope. -/
theorem mordellGaussCoefInputMixedReducedWorkspaceBitBudget_le_productReduced
    (p P sn sd Jr : ℕ) :
    mordellGaussCoefInputMixedReducedWorkspaceBitBudget p P sn sd Jr ≤
      mordellGaussCoefInputProductReducedWorkspaceBitBudget
        p P sn sd Jr := by
  have hnum :=
    mordellRemainderIntRangeMax_gInputNumerator_le P sn Jr
  have hden :=
    mordellRemainderIntRangeMax_gInputDenominator_le P sd Jr
  unfold mordellGaussCoefInputMixedReducedWorkspaceBitBudget
    mordellGaussCoefInputProductReducedWorkspaceBitBudget
  omega

/-- Common H/G coefficient-input width after the Gaussian product
maxima have been replaced by factorized budgets. -/
def mordellRemainderCoefficientInputProductReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  max (mordellHCoefInputPiReducedWorkspaceBitBudget p P Jr)
    (mordellGaussCoefInputProductReducedWorkspaceBitBudget
      p P sn sd Jr)

/-- The product-reduced common input dominates the mixed-reduced input. -/
theorem mordellRemainderCoefficientInputMixedReducedWorkspaceBitBudget_le_productReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderCoefficientInputMixedReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderCoefficientInputProductReducedWorkspaceBitBudget
      p P sn sd Jr := by
  unfold mordellRemainderCoefficientInputMixedReducedWorkspaceBitBudget
    mordellRemainderCoefficientInputProductReducedWorkspaceBitBudget
  exact max_le_max le_rfl
    (mordellGaussCoefInputMixedReducedWorkspaceBitBudget_le_productReduced
      p P sn sd Jr)

/-- Persistent coefficient-table workspace after Gaussian product
maxima have been reduced. -/
def mordellRemainderConcreteCoefficientTableProductReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  mordellRemainderCoefficientTableFullWorkspaceBitBudget p
    (mordellRemainderCoefficientInputProductReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderCoefficientInputProductReducedWorkspaceBitBudget
      p P sn sd Jr) Jr

/-- Propagate the Gaussian product reduction through the persistent
coefficient table. -/
theorem mordellRemainderConcreteCoefficientTableMixedReducedWorkspaceBitBudget_le_productReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderConcreteCoefficientTableMixedReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderConcreteCoefficientTableProductReducedWorkspaceBitBudget
      p P sn sd Jr := by
  have hInput :=
    mordellRemainderCoefficientInputMixedReducedWorkspaceBitBudget_le_productReduced
      p P sn sd Jr
  change mordellRemainderCoefficientTableFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputMixedReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputMixedReducedWorkspaceBitBudget
        p P sn sd Jr) Jr ≤
    mordellRemainderCoefficientTableFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputProductReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputProductReducedWorkspaceBitBudget
        p P sn sd Jr) Jr
  exact mordellRemainderCoefficientTableFullWorkspaceBitBudget_mono_inputs
    p _ _ _ _ Jr hInput hInput

/-- Complete Wrem workspace after Gaussian numerator and denominator
product maxima have been reduced. -/
def mordellRemainderFullProductReducedWorkspaceBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderConcreteCoefficientTableProductReducedWorkspaceBitBudget
      p P sn sd Jr +
    mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderConcreteCoefficientTableProductReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
    (mordellGFxMulBitBudget
      (mordellRemainderConcreteCoefficientTableProductReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
      mordellNatBitWidth Jr)

/-- Propagate the new coefficient-table envelope through the weighted
remainder multiplication and accumulation. -/
theorem mordellRemainderFullMixedReducedWorkspaceBitBudget_le_productReduced
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullMixedReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr ≤
    mordellRemainderFullProductReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr := by
  have hTable :=
    mordellRemainderConcreteCoefficientTableMixedReducedWorkspaceBitBudget_le_productReduced
      p P sn sd Jr
  have hMul :
      mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTableMixedReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) ≤
        mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTableProductReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) :=
    mordellGFxMulRWorkspaceBitBudget_mono p hTable le_rfl
  have hTerm := mordellGFxMulBitBudget_mono
    (mordellRemainderConcreteCoefficientTableMixedReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr)
    (mordellRemainderConcreteCoefficientTableProductReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr) hTable le_rfl
  unfold mordellRemainderFullMixedReducedWorkspaceBitBudget
    mordellRemainderFullProductReducedWorkspaceBitBudget
  omega

/-- Original source-derived Wrem is bounded by the Gaussian
product-reduced workspace. -/
theorem mordellRemainderFullWorkspaceBitBudget_le_productReduced
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr ≤
      mordellRemainderFullProductReducedWorkspaceBitBudget
        p P Q sn sd vn vd Jr :=
  le_trans
    (mordellRemainderFullWorkspaceBitBudget_le_mixedReduced
      p P Q sn sd vn vd Jr)
    (mordellRemainderFullMixedReducedWorkspaceBitBudget_le_productReduced
      p P Q sn sd vn vd Jr)

end ThreeTen
end DirichletDivisor
