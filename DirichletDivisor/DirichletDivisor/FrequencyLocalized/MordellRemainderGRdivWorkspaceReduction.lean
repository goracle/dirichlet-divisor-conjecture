module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderGScaledNumeratorReduction

@[expose] public section

set_option linter.style.whitespace false

/-!
# Remove the Gaussian rounded-division workspace range maximum

The raw rounded-division workspace is exactly
max (A + 1) B + 1, where A and B are the numerator and denominator
bit widths. The preceding reductions give uniform bounds for both
inputs, so this module replaces the last finite G-input range maximum
by one explicit max of those two factorized width budgets.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Uniform workspace for the Gaussian rounded division through Jr. -/
def mordellRemainderGScaledRdivWorkspaceRangeWidthBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  max
    (mordellRemainderGScaledNumeratorRangeWidthBudget p P sn Jr + 1)
    (mordellRemainderGInputDenominatorRangeWidthBudget P sd Jr) + 1

/-- Each Gaussian rounded-division workspace is bounded by the uniform
workspace obtained from the scaled-numerator and denominator envelopes. -/
theorem mordellRemainderGScaledRdivWorkspaceBitBudget_le
    (j p P sn sd Jr : ℕ) (hj : j ≤ Jr) :
    mordellRdivGWorkspaceBitBudget
      (mordellIntBitWidth
        (mordellGInputNumerator P sn (j / 2) * (2 : ℤ) ^ p))
      (mordellIntBitWidth
        (mordellGInputDenominator P sd (j / 2))) ≤
    mordellRemainderGScaledRdivWorkspaceRangeWidthBudget
      p P sn sd Jr := by
  have hk : j / 2 ≤ Jr := by omega
  have hA := mordellRemainderGScaledNumeratorBitWidth_le
    (j / 2) p P sn Jr hk
  have hB := mordellRemainderGInputDenominatorBitWidth_le
    (j / 2) P sd Jr hk
  unfold mordellRdivGWorkspaceBitBudget
    mordellRemainderGScaledRdivWorkspaceRangeWidthBudget
  omega

/-- The finite maximum of Gaussian rounded-division workspaces is bounded
by the explicit input-width envelope. -/
theorem mordellRemainderNatRangeMax_gScaledRdivWorkspace_le
    (p P sn sd Jr : ℕ) :
    mordellRemainderNatRangeMax Jr (fun j =>
      let k := j / 2
      mordellRdivGWorkspaceBitBudget
        (mordellIntBitWidth
          (mordellGInputNumerator P sn k * (2 : ℤ) ^ p))
        (mordellIntBitWidth (mordellGInputDenominator P sd k))) ≤
    mordellRemainderGScaledRdivWorkspaceRangeWidthBudget
      p P sn sd Jr := by
  apply mordellRemainderNatRangeMax_le_of_forall Jr _
  intro j hj
  exact mordellRemainderGScaledRdivWorkspaceBitBudget_le
    j p P sn sd Jr hj

/-- G-input workspace with both the scaled-numerator and rounded-division
range maxima replaced by explicit factorized width budgets. -/
def mordellGaussCoefInputRdivReducedWorkspaceBitBudget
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
    mordellRemainderGScaledRdivWorkspaceRangeWidthBudget p P sn sd Jr

/-- The rdiv-reduced G envelope dominates the scaled-numerator envelope. -/
theorem mordellGaussCoefInputScaledNumeratorReducedWorkspaceBitBudget_le_rdivReduced
    (p P sn sd Jr : ℕ) :
    mordellGaussCoefInputScaledNumeratorReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellGaussCoefInputRdivReducedWorkspaceBitBudget
      p P sn sd Jr := by
  have hdiv :=
    mordellRemainderNatRangeMax_gScaledRdivWorkspace_le p P sn sd Jr
  unfold mordellGaussCoefInputScaledNumeratorReducedWorkspaceBitBudget
    mordellGaussCoefInputRdivReducedWorkspaceBitBudget
  omega

/-- Common H/G input envelope after eliminating both G finite maxima. -/
def mordellRemainderCoefficientInputRdivReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  max (mordellHCoefInputPiReducedWorkspaceBitBudget p P Jr)
    (mordellGaussCoefInputRdivReducedWorkspaceBitBudget p P sn sd Jr)

theorem mordellRemainderCoefficientInputScaledNumeratorReducedWorkspaceBitBudget_le_rdivReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderCoefficientInputScaledNumeratorReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderCoefficientInputRdivReducedWorkspaceBitBudget
      p P sn sd Jr := by
  unfold mordellRemainderCoefficientInputScaledNumeratorReducedWorkspaceBitBudget
    mordellRemainderCoefficientInputRdivReducedWorkspaceBitBudget
  exact max_le_max le_rfl
    (mordellGaussCoefInputScaledNumeratorReducedWorkspaceBitBudget_le_rdivReduced
      p P sn sd Jr)

/-- Persistent coefficient-table workspace after both G range maxima
have been eliminated. -/
def mordellRemainderConcreteCoefficientTableRdivReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  mordellRemainderCoefficientTableFullWorkspaceBitBudget p
    (mordellRemainderCoefficientInputRdivReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderCoefficientInputRdivReducedWorkspaceBitBudget
      p P sn sd Jr) Jr

theorem mordellRemainderConcreteCoefficientTableScaledNumeratorReducedWorkspaceBitBudget_le_rdivReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderConcreteCoefficientTableScaledNumeratorReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderConcreteCoefficientTableRdivReducedWorkspaceBitBudget
      p P sn sd Jr := by
  have hInput :=
    mordellRemainderCoefficientInputScaledNumeratorReducedWorkspaceBitBudget_le_rdivReduced
      p P sn sd Jr
  change mordellRemainderCoefficientTableFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputScaledNumeratorReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputScaledNumeratorReducedWorkspaceBitBudget
        p P sn sd Jr) Jr ≤
    mordellRemainderCoefficientTableFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputRdivReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputRdivReducedWorkspaceBitBudget
        p P sn sd Jr) Jr
  exact mordellRemainderCoefficientTableFullWorkspaceBitBudget_mono_inputs
    p _ _ _ _ Jr hInput hInput

/-- Complete Wrem envelope with the Gaussian rounded-division maximum
replaced by the explicit factorized input-width budget. -/
def mordellRemainderFullRdivReducedWorkspaceBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderConcreteCoefficientTableRdivReducedWorkspaceBitBudget
      p P sn sd Jr +
    mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderConcreteCoefficientTableRdivReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
    (mordellGFxMulBitBudget
      (mordellRemainderConcreteCoefficientTableRdivReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
      mordellNatBitWidth Jr)

theorem mordellRemainderFullScaledNumeratorReducedWorkspaceBitBudget_le_rdivReduced
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullScaledNumeratorReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr ≤
    mordellRemainderFullRdivReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr := by
  have hTable :=
    mordellRemainderConcreteCoefficientTableScaledNumeratorReducedWorkspaceBitBudget_le_rdivReduced
      p P sn sd Jr
  have hMul :
      mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTableScaledNumeratorReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) ≤
        mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTableRdivReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) :=
    mordellGFxMulRWorkspaceBitBudget_mono p hTable le_rfl
  have hTerm := mordellGFxMulBitBudget_mono
    (mordellRemainderConcreteCoefficientTableScaledNumeratorReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr)
    (mordellRemainderConcreteCoefficientTableRdivReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr) hTable le_rfl
  unfold mordellRemainderFullScaledNumeratorReducedWorkspaceBitBudget
    mordellRemainderFullRdivReducedWorkspaceBitBudget
  omega

/-- The source-derived complete Wrem workspace is bounded by the
rdiv-reduced envelope. -/
theorem mordellRemainderFullWorkspaceBitBudget_le_rdivReduced
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr ≤
    mordellRemainderFullRdivReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr :=
  le_trans
    (mordellRemainderFullWorkspaceBitBudget_le_scaledNumeratorReduced
      p P Q sn sd vn vd Jr)
    (mordellRemainderFullScaledNumeratorReducedWorkspaceBitBudget_le_rdivReduced
      p P Q sn sd vn vd Jr)

end ThreeTen
end DirichletDivisor
