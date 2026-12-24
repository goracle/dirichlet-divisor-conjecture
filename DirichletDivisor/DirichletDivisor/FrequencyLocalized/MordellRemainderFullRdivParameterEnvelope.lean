module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderHInputWorkspaceReduction
public import DirichletDivisor.FrequencyLocalized.MordellRemainderFactorialRangeReduction

@[expose] public section

set_option linter.style.whitespace false

/-!
# Parameterized full workspace after coefficient-input reduction

The H/G coefficient constructors have had their finite input maxima
replaced by explicit exponent/base-width and rounded-division budgets.
The factorial/rate stream has likewise had its recursive rate-chain
widths replaced by explicit constructor parameters. This module joins
those two reductions at the final weighted product and outer sum.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Full Wrem with the fully reduced H/G input table and explicit
factorial/rate stream parameters. -/
def mordellRemainderFullRdivParameterWorkspaceBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
      p P sn sd Jr +
    mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
    (mordellGFxMulBitBudget
      (mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
      mordellNatBitWidth Jr)

/-- The fully reduced coefficient-table/rate-stream workspace is
dominated by the version with explicit rate-chain constructor widths. -/
theorem mordellRemainderFullRdivFullyReducedWorkspaceBitBudget_le_parameter
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullRdivFullyReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr ≤
    mordellRemainderFullRdivParameterWorkspaceBitBudget
      p P Q sn sd vn vd Jr := by
  have hWeight :=
    mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget_le_parameter
      p P Q vn vd Jr
  have hMul :
      mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) ≤
        mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) :=
    mordellGFxMulRWorkspaceBitBudget_mono p le_rfl hWeight
  have hTerm :=
    mordellGFxMulBitBudget_mono
      (mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr)
      (mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) le_rfl hWeight
  unfold mordellRemainderFullRdivFullyReducedWorkspaceBitBudget
    mordellRemainderFullRdivParameterWorkspaceBitBudget
  omega

/-- The literal source-derived Wrem is bounded by the joined
coefficient-input/rate-chain parameter envelope. -/
theorem mordellRemainderFullWorkspaceBitBudget_le_rdivParameter
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr ≤
    mordellRemainderFullRdivParameterWorkspaceBitBudget
      p P Q sn sd vn vd Jr :=
  le_trans
    (mordellRemainderFullWorkspaceBitBudget_le_rdivFullyReduced
      p P Q sn sd vn vd Jr)
    (mordellRemainderFullRdivFullyReducedWorkspaceBitBudget_le_parameter
      p P Q sn sd vn vd Jr)

end ThreeTen
end DirichletDivisor
