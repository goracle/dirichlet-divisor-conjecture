module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderFullWorkspaceBitWidth
public import DirichletDivisor.FrequencyLocalized.MordellHalflineEPowerWidthReduction

@[expose] public section

set_option linter.style.whitespace false

/-!
# Remove finite dyadic range maxima from the concrete remainder workspace

The literal remainder constructors currently store finite maxima of the
bit widths of powers 2^i.  These maxima are exactly bounded by the final
exponent plus one.  This module replaces those maxima in the reciprocal-rate
input, factorial scaling, and H/G coefficient-input envelopes, then
propagates the reductions through the persistent coefficient table, the
factorial/rate weight stream, and the complete concrete remainder workspace.

Other finite maxima (notably factorial and rational coefficient products)
are deliberately retained here; they are the next reduction layer.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Upper bounds for the recursively defined finite maxima -/

/-- A pointwise upper bound for every entry also bounds the recursive
maximum of the first n+1 entries. -/
theorem mordellRemainderIntRangeMax_le_of_forall
    (n B : ℕ) (f : ℕ → ℤ)
    (h : ∀ j, j ≤ n → mordellIntBitWidth (f j) ≤ B) :
    mordellRemainderIntRangeMax n f ≤ B := by
  induction n with
  | zero =>
      change mordellIntBitWidth (f 0) ≤ B
      exact h 0 (by omega)
  | succ n ih =>
      change max (mordellRemainderIntRangeMax n f)
        (mordellIntBitWidth (f (n + 1))) ≤ B
      exact max_le
        (ih (fun j hj => h j (by omega)))
        (h (n + 1) (by omega))

/-- The natural-valued counterpart of the finite-maximum upper bound. -/
theorem mordellRemainderNatRangeMax_le_of_forall
    (n B : ℕ) (f : ℕ → ℕ)
    (h : ∀ j, j ≤ n → f j ≤ B) :
    mordellRemainderNatRangeMax n f ≤ B := by
  induction n with
  | zero =>
      change f 0 ≤ B
      exact h 0 (by omega)
  | succ n ih =>
      change max (mordellRemainderNatRangeMax n f) (f (n + 1)) ≤ B
      exact max_le
        (ih (fun j hj => h j (by omega)))
        (h (n + 1) (by omega))

/-- The exact width of 2^i makes the finite dyadic range maximum at most
n+1, independent of the recursive max construction. -/
theorem mordellRemainderIntRangeMax_twoPow_le (n : ℕ) :
    mordellRemainderIntRangeMax n (fun i => (2 : ℤ) ^ i) ≤ n + 1 := by
  apply mordellRemainderIntRangeMax_le_of_forall n (n + 1)
  intro i hi
  rw [mordellIntBitWidth_two_pow]
  omega

/-! ## Reciprocal-rate input and factorial scaling -/

/-- The reciprocal-rate constructor workspace after replacing the three
finite dyadic range maxima by their exact exponent-plus-one bounds. -/
def mordellRemainderRateInvInputDyadicReducedWorkspaceBitBudget
    (p P Q : ℕ) (vn : ℤ) (vd : ℕ) : ℕ :=
  mordellPiWorkspaceBitBudget P +
    mordellSqrt2FxWorkspaceBitBudget Q +
    mordellRdivGWorkspaceBitBudget
      (mordellRatInvNumeratorBitBudget p P Q vd)
      (mordellRatInvDenominatorBitBudget P Q vn) +
    (p + 1) + (P + 1) + (Q + 1)

/-- The dyadic-reduced reciprocal-rate input workspace dominates the
literal constructor workspace. -/
theorem mordellRemainderRateInvInputWorkspaceBitBudget_le_dyadicReduced
    (p P Q : ℕ) (vn : ℤ) (vd : ℕ) :
    mordellRemainderRateInvInputWorkspaceBitBudget p P Q vn vd ≤
      mordellRemainderRateInvInputDyadicReducedWorkspaceBitBudget
        p P Q vn vd := by
  have hp := mordellRemainderIntRangeMax_twoPow_le p
  have hP := mordellRemainderIntRangeMax_twoPow_le P
  have hQ := mordellRemainderIntRangeMax_twoPow_le Q
  unfold mordellRemainderRateInvInputWorkspaceBitBudget
    mordellRemainderRateInvInputDyadicReducedWorkspaceBitBudget
  omega

/-- The factorial word workspace with its dyadic scale range reduced. -/
def mordellRemainderFactorialWordDyadicReducedBitBudget
    (p Jr : ℕ) : ℕ :=
  mordellRemainderIntRangeMax Jr (fun j => (j.factorial : ℤ)) + (p + 1)

/-- The reduced factorial-word width dominates the exact factorial-word
workspace, since the dyadic scaling word 2^p has width p+1. -/
theorem mordellRemainderFactorialWordBitBudget_le_dyadicReduced
    (p Jr : ℕ) :
    mordellRemainderFactorialWordBitBudget p Jr ≤
      mordellRemainderFactorialWordDyadicReducedBitBudget p Jr := by
  have hp := mordellRemainderIntRangeMax_twoPow_le p
  unfold mordellRemainderFactorialWordBitBudget
    mordellRemainderFactorialWordDyadicReducedBitBudget
  omega

/-! ## Dyadic-reduced coefficient-input workspaces -/

/-- H-input workspace with the two pure dyadic range maxima replaced by
their exponent-plus-one bounds. -/
def mordellHCoefInputDyadicReducedWorkspaceBitBudget
    (p P Jr : ℕ) : ℕ :=
  mordellPiWorkspaceBitBudget P +
    mordellRemainderIntRangeMax Jr (fun i => (piFx P) ^ i) +
    (P * Jr + 1) +
    mordellRemainderIntRangeMax Jr (fun i => (i.factorial : ℤ)) +
    mordellRemainderIntRangeMax Jr (mordellHInputNumerator P) +
    mordellRemainderIntRangeMax Jr (mordellHInputDenominator P) +
    (p + 1) +
    mordellRemainderIntRangeMax Jr
      (fun j => mordellHInputNumerator P j * (2 : ℤ) ^ p) +
    mordellRemainderNatRangeMax Jr (fun j =>
      mordellRdivGWorkspaceBitBudget
        (mordellIntBitWidth
          (mordellHInputNumerator P j * (2 : ℤ) ^ p))
        (mordellIntBitWidth (mordellHInputDenominator P j)))

/-- Gaussian-input workspace with its pure dyadic range maxima replaced
by exponent-plus-one bounds. The mixed dyadic/denominator product range
remains explicit. -/
def mordellGaussCoefInputDyadicReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  mordellPiWorkspaceBitBudget P +
    mordellRemainderIntRangeMax Jr (fun k => (-1 : ℤ) ^ k) +
    mordellRemainderIntRangeMax Jr (fun k => (piFx P) ^ k) +
    mordellRemainderIntRangeMax Jr (fun k => (sn : ℤ) ^ k) +
    (P * Jr + 1) +
    mordellRemainderIntRangeMax Jr (fun k => (sd : ℤ) ^ k) +
    mordellRemainderIntRangeMax Jr (fun k => (k.factorial : ℤ)) +
    mordellRemainderIntRangeMax Jr
      (fun k => (-1 : ℤ) ^ k * (piFx P) ^ k) +
    mordellRemainderIntRangeMax Jr (mordellGInputNumerator P sn) +
    mordellRemainderIntRangeMax Jr
      (fun k => (2 : ℤ) ^ (P * k) * (sd : ℤ) ^ k) +
    mordellRemainderIntRangeMax Jr (mordellGInputDenominator P sd) +
    (p + 1) +
    mordellRemainderIntRangeMax Jr
      (fun k => mordellGInputNumerator P sn k * (2 : ℤ) ^ p) +
    mordellRemainderNatRangeMax Jr (fun j =>
      let k := j / 2
      mordellRdivGWorkspaceBitBudget
        (mordellIntBitWidth
          (mordellGInputNumerator P sn k * (2 : ℤ) ^ p))
        (mordellIntBitWidth (mordellGInputDenominator P sd k)))

/-- The reduced H-input workspace dominates the source-defined H
constructor envelope. -/
theorem mordellHCoefInputWorkspaceBitBudget_le_dyadicReduced
    (p P Jr : ℕ) :
    mordellHCoefInputWorkspaceBitBudget p P Jr ≤
      mordellHCoefInputDyadicReducedWorkspaceBitBudget p P Jr := by
  have hPJ := mordellRemainderIntRangeMax_twoPow_le (P * Jr)
  have hp := mordellRemainderIntRangeMax_twoPow_le p
  unfold mordellHCoefInputWorkspaceBitBudget
    mordellHCoefInputDyadicReducedWorkspaceBitBudget
  omega

/-- The reduced Gaussian-input workspace dominates the source-defined
G constructor envelope. -/
theorem mordellGaussCoefInputWorkspaceBitBudget_le_dyadicReduced
    (p P sn sd Jr : ℕ) :
    mordellGaussCoefInputWorkspaceBitBudget p P sn sd Jr ≤
      mordellGaussCoefInputDyadicReducedWorkspaceBitBudget
        p P sn sd Jr := by
  have hPJ := mordellRemainderIntRangeMax_twoPow_le (P * Jr)
  have hp := mordellRemainderIntRangeMax_twoPow_le p
  unfold mordellGaussCoefInputWorkspaceBitBudget
    mordellGaussCoefInputDyadicReducedWorkspaceBitBudget
  omega

/-- One H/G input envelope after eliminating all pure dyadic range
maxima from both literal coefficient constructors. -/
def mordellRemainderCoefficientInputDyadicReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  max
    (mordellHCoefInputDyadicReducedWorkspaceBitBudget p P Jr)
    (mordellGaussCoefInputDyadicReducedWorkspaceBitBudget
      p P sn sd Jr)

/-- The reduced common coefficient-input envelope dominates both
source-defined input workspaces. -/
theorem mordellRemainderCoefficientInputWorkspaceBitBudget_le_dyadicReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderCoefficientInputWorkspaceBitBudget p P sn sd Jr ≤
      mordellRemainderCoefficientInputDyadicReducedWorkspaceBitBudget
        p P sn sd Jr := by
  unfold mordellRemainderCoefficientInputWorkspaceBitBudget
    mordellRemainderCoefficientInputDyadicReducedWorkspaceBitBudget
  exact max_le_max
    (mordellHCoefInputWorkspaceBitBudget_le_dyadicReduced p P Jr)
    (mordellGaussCoefInputWorkspaceBitBudget_le_dyadicReduced
      p P sn sd Jr)

/-! ## Monotonicity of the persistent coefficient-table budget -/

/-- Rounded-product output width is monotone in both input widths. -/
theorem mordellGFxMulBitBudget_mono
    (A B A' B' : ℕ) (hA : A ≤ A') (hB : B ≤ B') :
    mordellGFxMulBitBudget A B ≤ mordellGFxMulBitBudget A' B' := by
  unfold mordellGFxMulBitBudget
  omega

/-- The persistent coefficient recurrence is monotone in both input
coordinate budgets. -/
theorem mordellRemainderCoefficientTableBitBudget_mono_inputs
    (G G' H H' n : ℕ) (hG : G ≤ G') (hH : H ≤ H') :
    mordellRemainderCoefficientTableBitBudget G H n ≤
      mordellRemainderCoefficientTableBitBudget G' H' n := by
  induction n with
  | zero =>
      exact hG
  | succ n ih =>
      simp only [mordellRemainderCoefficientTableBitBudget_succ]
      omega

/-- The full table workspace is monotone in both input coordinate
budgets, including every retained table entry, raw multiplication, and
row-sum accumulator. -/
theorem mordellRemainderCoefficientTableFullWorkspaceBitBudget_mono_inputs
    (p G G' H H' Jr : ℕ) (hG : G ≤ G') (hH : H ≤ H') :
    mordellRemainderCoefficientTableFullWorkspaceBitBudget p G H Jr ≤
      mordellRemainderCoefficientTableFullWorkspaceBitBudget p G' H' Jr := by
  have hTable :=
    mordellRemainderCoefficientTableBitBudget_mono_inputs
      G G' H H' Jr hG hH
  have hMul :
      mordellRemainderCoefficientMulWorkspaceBitBudget p G H Jr ≤
        mordellRemainderCoefficientMulWorkspaceBitBudget p G' H' Jr := by
    unfold mordellRemainderCoefficientMulWorkspaceBitBudget
    exact mordellGFxMulRWorkspaceBitBudget_mono p hH hTable
  have hTerm :=
    mordellGFxMulBitBudget_mono H
      (mordellRemainderCoefficientTableBitBudget G H Jr) H'
      (mordellRemainderCoefficientTableBitBudget G' H' Jr) hH hTable
  have hRow :
      mordellRemainderCoefficientRowSumBitBudget G H Jr ≤
        mordellRemainderCoefficientRowSumBitBudget G' H' Jr := by
    unfold mordellRemainderCoefficientRowSumBitBudget
      mordellRemainderCoefficientTermBitBudget
    exact Nat.add_le_add_right hTerm _
  unfold mordellRemainderCoefficientTableFullWorkspaceBitBudget
  exact max_le_max (max_le_max hG hH)
    (max_le_max hTable (max_le_max hMul hRow))

/-- Concrete persistent-table workspace after replacing the dyadic
maxima in both literal coefficient-input constructors. -/
def mordellRemainderConcreteCoefficientTableDyadicReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  mordellRemainderCoefficientTableFullWorkspaceBitBudget p
    (mordellRemainderCoefficientInputDyadicReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderCoefficientInputDyadicReducedWorkspaceBitBudget
      p P sn sd Jr) Jr

/-- The reduced concrete table workspace dominates the original one. -/
theorem mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget_le_dyadicReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderConcreteCoefficientTableDyadicReducedWorkspaceBitBudget
      p P sn sd Jr := by
  have hInput :=
    mordellRemainderCoefficientInputWorkspaceBitBudget_le_dyadicReduced
      p P sn sd Jr
  change mordellRemainderCoefficientTableFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputWorkspaceBitBudget p P sn sd Jr)
      (mordellRemainderCoefficientInputWorkspaceBitBudget p P sn sd Jr) Jr ≤
    mordellRemainderCoefficientTableFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputDyadicReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputDyadicReducedWorkspaceBitBudget
        p P sn sd Jr) Jr
  exact mordellRemainderCoefficientTableFullWorkspaceBitBudget_mono_inputs
    p _ _ _ _ Jr hInput hInput

/-! ## Propagate the reductions through the rate/factorial stream -/

/-- Complete factorial/rate stream workspace with dyadic-only maxima
removed from the rational input, precision scale, and factorial word. -/
def mordellRemainderWeightStreamDyadicReducedWorkspaceBitBudget
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderRateInvInputDyadicReducedWorkspaceBitBudget
      p P Q vn vd +
    mordellRemainderRateInvChainBitBudget p P Q vn vd Jr +
    mordellRemainderRateInvChainMulWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellRemainderFactorialWordDyadicReducedBitBudget p Jr +
    mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderFactorialWordDyadicReducedBitBudget p Jr)
      (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr) +
    mordellGFxMulBitBudget
      (mordellRemainderFactorialWordDyadicReducedBitBudget p Jr)
      (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr)

/-- The dyadic-reduced weight stream workspace dominates every component
of the literal factorial/rate stream workspace. -/
theorem mordellRemainderWeightStreamWorkspaceBitBudget_le_dyadicReduced
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderWeightStreamWorkspaceBitBudget p P Q vn vd Jr ≤
      mordellRemainderWeightStreamDyadicReducedWorkspaceBitBudget
        p P Q vn vd Jr := by
  have hInput :=
    mordellRemainderRateInvInputWorkspaceBitBudget_le_dyadicReduced
      p P Q vn vd
  have hFactor :=
    mordellRemainderFactorialWordBitBudget_le_dyadicReduced p Jr
  have hMulRaw :
      mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderFactorialWordBitBudget p Jr)
          (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr) ≤
        mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderFactorialWordDyadicReducedBitBudget p Jr)
          (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr) :=
    mordellGFxMulRWorkspaceBitBudget_mono p hFactor le_rfl
  have hMulOut :=
    mordellGFxMulBitBudget_mono
      (mordellRemainderFactorialWordBitBudget p Jr)
      (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr)
      (mordellRemainderFactorialWordDyadicReducedBitBudget p Jr)
      (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr)
      hFactor le_rfl
  unfold mordellRemainderWeightStreamWorkspaceBitBudget
    mordellRemainderWeightStreamDyadicReducedWorkspaceBitBudget
  omega

/-! ## One reduced workspace for the complete concrete remainder -/

/-- Complete concrete remainder workspace after the dyadic-only
reductions have been propagated through both table and weight streams. -/
def mordellRemainderFullDyadicReducedWorkspaceBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderConcreteCoefficientTableDyadicReducedWorkspaceBitBudget
      p P sn sd Jr +
    mordellRemainderWeightStreamDyadicReducedWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderConcreteCoefficientTableDyadicReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamDyadicReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
    (mordellGFxMulBitBudget
      (mordellRemainderConcreteCoefficientTableDyadicReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamDyadicReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
      mordellNatBitWidth Jr)

/-- The single reduced remainder workspace dominates the original
source-derived Wrem, including its final weighted products and all
partial sumFx prefixes. -/
theorem mordellRemainderFullWorkspaceBitBudget_le_dyadicReduced
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr ≤
      mordellRemainderFullDyadicReducedWorkspaceBitBudget
        p P Q sn sd vn vd Jr := by
  have hTable :=
    mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget_le_dyadicReduced
      p P sn sd Jr
  have hWeight :=
    mordellRemainderWeightStreamWorkspaceBitBudget_le_dyadicReduced
      p P Q vn vd Jr
  have hMul := mordellGFxMulRWorkspaceBitBudget_mono p hTable hWeight
  have hTerm := mordellGFxMulBitBudget_mono
    (mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamWorkspaceBitBudget p P Q vn vd Jr)
    (mordellRemainderConcreteCoefficientTableDyadicReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamDyadicReducedWorkspaceBitBudget
      p P Q vn vd Jr) hTable hWeight
  change
    mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
        p P sn sd Jr +
      mordellRemainderWeightStreamWorkspaceBitBudget
        p P Q vn vd Jr +
      mordellGFxMulRWorkspaceBitBudget p
        (mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
          p P sn sd Jr)
        (mordellRemainderWeightStreamWorkspaceBitBudget p P Q vn vd Jr) +
      (mordellGFxMulBitBudget
        (mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
          p P sn sd Jr)
        (mordellRemainderWeightStreamWorkspaceBitBudget p P Q vn vd Jr) +
        mordellNatBitWidth Jr) ≤
    mordellRemainderFullDyadicReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr
  unfold mordellRemainderFullDyadicReducedWorkspaceBitBudget
  omega

/-- The reduced source workspace is exactly the explicit rational
product-tree and rounded-division expression. -/
theorem mordellRemainderRateInvInputDyadicReducedWorkspaceBitBudget_eq_explicit
    (p P Q : ℕ) (vn : ℤ) (vd : ℕ) :
    mordellRemainderRateInvInputDyadicReducedWorkspaceBitBudget
        p P Q vn vd =
      mordellRemainderRateInvInputExplicitWorkspaceBitBudget
        p P Q vn vd := by
  unfold mordellRemainderRateInvInputDyadicReducedWorkspaceBitBudget
    mordellRemainderRateInvInputExplicitWorkspaceBitBudget
    mordellRdivGWorkspaceBitBudget
  rw [mordellRatInvNumeratorBitBudget_eq_explicit,
    mordellRatInvDenominatorBitBudget_eq_explicit]

end ThreeTen
end DirichletDivisor
