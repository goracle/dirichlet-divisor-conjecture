module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderDyadicRangeReduction

@[expose] public section

set_option linter.style.whitespace false

/-!
# Replace factorial-prefix width maxima in the concrete remainder workspace

The dyadic-only remainder reduction leaves finite maxima of factorial
prefix widths in the H/G coefficient constructors and in the exact
factorial weight word.  Since n! ≤ n^n and n < 2^bitWidth(n), every
factorial through Jr fits in Jr*bitWidth(Jr)+1 bits.  This module
substitutes that single explicit expression in both coefficient inputs
and the factorial/rate stream, and propagates the result to the complete
concrete remainder workspace.

The remaining maxima of powers of piFx, rational coefficient products,
and mixed dyadic/denominator products are not changed here.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## One uniform factorial-prefix width -/

/-- The explicit common width for all factorial words through Jr. -/
def mordellRemainderFactorialRangeWidthBudget (Jr : ℕ) : ℕ :=
  Jr * mordellNatBitWidth Jr + 1

/-- Every factorial prefix through Jr has at most
Jr*bitWidth(Jr)+1 signed-integer bits. -/
theorem mordellRemainderFactorialIntBitWidth_le
    (j Jr : ℕ) (hj : j ≤ Jr) :
    mordellIntBitWidth (j.factorial : ℤ) ≤
      mordellRemainderFactorialRangeWidthBudget Jr := by
  let w := mordellNatBitWidth j
  have hbase : j ≤ 2 ^ w :=
    Nat.le_of_lt (mordellNatBitWidth_spec j)
  have hpow : j ^ j ≤ (2 ^ w) ^ j :=
    Nat.pow_le_pow_left hbase j
  have hfactorial : j.factorial ≤ 2 ^ (j * w) := by
    calc
      j.factorial ≤ j ^ j := Nat.factorial_le_pow j
      _ ≤ (2 ^ w) ^ j := hpow
      _ = 2 ^ (w * j) := by rw [← pow_mul]
      _ = 2 ^ (j * w) := by rw [Nat.mul_comm]
  have hpositive : 0 < 2 ^ (j * w) := by positivity
  have hstrict : j.factorial < 2 ^ (j * w + 1) := by
    calc
      j.factorial ≤ 2 ^ (j * w) := hfactorial
      _ < 2 ^ (j * w) + 2 ^ (j * w) := by omega
      _ = 2 ^ (j * w + 1) := by rw [pow_succ]; ring
  have hwidth :
      mordellNatBitWidth (j.factorial) ≤ j * w + 1 :=
    mordellNatBitWidth_le_of_lt_pow (by omega) hstrict
  change mordellNatBitWidth (j.factorial) ≤
    Jr * mordellNatBitWidth Jr + 1
  have hmono : mordellNatBitWidth j ≤ mordellNatBitWidth Jr :=
    mordellNatBitWidth_monotone hj
  have hmul : j * mordellNatBitWidth j ≤
      Jr * mordellNatBitWidth Jr :=
    Nat.mul_le_mul hj hmono
  dsimp [w, mordellRemainderFactorialRangeWidthBudget] at *
  omega

/-- The recursive maximum of all factorial-prefix widths is bounded by
the single explicit factorial range budget. -/
theorem mordellRemainderIntRangeMax_factorial_le (Jr : ℕ) :
    mordellRemainderIntRangeMax Jr
      (fun j => (j.factorial : ℤ)) ≤
        mordellRemainderFactorialRangeWidthBudget Jr := by
  apply mordellRemainderIntRangeMax_le_of_forall Jr
    (mordellRemainderFactorialRangeWidthBudget Jr)
  intro j hj
  exact mordellRemainderFactorialIntBitWidth_le j Jr hj

/-! ## Factorial-weight word -/

/-- Factorial word workspace after reducing both the dyadic scale range
and the factorial-prefix range. -/
def mordellRemainderFactorialWordFactorialReducedBitBudget
    (p Jr : ℕ) : ℕ :=
  mordellRemainderFactorialRangeWidthBudget Jr + (p + 1)

/-- The factorial-reduced word budget dominates the previous
dyadic-reduced factorial word budget. -/
theorem mordellRemainderFactorialWordDyadicReducedBitBudget_le_factorialReduced
    (p Jr : ℕ) :
    mordellRemainderFactorialWordDyadicReducedBitBudget p Jr ≤
      mordellRemainderFactorialWordFactorialReducedBitBudget p Jr := by
  have hfact := mordellRemainderIntRangeMax_factorial_le Jr
  unfold mordellRemainderFactorialRangeWidthBudget at hfact
  unfold mordellRemainderFactorialWordDyadicReducedBitBudget
    mordellRemainderFactorialWordFactorialReducedBitBudget
    mordellRemainderFactorialRangeWidthBudget
  omega

/-- The original factorial-word workspace is bounded by the reduced
factorial-prefix expression. -/
theorem mordellRemainderFactorialWordBitBudget_le_factorialReduced
    (p Jr : ℕ) :
    mordellRemainderFactorialWordBitBudget p Jr ≤
      mordellRemainderFactorialWordFactorialReducedBitBudget p Jr :=
  le_trans
    (mordellRemainderFactorialWordBitBudget_le_dyadicReduced p Jr)
    (mordellRemainderFactorialWordDyadicReducedBitBudget_le_factorialReduced
      p Jr)

/-- The rate-inverse chain width with its two constructor leaves
written as explicit parameter widths. -/
def mordellRemainderRateInvChainExplicitBitBudget
    (p P Q : ℕ) (vd Jr : ℕ) : ℕ :=
  mordellGFxChainBitBudget
    (p + 1)
    (mordellRatInvNumeratorExplicitBitBudget p P Q vd)
    (Jr + 1)

/-- The recursive chain's source-derived width is exactly the explicit
linear expression; no hidden integer-width computation remains. -/
theorem mordellRemainderRateInvChainBitBudget_eq_explicit
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderRateInvChainBitBudget p P Q vn vd Jr =
      mordellRemainderRateInvChainExplicitBitBudget p P Q vd Jr := by
  unfold mordellRemainderRateInvChainBitBudget
    mordellRemainderRateInvChainExplicitBitBudget
    mordellGFxChainBitBudget
  rw [mordellIntBitWidth_two_pow_local,
    mordellRatInvNumeratorBitBudget_eq_explicit]

/-- Raw multiplication workspace for the rate-inverse chain after
substituting its explicit chain and factor widths. -/
def mordellRemainderRateInvChainExplicitMulWorkspaceBitBudget
    (p P Q : ℕ) (vd Jr : ℕ) : ℕ :=
  mordellGFxMulRWorkspaceBitBudget p
    (mordellRemainderRateInvChainExplicitBitBudget p P Q vd Jr)
    (mordellRatInvNumeratorExplicitBitBudget p P Q vd)

/-- The literal chain multiplication workspace is exactly its explicit
parameter form. -/
theorem mordellRemainderRateInvChainMulWorkspaceBitBudget_eq_explicit
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderRateInvChainMulWorkspaceBitBudget
        p P Q vn vd Jr =
      mordellRemainderRateInvChainExplicitMulWorkspaceBitBudget
        p P Q vd Jr := by
  unfold mordellRemainderRateInvChainMulWorkspaceBitBudget
    mordellRemainderRateInvChainExplicitMulWorkspaceBitBudget
  rw [mordellRemainderRateInvChainBitBudget_eq_explicit,
    mordellRatInvNumeratorBitBudget_eq_explicit]

/-! ## H/G rational coefficient-input workspaces -/

/-- H-input workspace with the factorial-prefix maximum replaced by the
explicit factorial range width. The dyadic maxima are already eliminated. -/
def mordellHCoefInputFactorialReducedWorkspaceBitBudget
    (p P Jr : ℕ) : ℕ :=
  mordellPiWorkspaceBitBudget P +
    mordellRemainderIntRangeMax Jr (fun i => (piFx P) ^ i) +
    (P * Jr + 1) +
    mordellRemainderFactorialRangeWidthBudget Jr +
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

/-- Gaussian-input workspace with the factorial-prefix maximum replaced
by the explicit factorial range width. The other rational product ranges
are retained exactly. -/
def mordellGaussCoefInputFactorialReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  mordellPiWorkspaceBitBudget P +
    mordellRemainderIntRangeMax Jr (fun k => (-1 : ℤ) ^ k) +
    mordellRemainderIntRangeMax Jr (fun k => (piFx P) ^ k) +
    mordellRemainderIntRangeMax Jr (fun k => (sn : ℤ) ^ k) +
    (P * Jr + 1) +
    mordellRemainderIntRangeMax Jr (fun k => (sd : ℤ) ^ k) +
    mordellRemainderFactorialRangeWidthBudget Jr +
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

/-- The factorial-reduced H-input envelope dominates its dyadic-reduced
source envelope. -/
theorem mordellHCoefInputDyadicReducedWorkspaceBitBudget_le_factorialReduced
    (p P Jr : ℕ) :
    mordellHCoefInputDyadicReducedWorkspaceBitBudget p P Jr ≤
      mordellHCoefInputFactorialReducedWorkspaceBitBudget p P Jr := by
  have hfact := mordellRemainderIntRangeMax_factorial_le Jr
  unfold mordellHCoefInputDyadicReducedWorkspaceBitBudget
    mordellHCoefInputFactorialReducedWorkspaceBitBudget
  omega

/-- The factorial-reduced G-input envelope dominates its dyadic-reduced
source envelope. -/
theorem mordellGaussCoefInputDyadicReducedWorkspaceBitBudget_le_factorialReduced
    (p P sn sd Jr : ℕ) :
    mordellGaussCoefInputDyadicReducedWorkspaceBitBudget p P sn sd Jr ≤
      mordellGaussCoefInputFactorialReducedWorkspaceBitBudget
        p P sn sd Jr := by
  have hfact := mordellRemainderIntRangeMax_factorial_le Jr
  unfold mordellGaussCoefInputDyadicReducedWorkspaceBitBudget
    mordellGaussCoefInputFactorialReducedWorkspaceBitBudget
  omega

/-- Common H/G input width after both dyadic and factorial range maxima
have been removed. -/
def mordellRemainderCoefficientInputFactorialReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  max
    (mordellHCoefInputFactorialReducedWorkspaceBitBudget p P Jr)
    (mordellGaussCoefInputFactorialReducedWorkspaceBitBudget
      p P sn sd Jr)

/-- Both reduced coefficient-input constructors fit the common envelope. -/
theorem mordellRemainderCoefficientInputDyadicReducedWorkspaceBitBudget_le_factorialReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderCoefficientInputDyadicReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderCoefficientInputFactorialReducedWorkspaceBitBudget
      p P sn sd Jr := by
  unfold mordellRemainderCoefficientInputDyadicReducedWorkspaceBitBudget
    mordellRemainderCoefficientInputFactorialReducedWorkspaceBitBudget
  exact max_le_max
    (mordellHCoefInputDyadicReducedWorkspaceBitBudget_le_factorialReduced
      p P Jr)
    (mordellGaussCoefInputDyadicReducedWorkspaceBitBudget_le_factorialReduced
      p P sn sd Jr)

/-! ## Persistent coefficient table -/

/-- Concrete persistent-table workspace with factorial-prefix maxima
removed from both literal H/G input constructors. -/
def mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  mordellRemainderCoefficientTableFullWorkspaceBitBudget p
    (mordellRemainderCoefficientInputFactorialReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderCoefficientInputFactorialReducedWorkspaceBitBudget
      p P sn sd Jr) Jr

/-- The factorial-reduced table workspace dominates the preceding
dyadic-reduced concrete table workspace. -/
theorem mordellRemainderConcreteCoefficientTableDyadicReducedWorkspaceBitBudget_le_factorialReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderConcreteCoefficientTableDyadicReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
      p P sn sd Jr := by
  have hInput :=
    mordellRemainderCoefficientInputDyadicReducedWorkspaceBitBudget_le_factorialReduced
      p P sn sd Jr
  change mordellRemainderCoefficientTableFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputDyadicReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputDyadicReducedWorkspaceBitBudget
        p P sn sd Jr) Jr ≤
    mordellRemainderCoefficientTableFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputFactorialReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputFactorialReducedWorkspaceBitBudget
        p P sn sd Jr) Jr
  exact mordellRemainderCoefficientTableFullWorkspaceBitBudget_mono_inputs
    p _ _ _ _ Jr hInput hInput

/-- The original concrete coefficient table is bounded by the
factorial-reduced table workspace. -/
theorem mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget_le_factorialReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
      p P sn sd Jr :=
  le_trans
    (mordellRemainderConcreteCoefficientTableFullWorkspaceBitBudget_le_dyadicReduced
      p P sn sd Jr)
    (mordellRemainderConcreteCoefficientTableDyadicReducedWorkspaceBitBudget_le_factorialReduced
      p P sn sd Jr)

/-! ## Factorial/rate weight stream -/

/-- Complete factorial/rate stream after replacing the factorial-prefix
maximum by the explicit factorial range budget. -/
def mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderRateInvInputDyadicReducedWorkspaceBitBudget
      p P Q vn vd +
    mordellRemainderRateInvChainBitBudget p P Q vn vd Jr +
    mordellRemainderRateInvChainMulWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellRemainderFactorialWordFactorialReducedBitBudget p Jr +
    mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderFactorialWordFactorialReducedBitBudget p Jr)
      (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr) +
    mordellGFxMulBitBudget
      (mordellRemainderFactorialWordFactorialReducedBitBudget p Jr)
      (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr)

/-- The factorial-reduced stream workspace dominates the dyadic-reduced
weight stream workspace. -/
theorem mordellRemainderWeightStreamDyadicReducedWorkspaceBitBudget_le_factorialReduced
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderWeightStreamDyadicReducedWorkspaceBitBudget
      p P Q vn vd Jr ≤
    mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr := by
  have hFactor :=
    mordellRemainderFactorialWordDyadicReducedBitBudget_le_factorialReduced
      p Jr
  have hMulRaw :
      mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderFactorialWordDyadicReducedBitBudget p Jr)
          (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr) ≤
        mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderFactorialWordFactorialReducedBitBudget p Jr)
          (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr) :=
    mordellGFxMulRWorkspaceBitBudget_mono p hFactor le_rfl
  have hMulOut :=
    mordellGFxMulBitBudget_mono
      (mordellRemainderFactorialWordDyadicReducedBitBudget p Jr)
      (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr)
      (mordellRemainderFactorialWordFactorialReducedBitBudget p Jr)
      (mordellRemainderRateInvChainBitBudget p P Q vn vd Jr)
      hFactor le_rfl
  unfold mordellRemainderWeightStreamDyadicReducedWorkspaceBitBudget
    mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
  omega

/-- The original literal weight stream is bounded by the factorial-
reduced stream workspace. -/
theorem mordellRemainderWeightStreamWorkspaceBitBudget_le_factorialReduced
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderWeightStreamWorkspaceBitBudget p P Q vn vd Jr ≤
    mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr :=
  le_trans
    (mordellRemainderWeightStreamWorkspaceBitBudget_le_dyadicReduced
      p P Q vn vd Jr)
    (mordellRemainderWeightStreamDyadicReducedWorkspaceBitBudget_le_factorialReduced
      p P Q vn vd Jr)

/-- The fully parameterized factorial/rate stream workspace.
Both the reciprocal-rate constructor and its repeated chain now use
explicit input widths, while the factorial prefix uses its uniform range
bound. -/
def mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderRateInvInputDyadicReducedWorkspaceBitBudget
      p P Q vn vd +
    mordellRemainderRateInvChainExplicitBitBudget p P Q vd Jr +
    mordellRemainderRateInvChainExplicitMulWorkspaceBitBudget
      p P Q vd Jr +
    mordellRemainderFactorialWordFactorialReducedBitBudget p Jr +
    mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderFactorialWordFactorialReducedBitBudget p Jr)
      (mordellRemainderRateInvChainExplicitBitBudget p P Q vd Jr) +
    mordellGFxMulBitBudget
      (mordellRemainderFactorialWordFactorialReducedBitBudget p Jr)
      (mordellRemainderRateInvChainExplicitBitBudget p P Q vd Jr)

theorem mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget_le_parameter
    (p P Q : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr ≤
      mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr := by
  have hChain :=
    mordellRemainderRateInvChainBitBudget_eq_explicit
      p P Q vn vd Jr
  have hChainMul :=
    mordellRemainderRateInvChainMulWorkspaceBitBudget_eq_explicit
      p P Q vn vd Jr
  unfold mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
    mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget
  rw [hChain, hChainMul]

/-! ## Complete concrete remainder workspace -/

/-- Full remainder workspace after the dyadic and factorial-prefix
reductions have been propagated through both the coefficient table and
the factorial/rate stream. -/
def mordellRemainderFullFactorialReducedWorkspaceBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
      p P sn sd Jr +
    mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
    (mordellGFxMulBitBudget
      (mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
      mordellNatBitWidth Jr)

/-- Complete Wrem after replacing the recursive rate-chain width and
its multiplication workspace by their explicit parameter expressions. -/
def mordellRemainderFullParameterFactorialReducedWorkspaceBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
      p P sn sd Jr +
    mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
    (mordellGFxMulBitBudget
      (mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
      mordellNatBitWidth Jr)

/-- The full factorial-reduced Wrem is dominated by the envelope with
explicit reciprocal-rate chain parameters. -/
theorem mordellRemainderFullFactorialReducedWorkspaceBitBudget_le_parameter
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullFactorialReducedWorkspaceBitBudget
        p P Q sn sd vn vd Jr ≤
      mordellRemainderFullParameterFactorialReducedWorkspaceBitBudget
        p P Q sn sd vn vd Jr := by
  have hWeight :=
    mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget_le_parameter
      p P Q vn vd Jr
  have hMul :
      mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) ≤
        mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) :=
    mordellGFxMulRWorkspaceBitBudget_mono p le_rfl hWeight
  have hTerm :=
    mordellGFxMulBitBudget_mono
      (mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr)
      (mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamParameterFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) le_rfl hWeight
  unfold mordellRemainderFullFactorialReducedWorkspaceBitBudget
    mordellRemainderFullParameterFactorialReducedWorkspaceBitBudget
  omega

/-- The complete literal remainder workspace is dominated by the
factorial-reduced envelope, including the final weighted products and all
outer partial-sum accumulators. -/
theorem mordellRemainderFullDyadicReducedWorkspaceBitBudget_le_factorialReduced
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullDyadicReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr ≤
    mordellRemainderFullFactorialReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr := by
  have hTable :=
    mordellRemainderConcreteCoefficientTableDyadicReducedWorkspaceBitBudget_le_factorialReduced
      p P sn sd Jr
  have hWeight :=
    mordellRemainderWeightStreamDyadicReducedWorkspaceBitBudget_le_factorialReduced
      p P Q vn vd Jr
  have hMul :=
    mordellGFxMulRWorkspaceBitBudget_mono p hTable hWeight
  have hTerm := mordellGFxMulBitBudget_mono
    (mordellRemainderConcreteCoefficientTableDyadicReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamDyadicReducedWorkspaceBitBudget
      p P Q vn vd Jr)
    (mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr) hTable hWeight
  unfold mordellRemainderFullDyadicReducedWorkspaceBitBudget
    mordellRemainderFullFactorialReducedWorkspaceBitBudget
  omega

/-- The original source-derived Wrem is dominated by the new envelope
with all pure dyadic and factorial-prefix width maxima eliminated. -/
theorem mordellRemainderFullWorkspaceBitBudget_le_factorialReduced
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr ≤
    mordellRemainderFullFactorialReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr :=
  le_trans
    (mordellRemainderFullWorkspaceBitBudget_le_dyadicReduced
      p P Q sn sd vn vd Jr)
    (mordellRemainderFullDyadicReducedWorkspaceBitBudget_le_factorialReduced
      p P Q sn sd vn vd Jr)

/-- The original source-derived Wrem is dominated by the parameterized
factorial-reduced envelope, including the explicit rate-chain costs. -/
theorem mordellRemainderFullWorkspaceBitBudget_le_parameterFactorialReduced
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr ≤
      mordellRemainderFullParameterFactorialReducedWorkspaceBitBudget
        p P Q sn sd vn vd Jr :=
  le_trans
    (mordellRemainderFullWorkspaceBitBudget_le_factorialReduced
      p P Q sn sd vn vd Jr)
    (mordellRemainderFullFactorialReducedWorkspaceBitBudget_le_parameter
      p P Q sn sd vn vd Jr)


end ThreeTen
end DirichletDivisor
