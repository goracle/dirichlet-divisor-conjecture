module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderFactorialRangeReduction

@[expose] public section

set_option linter.style.whitespace false

/-!
# Replace piFx power-range maxima in the concrete remainder workspace

For the exact Machin word piFx P, every power through Jr has width at
most Jr * bitWidth(piFx P) + 1.  This module removes those two repeated
finite maxima from the H/G coefficient-input envelopes and propagates the
smaller inputs through the persistent table and complete Wrem.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Uniform width for powers of the fixed integer piFx P through Jr. -/
def mordellRemainderPiPowerRangeWidthBudget (P Jr : ℕ) : ℕ :=
  Jr * mordellIntBitWidth (piFx P) + 1

/-- Every power of piFx P through exponent Jr fits the explicit
exponent-times-base-width budget. -/
theorem mordellRemainderPiPowerIntBitWidth_le
    (j Jr P : ℕ) (hj : j ≤ Jr) :
    mordellIntBitWidth ((piFx P) ^ j) ≤
      mordellRemainderPiPowerRangeWidthBudget P Jr := by
  have hbase : (piFx P).natAbs < 2 ^ mordellIntBitWidth (piFx P) :=
    mordellIntBitWidth_spec (piFx P)
  have hpow : (piFx P).natAbs ^ j ≤ (2 ^ mordellIntBitWidth (piFx P)) ^ j :=
    Nat.pow_le_pow_left (Nat.le_of_lt hbase) j
  have hfactorial :
      ((piFx P) ^ j).natAbs ≤ 2 ^ (j * mordellIntBitWidth (piFx P)) := by
    rw [Int.natAbs_pow]
    calc
      (piFx P).natAbs ^ j ≤ (2 ^ mordellIntBitWidth (piFx P)) ^ j := hpow
      _ = 2 ^ (mordellIntBitWidth (piFx P) * j) := by rw [← pow_mul]
      _ = 2 ^ (j * mordellIntBitWidth (piFx P)) := by rw [Nat.mul_comm]
  have hpositive : 0 < 2 ^ (j * mordellIntBitWidth (piFx P)) := by positivity
  have hstrict :
      ((piFx P) ^ j).natAbs < 2 ^ (j * mordellIntBitWidth (piFx P) + 1) := by
    calc
      ((piFx P) ^ j).natAbs ≤ 2 ^ (j * mordellIntBitWidth (piFx P)) := hfactorial
      _ < 2 ^ (j * mordellIntBitWidth (piFx P)) +
            2 ^ (j * mordellIntBitWidth (piFx P)) := by omega
      _ = 2 ^ (j * mordellIntBitWidth (piFx P) + 1) := by rw [pow_succ]; ring
  have hwidth :
      mordellNatBitWidth (((piFx P) ^ j).natAbs) ≤
        j * mordellIntBitWidth (piFx P) + 1 :=
    mordellNatBitWidth_le_of_lt_pow (by omega) hstrict
  have hmono :
      j * mordellIntBitWidth (piFx P) ≤ Jr * mordellIntBitWidth (piFx P) :=
    Nat.mul_le_mul hj (le_refl (mordellIntBitWidth (piFx P)))
  unfold mordellRemainderPiPowerRangeWidthBudget
  change mordellNatBitWidth (((piFx P) ^ j).natAbs) ≤
    Jr * mordellIntBitWidth (piFx P) + 1
  omega

/-- The finite recursive maximum of piFx powers is bounded by one
explicit width expression. -/
theorem mordellRemainderIntRangeMax_piPow_le (P Jr : ℕ) :
    mordellRemainderIntRangeMax Jr (fun j => (piFx P) ^ j) ≤
      mordellRemainderPiPowerRangeWidthBudget P Jr := by
  apply mordellRemainderIntRangeMax_le_of_forall Jr
    (mordellRemainderPiPowerRangeWidthBudget P Jr)
  intro j hj
  exact mordellRemainderPiPowerIntBitWidth_le j Jr P hj

/-- H-input workspace after replacing the piFx-power maximum as well
as the already-reduced dyadic and factorial maxima. -/
def mordellHCoefInputPiReducedWorkspaceBitBudget
    (p P Jr : ℕ) : ℕ :=
  mordellPiWorkspaceBitBudget P +
    mordellRemainderPiPowerRangeWidthBudget P Jr +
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

/-- G-input workspace after replacing the pure piFx-power maximum.
The remaining rational product maxima are intentionally retained. -/
def mordellGaussCoefInputPiReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  mordellPiWorkspaceBitBudget P +
    mordellRemainderIntRangeMax Jr (fun k => (-1 : ℤ) ^ k) +
    mordellRemainderPiPowerRangeWidthBudget P Jr +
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

/-- The pi-reduced H envelope dominates the factorial-reduced H
envelope. -/
theorem mordellHCoefInputFactorialReducedWorkspaceBitBudget_le_piReduced
    (p P Jr : ℕ) :
    mordellHCoefInputFactorialReducedWorkspaceBitBudget p P Jr ≤
      mordellHCoefInputPiReducedWorkspaceBitBudget p P Jr := by
  have hpi := mordellRemainderIntRangeMax_piPow_le P Jr
  unfold mordellHCoefInputFactorialReducedWorkspaceBitBudget
    mordellHCoefInputPiReducedWorkspaceBitBudget
  omega

/-- The pi-reduced G envelope dominates the factorial-reduced G
envelope. -/
theorem mordellGaussCoefInputFactorialReducedWorkspaceBitBudget_le_piReduced
    (p P sn sd Jr : ℕ) :
    mordellGaussCoefInputFactorialReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellGaussCoefInputPiReducedWorkspaceBitBudget p P sn sd Jr := by
  have hpi := mordellRemainderIntRangeMax_piPow_le P Jr
  unfold mordellGaussCoefInputFactorialReducedWorkspaceBitBudget
    mordellGaussCoefInputPiReducedWorkspaceBitBudget
  omega

/-- Common H/G input width after the piFx-power range maximum has also
been removed. -/
def mordellRemainderCoefficientInputPiReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  max
    (mordellHCoefInputPiReducedWorkspaceBitBudget p P Jr)
    (mordellGaussCoefInputPiReducedWorkspaceBitBudget p P sn sd Jr)

/-- The common pi-reduced input dominates the preceding common
factorial-reduced input. -/
theorem mordellRemainderCoefficientInputFactorialReducedWorkspaceBitBudget_le_piReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderCoefficientInputFactorialReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderCoefficientInputPiReducedWorkspaceBitBudget
      p P sn sd Jr := by
  unfold mordellRemainderCoefficientInputFactorialReducedWorkspaceBitBudget
    mordellRemainderCoefficientInputPiReducedWorkspaceBitBudget
  exact max_le_max
    (mordellHCoefInputFactorialReducedWorkspaceBitBudget_le_piReduced
      p P Jr)
    (mordellGaussCoefInputFactorialReducedWorkspaceBitBudget_le_piReduced
      p P sn sd Jr)

/-- Persistent coefficient-table workspace with the piFx power maxima
removed from both literal coefficient inputs. -/
def mordellRemainderConcreteCoefficientTablePiReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  mordellRemainderCoefficientTableFullWorkspaceBitBudget p
    (mordellRemainderCoefficientInputPiReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderCoefficientInputPiReducedWorkspaceBitBudget
      p P sn sd Jr) Jr

/-- The persistent table is monotone in its two input-width budgets. -/
theorem mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget_le_piReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderConcreteCoefficientTablePiReducedWorkspaceBitBudget
      p P sn sd Jr := by
  have hInput :=
    mordellRemainderCoefficientInputFactorialReducedWorkspaceBitBudget_le_piReduced
      p P sn sd Jr
  change mordellRemainderCoefficientTableFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputFactorialReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputFactorialReducedWorkspaceBitBudget
        p P sn sd Jr) Jr ≤
    mordellRemainderCoefficientTableFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputPiReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputPiReducedWorkspaceBitBudget
        p P sn sd Jr) Jr
  exact mordellRemainderCoefficientTableFullWorkspaceBitBudget_mono_inputs
    p _ _ _ _ Jr hInput hInput

/-- Complete remainder workspace after eliminating the pure dyadic,
factorial-prefix, and piFx-power finite maxima. -/
def mordellRemainderFullPiReducedWorkspaceBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderConcreteCoefficientTablePiReducedWorkspaceBitBudget
      p P sn sd Jr +
    mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderConcreteCoefficientTablePiReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
    (mordellGFxMulBitBudget
      (mordellRemainderConcreteCoefficientTablePiReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
      mordellNatBitWidth Jr)

/-- The complete factorial-reduced Wrem is dominated by the pi-reduced
workspace, including the final weighted products and sum prefixes. -/
theorem mordellRemainderFullFactorialReducedWorkspaceBitBudget_le_piReduced
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullFactorialReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr ≤
    mordellRemainderFullPiReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr := by
  have hTable :=
    mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget_le_piReduced
      p P sn sd Jr
  have hMul :
      mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) ≤
        mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTablePiReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) :=
    mordellGFxMulRWorkspaceBitBudget_mono p hTable le_rfl
  have hTerm := mordellGFxMulBitBudget_mono
    (mordellRemainderConcreteCoefficientTableFactorialReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr)
    (mordellRemainderConcreteCoefficientTablePiReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr) hTable le_rfl
  unfold mordellRemainderFullFactorialReducedWorkspaceBitBudget
    mordellRemainderFullPiReducedWorkspaceBitBudget
  omega

/-- Original concrete Wrem is bounded by the envelope with dyadic,
factorial-prefix, and pure piFx-power maxima removed. -/
theorem mordellRemainderFullWorkspaceBitBudget_le_piReduced
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr ≤
    mordellRemainderFullPiReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr :=
  le_trans
    (mordellRemainderFullWorkspaceBitBudget_le_factorialReduced
      p P Q sn sd vn vd Jr)
    (mordellRemainderFullFactorialReducedWorkspaceBitBudget_le_piReduced
      p P Q sn sd vn vd Jr)

end ThreeTen
end DirichletDivisor
