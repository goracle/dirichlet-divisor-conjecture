module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderGRdivWorkspaceReduction

@[expose] public section

set_option linter.style.whitespace false

/-!
# Eliminate the H-input rational-word range maxima

The even cosh input has numerator piFx(P)^j and denominator
2^(P*j) j!. Their widths are controlled by the pi-power,
dyadic-exponent, and factorial envelopes already established.
Scaling the numerator by 2^p and applying the exact rounded-division
workspace formula removes the remaining H-input finite maxima.
-/

namespace DirichletDivisor
namespace ThreeTen

def mordellRemainderHInputNumeratorRangeWidthBudget
    (P Jr : ℕ) : ℕ :=
  mordellRemainderPiPowerRangeWidthBudget P Jr

def mordellRemainderHInputDenominatorRangeWidthBudget
    (P Jr : ℕ) : ℕ :=
  P * Jr + 1 + mordellRemainderFactorialRangeWidthBudget Jr

def mordellRemainderHScaledNumeratorRangeWidthBudget
    (p P Jr : ℕ) : ℕ :=
  mordellIntMulBitBudget
    (mordellRemainderHInputNumeratorRangeWidthBudget P Jr) (p + 1)

def mordellRemainderHScaledRdivWorkspaceRangeWidthBudget
    (p P Jr : ℕ) : ℕ :=
  max
    (mordellRemainderHScaledNumeratorRangeWidthBudget p P Jr + 1)
    (mordellRemainderHInputDenominatorRangeWidthBudget P Jr) + 1

theorem mordellRemainderHInputNumeratorBitWidth_le
    (j P Jr : ℕ) (hj : j ≤ Jr) :
    mordellIntBitWidth (mordellHInputNumerator P j) ≤
      mordellRemainderHInputNumeratorRangeWidthBudget P Jr := by
  simpa [mordellHInputNumerator,
    mordellRemainderHInputNumeratorRangeWidthBudget] using
    mordellRemainderPiPowerIntBitWidth_le j Jr P hj

theorem mordellRemainderHInputDenominatorBitWidth_le
    (j P Jr : ℕ) (hj : j ≤ Jr) :
    mordellIntBitWidth (mordellHInputDenominator P j) ≤
      mordellRemainderHInputDenominatorRangeWidthBudget P Jr := by
  have htwo : ((2 : ℤ) ^ (P * j)).natAbs < 2 ^ (P * j + 1) := by
    rw [Int.natAbs_pow]
    have hpow : (2 : ℕ) ^ (P * j) < 2 ^ (P * j + 1) := by
      have hp : 0 < 2 ^ (P * j) := by positivity
      calc
        2 ^ (P * j) < 2 ^ (P * j) + 2 ^ (P * j) := by omega
        _ = 2 ^ (P * j + 1) := by rw [pow_succ]; ring
    exact_mod_cast hpow
  have hfactWidth := mordellRemainderFactorialIntBitWidth_le j Jr hj
  have hfact :
      ((j.factorial : ℤ)).natAbs <
        2 ^ mordellRemainderFactorialRangeWidthBudget Jr :=
    (mordellIntBitWidth_spec _).trans_le
      (Nat.pow_le_pow_right (by norm_num) hfactWidth)
  have hprod := mordellIntMul_fits
    ((2 : ℤ) ^ (P * j)) (j.factorial : ℤ)
    (P * j + 1) (mordellRemainderFactorialRangeWidthBudget Jr)
    htwo hfact
  have hle :
      mordellIntMulBitBudget (P * j + 1)
        (mordellRemainderFactorialRangeWidthBudget Jr) ≤
      mordellRemainderHInputDenominatorRangeWidthBudget P Jr := by
    have hPj : P * j ≤ P * Jr := Nat.mul_le_mul_left P hj
    unfold mordellIntMulBitBudget
      mordellRemainderHInputDenominatorRangeWidthBudget
    omega
  have hne :
      mordellRemainderHInputDenominatorRangeWidthBudget P Jr ≠ 0 := by
    unfold mordellRemainderHInputDenominatorRangeWidthBudget
    omega
  have hfit :
      (mordellHInputDenominator P j).natAbs <
        2 ^ mordellRemainderHInputDenominatorRangeWidthBudget P Jr := by
    unfold mordellHInputDenominator
    exact hprod.trans_le
      (Nat.pow_le_pow_right (by norm_num) hle)
  have hwidth := mordellNatBitWidth_le_of_lt_pow hne hfit
  unfold mordellRemainderHInputDenominatorRangeWidthBudget
  exact hwidth

theorem mordellRemainderHScaledNumeratorBitWidth_le
    (j p P Jr : ℕ) (hj : j ≤ Jr) :
    mordellIntBitWidth
      (mordellHInputNumerator P j * (2 : ℤ) ^ p) ≤
    mordellRemainderHScaledNumeratorRangeWidthBudget p P Jr := by
  have hnumWidth := mordellRemainderHInputNumeratorBitWidth_le j P Jr hj
  have hnumFit :
      (mordellHInputNumerator P j).natAbs <
        2 ^ mordellRemainderHInputNumeratorRangeWidthBudget P Jr :=
    (mordellIntBitWidth_spec _).trans_le
      (Nat.pow_le_pow_right (by norm_num) hnumWidth)
  have hscaleFit : ((2 : ℤ) ^ p).natAbs < 2 ^ (p + 1) := by
    rw [Int.natAbs_pow]
    norm_num
    have hp : 0 < 2 ^ p := by positivity
    rw [pow_succ]
    omega
  have hprod := mordellIntMul_fits
    (mordellHInputNumerator P j) ((2 : ℤ) ^ p)
    (mordellRemainderHInputNumeratorRangeWidthBudget P Jr)
    (p + 1) hnumFit hscaleFit
  have hle :
      mordellIntMulBitBudget
        (mordellRemainderHInputNumeratorRangeWidthBudget P Jr)
        (p + 1) ≤ mordellRemainderHScaledNumeratorRangeWidthBudget p P Jr := by
    unfold mordellIntMulBitBudget
      mordellRemainderHScaledNumeratorRangeWidthBudget
    rfl
  have hne :
      mordellRemainderHScaledNumeratorRangeWidthBudget p P Jr ≠ 0 := by
    unfold mordellRemainderHScaledNumeratorRangeWidthBudget
      mordellIntMulBitBudget
    omega
  have hfit :
      (mordellHInputNumerator P j * (2 : ℤ) ^ p).natAbs <
        2 ^ mordellRemainderHScaledNumeratorRangeWidthBudget p P Jr :=
    hprod.trans_le (Nat.pow_le_pow_right (by norm_num) hle)
  have hwidth := mordellNatBitWidth_le_of_lt_pow hne hfit
  unfold mordellRemainderHScaledNumeratorRangeWidthBudget
  exact hwidth

theorem mordellRemainderHScaledRdivWorkspaceBitBudget_le
    (j p P Jr : ℕ) (hj : j ≤ Jr) :
    mordellRdivGWorkspaceBitBudget
      (mordellIntBitWidth
        (mordellHInputNumerator P j * (2 : ℤ) ^ p))
      (mordellIntBitWidth (mordellHInputDenominator P j)) ≤
    mordellRemainderHScaledRdivWorkspaceRangeWidthBudget p P Jr := by
  have hA := mordellRemainderHScaledNumeratorBitWidth_le j p P Jr hj
  have hB := mordellRemainderHInputDenominatorBitWidth_le j P Jr hj
  unfold mordellRdivGWorkspaceBitBudget
    mordellRemainderHScaledRdivWorkspaceRangeWidthBudget
  omega

theorem mordellRemainderIntRangeMax_hInputNumerator_le
    (P Jr : ℕ) :
    mordellRemainderIntRangeMax Jr (mordellHInputNumerator P) ≤
      mordellRemainderHInputNumeratorRangeWidthBudget P Jr := by
  apply mordellRemainderIntRangeMax_le_of_forall Jr _
  intro j hj
  exact mordellRemainderHInputNumeratorBitWidth_le j P Jr hj

theorem mordellRemainderIntRangeMax_hInputDenominator_le
    (P Jr : ℕ) :
    mordellRemainderIntRangeMax Jr (mordellHInputDenominator P) ≤
      mordellRemainderHInputDenominatorRangeWidthBudget P Jr := by
  apply mordellRemainderIntRangeMax_le_of_forall Jr _
  intro j hj
  exact mordellRemainderHInputDenominatorBitWidth_le j P Jr hj

theorem mordellRemainderIntRangeMax_hScaledNumerator_le
    (p P Jr : ℕ) :
    mordellRemainderIntRangeMax Jr
      (fun j => mordellHInputNumerator P j * (2 : ℤ) ^ p) ≤
    mordellRemainderHScaledNumeratorRangeWidthBudget p P Jr := by
  apply mordellRemainderIntRangeMax_le_of_forall Jr _
  intro j hj
  exact mordellRemainderHScaledNumeratorBitWidth_le j p P Jr hj

theorem mordellRemainderNatRangeMax_hScaledRdiv_le
    (p P Jr : ℕ) :
    mordellRemainderNatRangeMax Jr (fun j =>
      mordellRdivGWorkspaceBitBudget
        (mordellIntBitWidth
          (mordellHInputNumerator P j * (2 : ℤ) ^ p))
        (mordellIntBitWidth (mordellHInputDenominator P j))) ≤
    mordellRemainderHScaledRdivWorkspaceRangeWidthBudget p P Jr := by
  apply mordellRemainderNatRangeMax_le_of_forall Jr _
  intro j hj
  exact mordellRemainderHScaledRdivWorkspaceBitBudget_le j p P Jr hj

def mordellHCoefInputRdivReducedWorkspaceBitBudget
    (p P Jr : ℕ) : ℕ :=
  mordellPiWorkspaceBitBudget P +
    mordellRemainderPiPowerRangeWidthBudget P Jr +
    (P * Jr + 1) +
    mordellRemainderFactorialRangeWidthBudget Jr +
    mordellRemainderHInputNumeratorRangeWidthBudget P Jr +
    mordellRemainderHInputDenominatorRangeWidthBudget P Jr +
    (p + 1) +
    mordellRemainderHScaledNumeratorRangeWidthBudget p P Jr +
    mordellRemainderHScaledRdivWorkspaceRangeWidthBudget p P Jr

theorem mordellHCoefInputPiReducedWorkspaceBitBudget_le_rdivReduced
    (p P Jr : ℕ) :
    mordellHCoefInputPiReducedWorkspaceBitBudget p P Jr ≤
      mordellHCoefInputRdivReducedWorkspaceBitBudget p P Jr := by
  have hnum := mordellRemainderIntRangeMax_hInputNumerator_le P Jr
  have hden := mordellRemainderIntRangeMax_hInputDenominator_le P Jr
  have hscaled := mordellRemainderIntRangeMax_hScaledNumerator_le p P Jr
  have hdiv := mordellRemainderNatRangeMax_hScaledRdiv_le p P Jr
  unfold mordellHCoefInputPiReducedWorkspaceBitBudget
    mordellHCoefInputRdivReducedWorkspaceBitBudget
  omega

def mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  max (mordellHCoefInputRdivReducedWorkspaceBitBudget p P Jr)
    (mordellGaussCoefInputRdivReducedWorkspaceBitBudget p P sn sd Jr)

theorem mordellRemainderCoefficientInputRdivReducedWorkspaceBitBudget_le_fullyReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderCoefficientInputRdivReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
      p P sn sd Jr := by
  unfold mordellRemainderCoefficientInputRdivReducedWorkspaceBitBudget
    mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
  exact max_le_max
    (mordellHCoefInputPiReducedWorkspaceBitBudget_le_rdivReduced
      p P Jr)
    le_rfl

def mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  mordellRemainderCoefficientTableFullWorkspaceBitBudget p
    (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
      p P sn sd Jr) Jr

theorem mordellRemainderConcreteCoefficientTableRdivReducedWorkspaceBitBudget_le_fullyReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderConcreteCoefficientTableRdivReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
      p P sn sd Jr := by
  have hInput :=
    mordellRemainderCoefficientInputRdivReducedWorkspaceBitBudget_le_fullyReduced
      p P sn sd Jr
  change mordellRemainderCoefficientTableFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputRdivReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputRdivReducedWorkspaceBitBudget
        p P sn sd Jr) Jr ≤
    mordellRemainderCoefficientTableFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputRdivFullyReducedWorkspaceBitBudget
        p P sn sd Jr) Jr
  exact mordellRemainderCoefficientTableFullWorkspaceBitBudget_mono_inputs
    p _ _ _ _ Jr hInput hInput

def mordellRemainderFullRdivFullyReducedWorkspaceBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
      p P sn sd Jr +
    mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
    (mordellGFxMulBitBudget
      (mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
      mordellNatBitWidth Jr)

theorem mordellRemainderFullRdivReducedWorkspaceBitBudget_le_fullyReduced
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullRdivReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr ≤
    mordellRemainderFullRdivFullyReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr := by
  have hTable :=
    mordellRemainderConcreteCoefficientTableRdivReducedWorkspaceBitBudget_le_fullyReduced
      p P sn sd Jr
  have hMul :
      mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTableRdivReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) ≤
        mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) :=
    mordellGFxMulRWorkspaceBitBudget_mono p hTable le_rfl
  have hTerm := mordellGFxMulBitBudget_mono
    (mordellRemainderConcreteCoefficientTableRdivReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr)
    (mordellRemainderConcreteCoefficientTableRdivFullyReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr) hTable le_rfl
  unfold mordellRemainderFullRdivReducedWorkspaceBitBudget
    mordellRemainderFullRdivFullyReducedWorkspaceBitBudget
  omega

theorem mordellRemainderFullWorkspaceBitBudget_le_rdivFullyReduced
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr ≤
    mordellRemainderFullRdivFullyReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr :=
  le_trans
    (mordellRemainderFullWorkspaceBitBudget_le_rdivReduced
      p P Q sn sd vn vd Jr)
    (mordellRemainderFullRdivReducedWorkspaceBitBudget_le_fullyReduced
      p P Q sn sd vn vd Jr)

end ThreeTen
end DirichletDivisor
