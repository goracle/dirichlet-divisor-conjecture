module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderPiPowerRangeReduction

@[expose] public section

set_option linter.style.whitespace false

/-!
# Reduce mixed rational coefficient-product range maxima

The G coefficient input contains two products whose finite range maxima
can be bounded directly: (-1)^k*piFx(P)^k and
2^(P*k)*sd^k.  This module replaces those maxima by sums of the
corresponding exponent and base-word widths, then propagates the smaller
G input through the persistent coefficient table and full remainder
workspace.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Width budget for the sign-times-pi power product through Jr. -/
def mordellRemainderSignPiProductRangeWidthBudget (P Jr : ℕ) : ℕ :=
  Jr * mordellIntBitWidth (piFx P) + 2

/-- Width budget for the mixed dyadic/sd power product through Jr. -/
def mordellRemainderDyadicSdProductRangeWidthBudget
    (P sd Jr : ℕ) : ℕ :=
  Jr * (P + mordellIntBitWidth (sd : ℤ)) + 2

/-- The signed pi power product has the stated uniform width. -/
theorem mordellRemainderSignPiProductBitWidth_le
    (k Jr P : ℕ) (hk : k ≤ Jr) :
    mordellIntBitWidth (((-1 : ℤ) ^ k) * (piFx P) ^ k) ≤
      mordellRemainderSignPiProductRangeWidthBudget P Jr := by
  have hsign : ((-1 : ℤ) ^ k).natAbs < 2 ^ 1 := by
    rw [Int.natAbs_pow]
    norm_num
  have hpi := mordellRemainderPiPowerIntBitWidth_le k Jr P hk
  have hpiFit : ((piFx P) ^ k).natAbs <
      2 ^ mordellRemainderPiPowerRangeWidthBudget P Jr :=
    (mordellIntBitWidth_spec ((piFx P) ^ k)).trans_le
      (Nat.pow_le_pow_right (by norm_num) hpi)
  have hprod := mordellIntMul_fits
    ((-1 : ℤ) ^ k) ((piFx P) ^ k) 1
    (mordellRemainderPiPowerRangeWidthBudget P Jr)
    hsign hpiFit
  have hbud :
      mordellIntMulBitBudget 1 (mordellRemainderPiPowerRangeWidthBudget P Jr) =
        mordellRemainderSignPiProductRangeWidthBudget P Jr := by
    unfold mordellIntMulBitBudget mordellRemainderPiPowerRangeWidthBudget
      mordellRemainderSignPiProductRangeWidthBudget
    omega
  rw [hbud] at hprod
  have hne : mordellRemainderSignPiProductRangeWidthBudget P Jr ≠ 0 := by
    unfold mordellRemainderSignPiProductRangeWidthBudget
    omega
  have hgoal := mordellNatBitWidth_le_of_lt_pow hne hprod
  first
  | exact hgoal
  | (unfold mordellIntBitWidth; exact hgoal)

/-- The mixed 2^(P*k)*sd^k product has the stated uniform width. -/
theorem mordellRemainderDyadicSdProductBitWidth_le
    (k Jr P sd : ℕ) (hk : k ≤ Jr) :
    mordellIntBitWidth
      ((2 : ℤ) ^ (P * k) * (sd : ℤ) ^ k) ≤
      mordellRemainderDyadicSdProductRangeWidthBudget P sd Jr := by
  have htwo : ((2 : ℤ) ^ (P * k)).natAbs <
      2 ^ (P * k + 1) := by
    rw [Int.natAbs_pow]
    have hpow : (2 : ℕ) ^ (P * k) < 2 ^ (P * k + 1) := by
      have hp : 0 < 2 ^ (P * k) := by positivity
      calc
        2 ^ (P * k) < 2 ^ (P * k) + 2 ^ (P * k) := by omega
        _ = 2 ^ (P * k + 1) := by rw [pow_succ]; ring
    exact_mod_cast hpow
  have hsdBase : (sd : ℤ).natAbs < 2 ^ mordellIntBitWidth (sd : ℤ) :=
    mordellIntBitWidth_spec (sd : ℤ)
  have hsdPow : ((sd : ℤ) ^ k).natAbs <
      2 ^ (k * mordellIntBitWidth (sd : ℤ) + 1) := by
    rw [Int.natAbs_pow]
    have hpow : (sd : ℕ) ^ k ≤
        (2 ^ mordellIntBitWidth (sd : ℤ)) ^ k := by
      exact Nat.pow_le_pow_left (Nat.le_of_lt (by
        simpa [Int.natAbs_natCast] using hsdBase)) k
    have hpow' : (sd : ℕ) ^ k ≤
        2 ^ (k * mordellIntBitWidth (sd : ℤ)) := by
      calc
        (sd : ℕ) ^ k ≤ (2 ^ mordellIntBitWidth (sd : ℤ)) ^ k := hpow
        _ = 2 ^ (mordellIntBitWidth (sd : ℤ) * k) := by rw [← pow_mul]
        _ = 2 ^ (k * mordellIntBitWidth (sd : ℤ)) := by rw [Nat.mul_comm]
    calc
      (sd : ℕ) ^ k ≤ 2 ^ (k * mordellIntBitWidth (sd : ℤ)) := hpow'
      _ < 2 ^ (k * mordellIntBitWidth (sd : ℤ) + 1) := by
        have hp : 0 < 2 ^ (k * mordellIntBitWidth (sd : ℤ)) := by positivity
        rw [pow_succ]
        omega
  have hprod := mordellIntMul_fits
    ((2 : ℤ) ^ (P * k)) ((sd : ℤ) ^ k)
    (P * k + 1) (k * mordellIntBitWidth (sd : ℤ) + 1)
    htwo hsdPow
  -- `(Pk+1) + (k w + 1) ≤ Jr(P + w) + 2`, with every product written in one orientation so
  -- that `omega` sees the same atoms on both sides.
  have hPk : P * k ≤ Jr * P := by
    calc
      P * k = k * P := Nat.mul_comm P k
      _ ≤ Jr * P := Nat.mul_le_mul hk (le_refl P)
  have hkw : k * mordellIntBitWidth (sd : ℤ) ≤
      Jr * mordellIntBitWidth (sd : ℤ) :=
    Nat.mul_le_mul hk (le_refl _)
  have hexp : Jr * (P + mordellIntBitWidth (sd : ℤ)) =
      Jr * P + Jr * mordellIntBitWidth (sd : ℤ) := by ring
  have hle :
      mordellIntMulBitBudget (P * k + 1) (k * mordellIntBitWidth (sd : ℤ) + 1) ≤
        mordellRemainderDyadicSdProductRangeWidthBudget P sd Jr := by
    unfold mordellIntMulBitBudget mordellRemainderDyadicSdProductRangeWidthBudget
    omega
  have hne : mordellRemainderDyadicSdProductRangeWidthBudget P sd Jr ≠ 0 := by
    unfold mordellRemainderDyadicSdProductRangeWidthBudget
    omega
  have hfit : ((2 : ℤ) ^ (P * k) * (sd : ℤ) ^ k).natAbs <
      2 ^ mordellRemainderDyadicSdProductRangeWidthBudget P sd Jr :=
    hprod.trans_le (Nat.pow_le_pow_right (by norm_num) hle)
  have hgoal := mordellNatBitWidth_le_of_lt_pow hne hfit
  first
  | exact hgoal
  | (unfold mordellIntBitWidth; exact hgoal)

/-- Finite maximum of the sign/pi product widths. -/
theorem mordellRemainderIntRangeMax_signPiProduct_le
    (P Jr : ℕ) :
    mordellRemainderIntRangeMax Jr
      (fun k => (-1 : ℤ) ^ k * (piFx P) ^ k) ≤
      mordellRemainderSignPiProductRangeWidthBudget P Jr := by
  apply mordellRemainderIntRangeMax_le_of_forall Jr _
  intro k hk
  exact mordellRemainderSignPiProductBitWidth_le k Jr P hk

/-- Finite maximum of the mixed dyadic/sd product widths. -/
theorem mordellRemainderIntRangeMax_dyadicSdProduct_le
    (P sd Jr : ℕ) :
    mordellRemainderIntRangeMax Jr
      (fun k => (2 : ℤ) ^ (P * k) * (sd : ℤ) ^ k) ≤
      mordellRemainderDyadicSdProductRangeWidthBudget P sd Jr := by
  apply mordellRemainderIntRangeMax_le_of_forall Jr _
  intro k hk
  exact mordellRemainderDyadicSdProductBitWidth_le k Jr P sd hk

/-- G-input workspace with both mixed rational product maxima removed. -/
def mordellGaussCoefInputMixedReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  mordellPiWorkspaceBitBudget P +
    mordellRemainderIntRangeMax Jr (fun k => (-1 : ℤ) ^ k) +
    mordellRemainderPiPowerRangeWidthBudget P Jr +
    mordellRemainderIntRangeMax Jr (fun k => (sn : ℤ) ^ k) +
    (P * Jr + 1) +
    mordellRemainderIntRangeMax Jr (fun k => (sd : ℤ) ^ k) +
    mordellRemainderFactorialRangeWidthBudget Jr +
    mordellRemainderSignPiProductRangeWidthBudget P Jr +
    mordellRemainderIntRangeMax Jr (mordellGInputNumerator P sn) +
    mordellRemainderDyadicSdProductRangeWidthBudget P sd Jr +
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

/-- The mixed-reduced G input dominates the previous pi-reduced input. -/
theorem mordellGaussCoefInputPiReducedWorkspaceBitBudget_le_mixedReduced
    (p P sn sd Jr : ℕ) :
    mordellGaussCoefInputPiReducedWorkspaceBitBudget p P sn sd Jr ≤
      mordellGaussCoefInputMixedReducedWorkspaceBitBudget
        p P sn sd Jr := by
  have hsign := mordellRemainderIntRangeMax_signPiProduct_le P Jr
  have hmix := mordellRemainderIntRangeMax_dyadicSdProduct_le P sd Jr
  unfold mordellGaussCoefInputPiReducedWorkspaceBitBudget
    mordellGaussCoefInputMixedReducedWorkspaceBitBudget
  omega

/-- Common H/G coefficient-input width after both mixed product maxima
have been removed. -/
def mordellRemainderCoefficientInputMixedReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  max
    (mordellHCoefInputPiReducedWorkspaceBitBudget p P Jr)
    (mordellGaussCoefInputMixedReducedWorkspaceBitBudget
      p P sn sd Jr)

/-- The mixed-reduced common input dominates the previous pi-reduced
common input. -/
theorem mordellRemainderCoefficientInputPiReducedWorkspaceBitBudget_le_mixedReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderCoefficientInputPiReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderCoefficientInputMixedReducedWorkspaceBitBudget
      p P sn sd Jr := by
  unfold mordellRemainderCoefficientInputPiReducedWorkspaceBitBudget
    mordellRemainderCoefficientInputMixedReducedWorkspaceBitBudget
  exact max_le_max le_rfl
    (mordellGaussCoefInputPiReducedWorkspaceBitBudget_le_mixedReduced
      p P sn sd Jr)

/-- Persistent coefficient-table workspace with mixed products reduced. -/
def mordellRemainderConcreteCoefficientTableMixedReducedWorkspaceBitBudget
    (p P sn sd Jr : ℕ) : ℕ :=
  mordellRemainderCoefficientTableFullWorkspaceBitBudget p
    (mordellRemainderCoefficientInputMixedReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderCoefficientInputMixedReducedWorkspaceBitBudget
      p P sn sd Jr) Jr

/-- Propagate the common input reduction through the persistent table. -/
theorem mordellRemainderConcreteCoefficientTablePiReducedWorkspaceBitBudget_le_mixedReduced
    (p P sn sd Jr : ℕ) :
    mordellRemainderConcreteCoefficientTablePiReducedWorkspaceBitBudget
      p P sn sd Jr ≤
    mordellRemainderConcreteCoefficientTableMixedReducedWorkspaceBitBudget
      p P sn sd Jr := by
  have hInput :=
    mordellRemainderCoefficientInputPiReducedWorkspaceBitBudget_le_mixedReduced
      p P sn sd Jr
  change mordellRemainderCoefficientTableFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputPiReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputPiReducedWorkspaceBitBudget
        p P sn sd Jr) Jr ≤
    mordellRemainderCoefficientTableFullWorkspaceBitBudget p
      (mordellRemainderCoefficientInputMixedReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderCoefficientInputMixedReducedWorkspaceBitBudget
        p P sn sd Jr) Jr
  exact mordellRemainderCoefficientTableFullWorkspaceBitBudget_mono_inputs
    p _ _ _ _ Jr hInput hInput

/-- Complete Wrem after the mixed coefficient-product maxima have been
replaced by explicit exponent/base-width budgets. -/
def mordellRemainderFullMixedReducedWorkspaceBitBudget
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) : ℕ :=
  mordellRemainderConcreteCoefficientTableMixedReducedWorkspaceBitBudget
      p P sn sd Jr +
    mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr +
    mordellGFxMulRWorkspaceBitBudget p
      (mordellRemainderConcreteCoefficientTableMixedReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
    (mordellGFxMulBitBudget
      (mordellRemainderConcreteCoefficientTableMixedReducedWorkspaceBitBudget
        p P sn sd Jr)
      (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
        p P Q vn vd Jr) +
      mordellNatBitWidth Jr)

/-- The full pi-reduced Wrem is bounded by the mixed-reduced workspace. -/
theorem mordellRemainderFullPiReducedWorkspaceBitBudget_le_mixedReduced
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullPiReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr ≤
    mordellRemainderFullMixedReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr := by
  have hTable :=
    mordellRemainderConcreteCoefficientTablePiReducedWorkspaceBitBudget_le_mixedReduced
      p P sn sd Jr
  have hMul :
      mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTablePiReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) ≤
        mordellGFxMulRWorkspaceBitBudget p
          (mordellRemainderConcreteCoefficientTableMixedReducedWorkspaceBitBudget
            p P sn sd Jr)
          (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
            p P Q vn vd Jr) :=
    mordellGFxMulRWorkspaceBitBudget_mono p hTable le_rfl
  have hTerm := mordellGFxMulBitBudget_mono
    (mordellRemainderConcreteCoefficientTablePiReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr)
    (mordellRemainderConcreteCoefficientTableMixedReducedWorkspaceBitBudget
      p P sn sd Jr)
    (mordellRemainderWeightStreamFactorialReducedWorkspaceBitBudget
      p P Q vn vd Jr) hTable le_rfl
  unfold mordellRemainderFullPiReducedWorkspaceBitBudget
    mordellRemainderFullMixedReducedWorkspaceBitBudget
  omega

/-- Original source-derived Wrem is bounded by the envelope with dyadic,
factorial, pure piFx-power, and mixed rational-product maxima removed. -/
theorem mordellRemainderFullWorkspaceBitBudget_le_mixedReduced
    (p P Q : ℕ) (sn sd : ℕ) (vn : ℤ) (vd Jr : ℕ) :
    mordellRemainderFullWorkspaceBitBudget p P Q sn sd vn vd Jr ≤
    mordellRemainderFullMixedReducedWorkspaceBitBudget
      p P Q sn sd vn vd Jr :=
  le_trans
    (mordellRemainderFullWorkspaceBitBudget_le_piReduced
      p P Q sn sd vn vd Jr)
    (mordellRemainderFullPiReducedWorkspaceBitBudget_le_mixedReduced
      p P Q sn sd vn vd Jr)

end ThreeTen
end DirichletDivisor
