module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderMixedProductRangeReduction

@[expose] public section

set_option linter.style.whitespace false

/-!
# Reduce the complete Gaussian rational input product maxima

The literal Gaussian numerator and denominator are products of factors
whose widths have already been reduced: the numerator is the sign/pi
power times the numerator-ratio power, and the denominator is the
dyadic/denominator-ratio power times the factorial. This module bounds
those complete products and removes their two finite range maxima.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Width budget for the complete Gaussian numerator through Jr. -/
def mordellRemainderGInputNumeratorRangeWidthBudget
    (P sn Jr : ℕ) : ℕ :=
  mordellRemainderSignPiProductRangeWidthBudget P Jr +
    mordellRemainderIntRangeMax Jr (fun k => (sn : ℤ) ^ k)

/-- Width budget for the complete Gaussian denominator through Jr. -/
def mordellRemainderGInputDenominatorRangeWidthBudget
    (P sd Jr : ℕ) : ℕ :=
  mordellRemainderDyadicSdProductRangeWidthBudget P sd Jr +
    mordellRemainderFactorialRangeWidthBudget Jr

/-- Each Gaussian numerator word fits the product of the reduced
sign/pi factor and the retained numerator-ratio power envelope. -/
theorem mordellRemainderGInputNumeratorBitWidth_le
    (k P sn Jr : ℕ) (hk : k ≤ Jr) :
    mordellIntBitWidth (mordellGInputNumerator P sn k) ≤
      mordellRemainderGInputNumeratorRangeWidthBudget P sn Jr := by
  have hleft :=
    mordellRemainderSignPiProductBitWidth_le k Jr P hk
  have hleftFit :
      (((-1 : ℤ) ^ k) * (piFx P) ^ k).natAbs <
        2 ^ mordellRemainderSignPiProductRangeWidthBudget P Jr := by
    exact (mordellIntBitWidth_spec _).trans_le
      (Nat.pow_le_pow_right (by norm_num) hleft)
  have hrightMax :=
    mordellRemainderIntRangeMax_ge Jr k
      (fun i => (sn : ℤ) ^ i) hk
  have hrightFit :
      ((sn : ℤ) ^ k).natAbs <
        2 ^ mordellRemainderIntRangeMax Jr (fun i => (sn : ℤ) ^ i) := by
    exact (mordellIntBitWidth_spec _).trans_le
      (Nat.pow_le_pow_right (by norm_num) hrightMax)
  have hprod := mordellIntMul_fits
    ((-1 : ℤ) ^ k * (piFx P) ^ k) ((sn : ℤ) ^ k)
    (mordellRemainderSignPiProductRangeWidthBudget P Jr)
    (mordellRemainderIntRangeMax Jr (fun i => (sn : ℤ) ^ i))
    hleftFit hrightFit
  have hne :
      mordellIntMulBitBudget
          (mordellRemainderSignPiProductRangeWidthBudget P Jr)
          (mordellRemainderIntRangeMax Jr (fun i => (sn : ℤ) ^ i)) ≠ 0 := by
    unfold mordellIntMulBitBudget mordellRemainderSignPiProductRangeWidthBudget
    omega
  have hwidth := mordellNatBitWidth_le_of_lt_pow hne hprod
  unfold mordellGInputNumerator
    mordellRemainderGInputNumeratorRangeWidthBudget
  exact hwidth

/-- Each Gaussian denominator word fits the product of the reduced
dyadic/denominator factor and the explicit factorial-prefix envelope. -/
theorem mordellRemainderGInputDenominatorBitWidth_le
    (k P sd Jr : ℕ) (hk : k ≤ Jr) :
    mordellIntBitWidth (mordellGInputDenominator P sd k) ≤
      mordellRemainderGInputDenominatorRangeWidthBudget P sd Jr := by
  have hleft :=
    mordellRemainderDyadicSdProductBitWidth_le k Jr P sd hk
  have hleftFit :
      ((2 : ℤ) ^ (P * k) * (sd : ℤ) ^ k).natAbs <
        2 ^ mordellRemainderDyadicSdProductRangeWidthBudget P sd Jr := by
    exact (mordellIntBitWidth_spec _).trans_le
      (Nat.pow_le_pow_right (by norm_num) hleft)
  have hrightMax := mordellRemainderFactorialIntBitWidth_le k Jr hk
  have hrightFit :
      ((k.factorial : ℤ)).natAbs <
        2 ^ mordellRemainderFactorialRangeWidthBudget Jr := by
    exact (mordellIntBitWidth_spec _).trans_le
      (Nat.pow_le_pow_right (by norm_num) hrightMax)
  have hprod := mordellIntMul_fits
    ((2 : ℤ) ^ (P * k) * (sd : ℤ) ^ k)
    (k.factorial : ℤ)
    (mordellRemainderDyadicSdProductRangeWidthBudget P sd Jr)
    (mordellRemainderFactorialRangeWidthBudget Jr)
    hleftFit hrightFit
  have hne :
      mordellIntMulBitBudget
          (mordellRemainderDyadicSdProductRangeWidthBudget P sd Jr)
          (mordellRemainderFactorialRangeWidthBudget Jr) ≠ 0 := by
    unfold mordellIntMulBitBudget mordellRemainderDyadicSdProductRangeWidthBudget
    omega
  have hwidth := mordellNatBitWidth_le_of_lt_pow hne hprod
  unfold mordellGInputDenominator
    mordellRemainderGInputDenominatorRangeWidthBudget
  exact hwidth

/-- The finite maximum of the complete Gaussian numerator widths is
bounded by the factorized explicit budget. -/
theorem mordellRemainderIntRangeMax_gInputNumerator_le
    (P sn Jr : ℕ) :
    mordellRemainderIntRangeMax Jr (mordellGInputNumerator P sn) ≤
      mordellRemainderGInputNumeratorRangeWidthBudget P sn Jr := by
  apply mordellRemainderIntRangeMax_le_of_forall Jr _
  intro k hk
  exact mordellRemainderGInputNumeratorBitWidth_le k P sn Jr hk

/-- The finite maximum of the complete Gaussian denominator widths is
bounded by the factorized explicit budget. -/
theorem mordellRemainderIntRangeMax_gInputDenominator_le
    (P sd Jr : ℕ) :
    mordellRemainderIntRangeMax Jr (mordellGInputDenominator P sd) ≤
      mordellRemainderGInputDenominatorRangeWidthBudget P sd Jr := by
  apply mordellRemainderIntRangeMax_le_of_forall Jr _
  intro k hk
  exact mordellRemainderGInputDenominatorBitWidth_le k P sd Jr hk

end ThreeTen
end DirichletDivisor
