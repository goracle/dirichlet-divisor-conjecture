module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerFactorSaveRun

@[expose] public section

/-!
# Factor-width fit for the restoring-division controller

The dividend preparation phase gives the cofactor one extra leading zero.
This file records the exact size inequality needed by the subsequent
alignment loop: a factor no larger than the cofactor has an encoding no
longer than the cofactor encoding, hence it fits in the prepared width.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open Computability
open HighBandBinaryQuotientPersistentLayout

/-- If the selected minimum factor is no larger than the current cofactor,
its canonical binary encoding fits inside the cofactor's prepared
zero-extended dividend width. -/
theorem highBand_minFac_factor_encoded_length_le_dividend_width
    (M : HighBandMinFacMachine) (n : ℕ)
    (hfactor : Nat.minFac n ≤ n) :
    (Computability.encodeNat (Nat.minFac n)).length ≤
      (false :: Computability.encodeNat n).length := by
  rw [highBand_minFac_machine_encode_length M (Nat.minFac n),
    highBand_minFac_machine_encode_length M n]
  simp only [List.length_cons]
  exact Nat.le_succ_of_le (Nat.size_le_size hfactor)

/-- The factor-save counter has no more markers than the dividend
preparation phase has width markers, provided the factor is at most the
cofactor. This is the arithmetic precondition that excludes alignment's
overflow/halt branch. -/
theorem highBand_minFac_factor_bit_count_le_dividend_width
    (M : HighBandMinFacMachine) (n : ℕ)
    (hfactor : Nat.minFac n ≤ n) :
    (Computability.encodeNat (Nat.minFac n)).length ≤
      (Computability.encodeNat n).length + 1 := by
  simpa [List.length_cons] using
    highBand_minFac_factor_encoded_length_le_dividend_width M n hfactor

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
