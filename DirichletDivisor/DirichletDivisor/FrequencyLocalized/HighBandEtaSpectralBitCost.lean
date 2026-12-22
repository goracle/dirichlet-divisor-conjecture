module

import Mathlib.Tactic.Ring

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralBitCostOps

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- A schoolbook bit-cost contract for one fixed-point word operation:
all signed-integer operands and outputs have at most W*s bits, and the
constant number of multiplication/division/addition primitives inside one
word operation is absorbed in Cword. -/
def highBandEtaSpectralWordBitCost (Cword W S : ℕ) : ℕ :=
  Cword * (W * S) ^ 2

/-- Schoolbook bit complexity of the cached setup, conditional on the
integer-width contract. The numerical approximation theorems prove accuracy;
they do not by themselves prove this width contract. -/
theorem highBandEtaSpectralSetupBitCost_le_of_width
    (M L J pArg p0 k q S B Cword W : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralSetupWordOperations M L J pArg p0 k q *
        highBandEtaSpectralWordBitCost Cword W S ≤
      Cword * W ^ 2 * (251 * B + 2006 * B ^ 2) * S ^ 7 := by
  have hops :=
    highBandEtaSpectralSetupWordOperations_le
      M L J pArg p0 k q S B hS hB hM hL hJ hpArg hp0 hk hq
  unfold highBandEtaSpectralWordBitCost
  calc
    _ ≤ ((251 * B + 2006 * B ^ 2) * S ^ 5) *
        (Cword * (W * S) ^ 2) :=
      Nat.mul_le_mul_right _ hops
    _ = Cword * W ^ 2 * (251 * B + 2006 * B ^ 2) * S ^ 7 := by ring

/-- Schoolbook bit complexity for one new frequency after setup. -/
theorem highBandEtaSpectralQueryBitCost_le_of_width
    (J p0 k S B Cword W : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hJ : J ≤ B * S ^ 2)
    (hp0 : p0 ≤ 36 * S) (hk : k ≤ 28 * S) :
    highBandEtaSpectralQueryWordOperations J p0 k *
        highBandEtaSpectralWordBitCost Cword W S ≤
      182 * Cword * B * W ^ 2 * S ^ 5 := by
  have hops :=
    highBandEtaSpectralQueryWordOperations_le
      J p0 k S B hS hB hJ hp0 hk
  unfold highBandEtaSpectralWordBitCost
  calc
    _ ≤ (182 * B * S ^ 3) * (Cword * (W * S) ^ 2) :=
      Nat.mul_le_mul_right _ hops
    _ = 182 * Cword * B * W ^ 2 * S ^ 5 := by ring


/-- Schoolbook bit complexity of one shared cache setup followed by Q
frequency queries.  This keeps the query-count dependence explicit rather
than silently treating a whole batch as one query. -/
theorem highBandEtaSpectralMultiQueryBitCost_le_of_width
    (Q M L J pArg p0 k q S B Cword W : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralMultiQueryWordOperations
        Q M L J pArg p0 k q *
      highBandEtaSpectralWordBitCost Cword W S ≤
      Cword * W ^ 2 *
        ((251 * B + 2006 * B ^ 2) * S ^ 7 +
          182 * Q * B * S ^ 5) := by
  have hops :=
    highBandEtaSpectralMultiQueryWordOperations_le
      Q M L J pArg p0 k q S B hS hB
      hM hL hJ hpArg hp0 hk hq
  unfold highBandEtaSpectralWordBitCost
  calc
    _ ≤
        ((251 * B + 2006 * B ^ 2) * S ^ 5 +
          182 * Q * B * S ^ 3) *
          (Cword * (W * S) ^ 2) :=
      Nat.mul_le_mul_right _ hops
    _ = Cword * W ^ 2 *
        ((251 * B + 2006 * B ^ 2) * S ^ 7 +
          182 * Q * B * S ^ 5) := by ring

/-- If Q≤B*S^2, one shared setup plus the whole batch has the same
polylogarithmic order as setup alone, with the query contribution absorbed
into the quadratic B coefficient. -/
theorem highBandEtaSpectralMultiQueryBitCost_le_of_batch_bound
    (Q M L J pArg p0 k q S B Cword W : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2) (hQ : Q ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralMultiQueryWordOperations
        Q M L J pArg p0 k q *
      highBandEtaSpectralWordBitCost Cword W S ≤
      Cword * W ^ 2 * (251 * B + 2188 * B ^ 2) * S ^ 7 := by
  have hops :=
    highBandEtaSpectralMultiQueryWordOperations_le_of_batch_bound
      Q M L J pArg p0 k q S B hS hB
      hM hL hJ hQ hpArg hp0 hk hq
  unfold highBandEtaSpectralWordBitCost
  calc
    _ ≤
        ((251 * B + 2188 * B ^ 2) * S ^ 5) *
          (Cword * (W * S) ^ 2) :=
      Nat.mul_le_mul_right _ hops
    _ = Cword * W ^ 2 * (251 * B + 2188 * B ^ 2) * S ^ 7 := by ring


/-- One factorial-backed Taylor-coefficient construction is charged
separately from ordinary fixed-point word operations. Its intermediate
integers have quadratic precision width (5000*S^2 bits), rather than the
linear W*S width used by the cached evaluator operations. -/
def highBandEtaSpectralTaylorCoefficientBitCost
    (Cwide q S : ℕ) : ℕ :=
  Cwide * (5000 * S ^ 2) ^ 2

/-- The complete Taylor coefficient table has q+5 entries (indices
0,...,q+4). Since q≤66S, constructing the table once costs O(S^5)
schoolbook bit operations, even though its factorial-backed intermediates
are O(S^2) bits wide. This cost must be added once to cached setup; it must
not be hidden inside the linear-width word-cost contract. -/
theorem highBandEtaSpectralTaylorCoefficientTableBitCost_le
    (q S Cwide : ℕ) (hS : 1 ≤ S) (hq : q ≤ 66 * S) :
    (q + 5) * highBandEtaSpectralTaylorCoefficientBitCost Cwide q S ≤
      1775000000 * Cwide * S ^ 5 := by
  have hcount : q + 5 ≤ 71 * S := by omega
  calc
    _ ≤ (71 * S) * highBandEtaSpectralTaylorCoefficientBitCost
        Cwide q S :=
      Nat.mul_le_mul_right _ hcount
    _ = 1775000000 * Cwide * S ^ 5 := by
      simp [highBandEtaSpectralTaylorCoefficientBitCost]
      ring


/-- Cached setup with the exceptional Taylor table charged separately.
The first summand uses the ordinary linear-width W*S word contract; the
second uses the genuine quadratic-width factorial ledger. -/
theorem highBandEtaSpectralSetupPlusTaylorTableBitCost_le_of_width
    (M L J pArg p0 k q S B Cword W Cwide : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralSetupWordOperations M L J pArg p0 k q *
        highBandEtaSpectralWordBitCost Cword W S +
      (q + 5) * highBandEtaSpectralTaylorCoefficientBitCost Cwide q S ≤
      Cword * W ^ 2 * (251 * B + 2006 * B ^ 2) * S ^ 7 +
        1775000000 * Cwide * S ^ 5 := by
  have hregular :=
    highBandEtaSpectralSetupBitCost_le_of_width
      M L J pArg p0 k q S B Cword W
      hS hB hM hL hJ hpArg hp0 hk hq
  have hTaylor :=
    highBandEtaSpectralTaylorCoefficientTableBitCost_le
      q S Cwide hS hq
  exact Nat.add_le_add hregular hTaylor



/-- Full schoolbook bit-cost ledger for one cached setup, Q frequency
queries, and the separately charged factorial-backed Taylor table. The
exceptional table is constructed once and is not multiplied by Q. -/
theorem highBandEtaSpectralMultiQueryPlusTaylorTableBitCost_le_of_width
    (Q M L J pArg p0 k q S B Cword W Cwide : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralMultiQueryWordOperations
        Q M L J pArg p0 k q *
      highBandEtaSpectralWordBitCost Cword W S +
      (q + 5) * highBandEtaSpectralTaylorCoefficientBitCost
        Cwide q S ≤
      Cword * W ^ 2 *
        ((251 * B + 2006 * B ^ 2) * S ^ 7 +
          182 * Q * B * S ^ 5) +
        1775000000 * Cwide * S ^ 5 := by
  have hmulti :=
    highBandEtaSpectralMultiQueryBitCost_le_of_width
      Q M L J pArg p0 k q S B Cword W
      hS hB hM hL hJ hpArg hp0 hk hq
  have hTaylor :=
    highBandEtaSpectralTaylorCoefficientTableBitCost_le
      q S Cwide hS hq
  exact Nat.add_le_add hmulti hTaylor

/-- Bounded-batch specialization of the complete multi-query ledger,
including the one-time Taylor coefficient table. -/
theorem highBandEtaSpectralMultiQueryPlusTaylorTableBitCost_le_of_batch_bound
    (Q M L J pArg p0 k q S B Cword W Cwide : ℕ)
    (hS : 1 ≤ S) (hB : 1 ≤ B)
    (hM : M ≤ B * S ^ 2) (hL : L ≤ B * S ^ 2)
    (hJ : J ≤ B * S ^ 2) (hQ : Q ≤ B * S ^ 2)
    (hpArg : pArg ≤ 10 * S) (hp0 : p0 ≤ 36 * S)
    (hk : k ≤ 28 * S) (hq : q ≤ 66 * S) :
    highBandEtaSpectralMultiQueryWordOperations
        Q M L J pArg p0 k q *
      highBandEtaSpectralWordBitCost Cword W S +
      (q + 5) * highBandEtaSpectralTaylorCoefficientBitCost
        Cwide q S ≤
      Cword * W ^ 2 * (251 * B + 2188 * B ^ 2) * S ^ 7 +
        1775000000 * Cwide * S ^ 5 := by
  have hmulti :=
    highBandEtaSpectralMultiQueryBitCost_le_of_batch_bound
      Q M L J pArg p0 k q S B Cword W
      hS hB hM hL hJ hQ hpArg hp0 hk hq
  have hTaylor :=
    highBandEtaSpectralTaylorCoefficientTableBitCost_le
      q S Cwide hS hq
  exact Nat.add_le_add hmulti hTaylor



end ThreeTen
end DirichletDivisor
