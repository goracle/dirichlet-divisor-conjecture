import DirichletDivisor.FrequencyLocalized.QuadPhaseAnyValue

/-!
# G1: stop level of the Phase 1 lead

The depth-`L` lead is a sum of `schedLens s0 n0 L ≤ n0 / 2^L` terms.  Stopping at
`L ≥ log₂ n0 - log₂ B` leaves at most `B` terms; the paper's stop `α_L > 1/Λ` is a (data-dependent)
earlier level.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem schedLens_le_of_pow (s0 : RecipState) (n0 B L : ℕ) (h : n0 < 2 ^ L * (B + 1)) :
    schedLens s0 n0 L ≤ B := by
  have h1 := schedLens_le s0 n0 L
  by_contra hB
  push_neg at hB
  have : 2 ^ L * (B + 1) ≤ 2 ^ L * schedLens s0 n0 L := Nat.mul_le_mul_left _ hB
  omega

end ThreeTen
end DirichletDivisor
