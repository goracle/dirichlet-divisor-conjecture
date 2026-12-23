module

public import DirichletDivisor.FrequencyLocalized.CubicFarEvalOps
public import DirichletDivisor.FrequencyLocalized.CubicNearExplicitT

@[expose] public section

set_option linter.style.whitespace false

open Finset

namespace DirichletDivisor.ThreeTen

/-- Operation ledger of the degree-`T` near partition: `N` pieces, each piece sums `T`
Taylor terms, each term being one far evaluation of order at most `L` (here
`L = l + T`) plus ten bookkeeping operations; `c` is the cost of one moment call. -/
def nearPartitionTOps (N T L D c : ℕ) : ℕ := N * T * (farEvalOps L D c + 10)

/-- Single polynomial envelope for the degree-`T` near-partition ledger. -/
def nearCostEnvelope (B : ℕ) : ℕ :=
  B * B * (B * (2 * (B * ((B + 1) * (B * B + 1)) * 2 + (B * B + 1) * (B + 2)) + 8) + 10)

/-- If every size parameter is at most `B`, the near-partition ledger is at most the
explicit polynomial `nearCostEnvelope B`. -/
theorem nearPartitionTOps_le_envelope (N T L D c B : ℕ) (hN : N ≤ B) (hT : T ≤ B)
    (hL : L ≤ B) (hD : D ≤ B) (hc : c ≤ B) :
    nearPartitionTOps N T L D c ≤ nearCostEnvelope B := by
  have h1 := farEvalOps_le L D c
  rw [poleSumOps_eq] at h1
  have h2 : farEvalOps L D c + 10 ≤
      B * (2 * (B * ((B + 1) * (B * B + 1)) * 2 + (B * B + 1) * (B + 2)) + 8) + 10 := by
    have h3 : L * (2 * (L * ((D + 1) * (L * D + 1)) * 2 + (L * D + 1) * (c + 2)) + 8) + 10 ≤
        B * (2 * (B * ((B + 1) * (B * B + 1)) * 2 + (B * B + 1) * (B + 2)) + 8) + 10 := by
      gcongr
    omega
  unfold nearPartitionTOps nearCostEnvelope
  exact Nat.mul_le_mul (Nat.mul_le_mul hN hT) h2

end DirichletDivisor.ThreeTen
