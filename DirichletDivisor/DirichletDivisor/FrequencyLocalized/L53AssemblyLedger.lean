module

public import DirichletDivisor.FrequencyLocalized.L53BPolylog
public import DirichletDivisor.FrequencyLocalized.CubicLedgerPolylog
public import DirichletDivisor.FrequencyLocalized.AiryLedgerPolylog

@[expose] public section

set_option linter.style.whitespace false

/-!
# Table op totals of the Phase 1 assembly

Every entry of every table costs at most `E(S) = (7S+9) · nearCostEnvelope(10^5 (S+1)^3)`
(`isL53Table_ops`).  Summed over `nT ≤ 3S+6` tables, two endpoint shifts and `S+1` orders, the total is at
most `c0 (S+1)^24`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem sumOps_le {ι : Type*} (ys : Finset ι) (ops : ι → ℕ → ℕ) (E S : ℕ)
    (h : ∀ y ∈ ys, ∀ l ≤ S, ops y l ≤ E) :
    ∑ y ∈ ys, ∑ l ∈ range (S + 1), ops y l ≤ ys.card * ((S + 1) * E) := by
  calc ∑ y ∈ ys, ∑ l ∈ range (S + 1), ops y l ≤ ∑ _y ∈ ys, (S + 1) * E := by
        refine Finset.sum_le_sum fun y hy => ?_
        calc ∑ l ∈ range (S + 1), ops y l ≤ ∑ _l ∈ range (S + 1), E :=
              Finset.sum_le_sum fun l hl => h y hy l (by simpa [Nat.lt_succ_iff] using hl)
          _ = (S + 1) * E := by simp
    _ = _ := by simp

/-- The per-entry bound used in the ledger. -/
def entryOps (S : ℕ) : ℕ := (7 * (S + 1) + 2) * nearCostEnvelope (100000 * (S + 1) ^ 3)

theorem entryOps_le (S : ℕ) : entryOps S ≤ 9 * (S + 1) * (26 * (200000 * (S + 1) ^ 3) ^ 7) := by
  unfold entryOps
  have hu : 1 ≤ S + 1 := by omega
  have h1 : 7 * (S + 1) + 2 ≤ 9 * (S + 1) := by omega
  have h2 := nearCostEnvelope_le_pow (100000 * (S + 1) ^ 3)
  have h3 : 100000 * (S + 1) ^ 3 + 1 ≤ 200000 * (S + 1) ^ 3 := by
    have : 1 ≤ (S + 1) ^ 3 := Nat.one_le_pow _ _ hu
    omega
  calc (7 * (S + 1) + 2) * nearCostEnvelope (100000 * (S + 1) ^ 3)
      ≤ (9 * (S + 1)) * (26 * (100000 * (S + 1) ^ 3 + 1) ^ 7) := Nat.mul_le_mul h1 h2
    _ ≤ _ := Nat.mul_le_mul le_rfl (Nat.mul_le_mul le_rfl (Nat.pow_le_pow_left h3 7))

/-- **Total table ops** of an assembly with at most `3S+6` tables, two shifts each and orders `≤ S`. -/
theorem assembly_table_ops_le (S nT : ℕ) (hnT : nT ≤ 3 * S + 6) :
    nT * (2 * ((S + 1) * entryOps S)) ≤ 2808 * 200000 ^ 7 * (S + 1) ^ 24 := by
  have hE := entryOps_le S
  have hu : 1 ≤ S + 1 := by omega
  have h1 : nT ≤ 6 * (S + 1) := by omega
  calc nT * (2 * ((S + 1) * entryOps S))
      ≤ (6 * (S + 1)) * (2 * ((S + 1) * (9 * (S + 1) * (26 * (200000 * (S + 1) ^ 3) ^ 7)))) :=
        Nat.mul_le_mul h1 (Nat.mul_le_mul le_rfl (Nat.mul_le_mul le_rfl hE))
    _ = 2808 * 200000 ^ 7 * (S + 1) ^ 24 := by ring

/-- **Polylog table ledger.** If the size scale `S N` is `≤ K1 (log N)^a`, the table op total is
`≤ c0 (K1+1)^24 (log N)^(24 a)`. -/
theorem assembly_table_ops_polylog (S nT : ℕ → ℕ) (K1 : ℝ) (a : ℕ) (hK1 : 0 ≤ K1)
    (hnT : ∀ N, nT N ≤ 3 * S N + 6)
    (hS : ∀ N : ℕ, 2 ^ 36 ≤ N → (((S N + 1 : ℕ)) : ℝ) ≤ K1 * (Real.log (N : ℝ)) ^ a) :
    ∀ N : ℕ, 2 ^ 36 ≤ N →
      ((nT N * (2 * ((S N + 1) * entryOps (S N))) : ℕ) : ℝ) ≤
        ((2808 * 200000 ^ 7 : ℕ) : ℝ) * K1 ^ 24 * (Real.log (N : ℝ)) ^ (a * 24) :=
  natCost_polylog (fun N => nT N * (2 * ((S N + 1) * entryOps (S N)))) (fun N => S N + 1)
    (2808 * 200000 ^ 7) 24 K1 a hK1 (fun N => assembly_table_ops_le (S N) (nT N) (hnT N)) hS

end ThreeTen
end DirichletDivisor
