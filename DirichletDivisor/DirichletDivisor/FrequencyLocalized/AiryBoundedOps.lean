module

public import DirichletDivisor.FrequencyLocalized.AiryBounded

@[expose] public section

set_option linter.style.whitespace false

/-!
# Operation count for the bounded-`η4` perturbative evaluator

Cost model (arithmetic operations on dyadic complex words): one linear moment `linMomZ … k` costs
`20 (k + 1)` (the recursion has `k + 1` steps of at most 20 operations); each binomial term costs
20 more; each Taylor index `m` costs 10 more for the factorial/power factor.  The piece approximant
`airyPieceApprox` sums over `l ≤ j`, and the full evaluator over `P` pieces.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

def airyLinApproxOps (j n : ℕ) : ℕ :=
  ∑ m ∈ Finset.range n,
    ((∑ i ∈ Finset.range (m + 1), (20 * (j + 2 * m + i + 1) + 20)) + 10)

def airyPieceOps (j n : ℕ) : ℕ :=
  ∑ l ∈ Finset.range (j + 1), (airyLinApproxOps l n + 10)

def airyBoundedOps (j n P : ℕ) : ℕ := P * (airyPieceOps j n + 10)

theorem airyLinApproxOps_inner_le (j n m : ℕ) (hm : m < n) :
    ∑ i ∈ Finset.range (m + 1), (20 * (j + 2 * m + i + 1) + 20) ≤
      n * (20 * (j + 3 * n + 1)) := by
  calc ∑ i ∈ Finset.range (m + 1), (20 * (j + 2 * m + i + 1) + 20)
      ≤ ∑ i ∈ Finset.range (m + 1), 20 * (j + 3 * n + 1) :=
        Finset.sum_le_sum (fun i hi => by have := Finset.mem_range.mp hi; omega)
    _ = (m + 1) * (20 * (j + 3 * n + 1)) := by simp
    _ ≤ n * (20 * (j + 3 * n + 1)) := Nat.mul_le_mul_right _ (by omega)

theorem airyLinApproxOps_le (j n : ℕ) :
    airyLinApproxOps j n ≤ n * (n * (20 * (j + 3 * n + 1)) + 10) := by
  unfold airyLinApproxOps
  calc ∑ m ∈ Finset.range n,
        ((∑ i ∈ Finset.range (m + 1), (20 * (j + 2 * m + i + 1) + 20)) + 10)
      ≤ ∑ m ∈ Finset.range n, (n * (20 * (j + 3 * n + 1)) + 10) :=
        Finset.sum_le_sum (fun m hm =>
          Nat.add_le_add_right (airyLinApproxOps_inner_le j n m (Finset.mem_range.mp hm)) 10)
    _ = n * (n * (20 * (j + 3 * n + 1)) + 10) := by simp

theorem airyPieceOps_le (j n : ℕ) :
    airyPieceOps j n ≤ (j + 1) * (n * (n * (20 * (j + 3 * n + 1)) + 10) + 10) := by
  unfold airyPieceOps
  calc ∑ l ∈ Finset.range (j + 1), (airyLinApproxOps l n + 10)
      ≤ ∑ l ∈ Finset.range (j + 1), (n * (n * (20 * (j + 3 * n + 1)) + 10) + 10) :=
        Finset.sum_le_sum (fun l hl => by
          have hl' := Finset.mem_range.mp hl
          have h1 := airyLinApproxOps_le l n
          have h2 : n * (n * (20 * (l + 3 * n + 1)) + 10) ≤
              n * (n * (20 * (j + 3 * n + 1)) + 10) :=
            Nat.mul_le_mul_left _ (Nat.add_le_add_right
              (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ (by omega))) _)
          omega)
    _ = (j + 1) * (n * (n * (20 * (j + 3 * n + 1)) + 10) + 10) := by simp

theorem airyBoundedOps_le (j n P : ℕ) :
    airyBoundedOps j n P ≤
      P * ((j + 1) * (n * (n * (20 * (j + 3 * n + 1)) + 10) + 10) + 10) := by
  unfold airyBoundedOps
  exact Nat.mul_le_mul_left _ (Nat.add_le_add_right (airyPieceOps_le j n) 10)

theorem pieceCountW_le (W A B : ℝ) (hAB : A ≤ B) :
    (pieceCountW W A B : ℝ) ≤ (B - A) * max 1 (2 * Real.pi * W) + 2 := by
  unfold pieceCountW
  have h0 : 0 ≤ (B - A) * max 1 (2 * Real.pi * W) :=
    mul_nonneg (by linarith) (le_trans zero_le_one (le_max_left _ _))
  have := Nat.ceil_lt_add_one h0
  push_cast
  linarith

theorem pieceDeg_le (C ε : ℝ) :
    (pieceDeg C ε : ℝ) ≤ (Nat.log 2 ⌈4 * C / ε⌉₊ : ℝ) + 1 := by
  unfold pieceDeg
  push_cast
  exact le_refl _

end ThreeTen
end DirichletDivisor
