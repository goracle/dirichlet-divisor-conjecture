import DirichletDivisor.CostLedger
import DirichletDivisor.Paired.FourThreshold

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

/-!
# Conditional `4/15` bound for the correction sum

Everything unproved is a field of `FourFifteenData`:

* `split_exact` : at each of the four thresholds the low and high evaluators
  add up to the cumulative sum;
* `low_cost`    : the low side costs `N^(4/15)` up to logarithms;
* `high_cost`   : so does the high side (**the open problem**).

The model is abstract.  `lowVal` is not tied to the `m ≤ P` truncated Farey
tree, and the costs are not tied to a machine model.  Pinning `lowVal` to that
tree is a separate obligation.  The conclusion concerns only the compactly
supported correction sum, not the smoothed Riesz term, preprocessing,
approximation error or rounding.
-/

structure FourFifteenData where
  c : ℕ → ℕ → ℝ
  Pm : ℕ → ℕ → ℝ
  Pp : ℕ → ℕ → ℝ
  a : ℕ → ℕ
  m : ℕ → ℕ
  b : ℕ → ℕ
  a_le_m : ∀ n, a n ≤ m n
  m_le_b : ∀ n, m n ≤ b n
  zero_below : ∀ n k, k ≤ a n → c n k = 0
  eq_Pm : ∀ n k, a n < k → k ≤ m n → c n k = Pm n k
  eq_Pp : ∀ n k, m n < k → k ≤ b n → c n k = Pp n k
  lowVal : ℕ → Fin 4 → ℝ
  highVal : ℕ → Fin 4 → ℝ
  split_exact : ∀ n (i : Fin 4), lowVal n i + highVal n i =
    cumSum ((![Pm n, Pm n, Pp n, Pp n] : Fin 4 → ℕ → ℝ) i)
      ((![m n, a n, b n, m n] : Fin 4 → ℕ) i)
  lowCost : Fin 4 → ℝ → ℝ
  highCost : Fin 4 → ℝ → ℝ
  low_cost : ∀ i, CostBound (4 / 15) (lowCost i)
  high_cost : ∀ i, CostBound (4 / 15) (highCost i)

/-- The assembled output. -/
def FourFifteenData.output (D : FourFifteenData) (n : ℕ) : ℝ :=
  ((D.lowVal n 0 + D.highVal n 0) - (D.lowVal n 1 + D.highVal n 1)) +
    ((D.lowVal n 2 + D.highVal n 2) - (D.lowVal n 3 + D.highVal n 3))

/-- Total cost of the eight evaluations. -/
def FourFifteenData.totalCost (D : FourFifteenData) (N : ℝ) : ℝ :=
  ∑ i : Fin 4, (D.lowCost i N + D.highCost i N)

theorem FourFifteenData.output_eq (D : FourFifteenData) (n : ℕ) :
    D.output n = cumSum (D.c n) (D.b n) := by
  have h0 : D.lowVal n 0 + D.highVal n 0 = cumSum (D.Pm n) (D.m n) :=
    D.split_exact n 0
  have h1 : D.lowVal n 1 + D.highVal n 1 = cumSum (D.Pm n) (D.a n) :=
    D.split_exact n 1
  have h2 : D.lowVal n 2 + D.highVal n 2 = cumSum (D.Pp n) (D.b n) :=
    D.split_exact n 2
  have h3 : D.lowVal n 3 + D.highVal n 3 = cumSum (D.Pp n) (D.m n) :=
    D.split_exact n 3
  unfold FourFifteenData.output
  rw [h0, h1, h2, h3]
  exact (cumSum_eq_four_thresholds (D.c n) (D.Pm n) (D.Pp n) (D.a n) (D.m n)
    (D.b n) (D.a_le_m n) (D.m_le_b n) (D.zero_below n) (D.eq_Pm n)
    (D.eq_Pp n)).symm

theorem FourFifteenData.totalCost_le (D : FourFifteenData) (ε : ℝ) (hε : 0 < ε) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N →
      D.totalCost N ≤ C * N ^ ((4 / 15 : ℝ) + ε) := by
  have h : ∀ i : Fin 4, ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N →
      D.lowCost i N + D.highCost i N ≤ C * N ^ ((4 / 15 : ℝ) + ε) := by
    intro i
    obtain ⟨C1, hC1, h1⟩ := (D.low_cost i).eps le_rfl ε hε
    obtain ⟨C2, hC2, h2⟩ := (D.high_cost i).eps le_rfl ε hε
    refine ⟨C1 + C2, add_nonneg hC1 hC2, fun N hN => ?_⟩
    rw [add_mul]
    exact add_le_add (h1 N hN) (h2 N hN)
  choose C hC0 hC using h
  refine ⟨∑ i, C i, Finset.sum_nonneg (fun i _ => hC0 i), fun N hN => ?_⟩
  unfold FourFifteenData.totalCost
  rw [Finset.sum_mul]
  exact Finset.sum_le_sum (fun i _ => hC i N hN)

end Paired
end DirichletDivisor
