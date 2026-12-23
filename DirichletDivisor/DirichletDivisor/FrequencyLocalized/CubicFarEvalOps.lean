module

public import DirichletDivisor.FrequencyLocalized.CubicNearExplicit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Operation count of the far and near evaluators (Hiary Lemma 5.3, cost layer; WP C7)

The evaluators `poleEval`, `farEval`, `nearEval` are exact finite sums over the moment evaluator
`lowMomentEval e (r D) K s m q₁ q₂`.  Its machine cost is owned by the low-mode evaluator, so this
file is a *conditional ledger*: `c` is the (word- or bit-) cost of one call of the moment
evaluator, a parameter, and everything else is counted explicitly.

Per pole sum of order `r` with truncation `D`:

* the coefficients of `polePoly^r` by repeated multiplication of a degree-`≤ rD` polynomial by a
  degree-`D` one: at most `r` multiplications, each `(D+1)(rD+1)` coefficient products and
  additions (`polyPowOps = 2 r (D+1)(rD+1)`);
* the sum `∑_{m ≤ rD} coeff_m · lowMomentEval …`: `rD+1` terms, each one moment call, one product
  and one addition (`(rD+1)(c+2)`).

The far evaluator has `L = l+1` pole orders `r = L-i`, two endpoints each, and 8 combining
operations per `i`; a near piece (Taylor degree `1`) is one zero-frequency far-type evaluation
plus 10 operations; the partition has `N` pieces.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Operations to form the coefficients of `polePoly^r`. -/
def polyPowOps (r D : ℕ) : ℕ := r * ((D + 1) * (r * D + 1)) * 2

/-- Operations of one pole-sum evaluation, given the cost `c` of one moment-evaluator call. -/
def poleSumOps (r D c : ℕ) : ℕ := polyPowOps r D + (r * D + 1) * (c + 2)

/-- Operations of the far evaluator with `L = l+1` pole orders. -/
def farEvalOps (L D c : ℕ) : ℕ :=
  ∑ i ∈ range L, (2 * poleSumOps (L - i) D c + 8)

/-- Operations of the near partition with `N` pieces. -/
def nearPartitionOps (N L D c : ℕ) : ℕ := N * (farEvalOps L D c + 10)

theorem poleSumOps_mono (r L D c : ℕ) (h : r ≤ L) : poleSumOps r D c ≤ poleSumOps L D c := by
  unfold poleSumOps polyPowOps
  gcongr

theorem farEvalOps_le (L D c : ℕ) :
    farEvalOps L D c ≤ L * (2 * poleSumOps L D c + 8) := by
  unfold farEvalOps
  calc ∑ i ∈ range L, (2 * poleSumOps (L - i) D c + 8)
      ≤ ∑ _i ∈ range L, (2 * poleSumOps L D c + 8) := by
        refine Finset.sum_le_sum fun i _ => ?_
        have := poleSumOps_mono (L - i) L D c (Nat.sub_le L i)
        omega
    _ = L * (2 * poleSumOps L D c + 8) := by
        rw [Finset.sum_const, Finset.card_range, smul_eq_mul]

theorem nearPartitionOps_le (N L D c : ℕ) :
    nearPartitionOps N L D c ≤ N * (L * (2 * poleSumOps L D c + 8) + 10) := by
  unfold nearPartitionOps
  exact Nat.mul_le_mul_left _ (Nat.add_le_add_right (farEvalOps_le L D c) 10)

/-- Closed form of one pole-sum count at the largest order `L`. -/
theorem poleSumOps_eq (L D c : ℕ) :
    poleSumOps L D c = L * ((D + 1) * (L * D + 1)) * 2 + (L * D + 1) * (c + 2) := rfl

/-- **Total near-partition cost**, polynomial in `N, L, D` and linear in the moment-call cost. -/
theorem nearPartitionOps_poly (N L D c : ℕ) :
    nearPartitionOps N L D c ≤
      N * (L * (2 * (L * ((D + 1) * (L * D + 1)) * 2 + (L * D + 1) * (c + 2)) + 8) + 10) := by
  have := nearPartitionOps_le N L D c
  rwa [poleSumOps_eq] at this

end ThreeTen
end DirichletDivisor
