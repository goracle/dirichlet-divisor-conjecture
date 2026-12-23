module

public import DirichletDivisor.FrequencyLocalized.CubicQueryCoeffRecurrence
public import DirichletDivisor.FrequencyLocalized.CubicTableFillBitCost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Word-operation and bit cost of one table query (WP C9, cost layer)

Same conventions as `CubicTableFillBitCost`: one word operation is a rounded `GFx.mulR`, an exact
word addition, or a table read; one costs `Cword (W S)^2` bit operations, with the integer-width
contract a hypothesis of the conversion.

One query with `D` Taylor terms consists of

* the weights `ω_{n,i} = (2πi/(n+1)) δ_i`, `i = 1,2,3`: one rounded division by `n+1` of the cached
  `2π i` word and three rounded products — 4 operations, plus 2 bookkeeping, per `n`
  (`coeffWeightOps = 6`);
* the recurrence row `n+1`, which has `3n+4` entries, each three rounded products and two
  additions (`coeffEntryOps = 5`);
* the sum `∑_{n<D} ∑_{r<3n+1} c_{n,r} T_r`: one rounded product and one addition per term
  (`queryTermOps = 2`), with at most `3D²` terms (`cubic_interp_term_count_le`) and `3D`
  table reads (`T_r`, `r < 3D`), each charged inside the term.

Total: at most `40 D²` word operations (`cubicQueryWordOps_le`), independent of `N`.
-/

namespace DirichletDivisor
namespace ThreeTen

def coeffWeightOps : ℕ := 6
def coeffEntryOps : ℕ := 5
def queryTermOps : ℕ := 2

/-- Word operations of computing recurrence row `n+1` from row `n`. -/
def coeffRowOps (n : ℕ) : ℕ := coeffWeightOps + coeffEntryOps * (3 * n + 4)

/-- Word operations of the whole coefficient table `c_{n,r}`, `n < D`. -/
def coeffTableOps (D : ℕ) : ℕ := ∑ n ∈ Finset.range D, coeffRowOps n

/-- Word operations of summing the query. -/
def querySumOps (D : ℕ) : ℕ := queryTermOps * ∑ n ∈ Finset.range D, (3 * n + 1)

/-- Word operations of one table query. -/
def cubicQueryWordOps (D : ℕ) : ℕ := coeffTableOps D + querySumOps D

theorem coeffRowOps_eq (n : ℕ) : coeffRowOps n = 26 + 15 * n := by
  unfold coeffRowOps coeffWeightOps coeffEntryOps
  ring

theorem coeffTableOps_le_aux (D : ℕ) : coeffTableOps D ≤ 26 * D + 8 * D ^ 2 := by
  unfold coeffTableOps
  induction D with
  | zero => simp
  | succ d ih =>
    rw [Finset.sum_range_succ, coeffRowOps_eq]
    nlinarith [ih]

theorem coeffTableOps_le (D : ℕ) (hD : 1 ≤ D) : coeffTableOps D ≤ 34 * D ^ 2 := by
  have h := coeffTableOps_le_aux D
  nlinarith [h, Nat.le_self_pow (two_ne_zero) D]

theorem querySumOps_le (D : ℕ) : querySumOps D ≤ 6 * D ^ 2 := by
  unfold querySumOps queryTermOps
  have := cubic_interp_term_count_le D
  omega

/-- **One query costs at most `40 D²` word operations.** -/
theorem cubicQueryWordOps_le (D : ℕ) (hD : 1 ≤ D) : cubicQueryWordOps D ≤ 40 * D ^ 2 := by
  unfold cubicQueryWordOps
  have h1 := coeffTableOps_le D hD
  have h2 := querySumOps_le D
  omega

/-- **Bit cost of one query**, conditional on the width contract. -/
theorem cubicQueryBitCost_le (D Cword W S : ℕ) (hD : 1 ≤ D) :
    (cubicQueryWordOps D : ℝ) * ((Cword : ℝ) * ((W : ℝ) * (S : ℝ)) ^ 2) ≤
      40 * (D : ℝ) ^ 2 * ((Cword : ℝ) * ((W : ℝ) * (S : ℝ)) ^ 2) := by
  refine mul_le_mul_of_nonneg_right ?_ (by positivity)
  exact_mod_cast cubicQueryWordOps_le D hD

end ThreeTen
end DirichletDivisor
