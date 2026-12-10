import DirichletDivisor.ThreeTen.Arch
import DirichletDivisor.Paired.WeightedRunCut

set_option linter.style.whitespace false

/-!
# The lens split from actual Sladkey runs (I1 made concrete)

In `Arch.lean`, `LensSplit` has free real fields `lowForestValue` and `cutSubtreeValue`
with `exact_split : midTerm = low + cut`.  As stated, any split satisfies it (e.g. low = 0),
so the low evaluator need not be the `m ≤ P` forest at all.

Here both values are *defined* from the weighted Sladkey recursion on a family of lens
roots:

* `lowForestValue = rootPiece + Σ_roots weightedRunLow P` — the pruned `m ≤ P` forest;
* `cutSubtreeValue = Σ_roots weightedCutRun P` — the uncut subtrees of the first nodes
  with `m(F) > P`.

`LensRoots.toSplit` proves `exact_split` from one remaining hypothesis:

* `decomposition` (**open, lens root decomposition of the divisor lattice sum**): the full uncut recursion over the roots,
  plus a directly computed root piece, equals `midTerm`.  This is the statement that the
  ordinary weighted Sladkey evaluation is correct on the lens `a, b > Y`; it should follow
  from a lens version of the top-level region decomposition together with
  `weightedRun_eq_regionSpec_of_certificate` at each root.

The low/high split itself is the unconditional `Sladkey.weightedRunLow_add_cutRun`, summed
over the roots.  No cost claim is made here: the low cost is still the `LowForestEvaluator`
field, and the cut part still goes through `BalancedTransfer` (I2).
-/

namespace DirichletDivisor
namespace ThreeTen

open Sladkey

/-- `Σ (f + g) = Σ f + Σ g` over a list of nodes. -/
theorem list_sum_map_add_node (l : List Node) (f g : Node → ℝ) :
    (l.map (fun x => f x + g x)).sum = (l.map f).sum + (l.map g).sum := by
  induction l with
  | nil => simp
  | cons a t ih =>
      simp only [List.map_cons, List.sum_cons, ih]
      ring

/-- A family of Sladkey roots covering the lens `a, b > Y`, with a cutoff `P`. -/
structure LensRoots (Lg : ThreeTenBaseLedger) where
  /-- Terminal threshold of the recursion. -/
  C : ℕ → ℕ
  /-- Smaller-Farey-product cutoff (`P ≈ N^{1-2y}`). -/
  P : ℕ → ℕ
  /-- Recursion fuel (large enough that no branch runs out). -/
  fuel : ℕ → ℕ
  /-- Lens roots. -/
  roots : ℕ → List Node
  /-- Directly computed part of the lens outside the roots (top-loop strips etc.). -/
  rootPiece : ℕ → ℤ
  /-- **Open (lens root decomposition, number theory):** splitting the lattice-point sum
  `Σ_{a,b > Y, ab ≤ n} (n + 1 - ab)` into Farey root regions, the full weighted Sladkey
  recursion over the roots computes the lens. -/
  decomposition : ∀ n : ℕ, Lg.N0 ≤ (n : ℝ) + 1 →
    midTerm ((n : ℝ) + 1) (Lg.Y n) =
      (rootPiece n : ℝ) +
        ((roots n).map (fun N => ((weightedRun n (C n) (fuel n) N : ℤ) : ℝ))).sum

namespace LensRoots

variable {Lg : ThreeTenBaseLedger} (R : LensRoots Lg)

/-- Output of the pruned `m ≤ P` forest (plus the root piece). -/
noncomputable def lowValue (n : ℕ) : ℝ :=
  (R.rootPiece n : ℝ) +
    ((R.roots n).map
      (fun N => ((weightedRunLow n (R.C n) (R.P n) (R.fuel n) N : ℤ) : ℝ))).sum

/-- Value of the uncut subtrees below the first cut nodes (`m(F) > P`). -/
noncomputable def cutValue (n : ℕ) : ℝ :=
  ((R.roots n).map
    (fun N => ((weightedCutRun n (R.C n) (R.P n) (R.fuel n) N : ℤ) : ℝ))).sum

/-- **(I1) from the recursion:** `midTerm = lowValue + cutValue`, given only `decomposition`. -/
theorem exact_split (n : ℕ) (hn : Lg.N0 ≤ (n : ℝ) + 1) :
    midTerm ((n : ℝ) + 1) (Lg.Y n) = R.lowValue n + R.cutValue n := by
  rw [R.decomposition n hn]
  have hf : (fun N => ((weightedRun n (R.C n) (R.fuel n) N : ℤ) : ℝ)) =
      (fun N => ((weightedRunLow n (R.C n) (R.P n) (R.fuel n) N : ℤ) : ℝ) +
        ((weightedCutRun n (R.C n) (R.P n) (R.fuel n) N : ℤ) : ℝ)) := by
    funext N
    have hsplit := weightedRunLow_add_cutRun n (R.C n) (R.P n) (R.fuel n) N
    rw [← hsplit, Int.cast_add]
  rw [hf, list_sum_map_add_node (R.roots n)
    (fun N => ((weightedRunLow n (R.C n) (R.P n) (R.fuel n) N : ℤ) : ℝ))
    (fun N => ((weightedCutRun n (R.C n) (R.P n) (R.fuel n) N : ℤ) : ℝ))]
  unfold lowValue cutValue
  ring

/-- The concrete lens split: both parts are actual recursion outputs. -/
noncomputable def toSplit : LensSplit Lg where
  cutoff := R.P
  lowForestValue := R.lowValue
  cutSubtreeValue := R.cutValue
  exact_split := R.exact_split

theorem toSplit_low (n : ℕ) : (R.toSplit).lowForestValue n = R.lowValue n := rfl

theorem toSplit_cut (n : ℕ) : (R.toSplit).cutSubtreeValue n = R.cutValue n := rfl

end LensRoots

end ThreeTen
end DirichletDivisor
