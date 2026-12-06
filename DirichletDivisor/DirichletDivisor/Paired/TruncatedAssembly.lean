import DirichletDivisor.Paired.TruncatedRun
import DirichletDivisor.Paired.FourThreshold

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

open Sladkey

/-!
# Assembling `truncRun` over the roots

`truncRoots` runs `truncRun` on each root and concatenates the cut lists.  With
a certificate at every root, `truncRoots_exact` says the roots' region sums equal
the low value plus the region sums of the cut nodes, and `truncRoots_cut_mIdx`
says every cut node has `P < mIdx`.

`trunc_split_exact` then gives, for one threshold, the exact split
`cumSum f r = low + high` where

* `low  = rootPiece + (truncRoots ..).1` is the actual truncated-run output,
* `high = ∑ over the cut list of nodeWeightSum` is exactly the cut region.

The one input left is `hdecomp`: the generic-weight top-level decomposition
`cumSum f r = rootPiece + ∑ roots, nodeWeightSum`.  The repo proves the
analogue only for the specific weight `n + 1 - x*y`; a generic-weight version
is not yet formalized.
-/

variable {R : Type*} [AddCommGroup R]

/-- Run `truncRun` at every root. -/
def truncRoots (F : ℤ → R) (n C P fuel : ℕ) : List Node → R × List Node
  | [] => (0, [])
  | N :: rest =>
      ((truncRun F n C P fuel N).1 + (truncRoots F n C P fuel rest).1,
        (truncRun F n C P fuel N).2 ++ (truncRoots F n C P fuel rest).2)

theorem truncRoots_exact (F : ℤ → R) (n C P fuel : ℕ) :
    ∀ (roots : List Node),
      (∀ N ∈ roots, TruncCert n C P fuel N) →
      (roots.map (nodeWeightSum F n)).sum =
        (truncRoots F n C P fuel roots).1 +
          ((truncRoots F n C P fuel roots).2.map (nodeWeightSum F n)).sum := by
  intro roots
  induction roots with
  | nil =>
      intro _
      simp [truncRoots]
  | cons N rest ih =>
      intro hc
      have h1 := truncRun_exact F n C P fuel N
        (hc N (List.mem_cons.mpr (Or.inl rfl)))
      have h2 := ih (fun M hM => hc M (List.mem_cons.mpr (Or.inr hM)))
      simp only [truncRoots, List.map_cons, List.sum_cons, List.map_append,
        List.sum_append]
      rw [h1, h2]
      abel

theorem truncRoots_cut_mIdx (F : ℤ → R) (n C P fuel : ℕ) :
    ∀ (roots : List Node), ∀ M ∈ (truncRoots F n C P fuel roots).2,
      P < mIdx M := by
  intro roots
  induction roots with
  | nil =>
      intro M hM
      simp [truncRoots] at hM
  | cons N rest ih =>
      intro M hM
      simp only [truncRoots, List.mem_append] at hM
      rcases hM with h | h
      · exact truncRun_cut_mIdx F n C P fuel N M h
      · exact ih M h

/-- **Exact low/high split for one threshold.**  `low` is the truncated-run
output (plus the root-level piece), `high` is the sum over the cut list. -/
theorem trunc_split_exact (f : ℕ → R) (r : ℕ) (F : ℤ → R)
    (n C P fuel : ℕ) (roots : List Node) (rootPiece : R)
    (hdecomp : cumSum f r =
      rootPiece + (roots.map (nodeWeightSum F n)).sum)
    (hc : ∀ N ∈ roots, TruncCert n C P fuel N) :
    cumSum f r =
      (rootPiece + (truncRoots F n C P fuel roots).1) +
        ((truncRoots F n C P fuel roots).2.map (nodeWeightSum F n)).sum := by
  rw [hdecomp, truncRoots_exact F n C P fuel roots hc]
  abel

end Paired
end DirichletDivisor
