import DirichletDivisor.Paired.TruncatedAssembly
import DirichletDivisor.HigherSplineCell

set_option linter.style.whitespace false

namespace DirichletDivisor

open Sladkey Paired

/-! ## The exact `m(F) ≤ P` / `m(F) > P` split for the spline weight

`Paired.trunc_split_exact` holds for every product-only weight `F : ℤ → R`; here it is specialised
to `R = ℚ`, `F = splineWeight s h T` (the cutoff parameter is `n = T + s*h`, beyond which the
weight vanishes).  The two inputs that remain are exactly those of the generic theorem:
the root-level decomposition `hdecomp` (not yet formalized for generic weights) and the local
certificates `hc` (constructed from root data in `Paired/TruncatedFromRoot.lean`). -/

theorem spline_trunc_split_exact (s h T : ℕ) (r n C P fuel : ℕ) (roots : List Node)
    (rootPiece : ℚ)
    (hdecomp : cumSum (fun k : ℕ => splineWeight s h T (k : ℤ)) r =
      rootPiece + (roots.map (nodeWeightSum (splineWeight s h T) n)).sum)
    (hc : ∀ N ∈ roots, TruncCert n C P fuel N) :
    cumSum (fun k : ℕ => splineWeight s h T (k : ℤ)) r =
      (rootPiece + (truncRoots (splineWeight s h T) n C P fuel roots).1) +
        ((truncRoots (splineWeight s h T) n C P fuel roots).2.map
          (nodeWeightSum (splineWeight s h T) n)).sum :=
  trunc_split_exact (fun k : ℕ => splineWeight s h T (k : ℤ)) r (splineWeight s h T)
    n C P fuel roots rootPiece hdecomp hc

/-- Every cut node's spline region sum is a normalised combination of the `s+1` truncated-power
region sums `∑_{(u,v) ∈ region} (T + jh - H(u,v))_+^s`. -/
theorem nodeWeightSum_spline_decompose (s h T n : ℕ) (N : Node) :
    nodeWeightSum (splineWeight s h T) n N
      = (∑ j ∈ Finset.range (s + 1), higherSplineCoeff s j *
          ∑ p ∈ Node.weightedPointSet n N,
            (max ((T : ℚ) - ((N.H p.1 p.2 : ℤ) : ℚ) + (j : ℚ) * (h : ℚ)) 0) ^ s)
        / higherSplineNorm s h :=
  sum_splineWeight_decompose (Node.weightedPointSet n N) s h T (fun p => N.H p.1 p.2)

/-- Every cut node of the spline split has `P < m(F)`. -/
theorem spline_truncRoots_cut_mIdx (s h T : ℕ) (n C P fuel : ℕ) (roots : List Node) :
    ∀ M ∈ (truncRoots (splineWeight s h T) n C P fuel roots).2, P < mIdx M :=
  truncRoots_cut_mIdx (splineWeight s h T) n C P fuel roots

end DirichletDivisor
