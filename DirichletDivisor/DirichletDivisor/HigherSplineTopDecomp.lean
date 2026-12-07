import DirichletDivisor.Paired.GenericTopDecomp
import DirichletDivisor.HigherSplineTruncSplit

set_option linter.style.whitespace false

namespace DirichletDivisor

open Sladkey Paired

/-! ## `hdecomp` for the spline weight

`Paired.genTop_hdecomp` is the generic-weight top-level decomposition
`cumSum f n = rootPiece + ∑_{roots} W_F(N)`; here it is specialised to
`F = splineWeight s h T`, which discharges the `hdecomp` hypothesis of
`spline_trunc_split_exact`.  The remaining input is the family of local truncation certificates
`hc` (constructed from root data in `Paired/TruncatedFromRoot.lean`). -/

/-- `hdecomp` for the spline weight, with the emitted-node list traversed once per mirror half. -/
theorem spline_hdecomp_of_loop (s h T n xMin : ℕ) (hn : 0 < n)
    (hxMinDef : xMin = min (ceilCubeRoot (2 * n)) (Nat.sqrt n)) (hxMin : 0 < xMin) :
    cumSum (fun k : ℕ => splineWeight s h T (k : ℤ)) n =
      (genHalfPiece (splineWeight s h T) n xMin + genHalfPiece (splineWeight s h T) n xMin -
          genSquare (splineWeight s h T) n) +
        (((genTopRoots (splineWeight s h T) n xMin).2 ++
            (genTopRoots (splineWeight s h T) n xMin).2).map
          (nodeWeightSum (splineWeight s h T) n)).sum :=
  genTop_hdecomp (splineWeight s h T) n xMin hn hxMinDef hxMin

/-- **The exact `m(F) ≤ P` / `m(F) > P` split for the spline weight, with `hdecomp` discharged.**
Only the local truncation certificates remain as inputs. -/
theorem spline_trunc_split_exact_of_loop (s h T n xMin C P fuel : ℕ) (hn : 0 < n)
    (hxMinDef : xMin = min (ceilCubeRoot (2 * n)) (Nat.sqrt n)) (hxMin : 0 < xMin)
    (hc : ∀ N ∈ (genTopRoots (splineWeight s h T) n xMin).2 ++
        (genTopRoots (splineWeight s h T) n xMin).2, TruncCert n C P fuel N) :
    cumSum (fun k : ℕ => splineWeight s h T (k : ℤ)) n =
      ((genHalfPiece (splineWeight s h T) n xMin + genHalfPiece (splineWeight s h T) n xMin -
            genSquare (splineWeight s h T) n) +
          (truncRoots (splineWeight s h T) n C P fuel
            ((genTopRoots (splineWeight s h T) n xMin).2 ++
              (genTopRoots (splineWeight s h T) n xMin).2)).1) +
        ((truncRoots (splineWeight s h T) n C P fuel
            ((genTopRoots (splineWeight s h T) n xMin).2 ++
              (genTopRoots (splineWeight s h T) n xMin).2)).2.map
          (nodeWeightSum (splineWeight s h T) n)).sum :=
  spline_trunc_split_exact s h T n n C P fuel
    ((genTopRoots (splineWeight s h T) n xMin).2 ++ (genTopRoots (splineWeight s h T) n xMin).2)
    (genHalfPiece (splineWeight s h T) n xMin + genHalfPiece (splineWeight s h T) n xMin -
      genSquare (splineWeight s h T) n)
    (spline_hdecomp_of_loop s h T n xMin hn hxMinDef hxMin) hc

end DirichletDivisor
