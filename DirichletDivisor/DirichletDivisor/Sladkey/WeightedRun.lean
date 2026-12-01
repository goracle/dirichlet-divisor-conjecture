import DirichletDivisor.Sladkey.WeightedAlgebra

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
The weighted contribution removed by the initial row and column strips.
The height-zero check after the first strip is intentional: the Python
implementation returns immediately there, before testing the first column.
-/
def weightedStripContribution (n : ℕ) (N : Node) : ℤ :=
  if N.w = 0 ∨ N.h = 0 then 0
  else
    let P1 := strip1 n N
    let row :=
      if N.H N.w 1 ≤ (n : ℤ) then weightedRowV1 n N else 0
    if P1.h = 0 then row
    else
      let col :=
        if P1.H 1 P1.h ≤ (n : ℤ) then weightedColU1 n P1 else 0
      row + col

/-- Recover the four positive split coordinates used in the branch polygon. -/
def weightedBranchPolygon (n : ℕ) (P : Node) : ℤ :=
  let u4i : ℤ := (P.u4Raw n : ℤ) - (P.c1 : ℤ)
  let u4 : ℕ := u4i.toNat
  let u5 : ℕ := u4 + 1
  let v4 : ℕ := (P.Vfloor n u4).toNat
  let v5 : ℕ := (P.Vfloor n u5).toNat
  weightedPolygonN n P (polygonNMoments u4 v4 u5 v5)

/--
The weighted recursive evaluation.  It follows exactly the same `step`
decision tree and recursive children as `run`, but replaces each unweighted
node cost by the corresponding weighted row, column, polygon, or fallback
sum from `weighted_sladkey.py`.
-/
def weightedRun (n C : ℕ) : ℕ → Node → ℤ
  | 0, _ => 0
  | fuel + 1, N =>
      let strip := weightedStripContribution n N
      match step n C N with
      | .leaf .empty _ => strip
      | .leaf .terminal _ =>
          let P := postStrip n N
          strip + if P.w ≤ C then weightedTerminalColumns n P
            else weightedTerminalRows n P
      | .leaf (.fallback _) _ =>
          strip + weightedFallback n (postStrip n N)
      | .branch _ L R =>
          let P := postStrip n N
          strip + weightedBranchPolygon n P +
            weightedRun n C fuel L + weightedRun n C fuel R

@[simp] theorem weightedRun_zero (n C : ℕ) (N : Node) :
    weightedRun n C 0 N = 0 := rfl

end Sladkey
end DirichletDivisor
