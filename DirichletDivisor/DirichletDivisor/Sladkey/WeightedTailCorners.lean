import DirichletDivisor.Sladkey.SurvHexLoopRootSpan
import DirichletDivisor.Sladkey.RootModel
import DirichletDivisor.Sladkey.Recursion

set_option linter.style.whitespace false

/-!
# WP2 groundwork: root corners in hyperbola coordinates

For a root node with Farey pair `rootS s = ((s+1)/1, s/1)` the hyperbola form is
`H(u,v) = y · x` with `y = T − S`, `x = (s+1)S − sT`, `T = u + c₁`, `S = v + c₂`.
At the concrete root-loop offsets the two pre-strip corners used by the
outside-edge conditions become plain products:

* top-left  `(1, h)`: `H = (X₅ + 1)(Y₅ − s)`,   `X₅ = ⌊√(n/(s+1))⌋ + 1`, `Y₅ = ⌊n/X₅⌋`;
* bottom-right `(w, 1)`: `H = (X₂ − 1)(Y₂ + s + 1)`, `X₂ = ⌊√(n/s)⌋`, `Y₂ = ⌊n/X₂⌋`.

A column strip moves a top-left corner by `(x,y) ↦ (x − s, y + 1)` and a row strip
moves a bottom-right corner by `(x,y) ↦ (x + s + 1, y − 1)`.
Numerically (n up to 3·10¹⁶) the "after one strip, always outside" inequality
`(X₅+2)(Y₅−2s) > n` is FALSE for about half of the emitted tail roots, so the
outside-corner proof must use the selected-axis hypothesis (`w ≤ 10` resp. `10 < w`);
it cannot be uniform. These lemmas reduce every such case to integer arithmetic
on `X₂, Y₂, X₅, Y₅, s`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- The hyperbola form of a root node in `(T,S)` coordinates. -/
theorem mkRoot_H_xy (s w h c1 c2 u v : ℕ) :
    (mkRoot s w h c1 c2).H u v =
      (((u : ℤ) + c1) - ((v : ℤ) + c2)) *
        (((s : ℤ) + 1) * ((v : ℤ) + c2) - (s : ℤ) * ((u : ℤ) + c1)) := by
  simp only [mkRoot, rootS, Node.H, Node.tt, Node.ss]
  push_cast
  ring

/-- Pre-strip top-left corner of an emitted root. -/
theorem rootLoop_topLeft_H
    (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)).H 1 (rootLoopH n s) =
      ((Nat.sqrt (n / (s + 1)) : ℤ) + 2) * ((rootLoopY5 n s : ℤ) - s) := by
  obtain ⟨_, hH⟩ := rootLoopSignedDimensions_of_emitted n s hn16 hs hsR
  rw [mkRoot_H_xy, hH]
  simp only [rootLoopC1, rootLoopC2]
  push_cast
  ring

/-- Pre-strip bottom-right corner of an emitted root. -/
theorem rootLoop_bottomRight_H
    (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)).H (rootLoopW n s) 1 =
      ((rootLoopX2 n s : ℤ) - 1) * ((rootLoopY2 n s : ℤ) + s + 1) := by
  obtain ⟨hW, _⟩ := rootLoopSignedDimensions_of_emitted n s hn16 hs hsR
  rw [mkRoot_H_xy, hW]
  simp only [rootLoopC1, rootLoopC2]
  push_cast
  ring

/--
The top-left corner after the column shift is the point with original
coordinates `(2, h)`.  This is the geometric form consumed by the T3
integer dispatcher.
-/
theorem rootLoop_topLeft_H_shifted
    (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)).H 2 (rootLoopH n s) =
      ((rootLoopY5 n s : ℤ) - 2 * (s : ℤ)) *
        ((Nat.sqrt (n / (s + 1)) : ℤ) + 3) := by
  obtain ⟨_, hH⟩ := rootLoopSignedDimensions_of_emitted n s hn16 hs hsR
  rw [mkRoot_H_xy, hH]
  simp only [rootLoopC1, rootLoopC2]
  push_cast
  ring

/--
The bottom-right corner after the row shift is the point with original
coordinates `(w, 2)`.  This is the geometric form consumed by the T1
integer dispatcher.
-/
theorem rootLoop_bottomRight_H_shifted
    (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)).H (rootLoopW n s) 2 =
      ((rootLoopY2 n s : ℤ) + 2 * ((s : ℤ) + 1)) *
        ((rootLoopX2 n s : ℤ) - 2) := by
  obtain ⟨hW, _⟩ := rootLoopSignedDimensions_of_emitted n s hn16 hs hsR
  rw [mkRoot_H_xy, hW]
  simp only [rootLoopC1, rootLoopC2]
  push_cast
  ring

/-- Column-strip shift: moving the top-left corner one column right. -/
theorem mkRoot_H_xy_colShift (s w h c1 c2 v : ℕ) :
    (mkRoot s w h c1 c2).H 2 v =
      ((((1 : ℕ) : ℤ) + c1) - ((v : ℤ) + c2) + 1) *
        ((((s : ℤ) + 1) * ((v : ℤ) + c2) - (s : ℤ) * (((1 : ℕ) : ℤ) + c1)) - s) := by
  rw [mkRoot_H_xy]
  push_cast
  ring

/-- Row-strip shift: moving the bottom-right corner one row up. -/
theorem mkRoot_H_xy_rowShift (s w h c1 c2 u : ℕ) :
    (mkRoot s w h c1 c2).H u 2 =
      ((((u : ℤ) + c1) - (((1 : ℕ) : ℤ) + c2)) - 1) *
        ((((s : ℤ) + 1) * (((1 : ℕ) : ℤ) + c2) - (s : ℤ) * ((u : ℤ) + c1)) + (s + 1)) := by
  rw [mkRoot_H_xy]
  push_cast
  ring

end Sladkey
end DirichletDivisor
