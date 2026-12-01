import DirichletDivisor.Sladkey.WeightedRun
import DirichletDivisor.Sladkey.SurvHexLoopModel

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-!
# Top-level weighted regions for the Hoying/A078567 algorithm

These are direct translations of `weighted_S1`, `weighted_S2`,
`weighted_S3`, `top_level_M_moments`, and `weighted_top_M` from
`cuberoot/weighted_sladkey.py`.

The formulas are kept in integer arithmetic where the Python expression can
have negative intermediate coefficients.  Later correctness lemmas identify
these closed forms with the corresponding finite weighted lattice sums.
-/

/-- The exact weighted contribution of the initial columns (1 ≤ x < xMin). -/
def weightedS1 (n xMin : ℕ) : ℤ :=
  ∑ x ∈ Finset.Icc 1 (xMin - 1),
    (let q := n / x
     (q : ℤ) * ((n : ℤ) + 1) -
       (x : ℤ) * (q : ℤ) * ((q : ℤ) + 1) / 2)

/--
The exact translated `weighted_S2` formula.  Its index interval is empty
when `xMax < xMin`; otherwise the quotient parameter decreases by one
across the interval, as in the Python closed form.
-/
def weightedS2 (n xMin xMax yMin : ℕ) : ℤ :=
  if xMax < xMin then 0 else
    let r : ℕ := xMax - xMin + 1
    let Q : ℕ := yMin + r - 1
    let s1 : ℕ := r * (r - 1) / 2
    let s2 : ℕ := r * (r - 1) * (2 * r - 1) / 6
    let s3 : ℕ := s1 * s1
    let rZ : ℤ := r
    let QZ : ℤ := Q
    let xZ : ℤ := xMin
    let sumQ : ℤ := rZ * QZ - s1
    let sumXQQ1 : ℤ :=
      xZ * (QZ * QZ + QZ) * rZ +
        (QZ * QZ + QZ - xZ * (2 * QZ + 1)) * s1 +
        (xZ - (2 * QZ + 1)) * s2 + s3
    ((n : ℤ) + 1) * sumQ - sumXQQ1 / 2

/-- The exact weighted residual region `weighted_S3`. -/
def weightedS3 (n xMin x2 a2 y2 : ℕ) : ℤ :=
  ∑ x ∈ Finset.Icc xMin (x2 - 1),
    (let q := n / x
     let lower := a2 * (x2 - x) + y2
     if q > lower then
       ((q - lower : ℕ) : ℤ) * ((n : ℤ) + 1) -
         (x : ℤ) *
           ((q : ℤ) * ((q : ℤ) + 1) -
             (lower : ℤ) * ((lower : ℤ) + 1)) / 2
     else 0)

/-- Six moments of the top-level polygon (M), via signed shifted triangles. -/
def weightedTopMMoments
    (xMin c2 a2 c4 c5 x5 : ℕ) : Moment6 :=
  let L0 := c4 - c2 - xMin
  let L1 := c4 - c2 - x5
  let L2 := c5 - c2 - x5
  let d := x5 - xMin
  (triMoments L0 0).sub (triMoments L1 d) |>.add (triMoments L2 d)

/--
The top-level weighted polygon contribution `weighted_top_M`.
The moment expansion is performed in `ℤ), matching Python's signed
intermediate arithmetic.
-/
def weightedTopM (n xMin c2 a2 c4 c5 x5 : ℕ) : ℤ :=
  let M := weightedTopMMoments xMin c2 a2 c4 c5 x5
  let r0 : ℤ := (xMin : ℤ) - 1
  let s0 : ℤ := (c2 : ℤ) - (a2 : ℤ) * r0
  (((n : ℤ) + 1 - r0 * s0) * M.m00) +
    ((a2 : ℤ) * r0 - s0) * M.m10 -
      r0 * M.m01 + (a2 : ℤ) * M.m20 - M.m11


/--
The bounded top-level Farey loop.  The five recursive arguments after
`fuel` are the current `(a₂,x₂,y₂,c₂)) state from Python.  The next
candidate is always `a₁=a₂+1).  A branch contributes the top polygon (M),
then the weighted SR recursion on its Farey node, then advances the state.
-/
def weightedTopLoop (n xMin C : ℕ) :
    ℕ → ℕ → ℕ → ℕ → ℕ → ℤ
  | 0, _a2, x2, _y2, _c2 =>
      weightedS3 n xMin x2 _a2 _y2
  | fuel + 1, a2, x2, y2, c2 =>
      let a1 := a2 + 1
      let xMax := Nat.sqrt n
      let x4 := Nat.sqrt (n / a1)
      if x4 ≤ xMin || x4 ≥ xMax then
        weightedS3 n xMin x2 a2 y2
      else
        let y4 := n / x4
        let c4 := a1 * x4 + y4
        let x5 := x4 + 1
        let y5 := n / x5
        let c5 := a1 * x5 + y5
        let w := a1 * x2 + y2 - c5
        let h := a2 * x5 + y5 - c2
        let F : Farey := ⟨a1, 1, a2, 1, by omega⟩
        let N : Node := ⟨w, h, c5, c2, F⟩
        weightedTopM n xMin c2 a2 c4 c5 x5 +
          weightedRun n C (Nat.sqrt n) N +
          weightedTopLoop n xMin C fuel a1 x4 y4 c4

/--
The complete weighted half-region algorithm, with the Python parameters
`C1` and `C2` exposed.  The top-level loop receives `n+1` fuel; its
candidate parameter increases from (a₂=1), and once (a₂≥n) the next
quotient is zero and the stop condition is forced.
-/
noncomputable def weightedHalfRegion (n C1 C2 : ℕ) : ℤ :=
  if n = 0 then 0 else
    let xMax := Nat.sqrt n
    let yMin := n / xMax
    let xMin := min (C1 * ceilCubeRoot (2 * n)) xMax
    weightedS1 n xMin + weightedS2 n xMin xMax yMin +
      weightedTopLoop n xMin C2 (n + 1) 1 xMax yMin (xMax + yMin)

/-- The diagonal-square weight removed when reflecting the half-region. -/
def weightedDiagonalSquare (n : ℕ) : ℤ :=
  let m := Nat.sqrt n
  let tri : ℤ := ((m * (m + 1) / 2 : ℕ) : ℤ)
  (m : ℤ) * (m : ℤ) * ((n : ℤ) + 1) - tri ^ 2

/--
The full weighted A078567 evaluator translated from Python's `evaluate`.
Its correctness theorem will identify this value with the defining
weighted lattice-point sum.
-/
noncomputable def weightedEvaluate (n C1 C2 : ℕ) : ℤ :=
  if n = 0 then 0
  else 2 * weightedHalfRegion n C1 C2 - weightedDiagonalSquare n

/-- Python's default parameter choice: `C1=1`, `C2=10`. -/
noncomputable def weightedEvaluateDefault (n : ℕ) : ℤ :=
  weightedEvaluate n 1 10

@[simp] theorem weightedEvaluate_zero (C1 C2 : ℕ) :
    weightedEvaluate 0 C1 C2 = 0 := by
  simp [weightedEvaluate]

end Sladkey
end DirichletDivisor
