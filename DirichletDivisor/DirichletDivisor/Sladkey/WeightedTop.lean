import DirichletDivisor.Sladkey.WeightedRun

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

end Sladkey
end DirichletDivisor
