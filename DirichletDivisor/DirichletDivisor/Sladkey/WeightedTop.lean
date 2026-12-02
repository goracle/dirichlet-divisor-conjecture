import DirichletDivisor.Sladkey.WeightedRun
import DirichletDivisor.Sladkey.WeightedPowerSums
import DirichletDivisor.Sladkey.WeightedTriMoments
import DirichletDivisor.Sladkey.WeightedTerminalProofs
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


/-- Sum of a constant on the positive interval from 1 through q. -/
private theorem weightedTop_sum_Icc_one_const (q : ℕ) (z : ℤ) :
    (∑ _y ∈ Finset.Icc (1 : ℕ) q, z) = (q : ℤ) * z := by
  induction q with
  | zero =>
      simp
  | succ q ih =>
      rw [Finset.sum_Icc_succ_top (by omega), ih]
      simp
      ring

/-- Twice the first shifted power sum is q(q+1). -/
private theorem weightedTop_two_mul_p1_zero (q : ℕ) :
    2 * (weightedP1 q 0 : ℤ) = (q : ℤ) * ((q : ℤ) + 1) := by
  have hNat : 2 * weightedP1 q 0 = q * (q + 1) := by
    simpa [weightedP1] using two_mul_choose_succ_two q
  exact_mod_cast hNat

/--
The closed formula for one weighted column is exactly the sum of the
weights n+1-x*y over its quotient-height interval.
-/
private theorem weightedS1_column_eq_sum (n x q : ℕ) :
    (q : ℤ) * ((n : ℤ) + 1) -
        (x : ℤ) * (q : ℤ) * ((q : ℤ) + 1) / 2 =
      ∑ y ∈ Finset.Icc (1 : ℕ) q,
        (((n : ℤ) + 1) - (x : ℤ) * (y : ℤ)) := by
  have hP : 2 * (weightedP1 q 0 : ℤ) =
      (q : ℤ) * ((q : ℤ) + 1) :=
    weightedTop_two_mul_p1_zero q
  have hx :
      (x : ℤ) * (weightedP1 q 0 : ℤ) =
        (x : ℤ) * (q : ℤ) * ((q : ℤ) + 1) / 2 := by
    have hx' : 2 * ((x : ℤ) * (weightedP1 q 0 : ℤ)) =
        (x : ℤ) * (q : ℤ) * ((q : ℤ) + 1) := by
      calc
        2 * ((x : ℤ) * (weightedP1 q 0 : ℤ)) =
            (x : ℤ) * (2 * (weightedP1 q 0 : ℤ)) := by ring
        _ = (x : ℤ) * (q : ℤ) * ((q : ℤ) + 1) := by
          rw [hP]
          ring
    calc
      (x : ℤ) * (weightedP1 q 0 : ℤ) =
          (2 * ((x : ℤ) * (weightedP1 q 0 : ℤ))) / 2 := by
            symm
            exact Int.mul_ediv_cancel_left _ (by norm_num)
      _ = (x : ℤ) * (q : ℤ) * ((q : ℤ) + 1) / 2 := by rw [hx']
  have hconst := weightedTop_sum_Icc_one_const q ((n : ℤ) + 1)
  have hsum : (weightedP1 q 0 : ℤ) =
      ∑ y ∈ Finset.Icc (1 : ℕ) q, (y : ℤ) := by
    simpa using (weightedP1_int_eq_sum q 0)
  calc
    (q : ℤ) * ((n : ℤ) + 1) -
        (x : ℤ) * (q : ℤ) * ((q : ℤ) + 1) / 2 =
      ((∑ _y ∈ Finset.Icc (1 : ℕ) q, ((n : ℤ) + 1)) -
        (x : ℤ) * (∑ y ∈ Finset.Icc (1 : ℕ) q, (y : ℤ))) := by
          calc
            _ = (q : ℤ) * ((n : ℤ) + 1) -
                  (x : ℤ) * (weightedP1 q 0 : ℤ) := by rw [hx]
            _ = _ := by rw [← hconst, hsum]
    _ = ((∑ _y ∈ Finset.Icc (1 : ℕ) q, ((n : ℤ) + 1)) -
          (∑ y ∈ Finset.Icc (1 : ℕ) q, (x : ℤ) * (y : ℤ))) := by
          rw [← Finset.mul_sum]
    _ = ∑ y ∈ Finset.Icc (1 : ℕ) q,
          (((n : ℤ) + 1) - (x : ℤ) * (y : ℤ)) := by
          rw [Finset.sum_sub_distrib]

/--
The initial-column contribution S1 is exactly the weighted sum over all
positive pairs with x<xMin and y≤floor(n/x).
-/
theorem weightedS1_eq_nestedSum (n xMin : ℕ) :
    weightedS1 n xMin =
      ∑ x ∈ Finset.Icc (1 : ℕ) (xMin - 1),
        ∑ y ∈ Finset.Icc (1 : ℕ) (n / x),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  classical
  unfold weightedS1
  apply Finset.sum_congr rfl
  intro x hx
  dsimp
  change
    ((n / x : ℕ) : ℤ) * ((n : ℤ) + 1) -
        (x : ℤ) * ((n / x : ℕ) : ℤ) *
          (((n / x : ℕ) : ℤ) + 1) / 2 =
      ∑ y ∈ Finset.Icc (1 : ℕ) (n / x),
        (((n : ℤ) + 1) - (x : ℤ) * (y : ℤ))
  exact weightedS1_column_eq_sum n x (n / x)



/-- Twice the general shifted first power sum. -/
private theorem weightedTop_two_mul_p1 (q c : ℕ) :
    2 * (weightedP1 q c : ℤ) =
      2 * (q : ℤ) * (c : ℤ) + (q : ℤ) * ((q : ℤ) + 1) := by
  have hNat : 2 * weightedP1 q c = 2 * q * c + q * (q + 1) := by
    calc
      2 * weightedP1 q c =
          2 * (q * c) + 2 * (q + 1).choose 2 := by
            simp [weightedP1]
            ring
      _ = 2 * q * c + q * (q + 1) := by
            rw [two_mul_choose_succ_two]
            ring
  exact_mod_cast hNat



/-- Multiply the zero-shift first power sum by an arbitrary column index. -/
private theorem weightedTop_x_mul_p1_zero (x q : ℕ) :
    (x : ℤ) * (weightedP1 q 0 : ℤ) =
      (x : ℤ) * (q : ℤ) * ((q : ℤ) + 1) / 2 := by
  have htwo :
      2 * ((x : ℤ) * (weightedP1 q 0 : ℤ)) =
        (x : ℤ) * (q : ℤ) * ((q : ℤ) + 1) := by
    calc
      2 * ((x : ℤ) * (weightedP1 q 0 : ℤ)) =
          (x : ℤ) * (2 * (weightedP1 q 0 : ℤ)) := by ring
      _ = (x : ℤ) * (q : ℤ) * ((q : ℤ) + 1) := by
        rw [weightedTop_two_mul_p1_zero]
        ring
  calc
    (x : ℤ) * (weightedP1 q 0 : ℤ) =
        (2 * ((x : ℤ) * (weightedP1 q 0 : ℤ))) / 2 := by
          symm
          exact Int.mul_ediv_cancel_left _ (by norm_num)
    _ = (x : ℤ) * (q : ℤ) * ((q : ℤ) + 1) / 2 := by rw [htwo]

/-- The shifted first power sum on the interval from l+1 through q. -/
private theorem weightedTop_p1_interval_twice (l q : ℕ) (hl : l ≤ q) :
    2 * (weightedP1 (q - l) l : ℤ) =
      (q : ℤ) * ((q : ℤ) + 1) -
        (l : ℤ) * ((l : ℤ) + 1) := by
  have h := weightedTop_two_mul_p1 (q - l) l
  have hq : (q : ℤ) = (l : ℤ) + ((q - l : ℕ) : ℤ) := by omega
  nlinarith [h, hq]

/-- Division form of the shifted interval first-moment identity. -/
private theorem weightedTop_p1_interval_div (l q : ℕ) (hl : l ≤ q) :
    (weightedP1 (q - l) l : ℤ) =
      ((q : ℤ) * ((q : ℤ) + 1) -
        (l : ℤ) * ((l : ℤ) + 1)) / 2 := by
  calc
    (weightedP1 (q - l) l : ℤ) =
        (2 * (weightedP1 (q - l) l : ℤ)) / 2 := by
          symm
          exact Int.mul_ediv_cancel_left _ (by norm_num)
    _ = _ := by rw [weightedTop_p1_interval_twice l q hl]


/-- Shift an interval of naturals down to the standard interval 1 through m. -/
private theorem weightedTop_sum_Icc_shift
    (l m : ℕ) (f : ℕ → ℤ) :
    (∑ y ∈ Finset.Icc (l + 1) (l + m), f y) =
      ∑ j ∈ Finset.Icc (1 : ℕ) m, f (l + j) := by
  induction m with
  | zero =>
      simp
  | succ m ih =>
      change
        (∑ y ∈ Finset.Icc (l + 1) (l + m + 1), f y) =
          ∑ j ∈ Finset.Icc 1 (m + 1), f (l + j)
      rw [Finset.sum_Icc_succ_top (by omega : l + 1 ≤ l + m + 1)]
      rw [Finset.sum_Icc_succ_top (by omega : 1 ≤ m + 1)]
      rw [ih]
      simp [Nat.add_assoc]

/--
The weighted points of the left child are the parent points in the
upper-left diagonal strip: parent-local coordinates satisfy
u'=u and v=v'+v6-u.
-/
theorem weightedChild1_eq_parentStrip
    (n : ℕ) (N : Node) (u4 v6 : ℕ)
    (hv6h : v6 ≤ N.h) (hu4v6 : u4 ≤ v6) :
    (∑ u ∈ Finset.Icc (1 : ℕ) u4,
      ∑ v ∈ Finset.Icc (1 : ℕ) (N.h - v6),
        weightedPoint n (N.child1 u4 v6) u v) =
      ∑ u ∈ Finset.Icc (1 : ℕ) u4,
        ∑ v ∈ Finset.Icc (v6 - u + 1) (N.h - u),
          weightedPoint n N u v := by
  classical
  calc
    (∑ u ∈ Finset.Icc (1 : ℕ) u4,
      ∑ v ∈ Finset.Icc (1 : ℕ) (N.h - v6),
        weightedPoint n (N.child1 u4 v6) u v) =
      ∑ u ∈ Finset.Icc (1 : ℕ) u4,
        ∑ v ∈ Finset.Icc (1 : ℕ) (N.h - v6),
          weightedPoint n N u (v + v6 - u) := by
            apply Finset.sum_congr rfl
            intro u hu
            apply Finset.sum_congr rfl
            intro v hv
            exact Node.child1_weightedPoint n N u4 v6 u v
              (Finset.mem_Icc.mp hu).2 hu4v6
    _ = ∑ u ∈ Finset.Icc (1 : ℕ) u4,
          ∑ v ∈ Finset.Icc (v6 - u + 1) (v6 - u + (N.h - v6)),
            weightedPoint n N u v := by
          apply Finset.sum_congr rfl
          intro u hu
          have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
          have hu4 : u ≤ u4 := (Finset.mem_Icc.mp hu).2
          have huv : u ≤ v6 := hu4.trans hu4v6
          have hshift := (weightedTop_sum_Icc_shift
            (v6 - u) (N.h - v6) (fun v => weightedPoint n N u v)).symm
          calc
            (∑ v ∈ Finset.Icc (1 : ℕ) (N.h - v6),
              weightedPoint n N u (v + v6 - u)) =
                ∑ v ∈ Finset.Icc (1 : ℕ) (N.h - v6),
                  weightedPoint n N u ((v6 - u) + v) := by
                    apply Finset.sum_congr rfl
                    intro v hv
                    congr 1
                    omega
            _ = _ := hshift
    _ = ∑ u ∈ Finset.Icc (1 : ℕ) u4,
          ∑ v ∈ Finset.Icc (v6 - u + 1) (N.h - u),
            weightedPoint n N u v := by
          apply Finset.sum_congr rfl
          intro u hu
          have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
          have hu4 : u ≤ u4 := (Finset.mem_Icc.mp hu).2
          have huv : u ≤ v6 := hu4.trans hu4v6
          have hEnd : v6 - u + (N.h - v6) = N.h - u := by omega
          rw [hEnd]

/--
The weighted points of the right child are the parent points in the
lower-right diagonal strip: parent-local coordinates satisfy
u=u'+u7-v' and v=v'.
-/
theorem weightedChild2_eq_parentStrip
    (n : ℕ) (N : Node) (u7 v5 : ℕ)
    (hu7w : u7 ≤ N.w) (hv5u7 : v5 ≤ u7) :
    (∑ u ∈ Finset.Icc (1 : ℕ) (N.w - u7),
      ∑ v ∈ Finset.Icc (1 : ℕ) v5,
        weightedPoint n (N.child2 u7 v5) u v) =
      ∑ v ∈ Finset.Icc (1 : ℕ) v5,
        ∑ u ∈ Finset.Icc (u7 - v + 1) (N.w - v),
          weightedPoint n N u v := by
  classical
  calc
    (∑ u ∈ Finset.Icc (1 : ℕ) (N.w - u7),
      ∑ v ∈ Finset.Icc (1 : ℕ) v5,
        weightedPoint n (N.child2 u7 v5) u v) =
      ∑ u ∈ Finset.Icc (1 : ℕ) (N.w - u7),
        ∑ v ∈ Finset.Icc (1 : ℕ) v5,
          weightedPoint n N (u + u7 - v) v := by
            apply Finset.sum_congr rfl
            intro u hu
            apply Finset.sum_congr rfl
            intro v hv
            exact Node.child2_weightedPoint n N u7 v5 u v
              (Finset.mem_Icc.mp hv).2 hv5u7
    _ = ∑ v ∈ Finset.Icc (1 : ℕ) v5,
          ∑ u ∈ Finset.Icc (1 : ℕ) (N.w - u7),
            weightedPoint n N (u + u7 - v) v := by
          rw [Finset.sum_comm]
    _ = ∑ v ∈ Finset.Icc (1 : ℕ) v5,
          ∑ u ∈ Finset.Icc (u7 - v + 1) (u7 - v + (N.w - u7)),
            weightedPoint n N u v := by
          apply Finset.sum_congr rfl
          intro v hv
          have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
          have hv5 : v ≤ v5 := (Finset.mem_Icc.mp hv).2
          have hvu7 : v ≤ u7 := hv5.trans hv5u7
          have hshift := (weightedTop_sum_Icc_shift
            (u7 - v) (N.w - u7) (fun u => weightedPoint n N u v)).symm
          calc
            (∑ u ∈ Finset.Icc (1 : ℕ) (N.w - u7),
              weightedPoint n N (u + u7 - v) v) =
                ∑ u ∈ Finset.Icc (1 : ℕ) (N.w - u7),
                  weightedPoint n N ((u7 - v) + u) v := by
                    apply Finset.sum_congr rfl
                    intro u hu
                    congr 1
                    omega
            _ = _ := hshift
    _ = ∑ v ∈ Finset.Icc (1 : ℕ) v5,
          ∑ u ∈ Finset.Icc (u7 - v + 1) (N.w - v),
            weightedPoint n N u v := by
          apply Finset.sum_congr rfl
          intro v hv
          have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
          have hv5 : v ≤ v5 := (Finset.mem_Icc.mp hv).2
          have hvu7 : v ≤ u7 := hv5.trans hv5u7
          have hEnd : u7 - v + (N.w - u7) = N.w - v := by omega
          rw [hEnd]




/--
The filtered weighted region of the left child is exactly the parent
hyperbola region on the corresponding upper-left diagonal strip.
The hyperbola predicate is transported, not discarded.
-/
theorem weightedChild1Region_eq_parentFilteredStrip
    (n : ℕ) (N : Node) (u4 v6 : ℕ)
    (hv6h : v6 ≤ N.h) (hu4v6 : u4 ≤ v6) :
    Node.weightedRegionSpec n (N.child1 u4 v6) =
      ∑ u ∈ Finset.Icc (1 : ℕ) u4,
        ∑ v ∈ Finset.Icc (v6 - u + 1) (N.h - u),
          if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0 := by
  classical
  have hH (u v : ℕ) (hu : u ≤ u4) :
      (N.child1 u4 v6).H u v = N.H u (v + v6 - u) := by
    calc
      (N.child1 u4 v6).H u v =
          (N.child1 u4 v6).weightedX u v *
            (N.child1 u4 v6).weightedY u v :=
        Node.H_eq_weightedX_mul_weightedY _ _ _
      _ = N.weightedX u (v + v6 - u) *
            N.weightedY u (v + v6 - u) := by
              rw [Node.child1_weightedX N u4 v6 u v hu hu4v6,
                Node.child1_weightedY N u4 v6 u v hu hu4v6]
      _ = N.H u (v + v6 - u) :=
        (Node.H_eq_weightedX_mul_weightedY _ _ _).symm
  have hInner (u : ℕ) (hu : u ∈ Finset.Icc (1 : ℕ) u4) :
      (∑ j ∈ Finset.Icc (1 : ℕ) (N.h - v6),
        if (N.child1 u4 v6).H u j ≤ (n : ℤ) then
          weightedPoint n (N.child1 u4 v6) u j else 0) =
      ∑ v ∈ Finset.Icc (v6 - u + 1) (N.h - u),
        if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0 := by
    have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
    have hu4 : u ≤ u4 := (Finset.mem_Icc.mp hu).2
    have huv6 : u ≤ v6 := hu4.trans hu4v6
    let l : ℕ := v6 - u
    have harg (j : ℕ) : j + v6 - u = l + j := by
      dsimp [l]
      omega
    calc
      (∑ j ∈ Finset.Icc (1 : ℕ) (N.h - v6),
        if (N.child1 u4 v6).H u j ≤ (n : ℤ) then
          weightedPoint n (N.child1 u4 v6) u j else 0) =
      ∑ j ∈ Finset.Icc (1 : ℕ) (N.h - v6),
        if N.H u (l + j) ≤ (n : ℤ) then
          weightedPoint n N u (l + j) else 0 := by
            apply Finset.sum_congr rfl
            intro j hj
            rw [hH u j hu4,
              Node.child1_weightedPoint n N u4 v6 u j hu4 hu4v6, harg]
      _ = ∑ v ∈ Finset.Icc (l + 1) (l + (N.h - v6)),
            if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0 :=
        (weightedTop_sum_Icc_shift l (N.h - v6)
          (fun v => if N.H u v ≤ (n : ℤ) then
            weightedPoint n N u v else 0)).symm
      _ = ∑ v ∈ Finset.Icc (v6 - u + 1) (N.h - u),
            if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0 := by
              have hEnd : l + (N.h - v6) = N.h - u := by
                dsimp [l]
                omega
              rw [hEnd]
  calc
    Node.weightedRegionSpec n (N.child1 u4 v6) =
        ∑ u ∈ Finset.Icc (1 : ℕ) u4,
          ∑ j ∈ Finset.Icc (1 : ℕ) (N.h - v6),
            if (N.child1 u4 v6).H u j ≤ (n : ℤ) then
              weightedPoint n (N.child1 u4 v6) u j else 0 := by
                rw [weightedRegionSpec_eq_columns]
                simp only [Node.child1]
    _ = ∑ u ∈ Finset.Icc (1 : ℕ) u4,
          ∑ v ∈ Finset.Icc (v6 - u + 1) (N.h - u),
            if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0 := by
              apply Finset.sum_congr rfl
              intro u hu
              exact hInner u hu

/--
The filtered weighted region of the right child is exactly the parent
hyperbola region on the corresponding lower-right diagonal strip.
-/
theorem weightedChild2Region_eq_parentFilteredStrip
    (n : ℕ) (N : Node) (u7 v5 : ℕ)
    (hu7w : u7 ≤ N.w) (hv5u7 : v5 ≤ u7) :
    Node.weightedRegionSpec n (N.child2 u7 v5) =
      ∑ v ∈ Finset.Icc (1 : ℕ) v5,
        ∑ u ∈ Finset.Icc (u7 - v + 1) (N.w - v),
          if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0 := by
  classical
  have hH (u v : ℕ) (hv : v ≤ v5) :
      (N.child2 u7 v5).H u v = N.H (u + u7 - v) v := by
    calc
      (N.child2 u7 v5).H u v =
          (N.child2 u7 v5).weightedX u v *
            (N.child2 u7 v5).weightedY u v :=
        Node.H_eq_weightedX_mul_weightedY _ _ _
      _ = N.weightedX (u + u7 - v) v *
            N.weightedY (u + u7 - v) v := by
              rw [Node.child2_weightedX N u7 v5 u v hv hv5u7,
                Node.child2_weightedY N u7 v5 u v hv hv5u7]
      _ = N.H (u + u7 - v) v :=
        (Node.H_eq_weightedX_mul_weightedY _ _ _).symm
  have hInner (v : ℕ) (hv : v ∈ Finset.Icc (1 : ℕ) v5) :
      (∑ j ∈ Finset.Icc (1 : ℕ) (N.w - u7),
        if (N.child2 u7 v5).H j v ≤ (n : ℤ) then
          weightedPoint n (N.child2 u7 v5) j v else 0) =
      ∑ u ∈ Finset.Icc (u7 - v + 1) (N.w - v),
        if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0 := by
    have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
    have hv5 : v ≤ v5 := (Finset.mem_Icc.mp hv).2
    have hvu7 : v ≤ u7 := hv5.trans hv5u7
    let l : ℕ := u7 - v
    have harg (j : ℕ) : j + u7 - v = l + j := by
      dsimp [l]
      omega
    calc
      (∑ j ∈ Finset.Icc (1 : ℕ) (N.w - u7),
        if (N.child2 u7 v5).H j v ≤ (n : ℤ) then
          weightedPoint n (N.child2 u7 v5) j v else 0) =
      ∑ j ∈ Finset.Icc (1 : ℕ) (N.w - u7),
        if N.H (l + j) v ≤ (n : ℤ) then
          weightedPoint n N (l + j) v else 0 := by
            apply Finset.sum_congr rfl
            intro j hj
            rw [hH j v hv5,
              Node.child2_weightedPoint n N u7 v5 j v hv5 hv5u7, harg]
      _ = ∑ u ∈ Finset.Icc (l + 1) (l + (N.w - u7)),
            if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0 :=
        (weightedTop_sum_Icc_shift l (N.w - u7)
          (fun u => if N.H u v ≤ (n : ℤ) then
            weightedPoint n N u v else 0)).symm
      _ = ∑ u ∈ Finset.Icc (u7 - v + 1) (N.w - v),
            if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0 := by
              have hEnd : l + (N.w - u7) = N.w - v := by
                dsimp [l]
                omega
              rw [hEnd]
  calc
    Node.weightedRegionSpec n (N.child2 u7 v5) =
        ∑ v ∈ Finset.Icc (1 : ℕ) v5,
          ∑ j ∈ Finset.Icc (1 : ℕ) (N.w - u7),
            if (N.child2 u7 v5).H j v ≤ (n : ℤ) then
              weightedPoint n (N.child2 u7 v5) j v else 0 := by
                rw [weightedRegionSpec_eq_columns]
                simp only [Node.child2]
                rw [Finset.sum_comm]
    _ = ∑ v ∈ Finset.Icc (1 : ℕ) v5,
          ∑ u ∈ Finset.Icc (u7 - v + 1) (N.w - v),
            if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0 := by
              apply Finset.sum_congr rfl
              intro v hv
              exact hInner v hv



/--
Split one filtered column at a cutoff.  Every point below the cutoff is
known feasible; every feasible point is known to lie below the node's
diagonal upper edge.
-/
private theorem weightedTop_filtered_column_split
    (n : ℕ) (N : Node) (u v6 : ℕ)
    (hu1 : 1 ≤ u) (hv6h : v6 ≤ N.h)
    (hPoly : ∀ v ∈ Finset.Icc (1 : ℕ) (v6 - u),
      N.H u v ≤ (n : ℤ))
    (hCover : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      N.H u v ≤ (n : ℤ) → v ≤ N.h - u) :
    (∑ v ∈ Finset.Icc (1 : ℕ) N.h,
      if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0) =
      (∑ v ∈ Finset.Icc (1 : ℕ) (v6 - u),
        weightedPoint n N u v) +
      (∑ v ∈ Finset.Icc (v6 - u + 1) (N.h - u),
        if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0) := by
  classical
  let A : Finset ℕ := Finset.Icc 1 (v6 - u)
  let B : Finset ℕ :=
    (Finset.Icc (v6 - u + 1) (N.h - u)).filter
      (fun v => N.H u v ≤ (n : ℤ))
  have hEnd : v6 - u ≤ N.h - u := by omega
  have hset :
      (Finset.Icc (1 : ℕ) N.h).filter
          (fun v => N.H u v ≤ (n : ℤ)) = A ∪ B := by
    ext v
    constructor
    · intro hv
      rcases Finset.mem_filter.mp hv with ⟨hvIcc, hH⟩
      rcases Finset.mem_Icc.mp hvIcc with ⟨hv1, hvh⟩
      have hvbound := hCover v (Finset.mem_Icc.mpr ⟨hv1, hvh⟩) hH
      by_cases hcut : v ≤ v6 - u
      · have hvA : v ∈ A := by
          change v ∈ Finset.Icc 1 (v6 - u)
          exact Finset.mem_Icc.mpr ⟨hv1, hcut⟩
        exact Finset.mem_union.mpr (Or.inl hvA)
      · have hvB : v ∈ B := by
          change v ∈ (Finset.Icc (v6 - u + 1) (N.h - u)).filter
            (fun v => N.H u v ≤ (n : ℤ))
          exact Finset.mem_filter.mpr
            ⟨Finset.mem_Icc.mpr ⟨by omega, hvbound⟩, hH⟩
        exact Finset.mem_union.mpr (Or.inr hvB)
    · intro hv
      rcases Finset.mem_union.mp hv with hvA | hvB
      · change v ∈ Finset.Icc 1 (v6 - u) at hvA
        rcases Finset.mem_Icc.mp hvA with ⟨hv1, hvcut⟩
        have hvh : v ≤ N.h := by omega
        have hvIcc : v ∈ Finset.Icc (1 : ℕ) N.h :=
          Finset.mem_Icc.mpr ⟨hv1, hvh⟩
        exact Finset.mem_filter.mpr
          ⟨hvIcc, hPoly v (Finset.mem_Icc.mpr ⟨hv1, hvcut⟩)⟩
      · change v ∈ (Finset.Icc (v6 - u + 1) (N.h - u)).filter
          (fun v => N.H u v ≤ (n : ℤ)) at hvB
        rcases Finset.mem_filter.mp hvB with ⟨hvRange, hH⟩
        rcases Finset.mem_Icc.mp hvRange with ⟨hvlow, hvhigh⟩
        have hvh : v ≤ N.h := by omega
        have hvIcc : v ∈ Finset.Icc (1 : ℕ) N.h :=
          Finset.mem_Icc.mpr ⟨by omega, hvh⟩
        exact Finset.mem_filter.mpr ⟨hvIcc, hH⟩
  have hdisj : Disjoint A B := by
    apply Finset.disjoint_left.mpr
    intro v hvA hvB
    simp only [A, Finset.mem_Icc] at hvA
    simp only [B, Finset.mem_filter, Finset.mem_Icc] at hvB
    omega
  calc
    (∑ v ∈ Finset.Icc (1 : ℕ) N.h,
      if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0) =
        ∑ v ∈ (Finset.Icc (1 : ℕ) N.h).filter
          (fun v => N.H u v ≤ (n : ℤ)), weightedPoint n N u v := by
            rw [← Finset.sum_filter]
    _ = ∑ v ∈ A ∪ B, weightedPoint n N u v := by rw [hset]
    _ = (∑ v ∈ A, weightedPoint n N u v) +
          ∑ v ∈ B, weightedPoint n N u v := by
            rw [Finset.sum_union hdisj]
    _ = (∑ v ∈ Finset.Icc (1 : ℕ) (v6 - u),
          weightedPoint n N u v) +
        (∑ v ∈ Finset.Icc (v6 - u + 1) (N.h - u),
          if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0) := by
            congr 1
            dsimp [B]
            rw [Finset.sum_filter]

/--
Split one filtered row at its diagonal cutoff, with the same
feasible-prefix / feasible-tail logic as the column version.
-/
private theorem weightedTop_filtered_row_split
    (n : ℕ) (N : Node) (v u4 u7 : ℕ)
    (hu7w : u7 ≤ N.w)
    (hv1 : 1 ≤ v) (hv5 : v ≤ u7 - (u4 + 1))
    (hPoly : ∀ u ∈ Finset.Icc (u4 + 1) (u7 - v),
      N.H u v ≤ (n : ℤ))
    (hCover : ∀ u ∈ Finset.Icc (u4 + 1) N.w,
      N.H u v ≤ (n : ℤ) → u ≤ N.w - v) :
    (∑ u ∈ Finset.Icc (u4 + 1) N.w,
      if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0) =
      (∑ u ∈ Finset.Icc (u4 + 1) (u7 - v),
        weightedPoint n N u v) +
      (∑ u ∈ Finset.Icc (u7 - v + 1) (N.w - v),
        if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0) := by
  classical
  let A : Finset ℕ := Finset.Icc (u4 + 1) (u7 - v)
  let B : Finset ℕ :=
    (Finset.Icc (u7 - v + 1) (N.w - v)).filter
      (fun u => N.H u v ≤ (n : ℤ))
  have hEnd : u7 - v ≤ N.w - v := by omega
  have hset :
      (Finset.Icc (u4 + 1 : ℕ) N.w).filter
          (fun u => N.H u v ≤ (n : ℤ)) = A ∪ B := by
    ext u
    constructor
    · intro hu
      rcases Finset.mem_filter.mp hu with ⟨huIcc, hH⟩
      rcases Finset.mem_Icc.mp huIcc with ⟨hu1, huw⟩
      have hubound := hCover u (Finset.mem_Icc.mpr ⟨hu1, huw⟩) hH
      by_cases hcut : u ≤ u7 - v
      · have huA : u ∈ A := by
          change u ∈ Finset.Icc (u4 + 1) (u7 - v)
          exact Finset.mem_Icc.mpr ⟨hu1, hcut⟩
        exact Finset.mem_union.mpr (Or.inl huA)
      · have huB : u ∈ B := by
          change u ∈ (Finset.Icc (u7 - v + 1) (N.w - v)).filter
            (fun u => N.H u v ≤ (n : ℤ))
          exact Finset.mem_filter.mpr
            ⟨Finset.mem_Icc.mpr ⟨by omega, hubound⟩, hH⟩
        exact Finset.mem_union.mpr (Or.inr huB)
    · intro hu
      rcases Finset.mem_union.mp hu with huA | huB
      · change u ∈ Finset.Icc (u4 + 1) (u7 - v) at huA
        rcases Finset.mem_Icc.mp huA with ⟨hu1, hucut⟩
        have huw : u ≤ N.w := by omega
        have huIcc : u ∈ Finset.Icc (u4 + 1 : ℕ) N.w :=
          Finset.mem_Icc.mpr ⟨hu1, huw⟩
        exact Finset.mem_filter.mpr
          ⟨huIcc, hPoly u (Finset.mem_Icc.mpr ⟨hu1, hucut⟩)⟩
      · change u ∈ (Finset.Icc (u7 - v + 1) (N.w - v)).filter
          (fun u => N.H u v ≤ (n : ℤ)) at huB
        rcases Finset.mem_filter.mp huB with ⟨huRange, hH⟩
        rcases Finset.mem_Icc.mp huRange with ⟨hulow, huhigh⟩
        have huw : u ≤ N.w := by omega
        have huIcc : u ∈ Finset.Icc (u4 + 1 : ℕ) N.w :=
          Finset.mem_Icc.mpr ⟨by omega, huw⟩
        exact Finset.mem_filter.mpr ⟨huIcc, hH⟩
  have hdisj : Disjoint A B := by
    apply Finset.disjoint_left.mpr
    intro u huA huB
    simp only [A, Finset.mem_Icc] at huA
    simp only [B, Finset.mem_filter, Finset.mem_Icc] at huB
    omega
  calc
    (∑ u ∈ Finset.Icc (u4 + 1) N.w,
      if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0) =
        ∑ u ∈ (Finset.Icc (u4 + 1 : ℕ) N.w).filter
          (fun u => N.H u v ≤ (n : ℤ)), weightedPoint n N u v := by
            rw [← Finset.sum_filter]
    _ = ∑ u ∈ A ∪ B, weightedPoint n N u v := by rw [hset]
    _ = (∑ u ∈ A, weightedPoint n N u v) +
          ∑ u ∈ B, weightedPoint n N u v := by
            rw [Finset.sum_union hdisj]
    _ = (∑ u ∈ Finset.Icc (u4 + 1) (u7 - v),
          weightedPoint n N u v) +
        (∑ u ∈ Finset.Icc (u7 - v + 1) (N.w - v),
          if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0) := by
            congr 1
            dsimp [B]
            rw [Finset.sum_filter]

/--
The weighted sum on an interval above a lower bound has the exact
quadratic endpoint formula used in S3.
-/
private theorem weightedTop_interval_weight_sum
    (n x l q : ℕ) (hl : l ≤ q) :
    (∑ y ∈ Finset.Icc (l + 1) q,
      ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) =
      ((q - l : ℕ) : ℤ) * ((n : ℤ) + 1) -
        (x : ℤ) *
          ((q : ℤ) * ((q : ℤ) + 1) -
            (l : ℤ) * ((l : ℤ) + 1)) / 2 := by
  let m : ℕ := q - l
  have hq : l + m = q := by
    simp [m, Nat.add_sub_of_le hl]
  have hs :
      (∑ j ∈ Finset.Icc (1 : ℕ) m, ((l + j : ℕ) : ℤ)) =
        (weightedP1 m l : ℤ) := by
    calc
      (∑ j ∈ Finset.Icc (1 : ℕ) m, ((l + j : ℕ) : ℤ)) =
          ∑ j ∈ Finset.Icc (1 : ℕ) m, ((j : ℤ) + (l : ℤ)) := by
            apply Finset.sum_congr rfl
            intro j hj
            push_cast
            ring
      _ = (weightedP1 m l : ℤ) :=
        (weightedP1_int_eq_sum m l).symm
  calc
    (∑ y ∈ Finset.Icc (l + 1) q,
      ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) =
        ∑ y ∈ Finset.Icc (l + 1) (l + m),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by rw [hq]
    _ = ∑ j ∈ Finset.Icc (1 : ℕ) m,
          ((n : ℤ) + 1 - (x : ℤ) * ((l + j : ℕ) : ℤ)) :=
        weightedTop_sum_Icc_shift l m _
    _ = (m : ℤ) * ((n : ℤ) + 1) -
          (x : ℤ) * (weightedP1 m l : ℤ) := by
        calc
          _ = (∑ j ∈ Finset.Icc (1 : ℕ) m, ((n : ℤ) + 1)) -
                (∑ j ∈ Finset.Icc (1 : ℕ) m,
                  (x : ℤ) * ((l + j : ℕ) : ℤ)) := by
                  rw [Finset.sum_sub_distrib]
          _ = (∑ j ∈ Finset.Icc (1 : ℕ) m, ((n : ℤ) + 1)) -
                (x : ℤ) *
                  (∑ j ∈ Finset.Icc (1 : ℕ) m,
                    ((l + j : ℕ) : ℤ)) := by
                  simp only [← Finset.mul_sum]
          _ = _ := by
                rw [weightedTop_sum_Icc_one_const, hs]
    _ = ((q - l : ℕ) : ℤ) * ((n : ℤ) + 1) -
          (x : ℤ) *
            ((q : ℤ) * ((q : ℤ) + 1) -
              (l : ℤ) * ((l : ℤ) + 1)) / 2 := by
        have hdouble := weightedTop_p1_interval_twice l q hl
        have hmul :
            (x : ℤ) * (weightedP1 m l : ℤ) =
              (x : ℤ) *
                ((q : ℤ) * ((q : ℤ) + 1) -
                  (l : ℤ) * ((l : ℤ) + 1)) / 2 := by
          calc
            (x : ℤ) * (weightedP1 m l : ℤ) =
                (2 * ((x : ℤ) * (weightedP1 m l : ℤ))) / 2 := by
                  symm
                  exact Int.mul_ediv_cancel_left _ (by norm_num)
            _ = _ := by
              congr 1
              calc
                2 * ((x : ℤ) * (weightedP1 m l : ℤ)) =
                    (x : ℤ) * (2 * (weightedP1 m l : ℤ)) := by ring
                _ = (x : ℤ) *
                    ((q : ℤ) * ((q : ℤ) + 1) -
                      (l : ℤ) * ((l : ℤ) + 1)) := by rw [hdouble]
        rw [hmul]

/-- One column of S3 is exactly the weighted interval above its lower edge. -/
private theorem weightedS3_column_eq_sum
    (n x q lower : ℕ) :
    (if q > lower then
      ((q - lower : ℕ) : ℤ) * ((n : ℤ) + 1) -
        (x : ℤ) *
          ((q : ℤ) * ((q : ℤ) + 1) -
            (lower : ℤ) * ((lower : ℤ) + 1)) / 2
     else 0) =
      ∑ y ∈ Finset.Icc (lower + 1) q,
        ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  by_cases h : q > lower
  · have hl : lower ≤ q := by omega
    simp only [if_pos h]
    exact (weightedTop_interval_weight_sum n x lower q hl).symm
  · have hset : Finset.Icc (lower + 1) q = ∅ := by
      ext y
      simp [Finset.mem_Icc]
      omega
    simp [h, hset]

/--
The residual S3 contribution is exactly the weighted sum over the
columns between xMin and x2-1, above the specified affine lower edge.
-/
theorem weightedS3_eq_nestedSum
    (n xMin x2 a2 y2 : ℕ) :
    weightedS3 n xMin x2 a2 y2 =
      ∑ x ∈ Finset.Icc xMin (x2 - 1),
        ∑ y ∈ Finset.Icc (a2 * (x2 - x) + y2 + 1) (n / x),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  classical
  unfold weightedS3
  apply Finset.sum_congr rfl
  intro x hx
  dsimp
  exact weightedS3_column_eq_sum n x (n / x) (a2 * (x2 - x) + y2)


/-- First three power sums on the half-open natural range, in integer form. -/
private theorem weightedTop_sum_range_id (r : ℕ) :
    2 * (∑ k ∈ Finset.range r, (k : ℤ)) =
      (r : ℤ) * ((r : ℤ) - 1) := by
  induction r with
  | zero => simp
  | succ r ih =>
      rw [Finset.sum_range_succ]
      push_cast
      linear_combination ih

private theorem weightedTop_sum_range_sq (r : ℕ) :
    6 * (∑ k ∈ Finset.range r, (k : ℤ) ^ 2) =
      (r : ℤ) * ((r : ℤ) - 1) * (2 * (r : ℤ) - 1) := by
  induction r with
  | zero => simp
  | succ r ih =>
      rw [Finset.sum_range_succ]
      push_cast
      linear_combination ih

private theorem weightedTop_sum_range_cube (r : ℕ) :
    4 * (∑ k ∈ Finset.range r, (k : ℤ) ^ 3) =
      (r : ℤ) ^ 2 * ((r : ℤ) - 1) ^ 2 := by
  induction r with
  | zero => simp
  | succ r ih =>
      rw [Finset.sum_range_succ]
      push_cast
      linear_combination ih

private theorem weightedTop_sum_range_const (r : ℕ) (c : ℤ) :
    (∑ _k ∈ Finset.range r, c) = (r : ℤ) * c := by
  simp

/-- Integer form of exact natural division, used for the power-sum formulas. -/
private theorem weightedTop_natdiv_cast (x k : ℕ) (T : ℤ) (hk : 0 < k)
    (h : (x : ℤ) = (k : ℤ) * T) : ((x / k : ℕ) : ℤ) = T := by
  have hk' : (k : ℤ) ≠ 0 := by exact_mod_cast hk.ne'
  have e : ((x / k : ℕ) : ℤ) = (x : ℤ) / (k : ℤ) := by
    first
      | exact Int.natCast_div x k
      | exact Int.ofNat_ediv x k
      | norm_cast
  rw [e, h]
  exact Int.mul_ediv_cancel_left T hk'

/-- The natural first-power quotient in S2 is the first range power sum. -/
private theorem weightedTop_s1_cast (r : ℕ) :
    ((r * (r - 1) / 2 : ℕ) : ℤ) =
      ∑ k ∈ Finset.range r, (k : ℤ) := by
  by_cases hr : r = 0
  · simp [hr]
  · have hrpos : 0 < r := Nat.pos_of_ne_zero hr
    have hprod :
        ((r * (r - 1) : ℕ) : ℤ) =
          2 * (∑ k ∈ Finset.range r, (k : ℤ)) := by
      rw [Nat.cast_mul, Nat.cast_sub (by omega : 1 ≤ r)]
      have hs := weightedTop_sum_range_id r
      exact (weightedTop_sum_range_id r).symm
    exact weightedTop_natdiv_cast (r * (r - 1)) 2
      (∑ k ∈ Finset.range r, (k : ℤ)) (by norm_num) hprod

/-- The natural second-power quotient in S2 is the second range power sum. -/
private theorem weightedTop_s2_cast (r : ℕ) :
    ((r * (r - 1) * (2 * r - 1) / 6 : ℕ) : ℤ) =
      ∑ k ∈ Finset.range r, (k : ℤ) ^ 2 := by
  by_cases hr : r = 0
  · simp [hr]
  · have hrpos : 0 < r := Nat.pos_of_ne_zero hr
    have h2rpos : 0 < 2 * r := by omega
    have hprod :
        ((r * (r - 1) * (2 * r - 1) : ℕ) : ℤ) =
          6 * (∑ k ∈ Finset.range r, (k : ℤ) ^ 2) := by
      simp only [Nat.cast_mul,
        Nat.cast_sub (by omega : 1 ≤ r),
        Nat.cast_sub (by omega : 1 ≤ 2 * r)]
      have hs := weightedTop_sum_range_sq r
      linear_combination (weightedTop_sum_range_sq r).symm
    exact weightedTop_natdiv_cast (r * (r - 1) * (2 * r - 1)) 6
      (∑ k ∈ Finset.range r, (k : ℤ) ^ 2) (by norm_num) hprod

/-- The cube sum equals the square of the first-power quotient in S2. -/
private theorem weightedTop_s3_cast (r : ℕ) :
    (((r * (r - 1) / 2) * (r * (r - 1) / 2) : ℕ) : ℤ) =
      ∑ k ∈ Finset.range r, (k : ℤ) ^ 3 := by
  let s1 : ℕ := r * (r - 1) / 2
  have hs1 : (s1 : ℤ) = ∑ k ∈ Finset.range r, (k : ℤ) := by
    simpa [s1] using weightedTop_s1_cast r
  have hdouble : 2 * (s1 : ℤ) =
      (r : ℤ) * ((r : ℤ) - 1) := by
    rw [hs1]
    exact weightedTop_sum_range_id r
  have hcube : (s1 : ℤ) ^ 2 =
      ∑ k ∈ Finset.range r, (k : ℤ) ^ 3 := by
    have hc := weightedTop_sum_range_cube r
    have hsq := congrArg (fun z : ℤ => z ^ 2) hdouble
    nlinarith
  calc
    (((r * (r - 1) / 2) * (r * (r - 1) / 2) : ℕ) : ℤ) =
        (s1 : ℤ) ^ 2 := by
      simp [s1]
      ring
    _ = ∑ k ∈ Finset.range r, (k : ℤ) ^ 3 := hcube



/-- Sum of the decreasing column heights Q, Q-1, ..., Q-r+1. -/
private theorem weightedTop_sum_q (r Q : ℕ) (hQ : r ≤ Q + 1) :
    (∑ k ∈ Finset.range r, ((Q - k : ℕ) : ℤ)) =
      (r : ℤ) * (Q : ℤ) - (r * (r - 1) / 2 : ℕ) := by
  have hs1 := weightedTop_s1_cast r
  calc
    (∑ k ∈ Finset.range r, ((Q - k : ℕ) : ℤ)) =
        ∑ k ∈ Finset.range r, ((Q : ℤ) - (k : ℤ)) := by
          apply Finset.sum_congr rfl
          intro k hk
          have hkQ : k ≤ Q := by
            have hklt := Finset.mem_range.mp hk
            omega
          exact Nat.cast_sub hkQ
    _ = (∑ _k ∈ Finset.range r, (Q : ℤ)) -
          ∑ k ∈ Finset.range r, (k : ℤ) := by
          rw [Finset.sum_sub_distrib]
    _ = (r : ℤ) * (Q : ℤ) - (r * (r - 1) / 2 : ℕ) := by
          rw [weightedTop_sum_range_const, hs1]

/--
The cubic weighted column factor expands in terms of the first three
power sums of the range index.
-/
private theorem weightedTop_sum_xqq1 (r Q xMin : ℕ) (hQ : r ≤ Q + 1) :
    (∑ k ∈ Finset.range r,
      ((xMin + k : ℕ) : ℤ) * ((Q - k : ℕ) : ℤ) *
        (((Q - k : ℕ) : ℤ) + 1)) =
      (xMin : ℤ) * ((Q : ℤ) ^ 2 + (Q : ℤ)) * (r : ℤ) +
        ((Q : ℤ) ^ 2 + (Q : ℤ) -
          (xMin : ℤ) * (2 * (Q : ℤ) + 1)) *
          (r * (r - 1) / 2 : ℕ) +
        ((xMin : ℤ) - (2 * (Q : ℤ) + 1)) *
          (r * (r - 1) * (2 * r - 1) / 6 : ℕ) +
        ((r * (r - 1) / 2) * (r * (r - 1) / 2) : ℕ) := by
  have hs1 := weightedTop_s1_cast r
  have hs2 := weightedTop_s2_cast r
  have hs3 := weightedTop_s3_cast r
  calc
    (∑ k ∈ Finset.range r,
      ((xMin + k : ℕ) : ℤ) * ((Q - k : ℕ) : ℤ) *
        (((Q - k : ℕ) : ℤ) + 1)) =
      ∑ k ∈ Finset.range r,
        ((xMin : ℤ) * ((Q : ℤ) ^ 2 + (Q : ℤ)) +
          ((Q : ℤ) ^ 2 + (Q : ℤ) -
            (xMin : ℤ) * (2 * (Q : ℤ) + 1)) * (k : ℤ) +
          ((xMin : ℤ) - (2 * (Q : ℤ) + 1)) * (k : ℤ) ^ 2 +
          (k : ℤ) ^ 3) := by
            apply Finset.sum_congr rfl
            intro k hk
            have hkQ : k ≤ Q := by
              have hklt := Finset.mem_range.mp hk
              omega
            rw [Nat.cast_add, Nat.cast_sub hkQ]
            push_cast
            ring
    _ = (∑ _k ∈ Finset.range r,
          (xMin : ℤ) * ((Q : ℤ) ^ 2 + (Q : ℤ))) +
        ((Q : ℤ) ^ 2 + (Q : ℤ) -
          (xMin : ℤ) * (2 * (Q : ℤ) + 1)) *
          (∑ k ∈ Finset.range r, (k : ℤ)) +
        ((xMin : ℤ) - (2 * (Q : ℤ) + 1)) *
          (∑ k ∈ Finset.range r, (k : ℤ) ^ 2) +
        (∑ k ∈ Finset.range r, (k : ℤ) ^ 3) := by
          simp only [Finset.sum_add_distrib, ← Finset.mul_sum]
    _ = _ := by
          rw [weightedTop_sum_range_const, hs1, hs2, hs3]
          ring



/--
The closed S2 formula is the exact weighted sum over the diagonal
region whose successive column heights are Q, Q-1, ..., Q-r+1.
-/
theorem weightedS2_eq_diagonalSum
    (n xMin xMax yMin : ℕ) (h : xMin ≤ xMax) :
    weightedS2 n xMin xMax yMin =
      ∑ k ∈ Finset.range (xMax - xMin + 1),
        ∑ y ∈ Finset.Icc (1 : ℕ)
          (yMin + (xMax - xMin + 1) - 1 - k),
          ((n : ℤ) + 1 - ((xMin + k : ℕ) : ℤ) * (y : ℤ)) := by
  let r : ℕ := xMax - xMin + 1
  let Q : ℕ := yMin + r - 1
  have hQ : r ≤ Q + 1 := by dsimp [Q]; omega
  have hnot : ¬ xMax < xMin := by omega
  let s1 : ℕ := r * (r - 1) / 2
  let s2 : ℕ := r * (r - 1) * (2 * r - 1) / 6
  let s3 : ℕ := s1 * s1
  have hsumQ :
      (∑ k ∈ Finset.range r, ((Q - k : ℕ) : ℤ)) =
        (r : ℤ) * (Q : ℤ) - (r * (r - 1) / 2 : ℕ) :=
    weightedTop_sum_q r Q hQ
  have hsumX :
      (∑ k ∈ Finset.range r,
        ((xMin + k : ℕ) : ℤ) * ((Q - k : ℕ) : ℤ) *
          (((Q - k : ℕ) : ℤ) + 1)) =
        (xMin : ℤ) * ((Q : ℤ) ^ 2 + (Q : ℤ)) * (r : ℤ) +
          ((Q : ℤ) ^ 2 + (Q : ℤ) -
            (xMin : ℤ) * (2 * (Q : ℤ) + 1)) *
            (r * (r - 1) / 2 : ℕ) +
          ((xMin : ℤ) - (2 * (Q : ℤ) + 1)) *
            (r * (r - 1) * (2 * r - 1) / 6 : ℕ) +
          ((r * (r - 1) / 2) * (r * (r - 1) / 2) : ℕ) :=
    weightedTop_sum_xqq1 r Q xMin hQ
  have hsumPdouble :
      2 * (∑ k ∈ Finset.range r,
        ((xMin + k : ℕ) : ℤ) * (weightedP1 (Q - k) 0 : ℤ)) =
      ∑ k ∈ Finset.range r,
        ((xMin + k : ℕ) : ℤ) * ((Q - k : ℕ) : ℤ) *
          (((Q - k : ℕ) : ℤ) + 1) := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k hk
    have hkQ : k ≤ Q := by
      have hklt := Finset.mem_range.mp hk
      omega
    have htwo := weightedTop_two_mul_p1_zero (Q - k)
    calc
      2 * (((xMin + k : ℕ) : ℤ) * (weightedP1 (Q - k) 0 : ℤ)) =
          ((xMin + k : ℕ) : ℤ) *
            (2 * (weightedP1 (Q - k) 0 : ℤ)) := by ring
      _ = ((xMin + k : ℕ) : ℤ) *
            ((Q - k : ℕ) : ℤ) *
            (((Q - k : ℕ) : ℤ) + 1) := by
              rw [htwo]
              ring
  have hsumP :
      (∑ k ∈ Finset.range r,
        ((xMin + k : ℕ) : ℤ) * (weightedP1 (Q - k) 0 : ℤ)) =
        (∑ k ∈ Finset.range r,
          ((xMin + k : ℕ) : ℤ) * ((Q - k : ℕ) : ℤ) *
            (((Q - k : ℕ) : ℤ) + 1)) / 2 := by
    calc
      _ = (2 * (∑ k ∈ Finset.range r,
            ((xMin + k : ℕ) : ℤ) * (weightedP1 (Q - k) 0 : ℤ))) / 2 := by
              symm
              exact Int.mul_ediv_cancel_left _ (by norm_num)
      _ = _ := by rw [hsumPdouble]
  have hsumQ' :
      (∑ k ∈ Finset.range r, ((Q - k : ℕ) : ℤ)) =
        (r : ℤ) * (Q : ℤ) - (s1 : ℤ) := by
    simpa [s1] using hsumQ
  have hsumX' :
      (∑ k ∈ Finset.range r,
        ((xMin + k : ℕ) : ℤ) * ((Q - k : ℕ) : ℤ) *
          (((Q - k : ℕ) : ℤ) + 1)) =
        (xMin : ℤ) * ((Q : ℤ) ^ 2 + (Q : ℤ)) * (r : ℤ) +
          ((Q : ℤ) ^ 2 + (Q : ℤ) -
            (xMin : ℤ) * (2 * (Q : ℤ) + 1)) * (s1 : ℤ) +
          ((xMin : ℤ) - (2 * (Q : ℤ) + 1)) * (s2 : ℤ) +
          (s3 : ℤ) := by
    simpa [s1, s2, s3] using hsumX
  have hsumX'' :
      (∑ k ∈ Finset.range r,
        ((xMin + k : ℕ) : ℤ) * ((Q - k : ℕ) : ℤ) *
          (((Q - k : ℕ) : ℤ) + 1)) =
        (xMin : ℤ) * ((Q : ℤ) * (Q : ℤ) + (Q : ℤ)) * (r : ℤ) +
          ((Q : ℤ) * (Q : ℤ) + (Q : ℤ) -
            (xMin : ℤ) * (2 * (Q : ℤ) + 1)) * (s1 : ℤ) +
          ((xMin : ℤ) - (2 * (Q : ℤ) + 1)) * (s2 : ℤ) +
          (s3 : ℤ) := by
    simpa only [pow_two] using hsumX'
  have hform :
      weightedS2 n xMin xMax yMin =
        ((n : ℤ) + 1) *
          (∑ k ∈ Finset.range r, ((Q - k : ℕ) : ℤ)) -
          (∑ k ∈ Finset.range r,
            ((xMin + k : ℕ) : ℤ) * ((Q - k : ℕ) : ℤ) *
              (((Q - k : ℕ) : ℤ) + 1)) / 2 := by
    unfold weightedS2
    rw [if_neg hnot]
    change
      ((n : ℤ) + 1) *
          ((r : ℤ) * (Q : ℤ) - (s1 : ℤ)) -
        ((xMin : ℤ) * ((Q : ℤ) * (Q : ℤ) + (Q : ℤ)) * (r : ℤ) +
          ((Q : ℤ) * (Q : ℤ) + (Q : ℤ) -
            (xMin : ℤ) * (2 * (Q : ℤ) + 1)) * (s1 : ℤ) +
          ((xMin : ℤ) - (2 * (Q : ℤ) + 1)) * (s2 : ℤ) +
          (s3 : ℤ)) / 2 =
        ((n : ℤ) + 1) *
          (∑ k ∈ Finset.range r, ((Q - k : ℕ) : ℤ)) -
          (∑ k ∈ Finset.range r,
            ((xMin + k : ℕ) : ℤ) * ((Q - k : ℕ) : ℤ) *
              (((Q - k : ℕ) : ℤ) + 1)) / 2
    rw [← hsumQ', ← hsumX'']
  have hcolumn :
      (∑ k ∈ Finset.range r,
        (((Q - k : ℕ) : ℤ) * ((n : ℤ) + 1) -
          ((xMin + k : ℕ) : ℤ) * (weightedP1 (Q - k) 0 : ℤ))) =
        ((n : ℤ) + 1) *
          (∑ k ∈ Finset.range r, ((Q - k : ℕ) : ℤ)) -
          (∑ k ∈ Finset.range r,
            ((xMin + k : ℕ) : ℤ) * (weightedP1 (Q - k) 0 : ℤ)) := by
    calc
      _ = (∑ k ∈ Finset.range r,
            ((Q - k : ℕ) : ℤ) * ((n : ℤ) + 1)) -
          (∑ k ∈ Finset.range r,
            ((xMin + k : ℕ) : ℤ) * (weightedP1 (Q - k) 0 : ℤ)) := by
              rw [Finset.sum_sub_distrib]
      _ = _ := by
        congr 1
        calc
          (∑ k ∈ Finset.range r,
              ((Q - k : ℕ) : ℤ) * ((n : ℤ) + 1)) =
            ∑ k ∈ Finset.range r,
              (((n : ℤ) + 1) * ((Q - k : ℕ) : ℤ)) := by
                apply Finset.sum_congr rfl
                intro k hk
                ring
          _ = ((n : ℤ) + 1) *
                (∑ k ∈ Finset.range r, ((Q - k : ℕ) : ℤ)) := by
                rw [Finset.mul_sum]
  calc
    weightedS2 n xMin xMax yMin =
        ((n : ℤ) + 1) *
          (∑ k ∈ Finset.range r, ((Q - k : ℕ) : ℤ)) -
          (∑ k ∈ Finset.range r,
            ((xMin + k : ℕ) : ℤ) * (weightedP1 (Q - k) 0 : ℤ)) := by
          rw [hform, hsumP]
    _ = ∑ k ∈ Finset.range r,
          (((Q - k : ℕ) : ℤ) * ((n : ℤ) + 1) -
            ((xMin + k : ℕ) : ℤ) * (weightedP1 (Q - k) 0 : ℤ)) :=
          hcolumn.symm
    _ = ∑ k ∈ Finset.range r,
          ∑ y ∈ Finset.Icc (1 : ℕ) (Q - k),
            ((n : ℤ) + 1 - ((xMin + k : ℕ) : ℤ) * (y : ℤ)) := by
          apply Finset.sum_congr rfl
          intro k hk
          rw [weightedTop_x_mul_p1_zero]
          change
            ((Q - k : ℕ) : ℤ) * ((n : ℤ) + 1) -
                ((xMin + k : ℕ) : ℤ) *
                  ((Q - k : ℕ) : ℤ) *
                    (((Q - k : ℕ) : ℤ) + 1) / 2 =
              ∑ y ∈ Finset.Icc (1 : ℕ) (Q - k),
                (((n : ℤ) + 1) -
                  ((xMin + k : ℕ) : ℤ) * (y : ℤ))
          exact weightedS1_column_eq_sum n (xMin + k) (Q - k)


/-- Reindex a range of consecutive offsets as an inclusive interval. -/
private theorem weightedTop_sum_range_shift
    (a r : ℕ) (ha : 0 < a) (f : ℕ → ℤ) :
    (∑ k ∈ Finset.range r, f (a + k)) =
      ∑ x ∈ Finset.Icc a (a + r - 1), f x := by
  induction r with
  | zero =>
      have he : Finset.Icc a (a - 1) = ∅ := by
        ext x
        simp [Finset.mem_Icc]
        omega
      simp [he]
  | succ r ih =>
      rw [Finset.sum_range_succ]
      have htop : a + (r + 1) - 1 = a + r := by omega
      rw [htop]
      have hend : (a + r - 1) + 1 = a + r := by omega
      rw [← hend]
      rw [Finset.sum_Icc_succ_top
        (show a ≤ (a + r - 1) + 1 by omega)]
      rw [ih]

/-- Concatenate two adjacent inclusive intervals in a finite sum. -/
private theorem weightedTop_sum_Icc_concat
    (a b m : ℕ) (hab : a ≤ b) (f : ℕ → ℤ) :
    (∑ x ∈ Finset.Icc a b, f x) +
        (∑ x ∈ Finset.Icc (b + 1) (b + m), f x) =
      ∑ x ∈ Finset.Icc a (b + m), f x := by
  induction m with
  | zero =>
      simp
  | succ m ih =>
      by_cases hm : m = 0
      · subst m
        calc
          (∑ x ∈ Finset.Icc a b, f x) +
              (∑ x ∈ Finset.Icc (b + 1) (b + 1), f x) =
            (∑ x ∈ Finset.Icc a b, f x) + f (b + 1) := by simp
          _ = ∑ x ∈ Finset.Icc a (b + 1), f x := by
            rw [Finset.sum_Icc_succ_top (by omega : a ≤ b + 1)]
      · have hsecond :
            (∑ x ∈ Finset.Icc (b + 1) (b + (m + 1)), f x) =
              (∑ x ∈ Finset.Icc (b + 1) (b + m), f x) + f (b + m + 1) := by
          change
            (∑ x ∈ Finset.Icc (b + 1) ((b + m) + 1), f x) =
              (∑ x ∈ Finset.Icc (b + 1) (b + m), f x) + f ((b + m) + 1)
          exact Finset.sum_Icc_succ_top (by omega : b + 1 ≤ b + m + 1) f
        have hlast :
            (∑ x ∈ Finset.Icc a (b + (m + 1)), f x) =
              (∑ x ∈ Finset.Icc a (b + m), f x) + f (b + m + 1) := by
          change
            (∑ x ∈ Finset.Icc a ((b + m) + 1), f x) =
              (∑ x ∈ Finset.Icc a (b + m), f x) + f ((b + m) + 1)
          exact Finset.sum_Icc_succ_top (by omega : a ≤ b + m + 1) f
        calc
          (∑ x ∈ Finset.Icc a b, f x) +
              (∑ x ∈ Finset.Icc (b + 1) (b + (m + 1)), f x) =
            (∑ x ∈ Finset.Icc a b, f x) +
              ((∑ x ∈ Finset.Icc (b + 1) (b + m), f x) + f (b + m + 1)) := by
                rw [hsecond]
          _ = (∑ x ∈ Finset.Icc a b, f x) +
                (∑ x ∈ Finset.Icc (b + 1) (b + m), f x) +
                f (b + m + 1) := by ring
          _ = (∑ x ∈ Finset.Icc a (b + m), f x) +
                f (b + m + 1) := by rw [ih]
          _ = ∑ x ∈ Finset.Icc a (b + (m + 1)), f x := by
                rw [hlast]

/-- Adding a zero endpoint does not change an inclusive interval sum. -/
private theorem weightedTop_sum_Icc_add_last
    (a b : ℕ) (hab : a ≤ b) (hb : 0 < b)
    (f : ℕ → ℤ) (hfb : f b = 0) :
    (∑ x ∈ Finset.Icc a (b - 1), f x) =
      ∑ x ∈ Finset.Icc a b, f x := by
  by_cases heq : a = b
  · subst b
    have he : Finset.Icc a (a - 1) = ∅ := by
      ext x
      simp [Finset.mem_Icc]
      omega
    simp [he, hfb]
  · have hpre : a ≤ b - 1 := by omega
    have hsucc : b - 1 + 1 = b := Nat.sub_add_cancel (by omega)
    have hsum :
        (∑ x ∈ Finset.Icc a b, f x) =
          (∑ x ∈ Finset.Icc a (b - 1), f x) + f b := by
      have hsum' := Finset.sum_Icc_succ_top
        (show a ≤ (b - 1) + 1 by omega) (f := f)
      simpa [hsucc] using hsum'
    rw [hsum, hfb, add_zero]



/--
The initial S2 triangle and the final S3 tails partition the entire
hyperbola region between xMin and xMax.  The hypotheses isolate the
geometric facts: yMin is the last height at xMax, and the diagonal
lower edge stays below the hyperbola throughout the interval.
-/
theorem weightedS2_add_weightedS3_eq_middleColumns
    (n xMin xMax yMin : ℕ)
    (hxMin : 0 < xMin)
    (hxRange : xMin ≤ xMax)
    (hyMin : yMin = n / xMax)
    (hline : ∀ x ∈ Finset.Icc xMin xMax,
      yMin + xMax - x ≤ n / x) :
    weightedS2 n xMin xMax yMin +
        weightedS3 n xMin xMax 1 yMin =
      ∑ x ∈ Finset.Icc xMin xMax,
        ∑ y ∈ Finset.Icc (1 : ℕ) (n / x),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  classical
  let r : ℕ := xMax - xMin + 1
  let ell : ℕ → ℕ := fun x => yMin + xMax - x
  let wt : ℕ → ℕ → ℤ := fun x y =>
    (n : ℤ) + 1 - (x : ℤ) * (y : ℤ)
  let head : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (1 : ℕ) (ell x), wt x y
  let tail : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (ell x + 1) (n / x), wt x y
  let full : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (1 : ℕ) (n / x), wt x y

  have hrEnd : xMin + r - 1 = xMax := by
    dsimp [r]
    omega

  have hS2 :
      weightedS2 n xMin xMax yMin =
        ∑ x ∈ Finset.Icc xMin xMax, head x := by
    rw [weightedS2_eq_diagonalSum n xMin xMax yMin hxRange]
    calc
      (∑ k ∈ Finset.range r,
        ∑ y ∈ Finset.Icc (1 : ℕ) (yMin + r - 1 - k), wt (xMin + k) y) =
        ∑ k ∈ Finset.range r, head (xMin + k) := by
          apply Finset.sum_congr rfl
          intro k hk
          have hklt : k < r := Finset.mem_range.mp hk
          have hkbound : k ≤ xMax - xMin := by
            dsimp [r] at hklt
            omega
          have hupper :
              yMin + r - 1 - k = ell (xMin + k) := by
            dsimp [ell, r]
            omega
          simp [head, hupper, wt]
      _ = ∑ x ∈ Finset.Icc xMin (xMin + r - 1), head x :=
        weightedTop_sum_range_shift xMin r hxMin head
      _ = ∑ x ∈ Finset.Icc xMin xMax, head x := by
        rw [hrEnd]

  have hS3short :
      weightedS3 n xMin xMax 1 yMin =
        ∑ x ∈ Finset.Icc xMin (xMax - 1), tail x := by
    rw [weightedS3_eq_nestedSum]
    apply Finset.sum_congr rfl
    intro x hx
    rcases Finset.mem_Icc.mp hx with ⟨hxlo, hxhi⟩
    have hxle : x ≤ xMax := by omega
    have hlower :
        1 * (xMax - x) + yMin + 1 = ell x + 1 := by
      have hsub : xMax - x + x = xMax :=
        Nat.sub_add_cancel hxle
      dsimp [ell]
      omega
    simp only [tail, wt]
    rw [hlower]

  have htailEnd : tail xMax = 0 := by
    have hell : ell xMax = yMin := by
      dsimp [ell]
      omega
    simp only [tail]
    rw [show n / xMax = yMin by exact hyMin.symm]
    rw [hell]
    have hEmpty : Finset.Icc (yMin + 1) yMin = ∅ := by
      ext y
      simp [Finset.mem_Icc]
    simp [wt, hEmpty]

  have hS3 :
      weightedS3 n xMin xMax 1 yMin =
        ∑ x ∈ Finset.Icc xMin xMax, tail x := by
    calc
      weightedS3 n xMin xMax 1 yMin =
          ∑ x ∈ Finset.Icc xMin (xMax - 1), tail x := hS3short
      _ = ∑ x ∈ Finset.Icc xMin xMax, tail x :=
        weightedTop_sum_Icc_add_last xMin xMax (by omega) (by omega)
          tail htailEnd

  have hcolumns : ∀ x ∈ Finset.Icc xMin xMax,
      head x + tail x = full x := by
    intro x hx
    have hellLe : ell x ≤ n / x := by
      simpa [ell] using hline x hx
    by_cases hzero : ell x = 0
    · have hzero' : yMin + xMax - x = 0 := by
        simpa [ell] using hzero
      have hxle : x ≤ xMax := (Finset.mem_Icc.mp hx).2
      have hy0 : yMin = 0 := by omega
      have hxMax : x = xMax := by omega
      have hqzero : n / x = 0 := by
        rw [hxMax, ← hyMin]
        exact hy0
      have hqzeroCast : ((n / x : ℕ) : ℤ) = 0 := by
        exact_mod_cast hqzero
      have hqzeroZ : (n : ℤ) / (x : ℤ) = 0 := by
        simpa only [Int.natCast_div] using hqzeroCast
      simp [head, tail, full, wt, ell, hzero, hqzero, hqzeroZ]
    · have hellPos : 1 ≤ ell x := by omega
      have hconcat :=
        weightedTop_sum_Icc_concat 1 (ell x) (n / x - ell x)
          hellPos (wt x)
      have hEnd : ell x + (n / x - ell x) = n / x :=
        Nat.add_sub_of_le hellLe
      rw [hEnd] at hconcat
      simpa [head, tail, full] using hconcat

  calc
    weightedS2 n xMin xMax yMin +
        weightedS3 n xMin xMax 1 yMin =
      (∑ x ∈ Finset.Icc xMin xMax, head x) +
        (∑ x ∈ Finset.Icc xMin xMax, tail x) := by rw [hS2, hS3]
    _ = ∑ x ∈ Finset.Icc xMin xMax, (head x + tail x) := by
      rw [← Finset.sum_add_distrib]
    _ = ∑ x ∈ Finset.Icc xMin xMax, full x := by
      apply Finset.sum_congr rfl
      intro x hx
      exact hcolumns x hx
    _ = ∑ x ∈ Finset.Icc xMin xMax,
          ∑ y ∈ Finset.Icc (1 : ℕ) (n / x),
            ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
      rfl



/--
Combining S1 with the middle S2/S3 decomposition gives the exact weighted
sum over the complete half-hyperbola region 1 ≤ x ≤ xMax.
-/
theorem weightedS1_add_weightedS2_add_weightedS3_eq_halfRegion
    (n xMin xMax yMin : ℕ)
    (hxMin : 1 ≤ xMin)
    (hxRange : xMin ≤ xMax)
    (hyMin : yMin = n / xMax)
    (hline : ∀ x ∈ Finset.Icc xMin xMax,
      yMin + xMax - x ≤ n / x) :
    weightedS1 n xMin + weightedS2 n xMin xMax yMin +
        weightedS3 n xMin xMax 1 yMin =
      ∑ x ∈ Finset.Icc (1 : ℕ) xMax,
        ∑ y ∈ Finset.Icc (1 : ℕ) (n / x),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  classical
  let full : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (1 : ℕ) (n / x),
      ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))
  have hS1 :
      weightedS1 n xMin =
        ∑ x ∈ Finset.Icc (1 : ℕ) (xMin - 1), full x := by
    rw [weightedS1_eq_nestedSum]
  have hMiddle :=
    weightedS2_add_weightedS3_eq_middleColumns
      n xMin xMax yMin (by omega) hxRange hyMin hline
  by_cases hEq : xMin = 1
  · subst xMin
    have hzero : weightedS1 n 1 = 0 := by
      simp [weightedS1]
    simpa [full, hzero] using hMiddle
  · have hsmall : 1 < xMin := by omega
    have hstart : (xMin - 1) + 1 = xMin :=
      Nat.sub_add_cancel (by omega)
    have hend : (xMin - 1) + (xMax - (xMin - 1)) = xMax := by
      omega
    have hconcat :=
      weightedTop_sum_Icc_concat 1 (xMin - 1)
        (xMax - (xMin - 1)) (by omega) full
    rw [hstart, hend] at hconcat
    calc
      (weightedS1 n xMin + weightedS2 n xMin xMax yMin) +
          weightedS3 n xMin xMax 1 yMin =
        weightedS1 n xMin +
          (weightedS2 n xMin xMax yMin +
            weightedS3 n xMin xMax 1 yMin) := by
              exact add_assoc _ _ _
      _ = (∑ x ∈ Finset.Icc 1 (xMin - 1), full x) +
            (∑ x ∈ Finset.Icc xMin xMax, full x) := by
              rw [hS1, hMiddle]
      _ = ∑ x ∈ Finset.Icc 1 xMax, full x := hconcat
      _ = ∑ x ∈ Finset.Icc (1 : ℕ) xMax,
            ∑ y ∈ Finset.Icc (1 : ℕ) (n / x),
              ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
            rfl



/--
The initial diagonal lower edge lies below the hyperbola whenever
x ≤ xMax ≤ yMin and xMax*yMin ≤ n.
-/
theorem weightedTop_diagonalLine_le_quotient
    (n xMax yMin x : ℕ)
    (hx : 0 < x)
    (hxMax : x ≤ xMax)
    (hroot : xMax ≤ yMin)
    (hyMin : yMin = n / xMax) :
    yMin + xMax - x ≤ n / x := by
  have hline : yMin + xMax - x = yMin + (xMax - x) := by omega
  have hXsub : (xMax - x) + x = xMax :=
    Nat.sub_add_cancel hxMax
  have hYsub : (yMin - x) + x =
      yMin := Nat.sub_add_cancel (le_trans hxMax hroot)
  have hnonneg : 0 ≤ (xMax - x) * (yMin - x) := by positivity
  have hprod : x * (yMin + xMax - x) ≤ xMax * yMin := by
    rw [hline]
    nlinarith [hXsub, hYsub, hnonneg]
  have htop : xMax * yMin ≤ n := by
    rw [hyMin]
    have hdiv := Nat.div_mul_le_self n xMax
    nlinarith
  have hmul : (yMin + xMax - x) * x ≤ n := by
    nlinarith
  exact (Nat.le_div_iff_mul_le hx).2 hmul

/-- The square-root endpoint is no larger than its quotient height. -/
theorem weightedTop_sqrt_le_quotient (n : ℕ) (hn : 0 < n) :
    Nat.sqrt n ≤ n / Nat.sqrt n := by
  have hs : 0 < Nat.sqrt n := Nat.sqrt_pos.mpr hn
  have hsq : Nat.sqrt n * Nat.sqrt n ≤ n := Nat.sqrt_le n
  exact (Nat.le_div_iff_mul_le hs).2 hsq

/--
For the natural choice xMax=⌊√n⌋ and yMin=⌊n/xMax⌋, the diagonal
lower edge condition required by the S1/S2/S3 decomposition is automatic.
-/
theorem weightedS1_add_weightedS2_add_weightedS3_eq_sqrtHalfRegion
    (n xMin : ℕ) (hn : 0 < n) (hxMin : 1 ≤ xMin)
    (hxMinMax : xMin ≤ Nat.sqrt n) :
    weightedS1 n xMin +
        weightedS2 n xMin (Nat.sqrt n) (n / Nat.sqrt n) +
        weightedS3 n xMin (Nat.sqrt n) 1 (n / Nat.sqrt n) =
      ∑ x ∈ Finset.Icc (1 : ℕ) (Nat.sqrt n),
        ∑ y ∈ Finset.Icc (1 : ℕ) (n / x),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  have hroot : Nat.sqrt n ≤ n / Nat.sqrt n :=
    weightedTop_sqrt_le_quotient n hn
  exact weightedS1_add_weightedS2_add_weightedS3_eq_halfRegion
    n xMin (Nat.sqrt n) (n / Nat.sqrt n) hxMin hxMinMax rfl
    (fun x hx => weightedTop_diagonalLine_le_quotient n
      (Nat.sqrt n) (n / Nat.sqrt n) x
      (by
        have hxMinPos : 0 < xMin := by omega
        exact Nat.lt_of_lt_of_le hxMinPos (Finset.mem_Icc.mp hx).1)
      (Finset.mem_Icc.mp hx).2 hroot rfl)

/-- The diagonal-square weight removed when reflecting the half-region. -/
def weightedDiagonalSquare (n : ℕ) : ℤ :=
  let m := Nat.sqrt n
  let tri : ℤ := ((m * (m + 1) / 2 : ℕ) : ℤ)
  (m : ℤ) * (m : ℤ) * ((n : ℤ) + 1) - tri ^ 2

/-- The overlap of the half-hyperbola with its reflection is the square box. -/
theorem weightedDiagonalSquare_eq_squareBoxSum (n : ℕ) :
    weightedDiagonalSquare n =
      ∑ x ∈ Finset.Icc (1 : ℕ) (Nat.sqrt n),
        ∑ y ∈ Finset.Icc (1 : ℕ) (Nat.sqrt n),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  classical
  let m : ℕ := Nat.sqrt n
  let P : ℤ := (weightedP1 m 0 : ℤ)
  let tri : ℕ := m * (m + 1) / 2
  have hconst := weightedTop_sum_Icc_one_const m ((n : ℤ) + 1)
  have hP :
      P = ∑ y ∈ Finset.Icc (1 : ℕ) m, (y : ℤ) := by
    simpa [P] using (weightedP1_int_eq_sum m 0)
  have htri :
      (tri : ℤ) = P := by
    have htwo := weightedTop_two_mul_p1_zero m
    have hprod :
        ((m * (m + 1) : ℕ) : ℤ) = 2 * P := by
      simpa [P, Nat.cast_mul, Nat.cast_add] using htwo.symm
    exact weightedTop_natdiv_cast (m * (m + 1)) 2 P (by norm_num) hprod
  have hrow (x : ℕ) :
      (∑ y ∈ Finset.Icc (1 : ℕ) m,
        (((n : ℤ) + 1) - (x : ℤ) * (y : ℤ))) =
        (m : ℤ) * ((n : ℤ) + 1) - (x : ℤ) * P := by
    calc
      (∑ y ∈ Finset.Icc (1 : ℕ) m,
        (((n : ℤ) + 1) - (x : ℤ) * (y : ℤ))) =
          (∑ _y ∈ Finset.Icc (1 : ℕ) m, ((n : ℤ) + 1)) -
            (x : ℤ) * (∑ y ∈ Finset.Icc (1 : ℕ) m, (y : ℤ)) := by
              simpa only [Finset.sum_sub_distrib, ← Finset.mul_sum]
      _ = (m : ℤ) * ((n : ℤ) + 1) - (x : ℤ) * P := by
            rw [hconst, ← hP]
  have hbox :
      (∑ x ∈ Finset.Icc (1 : ℕ) m,
        ∑ y ∈ Finset.Icc (1 : ℕ) m,
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) =
        (m : ℤ) * (m : ℤ) * ((n : ℤ) + 1) - P ^ 2 := by
    calc
      _ = ∑ x ∈ Finset.Icc (1 : ℕ) m,
            ((m : ℤ) * ((n : ℤ) + 1) - (x : ℤ) * P) := by
              apply Finset.sum_congr rfl
              intro x hx
              exact hrow x
      _ = (∑ _x ∈ Finset.Icc (1 : ℕ) m,
              (m : ℤ) * ((n : ℤ) + 1)) -
            P * (∑ x ∈ Finset.Icc (1 : ℕ) m, (x : ℤ)) := by
              calc
                _ = (∑ _x ∈ Finset.Icc (1 : ℕ) m,
                      (m : ℤ) * ((n : ℤ) + 1)) -
                    (∑ x ∈ Finset.Icc (1 : ℕ) m, (x : ℤ) * P) := by
                      rw [Finset.sum_sub_distrib]
                _ = _ := by
                  congr 1
                  calc
                    (∑ x ∈ Finset.Icc (1 : ℕ) m, (x : ℤ) * P) =
                        ∑ x ∈ Finset.Icc (1 : ℕ) m, P * (x : ℤ) := by
                          apply Finset.sum_congr rfl
                          intro x hx
                          ring
                    _ = P * (∑ x ∈ Finset.Icc (1 : ℕ) m, (x : ℤ)) := by
                          rw [Finset.mul_sum]
      _ = (m : ℤ) * (m : ℤ) * ((n : ℤ) + 1) - P ^ 2 := by
            rw [weightedTop_sum_Icc_one_const, ← hP]
            ring_nf
  have htriCast :
      ((m * (m + 1) / 2 : ℕ) : ℤ) = P := by
    simpa [tri] using htri
  change
    (m : ℤ) * (m : ℤ) * ((n : ℤ) + 1) -
        ((m * (m + 1) / 2 : ℕ) : ℤ) ^ 2 =
      ∑ x ∈ Finset.Icc (1 : ℕ) (Nat.sqrt n),
        ∑ y ∈ Finset.Icc (1 : ℕ) (Nat.sqrt n),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))
  rw [htriCast]
  simpa [m, P] using hbox.symm



/--
A shifted triangular sum can be written column-by-column.  Its u-coordinates
run from d+1 through d+L, and the column at u has v from 1 through d+L+1-u.
-/
private theorem weightedTop_triSum_eq_columns
    (L d : ℕ) (f : ℕ → ℕ → ℤ) :
    triSum L d f =
      ∑ u ∈ Finset.Icc (d + 1) (d + L),
        ∑ v ∈ Finset.Icc (1 : ℕ) (d + L + 1 - u), f u v := by
  unfold triSum
  let col : ℕ → ℤ := fun u =>
    ∑ v ∈ Finset.Icc (1 : ℕ) (d + L + 1 - u), f u v
  calc
    (∑ r ∈ Finset.range L,
      ∑ s ∈ Finset.range (L - r), f (r + 1 + d) (s + 1)) =
      ∑ r ∈ Finset.range L, col (d + 1 + r) := by
        apply Finset.sum_congr rfl
        intro r hr
        have hrl : r < L := Finset.mem_range.mp hr
        have hupper :
            L - r = d + L + 1 - (d + 1 + r) := by omega
        have hinner := weightedTop_sum_range_shift 1 (L - r)
          (by omega) (f (d + 1 + r))
        have hcomm : r + 1 + d = d + 1 + r := by omega
        rw [hcomm]
        simpa [col, hupper, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm]
          using hinner
    _ = ∑ u ∈ Finset.Icc (d + 1) (d + L), col u := by
      have hshift :=
        weightedTop_sum_range_shift (d + 1) L (by omega) col
      have hend : d + 1 + L - 1 = d + L := by omega
      simpa [hend] using hshift


/-- A node's weighted local point is its original product-coordinate weight. -/
theorem weightedNodePoint_eq_originalProduct
    (n : ℕ) (N : Node) (u v : ℕ) :
    weightedPoint n N u v =
      (n : ℤ) + 1 - N.weightedX u v * N.weightedY u v := by
  rw [weightedPoint_eq_weight, Node.H_eq_weightedX_mul_weightedY]


/-- Convert a nested triangular sum to a rectangular sum with an indicator. -/
private theorem weightedTop_sum_range_triangle_filter
    (L : ℕ) (f : ℕ → ℕ → ℤ) :
    (∑ r ∈ Finset.range L, ∑ s ∈ Finset.range (L - r), f r s) =
      ∑ r ∈ Finset.range L, ∑ s ∈ Finset.range L,
        if r + s < L then f r s else 0 := by
  classical
  apply Finset.sum_congr rfl
  intro r hr
  have hrL : r < L := Finset.mem_range.mp hr
  have hset :
      Finset.range (L - r) =
        (Finset.range L).filter (fun s => r + s < L) := by
    ext s
    simp only [Finset.mem_range, Finset.mem_filter]
    omega
  rw [hset, Finset.sum_filter]

/--
A shifted triangular sum is equally the sum by rows.  This is the
symmetry of the index condition r+s<L, not a symmetry of the summand.
-/
private theorem weightedTop_triSum_eq_rows
    (L d : ℕ) (f : ℕ → ℕ → ℤ) :
    triSum L d f =
      ∑ v ∈ Finset.Icc (1 : ℕ) L,
        ∑ u ∈ Finset.Icc (d + 1) (d + L - v + 1),
          f u v := by
  let g : ℕ → ℕ → ℤ := fun r s => f (d + r + 1) (s + 1)
  have hcol := weightedTop_sum_range_triangle_filter L g
  have hrow := weightedTop_sum_range_triangle_filter L
    (fun s r => g r s)
  have hcomm :
      (∑ r ∈ Finset.range L, ∑ s ∈ Finset.range L,
        if r + s < L then g r s else 0) =
      (∑ s ∈ Finset.range L, ∑ r ∈ Finset.range L,
        if s + r < L then g r s else 0) := by
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro s hs
    apply Finset.sum_congr rfl
    intro r hr
    simp [Nat.add_comm]
  have hbase :
      triSum L d f =
      ∑ v ∈ Finset.Icc (1 : ℕ) L,
        ∑ u ∈ Finset.Icc (d + 1) (d + L - v + 1), f u v := by
    calc
      triSum L d f =
          ∑ r ∈ Finset.range L, ∑ s ∈ Finset.range (L-r), g r s := by
            simp [triSum, g, Nat.add_comm, Nat.add_left_comm, Nat.add_assoc]
      _ = ∑ r ∈ Finset.range L, ∑ s ∈ Finset.range L,
            if r+s<L then g r s else 0 := hcol
      _ = ∑ s ∈ Finset.range L, ∑ r ∈ Finset.range L,
            if s+r<L then g r s else 0 := hcomm
      _ = ∑ s ∈ Finset.range L, ∑ r ∈ Finset.range (L-s), g r s := by
            symm
            exact hrow
      _ = ∑ v ∈ Finset.Icc (1 : ℕ) L,
            ∑ r ∈ Finset.range (L - (v - 1)), g r (v - 1) := by
            let H : ℕ → ℤ := fun v =>
              ∑ r ∈ Finset.range (L - (v - 1)), g r (v - 1)
            simpa [H, Nat.add_comm] using
              (weightedTop_sum_range_shift 1 L (by omega) H)
      _ = ∑ v ∈ Finset.Icc (1 : ℕ) L,
            ∑ u ∈ Finset.Icc (d + 1) (d + L - v + 1), f u v := by
            apply Finset.sum_congr rfl
            intro v hv
            have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
            have hvL : v ≤ L := (Finset.mem_Icc.mp hv).2
            have hshift := weightedTop_sum_range_shift
              (d + 1) (L - (v - 1)) (by omega)
              (fun u => f u v)
            have hupper :
                d + 1 + (L - (v - 1)) - 1 = d + L - v + 1 := by
              have hvsub : v - 1 + 1 = v := Nat.sub_add_cancel (by omega)
              omega
            have hshift' :
                (∑ r ∈ Finset.range (L - (v - 1)), f (d + r + 1) v) =
                  ∑ u ∈ Finset.Icc (d + 1) (d + L - v + 1), f u v := by
              calc
                (∑ r ∈ Finset.range (L - (v - 1)), f (d + r + 1) v) =
                    ∑ r ∈ Finset.range (L - (v - 1)), f (d + 1 + r) v := by
                      apply Finset.sum_congr rfl
                      intro r hr
                      congr 1
                      omega
                _ = ∑ u ∈ Finset.Icc (d + 1)
                      (d + 1 + (L - (v - 1)) - 1), f u v := hshift
                _ = _ := by rw [hupper]
            calc
              (∑ r ∈ Finset.range (L - (v - 1)), g r (v - 1)) =
                  ∑ r ∈ Finset.range (L - (v - 1)), f (d + r + 1) v := by
                    apply Finset.sum_congr rfl
                    intro r hr
                    simp [g, Nat.sub_add_cancel hv1]
              _ = _ := hshift'
  exact hbase

/--
The signed triangle formula for polygon N cancels on the common columns:
the remaining region is the disjoint union of a left triangle and a right
triangle in the original local (u,v)-coordinates.
-/
theorem weightedPolygonN_eq_two_triangle_region
    (n : ℕ) (N : Node) (u4 v4 u5 v5 : ℕ)
    (hu5 : 1 ≤ u5)
    (hu5v6 : u5 ≤ u4 + v4) :
    weightedPolygonN n N (polygonNMoments u4 v4 u5 v5) =
      (∑ u ∈ Finset.Icc (1 : ℕ) (u5 - 1),
        ∑ v ∈ Finset.Icc (1 : ℕ) (u4 + v4 - u),
          weightedPoint n N u v) +
      (∑ u ∈ Finset.Icc u5 (u5 + v5 - 1),
        ∑ v ∈ Finset.Icc (1 : ℕ) (u5 + v5 - u),
          weightedPoint n N u v) := by
  let v6 : ℕ := u4 + v4
  let u7 : ℕ := u5 + v5
  let f : ℕ → ℕ → ℤ := fun u v => weightedPoint n N u v
  let col6 : ℕ → ℤ := fun u =>
    ∑ v ∈ Finset.Icc (1 : ℕ) (v6 - u), f u v
  let col7 : ℕ → ℤ := fun u =>
    ∑ v ∈ Finset.Icc (1 : ℕ) (u7 - u), f u v
  have hv6pos : 1 ≤ v6 := by
    dsimp [v6]
    omega
  have hu7pos : 1 ≤ u7 := by
    dsimp [u7]
    omega
  have hu5pos : 1 ≤ u5 := by omega
  have hL0 :
      triSum (v6 - 1) 0 f =
        ∑ u ∈ Finset.Icc (1 : ℕ) (v6 - 1), col6 u := by
    rw [weightedTop_triSum_eq_columns]
    simp [col6, v6, Nat.sub_add_cancel hv6pos]
  have hL1 :
      triSum (v6 - u5) (u5 - 1) f =
        ∑ u ∈ Finset.Icc u5 (v6 - 1), col6 u := by
    rw [weightedTop_triSum_eq_columns]
    have hupper : (u5 - 1) + (v6 - u5) = v6 - 1 := by omega
    have hstart : (u5 - 1) + 1 = u5 :=
      Nat.sub_add_cancel (by omega)
    rw [hstart, hupper]
    simp [col6, v6, Nat.sub_add_cancel hv6pos]
  have hL2 :
      triSum (u7 - u5) (u5 - 1) f =
        ∑ u ∈ Finset.Icc u5 (u7 - 1), col7 u := by
    rw [weightedTop_triSum_eq_columns]
    have hupper : (u5 - 1) + (u7 - u5) = u7 - 1 := by omega
    have hstart : (u5 - 1) + 1 = u5 :=
      Nat.sub_add_cancel (by omega)
    rw [hstart, hupper]
    simp [col7, u7, Nat.sub_add_cancel hu7pos]
  have hsplit :
      (∑ u ∈ Finset.Icc (1 : ℕ) (u5 - 1), col6 u) +
        (∑ u ∈ Finset.Icc u5 (v6 - 1), col6 u) =
      ∑ u ∈ Finset.Icc (1 : ℕ) (v6 - 1), col6 u := by
    by_cases hu5one : u5 = 1
    · subst u5
      simp
    · have hu5m : 1 ≤ u5 - 1 := by omega
      have hstart : (u5 - 1) + 1 = u5 :=
        Nat.sub_add_cancel (by omega)
      have hend : (u5 - 1) + (v6 - u5) = v6 - 1 := by omega
      have h := weightedTop_sum_Icc_concat 1 (u5 - 1) (v6 - u5)
        hu5m col6
      rw [hstart, hend] at h
      exact h
  have hsigned :
      weightedPolygonN n N (polygonNMoments u4 v4 u5 v5) =
        triSum (v6 - 1) 0 f -
          triSum (v6 - u5) (u5 - 1) f +
          triSum (u7 - u5) (u5 - 1) f := by
    simpa [v6, u7, f] using
      weightedPolygonN_eq_signed_triMomentSums n N u4 v4 u5 v5
  rw [hsigned, hL0, hL1, hL2, ← hsplit]
  simp [col6, col7, v6, u7, f]


/-- The two-triangle description of N is a sum of the original product weights. -/
theorem weightedPolygonN_eq_two_triangle_productWeights
    (n : ℕ) (N : Node) (u4 v4 u5 v5 : ℕ)
    (hu5 : 1 ≤ u5)
    (hu5v6 : u5 ≤ u4 + v4) :
    weightedPolygonN n N (polygonNMoments u4 v4 u5 v5) =
      (∑ u ∈ Finset.Icc (1 : ℕ) (u5 - 1),
        ∑ v ∈ Finset.Icc (1 : ℕ) (u4 + v4 - u),
          ((n : ℤ) + 1 - N.weightedX u v * N.weightedY u v)) +
      (∑ u ∈ Finset.Icc u5 (u5 + v5 - 1),
        ∑ v ∈ Finset.Icc (1 : ℕ) (u5 + v5 - u),
          ((n : ℤ) + 1 - N.weightedX u v * N.weightedY u v)) := by
  rw [weightedPolygonN_eq_two_triangle_region n N u4 v4 u5 v5 (by omega) hu5v6]
  simp only [weightedNodePoint_eq_originalProduct]

/-- Six moments of the top-level polygon (M), via signed shifted triangles. -/
def weightedTopMMoments
    (xMin c2 a2 c4 c5 x5 : ℕ) : Moment6 :=
  let L0 := c4 - c2 - xMin
  let L1 := c4 - c2 - x5
  let L2 := c5 - c2 - x5
  let d := x5 - xMin
  Moment6.add (Moment6.sub (triMoments L0 0) (triMoments L1 d))
    (triMoments L2 d)

/-- The local weighted point in the affine coordinates of the top polygon. -/
def weightedTopPoint (n xMin c2 a2 u v : ℕ) : ℤ :=
  let r0 : ℤ := (xMin : ℤ) - 1
  let s0 : ℤ := (c2 : ℤ) - (a2 : ℤ) * r0
  (n : ℤ) + 1 -
    (r0 + (u : ℤ)) * (s0 - (a2 : ℤ) * (u : ℤ) + (v : ℤ))



/-- First original coordinate in the affine coordinates of the top polygon. -/
def weightedTopX (xMin u : ℕ) : ℤ :=
  (xMin : ℤ) - 1 + (u : ℤ)

/-- Second original coordinate in the affine coordinates of the top polygon. -/
def weightedTopY (xMin c2 a2 u v : ℕ) : ℤ :=
  (c2 : ℤ) - (a2 : ℤ) * ((xMin : ℤ) - 1) -
    (a2 : ℤ) * (u : ℤ) + (v : ℤ)


/--
For the top-loop Farey basis ((a₂+1,1),(a₂,1)), the first original
coordinate is c₁-c₂+u-v.
-/
theorem weightedTopNode_weightedX
    (N : Node) (hb1 : N.F.b1 = 1) (hb2 : N.F.b2 = 1)
    (u v : ℕ) :
    N.weightedX u v =
      (N.c1 : ℤ) - (N.c2 : ℤ) + (u : ℤ) - (v : ℤ) := by
  simp [Node.weightedX, Node.tt, Node.ss, hb1, hb2]
  ring

/--
The second original coordinate is the height above the old line
y=c₂-a₂x, plus v.
-/
theorem weightedTopNode_weightedY_oldLine
    (N : Node) (ha : N.F.a1 = N.F.a2 + 1)
    (hb1 : N.F.b1 = 1) (hb2 : N.F.b2 = 1)
    (u v : ℕ) :
    N.weightedY u v =
      (N.c2 : ℤ) - (N.F.a2 : ℤ) * N.weightedX u v + (v : ℤ) := by
  have ha' : (N.F.a1 : ℤ) = (N.F.a2 : ℤ) + 1 := by
    exact_mod_cast ha
  simp [Node.weightedX, Node.weightedY, Node.tt, Node.ss, hb1, hb2]
  rw [ha']
  ring

/--
The same second coordinate is the height above the new line
y=c₁-(a₂+1)x, plus u.
-/
theorem weightedTopNode_weightedY_newLine
    (N : Node) (ha : N.F.a1 = N.F.a2 + 1)
    (hb1 : N.F.b1 = 1) (hb2 : N.F.b2 = 1)
    (u v : ℕ) :
    N.weightedY u v =
      (N.c1 : ℤ) - (N.F.a1 : ℤ) * N.weightedX u v + (u : ℤ) := by
  have ha' : (N.F.a1 : ℤ) = (N.F.a2 : ℤ) + 1 := by
    exact_mod_cast ha
  simp [Node.weightedX, Node.weightedY, Node.tt, Node.ss, hb1, hb2]
  rw [ha']
  ring


/--
The top-loop node rectangle maps into the product-coordinate box bounded
by the old/new tangent lines and the two endpoint lines.
-/
theorem weightedTopNode_pointBounds
    (N : Node) (a2 x2 y2 x5 y5 c2 c5 : ℕ)
    (hF1 : N.F.a1 = a2 + 1) (hF2 : N.F.a2 = a2)
    (hB1 : N.F.b1 = 1) (hB2 : N.F.b2 = 1)
    (hC1 : N.c1 = c5) (hC2 : N.c2 = c2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hW : N.w = (a2 + 1) * x2 + y2 - c5)
    (hH : N.h = a2 * x5 + y5 - c2)
    (hWpos : c5 ≤ (a2 + 1) * x2 + y2)
    (hHpos : c2 ≤ a2 * x5 + y5)
    (u v : ℕ)
    (hu : u ∈ Finset.Icc (1 : ℕ) N.w)
    (hv : v ∈ Finset.Icc (1 : ℕ) N.h) :
    let x := N.weightedX u v
    let y := N.weightedY u v
    (x5 : ℤ) + 1 ≤ x ∧
      x ≤ (x2 : ℤ) - 1 ∧
      (c2 : ℤ) - (a2 : ℤ) * x + 1 ≤ y ∧
      y ≤ (a2 : ℤ) * ((x5 : ℤ) - x) + (y5 : ℤ) ∧
      (c5 : ℤ) - ((a2 : ℤ) + 1) * x + 1 ≤ y ∧
      y ≤ ((a2 : ℤ) + 1) * ((x2 : ℤ) - x) + (y2 : ℤ) := by
  dsimp
  have hA : N.F.a1 = N.F.a2 + 1 := by omega
  have hX := weightedTopNode_weightedX N hB1 hB2 u v
  have hYold := weightedTopNode_weightedY_oldLine N hA hB1 hB2 u v
  have hYnew := weightedTopNode_weightedY_newLine N hA hB1 hB2 u v
  have hC1Z : (N.c1 : ℤ) = (c5 : ℤ) := by exact_mod_cast hC1
  have hC2Z : (N.c2 : ℤ) = (c2 : ℤ) := by exact_mod_cast hC2
  have hF1Z : (N.F.a1 : ℤ) = (a2 : ℤ) + 1 := by exact_mod_cast hF1
  have hF2Z : (N.F.a2 : ℤ) = (a2 : ℤ) := by exact_mod_cast hF2
  rw [hF2Z] at hYold
  rw [hF1Z] at hYnew
  have hWZ : (N.w : ℤ) =
      ((a2 : ℤ) + 1) * (x2 : ℤ) + (y2 : ℤ) - (c5 : ℤ) := by
    rw [hW, Nat.cast_sub hWpos]
    push_cast
    ring
  have hHZ : (N.h : ℤ) =
      (a2 : ℤ) * (x5 : ℤ) + (y5 : ℤ) - (c2 : ℤ) := by
    rw [hH, Nat.cast_sub hHpos]
    push_cast
    ring
  have hu1 : (1 : ℤ) ≤ (u : ℤ) := by
    exact_mod_cast (Finset.mem_Icc.mp hu).1
  have huW : (u : ℤ) ≤ (N.w : ℤ) := by
    exact_mod_cast (Finset.mem_Icc.mp hu).2
  have hv1 : (1 : ℤ) ≤ (v : ℤ) := by
    exact_mod_cast (Finset.mem_Icc.mp hv).1
  have hvH : (v : ℤ) ≤ (N.h : ℤ) := by
    exact_mod_cast (Finset.mem_Icc.mp hv).2
  have hxlo :
      (x5 : ℤ) + 1 ≤
        (c5 : ℤ) - (c2 : ℤ) + (u : ℤ) - (v : ℤ) := by
    have heq :
        (c5 : ℤ) - (c2 : ℤ) + 1 - (N.h : ℤ) =
          (x5 : ℤ) + 1 := by
      rw [hHZ, hC2form, hC5form]
      push_cast
      ring
    omega
  have hxhi :
      (c5 : ℤ) - (c2 : ℤ) + (u : ℤ) - (v : ℤ) ≤
        (x2 : ℤ) - 1 := by
    have heq :
        (c5 : ℤ) - (c2 : ℤ) + (N.w : ℤ) - 1 =
          (x2 : ℤ) - 1 := by
      rw [hWZ, hC2form]
      push_cast
      ring
    omega
  have hyOldLo :
      (c2 : ℤ) - (a2 : ℤ) * N.weightedX u v + 1 ≤
        N.weightedY u v := by
    rw [hYold, hC2Z]
    omega
  have hyOldHi :
      N.weightedY u v ≤
        (a2 : ℤ) * ((x5 : ℤ) - N.weightedX u v) + (y5 : ℤ) := by
    rw [hYold, hC2Z]
    have heq :
        (c2 : ℤ) - (a2 : ℤ) * N.weightedX u v + (N.h : ℤ) =
          (a2 : ℤ) * ((x5 : ℤ) - N.weightedX u v) + (y5 : ℤ) := by
      rw [hHZ, hC2form]
      push_cast
      ring
    omega
  have hyNewLo :
      (c5 : ℤ) - ((a2 : ℤ) + 1) * N.weightedX u v + 1 ≤
        N.weightedY u v := by
    rw [hYnew, hC1Z]
    omega
  have hyNewHi :
      N.weightedY u v ≤
        ((a2 : ℤ) + 1) * ((x2 : ℤ) - N.weightedX u v) + (y2 : ℤ) := by
    rw [hYnew, hC1Z]
    have heq :
        (c5 : ℤ) - ((a2 : ℤ) + 1) * N.weightedX u v + (N.w : ℤ) =
          ((a2 : ℤ) + 1) * ((x2 : ℤ) - N.weightedX u v) + (y2 : ℤ) := by
      rw [hWZ, hC5form]
      push_cast
      ring
    omega
  exact ⟨by simpa [hX, hC1Z, hC2Z] using hxlo,
    by simpa [hX, hC1Z, hC2Z] using hxhi,
    hyOldLo, hyOldHi, hyNewLo, hyNewHi⟩



/--
The inverse local coordinates of a top-loop node are explicit affine
functions of the original product coordinates:
u = (a₂+1)x+y-c₁ and v = a₂x+y-c₂.
-/
theorem weightedTopNode_inverseCoordinates
    (N : Node) (a2 : ℕ)
    (hF1 : N.F.a1 = a2 + 1) (hF2 : N.F.a2 = a2)
    (hB1 : N.F.b1 = 1) (hB2 : N.F.b2 = 1)
    (u v : ℕ) :
    (u : ℤ) =
        ((a2 : ℤ) + 1) * N.weightedX u v +
          N.weightedY u v - (N.c1 : ℤ) ∧
      (v : ℤ) =
        (a2 : ℤ) * N.weightedX u v +
          N.weightedY u v - (N.c2 : ℤ) := by
  have hInv1 := (N.weightedCoordinates_inverse u v).1
  have hInv2 := (N.weightedCoordinates_inverse u v).2
  have hF1Z : (N.F.a1 : ℤ) = (a2 : ℤ) + 1 := by exact_mod_cast hF1
  have hF2Z : (N.F.a2 : ℤ) = (a2 : ℤ) := by exact_mod_cast hF2
  have hB1Z : (N.F.b1 : ℤ) = 1 := by exact_mod_cast hB1
  have hB2Z : (N.F.b2 : ℤ) = 1 := by exact_mod_cast hB2
  constructor
  · have htt : N.tt u = (u : ℤ) + (N.c1 : ℤ) := rfl
    rw [hF1Z, hB1Z] at hInv1
    rw [htt] at hInv1
    linarith
  · have hss : N.ss v = (v : ℤ) + (N.c2 : ℤ) := rfl
    rw [hF2Z, hB2Z] at hInv2
    rw [hss] at hInv2
    linarith



/--
Construct the natural local coordinates from the two lower tangent
inequalities.  This isolates the subtraction/cast bookkeeping from the
geometric upper-bound argument.
-/
theorem weightedTopNode_localCoordinates_nat
    (a2 x y c2 c5 : ℕ)
    (hyOldLo : (c2 : ℤ) - (a2 : ℤ) * (x : ℤ) + 1 ≤ (y : ℤ))
    (hyNewLo : (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) + 1 ≤ (y : ℤ)) :
    ∃ u v : ℕ,
      (u : ℤ) = ((a2 : ℤ) + 1) * (x : ℤ) + (y : ℤ) - (c5 : ℤ) ∧
      (v : ℤ) = (a2 : ℤ) * (x : ℤ) + (y : ℤ) - (c2 : ℤ) ∧
      1 ≤ u ∧ 1 ≤ v := by
  have hUsubZ :
      (c5 : ℤ) ≤ ((a2 : ℤ) + 1) * (x : ℤ) + (y : ℤ) := by
    linarith [hyNewLo]
  have hVsubZ :
      (c2 : ℤ) ≤ (a2 : ℤ) * (x : ℤ) + (y : ℤ) := by
    linarith [hyOldLo]
  have hUsub : c5 ≤ (a2 + 1) * x + y := by
    exact_mod_cast hUsubZ
  have hVsub : c2 ≤ a2 * x + y := by
    exact_mod_cast hVsubZ
  let u : ℕ := (a2 + 1) * x + y - c5
  let v : ℕ := a2 * x + y - c2
  have huCast : (u : ℤ) =
      ((a2 : ℤ) + 1) * (x : ℤ) + (y : ℤ) - (c5 : ℤ) := by
    dsimp [u]
    rw [Nat.cast_sub hUsub]
    push_cast
    rfl
  have hvCast : (v : ℤ) =
      (a2 : ℤ) * (x : ℤ) + (y : ℤ) - (c2 : ℤ) := by
    dsimp [v]
    rw [Nat.cast_sub hVsub]
    push_cast
    rfl
  have hu1 : 1 ≤ u := by
    have hz : (1 : ℤ) ≤ (u : ℤ) := by
      rw [huCast]
      linarith [hyNewLo]
    exact_mod_cast hz
  have hv1 : 1 ≤ v := by
    have hz : (1 : ℤ) ≤ (v : ℤ) := by
      rw [hvCast]
      linarith [hyOldLo]
    exact_mod_cast hz
  exact ⟨u, v, huCast, hvCast, hu1, hv1⟩

/--
The upper tangent inequalities place those local coordinates inside the
top-node Farey rectangle.
-/
theorem weightedTopNode_localCoordinate_upperBounds
    (N : Node) (a2 x2 y2 x5 y5 c2 c5 : ℕ)
    (hW : N.w = (a2 + 1) * x2 + y2 - c5)
    (hH : N.h = a2 * x5 + y5 - c2)
    (hWpos : c5 ≤ (a2 + 1) * x2 + y2)
    (hHpos : c2 ≤ a2 * x5 + y5)
    (x y u v : ℕ)
    (huCast : (u : ℤ) =
      ((a2 : ℤ) + 1) * (x : ℤ) + (y : ℤ) - (c5 : ℤ))
    (hvCast : (v : ℤ) =
      (a2 : ℤ) * (x : ℤ) + (y : ℤ) - (c2 : ℤ))
    (hyOldHi : (y : ℤ) ≤
      (a2 : ℤ) * ((x5 : ℤ) - (x : ℤ)) + (y5 : ℤ))
    (hyNewHi : (y : ℤ) ≤
      ((a2 : ℤ) + 1) * ((x2 : ℤ) - (x : ℤ)) + (y2 : ℤ)) :
    u ≤ N.w ∧ v ≤ N.h := by
  have huPlus :
      ((a2 : ℤ) + 1) * (x : ℤ) + (y : ℤ) ≤
        ((a2 : ℤ) + 1) * (x2 : ℤ) + (y2 : ℤ) := by
    calc
      ((a2 : ℤ) + 1) * (x : ℤ) + (y : ℤ) ≤
          ((a2 : ℤ) + 1) * (x : ℤ) +
            (((a2 : ℤ) + 1) * ((x2 : ℤ) - (x : ℤ)) + (y2 : ℤ)) :=
        add_le_add_right hyNewHi _
      _ = ((a2 : ℤ) + 1) * (x2 : ℤ) + (y2 : ℤ) := by ring
  have hvPlus :
      (a2 : ℤ) * (x : ℤ) + (y : ℤ) ≤
        (a2 : ℤ) * (x5 : ℤ) + (y5 : ℤ) := by
    calc
      (a2 : ℤ) * (x : ℤ) + (y : ℤ) ≤
          (a2 : ℤ) * (x : ℤ) +
            ((a2 : ℤ) * ((x5 : ℤ) - (x : ℤ)) + (y5 : ℤ)) :=
        add_le_add_right hyOldHi _
      _ = (a2 : ℤ) * (x5 : ℤ) + (y5 : ℤ) := by ring
  have huwZ : (u : ℤ) ≤ (N.w : ℤ) := by
    rw [huCast, hW, Nat.cast_sub hWpos]
    push_cast
    exact sub_le_sub_right huPlus (c5 : ℤ)
  have hvhZ : (v : ℤ) ≤ (N.h : ℤ) := by
    rw [hvCast, hH, Nat.cast_sub hHpos]
    push_cast
    exact sub_le_sub_right hvPlus (c2 : ℤ)
  exact ⟨by exact_mod_cast huwZ, by exact_mod_cast hvhZ⟩

 /--
The inverse affine-coordinate identities identify the constructed local
coordinates with the prescribed original product coordinates.
-/
theorem weightedTopNode_localCoordinates_map
    (N : Node) (a2 c2 c5 : ℕ)
    (hF1 : N.F.a1 = a2 + 1) (hF2 : N.F.a2 = a2)
    (hB1 : N.F.b1 = 1) (hB2 : N.F.b2 = 1)
    (hC1 : N.c1 = c5) (hC2 : N.c2 = c2)
    (u v x y : ℕ)
    (huCast : (u : ℤ) =
      ((a2 : ℤ) + 1) * (x : ℤ) + (y : ℤ) - (c5 : ℤ))
    (hvCast : (v : ℤ) =
      (a2 : ℤ) * (x : ℤ) + (y : ℤ) - (c2 : ℤ)) :
    N.weightedX u v = (x : ℤ) ∧ N.weightedY u v = (y : ℤ) := by
  have hinv := weightedTopNode_inverseCoordinates N a2 hF1 hF2 hB1 hB2 u v
  have hinvU :
      (u : ℤ) =
        ((a2 : ℤ) + 1) * N.weightedX u v +
          N.weightedY u v - (c5 : ℤ) := by
    simpa [hC1] using hinv.1
  have hinvV :
      (v : ℤ) =
        (a2 : ℤ) * N.weightedX u v +
          N.weightedY u v - (c2 : ℤ) := by
    simpa [hC2] using hinv.2
  have hX : N.weightedX u v = (x : ℤ) := by
    linarith [hinvU, hinvV, huCast, hvCast]
  have hY : N.weightedY u v = (y : ℤ) := by
    rw [hX] at hinvV
    linarith [hinvV, hvCast]
  exact ⟨hX, hY⟩

/--
Membership in the top-node weighted point set follows from rectangle bounds
and the product bound in the original coordinates.
-/
theorem weightedTopNode_mem_weightedPointSet_of_originalCoordinates
    (n : ℕ) (N : Node) (u v x y : ℕ)
    (hu1 : 1 ≤ u) (huw : u ≤ N.w)
    (hv1 : 1 ≤ v) (hvh : v ≤ N.h)
    (hX : N.weightedX u v = (x : ℤ))
    (hY : N.weightedY u v = (y : ℤ))
    (hxy : x * y ≤ n) :
    (u, v) ∈ Node.weightedPointSet n N := by
  unfold Node.weightedPointSet
  apply Finset.mem_filter.mpr
  constructor
  · exact Finset.mem_product.mpr
      ⟨Finset.mem_Icc.mpr ⟨hu1, huw⟩,
        Finset.mem_Icc.mpr ⟨hv1, hvh⟩⟩
  · rw [Node.H_eq_weightedX_mul_weightedY, hX, hY]
    exact_mod_cast hxy

/--
Conversely, every original-coordinate lattice point in the top-node band
comes from a point of the local Farey rectangle.  The lower tangent
inequalities make the inverse coordinates positive, and the upper tangent
inequalities put them inside the rectangle.
-/
theorem weightedTopNode_localCoordinates_of_productBand
    (n : ℕ) (N : Node) (a2 x2 y2 x5 y5 c2 c5 : ℕ)
    (hF1 : N.F.a1 = a2 + 1) (hF2 : N.F.a2 = a2)
    (hB1 : N.F.b1 = 1) (hB2 : N.F.b2 = 1)
    (hC1 : N.c1 = c5) (hC2 : N.c2 = c2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hW : N.w = (a2 + 1) * x2 + y2 - c5)
    (hH : N.h = a2 * x5 + y5 - c2)
    (hWpos : c5 ≤ (a2 + 1) * x2 + y2)
    (hHpos : c2 ≤ a2 * x5 + y5)
    (x y : ℕ)
    (hxlo : (x5 : ℤ) + 1 ≤ (x : ℤ))
    (hxhi : (x : ℤ) ≤ (x2 : ℤ) - 1)
    (hyOldLo : (c2 : ℤ) - (a2 : ℤ) * (x : ℤ) + 1 ≤ (y : ℤ))
    (hyOldHi : (y : ℤ) ≤
      (a2 : ℤ) * ((x5 : ℤ) - (x : ℤ)) + (y5 : ℤ))
    (hyNewLo : (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) + 1 ≤ (y : ℤ))
    (hyNewHi : (y : ℤ) ≤
      ((a2 : ℤ) + 1) * ((x2 : ℤ) - (x : ℤ)) + (y2 : ℤ))
    (hxy : x * y ≤ n) :
    ∃ u v, (u, v) ∈ Node.weightedPointSet n N ∧
      N.weightedX u v = (x : ℤ) ∧ N.weightedY u v = (y : ℤ) := by
  rcases weightedTopNode_localCoordinates_nat a2 x y c2 c5
      hyOldLo hyNewLo with
    ⟨u, v, huCast, hvCast, hu1, hv1⟩
  have hUpper := weightedTopNode_localCoordinate_upperBounds
    N a2 x2 y2 x5 y5 c2 c5 hW hH hWpos hHpos x y u v
    huCast hvCast hyOldHi hyNewHi
  rcases hUpper with ⟨huw, hvh⟩
  have hCoords := weightedTopNode_localCoordinates_map
    N a2 c2 c5 hF1 hF2 hB1 hB2 hC1 hC2 u v x y huCast hvCast
  rcases hCoords with ⟨hX, hY⟩
  have hmem := weightedTopNode_mem_weightedPointSet_of_originalCoordinates
    n N u v x y hu1 huw hv1 hvh hX hY hxy
  exact ⟨u, v, hmem, hX, hY⟩

/--
Every point counted by the top-loop node region lies in the original
product-coordinate band cut out by the old and new tangent lines.
-/
theorem weightedTopNodeRegion_subset_productBand
    (n : ℕ) (N : Node) (a2 x2 y2 x5 y5 c2 c5 : ℕ)
    (hF1 : N.F.a1 = a2 + 1) (hF2 : N.F.a2 = a2)
    (hB1 : N.F.b1 = 1) (hB2 : N.F.b2 = 1)
    (hC1 : N.c1 = c5) (hC2 : N.c2 = c2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hW : N.w = (a2 + 1) * x2 + y2 - c5)
    (hH : N.h = a2 * x5 + y5 - c2)
    (hWpos : c5 ≤ (a2 + 1) * x2 + y2)
    (hHpos : c2 ≤ a2 * x5 + y5) :
    ∀ p ∈ Node.weightedPointSet n N,
      (x5 : ℤ) + 1 ≤ N.weightedX p.1 p.2 ∧
      N.weightedX p.1 p.2 ≤ (x2 : ℤ) - 1 ∧
      (c2 : ℤ) - (a2 : ℤ) * N.weightedX p.1 p.2 + 1 ≤
        N.weightedY p.1 p.2 ∧
      N.weightedY p.1 p.2 ≤
        (a2 : ℤ) * ((x5 : ℤ) - N.weightedX p.1 p.2) + (y5 : ℤ) ∧
      (c5 : ℤ) - ((a2 : ℤ) + 1) * N.weightedX p.1 p.2 + 1 ≤
        N.weightedY p.1 p.2 ∧
      N.weightedY p.1 p.2 ≤
        ((a2 : ℤ) + 1) * ((x2 : ℤ) - N.weightedX p.1 p.2) + (y2 : ℤ) ∧
      N.weightedX p.1 p.2 * N.weightedY p.1 p.2 ≤ (n : ℤ) := by
  intro p hp
  rcases Finset.mem_filter.mp hp with ⟨hbox, hHn⟩
  rcases Finset.mem_product.mp hbox with ⟨hu, hv⟩
  have hbounds := weightedTopNode_pointBounds N a2 x2 y2 x5 y5 c2 c5
    hF1 hF2 hB1 hB2 hC1 hC2 hC2form hC5form hW hH hWpos hHpos
    p.1 p.2 hu hv
  rcases hbounds with ⟨hxlo, hxhi, hyOldLo, hyOldHi, hyNewLo, hyNewHi⟩
  have hprod : N.weightedX p.1 p.2 * N.weightedY p.1 p.2 ≤ (n : ℤ) := by
    rw [← Node.H_eq_weightedX_mul_weightedY]
    exact hHn
  exact ⟨hxlo, hxhi, hyOldLo, hyOldHi, hyNewLo, hyNewHi, hprod⟩


/--
The hyperbola band obtained by imposing only the two lower tangent
inequalities.  Once the quotient-root tangent estimates are available,
the two upper tangent inequalities are automatic from x*y ≤ n.
-/
def weightedTopNodeHyperbolaBand
    (n a2 x2 x5 c2 c5 : ℕ) : Finset (ℤ × ℤ) :=
  ((Finset.Icc ((x5 : ℤ) + 1) ((x2 : ℤ) - 1)) ×ˢ
      Finset.Icc (1 : ℤ) (n : ℤ)).filter
    (fun p =>
      (c2 : ℤ) - (a2 : ℤ) * p.1 + 1 ≤ p.2 ∧
      (c5 : ℤ) - ((a2 : ℤ) + 1) * p.1 + 1 ≤ p.2 ∧
      p.1 * p.2 ≤ (n : ℤ))

/--
The least natural y-coordinate satisfying both lower tangent inequalities
at a fixed x.  The Int.toNat handles the case where the new line lies below
zero; the old line is already nonnegative on the top-node x-range.
-/
def weightedTopNodeHyperbolaLower
    (a2 c2 c5 x : ℕ) : ℕ :=
  (max ((c2 - a2 * x : ℕ) : ℤ)
    ((c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ))).toNat

/--
When the new tangent is above the old one, the maximum lower boundary is
exactly the new tangent.  The strict inequality on x makes the subtraction
in the natural-number expression legitimate.
-/
private theorem weightedTopNodeHyperbolaLower_cast_eq_new
    (a2 c2 c5 x : ℕ) (hOldBound : a2 * x ≤ c2)
    (hx : x < c5 - c2) :
    (weightedTopNodeHyperbolaLower a2 c2 c5 x : ℤ) =
      (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) := by
  have hcx : c2 + x ≤ c5 := by omega
  have hNewBound : a2 * x + x ≤ c5 :=
    (Nat.add_le_add_right hOldBound x).trans hcx
  have hOldCast :
      ((c2 - a2 * x : ℕ) : ℤ) =
        (c2 : ℤ) - (a2 : ℤ) * (x : ℤ) := by
    rw [Nat.cast_sub hOldBound]
    push_cast
    ring
  have hNewNonneg :
      0 ≤ (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) := by
    have hCast :
        ((c5 - (a2 * x + x) : ℕ) : ℤ) =
          (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) := by
      rw [Nat.cast_sub (by omega : a2 * x + x ≤ c5)]
      push_cast
      ring
    rw [← hCast]
    positivity
  have hcmp :
      ((c2 - a2 * x : ℕ) : ℤ) ≤
        (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) := by
    rw [hOldCast]
    have hdiff :
        (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) -
            ((c2 : ℤ) - (a2 : ℤ) * (x : ℤ)) =
          (c5 : ℤ) - (c2 : ℤ) - (x : ℤ) := by ring
    have hcxInt : (c2 : ℤ) + (x : ℤ) ≤ (c5 : ℤ) := by
      exact_mod_cast hcx
    linarith [hdiff, hcxInt]
  unfold weightedTopNodeHyperbolaLower
  rw [max_eq_right hcmp]
  exact Int.toNat_of_nonneg hNewNonneg

/--
Once x reaches the crossing of the two tangent lines, the maximum lower
boundary is the old tangent.
-/
private theorem weightedTopNodeHyperbolaLower_cast_eq_old
    (a2 c2 c5 x : ℕ) (hOldBound : a2 * x ≤ c2)
    (hx : c5 - c2 ≤ x) :
    (weightedTopNodeHyperbolaLower a2 c2 c5 x : ℤ) =
      (c2 : ℤ) - (a2 : ℤ) * (x : ℤ) := by
  have hOldCast :
      ((c2 - a2 * x : ℕ) : ℤ) =
        (c2 : ℤ) - (a2 : ℤ) * (x : ℤ) := by
    rw [Nat.cast_sub hOldBound]
    push_cast
    ring
  have hcmp :
      (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) ≤
        ((c2 - a2 * x : ℕ) : ℤ) := by
    rw [hOldCast]
    have hdiff :
        (c2 : ℤ) - (a2 : ℤ) * (x : ℤ) -
            ((c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ)) =
          (c2 : ℤ) - (c5 : ℤ) + (x : ℤ) := by ring
    have hcxNat : c5 ≤ c2 + x := by omega
    have hcxInt : (c5 : ℤ) ≤ (c2 : ℤ) + (x : ℤ) := by
      exact_mod_cast hcxNat
    linarith [hdiff, hcxInt]
  have hOldNonneg :
      0 ≤ (c2 : ℤ) - (a2 : ℤ) * (x : ℤ) := by
    rw [← hOldCast]
    positivity
  unfold weightedTopNodeHyperbolaLower
  rw [max_eq_left hcmp, hOldCast]
  exact Int.toNat_of_nonneg hOldNonneg

/-- The lower endpoint is exactly the conjunction of the two tangent bounds. -/
private theorem weightedTopNodeHyperbolaLower_spec
    (a2 c2 c5 x y : ℕ) (hOldBound : a2 * x ≤ c2) :
    weightedTopNodeHyperbolaLower a2 c2 c5 x + 1 ≤ y ↔
      c2 - a2 * x + 1 ≤ y ∧
        (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) + 1 ≤ (y : ℤ) := by
  let oldZ : ℤ := ((c2 - a2 * x : ℕ) : ℤ)
  let newZ : ℤ := (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ)
  have hOldCast : oldZ =
      (c2 : ℤ) - (a2 : ℤ) * (x : ℤ) := by
    dsimp [oldZ]
    rw [Nat.cast_sub hOldBound]
    push_cast
    ring
  have hOldPlusCast :
      ((c2 - a2 * x + 1 : ℕ) : ℤ) = oldZ + 1 := by
    dsimp [oldZ]
  have hmaxNonneg : 0 ≤ max oldZ newZ :=
    le_trans (by positivity) (le_max_left oldZ newZ)
  have hLowerCast :
      (weightedTopNodeHyperbolaLower a2 c2 c5 x : ℤ) =
        max oldZ newZ := by
    change ((max oldZ newZ).toNat : ℤ) = max oldZ newZ
    exact Int.toNat_of_nonneg hmaxNonneg
  have hLowerPlusCast :
      ((weightedTopNodeHyperbolaLower a2 c2 c5 x + 1 : ℕ) : ℤ) =
        max oldZ newZ + 1 := by
    rw [Nat.cast_add, hLowerCast]
    rfl
  constructor
  · intro h
    have hMax : max oldZ newZ + 1 ≤ (y : ℤ) := by
      have h' : ((weightedTopNodeHyperbolaLower a2 c2 c5 x + 1 : ℕ) : ℤ) ≤
          (y : ℤ) := by exact_mod_cast h
      rw [hLowerPlusCast] at h'
      exact h'
    constructor
    · have hOld : oldZ + 1 ≤ (y : ℤ) := by
        have hle : oldZ ≤ max oldZ newZ := le_max_left oldZ newZ
        linarith
      have hOld' : ((c2 - a2 * x + 1 : ℕ) : ℤ) ≤ (y : ℤ) := by
        rw [hOldPlusCast]
        exact hOld
      exact_mod_cast hOld'
    · have hle : newZ ≤ max oldZ newZ := le_max_right oldZ newZ
      linarith
  · rintro ⟨hOld, hNew⟩
    have hOldZ : oldZ + 1 ≤ (y : ℤ) := by
      have h' : ((c2 - a2 * x + 1 : ℕ) : ℤ) ≤ (y : ℤ) := by
        exact_mod_cast hOld
      rw [hOldPlusCast] at h'
      exact h'
    have hMax : max oldZ newZ + 1 ≤ (y : ℤ) := by
      have hOld' : oldZ ≤ (y : ℤ) - 1 := by omega
      have hNew' : newZ ≤ (y : ℤ) - 1 := by omega
      have hle := max_le_iff.mpr ⟨hOld', hNew'⟩
      omega
    have hNat : ((weightedTopNodeHyperbolaLower a2 c2 c5 x + 1 : ℕ) : ℤ) ≤
        (y : ℤ) := by
      rw [hLowerPlusCast]
      exact hMax
    exact_mod_cast hNat

/--
At fixed x, the filtered y-column is precisely the interval from the
maximum of the two lower tangent bounds plus one through floor(n/x).
-/
private theorem weightedTopNodeHyperbolaBandNat_column_sum
    (n a2 x c2 c5 : ℕ)
    (hx : 0 < x) (hOldBound : a2 * x ≤ c2) :
    Finset.sum (Finset.Icc (1 : ℕ) n) (fun y : ℕ =>
      if c2 - a2 * x + 1 ≤ y ∧
          (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) + 1 ≤ (y : ℤ) ∧
          x * y ≤ n then
        (n : ℤ) + 1 - (x : ℤ) * (y : ℤ)
      else 0) =
    Finset.sum
      (Finset.Icc
        (weightedTopNodeHyperbolaLower a2 c2 c5 x + 1) (n / x) : Finset ℕ)
      (fun y : ℕ => (n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  classical
  have hset :
      (Finset.Icc (1 : ℕ) n).filter
          (fun y =>
            c2 - a2 * x + 1 ≤ y ∧
              (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) + 1 ≤ (y : ℤ) ∧
              x * y ≤ n) =
        (Finset.Icc (weightedTopNodeHyperbolaLower a2 c2 c5 x + 1)
          (n / x) : Finset ℕ) := by
    ext y
    simp only [Finset.mem_filter, Finset.mem_Icc]
    constructor
    · rintro ⟨⟨hylo, hyhi⟩, hOld, hNew, hxy⟩
      have hLower :=
        (weightedTopNodeHyperbolaLower_spec a2 c2 c5 x y hOldBound).2
          ⟨hOld, hNew⟩
      have hUpper : y ≤ n / x := by
        apply (Nat.le_div_iff_mul_le hx).2
        simpa [Nat.mul_comm] using hxy
      exact ⟨hLower, hUpper⟩
    · rintro ⟨hLower, hUpper⟩
      have hylo : 1 ≤ y := by omega
      have hyhi : y ≤ n := by
        exact le_trans hUpper (Nat.div_le_self n x)
      have hxy : x * y ≤ n := by
        have h := (Nat.le_div_iff_mul_le hx).1 hUpper
        simpa [Nat.mul_comm] using h
      rcases (weightedTopNodeHyperbolaLower_spec a2 c2 c5 x y
        hOldBound).1 hLower with ⟨hOld, hNew⟩
      exact ⟨⟨hylo, hyhi⟩, hOld, hNew, hxy⟩
  rw [← Finset.sum_filter, hset]

/-- The same tangent-band region expressed in natural product coordinates. -/
def weightedTopNodeHyperbolaBandNat
    (n a2 x2 x5 c2 c5 : ℕ) : Finset (ℕ × ℕ) :=
  ((Finset.Icc (x5 + 1) (x2 - 1)) ×ˢ
      Finset.Icc (1 : ℕ) n).filter
    (fun p =>
      c2 - a2 * p.1 + 1 ≤ p.2 ∧
      (c5 : ℤ) - ((a2 : ℤ) + 1) * (p.1 : ℤ) + 1 ≤ (p.2 : ℤ) ∧
      p.1 * p.2 ≤ n)

/--
The product-coordinate band cut out by the two adjacent tangent lines and
the two endpoint lines of a top-loop Farey node.
-/
def weightedTopNodeProductBand
    (n a2 x2 y2 x5 y5 c2 c5 : ℕ) : Finset (ℤ × ℤ) :=
  ((Finset.Icc ((x5 : ℤ) + 1) ((x2 : ℤ) - 1)) ×ˢ
      Finset.Icc (1 : ℤ) (n : ℤ)).filter
    (fun p =>
      (c2 : ℤ) - (a2 : ℤ) * p.1 + 1 ≤ p.2 ∧
      p.2 ≤ (a2 : ℤ) * ((x5 : ℤ) - p.1) + (y5 : ℤ) ∧
      (c5 : ℤ) - ((a2 : ℤ) + 1) * p.1 + 1 ≤ p.2 ∧
      p.2 ≤ ((a2 : ℤ) + 1) * ((x2 : ℤ) - p.1) + (y2 : ℤ) ∧
      p.1 * p.2 ≤ (n : ℤ))

/--
The weighted sum of a top-loop Farey node is exactly the sum of the original
product weights over its tangent band.  The proof is a genuine finite
bijection: local coordinates map into the band, and the inverse affine
coordinates recover every point of the band.
-/
theorem weightedTopNodeRegion_eq_productBandSum
    (n : ℕ) (N : Node) (a2 x2 y2 x5 y5 c2 c5 : ℕ)
    (hF1 : N.F.a1 = a2 + 1) (hF2 : N.F.a2 = a2)
    (hB1 : N.F.b1 = 1) (hB2 : N.F.b2 = 1)
    (hC1 : N.c1 = c5) (hC2 : N.c2 = c2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hW : N.w = (a2 + 1) * x2 + y2 - c5)
    (hH : N.h = a2 * x5 + y5 - c2)
    (hWpos : c5 ≤ (a2 + 1) * x2 + y2)
    (hHpos : c2 ≤ a2 * x5 + y5) :
    Node.weightedRegionSpec n N =
      Finset.sum
        (weightedTopNodeProductBand n a2 x2 y2 x5 y5 c2 c5)
        (fun (p : ℤ × ℤ) => (n : ℤ) + 1 - p.1 * p.2) := by
  classical
  have hC2Z : (c2 : ℤ) =
      (a2 : ℤ) * (x2 : ℤ) + (y2 : ℤ) := by
    exact_mod_cast hC2form
  have hmap :
      ∀ (p : ℕ × ℕ), p ∈ Node.weightedPointSet n N →
        (N.weightedX p.1 p.2, N.weightedY p.1 p.2) ∈
          weightedTopNodeProductBand n a2 x2 y2 x5 y5 c2 c5 := by
    intro p hp
    have hbounds := weightedTopNodeRegion_subset_productBand
        n N a2 x2 y2 x5 y5 c2 c5
        hF1 hF2 hB1 hB2 hC1 hC2 hC2form hC5form
        hW hH hWpos hHpos
    rcases hbounds p hp with
      ⟨hxlo, hxhi, hyOldLo, hyOldHi, hyNewLo, hyNewHi, hprod⟩
    have hxpos : (1 : ℤ) ≤ N.weightedX p.1 p.2 := by
      linarith [hxlo]
    have hdiff : (1 : ℤ) ≤
        (x2 : ℤ) - N.weightedX p.1 p.2 := by
      linarith [hxhi]
    have ha2 : (0 : ℤ) ≤ (a2 : ℤ) := by positivity
    have hdiff0 : (0 : ℤ) ≤
        (x2 : ℤ) - N.weightedX p.1 p.2 := by linarith [hdiff]
    have hprodNonneg : (0 : ℤ) ≤
        (a2 : ℤ) * ((x2 : ℤ) - N.weightedX p.1 p.2) :=
      mul_nonneg ha2 hdiff0
    have hy2 : (0 : ℤ) ≤ (y2 : ℤ) := by positivity
    have hypos : (1 : ℤ) ≤ N.weightedY p.1 p.2 := by
      rw [hC2Z] at hyOldLo
      nlinarith [hprodNonneg]
    have hprodLower :
        N.weightedY p.1 p.2 ≤
          N.weightedX p.1 p.2 * N.weightedY p.1 p.2 := by
      calc
        N.weightedY p.1 p.2 =
            1 * N.weightedY p.1 p.2 := by ring
        _ ≤ N.weightedX p.1 p.2 * N.weightedY p.1 p.2 :=
          mul_le_mul_of_nonneg_right hxpos (by linarith)
    have hyn : N.weightedY p.1 p.2 ≤ (n : ℤ) :=
      hprodLower.trans hprod
    apply Finset.mem_filter.mpr
    refine ⟨Finset.mem_product.mpr
      ⟨Finset.mem_Icc.mpr ⟨hxlo, hxhi⟩,
       Finset.mem_Icc.mpr ⟨hypos, hyn⟩⟩, ?_⟩
    exact ⟨hyOldLo, hyOldHi, hyNewLo, hyNewHi, hprod⟩
  have hinj :
      ∀ (p₁ : ℕ × ℕ) (hp₁ : p₁ ∈ Node.weightedPointSet n N)
        (p₂ : ℕ × ℕ) (hp₂ : p₂ ∈ Node.weightedPointSet n N),
        (N.weightedX p₁.1 p₁.2, N.weightedY p₁.1 p₁.2) =
          (N.weightedX p₂.1 p₂.2, N.weightedY p₂.1 p₂.2) →
            p₁ = p₂ := by
    intro p₁ hp₁ p₂ hp₂ h
    exact Node.weightedCoordinates_injective N h
  have hsurj :
      ∀ (q : ℤ × ℤ),
        q ∈ weightedTopNodeProductBand n a2 x2 y2 x5 y5 c2 c5 →
        ∃ (p : ℕ × ℕ), ∃ (_hp : p ∈ Node.weightedPointSet n N),
          (N.weightedX p.1 p.2, N.weightedY p.1 p.2) = q := by
    intro q hq
    rcases Finset.mem_filter.mp hq with ⟨hqbox, hqcond⟩
    rcases Finset.mem_product.mp hqbox with ⟨hxbox, hybox⟩
    rcases hqcond with
      ⟨hyOldLo, hyOldHi, hyNewLo, hyNewHi, hxyZ⟩
    have hxlo : (x5 : ℤ) + 1 ≤ q.1 :=
      (Finset.mem_Icc.mp hxbox).1
    have hxhi : q.1 ≤ (x2 : ℤ) - 1 :=
      (Finset.mem_Icc.mp hxbox).2
    have hypos : (1 : ℤ) ≤ q.2 :=
      (Finset.mem_Icc.mp hybox).1
    have hyn : q.2 ≤ (n : ℤ) :=
      (Finset.mem_Icc.mp hybox).2
    have hx0 : 0 ≤ q.1 := by omega
    have hy0 : 0 ≤ q.2 := by omega
    let x : ℕ := q.1.toNat
    let y : ℕ := q.2.toNat
    have hxCast : (x : ℤ) = q.1 := by
      exact Int.toNat_of_nonneg hx0
    have hyCast : (y : ℤ) = q.2 := by
      exact Int.toNat_of_nonneg hy0
    have hxlo' : (x5 : ℤ) + 1 ≤ (x : ℤ) := by
      simpa [hxCast] using hxlo
    have hxhi' : (x : ℤ) ≤ (x2 : ℤ) - 1 := by
      simpa [hxCast] using hxhi
    have hyOldLo' :
        (c2 : ℤ) - (a2 : ℤ) * (x : ℤ) + 1 ≤ (y : ℤ) := by
      simpa [hxCast, hyCast] using hyOldLo
    have hyOldHi' :
        (y : ℤ) ≤
          (a2 : ℤ) * ((x5 : ℤ) - (x : ℤ)) + (y5 : ℤ) := by
      simpa [hxCast, hyCast] using hyOldHi
    have hyNewLo' :
        (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) + 1 ≤ (y : ℤ) := by
      simpa [hxCast, hyCast] using hyNewLo
    have hyNewHi' :
        (y : ℤ) ≤
          ((a2 : ℤ) + 1) * ((x2 : ℤ) - (x : ℤ)) + (y2 : ℤ) := by
      simpa [hxCast, hyCast] using hyNewHi
    have hxy : x * y ≤ n := by
      have hxy' : (x : ℤ) * (y : ℤ) ≤ (n : ℤ) := by
        simpa [hxCast, hyCast] using hxyZ
      exact_mod_cast hxy'
    rcases weightedTopNode_localCoordinates_of_productBand
        n N a2 x2 y2 x5 y5 c2 c5
        hF1 hF2 hB1 hB2 hC1 hC2 hC2form hC5form
        hW hH hWpos hHpos x y hxlo' hxhi'
        hyOldLo' hyOldHi' hyNewLo' hyNewHi' hxy with
      ⟨u, v, hmem, hX, hY⟩
    have hXq : N.weightedX u v = q.1 := by
      calc
        N.weightedX u v = (x : ℤ) := hX
        _ = q.1 := hxCast
    have hYq : N.weightedY u v = q.2 := by
      calc
        N.weightedY u v = (y : ℤ) := hY
        _ = q.2 := hyCast
    exact ⟨(u, v), ⟨hmem, Prod.ext hXq hYq⟩⟩
  rw [Node.weightedRegionSpec_eq_originalCoordinates]
  refine Finset.sum_bij
    (fun (p : ℕ × ℕ) (_hp : p ∈ Node.weightedPointSet n N) =>
      (N.weightedX p.1 p.2, N.weightedY p.1 p.2))
    hmap hinj hsurj ?_
  intro p hp
  rfl

/-- The top-polygon local summand is the original product weight n+1-x*y. -/
theorem weightedTopPoint_eq_productWeight
    (n xMin c2 a2 u v : ℕ) :
    weightedTopPoint n xMin c2 a2 u v =
      (n : ℤ) + 1 - weightedTopX xMin u * weightedTopY xMin c2 a2 u v := by
  simp [weightedTopPoint, weightedTopX, weightedTopY]



/--
A shifted triangle in the top affine coordinates is an ordinary lattice
strip in the original coordinates
x = xMin-1+u, y = c2-a2*x+v.
-/
theorem weightedTop_triSum_eq_productStrip
    (n xMin c2 a2 L d : ℕ)
    (hxlo : 0 < xMin + d)
    (hbase : ∀ x ∈ Finset.Icc (xMin + d) (xMin + d + L - 1),
      a2 * x ≤ c2) :
    triSum L d
        (fun u v => weightedTopPoint n xMin c2 a2 u v) =
      ∑ x ∈ Finset.Icc (xMin + d) (xMin + d + L - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (xMin + d + L - x)),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  classical
  let xlo : ℕ := xMin + d
  let B : ℕ → ℕ := fun x => c2 - a2 * x
  let strip : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (B x + 1) (B x + (xlo + L - x)),
      ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))
  have hxlo' : 0 < xlo := by simpa [xlo] using hxlo
  have hupper (r : ℕ) (hr : r < L) :
      xlo + r ≤ xlo + L - 1 := by omega
  calc
    triSum L d (fun u v => weightedTopPoint n xMin c2 a2 u v) =
      ∑ r ∈ Finset.range L,
        strip (xlo + r) := by
          unfold triSum
          apply Finset.sum_congr rfl
          intro r hr
          have hxmem : xlo + r ∈ Finset.Icc xlo (xlo + L - 1) := by
            simp only [Finset.mem_Icc]
            constructor
            · omega
            · exact hupper r (Finset.mem_range.mp hr)
          have hbase_x := hbase (xlo + r) hxmem
          have hbcast :
              (B (xlo + r) : ℤ) =
                (c2 : ℤ) - (a2 : ℤ) * ((xlo + r : ℕ) : ℤ) := by
            dsimp [B]
            rw [Nat.cast_sub hbase_x]
            push_cast
            ring
          have hX :
              weightedTopX xMin (r + 1 + d) = (xlo + r : ℕ) := by
            simp [weightedTopX, xlo]
            push_cast
            ring
          have hY (v : ℕ) :
              weightedTopY xMin c2 a2 (r + 1 + d) v =
                (B (xlo + r) + v : ℕ) := by
            simp only [weightedTopY, Nat.cast_add]
            push_cast
            rw [hbcast]
            dsimp [xlo]
            ring
          have hpoint (v : ℕ) :
              weightedTopPoint n xMin c2 a2 (r + 1 + d) v =
                (n : ℤ) + 1 -
                  ((xlo + r : ℕ) : ℤ) *
                    ((B (xlo + r) + v : ℕ) : ℤ) := by
            rw [weightedTopPoint_eq_productWeight, hX, hY]
          have hinner :
              (∑ s ∈ Finset.range (L - r),
                weightedTopPoint n xMin c2 a2 (r + 1 + d) (s + 1)) =
              strip (xlo + r) := by
            calc
              _ = ∑ v ∈ Finset.Icc (1 : ℕ) (L - r),
                    weightedTopPoint n xMin c2 a2 (r + 1 + d) v := by
                simpa [Nat.add_comm] using
                  (weightedTop_sum_range_shift 1 (L - r) (by omega)
                    (fun v => weightedTopPoint n xMin c2 a2 (r + 1 + d) v))
              _ = ∑ v ∈ Finset.Icc (1 : ℕ) (L - r),
                    ((n : ℤ) + 1 -
                      ((xlo + r : ℕ) : ℤ) *
                        ((B (xlo + r) + v : ℕ) : ℤ)) := by
                  apply Finset.sum_congr rfl
                  intro v hv
                  exact hpoint v
              _ = ∑ y ∈ Finset.Icc (B (xlo + r) + 1)
                    (B (xlo + r) + (L - r)),
                    ((n : ℤ) + 1 -
                      ((xlo + r : ℕ) : ℤ) * (y : ℤ)) :=
                  (weightedTop_sum_Icc_shift (B (xlo + r)) (L - r)
                    (fun y => (n : ℤ) + 1 -
                      ((xlo + r : ℕ) : ℤ) * (y : ℤ))).symm
              _ = strip (xlo + r) := by
                  dsimp [strip]
                  have hlen : xlo + L - (xlo + r) = L - r := by omega
                  rw [hlen]
          simpa using hinner
    _ = ∑ x ∈ Finset.Icc xlo (xlo + L - 1), strip x :=
      weightedTop_sum_range_shift xlo L hxlo' strip
    _ = ∑ x ∈ Finset.Icc (xMin + d) (xMin + d + L - 1),
          ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
              (c2 - a2 * x + (xMin + d + L - x)),
            ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
      simp [strip, B, xlo]


/-- Replace the affine point weights by their product-coordinate expression
inside any shifted-triangle sum. -/
private theorem weightedTopPoint_triSum_eq
    (n xMin c2 a2 L d : ℕ) :
    triSum L d (fun u v => weightedTopPoint n xMin c2 a2 u v) =
      triSum L d (fun u v =>
        (n : ℤ) + 1 - weightedTopX xMin u * weightedTopY xMin c2 a2 u v) := by
  apply congrArg (triSum L d)
  funext u v
  exact weightedTopPoint_eq_productWeight n xMin c2 a2 u v

/-- Apply the top-polygon quadratic weight to an arbitrary six-moment tuple. -/
def weightedTopMomentValue
    (n xMin c2 a2 : ℕ) (M : Moment6) : ℤ :=
  let r0 : ℤ := (xMin : ℤ) - 1
  let s0 : ℤ := (c2 : ℤ) - (a2 : ℤ) * r0
  (((n : ℤ) + 1 - r0 * s0) * M.m00) +
    ((a2 : ℤ) * r0 - s0) * M.m10 -
      r0 * M.m01 + (a2 : ℤ) * M.m20 - M.m11

/--
The top-level weighted polygon contribution weighted_top_M.
The moment expansion is performed in ℤ, matching Python's signed
intermediate arithmetic.
-/
def weightedTopM (n xMin c2 a2 c4 c5 x5 : ℕ) : ℤ :=
  weightedTopMomentValue n xMin c2 a2
    (weightedTopMMoments xMin c2 a2 c4 c5 x5)

/-- weightedTopMomentValue is additive in its six-moment input. -/
theorem weightedTopMomentValue_add
    (n xMin c2 a2 : ℕ) (M M' : Moment6) :
    weightedTopMomentValue n xMin c2 a2 (Moment6.add M M') =
      weightedTopMomentValue n xMin c2 a2 M +
        weightedTopMomentValue n xMin c2 a2 M' := by
  simp [weightedTopMomentValue, Moment6.add]
  ring

/-- weightedTopMomentValue is subtractive in its six-moment input. -/
theorem weightedTopMomentValue_sub
    (n xMin c2 a2 : ℕ) (M M' : Moment6) :
    weightedTopMomentValue n xMin c2 a2 (Moment6.sub M M') =
      weightedTopMomentValue n xMin c2 a2 M -
        weightedTopMomentValue n xMin c2 a2 M' := by
  simp [weightedTopMomentValue, Moment6.sub]
  ring

/--
The top moment functional on a literal shifted triangle is the exact
nested sum of the original weighted points in that triangle.
-/
theorem weightedTopMomentValue_eq_triMomentSums
    (n xMin c2 a2 L d : ℕ) :
    weightedTopMomentValue n xMin c2 a2 (triMomentSums L d) =
      triSum L d (fun u v => weightedTopPoint n xMin c2 a2 u v) := by
  let r0 : ℤ := (xMin : ℤ) - 1
  let s0 : ℤ := (c2 : ℤ) - (a2 : ℤ) * r0
  let A : ℤ := (n : ℤ) + 1 - r0 * s0
  let B : ℤ := (a2 : ℤ) * r0 - s0
  let C : ℤ := -r0
  let D : ℤ := a2
  have hpoint (u v : ℕ) :
      weightedTopPoint n xMin c2 a2 u v =
        A * (1 : ℤ) + B * (u : ℤ) + C * (v : ℤ) +
          D * (u : ℤ) ^ 2 + (-1 : ℤ) * ((u : ℤ) * (v : ℤ)) +
          (0 : ℤ) * (v : ℤ) ^ 2 := by
    simp [weightedTopPoint, A, B, C, D, r0, s0]
    ring_nf
  calc
    weightedTopMomentValue n xMin c2 a2 (triMomentSums L d) =
        A * triSum L d (fun _ _ => (1 : ℤ)) +
          B * triSum L d (fun u _ => (u : ℤ)) +
          C * triSum L d (fun _ v => (v : ℤ)) +
          D * triSum L d (fun u _ => (u : ℤ) ^ 2) -
          triSum L d (fun u v => (u : ℤ) * (v : ℤ)) := by
      simp [weightedTopMomentValue, triMomentSums, A, B, C, D, r0, s0]
      ring
    _ = triSum L d (fun u v =>
          A * (1 : ℤ) + B * (u : ℤ) + C * (v : ℤ) +
            D * (u : ℤ) ^ 2 + (-1 : ℤ) * ((u : ℤ) * (v : ℤ)) +
            (0 : ℤ) * (v : ℤ) ^ 2) := by
      calc
        A * triSum L d (fun _ _ => (1 : ℤ)) +
            B * triSum L d (fun u _ => (u : ℤ)) +
            C * triSum L d (fun _ v => (v : ℤ)) +
            D * triSum L d (fun u _ => (u : ℤ) ^ 2) -
            triSum L d (fun u v => (u : ℤ) * (v : ℤ)) =
          A * triSum L d (fun _ _ => (1 : ℤ)) +
            B * triSum L d (fun u _ => (u : ℤ)) +
            C * triSum L d (fun _ v => (v : ℤ)) +
            D * triSum L d (fun u _ => (u : ℤ) ^ 2) +
            (-1 : ℤ) * triSum L d (fun u v => (u : ℤ) * (v : ℤ)) +
            (0 : ℤ) * triSum L d (fun _ v => (v : ℤ) ^ 2) := by ring
        _ = triSum L d (fun u v =>
              A * (1 : ℤ) + B * (u : ℤ) + C * (v : ℤ) +
                D * (u : ℤ) ^ 2 + (-1 : ℤ) * ((u : ℤ) * (v : ℤ)) +
                (0 : ℤ) * (v : ℤ) ^ 2) :=
          (triSum_quadratic L d A B C D (-1) 0).symm
    _ = triSum L d (fun u v => weightedTopPoint n xMin c2 a2 u v) := by
      apply congrArg (triSum L d)
      funext u v
      exact (hpoint u v).symm

/-- The top moment tuple is the signed sum of the three shifted triangles. -/
theorem weightedTopMMoments_eq_signed_triMomentSums
    (xMin c2 a2 c4 c5 x5 : ℕ) :
    weightedTopMMoments xMin c2 a2 c4 c5 x5 =
      Moment6.add
        (Moment6.sub
          (triMomentSums (c4 - c2 - xMin) 0)
          (triMomentSums (c4 - c2 - x5) (x5 - xMin)))
        (triMomentSums (c5 - c2 - x5) (x5 - xMin)) := by
  simp [weightedTopMMoments, Moment6.add, Moment6.sub,
    triMoments_eq_triMomentSums]

/--
The top weighted polygon is the signed sum of the three exact
weighted shifted-triangle sums.
-/
theorem weightedTopM_eq_signed_triMomentSums
    (n xMin c2 a2 c4 c5 x5 : ℕ) :
    weightedTopM n xMin c2 a2 c4 c5 x5 =
      triSum (c4 - c2 - xMin) 0
          (fun u v => weightedTopPoint n xMin c2 a2 u v) -
        triSum (c4 - c2 - x5) (x5 - xMin)
          (fun u v => weightedTopPoint n xMin c2 a2 u v) +
        triSum (c5 - c2 - x5) (x5 - xMin)
          (fun u v => weightedTopPoint n xMin c2 a2 u v) := by
  rw [weightedTopM, weightedTopMMoments_eq_signed_triMomentSums]
  rw [weightedTopMomentValue_add, weightedTopMomentValue_sub]
  simp only [weightedTopMomentValue_eq_triMomentSums]






/--
The signed top-level M formula cancels on the common columns.  What remains
is a disjoint left triangle of width x5-xMin and a shifted right triangle.
-/
theorem weightedTopM_eq_two_triangle_region
    (n xMin c2 a2 c4 c5 x5 : ℕ)
    (hxMinX5 : xMin < x5)
    (hx5c4 : x5 ≤ c4 - c2) :
    weightedTopM n xMin c2 a2 c4 c5 x5 =
      (∑ u ∈ Finset.Icc (1 : ℕ) (x5 - xMin),
        ∑ v ∈ Finset.Icc (1 : ℕ) (c4 - c2 - xMin + 1 - u),
          weightedTopPoint n xMin c2 a2 u v) +
      (∑ u ∈ Finset.Icc (x5 - xMin + 1)
          (x5 - xMin + (c5 - c2 - x5)),
        ∑ v ∈ Finset.Icc (1 : ℕ)
          (x5 - xMin + (c5 - c2 - x5) + 1 - u),
          weightedTopPoint n xMin c2 a2 u v) := by
  let L0 : ℕ := c4 - c2 - xMin
  let L1 : ℕ := c4 - c2 - x5
  let L2 : ℕ := c5 - c2 - x5
  let d : ℕ := x5 - xMin
  let f : ℕ → ℕ → ℤ := fun u v => weightedTopPoint n xMin c2 a2 u v
  let col0 : ℕ → ℤ := fun u =>
    ∑ v ∈ Finset.Icc (1 : ℕ) (L0 + 1 - u), f u v
  let col2 : ℕ → ℤ := fun u =>
    ∑ v ∈ Finset.Icc (1 : ℕ) (d + L2 + 1 - u), f u v
  have hdpos : 1 ≤ d := by
    dsimp [d]
    omega
  have hEnd : d + L1 = L0 := by
    dsimp [d, L1, L0]
    omega
  have hL0 :
      triSum L0 0 f =
        ∑ u ∈ Finset.Icc (1 : ℕ) L0, col0 u := by
    simpa [col0] using (weightedTop_triSum_eq_columns L0 0 f)
  have hL1 :
      triSum L1 d f =
        ∑ u ∈ Finset.Icc (d + 1) L0, col0 u := by
    simpa [col0, hEnd] using (weightedTop_triSum_eq_columns L1 d f)
  have hL2 :
      triSum L2 d f =
        ∑ u ∈ Finset.Icc (d + 1) (d + L2), col2 u := by
    simpa [col2] using (weightedTop_triSum_eq_columns L2 d f)
  have hsplit :
      (∑ u ∈ Finset.Icc (1 : ℕ) d, col0 u) +
        (∑ u ∈ Finset.Icc (d + 1) L0, col0 u) =
      ∑ u ∈ Finset.Icc (1 : ℕ) L0, col0 u := by
    have h := weightedTop_sum_Icc_concat 1 d L1 (by omega) col0
    rw [hEnd] at h
    exact h
  have hsigned :
      weightedTopM n xMin c2 a2 c4 c5 x5 =
        triSum L0 0 f - triSum L1 d f + triSum L2 d f := by
    simpa [L0, L1, L2, d, f] using
      weightedTopM_eq_signed_triMomentSums n xMin c2 a2 c4 c5 x5
  rw [hsigned, hL0, hL1, hL2, ← hsplit]
  simp [col0, col2, L0, L2, d, f]


/-- The two-triangle description of M uses the original product weight. -/
theorem weightedTopM_eq_two_triangle_productWeights
    (n xMin c2 a2 c4 c5 x5 : ℕ)
    (hxMinX5 : xMin < x5)
    (hx5c4 : x5 ≤ c4 - c2) :
    weightedTopM n xMin c2 a2 c4 c5 x5 =
      (∑ u ∈ Finset.Icc (1 : ℕ) (x5 - xMin),
        ∑ v ∈ Finset.Icc (1 : ℕ) (c4 - c2 - xMin + 1 - u),
          ((n : ℤ) + 1 -
            weightedTopX xMin u * weightedTopY xMin c2 a2 u v)) +
      (∑ u ∈ Finset.Icc (x5 - xMin + 1)
          (x5 - xMin + (c5 - c2 - x5)),
        ∑ v ∈ Finset.Icc (1 : ℕ)
          (x5 - xMin + (c5 - c2 - x5) + 1 - u),
          ((n : ℤ) + 1 -
            weightedTopX xMin u * weightedTopY xMin c2 a2 u v)) := by
  rw [weightedTopM_eq_two_triangle_region n xMin c2 a2 c4 c5 x5
    hxMinX5 hx5c4]
  simp only [weightedTopPoint_eq_productWeight]

/--
The top-level moment polygon formula, written as signed sums of the
original product weights in its affine lattice coordinates.
-/
theorem weightedTopM_eq_signed_productWeightSums
    (n xMin c2 a2 c4 c5 x5 : ℕ) :
    weightedTopM n xMin c2 a2 c4 c5 x5 =
      triSum (c4 - c2 - xMin) 0
          (fun u v => (n : ℤ) + 1 -
            weightedTopX xMin u * weightedTopY xMin c2 a2 u v) -
        triSum (c4 - c2 - x5) (x5 - xMin)
          (fun u v => (n : ℤ) + 1 -
            weightedTopX xMin u * weightedTopY xMin c2 a2 u v) +
        triSum (c5 - c2 - x5) (x5 - xMin)
          (fun u v => (n : ℤ) + 1 -
            weightedTopX xMin u * weightedTopY xMin c2 a2 u v) := by
  rw [weightedTopM_eq_signed_triMomentSums]
  have h0 := weightedTopPoint_triSum_eq n xMin c2 a2
    (c4 - c2 - xMin) 0
  have h1 := weightedTopPoint_triSum_eq n xMin c2 a2
    (c4 - c2 - x5) (x5 - xMin)
  have h2 := weightedTopPoint_triSum_eq n xMin c2 a2
    (c5 - c2 - x5) (x5 - xMin)
  rw [h0, h1, h2]
/-!
The second original-coordinate strip of the top polygon ends immediately
below the new tangent lower boundary used by the Farey node.  This is the
local separation needed when assembling the top-level partition.
-/

/-!
The second original-coordinate strip of the top polygon ends immediately
below the new tangent lower boundary used by the Farey node.  The following
lemmas make this separation explicit.
-/

/-- The second top-polygon strip's upper endpoint is one below the node
band's new tangent lower endpoint. -/
theorem weightedTopM_secondStrip_boundary
    (a2 c2 c5 x : ℕ)
    (hax : a2 * x ≤ c2)
    (hc2x : c2 + x ≤ c5) :
    c2 - a2 * x + 1 ≤ c5 - (a2 + 1) * x + 1 ∧
      c2 - a2 * x + (c5 - c2 - x) + 1 =
        c5 - (a2 + 1) * x + 1 := by
  have hle : c2 - a2 * x ≤ c5 - (a2 * x + x) := by
    omega
  have heq :
      c2 - a2 * x + (c5 - c2 - x) =
        c5 - (a2 * x + x) := by
    omega
  constructor
  · have hle' :
      c2 - a2 * x ≤ c5 - ((a2 + 1) * x) := by
        simpa [Nat.add_mul] using hle
    exact Nat.add_le_add_right hle' 1
  · have heq' :
      c2 - a2 * x + (c5 - c2 - x) =
        c5 - ((a2 + 1) * x) := by
          simpa [Nat.add_mul] using heq
    exact congrArg (fun z : ℕ => z + 1) heq'

/-- A point in the second top-polygon strip is strictly below every point
at the same first coordinate satisfying the node band's new tangent lower
bound. -/
theorem weightedTopM_secondStripPoint_lt_nodeBandPoint
    (a2 c2 c5 x y yNode : ℕ)
    (hax : a2 * x ≤ c2)
    (hx : x ≤ c5 - c2 - 1)
    (hc2x : c2 + x ≤ c5)
    (hy : y ≤ c2 - a2 * x + (c5 - c2 - x))
    (hNode : c5 - (a2 + 1) * x + 1 ≤ yNode) :
    y < yNode := by
  have hboundary := weightedTopM_secondStrip_boundary a2 c2 c5 x
    hax hc2x
  omega

/--
The bounded top-level Farey loop.  The five recursive arguments after
`fuel` are the current `(a₂,x₂,y₂,c₂)) state from Python.  The next
candidate is always `a₁=a₂+1).  A branch contributes the top polygon (M),
then the weighted SR recursion on its Farey node, then advances the state.
-/
def weightedTopLoop (n xMin C : ℕ) :
    ℕ → ℕ → ℕ → ℕ → ℕ → ℤ
  | 0, a2, x2, y2, _c2 =>
      weightedS3 n xMin x2 a2 y2
  | fuel + 1, a2, x2, y2, c2 =>
      let a1 := a2 + 1
      let xMax := Nat.sqrt n
      let x4 := Nat.sqrt (n / a1)
      if x4 ≤ xMin ∨ x4 ≥ xMax then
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
A concave affine tangent bound for integer quotients.

If the affine majorant is already above the quotient at both endpoints,
then it stays above every intermediate floor quotient.  The key identity
expresses the interior quadratic as the endpoint interpolation plus the
nonnegative concavity term.
-/
private theorem weightedTop_div_le_affine_of_endpoint_bounds_strict
    (n xLo xHi x m c : ℕ)
    (hxLo : 0 < xLo) (hxLoHi : xLo < xHi)
    (hx : xLo ≤ x) (hxHi : x ≤ xHi)
    (hLeft : n < xLo * (m * (xHi - xLo) + c + 1))
    (hRight : n < xHi * (c + 1)) :
    n / x ≤ m * (xHi - x) + c := by
  have hdpos : 0 < xHi - xLo := by omega
  let d := xHi - xLo
  let u := x - xLo
  let v := xHi - x
  have hu : xLo + u = x := Nat.add_sub_of_le hx
  have hv : u + v = d := by
    dsimp [u, v, d]
    omega
  have hxHiCast : (xHi : ℤ) = (xLo : ℤ) + (d : ℤ) := by
    dsimp [d]
    omega
  have hxCast : (x : ℤ) = (xLo : ℤ) + (u : ℤ) := by
    exact_mod_cast hu.symm
  have hdCast : (d : ℤ) = (u : ℤ) + (v : ℤ) := by
    exact_mod_cast hv.symm
  have hLeftZ :
      (n : ℤ) <
        (xLo : ℤ) * ((m : ℤ) * (d : ℤ) + (c : ℤ) + 1) := by
    exact_mod_cast hLeft
  have hRightZ :
      (n : ℤ) < (xHi : ℤ) * ((c : ℤ) + 1) := by
    exact_mod_cast hRight
  have hLeftPos :
      0 < (xLo : ℤ) * ((m : ℤ) * (d : ℤ) + (c : ℤ) + 1) -
        (n : ℤ) := by
    linarith
  have hRightPos :
      0 < (xHi : ℤ) * ((c : ℤ) + 1) - (n : ℤ) := by
    linarith
  have hIdentity :
      (d : ℤ) *
          ((x : ℤ) * ((m : ℤ) * (v : ℤ) + (c : ℤ) + 1) -
            (n : ℤ)) =
        (v : ℤ) *
            ((xLo : ℤ) *
                ((m : ℤ) * (d : ℤ) + (c : ℤ) + 1) -
              (n : ℤ)) +
          (u : ℤ) *
            ((xHi : ℤ) * ((c : ℤ) + 1) - (n : ℤ)) +
          (d : ℤ) * (m : ℤ) * (u : ℤ) * (v : ℤ) := by
    rw [hxCast, hxHiCast, hdCast]
    ring
  have hEndTermsPos :
      0 <
        (v : ℤ) *
            ((xLo : ℤ) *
                ((m : ℤ) * (d : ℤ) + (c : ℤ) + 1) -
              (n : ℤ)) +
          (u : ℤ) *
            ((xHi : ℤ) * ((c : ℤ) + 1) - (n : ℤ)) := by
    by_cases hv0 : v = 0
    · have huPos : 0 < (u : ℤ) := by
        have huNat : 0 < u := by
          change 0 < x - xLo
          have hvNat : xHi - x = 0 := by simpa [v] using hv0
          omega
        exact_mod_cast huNat
      have hmul := mul_pos huPos hRightPos
      have hnonneg :
          0 ≤ (v : ℤ) *
            ((xLo : ℤ) *
                ((m : ℤ) * (d : ℤ) + (c : ℤ) + 1) -
              (n : ℤ)) := by positivity
      nlinarith
    · have hvPos : 0 < (v : ℤ) := by
        have hvNat : 0 < v := by omega
        exact_mod_cast hvNat
      have hmul := mul_pos hvPos hLeftPos
      have hnonneg :
          0 ≤ (u : ℤ) *
            ((xHi : ℤ) * ((c : ℤ) + 1) - (n : ℤ)) := by positivity
      nlinarith
  have hconcavity :
      0 ≤ (d : ℤ) * (m : ℤ) * (u : ℤ) * (v : ℤ) := by
    positivity
  have hscaled :
      0 < (d : ℤ) *
        ((x : ℤ) * ((m : ℤ) * (v : ℤ) + (c : ℤ) + 1) -
          (n : ℤ)) := by
    rw [hIdentity]
    linarith
  have hproduct :
      (n : ℤ) <
        (x : ℤ) * ((m : ℤ) * (v : ℤ) + (c : ℤ) + 1) := by
    have hdposZ : 0 < (d : ℤ) := by exact_mod_cast hdpos
    nlinarith
  have hproductNat :
      n < x * (m * (xHi - x) + c + 1) := by
    exact_mod_cast hproduct
  by_contra hnot
  have hxpos : 0 < x := by omega
  have hbad : m * (xHi - x) + c + 1 ≤ n / x := by omega
  have hmul := (Nat.le_div_iff_mul_le hxpos).1 hbad
  have hmul' :
      x * (m * (xHi - x) + c + 1) ≤ n := by
    simpa [Nat.mul_comm] using hmul
  omega

/-- Endpoint interpolation for the increasing affine tangent. -/
private theorem weightedTop_div_le_affine_of_endpoint_bounds
    (n xLo xHi x m c : ℕ)
    (hxLo : 0 < xLo) (hx : xLo ≤ x) (hxHi : x ≤ xHi)
    (hLeft : n < xLo * (m * (xHi - xLo) + c + 1))
    (hRight : n < xHi * (c + 1)) :
    n / x ≤ m * (xHi - x) + c := by
  by_cases hEq : xLo = xHi
  · subst xHi
    have hxEq : x = xLo := by omega
    subst x
    have hcut : n / xLo < c + 1 := by
      by_contra hbad
      have hle : c + 1 ≤ n / xLo := by omega
      have hmul := (Nat.le_div_iff_mul_le hxLo).1 hle
      have hmul' : xLo * (c + 1) ≤ n := by
        simpa [Nat.mul_comm] using hmul
      omega
    omega
  · exact weightedTop_div_le_affine_of_endpoint_bounds_strict
      n xLo xHi x m c hxLo (by omega) hx hxHi hLeft hRight

/--
The endpoint estimate for the descending tangent follows from the same
concavity identity, with the endpoint heights in decreasing order.
-/
private theorem weightedTop_div_le_descending_affine_strict
    (n xLo xHi x m c : ℕ)
    (hxLo : 0 < xLo) (hxLoHi : xLo < xHi)
    (hx : xLo ≤ x) (hxHi : x ≤ xHi)
    (hmd : m * (xHi - xLo) ≤ c)
    (hLeft : n < xLo * (c + 1))
    (hRight : n < xHi * (c - m * (xHi - xLo) + 1)) :
    n / x ≤ c - m * (x - xLo) := by
  have hdpos : 0 < xHi - xLo := by omega
  let d := xHi - xLo
  let u := x - xLo
  let v := xHi - x
  have hu : xLo + u = x := Nat.add_sub_of_le hx
  have hv : u + v = d := by
    dsimp [u, v, d]
    omega
  have huD : u ≤ d := by
    dsimp [u, d]
    omega
  have hmu : m * u ≤ c := by
    exact (Nat.mul_le_mul_left m huD).trans hmd
  have hxHiCast : (xHi : ℤ) = (xLo : ℤ) + (d : ℤ) := by
    dsimp [d]
    omega
  have hxCast : (x : ℤ) = (xLo : ℤ) + (u : ℤ) := by
    exact_mod_cast hu.symm
  have hdCast : (d : ℤ) = (u : ℤ) + (v : ℤ) := by
    exact_mod_cast hv.symm
  have hmuCast :
      ((c - m * u : ℕ) : ℤ) = (c : ℤ) - (m : ℤ) * (u : ℤ) := by
    rw [Nat.cast_sub hmu]
    push_cast
    ring
  have hmdCast :
      ((c - m * d : ℕ) : ℤ) = (c : ℤ) - (m : ℤ) * (d : ℤ) := by
    rw [Nat.cast_sub hmd]
    push_cast
    ring
  have hLeftZ :
      (n : ℤ) < (xLo : ℤ) * ((c : ℤ) + 1) := by
    exact_mod_cast hLeft
  have hRightCast :
      ((xHi * (c - m * d + 1) : ℕ) : ℤ) =
        (xHi : ℤ) * ((c : ℤ) - (m : ℤ) * (d : ℤ) + 1) := by
    rw [Nat.cast_mul, Nat.cast_add, Nat.cast_sub hmd]
    push_cast
    ring
  have hRightZ' :
      (n : ℤ) < ((xHi * (c - m * d + 1) : ℕ) : ℤ) := by
    exact_mod_cast hRight
  have hRightZ :
      (n : ℤ) <
        (xHi : ℤ) * ((c : ℤ) - (m : ℤ) * (d : ℤ) + 1) := by
    rw [← hRightCast]
    exact hRightZ'
  have hLeftPos :
      0 < (xLo : ℤ) * ((c : ℤ) + 1) - (n : ℤ) := by
    linarith
  have hRightPos :
      0 < (xHi : ℤ) * (((c - m * d : ℕ) : ℤ) + 1) - (n : ℤ) := by
    linarith
  have hIdentity :
      (d : ℤ) *
          ((x : ℤ) *
              ((c : ℤ) - (m : ℤ) * (u : ℤ) + 1) -
            (n : ℤ)) =
        (v : ℤ) *
            ((xLo : ℤ) * ((c : ℤ) + 1) - (n : ℤ)) +
          (u : ℤ) *
            ((xHi : ℤ) *
                ((c : ℤ) - (m : ℤ) * (d : ℤ) + 1) -
              (n : ℤ)) +
          (d : ℤ) * (m : ℤ) * (u : ℤ) * (v : ℤ) := by
    rw [hxCast, hxHiCast, hdCast]
    ring
  have hEndTermsPos :
      0 <
        (v : ℤ) *
            ((xLo : ℤ) * ((c : ℤ) + 1) - (n : ℤ)) +
          (u : ℤ) *
            ((xHi : ℤ) *
                ((c : ℤ) - (m : ℤ) * (d : ℤ) + 1) -
              (n : ℤ)) := by
    by_cases hu0 : u = 0
    · have hvPos : 0 < (v : ℤ) := by
        have hvNat : 0 < v := by omega
        exact_mod_cast hvNat
      have hmul := mul_pos hvPos hLeftPos
      have hnonneg :
          0 ≤ (u : ℤ) *
            ((xHi : ℤ) *
                ((c : ℤ) - (m : ℤ) * (d : ℤ) + 1) -
              (n : ℤ)) := by positivity
      nlinarith
    · have huPos : 0 < (u : ℤ) := by
        have huNat : 0 < u := by omega
        exact_mod_cast huNat
      have hmul := mul_pos huPos hRightPos
      have hnonneg :
          0 ≤ (v : ℤ) *
            ((xLo : ℤ) * ((c : ℤ) + 1) - (n : ℤ)) := by positivity
      nlinarith
  have hconcavity :
      0 ≤ (d : ℤ) * (m : ℤ) * (u : ℤ) * (v : ℤ) := by
    positivity
  have hscaled :
      0 < (d : ℤ) *
        ((x : ℤ) *
            ((c : ℤ) - (m : ℤ) * (u : ℤ) + 1) -
          (n : ℤ)) := by
    rw [hIdentity]
    linarith
  have hproduct :
      (n : ℤ) <
        (x : ℤ) *
          ((c : ℤ) - (m : ℤ) * (u : ℤ) + 1) := by
    have hdposZ : 0 < (d : ℤ) := by exact_mod_cast hdpos
    nlinarith
  have hproductNat :
      n < x * (c - m * u + 1) := by
    have hlineCast :
        ((c - m * u + 1 : ℕ) : ℤ) =
          (c : ℤ) - (m : ℤ) * (u : ℤ) + 1 := by
      rw [Nat.cast_add, Nat.cast_sub hmu]
      push_cast
      ring
    have hprodCast :
        ((x * (c - m * u + 1) : ℕ) : ℤ) =
          (x : ℤ) * ((c : ℤ) - (m : ℤ) * (u : ℤ) + 1) := by
      rw [Nat.cast_mul, hlineCast]
    have hproductCast :
        (n : ℤ) < ((x * (c - m * u + 1) : ℕ) : ℤ) := by
      rw [hprodCast]
      exact hproduct
    exact_mod_cast hproductCast
  by_contra hnot
  have hxpos : 0 < x := by omega
  have hlt : c - m * u < n / x := by
    by_contra h
    have hge : n / x ≤ c - m * u := by omega
    exact hnot hge
  have hbad : c - m * u + 1 ≤ n / x := Nat.succ_le_of_lt hlt
  have hmul := (Nat.le_div_iff_mul_le hxpos).1 hbad
  have hmul' : x * (c - m * u + 1) ≤ n := by
    simpa [Nat.mul_comm] using hmul
  omega

private theorem weightedTop_div_le_descending_affine_of_endpoint_bounds
    (n xLo xHi x m c : ℕ)
    (hxLo : 0 < xLo) (hx : xLo ≤ x) (hxHi : x ≤ xHi)
    (hmd : m * (xHi - xLo) ≤ c)
    (hLeft : n < xLo * (c + 1))
    (hRight : n < xHi * (c - m * (xHi - xLo) + 1)) :
    n / x ≤ c - m * (x - xLo) := by
  by_cases hEq : xLo = xHi
  · subst xHi
    have hxEq : x = xLo := by omega
    subst x
    have hcut : n / xLo < c + 1 := by
      by_contra hbad
      have hle : c + 1 ≤ n / xLo := by omega
      have hmul := (Nat.le_div_iff_mul_le hxLo).1 hle
      have hmul' : xLo * (c + 1) ≤ n := by
        simpa [Nat.mul_comm] using hmul
      omega
    simpa using (Nat.le_of_lt_succ hcut)
  · exact weightedTop_div_le_descending_affine_strict
      n xLo xHi x m c hxLo (by omega) hx hxHi hmd hLeft hRight

/--
The first tangent upper boundary of the top-node band is a decreasing affine
line from x5 to the old-state endpoint.
-/
theorem weightedTop_div_le_oldTangent
    (n a2 x5 x2 y5 y2 x : ℕ)
    (hx5 : 0 < x5) (_hx5x2 : x5 ≤ x2)
    (hOldEndpoint : y2 + a2 * (x2 - x5) ≤ y5)
    (hq5 : n < x5 * (y5 + 1))
    (hq2 : n < x2 * (y2 + 1))
    (hx : x5 ≤ x) (hx' : x ≤ x2) :
    (n / x : ℕ) ≤ y5 - a2 * (x - x5) := by
  have hmd : a2 * (x2 - x5) ≤ y5 := by omega
  have hline : y2 ≤ y5 - a2 * (x2 - x5) := by omega
  have hRight :
      n < x2 * (y5 - a2 * (x2 - x5) + 1) :=
    lt_of_lt_of_le hq2
      (Nat.mul_le_mul_left x2 (Nat.add_le_add_right hline 1))
  exact weightedTop_div_le_descending_affine_of_endpoint_bounds
    n x5 x2 x a2 y5 hx5 hx hx' hmd hq5 hRight

/-- The second tangent upper boundary is an increasing affine tangent. -/
theorem weightedTop_div_le_newTangent
    (n a1 x5 x2 y2 x : ℕ)
    (hx5 : 0 < x5) (_hx5x2 : x5 ≤ x2)
    (hq2 : n < x2 * (y2 + 1))
    (hEndpoint :
      n < x5 * (a1 * (x2 - x5) + y2 + 1))
    (hx : x5 ≤ x) (hx' : x ≤ x2) :
    n / x ≤ a1 * (x2 - x) + y2 :=
  weightedTop_div_le_affine_of_endpoint_bounds n x5 x2 x a1 y2
    hx5 hx hx' hEndpoint hq2

/--
The upper endpoint for the increasing tangent is forced by the next
square-root cutoff.  This is the endpoint estimate needed at x5.
-/
theorem weightedTop_newTangent_endpoint_of_sqrt
    (n a2 x2 x5 y2 : ℕ)
    (ha2 : 0 < a2)
    (hx2 : x2 = Nat.sqrt (n / a2))
    (hx5 : x5 = Nat.sqrt (n / (a2 + 1)) + 1)
    (hy2 : y2 = n / x2)
    (hx5x2 : x5 ≤ x2) :
    n < x5 * ((a2 + 1) * (x2 - x5) + y2 + 1) := by
  have ha1 : 0 < a2 + 1 := by omega
  have hx5pos : 0 < x5 := by rw [hx5]; omega
  have hx2pos : 0 < x2 := lt_of_lt_of_le hx5pos hx5x2
  have hroot :
      n / (a2 + 1) < x5 * x5 := by
    rw [hx5]
    exact Nat.lt_succ_sqrt _
  have hdiv :
      n < (a2 + 1) * (n / (a2 + 1) + 1) :=
    Nat.lt_mul_div_succ n ha1
  have hrootBound :
      n / (a2 + 1) + 1 ≤ x5 * x5 := by omega
  have hrootN :
      n < (a2 + 1) * x5 ^ 2 := by
    calc
      n < (a2 + 1) * (n / (a2 + 1) + 1) := hdiv
      _ ≤ (a2 + 1) * (x5 * x5) :=
        Nat.mul_le_mul_left (a2 + 1) hrootBound
      _ = (a2 + 1) * x5 ^ 2 := by simp [pow_two]
  have hq2 : n < x2 * (y2 + 1) := by
    rw [hy2]
    exact Nat.lt_mul_div_succ n hx2pos
  have hbound :
      n < ((a2 + 1) * x5) * x2 := by
    calc
      n < (a2 + 1) * x5 ^ 2 := hrootN
      _ = ((a2 + 1) * x5) * x5 := by
        simp [pow_two, Nat.mul_assoc]
      _ ≤ ((a2 + 1) * x5) * x2 :=
        Nat.mul_le_mul_left ((a2 + 1) * x5) hx5x2
  have hy2lt : y2 < (a2 + 1) * x5 := by
    by_contra h
    have hbad : (a2 + 1) * x5 ≤ n / x2 := by omega
    have hmul := (Nat.le_div_iff_mul_le hx2pos).1 hbad
    have hmul' : ((a2 + 1) * x5) * x2 ≤ n := by
      simpa [Nat.mul_comm] using hmul
    omega
  have hy2Bound : y2 + 1 ≤ (a2 + 1) * x5 := by omega
  have hd : x5 + (x2 - x5) = x2 :=
    Nat.add_sub_of_le hx5x2
  have hcrossZ :
      (x2 : ℤ) * ((y2 : ℤ) + 1) ≤
        (x5 : ℤ) *
          (((a2 + 1 : ℕ) : ℤ) * ((x2 - x5 : ℕ) : ℤ) +
            (y2 : ℤ) + 1) := by
    have hdZ : (x2 : ℤ) =
        (x5 : ℤ) + ((x2 - x5 : ℕ) : ℤ) := by
      exact_mod_cast hd.symm
    have hgapZ' : (y2 : ℤ) + 1 ≤
        ((a2 + 1 : ℕ) : ℤ) * (x5 : ℤ) := by
      exact_mod_cast hy2Bound
    have hgapZ : (0 : ℤ) ≤
        ((a2 + 1 : ℕ) : ℤ) * (x5 : ℤ) - ((y2 : ℤ) + 1) := by
      linarith
    have hnonneg :
        0 ≤ ((x2 - x5 : ℕ) : ℤ) *
          (((a2 + 1 : ℕ) : ℤ) * (x5 : ℤ) - ((y2 : ℤ) + 1)) :=
      mul_nonneg (by positivity) hgapZ
    nlinarith
  have hcross :
      x2 * (y2 + 1) ≤ x5 * ((a2 + 1) * (x2 - x5) + y2 + 1) := by
    exact_mod_cast hcrossZ
  exact lt_of_lt_of_le hq2 hcross

/-- The old tangent's endpoint comparison follows from the square-root state. -/
theorem weightedTop_oldTangent_endpoint_of_sqrt
    (n a2 x2 x5 y2 y5 : ℕ)
    (ha2 : 0 < a2)
    (hx2 : x2 = Nat.sqrt (n / a2))
    (hx5 : x5 = Nat.sqrt (n / (a2 + 1)) + 1)
    (hy2 : y2 = n / x2)
    (hy5 : y5 = n / x5)
    (hx5x2 : x5 ≤ x2) :
    y2 + a2 * (x2 - x5) ≤ y5 := by
  have hx5pos : 0 < x5 := by rw [hx5]; omega
  have hx2pos : 0 < x2 := lt_of_lt_of_le hx5pos hx5x2
  have hroot : x2 * x2 ≤ n / a2 := by
    rw [hx2]
    simpa [pow_two] using (Nat.sqrt_le' (n / a2))
  have hdiv : (n / a2) * a2 ≤ n := Nat.div_mul_le_self n a2
  have hsq : a2 * x2 * x2 ≤ n := by
    calc
      a2 * x2 * x2 = a2 * (x2 * x2) := by ring
      _ ≤ a2 * (n / a2) := Nat.mul_le_mul_left a2 hroot
      _ = (n / a2) * a2 := by
        exact Nat.mul_comm a2 (n / a2)
      _ ≤ n := hdiv
  have hquot : a2 * x2 ≤ n / x2 := by
    apply (Nat.le_div_iff_mul_le hx2pos).2
    calc
      (a2 * x2) * x2 = a2 * x2 * x2 := by ring
      _ ≤ n := hsq
  have hya : a2 * x5 ≤ y2 := by
    calc
      a2 * x5 ≤ a2 * x2 := Nat.mul_le_mul_left a2 hx5x2
      _ ≤ n / x2 := hquot
      _ = y2 := by rw [hy2]
  let d := x2 - x5
  have hd : x5 + d = x2 := by
    dsimp [d]
    exact Nat.add_sub_of_le hx5x2
  have hmul : x5 * a2 * d ≤ d * y2 := by
    have h := Nat.mul_le_mul_right d hya
    simpa [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm] using h
  have hxy2 : x2 * y2 ≤ n := by
    have h := Nat.div_mul_le_self n x2
    simpa [hy2, Nat.mul_comm] using h
  have hprod : x5 * (y2 + a2 * d) ≤ n := by
    calc
      x5 * (y2 + a2 * d) = x5 * y2 + x5 * a2 * d := by ring
      _ ≤ x5 * y2 + d * y2 := Nat.add_le_add_left hmul _
      _ = x2 * y2 := by rw [← hd]; ring
      _ ≤ n := hxy2
  have hquot5 : y2 + a2 * d ≤ n / x5 := by
    apply (Nat.le_div_iff_mul_le hx5pos).2
    simpa [Nat.mul_comm] using hprod
  simpa [d, hy5] using hquot5

/--
At the left square-root endpoint, the quotient is at least the tangent
slope times the endpoint: (a₁*x₄) ≤ floor(n/x₄).
-/
private theorem weightedTop_left_sqrt_endpoint_bound
    (n a1 x4 y4 : ℕ)
    (hx4pos : 0 < x4)
    (hx4 : x4 = Nat.sqrt (n / a1))
    (hy4 : y4 = n / x4) :
    a1 * x4 ≤ y4 := by
  have hroot : x4 * x4 ≤ n / a1 := by
    rw [hx4]
    simpa [pow_two] using (Nat.sqrt_le' (n / a1))
  have hdiv : (n / a1) * a1 ≤ n := Nat.div_mul_le_self n a1
  have hsq : a1 * x4 * x4 ≤ n := by
    calc
      a1 * x4 * x4 = a1 * (x4 * x4) := by ring
      _ ≤ a1 * (n / a1) := Nat.mul_le_mul_left a1 hroot
      _ = (n / a1) * a1 := Nat.mul_comm _ _
      _ ≤ n := hdiv
  have hquot : a1 * x4 ≤ n / x4 := by
    apply (Nat.le_div_iff_mul_le hx4pos).2
    calc
      (a1 * x4) * x4 = a1 * x4 * x4 := by ring
      _ ≤ n := hsq
  simpa [hy4] using hquot

/--
At the next integer after the square-root endpoint, the quotient has
fallen below the tangent slope times that integer.
-/
private theorem weightedTop_right_sqrt_endpoint_bound
    (n a1 x5 y5 : ℕ)
    (ha1 : 0 < a1)
    (hx5pos : 0 < x5)
    (hx5 : x5 = Nat.sqrt (n / a1) + 1)
    (hy5 : y5 = n / x5) :
    y5 ≤ a1 * x5 := by
  have hroot : n / a1 < x5 * x5 := by
    rw [hx5]
    exact Nat.lt_succ_sqrt _
  have hdiv : n < a1 * (n / a1 + 1) :=
    Nat.lt_mul_div_succ n ha1
  have hrootBound : n / a1 + 1 ≤ x5 * x5 := by omega
  have hrootN : n < a1 * x5 ^ 2 := by
    calc
      n < a1 * (n / a1 + 1) := hdiv
      _ ≤ a1 * (x5 * x5) :=
        Nat.mul_le_mul_left a1 hrootBound
      _ = a1 * x5 ^ 2 := by simp [pow_two]
  by_contra hbad
  have hquot : a1 * x5 + 1 ≤ n / x5 := by
    rw [← hy5]
    omega
  have hmul := (Nat.le_div_iff_mul_le hx5pos).1 hquot
  have hmul' : (a1 * x5 + 1) * x5 ≤ n := by
    simpa [Nat.mul_comm] using hmul
  nlinarith [hrootN]

/--
For every positive x no larger than x₄, the new lower tangent through
(x₄,y₄) lies below floor(n/x), provided its endpoint slope is bounded.
-/
private theorem weightedTop_c4_line_le_quotient
    (n a1 x4 y4 c4 x : ℕ)
    (hx4pos : 0 < x4)
    (hxpos : 0 < x)
    (hxle : x ≤ x4)
    (hy4 : y4 = n / x4)
    (hc4 : c4 = a1 * x4 + y4)
    (hEndpoint : a1 * x4 ≤ y4) :
    c4 - a1 * x ≤ n / x := by
  have hdiff : x + (x4 - x) = x4 := Nat.add_sub_of_le hxle
  have hrewrite : a1 * x4 = a1 * x + a1 * (x4 - x) := by
    calc
      a1 * x4 = a1 * (x + (x4 - x)) := by
        exact congrArg (fun z : ℕ => a1 * z) hdiff.symm
      _ = a1 * x + a1 * (x4 - x) := by ring
  have hline : c4 - a1 * x = a1 * (x4 - x) + y4 := by
    rw [hc4, hrewrite]
    omega
  have hAx : a1 * x ≤ y4 :=
    (Nat.mul_le_mul_left a1 hxle).trans hEndpoint
  have hmul : (a1 * x) * (x4 - x) ≤ y4 * (x4 - x) :=
    Nat.mul_le_mul_right (x4 - x) hAx
  have hprod : x * (a1 * (x4 - x) + y4) ≤ x4 * y4 := by
    calc
      x * (a1 * (x4 - x) + y4) =
          x * y4 + (a1 * x) * (x4 - x) := by ring
      _ ≤ x * y4 + y4 * (x4 - x) :=
        Nat.add_le_add_left hmul _
      _ = x4 * y4 := by
        calc
          x * y4 + y4 * (x4 - x) = (x + (x4 - x)) * y4 := by ring
          _ = x4 * y4 := by rw [hdiff]
  have hxy4 : x4 * y4 ≤ n := by
    rw [hy4]
    simpa [Nat.mul_comm] using (Nat.div_mul_le_self n x4)
  have hprod' : x * (c4 - a1 * x) ≤ n := by
    calc
      x * (c4 - a1 * x) = x * (a1 * (x4 - x) + y4) := by rw [hline]
      _ ≤ x4 * y4 := hprod
      _ ≤ n := hxy4
  apply (Nat.le_div_iff_mul_le hxpos).2
  simpa [Nat.mul_comm] using hprod'

/--
For every x at or to the right of x₅, the new lower tangent through
(x₅,y₅), truncated at zero, lies below floor(n/x).
-/
private theorem weightedTop_c5_line_le_quotient
    (n a1 x5 y5 c5 x : ℕ)
    (hx5pos : 0 < x5)
    (hxpos : 0 < x)
    (hx5le : x5 ≤ x)
    (hy5 : y5 = n / x5)
    (hc5 : c5 = a1 * x5 + y5)
    (hEndpoint : y5 ≤ a1 * x5) :
    c5 - a1 * x ≤ n / x := by
  let d : ℕ := x - x5
  have hdiff : x5 + d = x := by
    dsimp [d]
    exact Nat.add_sub_of_le hx5le
  have hAx : y5 ≤ a1 * x := by
    calc
      y5 ≤ a1 * x5 := hEndpoint
      _ ≤ a1 * x := Nat.mul_le_mul_left a1 hx5le
  have hrewrite : a1 * x = a1 * x5 + a1 * d := by
    calc
      a1 * x = a1 * (x5 + d) := by
        exact congrArg (fun z : ℕ => a1 * z) hdiff.symm
      _ = a1 * x5 + a1 * d := by ring
  have hline : c5 - a1 * x = y5 - a1 * d := by
    rw [hc5, hrewrite]
    omega
  by_cases hsub : a1 * d ≤ y5
  · have hmul1 : y5 * d ≤ a1 * x * d :=
      Nat.mul_le_mul_right d hAx
    have hmul2 : y5 * d ≤ x * (a1 * d) := by
      simpa [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm] using hmul1
    have hdecomp : x * y5 = x5 * y5 + y5 * d := by
      calc
        x * y5 = (x5 + d) * y5 := by
          exact congrArg (fun z : ℕ => z * y5) hdiff.symm
        _ = x5 * y5 + y5 * d := by ring
    have hsubprod : x * (y5 - a1 * d) =
        x * y5 - x * (a1 * d) := by
      rw [Nat.mul_sub_left_distrib]
    have hprod : x * (y5 - a1 * d) ≤ x5 * y5 := by
      rw [hsubprod]
      apply Nat.sub_le_iff_le_add.mpr
      calc
        x * y5 = x5 * y5 + y5 * d := hdecomp
        _ ≤ x5 * y5 + x * (a1 * d) :=
          Nat.add_le_add_left hmul2 _
    have hxy5 : x5 * y5 ≤ n := by
      rw [hy5]
      simpa [Nat.mul_comm] using (Nat.div_mul_le_self n x5)
    have hprod' : x * (c5 - a1 * x) ≤ n := by
      calc
        x * (c5 - a1 * x) = x * (y5 - a1 * d) := by rw [hline]
        _ ≤ x5 * y5 := hprod
        _ ≤ n := hxy5
    apply (Nat.le_div_iff_mul_le hxpos).2
    simpa [Nat.mul_comm] using hprod'
  · have hzero : y5 - a1 * d = 0 :=
      Nat.sub_eq_zero_of_le (by omega)
    have hcutzero : c5 - a1 * x = 0 := by rw [hline, hzero]
    rw [hcutzero]
    exact Nat.zero_le _

/-- Both tangent upper bounds follow from the successive quotient-root state. -/
theorem weightedTop_tangent_upper_bounds_of_sqrt
    (n a2 x2 y2 x5 y5 : ℕ)
    (ha2 : 0 < a2)
    (hx2 : x2 = Nat.sqrt (n / a2))
    (hy2 : y2 = n / x2)
    (hx5 : x5 = Nat.sqrt (n / (a2 + 1)) + 1)
    (hy5 : y5 = n / x5)
    (hx5x2 : x5 ≤ x2)
    (x : ℕ) (hx : x5 ≤ x) (hx' : x ≤ x2) :
    (n / x : ℕ) ≤ y5 - a2 * (x - x5) ∧
      n / x ≤ (a2 + 1) * (x2 - x) + y2 := by
  have hx5pos : 0 < x5 := by rw [hx5]; omega
  have hx2pos : 0 < x2 := lt_of_lt_of_le hx5pos hx5x2
  have hOldEndpoint :=
    weightedTop_oldTangent_endpoint_of_sqrt n a2 x2 x5 y2 y5
      ha2 hx2 hx5 hy2 hy5 hx5x2
  have hq5 : n < x5 * (y5 + 1) := by
    rw [hy5]
    exact Nat.lt_mul_div_succ n hx5pos
  have hq2 : n < x2 * (y2 + 1) := by
    rw [hy2]
    exact Nat.lt_mul_div_succ n hx2pos
  refine ⟨?_, ?_⟩
  · exact weightedTop_div_le_oldTangent n a2 x5 x2 y5 y2 x
      hx5pos hx5x2 hOldEndpoint hq5 hq2 hx hx'
  · have hEndpoint :=
      weightedTop_newTangent_endpoint_of_sqrt n a2 x2 x5 y2
        ha2 hx2 hx5 hy2 hx5x2
    exact weightedTop_div_le_newTangent n (a2 + 1) x5 x2 y2 x
      hx5pos hx5x2 hq2 hEndpoint hx hx'

/-
For the successive square-root quotient state, the two upper tangent
inequalities in the node band follow from the product constraint.  Thus the
node band is simply the intersection of the hyperbola with the two lower
tangent half-planes.
-/
/--
The crossing window for a successive square-root quotient step, including
the one-unit endpoint slack needed by degenerate top nodes.  The active
top-loop cutoff makes x₄ larger than twice the new Farey numerator.  This
bounds the one-column quotient drop y₄-y₅ between a₂ and a₂+2; the old and
new tangent bounds then give the two x₂-endpoint inequalities.
-/
theorem weightedTop_crossingWindow_of_sqrt
    (n a2 x2 y2 x4 y4 x5 y5 c2 c4 c5 : ℕ)
    (ha2 : 0 < a2)
    (hx4Big : 2 * (a2 + 1) < x4)
    (hx2root : x2 = Nat.sqrt (n / a2))
    (hx4root : x4 = Nat.sqrt (n / (a2 + 1)))
    (hx5eq : x5 = x4 + 1)
    (hy2 : y2 = n / x2)
    (hy4 : y4 = n / x4)
    (hy5 : y5 = n / x5)
    (hC2form : c2 = a2 * x2 + y2)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hC5form : c5 = (a2 + 1) * x5 + y5) :
    x4 ≤ c4 - c2 ∧
      c4 - c2 ≤ x2 + 1 ∧
      x5 ≤ c5 - c2 ∧
      c5 - c2 ≤ x2 ∧
      y5 + a2 ≤ y4 ∧
      y4 ≤ y5 + a2 + 2 := by
  have hx4pos : 0 < x4 := by omega
  have hx5pos : 0 < x5 := by rw [hx5eq]; omega
  have hx5root : x5 = Nat.sqrt (n / (a2 + 1)) + 1 := by
    rw [hx5eq, hx4root]
  have hroot4 : x4 ^ 2 ≤ n / (a2 + 1) := by
    rw [hx4root]
    simpa [pow_two] using (Nat.sqrt_le' (n / (a2 + 1)))
  have hA4 : (a2 + 1) * x4 ^ 2 ≤ n := by
    calc
      (a2 + 1) * x4 ^ 2 ≤ (a2 + 1) * (n / (a2 + 1)) :=
        Nat.mul_le_mul_left (a2 + 1) hroot4
      _ = (n / (a2 + 1)) * (a2 + 1) := Nat.mul_comm _ _
      _ ≤ n := Nat.div_mul_le_self n (a2 + 1)
  have hx4BigR : (2 : ℝ) * ((a2 : ℝ) + 1) < (x4 : ℝ) := by
    exact_mod_cast hx4Big
  have hA4R : ((a2 : ℝ) + 1) * (x4 : ℝ) ^ 2 ≤ (n : ℝ) := by
    exact_mod_cast hA4
  have hcompR :
      (a2 : ℝ) * ((x4 : ℝ) + 1) ^ 2 ≤
        ((a2 : ℝ) + 1) * (x4 : ℝ) ^ 2 := by
    nlinarith
  have hcomp : a2 * (x4 + 1) ^ 2 ≤ (a2 + 1) * x4 ^ 2 := by
    exact_mod_cast hcompR
  have hroot2 : (x4 + 1) ^ 2 ≤ n / a2 := by
    apply (Nat.le_div_iff_mul_le ha2).2
    calc
      (x4 + 1) ^ 2 * a2 = a2 * (x4 + 1) ^ 2 := Nat.mul_comm _ _
      _ ≤ (a2 + 1) * x4 ^ 2 := hcomp
      _ ≤ n := hA4
  have hx2lb : x4 + 1 ≤ Nat.sqrt (n / a2) := by
    apply Nat.le_sqrt.mpr
    simpa [pow_two] using hroot2
  have hx5x2 : x5 ≤ x2 := by
    rw [hx5eq, hx2root]
    exact hx2lb

  have ha2le : a2 ≤ x4 := by omega
  have hfac : a2 * (x4 + 1) ≤ (a2 + 1) * x4 := by
    calc
      a2 * (x4 + 1) = a2 * x4 + a2 := by simp [Nat.mul_add]
      _ ≤ a2 * x4 + x4 := Nat.add_le_add_left ha2le _
      _ = (a2 + 1) * x4 := by simp [Nat.add_mul]
  have hmulX5 : a2 * x4 * x5 ≤ n := by
    rw [hx5eq]
    calc
      a2 * x4 * (x4 + 1) =
          (a2 * (x4 + 1)) * x4 := by ring
      _ ≤ ((a2 + 1) * x4) * x4 :=
        Nat.mul_le_mul_right x4 hfac
      _ = (a2 + 1) * x4 ^ 2 := by ring
      _ ≤ n := hA4
  have hy5lower : a2 * x4 ≤ y5 := by
    rw [hy5]
    apply (Nat.le_div_iff_mul_le hx5pos).2
    simpa [Nat.mul_comm, Nat.mul_left_comm, Nat.mul_assoc] using hmulX5
  have hx5y5 : x5 * y5 ≤ n := by
    rw [hy5]
    simpa [Nat.mul_comm] using (Nat.div_mul_le_self n x5)
  have hprodLower : x4 * (y5 + a2) ≤ n := by
    calc
      x4 * (y5 + a2) = x4 * y5 + x4 * a2 := by ring
      _ ≤ x4 * y5 + y5 :=
        Nat.add_le_add_left (by simpa [Nat.mul_comm] using hy5lower) _
      _ = x5 * y5 := by rw [hx5eq]; ring
      _ ≤ n := hx5y5
  have hy4lower : y5 + a2 ≤ y4 := by
    rw [hy4]
    apply (Nat.le_div_iff_mul_le hx4pos).2
    simpa [Nat.mul_comm] using hprodLower

  have hy5upper :
      y5 ≤ (a2 + 1) * x5 :=
    weightedTop_right_sqrt_endpoint_bound n (a2 + 1) x5 y5
      (by omega) hx5pos hx5root hy5
  have hx4large : a2 + 2 ≤ x4 := by omega
  have hy5plus : y5 + 1 ≤ x4 * (a2 + 2) := by
    calc
      y5 + 1 ≤ (a2 + 1) * x5 + 1 :=
        Nat.add_le_add_right hy5upper 1
      _ ≤ x4 * (a2 + 2) := by
        rw [hx5eq]
        nlinarith
  have hquot5 : n < x5 * (y5 + 1) := by
    rw [hy5]
    exact Nat.lt_mul_div_succ n hx5pos
  have hcompare :
      x5 * (y5 + 1) ≤ x4 * (y5 + a2 + 3) := by
    rw [hx5eq]
    calc
      (x4 + 1) * (y5 + 1) =
          x4 * (y5 + 1) + (y5 + 1) := by ring
      _ ≤ x4 * (y5 + 1) + x4 * (a2 + 2) :=
        Nat.add_le_add_left hy5plus _
      _ = x4 * (y5 + a2 + 3) := by ring
  have hquot4 : n < x4 * (y5 + a2 + 3) :=
    lt_of_lt_of_le hquot5 hcompare
  have hy4upper : y4 ≤ y5 + a2 + 2 := by
    by_contra hbad
    have hle : y5 + a2 + 3 ≤ y4 := by omega
    have hleDiv : y5 + a2 + 3 ≤ n / x4 := by
      rw [← hy4]
      exact hle
    have hmul := (Nat.le_div_iff_mul_le hx4pos).1 hleDiv
    have hmul' : x4 * (y5 + a2 + 3) ≤ n := by
      simpa [Nat.mul_comm] using hmul
    omega

  have htan := weightedTop_tangent_upper_bounds_of_sqrt
    n a2 x2 y2 x5 y5 ha2 hx2root hy2 hx5root hy5 hx5x2
      x5 le_rfl hx5x2
  have hOldEndpoint :
      y2 + a2 * (x2 - x5) ≤ y5 :=
    weightedTop_oldTangent_endpoint_of_sqrt
      n a2 x2 x5 y2 y5 ha2 hx2root hx5root hy2 hy5 hx5x2
  have hxsplit : x5 + (x2 - x5) = x2 :=
    Nat.add_sub_of_le hx5x2
  have hmulSplit :
      a2 * x2 = a2 * x5 + a2 * (x2 - x5) := by
    rw [← Nat.mul_add, hxsplit]
  have hHpos : c2 ≤ a2 * x5 + y5 := by
    rw [hC2form, hmulSplit]
    omega
  have hWpos : c5 ≤ (a2 + 1) * x2 + y2 := by
    have hmulSplit' :
        (a2 + 1) * x2 =
          (a2 + 1) * x5 + (a2 + 1) * (x2 - x5) := by
      rw [← Nat.mul_add, hxsplit]
    rw [hC5form, hmulSplit']
    have hTan : y5 ≤ (a2 + 1) * (x2 - x5) + y2 := by
      simpa [hy5] using htan.2
    omega

  have hc5upper : c5 ≤ c2 + x2 := by
    calc
      c5 ≤ (a2 + 1) * x2 + y2 := hWpos
      _ = c2 + x2 := by rw [hC2form]; ring
  have hcross5upper : c5 - c2 ≤ x2 := by omega
  have hcross5lower : x5 ≤ c5 - c2 := by
    apply Nat.le_sub_of_add_le
    calc
      x5 + c2 ≤ x5 + (a2 * x5 + y5) :=
        Nat.add_le_add_left hHpos x5
      _ = (a2 + 1) * x5 + y5 := by ring
      _ = c5 := hC5form.symm
  have hC2small : c2 ≤ a2 * x4 + y4 := by
    calc
      c2 ≤ a2 * x5 + y5 := hHpos
      _ = a2 * x4 + a2 + y5 := by rw [hx5eq]; ring
      _ ≤ a2 * x4 + y4 := by omega
  have hC4lower : x4 ≤ c4 - c2 := by
    apply Nat.le_sub_of_add_le
    calc
      x4 + c2 ≤ x4 + (a2 * x4 + y4) :=
        Nat.add_le_add_left hC2small x4
      _ = c4 := by rw [hC4form]; ring
  have hC4leC5 : c4 ≤ c5 + 1 := by
    calc
      c4 = (a2 + 1) * x4 + y4 := hC4form
      _ ≤ (a2 + 1) * x4 + (y5 + a2 + 2) :=
        Nat.add_le_add_left hy4upper _
      _ = c5 + 1 := by rw [hC5form, hx5eq]; ring
  have hcross4upper : c4 - c2 ≤ x2 + 1 := by
    have hC4upper : c4 ≤ c2 + x2 + 1 :=
      hC4leC5.trans (by omega)
    omega
  exact ⟨hC4lower, hcross4upper, hcross5lower, hcross5upper,
    hy4lower, hy4upper⟩

theorem weightedTopNodeProductBand_eq_hyperbolaBand_of_sqrt
    (n a2 x2 y2 x5 y5 c2 c5 : ℕ)
    (ha2 : 0 < a2)
    (hx2 : x2 = Nat.sqrt (n / a2))
    (hy2 : y2 = n / x2)
    (hx5 : x5 = Nat.sqrt (n / (a2 + 1)) + 1)
    (hy5 : y5 = n / x5)
    (hx5x2 : x5 ≤ x2) :
    weightedTopNodeProductBand n a2 x2 y2 x5 y5 c2 c5 =
      weightedTopNodeHyperbolaBand n a2 x2 x5 c2 c5 := by
  classical
  ext p
  constructor
  · intro hp
    rcases Finset.mem_filter.mp hp with ⟨hbox, hcond⟩
    rcases hcond with ⟨hOldLo, _hOldHi, hNewLo, _hNewHi, hxy⟩
    exact Finset.mem_filter.mpr ⟨hbox, ⟨hOldLo, hNewLo, hxy⟩⟩
  · intro hp
    rcases Finset.mem_filter.mp hp with ⟨hbox, hcond⟩
    rcases hcond with ⟨hOldLo, hNewLo, hxy⟩
    rcases Finset.mem_product.mp hbox with ⟨hxbox, hybox⟩
    have hx5pos : 0 < x5 := by rw [hx5]; omega
    have hx0 : 0 ≤ p.1 := by
      have hxlo : (x5 : ℤ) + 1 ≤ p.1 :=
        (Finset.mem_Icc.mp hxbox).1
      have hx5posZ : (0 : ℤ) < (x5 : ℤ) := by exact_mod_cast hx5pos
      omega
    have hy0 : 0 ≤ p.2 := by
      have hylo : (1 : ℤ) ≤ p.2 := (Finset.mem_Icc.mp hybox).1
      omega
    let x : ℕ := p.1.toNat
    let y : ℕ := p.2.toNat
    have hxCast : (x : ℤ) = p.1 := by
      exact Int.toNat_of_nonneg hx0
    have hyCast : (y : ℤ) = p.2 := by
      exact Int.toNat_of_nonneg hy0
    have hxNatLo : x5 ≤ x := by
      have h : (x5 : ℤ) ≤ (x : ℤ) := by
        rw [hxCast]
        exact le_trans (by omega) (Finset.mem_Icc.mp hxbox).1
      exact_mod_cast h
    have hxNatHi : x ≤ x2 := by
      have h : (x : ℤ) ≤ (x2 : ℤ) := by
        rw [hxCast]
        have hhi := (Finset.mem_Icc.mp hxbox).2
        omega
      exact_mod_cast h
    have hxPos : 0 < x := by omega
    have hxyNat : x * y ≤ n := by
      have hxyZ : (x : ℤ) * (y : ℤ) ≤ (n : ℤ) := by
        simpa [hxCast, hyCast] using hxy
      exact_mod_cast hxyZ
    have hyDiv : y ≤ n / x := by
      apply (Nat.le_div_iff_mul_le hxPos).2
      simpa [Nat.mul_comm] using hxyNat
    have htan := weightedTop_tangent_upper_bounds_of_sqrt
      n a2 x2 y2 x5 y5 ha2 hx2 hy2 hx5 hy5 hx5x2 x hxNatLo hxNatHi
    have hyOldNat : y ≤ y5 - a2 * (x - x5) := hyDiv.trans htan.1
    have hOldEndpoint :=
      weightedTop_oldTangent_endpoint_of_sqrt n a2 x2 x5 y2 y5
        ha2 hx2 hx5 hy2 hy5 hx5x2
    have hOldSub : a2 * (x - x5) ≤ y5 := by
      have hOldAll : a2 * (x2 - x5) ≤ y5 := by omega
      exact (Nat.mul_le_mul_left a2 (by omega)).trans hOldAll
    have hdiffOldNat : x - x5 + x5 = x := Nat.sub_add_cancel hxNatLo
    have hdiffOldZ : ((x - x5 : ℕ) : ℤ) =
        (x : ℤ) - (x5 : ℤ) := by
      have hcast : ((x - x5 : ℕ) : ℤ) + (x5 : ℤ) = (x : ℤ) := by
        exact_mod_cast hdiffOldNat
      linarith
    have hOldCast :
        ((y5 - a2 * (x - x5) : ℕ) : ℤ) =
          (a2 : ℤ) * ((x5 : ℤ) - (x : ℤ)) + (y5 : ℤ) := by
      rw [Nat.cast_sub hOldSub]
      push_cast
      rw [hdiffOldZ]
      ring
    have hyOldCast : (y : ℤ) ≤
        (a2 : ℤ) * ((x5 : ℤ) - (x : ℤ)) + (y5 : ℤ) := by
      have hcast : (y : ℤ) ≤
          ((y5 - a2 * (x - x5) : ℕ) : ℤ) := by
        exact_mod_cast hyOldNat
      rw [hOldCast] at hcast
      exact hcast
    have hOldHi : p.2 ≤
        (a2 : ℤ) * ((x5 : ℤ) - p.1) + (y5 : ℤ) := by
      calc
        p.2 = (y : ℤ) := hyCast.symm
        _ ≤ (a2 : ℤ) * ((x5 : ℤ) - (x : ℤ)) + (y5 : ℤ) :=
          hyOldCast
        _ = (a2 : ℤ) * ((x5 : ℤ) - p.1) + (y5 : ℤ) := by
          rw [hxCast]
    have hyNewNat : y ≤ (a2 + 1) * (x2 - x) + y2 := hyDiv.trans htan.2
    have hdiffNewNat : x2 - x + x = x2 := Nat.sub_add_cancel hxNatHi
    have hdiffNewZ : ((x2 - x : ℕ) : ℤ) =
        (x2 : ℤ) - (x : ℤ) := by
      have hcast : ((x2 - x : ℕ) : ℤ) + (x : ℤ) = (x2 : ℤ) := by
        exact_mod_cast hdiffNewNat
      linarith
    have hNewCast :
        (((a2 + 1) * (x2 - x) + y2 : ℕ) : ℤ) =
          ((a2 : ℤ) + 1) * ((x2 : ℤ) - (x : ℤ)) + (y2 : ℤ) := by
      rw [Nat.cast_add, Nat.cast_mul, Nat.cast_sub hxNatHi]
      push_cast
      ring
    have hyNewCast : (y : ℤ) ≤
        ((a2 : ℤ) + 1) * ((x2 : ℤ) - (x : ℤ)) + (y2 : ℤ) := by
      have hcast : (y : ℤ) ≤
          ((((a2 + 1) * (x2 - x) + y2 : ℕ) : ℤ)) := by
        exact_mod_cast hyNewNat
      rw [hNewCast] at hcast
      exact hcast
    have hNewHi : p.2 ≤
        ((a2 : ℤ) + 1) * ((x2 : ℤ) - p.1) + (y2 : ℤ) := by
      calc
        p.2 = (y : ℤ) := hyCast.symm
        _ ≤ ((a2 : ℤ) + 1) * ((x2 : ℤ) - (x : ℤ)) + (y2 : ℤ) :=
          hyNewCast
        _ = ((a2 : ℤ) + 1) * ((x2 : ℤ) - p.1) + (y2 : ℤ) := by
          rw [hxCast]
    exact Finset.mem_filter.mpr
      ⟨hbox, ⟨hOldLo, hOldHi, hNewLo, hNewHi, hxy⟩⟩

/--
Expand the natural-coordinate tangent band into a columnwise box sum.
This is the first step toward comparing it with the nested S₃ formula.
-/
theorem weightedTopNodeHyperbolaBandNat_sum_eq_boxColumns
    (n a2 x2 x5 c2 c5 : ℕ) :
    Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => (n : ℤ) + 1 - (p.1 : ℤ) * (p.2 : ℤ)) =
      ∑ x ∈ Finset.Icc (x5 + 1) (x2 - 1),
        ∑ y ∈ Finset.Icc (1 : ℕ) n,
          if c2 - a2 * x + 1 ≤ y ∧
              (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) + 1 ≤
                (y : ℤ) ∧
              x * y ≤ n then
            (n : ℤ) + 1 - (x : ℤ) * (y : ℤ)
          else 0 := by
  classical
  unfold weightedTopNodeHyperbolaBandNat
  rw [Finset.sum_filter, Finset.sum_product]
/--
The complete natural tangent band is a nested sum of quotient intervals.
Its lower endpoint is the larger of the old and new tangent lines.
-/
theorem weightedTopNodeHyperbolaBandNat_sum_eq_nestedIntervals
    (n a2 x2 x5 c2 c5 y2 : ℕ)
    (hC2form : c2 = a2 * x2 + y2) :
    Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => (n : ℤ) + 1 - (p.1 : ℤ) * (p.2 : ℤ)) =
      Finset.sum (Finset.Icc (x5 + 1) (x2 - 1) : Finset ℕ)
        (fun x : ℕ =>
          Finset.sum
            (Finset.Icc
              (weightedTopNodeHyperbolaLower a2 c2 c5 x + 1) (n / x) : Finset ℕ)
            (fun y : ℕ => (n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) := by
  classical
  rw [weightedTopNodeHyperbolaBandNat_sum_eq_boxColumns]
  refine Finset.sum_congr rfl ?_
  intro x hx
  have hxlo : x5 + 1 ≤ x := (Finset.mem_Icc.mp hx).1
  have hxhi : x ≤ x2 - 1 := (Finset.mem_Icc.mp hx).2
  have hxle : x ≤ x2 := by omega
  have hOldBound : a2 * x ≤ c2 := by
    calc
      a2 * x ≤ a2 * x2 := Nat.mul_le_mul_left a2 (by omega)
      _ ≤ c2 := by rw [hC2form]; omega
  exact weightedTopNodeHyperbolaBandNat_column_sum n a2 x c2 c5
    (by omega) hOldBound

/--
The node hyperbola band has a piecewise lower boundary: before the crossing
of the two tangent lines it is the new tangent, and from the crossing onward
it is the old tangent.  This is the columnwise form needed to telescope the
top-loop residual S3 tail against the two M strips.
-/
theorem weightedTopNodeHyperbolaBandNat_sum_eq_piecewiseLower
    (n a2 x2 x5 c2 c5 y2 : ℕ)
    (hC2form : c2 = a2 * x2 + y2) :
    Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => (n : ℤ) + 1 - (p.1 : ℤ) * (p.2 : ℤ)) =
      Finset.sum (Finset.Icc (x5 + 1) (x2 - 1) : Finset ℕ)
        (fun x : ℕ =>
          Finset.sum
            (Finset.Icc
              ((if x < c5 - c2 then c5 - (a2 + 1) * x
                else c2 - a2 * x) + 1) (n / x) : Finset ℕ)
            (fun y : ℕ => (n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) := by
  classical
  rw [weightedTopNodeHyperbolaBandNat_sum_eq_nestedIntervals
    n a2 x2 x5 c2 c5 y2 hC2form]
  refine Finset.sum_congr rfl ?_
  intro x hx
  have hxlo : x5 + 1 ≤ x := (Finset.mem_Icc.mp hx).1
  have hxhi : x ≤ x2 - 1 := (Finset.mem_Icc.mp hx).2
  have hxle : x ≤ x2 := by omega
  have hOldBound : a2 * x ≤ c2 := by
    calc
      a2 * x ≤ a2 * x2 := Nat.mul_le_mul_left a2 (by omega)
      _ ≤ c2 := by rw [hC2form]; omega
  by_cases hNew : x < c5 - c2
  · have hcx : c2 + x ≤ c5 := by omega
    have hNewBound : (a2 + 1) * x ≤ c5 := by
      calc
        (a2 + 1) * x = a2 * x + x := by ring
        _ ≤ c2 + x := Nat.add_le_add_right hOldBound x
        _ ≤ c5 := hcx
    have hLowerCast :
        (weightedTopNodeHyperbolaLower a2 c2 c5 x : ℤ) =
          ((c5 - (a2 + 1) * x : ℕ) : ℤ) := by
      calc
        (weightedTopNodeHyperbolaLower a2 c2 c5 x : ℤ) =
            (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) :=
          weightedTopNodeHyperbolaLower_cast_eq_new
            a2 c2 c5 x hOldBound hNew
        _ = ((c5 - (a2 + 1) * x : ℕ) : ℤ) := by
          rw [Nat.cast_sub hNewBound]
          push_cast
          ring
    have hLower :
        weightedTopNodeHyperbolaLower a2 c2 c5 x =
          c5 - (a2 + 1) * x := by
      exact_mod_cast hLowerCast
    rw [hLower]
    simp [hNew]
  · have hOld : c5 - c2 ≤ x := by omega
    have hLowerCast :
        (weightedTopNodeHyperbolaLower a2 c2 c5 x : ℤ) =
          ((c2 - a2 * x : ℕ) : ℤ) := by
      calc
        (weightedTopNodeHyperbolaLower a2 c2 c5 x : ℤ) =
            (c2 : ℤ) - (a2 : ℤ) * (x : ℤ) :=
          weightedTopNodeHyperbolaLower_cast_eq_old
            a2 c2 c5 x hOldBound hOld
        _ = ((c2 - a2 * x : ℕ) : ℤ) := by
          rw [Nat.cast_sub hOldBound]
          push_cast
          ring
    have hLower :
        weightedTopNodeHyperbolaLower a2 c2 c5 x =
          c2 - a2 * x := by
      exact_mod_cast hLowerCast
    rw [hLower]
    simp [hNew]

/--
The second M-strip's upper endpoint is the new tangent line, provided the
old tangent subtraction is nonnegative and x has not passed the crossing.
-/
private theorem weightedTopSecondStrip_upper_eq_newTangent
    (a2 c2 c5 x : ℕ)
    (hOldBound : a2 * x ≤ c2)
    (hc2 : c2 ≤ c5)
    (hx : x ≤ c5 - c2) :
    c2 - a2 * x + (c5 - c2 - x) =
      c5 - (a2 + 1) * x := by
  have hmul : (a2 + 1) * x = a2 * x + x := by ring
  have hcx : c2 + x ≤ c5 := by
    calc
      c2 + x ≤ c2 + (c5 - c2) := Nat.add_le_add_left hx c2
      _ = (c5 - c2) + c2 := Nat.add_comm _ _
      _ = c5 := Nat.sub_add_cancel hc2
  have hsum : a2 * x + x ≤ c5 := by
    calc
      a2 * x + x ≤ c2 + x := Nat.add_le_add_right hOldBound x
      _ ≤ c5 := hcx
  rw [hmul]
  omega

/--
Before the tangent crossing, the second M-strip and the node-band column
are adjacent intervals whose union is the old S3 column.
-/
theorem weightedTopSecondStripColumn_add_newBand_eq_old
    (n a2 x2 y2 c2 c5 x : ℕ)
    (hC2form : c2 = a2 * x2 + y2)
    (hxle : x ≤ x2)
    (hxCross : x < c5 - c2)
    (hline : c5 - (a2 + 1) * x ≤ n / x) :
    (∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
        (c2 - a2 * x + (c5 - c2 - x)),
      ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
      (∑ y ∈ Finset.Icc (c5 - (a2 + 1) * x + 1) (n / x),
        ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) =
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
      ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  classical
  have hOldBound : a2 * x ≤ c2 := by
    rw [hC2form]
    calc
      a2 * x ≤ a2 * x2 := Nat.mul_le_mul_left a2 hxle
      _ ≤ a2 * x2 + y2 := Nat.le_add_right _ _
  have hc2 : c2 ≤ c5 := by omega
  have hxCross' : x ≤ c5 - c2 := by omega
  have hUpper := weightedTopSecondStrip_upper_eq_newTangent
    a2 c2 c5 x hOldBound hc2 hxCross'
  have hGap : 1 ≤ c5 - c2 - x := by omega
  have hLower : c2 - a2 * x + 1 ≤ c5 - (a2 + 1) * x := by
    rw [← hUpper]
    omega
  have hConcat := weightedTop_sum_Icc_concat
    (c2 - a2 * x + 1)
    (c5 - (a2 + 1) * x)
    (n / x - (c5 - (a2 + 1) * x))
    hLower
    (fun y => (n : ℤ) + 1 - (x : ℤ) * (y : ℤ))
  have hEnd :
      c5 - (a2 + 1) * x +
        (n / x - (c5 - (a2 + 1) * x)) = n / x :=
    Nat.add_sub_of_le hline
  rw [hEnd] at hConcat
  simpa [hUpper] using hConcat

/--
From the crossing onward, the node-band column is already the old S3
column; the second M-strip has no columns in this range.
-/
theorem weightedTopNodePiecewiseBandColumn_eq_old
    (n a2 c2 c5 x : ℕ)
    (hxCross : c5 - c2 ≤ x) :
    (∑ y ∈ Finset.Icc
        ((if x < c5 - c2 then c5 - (a2 + 1) * x
          else c2 - a2 * x) + 1) (n / x),
      ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) =
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
      ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  have hnot : ¬ x < c5 - c2 := by omega
  simp [hnot]

/--
At x₅ the second M-strip fills the entire old S3 column: its upper endpoint
is y₅, which is exactly floor(n/x₅).
-/
theorem weightedTopSecondStripColumn_x5_eq_old
    (n a2 x2 y2 x5 y5 c2 c5 : ℕ)
    (hx5pos : 0 < x5)
    (hx5x2 : x5 ≤ x2)
    (hCross : x5 ≤ c5 - c2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hy5 : y5 = n / x5) :
    (∑ y ∈ Finset.Icc (c2 - a2 * x5 + 1)
        (c2 - a2 * x5 + (c5 - c2 - x5)),
      ((n : ℤ) + 1 - (x5 : ℤ) * (y : ℤ))) =
    ∑ y ∈ Finset.Icc (c2 - a2 * x5 + 1) (n / x5),
      ((n : ℤ) + 1 - (x5 : ℤ) * (y : ℤ)) := by
  have hOldBound : a2 * x5 ≤ c2 := by
    rw [hC2form]
    calc
      a2 * x5 ≤ a2 * x2 := Nat.mul_le_mul_left a2 hx5x2
      _ ≤ a2 * x2 + y2 := Nat.le_add_right _ _
  have hc2 : c2 ≤ c5 := by omega
  have hUpper := weightedTopSecondStrip_upper_eq_newTangent
    a2 c2 c5 x5 hOldBound hc2 hCross
  have hNew : c5 - (a2 + 1) * x5 = y5 := by
    rw [hC5form]
    omega
  rw [hUpper, hNew, hy5]

/-
The second M-strip and the node hyperbola band recover the old S3 columns
from x₅ through x₂-1.  The column decomposition is split at the crossing
d = c₅-c₂: the x₅ column is entirely in the second strip, before d the
strip and band are adjacent, and from d onward the band is already the
whole old column.  The pre-crossing interval is allowed to be empty.
-/
/--
If the new top-loop node has zero height, its right polygon strip, its
hyperbola band, and every old S3 column to the right of x₅ are empty.  This is
the exact boundary case where Python's SR call receives h=0.
-/
theorem weightedTopSecondStrip_add_nodeBand_eq_oldS3Suffix_of_zeroHeight
    (n a2 x2 y2 x5 y5 c2 c5 : ℕ)
    (ha2 : 0 < a2)
    (hx2root : x2 = Nat.sqrt (n / a2))
    (hy2 : y2 = n / x2)
    (hx5root : x5 = Nat.sqrt (n / (a2 + 1)) + 1)
    (hy5 : y5 = n / x5)
    (hx5x2 : x5 ≤ x2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hZero : c2 = a2 * x5 + y5) :
    (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
          (c2 - a2 * x + (c5 - c2 - x)),
        ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => (n : ℤ) + 1 - (p.1 : ℤ) * (p.2 : ℤ)) =
    ∑ x ∈ Finset.Icc x5 (x2 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
        ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  classical
  have hx5pos : 0 < x5 := by rw [hx5root]; omega
  have hd5 : c5 - c2 = x5 := by
    rw [hC5form, hZero]
    have hmul : (a2 + 1) * x5 = a2 * x5 + x5 := by ring
    rw [hmul]
    omega
  have hOldLine (x : ℕ) (hxlo : x5 ≤ x) (hxhi : x ≤ x2) :
      c2 - a2 * x = y5 - a2 * (x - x5) := by
    have hsplit : a2 * x = a2 * x5 + a2 * (x - x5) := by
      calc
        a2 * x = a2 * (x5 + (x - x5)) := by
          rw [Nat.add_sub_of_le hxlo]
        _ = a2 * x5 + a2 * (x - x5) := by ring
    rw [hZero, hsplit]
    omega
  have hOldColumnsZero :
      (∑ x ∈ Finset.Icc x5 (x2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) = 0 := by
    apply Finset.sum_eq_zero
    intro x hx
    have hxlo : x5 ≤ x := (Finset.mem_Icc.mp hx).1
    have hxhi : x ≤ x2 := by omega
    have htan := weightedTop_tangent_upper_bounds_of_sqrt
      n a2 x2 y2 x5 y5 ha2 hx2root hy2 hx5root hy5 hx5x2
      x hxlo hxhi
    have hline := hOldLine x hxlo hxhi
    have hUpper : n / x ≤ c2 - a2 * x := by
      rw [hline]
      exact htan.1
    have hEmpty :
        Finset.Icc (c2 - a2 * x + 1) (n / x) = ∅ := by
      apply Finset.eq_empty_iff_forall_not_mem.mpr
      intro y hy
      rcases Finset.mem_Icc.mp hy with ⟨hlo, hhi⟩
      omega
    simp [hEmpty]
  have hBandEmpty :
      weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5 = ∅ := by
    ext p
    constructor
    · intro hp
      rcases Finset.mem_filter.mp hp with ⟨hbox, hcond⟩
      rcases Finset.mem_product.mp hbox with ⟨hxbox, _hybox⟩
      rcases hcond with ⟨hOldLo, _hNewLo, hxy⟩
      have hxlo : x5 ≤ p.1 := by
        have := (Finset.mem_Icc.mp hxbox).1
        omega
      have hxhi : p.1 ≤ x2 := by
        have := (Finset.mem_Icc.mp hxbox).2
        omega
      have hpos : 0 < p.1 := lt_of_lt_of_le hx5pos hxlo
      have hyDiv : p.2 ≤ n / p.1 := by
        apply (Nat.le_div_iff_mul_le hpos).2
        simpa [Nat.mul_comm] using hxy
      have htan := weightedTop_tangent_upper_bounds_of_sqrt
        n a2 x2 y2 x5 y5 ha2 hx2root hy2 hx5root hy5 hx5x2
        p.1 hxlo hxhi
      have hline := hOldLine p.1 hxlo hxhi
      have hUpper : n / p.1 ≤ c2 - a2 * p.1 := by
        rw [hline]
        exact htan.1
      omega
    · intro hp
      simp at hp
  have hStripZero :
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) = 0 := by
    have hEmpty : Finset.Icc x5 (c5 - c2 - 1) = ∅ := by
      rw [hd5]
      ext x
      simp
      omega
    simp [hEmpty]
  have hBandZero :
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => (n : ℤ) + 1 - (p.1 : ℤ) * (p.2 : ℤ)) = 0 := by
    simp [hBandEmpty]
  rw [hStripZero, hBandZero, hOldColumnsZero]
  ring

theorem weightedTopSecondStrip_add_nodeBand_eq_oldS3Suffix
    (n a2 x2 y2 x5 y5 c2 c5 : ℕ)
    (hx5pos : 0 < x5)
    (hx5cross : x5 < c5 - c2)
    (hcrossx2 : c5 - c2 ≤ x2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hy5 : y5 = n / x5)
    (hline : ∀ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1),
      c5 - (a2 + 1) * x ≤ n / x) :
    (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
          (c2 - a2 * x + (c5 - c2 - x)),
        ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => (n : ℤ) + 1 - (p.1 : ℤ) * (p.2 : ℤ)) =
    ∑ x ∈ Finset.Icc x5 (x2 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
        ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  classical
  let wt : ℕ → ℕ → ℤ := fun x y =>
    (n : ℤ) + 1 - (x : ℤ) * (y : ℤ)
  let stripCol : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
      (c2 - a2 * x + (c5 - c2 - x)), wt x y
  let bandCol : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc
      ((if x < c5 - c2 then c5 - (a2 + 1) * x
        else c2 - a2 * x) + 1) (n / x), wt x y
  let oldCol : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x), wt x y

  have hdpos : 0 < c5 - c2 := by omega
  have hx5x2 : x5 ≤ x2 := by omega

  have hStripSplit :
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1), stripCol x) =
        stripCol x5 +
          (∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), stripCol x) := by
    have hconcat := weightedTop_sum_Icc_concat
      x5 x5 (c5 - c2 - 1 - x5) (by omega) stripCol
    have hend : x5 + (c5 - c2 - 1 - x5) = c5 - c2 - 1 := by omega
    rw [hend] at hconcat
    simpa using hconcat.symm

  have hSplit (f : ℕ → ℤ) :
      (∑ x ∈ Finset.Icc (x5 + 1) (x2 - 1), f x) =
        (∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), f x) +
        (∑ x ∈ Finset.Icc (c5 - c2) (x2 - 1), f x) := by
    by_cases hpre : x5 + 1 ≤ c5 - c2 - 1
    · have hconcat := weightedTop_sum_Icc_concat
        (x5 + 1) (c5 - c2 - 1) (x2 - (c5 - c2)) hpre f
      have hend :
          c5 - c2 - 1 + (x2 - (c5 - c2)) = x2 - 1 := by omega
      have hstart : c5 - c2 - 1 + 1 = c5 - c2 := by omega
      rw [hend, hstart] at hconcat
      exact hconcat.symm
    · have hcrossEq : c5 - c2 = x5 + 1 := by omega
      have hlast : c5 - c2 - 1 = x5 := by omega
      have hempty : Finset.Icc (x5 + 1) x5 = ∅ := by
        ext x
        simp
      simp [hcrossEq, hlast, hempty]

  have hBand :
      Finset.sum
          (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
          (fun p : ℕ × ℕ => wt p.1 p.2) =
        ∑ x ∈ Finset.Icc (x5 + 1) (x2 - 1), bandCol x := by
    simpa [wt, bandCol] using
      (weightedTopNodeHyperbolaBandNat_sum_eq_piecewiseLower
        n a2 x2 x5 c2 c5 y2 hC2form)

  have hPre :
      (∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), stripCol x) +
        (∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), bandCol x) =
      ∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), oldCol x := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro x hx
    have hxlo := (Finset.mem_Icc.mp hx).1
    have hxhi := (Finset.mem_Icc.mp hx).2
    have hxCross : x < c5 - c2 := by omega
    have hxle : x ≤ x2 := by omega
    have hcol := weightedTopSecondStripColumn_add_newBand_eq_old
      n a2 x2 y2 c2 c5 x hC2form hxle hxCross (hline x hx)
    simpa [stripCol, bandCol, oldCol, wt, if_pos hxCross] using hcol

  have hPost :
      (∑ x ∈ Finset.Icc (c5 - c2) (x2 - 1), bandCol x) =
        ∑ x ∈ Finset.Icc (c5 - c2) (x2 - 1), oldCol x := by
    apply Finset.sum_congr rfl
    intro x hx
    have hxCross : c5 - c2 ≤ x := (Finset.mem_Icc.mp hx).1
    have hcol := weightedTopNodePiecewiseBandColumn_eq_old
      n a2 c2 c5 x hxCross
    simp [bandCol, oldCol, wt, if_neg (by omega : ¬ x < c5 - c2)]

  have hX5 :
      stripCol x5 = oldCol x5 := by
    have hcol := weightedTopSecondStripColumn_x5_eq_old
      n a2 x2 y2 x5 y5 c2 c5 hx5pos hx5x2
      (by omega) hC2form hC5form hy5
    simpa [stripCol, oldCol, wt] using hcol

  have hOldSplit :
      oldCol x5 +
          (∑ x ∈ Finset.Icc (x5 + 1) (x2 - 1), oldCol x) =
        ∑ x ∈ Finset.Icc x5 (x2 - 1), oldCol x := by
    have hconcat := weightedTop_sum_Icc_concat
      x5 x5 (x2 - 1 - x5) (by omega) oldCol
    have hend : x5 + (x2 - 1 - x5) = x2 - 1 := by omega
    rw [hend] at hconcat
    simpa using hconcat

  calc
    (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1), stripCol x) +
        Finset.sum
          (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
          (fun p : ℕ × ℕ => wt p.1 p.2) =
      (stripCol x5 +
          (∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), stripCol x)) +
        ((∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), bandCol x) +
          (∑ x ∈ Finset.Icc (c5 - c2) (x2 - 1), bandCol x)) := by
            rw [hStripSplit, hBand, hSplit]
    _ =
      (stripCol x5 +
          ((∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), stripCol x) +
            (∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), bandCol x))) +
        (∑ x ∈ Finset.Icc (c5 - c2) (x2 - 1), bandCol x) := by ring
    _ =
      (oldCol x5 +
          (∑ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1), oldCol x)) +
        (∑ x ∈ Finset.Icc (c5 - c2) (x2 - 1), oldCol x) := by
          rw [hX5, hPre, hPost]
    _ =
      oldCol x5 +
        (∑ x ∈ Finset.Icc (x5 + 1) (x2 - 1), oldCol x) := by
          rw [hSplit oldCol]
          ring
    _ = ∑ x ∈ Finset.Icc x5 (x2 - 1), oldCol x := hOldSplit

/--
The first top-polygon strip and the advanced S3 tail exactly recover the
old S3 columns through x₄.  This is the left-hand half of the top-loop
telescoping identity, before adding the second strip and node band.
-/
theorem weightedTopFirstStrip_add_newS3_eq_oldS3Prefix
    (n xMin x2 x4 a2 y2 y4 c2 c4 : ℕ)
    (hxMin : 0 < xMin)
    (hxMin4 : xMin ≤ x4)
    (hx4x2 : x4 ≤ x2)
    (hx4c4 : x4 ≤ c4 - c2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hy4 : y4 = n / x4)
    (hline : ∀ x ∈ Finset.Icc xMin x4,
      c4 - (a2 + 1) * x ≤ n / x) :
    (∑ x ∈ Finset.Icc xMin x4,
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
          (c2 - a2 * x + (c4 - c2 - x)),
        ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
      weightedS3 n xMin x4 (a2 + 1) y4 =
    ∑ x ∈ Finset.Icc xMin x4,
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
        ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  classical
  let wt : ℕ → ℕ → ℤ := fun x y =>
    (n : ℤ) + 1 - (x : ℤ) * (y : ℤ)
  let oldCol : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x), wt x y
  let stripCol : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
      (c2 - a2 * x + (c4 - c2 - x)), wt x y
  let newCol : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc ((a2 + 1) * (x4 - x) + y4 + 1)
      (n / x), wt x y

  have hx4pos : 0 < x4 := lt_of_lt_of_le hxMin hxMin4

  have hOldForm (x : ℕ) (hx : x ∈ Finset.Icc xMin x4) :
      a2 * (x2 - x) + y2 = c2 - a2 * x := by
    have hxle : x ≤ x2 := by
      have hxhi := (Finset.mem_Icc.mp hx).2
      exact le_trans hxhi hx4x2
    have hmul : a2 * x2 = a2 * x + a2 * (x2 - x) := by
      calc
        a2 * x2 = a2 * (x + (x2 - x)) := by
          rw [Nat.add_sub_of_le hxle]
        _ = a2 * x + a2 * (x2 - x) := Nat.mul_add _ _ _
    rw [hC2form, hmul]
    omega

  have hNewForm (x : ℕ) (hx : x ∈ Finset.Icc xMin x4) :
      c4 - (a2 + 1) * x = (a2 + 1) * (x4 - x) + y4 := by
    have hxle : x ≤ x4 := (Finset.mem_Icc.mp hx).2
    have hmul : (a2 + 1) * x4 =
        (a2 + 1) * x + (a2 + 1) * (x4 - x) := by
      calc
        (a2 + 1) * x4 = (a2 + 1) * (x + (x4 - x)) := by
          rw [Nat.add_sub_of_le hxle]
        _ = (a2 + 1) * x + (a2 + 1) * (x4 - x) :=
          Nat.mul_add _ _ _
    rw [hC4form, hmul]
    omega

  have hOldBound (x : ℕ) (hx : x ∈ Finset.Icc xMin x4) :
      a2 * x ≤ c2 := by
    have hxle : x ≤ x2 := by
      have hxhi := (Finset.mem_Icc.mp hx).2
      exact le_trans hxhi hx4x2
    calc
      a2 * x ≤ a2 * x2 := Nat.mul_le_mul_left a2 hxle
      _ ≤ c2 := by rw [hC2form]; omega

  have hMUpper (x : ℕ) (hx : x ∈ Finset.Icc xMin x4) :
      c2 - a2 * x + (c4 - c2 - x) =
        c4 - (a2 + 1) * x := by
    have hxhi : x ≤ x4 := (Finset.mem_Icc.mp hx).2
    have hax : a2 * x ≤ c2 := hOldBound x hx
    have hxGap : c2 + x ≤ c4 := by omega
    have hmul : (a2 + 1) * x = a2 * x + x := by ring
    rw [hmul]
    omega

  have hColumns :
      ∀ x ∈ Finset.Icc xMin x4,
        stripCol x + newCol x = oldCol x := by
    intro x hx
    by_cases hGap : 1 ≤ c4 - c2 - x
    · have hOld := hOldForm x hx
      have hNew := hNewForm x hx
      have hOldBound' := hOldBound x hx
      have hMUpper' := hMUpper x hx
      have hxhi : x ≤ x4 := (Finset.mem_Icc.mp hx).2
      have hLowerUpper :
          c2 - a2 * x + 1 ≤ c4 - (a2 + 1) * x := by
        rw [← hMUpper']
        exact Nat.add_le_add_left hGap _
      have hTop :
          c2 - a2 * x + (c4 - c2 - x) =
            (a2 + 1) * (x4 - x) + y4 := by
        calc
          c2 - a2 * x + (c4 - c2 - x) = c4 - (a2 + 1) * x := hMUpper'
          _ = (a2 + 1) * (x4 - x) + y4 := hNew
      have hTopLength :
          ((a2 + 1) * (x4 - x) + y4) - (c2 - a2 * x) =
            c4 - c2 - x := by
        have h := hTop
        omega
      have hUpper : c4 - (a2 + 1) * x ≤ n / x := hline x hx
      have hConcat :=
        weightedTop_sum_Icc_concat
          (c2 - a2 * x + 1)
          (c4 - (a2 + 1) * x)
          (n / x - (c4 - (a2 + 1) * x))
          hLowerUpper
          (wt x)
      have hEnd :
          c4 - (a2 + 1) * x +
            (n / x - (c4 - (a2 + 1) * x)) = n / x :=
        Nat.add_sub_of_le hUpper
      rw [hEnd] at hConcat
      simpa [stripCol, newCol, oldCol, wt, hOld, hNew,
        hMUpper x hx, hTopLength] using hConcat
    · have hGapZero : c4 - c2 - x = 0 := by omega
      have hdx : c4 - c2 ≤ x :=
        (Nat.sub_eq_zero_iff_le.mp hGapZero)
      have hxEq : x = x4 := by
        apply le_antisymm (Finset.mem_Icc.mp hx).2
        exact le_trans hx4c4 hdx
      have hdEq : c4 - c2 = x4 := by omega
      have hc2add : c2 + x4 = c4 := by omega
      have hc2add' : c2 + x4 = (a2 + 1) * x4 + y4 := by
        rw [hC4form] at hc2add
        exact hc2add
      have hmul : (a2 + 1) * x4 = a2 * x4 + x4 := by ring
      rw [hmul] at hc2add'
      have hc2 : c2 - a2 * x4 = y4 := by omega
      have hstrip : stripCol x = 0 := by
        simp [stripCol, wt, hxEq, hdEq, hc2]
      have hnew : newCol x = 0 := by
        simp [newCol, wt, hxEq, hy4]
      have hold : oldCol x = 0 := by
        simp [oldCol, wt, hxEq, hc2, hy4]
      omega

  have hS3 :
      weightedS3 n xMin x4 (a2 + 1) y4 =
        ∑ x ∈ Finset.Icc xMin (x4 - 1), newCol x := by
    rw [weightedS3_eq_nestedSum]

  have hNewEnd : newCol x4 = 0 := by
    simp [newCol, wt, hy4]

  have hS3full :
      weightedS3 n xMin x4 (a2 + 1) y4 =
        ∑ x ∈ Finset.Icc xMin x4, newCol x := by
    calc
      weightedS3 n xMin x4 (a2 + 1) y4 =
          ∑ x ∈ Finset.Icc xMin (x4 - 1), newCol x := hS3
      _ = ∑ x ∈ Finset.Icc xMin x4, newCol x :=
        weightedTop_sum_Icc_add_last xMin x4 hxMin4
          (by omega) newCol hNewEnd

  change
    (∑ x ∈ Finset.Icc xMin x4, stripCol x) +
      weightedS3 n xMin x4 (a2 + 1) y4 =
    ∑ x ∈ Finset.Icc xMin x4, oldCol x
  rw [hS3full, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro x hx
  exact hColumns x hx



/--
Combining the first-strip identity with the second-strip/node-band suffix
identity gives the complete local top-loop S3 telescope.  The only interval
interface is x₅ = x₄+1; all tangent and quotient bounds remain explicit.
-/
theorem weightedTopLocalS3Telescope
    (n xMin x2 x4 x5 a2 y2 y4 y5 c2 c4 c5 : ℕ)
    (hxMin : 0 < xMin)
    (hxMin4 : xMin ≤ x4)
    (hx4x2 : x4 ≤ x2)
    (hx5eq : x5 = x4 + 1)
    (hx4c4 : x4 + 1 ≤ c4 - c2)
    (hx5pos : 0 < x5)
    (hx5cross : x5 < c5 - c2)
    (hcrossx2 : c5 - c2 ≤ x2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hy4 : y4 = n / x4)
    (hy5 : y5 = n / x5)
    (hline4 : ∀ x ∈ Finset.Icc xMin x4,
      c4 - (a2 + 1) * x ≤ n / x)
    (hline5 : ∀ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1),
      c5 - (a2 + 1) * x ≤ n / x) :
    ((∑ x ∈ Finset.Icc xMin x4,
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c4 - c2 - x)),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)))) +
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => (n : ℤ) + 1 - (p.1 : ℤ) * (p.2 : ℤ)) +
      weightedS3 n xMin x4 (a2 + 1) y4 =
    ∑ x ∈ Finset.Icc xMin (x2 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
        ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  classical
  let wt : ℕ → ℕ → ℤ := fun x y =>
    (n : ℤ) + 1 - (x : ℤ) * (y : ℤ)
  let oldCol : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x), wt x y
  have hFirst := weightedTopFirstStrip_add_newS3_eq_oldS3Prefix
    n xMin x2 x4 a2 y2 y4 c2 c4
    hxMin hxMin4 hx4x2 (by omega) hC2form hC4form hy4 hline4
  have hSuffix := weightedTopSecondStrip_add_nodeBand_eq_oldS3Suffix
    n a2 x2 y2 x5 y5 c2 c5
    hx5pos hx5cross hcrossx2 hC2form hC5form hy5 hline5
  have hConcat :=
    weightedTop_sum_Icc_concat xMin x4 (x2 - x5)
      hxMin4 oldCol
  have hEnd : x4 + (x2 - x5) = x2 - 1 := by omega
  rw [hEnd] at hConcat
  change
    ((∑ x ∈ Finset.Icc xMin x4,
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c4 - c2 - x)), wt x y) +
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)), wt x y)) +
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => wt p.1 p.2) +
      weightedS3 n xMin x4 (a2 + 1) y4 =
    ∑ x ∈ Finset.Icc xMin (x2 - 1), oldCol x
  have hFirst' :
      (∑ x ∈ Finset.Icc xMin x4,
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c4 - c2 - x)), wt x y) +
        weightedS3 n xMin x4 (a2 + 1) y4 =
      ∑ x ∈ Finset.Icc xMin x4, oldCol x := by
    simpa [oldCol, wt] using hFirst
  have hSuffix' :
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)), wt x y) +
        Finset.sum
          (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
          (fun p : ℕ × ℕ => wt p.1 p.2) =
      ∑ x ∈ Finset.Icc x5 (x2 - 1), oldCol x := by
    simpa [oldCol, wt] using hSuffix
  calc
    ((∑ x ∈ Finset.Icc xMin x4,
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c4 - c2 - x)), wt x y) +
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)), wt x y)) +
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => wt p.1 p.2) +
      weightedS3 n xMin x4 (a2 + 1) y4 =
      ((∑ x ∈ Finset.Icc xMin x4,
          ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
              (c2 - a2 * x + (c4 - c2 - x)), wt x y) +
        weightedS3 n xMin x4 (a2 + 1) y4) +
      ((∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
          ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
              (c2 - a2 * x + (c5 - c2 - x)), wt x y) +
        Finset.sum
          (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
          (fun p : ℕ × ℕ => wt p.1 p.2)) := by ring
    _ = (∑ x ∈ Finset.Icc xMin x4, oldCol x) +
        (∑ x ∈ Finset.Icc x5 (x2 - 1), oldCol x) := by
          rw [hFirst', hSuffix']
    _ = ∑ x ∈ Finset.Icc xMin (x2 - 1), oldCol x := by
          simpa [hx5eq] using hConcat



/-
The local S3 telescope with its two tangent-vs-hyperbola inequalities
discharged from the square-root endpoints.  The only remaining geometric
inputs are the strip/crossing interval conditions and the top-node ordering.
-/
/--
The complete S3 telescope when the top-loop SR node has zero height.
The second polygon strip and Farey band vanish, while the first strip
telescopes with the new S3 tail.  This includes the d₄=x₄ boundary column.
-/
theorem weightedTopLocalS3Telescope_of_sqrt_zeroHeight
    (n xMin x2 x4 x5 a2 y2 y4 y5 c2 c4 c5 : ℕ)
    (ha2 : 0 < a2)
    (hxMin : 0 < xMin)
    (hxMin4 : xMin ≤ x4)
    (hx4x2 : x4 ≤ x2)
    (hx5eq : x5 = x4 + 1)
    (hx2root : x2 = Nat.sqrt (n / a2))
    (hx4root : x4 = Nat.sqrt (n / (a2 + 1)))
    (hx4c4 : x4 ≤ c4 - c2)
    (hcrossx2 : c5 - c2 ≤ x2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hy2 : y2 = n / x2)
    (hy4 : y4 = n / x4)
    (hy5 : y5 = n / x5)
    (hZero : c2 = a2 * x5 + y5) :
    (∑ x ∈ Finset.Icc xMin x4,
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c4 - c2 - x)),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => (n : ℤ) + 1 - (p.1 : ℤ) * (p.2 : ℤ)) +
      weightedS3 n xMin x4 (a2 + 1) y4 =
    ∑ x ∈ Finset.Icc xMin (x2 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
        ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  classical
  let wt : ℕ → ℕ → ℤ := fun x y =>
    (n : ℤ) + 1 - (x : ℤ) * (y : ℤ)
  let oldCol : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x), wt x y
  have hx5pos : 0 < x5 := by rw [hx5eq]; omega
  have hx5x2 : x5 ≤ x2 := by
    have hCrossEq : c5 - c2 = x5 := by
      rw [hC5form, hZero]
      have hmul : (a2 + 1) * x5 = a2 * x5 + x5 := by ring
      rw [hmul]
      omega
    simpa [hCrossEq] using hcrossx2
  have hx4pos : 0 < x4 := lt_of_lt_of_le hxMin hxMin4
  have hx5root : x5 = Nat.sqrt (n / (a2 + 1)) + 1 := by
    rw [hx5eq, hx4root]
  have hEndpoint4 :=
    weightedTop_left_sqrt_endpoint_bound n (a2 + 1) x4 y4
      hx4pos hx4root hy4
  have hline4 :
      ∀ x ∈ Finset.Icc xMin x4,
        c4 - (a2 + 1) * x ≤ n / x := by
    intro x hx
    have hxpos : 0 < x :=
      lt_of_lt_of_le hxMin (Finset.mem_Icc.mp hx).1
    exact weightedTop_c4_line_le_quotient n (a2 + 1) x4 y4 c4 x
      hx4pos hxpos (Finset.mem_Icc.mp hx).2 hy4 hC4form hEndpoint4
  have hFirst :=
    weightedTopFirstStrip_add_newS3_eq_oldS3Prefix
      n xMin x2 x4 a2 y2 y4 c2 c4
      hxMin hxMin4 hx4x2 hx4c4 hC2form hC4form hy4 hline4
  have hSuffix :=
    weightedTopSecondStrip_add_nodeBand_eq_oldS3Suffix_of_zeroHeight
      n a2 x2 y2 x5 y5 c2 c5
      ha2 hx2root hy2 hx5root hy5 hx5x2
      hC2form hC5form hZero
  have hConcat :=
    weightedTop_sum_Icc_concat xMin x4 (x2 - x5)
      hxMin4 oldCol
  have hEnd : x4 + (x2 - x5) = x2 - 1 := by omega
  rw [hEnd] at hConcat
  have hFirst' :
      (∑ x ∈ Finset.Icc xMin x4,
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c4 - c2 - x)), wt x y) +
        weightedS3 n xMin x4 (a2 + 1) y4 =
      ∑ x ∈ Finset.Icc xMin x4, oldCol x := by
    simpa [oldCol, wt] using hFirst
  have hSuffix' :
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)), wt x y) +
        Finset.sum
          (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
          (fun p : ℕ × ℕ => (n : ℤ) + 1 - (p.1 : ℤ) * (p.2 : ℤ)) =
      ∑ x ∈ Finset.Icc x5 (x2 - 1), oldCol x := by
    simpa [oldCol, wt] using hSuffix
  calc
    ((∑ x ∈ Finset.Icc xMin x4,
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c4 - c2 - x)), wt x y) +
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)), wt x y)) +
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => wt p.1 p.2) +
      weightedS3 n xMin x4 (a2 + 1) y4 =
      ((∑ x ∈ Finset.Icc xMin x4,
          ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
              (c2 - a2 * x + (c4 - c2 - x)), wt x y) +
        weightedS3 n xMin x4 (a2 + 1) y4) +
        ((∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
            ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
                (c2 - a2 * x + (c5 - c2 - x)), wt x y) +
          Finset.sum
            (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
            (fun p : ℕ × ℕ => wt p.1 p.2)) := by ring
    _ = (∑ x ∈ Finset.Icc xMin x4, oldCol x) +
        (∑ x ∈ Finset.Icc x5 (x2 - 1), oldCol x) := by
          rw [hFirst', hSuffix']
    _ = ∑ x ∈ Finset.Icc xMin (x2 - 1), oldCol x := by
          simpa [hx5eq] using hConcat

theorem weightedTopLocalS3Telescope_of_sqrt
    (n xMin x2 x4 x5 a2 y2 y4 y5 c2 c4 c5 : ℕ)
    (hxMin : 0 < xMin)
    (hxMin4 : xMin ≤ x4)
    (hx4x2 : x4 ≤ x2)
    (hx5eq : x5 = x4 + 1)
    (hx4root : x4 = Nat.sqrt (n / (a2 + 1)))
    (hx4c4 : x4 + 1 ≤ c4 - c2)
    (hx5cross : x5 < c5 - c2)
    (hcrossx2 : c5 - c2 ≤ x2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hy4 : y4 = n / x4)
    (hy5 : y5 = n / x5) :
    ((∑ x ∈ Finset.Icc xMin x4,
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c4 - c2 - x)),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)))) +
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => (n : ℤ) + 1 - (p.1 : ℤ) * (p.2 : ℤ)) +
      weightedS3 n xMin x4 (a2 + 1) y4 =
    ∑ x ∈ Finset.Icc xMin (x2 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
        ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  have hx4pos : 0 < x4 := lt_of_lt_of_le hxMin hxMin4
  have hx5pos : 0 < x5 := by rw [hx5eq]; omega
  have ha1 : 0 < a2 + 1 := by omega
  have hx5root : x5 = Nat.sqrt (n / (a2 + 1)) + 1 := by
    rw [hx5eq, hx4root]
  have hEndpoint4 :=
    weightedTop_left_sqrt_endpoint_bound n (a2 + 1) x4 y4
      hx4pos hx4root hy4
  have hEndpoint5 :=
    weightedTop_right_sqrt_endpoint_bound n (a2 + 1) x5 y5
      ha1 hx5pos hx5root hy5
  have hline4 :
      ∀ x ∈ Finset.Icc xMin x4,
        c4 - (a2 + 1) * x ≤ n / x := by
    intro x hx
    have hxpos : 0 < x :=
      lt_of_lt_of_le hxMin (Finset.mem_Icc.mp hx).1
    exact weightedTop_c4_line_le_quotient n (a2 + 1) x4 y4 c4 x
      hx4pos hxpos (Finset.mem_Icc.mp hx).2 hy4 hC4form hEndpoint4
  have hline5 :
      ∀ x ∈ Finset.Icc (x5 + 1) (c5 - c2 - 1),
        c5 - (a2 + 1) * x ≤ n / x := by
    intro x hx
    have hx5le : x5 ≤ x := by
      have hxlo := (Finset.mem_Icc.mp hx).1
      omega
    have hxpos : 0 < x := lt_of_lt_of_le hx5pos hx5le
    exact weightedTop_c5_line_le_quotient n (a2 + 1) x5 y5 c5 x
      hx5pos hxpos hx5le hy5 hC5form hEndpoint5
  exact weightedTopLocalS3Telescope
    n xMin x2 x4 x5 a2 y2 y4 y5 c2 c4 c5
    hxMin hxMin4 hx4x2 hx5eq hx4c4 hx5pos hx5cross hcrossx2
    hC2form hC4form hC5form hy4 hy5 hline4 hline5


/--
The integer and natural descriptions of the tangent-band lattice points
have the same weighted sum.  The old-line subtraction is legitimate on the
whole x-interval because c₂=a₂*x₂+y₂ and x≤x₂.
-/
theorem weightedTopNodeHyperbolaBand_sum_eq_nat
    (n a2 x2 x5 c2 c5 y2 : ℕ)
    (hC2form : c2 = a2 * x2 + y2) :
    Finset.sum
        (weightedTopNodeHyperbolaBand n a2 x2 x5 c2 c5)
        (fun p : ℤ × ℤ => (n : ℤ) + 1 - p.1 * p.2) =
      Finset.sum
        (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
        (fun p : ℕ × ℕ => (n : ℤ) + 1 - (p.1 : ℤ) * (p.2 : ℤ)) := by
  classical
  have hmap :
      ∀ p : ℤ × ℤ, p ∈ weightedTopNodeHyperbolaBand n a2 x2 x5 c2 c5 →
        (p.1.toNat, p.2.toNat) ∈
          weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5 := by
    intro p hp
    rcases Finset.mem_filter.mp hp with ⟨hbox, hcond⟩
    rcases Finset.mem_product.mp hbox with ⟨hxbox, hybox⟩
    rcases hcond with ⟨hOldLo, hNewLo, hxy⟩
    have hx0 : 0 ≤ p.1 := by
      have hxlo : (x5 : ℤ) + 1 ≤ p.1 :=
        (Finset.mem_Icc.mp hxbox).1
      omega
    have hy0 : 0 ≤ p.2 := by
      have hylo : (1 : ℤ) ≤ p.2 := (Finset.mem_Icc.mp hybox).1
      omega
    let x : ℕ := p.1.toNat
    let y : ℕ := p.2.toNat
    have hxCast : (x : ℤ) = p.1 := Int.toNat_of_nonneg hx0
    have hyCast : (y : ℤ) = p.2 := Int.toNat_of_nonneg hy0
    have hxloZ : (x5 : ℤ) < (x : ℤ) := by
      simpa [hxCast] using (Finset.mem_Icc.mp hxbox).1
    have hxlo : x5 + 1 ≤ x := by
      exact_mod_cast (show (x5 : ℤ) + 1 ≤ (x : ℤ) by omega)
    have hx2pos : 1 ≤ x2 := by
      have hxloZ := (Finset.mem_Icc.mp hxbox).1
      have hxhiZ := (Finset.mem_Icc.mp hxbox).2
      omega
    have hx2cast : ((x2 - 1 : ℕ) : ℤ) = (x2 : ℤ) - 1 := by
      rw [Nat.cast_sub (by omega)]
      norm_num
    have hxhiZ : (x : ℤ) ≤ (x2 : ℤ) - 1 := by
      simpa [hxCast] using (Finset.mem_Icc.mp hxbox).2
    have hxhiNatZ : (x : ℤ) ≤ ((x2 - 1 : ℕ) : ℤ) := by
      simpa [hx2cast] using hxhiZ
    have hxhi : x ≤ x2 - 1 := by exact_mod_cast hxhiNatZ
    have hxle : x ≤ x2 := by omega
    have hOldBound : a2 * x ≤ c2 := by
      have hmul : a2 * x ≤ a2 * x2 :=
        Nat.mul_le_mul_left a2 hxle
      rw [hC2form]
      omega
    have hOldCast :
        ((c2 - a2 * x + 1 : ℕ) : ℤ) =
          (c2 : ℤ) - (a2 : ℤ) * (x : ℤ) + 1 := by
      rw [Nat.cast_add, Nat.cast_sub hOldBound]
      push_cast
      ring
    have hOldNat : c2 - a2 * x + 1 ≤ y := by
      have h : ((c2 - a2 * x + 1 : ℕ) : ℤ) ≤ (y : ℤ) := by
        simpa [hxCast, hyCast, hOldCast] using hOldLo
      exact_mod_cast h
    have hNewNat :
        (c5 : ℤ) - ((a2 : ℤ) + 1) * (x : ℤ) + 1 ≤ (y : ℤ) := by
      simpa [hxCast, hyCast] using hNewLo
    have hxyNat : x * y ≤ n := by
      have h : (x : ℤ) * (y : ℤ) ≤ (n : ℤ) := by
        simpa [hxCast, hyCast] using hxy
      exact_mod_cast h
    have hyloZ : (1 : ℤ) ≤ (y : ℤ) := by
      simpa [hyCast] using (Finset.mem_Icc.mp hybox).1
    have hyhiZ : (y : ℤ) ≤ (n : ℤ) := by
      simpa [hyCast] using (Finset.mem_Icc.mp hybox).2
    have hylo : 1 ≤ y := by exact_mod_cast hyloZ
    have hyhi : y ≤ n := by exact_mod_cast hyhiZ
    exact Finset.mem_filter.mpr
      ⟨Finset.mem_product.mpr
        ⟨Finset.mem_Icc.mpr ⟨hxlo, hxhi⟩,
          Finset.mem_Icc.mpr ⟨hylo, hyhi⟩⟩,
        ⟨hOldNat, hNewNat, hxyNat⟩⟩
  have hinj :
      ∀ (p₁ : ℤ × ℤ) (_hp₁ : p₁ ∈
          weightedTopNodeHyperbolaBand n a2 x2 x5 c2 c5)
        (p₂ : ℤ × ℤ) (_hp₂ : p₂ ∈
          weightedTopNodeHyperbolaBand n a2 x2 x5 c2 c5),
        (p₁.1.toNat, p₁.2.toNat) = (p₂.1.toNat, p₂.2.toNat) →
          p₁ = p₂ := by
    intro p₁ hp₁ p₂ hp₂ h
    have hp₁box := (Finset.mem_filter.mp hp₁).1
    have hp₂box := (Finset.mem_filter.mp hp₂).1
    rcases Finset.mem_product.mp hp₁box with ⟨hx₁, hy₁⟩
    rcases Finset.mem_product.mp hp₂box with ⟨hx₂, hy₂⟩
    have hx₁nonneg : 0 ≤ p₁.1 := by
      have := (Finset.mem_Icc.mp hx₁).1
      omega
    have hy₁nonneg : 0 ≤ p₁.2 := by
      have := (Finset.mem_Icc.mp hy₁).1
      omega
    have hx₂nonneg : 0 ≤ p₂.1 := by
      have := (Finset.mem_Icc.mp hx₂).1
      omega
    have hy₂nonneg : 0 ≤ p₂.2 := by
      have := (Finset.mem_Icc.mp hy₂).1
      omega
    apply Prod.ext
    · calc
        p₁.1 = (p₁.1.toNat : ℤ) :=
          (Int.toNat_of_nonneg hx₁nonneg).symm
        _ = (p₂.1.toNat : ℤ) := by
          exact_mod_cast (congrArg Prod.fst h)
        _ = p₂.1 := Int.toNat_of_nonneg hx₂nonneg
    · calc
        p₁.2 = (p₁.2.toNat : ℤ) :=
          (Int.toNat_of_nonneg hy₁nonneg).symm
        _ = (p₂.2.toNat : ℤ) := by
          exact_mod_cast (congrArg Prod.snd h)
        _ = p₂.2 := Int.toNat_of_nonneg hy₂nonneg
  have hsurj :
      ∀ q : ℕ × ℕ,
        q ∈ weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5 →
        ∃ p : ℤ × ℤ,
          ∃ (_hp : p ∈ weightedTopNodeHyperbolaBand n a2 x2 x5 c2 c5),
            (p.1.toNat, p.2.toNat) = q := by
    intro q hq
    rcases Finset.mem_filter.mp hq with ⟨hbox, hcond⟩
    rcases Finset.mem_product.mp hbox with ⟨hxbox, hybox⟩
    rcases hcond with ⟨hOldLo, hNewLo, hxy⟩
    let p : ℤ × ℤ := ((q.1 : ℤ), (q.2 : ℤ))
    refine ⟨p, ?_⟩
    refine ⟨?_, ?_⟩
    · apply Finset.mem_filter.mpr
      refine ⟨Finset.mem_product.mpr ?_, ?_⟩
      · have hxloZ : (x5 : ℤ) + 1 ≤ (q.1 : ℤ) := by
          exact_mod_cast (Finset.mem_Icc.mp hxbox).1
        have hxhiNat : q.1 ≤ x2 - 1 := (Finset.mem_Icc.mp hxbox).2
        have hx2pos : 1 ≤ x2 := by omega
        have hx2cast : ((x2 - 1 : ℕ) : ℤ) = (x2 : ℤ) - 1 := by
          rw [Nat.cast_sub (by omega)]
          norm_num
        have hxhiZ : (q.1 : ℤ) ≤ (x2 : ℤ) - 1 := by
          have hcast : (q.1 : ℤ) ≤ ((x2 - 1 : ℕ) : ℤ) := by
            exact_mod_cast hxhiNat
          simpa [hx2cast] using hcast
        have hyloZ : (1 : ℤ) ≤ (q.2 : ℤ) := by
          exact_mod_cast (Finset.mem_Icc.mp hybox).1
        have hyhiZ : (q.2 : ℤ) ≤ (n : ℤ) := by
          exact_mod_cast (Finset.mem_Icc.mp hybox).2
        exact ⟨Finset.mem_Icc.mpr ⟨hxloZ, hxhiZ⟩,
          Finset.mem_Icc.mpr ⟨hyloZ, hyhiZ⟩⟩
      · refine ⟨?_, ?_, ?_⟩
        · have hxle : q.1 ≤ x2 := by
            have hxhi := (Finset.mem_Icc.mp hxbox).2
            omega
          have hOldBound : a2 * q.1 ≤ c2 := by
            have hmul : a2 * q.1 ≤ a2 * x2 :=
              Nat.mul_le_mul_left a2 hxle
            rw [hC2form]
            omega
          have hOldCast :
              ((c2 - a2 * q.1 + 1 : ℕ) : ℤ) =
                (c2 : ℤ) - (a2 : ℤ) * (q.1 : ℤ) + 1 := by
            rw [Nat.cast_add, Nat.cast_sub hOldBound]
            push_cast
            ring
          have hz : ((c2 - a2 * q.1 + 1 : ℕ) : ℤ) ≤
              (q.2 : ℤ) := by
            exact_mod_cast hOldLo
          rw [hOldCast] at hz
          exact hz
        · exact hNewLo
        · have hxyZ : (q.1 : ℤ) * (q.2 : ℤ) ≤ (n : ℤ) := by
            exact_mod_cast hxy
          simpa [p] using hxyZ
    · simp [p]
  refine Finset.sum_bij
    (fun p (_hp : p ∈ weightedTopNodeHyperbolaBand n a2 x2 x5 c2 c5) =>
      (p.1.toNat, p.2.toNat))
    hmap hinj hsurj ?_
  intro p hp
  rcases Finset.mem_filter.mp hp with ⟨hbox, _⟩
  rcases Finset.mem_product.mp hbox with ⟨hxbox, hybox⟩
  have hx0 : 0 ≤ p.1 := by
    have := (Finset.mem_Icc.mp hxbox).1
    omega
  have hy0 : 0 ≤ p.2 := by
    have := (Finset.mem_Icc.mp hybox).1
    omega
  simp [Int.toNat_of_nonneg hx0, Int.toNat_of_nonneg hy0]

/--
The exact telescoping obligation for one active top-loop iteration.

The state transition is the one in the Python implementation:
`(a₂,x₂,y₂,c₂) ↦ (a₂+1,x₄,y₄,c₄)`.  This proposition says that the
polygon contribution and the weighted SR node contribution account for
precisely the loss in the residual S3 region.  The stopping case is
vacuous; no geometric assumptions are hidden in the definition.
-/
def weightedTopStepExact
    (n xMin C a2 x2 y2 c2 : ℕ) : Prop :=
  let a1 := a2 + 1
  let xMax := Nat.sqrt n
  let x4 := Nat.sqrt (n / a1)
  if x4 ≤ xMin ∨ x4 ≥ xMax then
    True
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
        weightedS3 n xMin x4 a1 y4 =
      weightedS3 n xMin x2 a2 y2

/--
If every active top-loop step satisfies the residual-difference identity,
then the complete finite loop telescopes to the final S3 tail.  This is the
induction theorem that turns the local geometric partition into correctness
of the top-level recursion.
-/
theorem weightedTopLoop_eq_weightedS3_of_stepExact
    (n xMin C : ℕ)
    (hstep : ∀ a2 x2 y2 c2,
      weightedTopStepExact n xMin C a2 x2 y2 c2) :
    ∀ fuel a2 x2 y2 c2,
      weightedTopLoop n xMin C fuel a2 x2 y2 c2 =
        weightedS3 n xMin x2 a2 y2 := by
  intro fuel
  induction fuel with
  | zero =>
      intro a2 x2 y2 c2
      rfl
  | succ fuel ih =>
      intro a2 x2 y2 c2
      let a1 := a2 + 1
      let xMax := Nat.sqrt n
      let x4 := Nat.sqrt (n / a1)
      let y4 := n / x4
      let c4 := a1 * x4 + y4
      let x5 := x4 + 1
      let y5 := n / x5
      let c5 := a1 * x5 + y5
      let w := a1 * x2 + y2 - c5
      let h := a2 * x5 + y5 - c2
      let F : Farey := ⟨a1, 1, a2, 1, by omega⟩
      let N : Node := ⟨w, h, c5, c2, F⟩
      by_cases hstop' : x4 ≤ xMin ∨ x4 ≥ xMax
      · simp [weightedTopLoop, a1, xMax, x4, hstop']
      · have hstep' :
            weightedTopM n xMin c2 a2 c4 c5 x5 +
                weightedRun n C (Nat.sqrt n) N +
                weightedS3 n xMin x4 a1 y4 =
              weightedS3 n xMin x2 a2 y2 := by
          simpa [weightedTopStepExact, a1, xMax, x4, y4, c4,
            x5, y5, c5, w, h, F, N, hstop'] using
              hstep a2 x2 y2 c2
        calc
          weightedTopLoop n xMin C (fuel + 1) a2 x2 y2 c2 =
              weightedTopM n xMin c2 a2 c4 c5 x5 +
                weightedRun n C (Nat.sqrt n) N +
                weightedTopLoop n xMin C fuel a1 x4 y4 c4 := by
                  simp [weightedTopLoop, a1, xMax, x4, y4, c4,
                    x5, y5, c5, w, h, F, N, hstop']
          _ = weightedTopM n xMin c2 a2 c4 c5 x5 +
                weightedRun n C (Nat.sqrt n) N +
                weightedS3 n xMin x4 a1 y4 := by
                  rw [ih a1 x4 y4 c4]
          _ = weightedS3 n xMin x2 a2 y2 := hstep'

/-- The arithmetic shape of a state visited by the top-level loop. -/
def WeightedTopSquareRootState
    (n a2 x2 y2 c2 : ℕ) : Prop :=
  0 < a2 ∧
    x2 = Nat.sqrt (n / a2) ∧
    y2 = n / x2 ∧
    c2 = a2 * x2 + y2

/-- The initial state of the loop satisfies the square-root invariant. -/
theorem weightedTopInitialSquareRootState (n : ℕ) :
    WeightedTopSquareRootState n 1 (Nat.sqrt n)
      (n / Nat.sqrt n) (Nat.sqrt n + n / Nat.sqrt n) := by
  refine ⟨by omega, ?_, rfl, ?_⟩
  · simp
  · simp

/-- Every successor state generated by the loop satisfies the invariant. -/
theorem weightedTopNextSquareRootState (n a2 : ℕ) :
    WeightedTopSquareRootState n (a2 + 1)
      (Nat.sqrt (n / (a2 + 1)))
      (n / Nat.sqrt (n / (a2 + 1)))
      ((a2 + 1) * Nat.sqrt (n / (a2 + 1)) +
        n / Nat.sqrt (n / (a2 + 1))) := by
  exact ⟨by omega, rfl, rfl, rfl⟩

/--
The top-loop telescope only needs the one-step identity on reachable
square-root states.  This strengthens the usable interface: it does not
require an identity for arbitrary, unreachable tuples.
-/
theorem weightedTopLoop_eq_weightedS3_of_stateStepExact
    (n xMin C : ℕ)
    (hstep : ∀ a2 x2 y2 c2,
      WeightedTopSquareRootState n a2 x2 y2 c2 →
      weightedTopStepExact n xMin C a2 x2 y2 c2) :
    ∀ fuel a2 x2 y2 c2,
      WeightedTopSquareRootState n a2 x2 y2 c2 →
      weightedTopLoop n xMin C fuel a2 x2 y2 c2 =
        weightedS3 n xMin x2 a2 y2 := by
  intro fuel
  induction fuel with
  | zero =>
      intro a2 x2 y2 c2 hstate
      rfl
  | succ fuel ih =>
      intro a2 x2 y2 c2 hstate
      let a1 := a2 + 1
      let xMax := Nat.sqrt n
      let x4 := Nat.sqrt (n / a1)
      let y4 := n / x4
      let c4 := a1 * x4 + y4
      let x5 := x4 + 1
      let y5 := n / x5
      let c5 := a1 * x5 + y5
      let w := a1 * x2 + y2 - c5
      let h := a2 * x5 + y5 - c2
      let F : Farey := ⟨a1, 1, a2, 1, by omega⟩
      let N : Node := ⟨w, h, c5, c2, F⟩
      by_cases hstop' : x4 ≤ xMin ∨ x4 ≥ xMax
      · simp [weightedTopLoop, a1, xMax, x4, hstop']
      · have hstep' :
            weightedTopM n xMin c2 a2 c4 c5 x5 +
                weightedRun n C (Nat.sqrt n) N +
                weightedS3 n xMin x4 a1 y4 =
              weightedS3 n xMin x2 a2 y2 := by
          simpa [weightedTopStepExact, a1, xMax, x4, y4, c4,
            x5, y5, c5, w, h, F, N, hstop'] using
              hstep a2 x2 y2 c2 hstate
        have hnext : WeightedTopSquareRootState n a1 x4 y4 c4 := by
          exact weightedTopNextSquareRootState n a2
        calc
          weightedTopLoop n xMin C (fuel + 1) a2 x2 y2 c2 =
              weightedTopM n xMin c2 a2 c4 c5 x5 +
                weightedRun n C (Nat.sqrt n) N +
                weightedTopLoop n xMin C fuel a1 x4 y4 c4 := by
                  simp [weightedTopLoop, a1, xMax, x4, y4, c4,
                    x5, y5, c5, w, h, F, N, hstop']
          _ = weightedTopM n xMin c2 a2 c4 c5 x5 +
                weightedRun n C (Nat.sqrt n) N +
                weightedS3 n xMin x4 a1 y4 := by
                  rw [ih a1 x4 y4 c4 hnext]
          _ = weightedS3 n xMin x2 a2 y2 := hstep'

/-- The initial loop telescopes using the reachable-state local identity. -/
theorem weightedTopInitialLoop_eq_sqrtHalfRegion_of_stateStepExact
    (n xMin C : ℕ) (hn : 0 < n) (hxMin : 1 ≤ xMin)
    (hxMinMax : xMin ≤ Nat.sqrt n)
    (hstep : ∀ a2 x2 y2 c2,
      WeightedTopSquareRootState n a2 x2 y2 c2 →
      weightedTopStepExact n xMin C a2 x2 y2 c2) :
    weightedS1 n xMin +
        weightedS2 n xMin (Nat.sqrt n) (n / Nat.sqrt n) +
        weightedTopLoop n xMin C (n + 1) 1 (Nat.sqrt n)
          (n / Nat.sqrt n) (Nat.sqrt n + n / Nat.sqrt n) =
      ∑ x ∈ Finset.Icc (1 : ℕ) (Nat.sqrt n),
        ∑ y ∈ Finset.Icc (1 : ℕ) (n / x),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  have hloop :
      weightedTopLoop n xMin C (n + 1) 1 (Nat.sqrt n)
          (n / Nat.sqrt n) (Nat.sqrt n + n / Nat.sqrt n) =
        weightedS3 n xMin (Nat.sqrt n) 1 (n / Nat.sqrt n) :=
    weightedTopLoop_eq_weightedS3_of_stateStepExact n xMin C hstep
      (n + 1) 1 (Nat.sqrt n) (n / Nat.sqrt n)
      (Nat.sqrt n + n / Nat.sqrt n)
      (weightedTopInitialSquareRootState n)
  rw [hloop]
  exact weightedS1_add_weightedS2_add_weightedS3_eq_sqrtHalfRegion
    n xMin hn hxMin hxMinMax

/--
Consequently, once the local step identity is proved for every active state,
the top loop starting from the square-root state reconstructs the entire
half-hyperbola sum.  This makes the one-step residual partition the sole
remaining obligation at the top-loop level.
-/
theorem weightedTopInitialLoop_eq_sqrtHalfRegion_of_stepExact
    (n xMin C : ℕ) (hn : 0 < n) (hxMin : 1 ≤ xMin)
    (hxMinMax : xMin ≤ Nat.sqrt n)
    (hstep : ∀ a2 x2 y2 c2,
      weightedTopStepExact n xMin C a2 x2 y2 c2) :
    weightedS1 n xMin +
        weightedS2 n xMin (Nat.sqrt n) (n / Nat.sqrt n) +
        weightedTopLoop n xMin C (n + 1) 1 (Nat.sqrt n)
          (n / Nat.sqrt n) (Nat.sqrt n + n / Nat.sqrt n) =
      ∑ x ∈ Finset.Icc (1 : ℕ) (Nat.sqrt n),
        ∑ y ∈ Finset.Icc (1 : ℕ) (n / x),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  have hloop :=
    weightedTopLoop_eq_weightedS3_of_stepExact n xMin C hstep
      (n + 1) 1 (Nat.sqrt n) (n / Nat.sqrt n)
      (Nat.sqrt n + n / Nat.sqrt n)
  rw [hloop]
  exact weightedS1_add_weightedS2_add_weightedS3_eq_sqrtHalfRegion
    n xMin hn hxMin hxMinMax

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


/--
At a genuine branch, the polygon contribution and the two child sums are
exactly the three parent-coordinate strips they occupy.  This is the
algebraic/reindexing part of the branch partition; the remaining geometric
input is that these strips exhaust the points below the node hyperbola.
-/
theorem weightedBranchContributions_eq_parentStrips
    (n : ℕ) (N : Node) (u4 v4 v5 : ℕ)
    (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ N.h)
    (hu7w : u4 + 1 + v5 ≤ N.w) :
    weightedPolygonN n N
        (polygonNMoments u4 v4 (u4 + 1) v5) +
      (∑ u ∈ Finset.Icc (1 : ℕ) u4,
        ∑ v ∈ Finset.Icc (1 : ℕ) ((N.child1 u4 (u4 + v4)).h),
          weightedPoint n (N.child1 u4 (u4 + v4)) u v) +
      (∑ u ∈ Finset.Icc (1 : ℕ) ((N.child2 (u4 + 1 + v5) v5).w),
        ∑ v ∈ Finset.Icc (1 : ℕ) v5,
          weightedPoint n (N.child2 (u4 + 1 + v5) v5) u v) =
      (∑ u ∈ Finset.Icc (1 : ℕ) u4,
        ∑ v ∈ Finset.Icc (1 : ℕ) (u4 + v4 - u),
          weightedPoint n N u v) +
      (∑ u ∈ Finset.Icc (u4 + 1) (u4 + v5),
        ∑ v ∈ Finset.Icc (1 : ℕ) (u4 + 1 + v5 - u),
          weightedPoint n N u v) +
      (∑ u ∈ Finset.Icc (1 : ℕ) u4,
        ∑ v ∈ Finset.Icc (u4 + v4 - u + 1) (N.h - u),
          weightedPoint n N u v) +
      (∑ v ∈ Finset.Icc (1 : ℕ) v5,
        ∑ u ∈ Finset.Icc (u4 + 1 + v5 - v + 1) (N.w - v),
          weightedPoint n N u v) := by
  have hpoly :=
    weightedPolygonN_eq_two_triangle_region n N u4 v4 (u4 + 1) v5
      (by omega) (by omega)
  have hleft :=
    weightedChild1_eq_parentStrip n N u4 (u4 + v4)
      (by omega) (by omega)
  have hright :=
    weightedChild2_eq_parentStrip n N (u4 + 1 + v5) v5
      hu7w (by omega)
  have hchild1height :
      (N.child1 u4 (u4 + v4)).h = N.h - (u4 + v4) := rfl
  have hchild2width :
      (N.child2 (u4 + 1 + v5) v5).w =
        N.w - (u4 + 1 + v5) := rfl
  rw [hpoly, hchild1height, hchild2width, hleft, hright]
  simp [Nat.add_sub_cancel_left]



/--
After combining each polygon triangle with its corresponding child strip,
a nondegenerate SR branch is exactly two complementary parent-coordinate
wedges: the left wedge is summed by columns, the right wedge by rows.
-/
theorem weightedBranchContributions_eq_twoWedges
    (n : ℕ) (N : Node) (u4 v4 v5 : ℕ)
    (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ N.h)
    (hu7w : u4 + 1 + v5 ≤ N.w) :
    weightedPolygonN n N (polygonNMoments u4 v4 (u4 + 1) v5) +
      (∑ u ∈ Finset.Icc (1 : ℕ) ((N.child1 u4 (u4 + v4)).w),
        ∑ v ∈ Finset.Icc (1 : ℕ) ((N.child1 u4 (u4 + v4)).h),
          weightedPoint n (N.child1 u4 (u4 + v4)) u v) +
      (∑ u ∈ Finset.Icc (1 : ℕ) ((N.child2 (u4 + 1 + v5) v5).w),
        ∑ v ∈ Finset.Icc (1 : ℕ) ((N.child2 (u4 + 1 + v5) v5).h),
          weightedPoint n (N.child2 (u4 + 1 + v5) v5) u v) =
      (∑ u ∈ Finset.Icc (1 : ℕ) u4,
        ∑ v ∈ Finset.Icc (1 : ℕ) (N.h - u),
          weightedPoint n N u v) +
      (∑ v ∈ Finset.Icc (1 : ℕ) v5,
        ∑ u ∈ Finset.Icc (u4 + 1) (N.w - v),
          weightedPoint n N u v) := by
  let f : ℕ → ℕ → ℤ := fun u v => weightedPoint n N u v
  let A : ℤ :=
    ∑ u ∈ Finset.Icc (1 : ℕ) u4,
      ∑ v ∈ Finset.Icc (1 : ℕ) (u4 + v4 - u), f u v
  let B : ℤ :=
    ∑ u ∈ Finset.Icc (u4 + 1) (u4 + v5),
      ∑ v ∈ Finset.Icc (1 : ℕ) (u4 + 1 + v5 - u), f u v
  let C : ℤ :=
    ∑ u ∈ Finset.Icc (1 : ℕ) u4,
      ∑ v ∈ Finset.Icc (u4 + v4 - u + 1) (N.h - u), f u v
  let D : ℤ :=
    ∑ v ∈ Finset.Icc (1 : ℕ) v5,
      ∑ u ∈ Finset.Icc (u4 + 1 + v5 - v + 1) (N.w - v), f u v
  let leftWedge : ℤ :=
    ∑ u ∈ Finset.Icc (1 : ℕ) u4,
      ∑ v ∈ Finset.Icc (1 : ℕ) (N.h - u), f u v
  let rightWedge : ℤ :=
    ∑ v ∈ Finset.Icc (1 : ℕ) v5,
      ∑ u ∈ Finset.Icc (u4 + 1) (N.w - v), f u v
  have hbase :=
    weightedBranchContributions_eq_parentStrips n N u4 v4 v5
      hv4 hv5 hv6h hu7w
  have hleft : A + C = leftWedge := by
    dsimp [A, C, leftWedge, f]
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro u hu
    have hu1 : 1 ≤ u := (Finset.mem_Icc.mp hu).1
    have hu4 : u ≤ u4 := (Finset.mem_Icc.mp hu).2
    have hend : (u4 + v4 - u) + (N.h - (u4 + v4)) = N.h - u := by omega
    have hconcat := weightedTop_sum_Icc_concat 1 (u4 + v4 - u)
      (N.h - (u4 + v4)) (by omega) (fun v => weightedPoint n N u v)
    simpa [hend] using hconcat
  have hpolyRight :
      B =
        ∑ v ∈ Finset.Icc (1 : ℕ) v5,
          ∑ u ∈ Finset.Icc (u4 + 1) (u4 + 1 + v5 - v),
            f u v := by
    have hcols :
        triSum v5 u4 f = B := by
      rw [weightedTop_triSum_eq_columns]
      dsimp [B]
      have hupper : u4 + v5 + 1 = u4 + 1 + v5 := by omega
      rw [hupper]
    rw [← hcols, weightedTop_triSum_eq_rows]
    apply Finset.sum_congr rfl
    intro v hv
    simp only [f]
    have hvle : v ≤ v5 := (Finset.mem_Icc.mp hv).2
    have hupper : u4 + v5 - v + 1 = u4 + 1 + v5 - v := by omega
    rw [hupper]
  have hright : B + D = rightWedge := by
    dsimp [D, rightWedge, f]
    rw [hpolyRight]
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro v hv
    have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
    have hv5 : v ≤ v5 := (Finset.mem_Icc.mp hv).2
    have hend :
        (u4 + 1 + v5 - v) + (N.w - (u4 + 1 + v5)) = N.w - v := by omega
    have hconcat := weightedTop_sum_Icc_concat (u4 + 1)
      (u4 + 1 + v5 - v) (N.w - (u4 + 1 + v5))
      (by omega) (fun u => weightedPoint n N u v)
    simpa [hend] using hconcat
  have hchild1width :
      (N.child1 u4 (u4 + v4)).w = u4 := rfl
  have hchild2height :
      (N.child2 (u4 + 1 + v5) v5).h = v5 := rfl
  rw [hchild1width, hchild2height]
  rw [hbase]
  change A + B + C + D = leftWedge + rightWedge
  calc
    A + B + C + D = (A + C) + (B + D) := by ring
    _ = leftWedge + rightWedge := by rw [hleft, hright]



/--
Conditional exact correctness for a genuine SR split.

The assumptions are now separated into the two geometric statements that
the arithmetic development must establish:
* every feasible parent point lies in one of the two child wedges;
* the two polygon triangles are wholly feasible.

Unlike an unfiltered-child argument, both child terms below retain their
hyperbola predicates.
-/
theorem weightedRegionSpec_eq_polygon_add_children_of_geometry
    (n : ℕ) (N : Node) (u4 v4 v5 : ℕ)
    (hu4 : 0 < u4) (hv4 : 0 < v4) (hv5 : 0 < v5)
    (hv6h : u4 + v4 ≤ N.h)
    (hu7w : u4 + 1 + v5 ≤ N.w)
    (hv5h : v5 ≤ N.h)
    (hCover : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        N.H u v ≤ (n : ℤ) →
          (u ≤ u4 ∧ u + v ≤ N.h) ∨
            (u4 < u ∧ v ≤ v5 ∧ u + v ≤ N.w))
    (hPolyLeft : ∀ u ∈ Finset.Icc (1 : ℕ) u4,
      ∀ v ∈ Finset.Icc (1 : ℕ) (u4 + v4 - u),
        N.H u v ≤ (n : ℤ))
    (hPolyRight : ∀ v ∈ Finset.Icc (1 : ℕ) v5,
      ∀ u ∈ Finset.Icc (u4 + 1) (u4 + 1 + v5 - v),
        N.H u v ≤ (n : ℤ)) :
    Node.weightedRegionSpec n N =
      weightedPolygonN n N (polygonNMoments u4 v4 (u4 + 1) v5) +
        Node.weightedRegionSpec n (N.child1 u4 (u4 + v4)) +
        Node.weightedRegionSpec n (N.child2 (u4 + 1 + v5) v5) := by
  classical
  let v6 : ℕ := u4 + v4
  let u7 : ℕ := u4 + 1 + v5
  let f : ℕ → ℕ → ℤ := fun u v => weightedPoint n N u v
  let col : ℕ → ℤ := fun u =>
    ∑ v ∈ Finset.Icc (1 : ℕ) N.h,
      if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0
  let row : ℕ → ℤ := fun v =>
    ∑ u ∈ Finset.Icc (u4 + 1) N.w,
      if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0
  let leftPrefix : ℕ → ℤ := fun u =>
    ∑ v ∈ Finset.Icc (1 : ℕ) (v6 - u), weightedPoint n N u v
  let leftTail : ℕ → ℤ := fun u =>
    ∑ v ∈ Finset.Icc (v6 - u + 1) (N.h - u),
      if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0
  let rightPrefix : ℕ → ℤ := fun v =>
    ∑ u ∈ Finset.Icc (u4 + 1) (u7 - v), weightedPoint n N u v
  let rightTail : ℕ → ℤ := fun v =>
    ∑ u ∈ Finset.Icc (u7 - v + 1) (N.w - v),
      if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0

  have hv6h' : v6 ≤ N.h := by dsimp [v6]; omega
  have hu7w' : u7 ≤ N.w := by dsimp [u7]; omega

  have hLeftColumn (u : ℕ) (hu : u ∈ Finset.Icc (1 : ℕ) u4) :
      col u = leftPrefix u + leftTail u := by
    have hCoverColumn :
        ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
          N.H u v ≤ (n : ℤ) → v ≤ N.h - u := by
      intro v hv hH
      have hu4 : u ≤ u4 := (Finset.mem_Icc.mp hu).2
      rcases hCover u (by
        simp only [Finset.mem_Icc]
        exact ⟨(Finset.mem_Icc.mp hu).1, le_trans (Finset.mem_Icc.mp hu).2
          (by omega)⟩) v hv hH with hleft | hright
      · omega
      · omega
    have hsplit := weightedTop_filtered_column_split n N u v6
      (Finset.mem_Icc.mp hu).1 hv6h'
      (by
        intro v hv
        exact hPolyLeft u hu v (by simpa [v6] using hv))
      hCoverColumn
    simpa [col, leftPrefix, leftTail] using hsplit

  have hLeft :
      (∑ u ∈ Finset.Icc (1 : ℕ) u4, col u) =
        (∑ u ∈ Finset.Icc (1 : ℕ) u4, leftPrefix u) +
          Node.weightedRegionSpec n (N.child1 u4 v6) := by
    calc
      (∑ u ∈ Finset.Icc (1 : ℕ) u4, col u) =
          ∑ u ∈ Finset.Icc (1 : ℕ) u4,
            (leftPrefix u + leftTail u) := by
              apply Finset.sum_congr rfl
              intro u hu
              exact hLeftColumn u hu
      _ = (∑ u ∈ Finset.Icc (1 : ℕ) u4, leftPrefix u) +
            ∑ u ∈ Finset.Icc (1 : ℕ) u4, leftTail u := by
              rw [Finset.sum_add_distrib]
      _ = _ := by
        have hChild :=
          weightedChild1Region_eq_parentFilteredStrip n N u4 v6
            hv6h' (by dsimp [v6]; omega)
        rw [← hChild]

  have hRightRow (v : ℕ) (hv : v ∈ Finset.Icc (1 : ℕ) v5) :
      row v = rightPrefix v + rightTail v := by
    have hv1 : 1 ≤ v := (Finset.mem_Icc.mp hv).1
    have hv5' : v ≤ v5 := (Finset.mem_Icc.mp hv).2
    have hCoverRow :
        ∀ u ∈ Finset.Icc (u4 + 1) N.w,
          N.H u v ≤ (n : ℤ) → u ≤ N.w - v := by
      intro u hu hH
      have hu4lt : u4 < u := by
        have huLower := (Finset.mem_Icc.mp hu).1
        omega
      have hvParent : v ∈ Finset.Icc (1 : ℕ) N.h :=
        Finset.mem_Icc.mpr ⟨hv1, le_trans hv5' hv5h⟩
      have huParent : u ∈ Finset.Icc (1 : ℕ) N.w :=
        Finset.mem_Icc.mpr ⟨by omega, (Finset.mem_Icc.mp hu).2⟩
      rcases hCover u huParent v hvParent hH with hleft | hright
      · omega
      · omega
    have hsplit := weightedTop_filtered_row_split n N v u4 u7
      hu7w' hv1 (by dsimp [u7]; omega)
      (by
        intro u hu
        exact hPolyRight v hv u (by simpa [u7] using hu))
      hCoverRow
    simpa [row, rightPrefix, rightTail] using hsplit

  have hRight :
      (∑ v ∈ Finset.Icc (1 : ℕ) v5, row v) =
        (∑ v ∈ Finset.Icc (1 : ℕ) v5, rightPrefix v) +
          Node.weightedRegionSpec n (N.child2 u7 v5) := by
    calc
      (∑ v ∈ Finset.Icc (1 : ℕ) v5, row v) =
          ∑ v ∈ Finset.Icc (1 : ℕ) v5,
            (rightPrefix v + rightTail v) := by
              apply Finset.sum_congr rfl
              intro v hv
              exact hRightRow v hv
      _ = (∑ v ∈ Finset.Icc (1 : ℕ) v5, rightPrefix v) +
            ∑ v ∈ Finset.Icc (1 : ℕ) v5, rightTail v := by
              rw [Finset.sum_add_distrib]
      _ = _ := by
        have hChild :=
          weightedChild2Region_eq_parentFilteredStrip n N u7 v5
            hu7w' (by dsimp [u7]; omega)
        rw [← hChild]

  have hRightTailZero :
      (∑ v ∈ Finset.Icc (v5 + 1) N.h, row v) = 0 := by
    apply Finset.sum_eq_zero
    intro v hv
    apply Finset.sum_eq_zero
    intro u hu
    have hnot : ¬ N.H u v ≤ (n : ℤ) := by
      intro hH
      have hv5lt : v5 < v := by
        have hvLower := (Finset.mem_Icc.mp hv).1
        omega
      have hu4lt : u4 < u := by
        have huLower := (Finset.mem_Icc.mp hu).1
        omega
      have hvParent : v ∈ Finset.Icc (1 : ℕ) N.h :=
        Finset.mem_Icc.mpr ⟨by omega, (Finset.mem_Icc.mp hv).2⟩
      have huParent : u ∈ Finset.Icc (1 : ℕ) N.w :=
        Finset.mem_Icc.mpr ⟨by omega, (Finset.mem_Icc.mp hu).2⟩
      rcases hCover u huParent v hvParent hH with hleft | hright
      · omega
      · omega
    simp [hnot, row]

  have hRightAll :
      (∑ v ∈ Finset.Icc (1 : ℕ) N.h, row v) =
        ∑ v ∈ Finset.Icc (1 : ℕ) v5, row v := by
    have hconcat := weightedTop_sum_Icc_concat 1 v5 (N.h - v5)
      (by omega) row
    have hEnd : v5 + (N.h - v5) = N.h :=
      Nat.add_sub_of_le hv5h
    rw [hEnd] at hconcat
    calc
      (∑ v ∈ Finset.Icc (1 : ℕ) N.h, row v) =
          (∑ v ∈ Finset.Icc (1 : ℕ) v5, row v) +
            (∑ v ∈ Finset.Icc (v5 + 1) N.h, row v) := hconcat.symm
      _ = _ := by rw [hRightTailZero]; simp

  have hSplitColumns :
      Node.weightedRegionSpec n N =
        (∑ u ∈ Finset.Icc (1 : ℕ) u4, col u) +
          (∑ u ∈ Finset.Icc (u4 + 1) N.w, col u) := by
    rw [weightedRegionSpec_eq_columns]
    have hconcat := weightedTop_sum_Icc_concat 1 u4 (N.w - u4)
      (by omega) col
    have hEnd : u4 + (N.w - u4) = N.w :=
      Nat.add_sub_of_le (by omega)
    rw [hEnd] at hconcat
    exact hconcat.symm

  have hSwapRight :
      (∑ u ∈ Finset.Icc (u4 + 1) N.w,
        ∑ v ∈ Finset.Icc (1 : ℕ) N.h,
          if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0) =
      ∑ v ∈ Finset.Icc (1 : ℕ) N.h, row v := by
    rw [Finset.sum_comm]

  have hPolyRightRows :
      (∑ u ∈ Finset.Icc (u4 + 1) (u4 + v5),
        ∑ v ∈ Finset.Icc (1 : ℕ) (u4 + 1 + v5 - u),
          weightedPoint n N u v) =
      ∑ v ∈ Finset.Icc (1 : ℕ) v5, rightPrefix v := by
    have hCols :
        triSum v5 u4 f =
          ∑ u ∈ Finset.Icc (u4 + 1) (u4 + v5),
            ∑ v ∈ Finset.Icc (1 : ℕ) (u4 + v5 + 1 - u),
              f u v := by
      exact weightedTop_triSum_eq_columns v5 u4 f
    have hRows :
        triSum v5 u4 f =
          ∑ v ∈ Finset.Icc (1 : ℕ) v5,
            ∑ u ∈ Finset.Icc (u4 + 1) (u4 + v5 - v + 1),
              f u v := by
      simpa [f, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm] using
        (weightedTop_triSum_eq_rows v5 u4 f)
    calc
      (∑ u ∈ Finset.Icc (u4 + 1) (u4 + v5),
        ∑ v ∈ Finset.Icc (1 : ℕ) (u4 + 1 + v5 - u),
          weightedPoint n N u v) = triSum v5 u4 f := by
            rw [hCols]
            apply Finset.sum_congr rfl
            intro u hu
            have hupper : u4 + 1 + v5 - u = u4 + v5 + 1 - u := by omega
            rw [hupper]
      _ = _ := by
        rw [hRows]
        apply Finset.sum_congr rfl
        intro v hv
        dsimp [rightPrefix, u7]
        have hupper : u4 + v5 - v + 1 = u4 + 1 + v5 - v := by
          have hvle : v ≤ v5 := (Finset.mem_Icc.mp hv).2
          omega
        rw [hupper]

  have hPoly :
      weightedPolygonN n N (polygonNMoments u4 v4 (u4 + 1) v5) =
        (∑ u ∈ Finset.Icc (1 : ℕ) u4, leftPrefix u) +
          (∑ v ∈ Finset.Icc (1 : ℕ) v5, rightPrefix v) := by
    have hTriangles :=
      weightedPolygonN_eq_two_triangle_region n N u4 v4 (u4 + 1) v5
        (by omega) (by omega)
    have hfirst : u4 + 1 - 1 = u4 := by omega
    have hsecond : u4 + 1 + v5 - 1 = u4 + v5 := by omega
    rw [hTriangles, hfirst, hsecond, hPolyRightRows]

  calc
    Node.weightedRegionSpec n N =
        (∑ u ∈ Finset.Icc (1 : ℕ) u4, col u) +
          (∑ u ∈ Finset.Icc (u4 + 1) N.w, col u) := hSplitColumns
    _ = (∑ u ∈ Finset.Icc (1 : ℕ) u4, col u) +
          (∑ v ∈ Finset.Icc (1 : ℕ) N.h, row v) := by
            rw [hSwapRight]
    _ = (∑ u ∈ Finset.Icc (1 : ℕ) u4, col u) +
          (∑ v ∈ Finset.Icc (1 : ℕ) v5, row v) := by
            rw [hRightAll]
    _ = ((∑ u ∈ Finset.Icc (1 : ℕ) u4, leftPrefix u) +
          Node.weightedRegionSpec n (N.child1 u4 v6)) +
        ((∑ v ∈ Finset.Icc (1 : ℕ) v5, rightPrefix v) +
          Node.weightedRegionSpec n (N.child2 u7 v5)) := by
            rw [hLeft, hRight]
    _ = weightedPolygonN n N (polygonNMoments u4 v4 (u4 + 1) v5) +
          Node.weightedRegionSpec n (N.child1 u4 v6) +
          Node.weightedRegionSpec n (N.child2 u7 v5) := by
            rw [hPoly]
            ring




/--
The top weighted polygon M is the sum of two original-coordinate strips.
The first lies between the old line c₂-a₂x and the new line c₄-(a₂+1)x;
the second lies between the old line and c₅-(a₂+1)x.
-/

theorem weightedTopM_eq_two_productStrips
    (n xMin c2 a2 c4 c5 x5 : ℕ)
    (hxMin : 0 < xMin) (hxMinX5 : xMin < x5)
    (hx5c4 : x5 ≤ c4 - c2) (hx5c5 : x5 ≤ c5 - c2)
    (hbase4 : ∀ x ∈ Finset.Icc xMin (c4 - c2 - 1),
      a2 * x ≤ c2)
    (hbase5 : ∀ x ∈ Finset.Icc x5 (c5 - c2 - 1),
      a2 * x ≤ c2) :
    weightedTopM n xMin c2 a2 c4 c5 x5 =
      (∑ x ∈ Finset.Icc xMin (x5 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c4 - c2 - x)),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) := by
  let L0 : ℕ := c4 - c2 - xMin
  let L1 : ℕ := c4 - c2 - x5
  let L2 : ℕ := c5 - c2 - x5
  let d : ℕ := x5 - xMin
  let S4 : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
        (c2 - a2 * x + (c4 - c2 - x)),
      ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))
  let S5 : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
        (c2 - a2 * x + (c5 - c2 - x)),
      ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))
  have hL0 : xMin + L0 = c4 - c2 := by
    dsimp [L0]
    exact Nat.add_sub_of_le (by omega)
  have hD : xMin + d = x5 := by
    dsimp [d]
    exact Nat.add_sub_of_le (by omega)
  have hL1 : x5 + L1 = c4 - c2 := by
    dsimp [L1]
    exact Nat.add_sub_of_le (by omega)
  have hL2 : x5 + L2 = c5 - c2 := by
    dsimp [L2]
    exact Nat.add_sub_of_le (by omega)
  have hEnd4 : xMin + L0 - 1 = c4 - c2 - 1 := by omega
  have hEnd1 : xMin + d + L1 - 1 = c4 - c2 - 1 := by omega
  have hEnd5 : xMin + d + L2 - 1 = c5 - c2 - 1 := by omega
  have hbase0 :
      ∀ x ∈ Finset.Icc (xMin + 0) (xMin + 0 + L0 - 1),
        a2 * x ≤ c2 := by
    intro x hx
    apply hbase4 x
    simpa [hEnd4] using hx
  have hbase1 :
      ∀ x ∈ Finset.Icc (xMin + d) (xMin + d + L1 - 1),
        a2 * x ≤ c2 := by
    intro x hx
    apply hbase4 x
    rcases Finset.mem_Icc.mp hx with ⟨hxlo, hxhi⟩
    have hxlo' : xMin ≤ x := by omega
    have hxhi' : x ≤ c4 - c2 - 1 := by
      rw [← hEnd1]
      exact hxhi
    exact Finset.mem_Icc.mpr ⟨hxlo', hxhi'⟩
  have hbase2 :
      ∀ x ∈ Finset.Icc (xMin + d) (xMin + d + L2 - 1),
        a2 * x ≤ c2 := by
    intro x hx
    apply hbase5 x
    rcases Finset.mem_Icc.mp hx with ⟨hxlo, hxhi⟩
    have hxlo' : x5 ≤ x := by
      simpa [hD] using hxlo
    have hxhi' : x ≤ c5 - c2 - 1 := by
      rw [← hEnd5]
      exact hxhi
    exact Finset.mem_Icc.mpr ⟨hxlo', hxhi'⟩
  have h0 := weightedTop_triSum_eq_productStrip n xMin c2 a2 L0 0
    (by simpa using hxMin) hbase0
  have h1 := weightedTop_triSum_eq_productStrip n xMin c2 a2 L1 d
    (by omega) hbase1
  have h2 := weightedTop_triSum_eq_productStrip n xMin c2 a2 L2 d
    (by omega) hbase2
  have h0' :
      triSum L0 0 (fun u v => weightedTopPoint n xMin c2 a2 u v) =
        ∑ x ∈ Finset.Icc xMin (c4 - c2 - 1), S4 x := by
    simpa [S4, L0, hL0, hEnd4] using h0
  have h1' :
      triSum L1 d (fun u v => weightedTopPoint n xMin c2 a2 u v) =
        ∑ x ∈ Finset.Icc x5 (c4 - c2 - 1), S4 x := by
    simpa [S4, d, L1, hD, hL1, hEnd1] using h1
  have h2' :
      triSum L2 d (fun u v => weightedTopPoint n xMin c2 a2 u v) =
        ∑ x ∈ Finset.Icc x5 (c5 - c2 - 1), S5 x := by
    simpa [S5, d, L2, hD, hL2, hEnd5] using h2
  have hconcat :=
    weightedTop_sum_Icc_concat xMin (x5 - 1) (c4 - c2 - x5)
      (by omega) S4
  have hstart : x5 - 1 + 1 = x5 := by omega
  have hend : x5 - 1 + (c4 - c2 - x5) = c4 - c2 - 1 := by omega
  rw [hstart, hend] at hconcat
  have htotal :
      (∑ x ∈ Finset.Icc xMin (c4 - c2 - 1), S4 x) =
        (∑ x ∈ Finset.Icc xMin (x5 - 1), S4 x) +
          (∑ x ∈ Finset.Icc x5 (c4 - c2 - 1), S4 x) :=
    hconcat.symm
  rw [weightedTopM_eq_signed_triMomentSums, h0', h1', h2']
  calc
    (∑ x ∈ Finset.Icc xMin (c4 - c2 - 1), S4 x) -
        (∑ x ∈ Finset.Icc x5 (c4 - c2 - 1), S4 x) +
        (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1), S5 x) =
      (∑ x ∈ Finset.Icc xMin (x5 - 1), S4 x) +
        (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1), S5 x) := by
          rw [htotal]
          ring
    _ = _ := by rfl



 /-
The first original-coordinate strip of the top polygon, represented in
integer product coordinates.  The y-box is only a finite ambient box; the
filter records the two tangent-line boundaries.
-/
/--
When the first crossing is the degenerate endpoint d₄=x₄=x₅−1 and the
SR node has zero height, the top moment formula is just the first polygon
strip.  Its missing final column is empty.
-/
theorem weightedTopM_eq_firstStrip_of_degenerateFirstCut
    (n xMin c2 a2 c4 c5 x5 : ℕ)
    (hxMin : 0 < xMin)
    (hxMinX5 : xMin < x5)
    (hd4 : c4 - c2 = x5 - 1)
    (hd5 : c5 - c2 = x5)
    (hbase4 : ∀ x ∈ Finset.Icc xMin (c4 - c2 - 1),
      a2 * x ≤ c2) :
    weightedTopM n xMin c2 a2 c4 c5 x5 =
      ∑ x ∈ Finset.Icc xMin (x5 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c4 - c2 - x)),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  classical
  let L0 : ℕ := x5 - 1 - xMin
  let d : ℕ := x5 - xMin
  let S4 : ℕ → ℤ := fun x =>
    ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
        (c2 - a2 * x + (c4 - c2 - x)),
      ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))
  have hL0 : xMin + L0 = x5 - 1 := by
    dsimp [L0]
    omega
  have hEnd0 : xMin + L0 - 1 = x5 - 2 := by omega
  have hbase0 :
      ∀ x ∈ Finset.Icc (xMin + 0) (xMin + 0 + L0 - 1),
        a2 * x ≤ c2 := by
    intro x hx
    apply hbase4 x
    have hxlo : xMin ≤ x := (Finset.mem_Icc.mp hx).1
    have hxhi : x ≤ xMin + L0 - 1 := (Finset.mem_Icc.mp hx).2
    have hxhi' : x ≤ c4 - c2 - 1 := by
      rw [hd4]
      omega
    exact Finset.mem_Icc.mpr ⟨hxlo, hxhi'⟩
  have h0 := weightedTop_triSum_eq_productStrip n xMin c2 a2 L0 0
    (by simpa using hxMin) hbase0
  have h0' :
      triSum L0 0 (fun u v => weightedTopPoint n xMin c2 a2 u v) =
        ∑ x ∈ Finset.Icc xMin (x5 - 2), S4 x := by
    have hSub : x5 - 1 - 1 = x5 - 2 := by omega
    simpa [S4, L0, hL0, hEnd0, hd4, hSub] using h0
  have h1zero :
      triSum (c4 - c2 - x5) d
        (fun u v => weightedTopPoint n xMin c2 a2 u v) = 0 := by
    simp [hd4, triSum]
  have h2zero :
      triSum (c5 - c2 - x5) d
        (fun u v => weightedTopPoint n xMin c2 a2 u v) = 0 := by
    simp [hd5, triSum]
  have hM :
      weightedTopM n xMin c2 a2 c4 c5 x5 =
        triSum L0 0
          (fun u v => weightedTopPoint n xMin c2 a2 u v) := by
    rw [weightedTopM_eq_signed_triMomentSums]
    simp [L0, d, hd4, hd5, triSum]
  have hEndCol :
      S4 (x5 - 1) = 0 := by
    have hgap : c4 - c2 - (x5 - 1) = 0 := by omega
    have hEmpty :
        Finset.Icc
          (c2 - a2 * (x5 - 1) + 1)
          (c2 - a2 * (x5 - 1) +
            (c4 - c2 - (x5 - 1))) = ∅ := by
      apply Finset.eq_empty_iff_forall_not_mem.mpr
      intro y hy
      rcases Finset.mem_Icc.mp hy with ⟨hlo, hhi⟩
      rw [hgap] at hhi
      omega
    simp [S4, hEmpty]
  calc
    weightedTopM n xMin c2 a2 c4 c5 x5 =
        triSum L0 0
          (fun u v => weightedTopPoint n xMin c2 a2 u v) := hM
    _ = ∑ x ∈ Finset.Icc xMin (x5 - 2), S4 x := h0'
    _ = ∑ x ∈ Finset.Icc xMin (x5 - 1), S4 x :=
      weightedTop_sum_Icc_add_last xMin (x5 - 1)
        (by omega) (by omega) S4 hEndCol

def weightedTopMFirstProductStrip
    (xMin x5 a2 c2 c4 : ℕ) : Finset (ℤ × ℤ) :=
  ((Finset.Icc (xMin : ℤ) ((x5 : ℤ) - 1)) ×ˢ
      Finset.Icc (1 : ℤ) (c4 : ℤ)).filter
    (fun p =>
      (c2 : ℤ) - (a2 : ℤ) * p.1 + 1 ≤ p.2 ∧
      p.2 ≤ (c2 : ℤ) - (a2 : ℤ) * p.1 +
        ((c4 : ℤ) - (c2 : ℤ) - p.1))

/--
The second original-coordinate strip of the top polygon, represented in
integer product coordinates.
-/
def weightedTopMSecondProductStrip
    (x5 a2 c2 c5 : ℕ) : Finset (ℤ × ℤ) :=
  ((Finset.Icc (x5 : ℤ) ((c5 : ℤ) - (c2 : ℤ) - 1)) ×ˢ
      Finset.Icc (1 : ℤ) (c5 : ℤ)).filter
    (fun p =>
      (c2 : ℤ) - (a2 : ℤ) * p.1 + 1 ≤ p.2 ∧
      p.2 ≤ (c2 : ℤ) - (a2 : ℤ) * p.1 +
        ((c5 : ℤ) - (c2 : ℤ) - p.1))

/-- The two top-polygon strips have disjoint first-coordinate ranges. -/
theorem weightedTopMFirstProductStrip_disjoint_second
    (xMin x5 a2 c2 c4 c5 : ℕ) :
    Disjoint
      (weightedTopMFirstProductStrip xMin x5 a2 c2 c4)
      (weightedTopMSecondProductStrip x5 a2 c2 c5) := by
  classical
  refine Finset.disjoint_left.mpr ?_
  intro p hpFirst hpSecond
  rcases Finset.mem_filter.mp hpFirst with ⟨hpBox, _⟩
  rcases Finset.mem_product.mp hpBox with ⟨hxFirst, _⟩
  rcases Finset.mem_filter.mp hpSecond with ⟨hpBox, _⟩
  rcases Finset.mem_product.mp hpBox with ⟨hxSecond, _⟩
  have hFirst : p.1 ≤ (x5 : ℤ) - 1 :=
    (Finset.mem_Icc.mp hxFirst).2
  have hSecond : (x5 : ℤ) ≤ p.1 :=
    (Finset.mem_Icc.mp hxSecond).1
  omega

/-- The first top-polygon strip is disjoint from the top-node tangent band. -/
theorem weightedTopMFirstProductStrip_disjoint_nodeBand
    (n xMin x5 a2 c2 c4 x2 y2 y5 c5 : ℕ) :
    Disjoint
      (weightedTopMFirstProductStrip xMin x5 a2 c2 c4)
      (weightedTopNodeProductBand n a2 x2 y2 x5 y5 c2 c5) := by
  classical
  refine Finset.disjoint_left.mpr ?_
  intro p hpFirst hpNode
  rcases Finset.mem_filter.mp hpFirst with ⟨hpBox, _⟩
  rcases Finset.mem_product.mp hpBox with ⟨hxFirst, _⟩
  rcases Finset.mem_filter.mp hpNode with ⟨hpNodeBox, _⟩
  rcases Finset.mem_product.mp hpNodeBox with ⟨hxNode, _⟩
  have hFirst : p.1 ≤ (x5 : ℤ) - 1 :=
    (Finset.mem_Icc.mp hxFirst).2
  have hNode : (x5 : ℤ) + 1 ≤ p.1 :=
    (Finset.mem_Icc.mp hxNode).1
  omega

/--
The second top-polygon strip and the top-node tangent band are disjoint:
their x-ranges can overlap, but their y-ranges meet at consecutive
integers, with the polygon strip strictly below the node band.
-/
theorem weightedTopMSecondProductStrip_disjoint_nodeBand
    (n x5 a2 c2 c5 x2 y2 y5 : ℕ) :
    Disjoint
      (weightedTopMSecondProductStrip x5 a2 c2 c5)
      (weightedTopNodeProductBand n a2 x2 y2 x5 y5 c2 c5) := by
  classical
  refine Finset.disjoint_left.mpr ?_
  intro p hpSecond hpNode
  rcases Finset.mem_filter.mp hpSecond with ⟨hpSecondBox, hpSecondCond⟩
  rcases hpSecondCond with ⟨_, hpSecondUpper⟩
  rcases Finset.mem_filter.mp hpNode with ⟨hpNodeBox, hpNodeCond⟩
  rcases hpNodeCond with ⟨_, _, hpNodeLower, _, _⟩
  have hBoundary :
      (c2 : ℤ) - (a2 : ℤ) * p.1 +
          ((c5 : ℤ) - (c2 : ℤ) - p.1) =
        (c5 : ℤ) - ((a2 : ℤ) + 1) * p.1 := by
    ring
  rw [hBoundary] at hpSecondUpper
  omega

/--
The union of the two top-polygon strips and the Farey node's tangent band.
The three components are pairwise disjoint by their x- and y-separations.
-/
def weightedTopStepProductRegion
    (n xMin x5 a2 c2 c4 c5 x2 y2 y5 : ℕ) : Finset (ℤ × ℤ) :=
  (weightedTopMFirstProductStrip xMin x5 a2 c2 c4 ∪
    weightedTopMSecondProductStrip x5 a2 c2 c5) ∪
      weightedTopNodeProductBand n a2 x2 y2 x5 y5 c2 c5

/-- The first polygon strip is disjoint from the node band. -/
theorem weightedTopMFirstProductStrip_disjoint_nodeBand'
    (n xMin x5 a2 c2 c4 c5 x2 y2 y5 : ℕ) :
    Disjoint
      (weightedTopMFirstProductStrip xMin x5 a2 c2 c4)
      (weightedTopNodeProductBand n a2 x2 y2 x5 y5 c2 c5) :=
  weightedTopMFirstProductStrip_disjoint_nodeBand
    n xMin x5 a2 c2 c4 x2 y2 y5 c5

/-- The two polygon strips are disjoint from each other. -/
theorem weightedTopMFirstProductStrip_disjoint_second'
    (xMin x5 a2 c2 c4 c5 : ℕ) :
    Disjoint
      (weightedTopMFirstProductStrip xMin x5 a2 c2 c4)
      (weightedTopMSecondProductStrip x5 a2 c2 c5) :=
  weightedTopMFirstProductStrip_disjoint_second xMin x5 a2 c2 c4 c5

/-- The union of the two polygon strips is disjoint from the node band. -/
theorem weightedTopMProductStrips_disjoint_nodeBand
    (n xMin x5 a2 c2 c4 c5 x2 y2 y5 : ℕ) :
    Disjoint
      (weightedTopMFirstProductStrip xMin x5 a2 c2 c4 ∪
        weightedTopMSecondProductStrip x5 a2 c2 c5)
      (weightedTopNodeProductBand n a2 x2 y2 x5 y5 c2 c5) := by
  classical
  refine Finset.disjoint_left.mpr ?_
  intro p hpStrips hpNode
  rcases Finset.mem_union.mp hpStrips with hpFirst | hpSecond
  · exact (Finset.disjoint_left.mp
      (weightedTopMFirstProductStrip_disjoint_nodeBand
        n xMin x5 a2 c2 c4 x2 y2 y5 c5)) hpFirst hpNode
  · exact (Finset.disjoint_left.mp
      (weightedTopMSecondProductStrip_disjoint_nodeBand
        n x5 a2 c2 c5 x2 y2 y5)) hpSecond hpNode

/--
The weighted sum over the combined one-step product region is the sum of
the three component sums.  This is the finite-set form of the disjoint
geometric decomposition.
-/
theorem weightedTopStepProductRegion_sum
    (n xMin x5 a2 c2 c4 c5 x2 y2 y5 : ℕ) :
    Finset.sum
      (weightedTopStepProductRegion n xMin x5 a2 c2 c4 c5 x2 y2 y5)
      (fun p : ℤ × ℤ => (n : ℤ) + 1 - p.1 * p.2) =
      Finset.sum
          (weightedTopMFirstProductStrip xMin x5 a2 c2 c4)
          (fun p : ℤ × ℤ => (n : ℤ) + 1 - p.1 * p.2) +
        Finset.sum
          (weightedTopMSecondProductStrip x5 a2 c2 c5)
          (fun p : ℤ × ℤ => (n : ℤ) + 1 - p.1 * p.2) +
        Finset.sum
          (weightedTopNodeProductBand n a2 x2 y2 x5 y5 c2 c5)
          (fun p : ℤ × ℤ => (n : ℤ) + 1 - p.1 * p.2) := by
  classical
  unfold weightedTopStepProductRegion
  rw [Finset.sum_union
      (weightedTopMProductStrips_disjoint_nodeBand
        n xMin x5 a2 c2 c4 c5 x2 y2 y5)]
  rw [Finset.sum_union
      (weightedTopMFirstProductStrip_disjoint_second
        xMin x5 a2 c2 c4 c5)]

theorem weightedTopM_add_weightedTopNodeRegion_eq_productDecomposition
    (n xMin : ℕ) (N : Node)
    (a2 x2 y2 y5 c2 c4 c5 x5 : ℕ)
    (hxMin : 0 < xMin)
    (hxMinX5 : xMin < x5)
    (hx5c4 : x5 ≤ c4 - c2)
    (hx5c5 : x5 ≤ c5 - c2)
    (hbase4 : ∀ x ∈ Finset.Icc xMin (c4 - c2 - 1),
      a2 * x ≤ c2)
    (hbase5 : ∀ x ∈ Finset.Icc x5 (c5 - c2 - 1),
      a2 * x ≤ c2)
    (hF1 : N.F.a1 = a2 + 1)
    (hF2 : N.F.a2 = a2)
    (hB1 : N.F.b1 = 1)
    (hB2 : N.F.b2 = 1)
    (hC1 : N.c1 = c5)
    (hC2 : N.c2 = c2)
    (hC2form : c2 = a2 * x2 + y2)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hW : N.w = (a2 + 1) * x2 + y2 - c5)
    (hH : N.h = a2 * x5 + y5 - c2)
    (hWpos : c5 ≤ (a2 + 1) * x2 + y2)
    (hHpos : c2 ≤ a2 * x5 + y5) :
    weightedTopM n xMin c2 a2 c4 c5 x5 +
        Node.weightedRegionSpec n N =
      (∑ x ∈ Finset.Icc xMin (x5 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c4 - c2 - x)),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
      (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
            (c2 - a2 * x + (c5 - c2 - x)),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
      Finset.sum
        (weightedTopNodeProductBand n a2 x2 y2 x5 y5 c2 c5)
        (fun (p : ℤ × ℤ) => (n : ℤ) + 1 - p.1 * p.2) := by
  rw [weightedTopM_eq_two_productStrips n xMin c2 a2 c4 c5 x5
      hxMin hxMinX5 hx5c4 hx5c5 hbase4 hbase5,
    weightedTopNodeRegion_eq_productBandSum n N a2 x2 y2 x5 y5 c2 c5
      hF1 hF2 hB1 hB2 hC1 hC2 hC2form hC5form
      hW hH hWpos hHpos]


/-
The square-root tangent geometry turns the finite S3 telescope into the
actual one-step identity with the exact weighted region of the top node.
The remaining interval-order input is c₄-c₂ ≤ x₂; this ensures that the
first M-strip's old-line subtraction is nonnegative throughout its range.
-/
/--
The exact local top-loop identity when the Farey SR node has zero height.
The SR rectangle is empty, and the zero-height S3 telescope accounts for
the remaining two strips.  Both possible first-crossing endpoints are
covered.
-/
theorem weightedTopNodeStep_eq_of_sqrt_zeroHeight
    (n xMin x2 y2 a2 x4 y4 x5 y5 c2 c4 c5 : ℕ)
    (ha2 : 0 < a2)
    (hxMin : 0 < xMin)
    (hxMin4 : xMin ≤ x4)
    (hx4x2 : x4 ≤ x2)
    (hx2root : x2 = Nat.sqrt (n / a2))
    (hx4root : x4 = Nat.sqrt (n / (a2 + 1)))
    (hx5eq : x5 = x4 + 1)
    (hx4c4 : x4 ≤ c4 - c2)
    (hcross4x2 : c4 - c2 ≤ x2 + 1)
    (hcrossx2 : c5 - c2 ≤ x2)
    (hy2 : y2 = n / x2)
    (hy4 : y4 = n / x4)
    (hy5 : y5 = n / x5)
    (hC2form : c2 = a2 * x2 + y2)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hC5form : c5 = (a2 + 1) * x5 + y5)
    (hZero : c2 = a2 * x5 + y5) :
    let F : Farey := ⟨a2 + 1, 1, a2, 1, by omega⟩
    let N : Node :=
      ⟨(a2 + 1) * x2 + y2 - c5,
        a2 * x5 + y5 - c2, c5, c2, F⟩
    weightedTopM n xMin c2 a2 c4 c5 x5 +
        Node.weightedRegionSpec n N +
        weightedS3 n xMin x4 (a2 + 1) y4 =
      weightedS3 n xMin x2 a2 y2 := by
  classical
  let F : Farey := ⟨a2 + 1, 1, a2, 1, by omega⟩
  let N : Node :=
    ⟨(a2 + 1) * x2 + y2 - c5,
      a2 * x5 + y5 - c2, c5, c2, F⟩
  let firstStrip : ℤ :=
    ∑ x ∈ Finset.Icc xMin (x5 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
          (c2 - a2 * x + (c4 - c2 - x)),
        ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))
  let secondStrip : ℤ :=
    ∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
          (c2 - a2 * x + (c5 - c2 - x)),
        ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))
  let band : ℤ :=
    Finset.sum
      (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
      (fun p : ℕ × ℕ => (n : ℤ) + 1 - (p.1 : ℤ) * (p.2 : ℤ))
  let oldPrefix : ℤ :=
    ∑ x ∈ Finset.Icc xMin (x2 - 1),
      ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
        ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))
  have hx5pos : 0 < x5 := by rw [hx5eq]; omega
  have hxMinX5 : xMin < x5 := by rw [hx5eq]; omega
  have hCrossEq : c5 - c2 = x5 := by
    rw [hC5form, hZero]
    have hmul : (a2 + 1) * x5 = a2 * x5 + x5 := by ring
    rw [hmul]
    omega
  have hx5c5 : x5 ≤ c5 - c2 := hCrossEq.symm.le
  have hx5x2 : x5 ≤ x2 := by
    simpa [hCrossEq] using hcrossx2
  have hbase4 :
      ∀ x ∈ Finset.Icc xMin (c4 - c2 - 1), a2 * x ≤ c2 := by
    intro x hx
    have hxupper : x ≤ c4 - c2 - 1 := (Finset.mem_Icc.mp hx).2
    have hxlt : x < c4 - c2 := by omega
    have hxle : x ≤ x2 := by omega
    calc
      a2 * x ≤ a2 * x2 := Nat.mul_le_mul_left a2 hxle
      _ ≤ c2 := by rw [hC2form]; omega
  have hbase5 :
      ∀ x ∈ Finset.Icc x5 (c5 - c2 - 1), a2 * x ≤ c2 := by
    intro x hx
    have hxupper : x ≤ c5 - c2 - 1 := (Finset.mem_Icc.mp hx).2
    have hxlt : x < c5 - c2 := by omega
    have hxle : x ≤ x2 :=
      Nat.le_of_lt (lt_of_lt_of_le hxlt hcrossx2)
    calc
      a2 * x ≤ a2 * x2 := Nat.mul_le_mul_left a2 hxle
      _ ≤ c2 := by rw [hC2form]; omega
  have hMfirst :
      weightedTopM n xMin c2 a2 c4 c5 x5 = firstStrip := by
    by_cases hregular : x5 ≤ c4 - c2
    · have hM := weightedTopM_eq_two_productStrips
        n xMin c2 a2 c4 c5 x5
        hxMin hxMinX5 hregular hx5c5 hbase4 hbase5
      have hsecond : secondStrip = 0 := by
        have hEmpty : Finset.Icc x5 (c5 - c2 - 1) = ∅ := by
          rw [hCrossEq]
          apply Finset.eq_empty_iff_forall_not_mem.mpr
          intro x hx
          rcases Finset.mem_Icc.mp hx with ⟨hlo, hhi⟩
          omega
        simp [secondStrip, hEmpty]
      dsimp [firstStrip]
      rw [hM]
      dsimp [secondStrip] at hsecond
      rw [hsecond]
      ring
    · have hd4 : c4 - c2 = x5 - 1 := by omega
      have hd5 : c5 - c2 = x5 := hCrossEq
      dsimp [firstStrip]
      exact weightedTopM_eq_firstStrip_of_degenerateFirstCut
        n xMin c2 a2 c4 c5 x5
        hxMin hxMinX5 hd4 hd5 hbase4
  have hNodeHeight : N.h = 0 := by
    dsimp [N, Node.h]
    omega
  have hNodeZero : Node.weightedRegionSpec n N = 0 := by
    simp [Node.weightedRegionSpec, Node.weightedPointSet, hNodeHeight]
  have hLocal :=
    weightedTopLocalS3Telescope_of_sqrt_zeroHeight
      n xMin x2 x4 x5 a2 y2 y4 y5 c2 c4 c5
      ha2 hxMin hxMin4 hx4x2 hx5eq hx2root hx4root hx4c4
      hcrossx2 hC2form hC4form hC5form hy2 hy4 hy5 hZero
  have hSuffix :=
    weightedTopSecondStrip_add_nodeBand_eq_oldS3Suffix_of_zeroHeight
      n a2 x2 y2 x5 y5 c2 c5
      ha2 hx2root hy2 (by rw [hx5eq, hx4root]) hy5 hx5x2
      hC2form hC5form hZero
  have hOldSuffixZero :
      (∑ x ∈ Finset.Icc x5 (x2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) = 0 := by
    apply Finset.sum_eq_zero
    intro x hx
    have hxlo : x5 ≤ x := (Finset.mem_Icc.mp hx).1
    have hxhi : x ≤ x2 := by omega
    have htan := weightedTop_tangent_upper_bounds_of_sqrt
      n a2 x2 y2 x5 y5 ha2 hx2root hy2
      (by rw [hx5eq, hx4root]) hy5 hx5x2 x hxlo hxhi
    have hsplit : a2 * x = a2 * x5 + a2 * (x - x5) := by
      calc
        a2 * x = a2 * (x5 + (x - x5)) := by
          rw [Nat.add_sub_of_le hxlo]
        _ = a2 * x5 + a2 * (x - x5) := by ring
    have hline : c2 - a2 * x = y5 - a2 * (x - x5) := by
      rw [hZero, hsplit]
      omega
    have hUpper : n / x ≤ c2 - a2 * x := by
      rw [hline]
      exact htan.1
    have hEmpty : Finset.Icc (c2 - a2 * x + 1) (n / x) = ∅ := by
      apply Finset.eq_empty_iff_forall_not_mem.mpr
      intro y hy
      rcases Finset.mem_Icc.mp hy with ⟨hlo, hhi⟩
      omega
    simp [hEmpty]
  have hSuffixZero : secondStrip + band = 0 := by
    have h := hSuffix
    rw [hOldSuffixZero] at h
    simpa [secondStrip, band, oldPrefix] using h
  have hFirstEq :
      firstStrip + weightedS3 n xMin x4 (a2 + 1) y4 = oldPrefix := by
    have hLocal' := hLocal
    dsimp [firstStrip, secondStrip, band, oldPrefix] at hLocal'
    dsimp [secondStrip, band] at hSuffixZero
    dsimp [firstStrip, oldPrefix]
    linear_combination hLocal' - hSuffixZero
  have hOldLower :
      ∀ x ∈ Finset.Icc xMin (x2 - 1),
        c2 - a2 * x = a2 * (x2 - x) + y2 := by
    intro x hx
    have hxupper : x ≤ x2 - 1 := (Finset.mem_Icc.mp hx).2
    have hxle : x ≤ x2 := by omega
    have hxsplit : x2 - x + x = x2 := Nat.sub_add_cancel hxle
    have hsum : a2 * (x2 - x) + y2 + a2 * x = c2 := by
      calc
        a2 * (x2 - x) + y2 + a2 * x =
            a2 * (x2 - x) + a2 * x + y2 := by omega
        _ = a2 * ((x2 - x) + x) + y2 := by rw [Nat.mul_add]
        _ = a2 * x2 + y2 := by rw [hxsplit]
        _ = c2 := hC2form.symm
    calc
      c2 - a2 * x =
          (a2 * (x2 - x) + y2 + a2 * x) - a2 * x := by rw [← hsum]
      _ = a2 * (x2 - x) + y2 := Nat.add_sub_cancel_right _ _
  have hOldToS3 : oldPrefix = weightedS3 n xMin x2 a2 y2 := by
    rw [weightedS3_eq_nestedSum]
    apply Finset.sum_congr rfl
    intro x hx
    rw [hOldLower x hx]
  change
    weightedTopM n xMin c2 a2 c4 c5 x5 +
        Node.weightedRegionSpec n N +
        weightedS3 n xMin x4 (a2 + 1) y4 =
      weightedS3 n xMin x2 a2 y2
  calc
    weightedTopM n xMin c2 a2 c4 c5 x5 +
        Node.weightedRegionSpec n N +
        weightedS3 n xMin x4 (a2 + 1) y4 =
      firstStrip + weightedS3 n xMin x4 (a2 + 1) y4 := by
        rw [hMfirst, hNodeZero]
        ring
    _ = oldPrefix := hFirstEq
    _ = weightedS3 n xMin x2 a2 y2 := hOldToS3


theorem weightedTopNodeStep_eq_of_sqrt
    (n xMin x2 y2 a2 x4 y4 x5 y5 c2 c4 c5 : ℕ)
    (ha2 : 0 < a2)
    (hxMin : 0 < xMin)
    (hxMin4 : xMin ≤ x4)
    (hx4x2 : x4 ≤ x2)
    (hx2root : x2 = Nat.sqrt (n / a2))
    (hx4root : x4 = Nat.sqrt (n / (a2 + 1)))
    (hx5eq : x5 = x4 + 1)
    (hx4c4 : x4 + 1 ≤ c4 - c2)
    (hcross4x2 : c4 - c2 ≤ x2 + 1)
    (hx5cross : x5 < c5 - c2)
    (hcrossx2 : c5 - c2 ≤ x2)
    (hy2 : y2 = n / x2)
    (hy4 : y4 = n / x4)
    (hy5 : y5 = n / x5)
    (hC2form : c2 = a2 * x2 + y2)
    (hC4form : c4 = (a2 + 1) * x4 + y4)
    (hC5form : c5 = (a2 + 1) * x5 + y5) :
    let F : Farey := ⟨a2 + 1, 1, a2, 1, by omega⟩
    let N : Node :=
      ⟨(a2 + 1) * x2 + y2 - c5,
        a2 * x5 + y5 - c2, c5, c2, F⟩
    weightedTopM n xMin c2 a2 c4 c5 x5 +
        Node.weightedRegionSpec n N +
        weightedS3 n xMin x4 (a2 + 1) y4 =
      weightedS3 n xMin x2 a2 y2 := by
  classical
  let F : Farey := ⟨a2 + 1, 1, a2, 1, by omega⟩
  let N : Node :=
    ⟨(a2 + 1) * x2 + y2 - c5,
      a2 * x5 + y5 - c2, c5, c2, F⟩
  have hx5pos : 0 < x5 := by rw [hx5eq]; omega
  have hxMinX5 : xMin < x5 := by rw [hx5eq]; omega
  have hx5c4 : x5 ≤ c4 - c2 := by rw [hx5eq]; exact hx4c4
  have hx5c5 : x5 ≤ c5 - c2 := by omega
  have hx5x2 : x5 ≤ x2 := by omega

  have hbase4 :
      ∀ x ∈ Finset.Icc xMin (c4 - c2 - 1), a2 * x ≤ c2 := by
    intro x hx
    have hxupper : x ≤ c4 - c2 - 1 := (Finset.mem_Icc.mp hx).2
    have hxlt : x < c4 - c2 := by omega
    have hxle : x ≤ x2 := by
      omega
    calc
      a2 * x ≤ a2 * x2 := Nat.mul_le_mul_left a2 hxle
      _ ≤ c2 := by rw [hC2form]; omega

  have hbase5 :
      ∀ x ∈ Finset.Icc x5 (c5 - c2 - 1), a2 * x ≤ c2 := by
    intro x hx
    have hxupper : x ≤ c5 - c2 - 1 := (Finset.mem_Icc.mp hx).2
    have hxlt : x < c5 - c2 := by omega
    have hxle : x ≤ x2 :=
      Nat.le_of_lt (lt_of_lt_of_le hxlt hcrossx2)
    calc
      a2 * x ≤ a2 * x2 := Nat.mul_le_mul_left a2 hxle
      _ ≤ c2 := by rw [hC2form]; omega

  have hF1 : N.F.a1 = a2 + 1 := rfl
  have hF2 : N.F.a2 = a2 := rfl
  have hB1 : N.F.b1 = 1 := rfl
  have hB2 : N.F.b2 = 1 := rfl
  have hC1 : N.c1 = c5 := rfl
  have hC2 : N.c2 = c2 := rfl
  have hW : N.w = (a2 + 1) * x2 + y2 - c5 := rfl
  have hH : N.h = a2 * x5 + y5 - c2 := rfl

  have hsumC2 : c2 + x2 = (a2 + 1) * x2 + y2 := by
    rw [hC2form]
    ring
  have hWpos : c5 ≤ (a2 + 1) * x2 + y2 := by
    have hle : c5 ≤ c2 + x2 := by omega
    rw [← hsumC2]
    exact hle

  have hsumC5 : c5 = a2 * x5 + x5 + y5 := by
    rw [hC5form]
    ring
  have hHpos : c2 ≤ a2 * x5 + y5 := by
    have hle : c2 + x5 ≤ c5 := by omega
    rw [hsumC5] at hle
    omega

  have hNodeDecomp :=
    weightedTopM_add_weightedTopNodeRegion_eq_productDecomposition
      n xMin N a2 x2 y2 y5 c2 c4 c5 x5
      hxMin hxMinX5 hx5c4 hx5c5 hbase4 hbase5
      hF1 hF2 hB1 hB2 hC1 hC2 hC2form hC5form
      hW hH hWpos hHpos

  have hx5root : x5 = Nat.sqrt (n / (a2 + 1)) + 1 := by
    rw [hx5eq, hx4root]
  have hBandSet :=
    weightedTopNodeProductBand_eq_hyperbolaBand_of_sqrt
      n a2 x2 y2 x5 y5 c2 c5
      ha2 hx2root hy2 hx5root hy5 hx5x2
  have hBandSum :
      Finset.sum
          (weightedTopNodeProductBand n a2 x2 y2 x5 y5 c2 c5)
          (fun p : ℤ × ℤ => (n : ℤ) + 1 - p.1 * p.2) =
        Finset.sum
          (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
          (fun p : ℕ × ℕ => (n : ℤ) + 1 - (p.1 : ℤ) * (p.2 : ℤ)) := by
    calc
      _ = Finset.sum
          (weightedTopNodeHyperbolaBand n a2 x2 x5 c2 c5)
          (fun p : ℤ × ℤ => (n : ℤ) + 1 - p.1 * p.2) := by
            rw [hBandSet]
      _ = _ :=
        weightedTopNodeHyperbolaBand_sum_eq_nat
          n a2 x2 x5 c2 c5 y2 hC2form

  have hNodeDecompNat :
      weightedTopM n xMin c2 a2 c4 c5 x5 +
          Node.weightedRegionSpec n N =
        (∑ x ∈ Finset.Icc xMin x4,
          ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
              (c2 - a2 * x + (c4 - c2 - x)),
            ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
        (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
          ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
              (c2 - a2 * x + (c5 - c2 - x)),
            ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
        Finset.sum
          (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
          (fun p : ℕ × ℕ => (n : ℤ) + 1 - (p.1 : ℤ) * (p.2 : ℤ)) := by
    have hfirst : x5 - 1 = x4 := by omega
    calc
      _ =
        (∑ x ∈ Finset.Icc xMin (x5 - 1),
          ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
              (c2 - a2 * x + (c4 - c2 - x)),
            ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
        (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
          ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
              (c2 - a2 * x + (c5 - c2 - x)),
            ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
        Finset.sum
          (weightedTopNodeProductBand n a2 x2 y2 x5 y5 c2 c5)
          (fun p : ℤ × ℤ => (n : ℤ) + 1 - p.1 * p.2) := hNodeDecomp
      _ = _ := by rw [hfirst, hBandSum]

  have hLocal :=
    weightedTopLocalS3Telescope_of_sqrt
      n xMin x2 x4 x5 a2 y2 y4 y5 c2 c4 c5
      hxMin hxMin4 hx4x2 hx5eq hx4root hx4c4
      hx5cross hcrossx2 hC2form hC4form hC5form hy4 hy5

  have hOldLower :
      ∀ x ∈ Finset.Icc xMin (x2 - 1),
        c2 - a2 * x = a2 * (x2 - x) + y2 := by
    intro x hx
    have hxupper : x ≤ x2 - 1 := (Finset.mem_Icc.mp hx).2
    have hxle : x ≤ x2 := by omega
    have hxsplit : x2 - x + x = x2 := Nat.sub_add_cancel hxle
    have hsum : a2 * (x2 - x) + y2 + a2 * x = c2 := by
      calc
        a2 * (x2 - x) + y2 + a2 * x =
            a2 * (x2 - x) + a2 * x + y2 := by omega
        _ = a2 * ((x2 - x) + x) + y2 := by rw [Nat.mul_add]
        _ = a2 * x2 + y2 := by rw [hxsplit]
        _ = c2 := hC2form.symm
    calc
      c2 - a2 * x =
          (a2 * (x2 - x) + y2 + a2 * x) - a2 * x := by rw [← hsum]
      _ = a2 * (x2 - x) + y2 := Nat.add_sub_cancel_right _ _

  have hLocalToS3 :
      (∑ x ∈ Finset.Icc xMin (x2 - 1),
        ∑ y ∈ Finset.Icc (c2 - a2 * x + 1) (n / x),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) =
      weightedS3 n xMin x2 a2 y2 := by
    rw [weightedS3_eq_nestedSum]
    apply Finset.sum_congr rfl
    intro x hx
    rw [hOldLower x hx]

  change
    weightedTopM n xMin c2 a2 c4 c5 x5 +
        Node.weightedRegionSpec n N +
        weightedS3 n xMin x4 (a2 + 1) y4 =
      weightedS3 n xMin x2 a2 y2
  calc
    weightedTopM n xMin c2 a2 c4 c5 x5 +
        Node.weightedRegionSpec n N +
        weightedS3 n xMin x4 (a2 + 1) y4 =
      ((∑ x ∈ Finset.Icc xMin x4,
          ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
              (c2 - a2 * x + (c4 - c2 - x)),
            ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
        (∑ x ∈ Finset.Icc x5 (c5 - c2 - 1),
          ∑ y ∈ Finset.Icc (c2 - a2 * x + 1)
              (c2 - a2 * x + (c5 - c2 - x)),
            ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ))) +
        Finset.sum
          (weightedTopNodeHyperbolaBandNat n a2 x2 x5 c2 c5)
          (fun p : ℕ × ℕ => (n : ℤ) + 1 - (p.1 : ℤ) * (p.2 : ℤ))) +
        weightedS3 n xMin x4 (a2 + 1) y4 := by
          rw [hNodeDecompNat]
    _ = weightedS3 n xMin x2 a2 y2 := by
          exact hLocal.trans hLocalToS3



/--
Base case for the top-level recursion: with zero loop fuel, the terminal
S3 tail together with S1 and S2 is the full square-root half-hyperbola sum.
-/
theorem weightedTopLoop_zero_eq_sqrtHalfRegion
    (n xMin C : ℕ) (hn : 0 < n) (hxMin : 1 ≤ xMin)
    (hxMinMax : xMin ≤ Nat.sqrt n) :
    weightedS1 n xMin +
      weightedS2 n xMin (Nat.sqrt n) (n / Nat.sqrt n) +
      weightedTopLoop n xMin C 0 1 (Nat.sqrt n) (n / Nat.sqrt n)
        (Nat.sqrt n + n / Nat.sqrt n) =
      ∑ x ∈ Finset.Icc (1 : ℕ) (Nat.sqrt n),
        ∑ y ∈ Finset.Icc (1 : ℕ) (n / x),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  simpa [weightedTopLoop] using
    (weightedS1_add_weightedS2_add_weightedS3_eq_sqrtHalfRegion
      n xMin hn hxMin hxMinMax)


end Sladkey
end DirichletDivisor
