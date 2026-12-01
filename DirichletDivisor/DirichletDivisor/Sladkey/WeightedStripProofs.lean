import DirichletDivisor.Sladkey.WeightedPowerSums

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- The sum of a constant over the positive integers through q. -/
private theorem sum_Icc_one_const (q : ℕ) (z : ℤ) :
    (∑ _j ∈ Finset.Icc (1 : ℕ) q, z) = (q : ℤ) * z := by
  induction q with
  | zero =>
      simp
  | succ q ih =>
      rw [Finset.sum_Icc_succ_top (by omega), ih]
      simp
      ring

/--
A generic quadratic sum along one coordinate direction.  The summation
variable is shifted by c; d is the fixed other coordinate.
-/
private theorem sum_shifted_quadratic_line
    (w : ℕ) (A α β γ c d : ℤ) :
    (∑ i ∈ Finset.Icc (1 : ℕ) w,
      (A + α * ((i : ℤ) + c) ^ 2
        - β * ((i : ℤ) + c) * d + γ * d ^ 2)) =
      (w : ℤ) * (A + γ * d ^ 2)
        + α * (∑ i ∈ Finset.Icc (1 : ℕ) w, ((i : ℤ) + c) ^ 2)
        - β * d * (∑ i ∈ Finset.Icc (1 : ℕ) w, ((i : ℤ) + c)) := by
  classical
  calc
    (∑ i ∈ Finset.Icc (1 : ℕ) w,
      (A + α * ((i : ℤ) + c) ^ 2
        - β * ((i : ℤ) + c) * d + γ * d ^ 2)) =
      ∑ i ∈ Finset.Icc (1 : ℕ) w,
        (A + α * ((i : ℤ) + c) ^ 2
          - (β * d) * ((i : ℤ) + c) + γ * d ^ 2) := by
            apply Finset.sum_congr rfl
            intro i hi
            ring
    _ =
      (∑ i ∈ Finset.Icc (1 : ℕ) w, A)
        + (∑ i ∈ Finset.Icc (1 : ℕ) w,
            α * ((i : ℤ) + c) ^ 2)
        - (∑ i ∈ Finset.Icc (1 : ℕ) w,
            (β * d) * ((i : ℤ) + c))
        + (∑ i ∈ Finset.Icc (1 : ℕ) w, γ * d ^ 2) := by
          simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib]
    _ =
      (w : ℤ) * (A + γ * d ^ 2)
        + α * (∑ i ∈ Finset.Icc (1 : ℕ) w, ((i : ℤ) + c) ^ 2)
        - β * d * (∑ i ∈ Finset.Icc (1 : ℕ) w, ((i : ℤ) + c)) := by
          rw [sum_Icc_one_const, sum_Icc_one_const]
          rw [← Finset.mul_sum, ← Finset.mul_sum]
          ring

/--
The closed row formula is exactly the sum of weightedPoint over the
complete first row v = 1.
-/
theorem weightedRowV1_eq_sum (n : ℕ) (N : Node) :
    weightedRowV1 n N =
      ∑ u ∈ Finset.Icc (1 : ℕ) N.w, weightedPoint n N u 1 := by
  classical
  dsimp [weightedRowV1]
  rw [weightedP1_int_eq_sum, weightedP2_int_eq_sum]
  calc
    _ = ∑ i ∈ Finset.Icc (1 : ℕ) N.w,
        ((n : ℤ) + 1
          + (N.F.q : ℤ) * ((i : ℤ) + (N.c1 : ℤ)) ^ 2
          - (N.F.K : ℤ) * ((i : ℤ) + (N.c1 : ℤ)) *
              ((N.c2 : ℤ) + 1)
          + (N.F.p : ℤ) * ((N.c2 : ℤ) + 1) ^ 2) :=
      (sum_shifted_quadratic_line N.w
        ((n : ℤ) + 1) (N.F.q : ℤ) (N.F.K : ℤ) (N.F.p : ℤ)
        (N.c1 : ℤ) ((N.c2 : ℤ) + 1)).symm
    _ = ∑ u ∈ Finset.Icc (1 : ℕ) N.w, weightedPoint n N u 1 := by
      apply Finset.sum_congr rfl
      intro u hu
      simp [weightedPoint]
      ring

/--
The closed column formula is exactly the sum of weightedPoint over the
complete first column u = 1.
-/
theorem weightedColU1_eq_sum (n : ℕ) (N : Node) :
    weightedColU1 n N =
      ∑ v ∈ Finset.Icc (1 : ℕ) N.h, weightedPoint n N 1 v := by
  classical
  dsimp [weightedColU1]
  rw [weightedP1_int_eq_sum, weightedP2_int_eq_sum]
  calc
    _ = (N.h : ℤ) *
          ((n : ℤ) + 1
            + (N.F.q : ℤ) * ((N.c1 : ℤ) + 1) ^ 2)
          + (N.F.p : ℤ) *
            (∑ j ∈ Finset.Icc (1 : ℕ) N.h,
              ((j : ℤ) + (N.c2 : ℤ)) ^ 2)
          - (N.F.K : ℤ) * ((N.c1 : ℤ) + 1) *
            (∑ j ∈ Finset.Icc (1 : ℕ) N.h,
              ((j : ℤ) + (N.c2 : ℤ))) := by
          ring
    _ = ∑ i ∈ Finset.Icc (1 : ℕ) N.h,
        ((n : ℤ) + 1
          + (N.F.p : ℤ) * ((i : ℤ) + (N.c2 : ℤ)) ^ 2
          - (N.F.K : ℤ) * ((i : ℤ) + (N.c2 : ℤ)) *
              ((N.c1 : ℤ) + 1)
          + (N.F.q : ℤ) * ((N.c1 : ℤ) + 1) ^ 2) :=
      (sum_shifted_quadratic_line N.h
        ((n : ℤ) + 1) (N.F.p : ℤ) (N.F.K : ℤ) (N.F.q : ℤ)
        (N.c2 : ℤ) ((N.c1 : ℤ) + 1)).symm
    _ = ∑ v ∈ Finset.Icc (1 : ℕ) N.h, weightedPoint n N 1 v := by
      apply Finset.sum_congr rfl
      intro v hv
      simp [weightedPoint]
      ring



/--
The region specification as a nested indicator sum. This local copy keeps
the strip-conservation module below the terminal-formula module in the
dependency graph.
-/
private theorem weightedRegionSpec_eq_columns_strip (n : ℕ) (N : Node) :
    Node.weightedRegionSpec n N =
      ∑ u ∈ Finset.Icc (1 : ℕ) N.w,
        ∑ v ∈ Finset.Icc (1 : ℕ) N.h,
          if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0 := by
  classical
  simp only [Node.weightedRegionSpec, Node.weightedPointSet,
    Finset.sum_filter, Finset.sum_product]

/-! ### Exact conservation under the initial strips -/

/-- Reindex a shifted interval by its successor map. -/
private theorem sum_Icc_succ_shift (h : ℕ) (f : ℕ → ℤ) :
    (∑ v ∈ Finset.Icc (1 : ℕ) h, f (v + 1)) =
      ∑ v ∈ Finset.Icc (2 : ℕ) (h + 1), f v := by
  induction h with
  | zero =>
      simp
  | succ h ih =>
      rw [Finset.sum_Icc_succ_top (show (1 : ℕ) ≤ h + 1 by omega)]
      rw [Finset.sum_Icc_succ_top (show (2 : ℕ) ≤ h + 2 by omega)]
      simpa [Nat.add_assoc] using
        congrArg (fun z : ℤ => z + f (h + 2)) ih

/-- Split a positive initial interval into its first point and its shifted tail. -/
private theorem sum_Icc_peel_first (h : ℕ) (hh : 0 < h) (f : ℕ → ℤ) :
    (∑ v ∈ Finset.Icc (1 : ℕ) h, f v) =
      f 1 + ∑ v ∈ Finset.Icc (1 : ℕ) (h - 1), f (v + 1) := by
  have hset : Finset.Icc (1 : ℕ) h = insert 1 (Finset.Icc 2 h) := by
    ext v
    simp only [Finset.mem_Icc, Finset.mem_insert]
    omega
  have hnot : 1 ∉ Finset.Icc (2 : ℕ) h := by
    simp
  have hshift := sum_Icc_succ_shift (h - 1) f
  rw [Nat.sub_add_cancel hh] at hshift
  calc
    (∑ v ∈ Finset.Icc (1 : ℕ) h, f v) =
        ∑ v ∈ insert 1 (Finset.Icc 2 h), f v := by rw [hset]
    _ = f 1 + ∑ v ∈ Finset.Icc (2 : ℕ) h, f v := by
          rw [Finset.sum_insert hnot]
    _ = f 1 + ∑ v ∈ Finset.Icc (1 : ℕ) (h - 1), f (v + 1) :=
          congrArg (fun z : ℤ => f 1 + z) hshift.symm

/-- When the first row is stripped, its hyperbola values shift by one in v. -/
private theorem strip1_H_shift
    (n : ℕ) (N : Node) (u v : ℕ)
    (hstrip : N.H N.w 1 ≤ (n : ℤ)) :
    (strip1 n N).H u v = N.H u (v + 1) := by
  unfold strip1
  rw [if_pos hstrip]
  simp [Node.H, Node.tt, Node.ss]
  ring

/-- The weighted point summand has the same successor transport as H. -/
private theorem strip1_weightedPoint_shift
    (n : ℕ) (N : Node) (u v : ℕ)
    (hstrip : N.H N.w 1 ≤ (n : ℤ)) :
    weightedPoint n (strip1 n N) u v = weightedPoint n N u (v + 1) := by
  rw [weightedPoint_eq_weight n (strip1 n N) u v,
    weightedPoint_eq_weight n N u (v + 1),
    strip1_H_shift n N u v hstrip]

/-- When the first column is stripped, its hyperbola values shift by one in u. -/
private theorem strip2_H_shift
    (n : ℕ) (N : Node) (u v : ℕ)
    (hstrip : N.H 1 N.h ≤ (n : ℤ)) :
    (strip2 n N).H u v = N.H (u + 1) v := by
  unfold strip2
  rw [if_pos hstrip]
  simp [Node.H, Node.tt, Node.ss]
  ring

/-- The weighted point summand has the same successor transport as H. -/
private theorem strip2_weightedPoint_shift
    (n : ℕ) (N : Node) (u v : ℕ)
    (hstrip : N.H 1 N.h ≤ (n : ℤ)) :
    weightedPoint n (strip2 n N) u v = weightedPoint n N (u + 1) v := by
  rw [weightedPoint_eq_weight n (strip2 n N) u v,
    weightedPoint_eq_weight n N (u + 1) v,
    strip2_H_shift n N u v hstrip]

/--
If every point of the first row is under the hyperbola, removing that row
subtracts exactly weightedRowV1; the remaining region is the shifted node.
-/
theorem weightedRegionSpec_eq_row_add_strip1
    (n : ℕ) (N : Node)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hrow : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      N.H u 1 ≤ (n : ℤ)) :
    Node.weightedRegionSpec n N =
      weightedRowV1 n N + Node.weightedRegionSpec n (strip1 n N) := by
  classical
  have hstrip : N.H N.w 1 ≤ (n : ℤ) :=
    hrow N.w (Finset.mem_Icc.mpr ⟨hw, le_rfl⟩)
  have hP1w : (strip1 n N).w = N.w := by
    unfold strip1
    rw [if_pos hstrip]
    rfl
  have hP1h : (strip1 n N).h = N.h - 1 := by
    unfold strip1
    rw [if_pos hstrip]
    rfl
  have hcolumn :
      ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        (∑ v ∈ Finset.Icc (1 : ℕ) N.h,
          if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0) =
        weightedPoint n N u 1 +
          ∑ v ∈ Finset.Icc (1 : ℕ) (strip1 n N).h,
            if (strip1 n N).H u v ≤ (n : ℤ) then
              weightedPoint n (strip1 n N) u v else 0 := by
    intro u hu
    have hrowu := hrow u hu
    calc
      (∑ v ∈ Finset.Icc (1 : ℕ) N.h,
          if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0) =
        (if N.H u 1 ≤ (n : ℤ) then weightedPoint n N u 1 else 0) +
          ∑ v ∈ Finset.Icc (1 : ℕ) (N.h - 1),
            if N.H u (v + 1) ≤ (n : ℤ) then
              weightedPoint n N u (v + 1) else 0 := by
        simpa using
          (sum_Icc_peel_first N.h hh
            (fun v => if N.H u v ≤ (n : ℤ) then
              weightedPoint n N u v else 0))
      _ = weightedPoint n N u 1 +
          ∑ v ∈ Finset.Icc (1 : ℕ) (strip1 n N).h,
            if (strip1 n N).H u v ≤ (n : ℤ) then
              weightedPoint n (strip1 n N) u v else 0 := by
        rw [← hP1h, if_pos hrowu]
        congr 1
        apply Finset.sum_congr rfl
        intro v hv
        rw [← strip1_H_shift n N u v hstrip,
          ← strip1_weightedPoint_shift n N u v hstrip]
  have htail :
      (∑ u ∈ Finset.Icc (1 : ℕ) N.w,
        ∑ v ∈ Finset.Icc (1 : ℕ) (strip1 n N).h,
          if (strip1 n N).H u v ≤ (n : ℤ) then
            weightedPoint n (strip1 n N) u v else 0) =
        Node.weightedRegionSpec n (strip1 n N) := by
    rw [← hP1w, ← weightedRegionSpec_eq_columns_strip n (strip1 n N)]
  calc
    Node.weightedRegionSpec n N =
      ∑ u ∈ Finset.Icc (1 : ℕ) N.w,
        ∑ v ∈ Finset.Icc (1 : ℕ) N.h,
          if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0 :=
      weightedRegionSpec_eq_columns_strip n N
    _ = ∑ u ∈ Finset.Icc (1 : ℕ) N.w,
        (weightedPoint n N u 1 +
          ∑ v ∈ Finset.Icc (1 : ℕ) (strip1 n N).h,
            if (strip1 n N).H u v ≤ (n : ℤ) then
              weightedPoint n (strip1 n N) u v else 0) := by
        apply Finset.sum_congr rfl
        intro u hu
        exact hcolumn u hu
    _ = (∑ u ∈ Finset.Icc (1 : ℕ) N.w, weightedPoint n N u 1) +
        ∑ u ∈ Finset.Icc (1 : ℕ) N.w,
          ∑ v ∈ Finset.Icc (1 : ℕ) (strip1 n N).h,
            if (strip1 n N).H u v ≤ (n : ℤ) then
              weightedPoint n (strip1 n N) u v else 0 := by
        rw [Finset.sum_add_distrib]
    _ = weightedRowV1 n N + Node.weightedRegionSpec n (strip1 n N) := by
        rw [← weightedRowV1_eq_sum n N]
        exact congrArg
          (fun z : ℤ => weightedRowV1 n N + z) htail

/--
If every point of the first column is under the hyperbola, removing that
column subtracts exactly weightedColU1; the remaining region is shifted.
-/
theorem weightedRegionSpec_eq_col_add_strip2
    (n : ℕ) (N : Node)
    (hw : 0 < N.w) (hh : 0 < N.h)
    (hcol : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      N.H 1 v ≤ (n : ℤ)) :
    Node.weightedRegionSpec n N =
      weightedColU1 n N + Node.weightedRegionSpec n (strip2 n N) := by
  classical
  have hstrip : N.H 1 N.h ≤ (n : ℤ) :=
    hcol N.h (Finset.mem_Icc.mpr ⟨hh, le_rfl⟩)
  have hP2w : (strip2 n N).w = N.w - 1 := by
    unfold strip2
    rw [if_pos hstrip]
    rfl
  have hP2h : (strip2 n N).h = N.h := by
    unfold strip2
    rw [if_pos hstrip]
    rfl
  have hcolumnForm (Q : Node) :
      Node.weightedRegionSpec n Q =
        ∑ v ∈ Finset.Icc (1 : ℕ) Q.h,
          ∑ u ∈ Finset.Icc (1 : ℕ) Q.w,
            if Q.H u v ≤ (n : ℤ) then weightedPoint n Q u v else 0 := by
    rw [weightedRegionSpec_eq_columns_strip n Q, Finset.sum_comm]
  have hrow :
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        (∑ u ∈ Finset.Icc (1 : ℕ) N.w,
          if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0) =
        weightedPoint n N 1 v +
          ∑ u ∈ Finset.Icc (1 : ℕ) (strip2 n N).w,
            if (strip2 n N).H u v ≤ (n : ℤ) then
              weightedPoint n (strip2 n N) u v else 0 := by
    intro v hv
    have hcolv := hcol v hv
    calc
      (∑ u ∈ Finset.Icc (1 : ℕ) N.w,
          if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0) =
        (if N.H 1 v ≤ (n : ℤ) then weightedPoint n N 1 v else 0) +
          ∑ u ∈ Finset.Icc (1 : ℕ) (N.w - 1),
            if N.H (u + 1) v ≤ (n : ℤ) then
              weightedPoint n N (u + 1) v else 0 := by
        simpa using
          (sum_Icc_peel_first N.w hw
            (fun u => if N.H u v ≤ (n : ℤ) then
              weightedPoint n N u v else 0))
      _ = weightedPoint n N 1 v +
          ∑ u ∈ Finset.Icc (1 : ℕ) (strip2 n N).w,
            if (strip2 n N).H u v ≤ (n : ℤ) then
              weightedPoint n (strip2 n N) u v else 0 := by
        rw [← hP2w, if_pos hcolv]
        congr 1
        apply Finset.sum_congr rfl
        intro u hu
        rw [← strip2_H_shift n N u v hstrip,
          ← strip2_weightedPoint_shift n N u v hstrip]
  have htail :
      (∑ v ∈ Finset.Icc (1 : ℕ) N.h,
        ∑ u ∈ Finset.Icc (1 : ℕ) (strip2 n N).w,
          if (strip2 n N).H u v ≤ (n : ℤ) then
            weightedPoint n (strip2 n N) u v else 0) =
        Node.weightedRegionSpec n (strip2 n N) := by
    rw [← hP2h, ← hcolumnForm (strip2 n N)]
  calc
    Node.weightedRegionSpec n N =
      ∑ v ∈ Finset.Icc (1 : ℕ) N.h,
        ∑ u ∈ Finset.Icc (1 : ℕ) N.w,
          if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0 :=
      hcolumnForm N
    _ = ∑ v ∈ Finset.Icc (1 : ℕ) N.h,
        (weightedPoint n N 1 v +
          ∑ u ∈ Finset.Icc (1 : ℕ) (strip2 n N).w,
            if (strip2 n N).H u v ≤ (n : ℤ) then
              weightedPoint n (strip2 n N) u v else 0) := by
        apply Finset.sum_congr rfl
        intro v hv
        exact hrow v hv
    _ = (∑ v ∈ Finset.Icc (1 : ℕ) N.h, weightedPoint n N 1 v) +
        ∑ v ∈ Finset.Icc (1 : ℕ) N.h,
          ∑ u ∈ Finset.Icc (1 : ℕ) (strip2 n N).w,
            if (strip2 n N).H u v ≤ (n : ℤ) then
              weightedPoint n (strip2 n N) u v else 0 := by
        rw [Finset.sum_add_distrib]
    _ = weightedColU1 n N + Node.weightedRegionSpec n (strip2 n N) := by
        rw [← weightedColU1_eq_sum n N]
        exact congrArg
          (fun z : ℤ => weightedColU1 n N + z) htail


end Sladkey
end DirichletDivisor
