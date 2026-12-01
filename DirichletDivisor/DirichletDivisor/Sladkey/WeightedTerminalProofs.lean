import DirichletDivisor.Sladkey.WeightedStripProofs

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- The sum of a constant over the positive integers through q. -/
private theorem terminal_sum_Icc_one_const (q : ℕ) (z : ℤ) :
    (∑ _j ∈ Finset.Icc (1 : ℕ) q, z) = (q : ℤ) * z := by
  induction q with
  | zero =>
      simp
  | succ q ih =>
      rw [Finset.sum_Icc_succ_top (by omega), ih]
      simp
      ring

/--
Sum a shifted quadratic in one coordinate. This is the common algebraic
identity behind both terminal-column and terminal-row contributions.
-/
private theorem terminal_sum_shifted_quadratic_line
    (m : ℕ) (A α β γ c d : ℤ) :
    (∑ i ∈ Finset.Icc (1 : ℕ) m,
      (A + α * ((i : ℤ) + c) ^ 2
        - β * ((i : ℤ) + c) * d + γ * d ^ 2)) =
      (m : ℤ) * (A + γ * d ^ 2)
        + α * (∑ i ∈ Finset.Icc (1 : ℕ) m, ((i : ℤ) + c) ^ 2)
        - β * d * (∑ i ∈ Finset.Icc (1 : ℕ) m, ((i : ℤ) + c)) := by
  classical
  calc
    (∑ i ∈ Finset.Icc (1 : ℕ) m,
      (A + α * ((i : ℤ) + c) ^ 2
        - β * ((i : ℤ) + c) * d + γ * d ^ 2)) =
      ∑ i ∈ Finset.Icc (1 : ℕ) m,
        (A + α * ((i : ℤ) + c) ^ 2
          - (β * d) * ((i : ℤ) + c) + γ * d ^ 2) := by
            apply Finset.sum_congr rfl
            intro i hi
            ring
    _ =
      (∑ i ∈ Finset.Icc (1 : ℕ) m, A)
        + (∑ i ∈ Finset.Icc (1 : ℕ) m,
            α * ((i : ℤ) + c) ^ 2)
        - (∑ i ∈ Finset.Icc (1 : ℕ) m,
            (β * d) * ((i : ℤ) + c))
        + (∑ i ∈ Finset.Icc (1 : ℕ) m, γ * d ^ 2) := by
          simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib]
    _ =
      (m : ℤ) * (A + γ * d ^ 2)
        + α * (∑ i ∈ Finset.Icc (1 : ℕ) m, ((i : ℤ) + c) ^ 2)
        - β * d * (∑ i ∈ Finset.Icc (1 : ℕ) m, ((i : ℤ) + c)) := by
          rw [terminal_sum_Icc_one_const, terminal_sum_Icc_one_const]
          rw [← Finset.mul_sum, ← Finset.mul_sum]
          ring

/--
For a fixed terminal column u, its closed formula is exactly the sum of
the original local weights over 1 ≤ v ≤ q0.
-/
theorem weightedTerminalColumnSlice_eq_sum
    (n : ℕ) (N : Node) (u q0 : ℕ) :
    (q0 : ℤ) *
        ((n : ℤ) + 1
          + (N.F.q : ℤ) * ((u : ℤ) + (N.c1 : ℤ)) ^ 2)
      - (N.F.K : ℤ) * ((u : ℤ) + (N.c1 : ℤ)) *
          (weightedP1 q0 N.c2 : ℤ)
      + (N.F.p : ℤ) * (weightedP2 q0 N.c2 : ℤ)
      =
      ∑ v ∈ Finset.Icc (1 : ℕ) q0, weightedPoint n N u v := by
  classical
  rw [weightedP1_int_eq_sum, weightedP2_int_eq_sum]
  convert (terminal_sum_shifted_quadratic_line q0
    ((n : ℤ) + 1) (N.F.p : ℤ) (N.F.K : ℤ) (N.F.q : ℤ)
    (N.c2 : ℤ) ((u : ℤ) + (N.c1 : ℤ))).symm using 1
  · ring
  · apply Finset.sum_congr rfl
    intro v hv
    simp [weightedPoint]
    ring_nf

/--
For a fixed terminal row v, its closed formula is exactly the sum of
the original local weights over 1 ≤ u ≤ q0.
-/
theorem weightedTerminalRowSlice_eq_sum
    (n : ℕ) (N : Node) (v q0 : ℕ) :
    (q0 : ℤ) *
        ((n : ℤ) + 1
          + (N.F.p : ℤ) * ((v : ℤ) + (N.c2 : ℤ)) ^ 2)
      + (N.F.q : ℤ) * (weightedP2 q0 N.c1 : ℤ)
      - (N.F.K : ℤ) * ((v : ℤ) + (N.c2 : ℤ)) *
          (weightedP1 q0 N.c1 : ℤ)
      =
      ∑ u ∈ Finset.Icc (1 : ℕ) q0, weightedPoint n N u v := by
  classical
  rw [weightedP1_int_eq_sum, weightedP2_int_eq_sum]
  convert (terminal_sum_shifted_quadratic_line q0
    ((n : ℤ) + 1) (N.F.q : ℤ) (N.F.K : ℤ) (N.F.p : ℤ)
    (N.c1 : ℤ) ((v : ℤ) + (N.c2 : ℤ))).symm using 1
  · apply Finset.sum_congr rfl
    intro u hu
    simp only [weightedPoint]

/--
The complete terminal-column formula is the sum over the column slices
whose heights are selected by Vfloor.toNat.
-/
theorem weightedTerminalColumns_eq_sum_floor (n : ℕ) (N : Node) :
    weightedTerminalColumns n N =
      ∑ u ∈ Finset.Icc (1 : ℕ) N.w,
        ∑ v ∈ Finset.Icc (1 : ℕ) (N.Vfloor n u).toNat,
          weightedPoint n N u v := by
  classical
  unfold weightedTerminalColumns
  apply Finset.sum_congr rfl
  intro u hu
  dsimp
  exact weightedTerminalColumnSlice_eq_sum n N u
    (N.Vfloor n u).toNat

/--
The complete terminal-row formula is the sum over the row slices whose
widths are selected by Ufloor.toNat.
-/
theorem weightedTerminalRows_eq_sum_floor (n : ℕ) (N : Node) :
    weightedTerminalRows n N =
      ∑ v ∈ Finset.Icc (1 : ℕ) N.h,
        ∑ u ∈ Finset.Icc (1 : ℕ) (N.Ufloor n v).toNat,
          weightedPoint n N u v := by
  classical
  unfold weightedTerminalRows
  apply Finset.sum_congr rfl
  intro v hv
  dsimp
  exact weightedTerminalRowSlice_eq_sum n N v
    (N.Ufloor n v).toNat


/--
The node region specification can be written as a nested column sum,
with the hyperbola test represented by an indicator.
-/
theorem weightedRegionSpec_eq_columns (n : ℕ) (N : Node) :
    Node.weightedRegionSpec n N =
      ∑ u ∈ Finset.Icc (1 : ℕ) N.w,
        ∑ v ∈ Finset.Icc (1 : ℕ) N.h,
          if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0 := by
  classical
  simp only [Node.weightedRegionSpec, Node.weightedPointSet,
    Finset.sum_filter, Finset.sum_product]

/--
If Vfloor gives the exact last point of every column, then the terminal
column formula is exactly the weighted sum over the whole node region.
The height bound ensures that the Vfloor cutoffs stay inside the node.
-/
theorem weightedTerminalColumns_eq_regionSpec_of_Vfloor
    (n : ℕ) (N : Node)
    (hV : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
        (N.H u v ≤ (n : ℤ) ↔ v ≤ (N.Vfloor n u).toNat))
    (hVbound : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      (N.Vfloor n u).toNat ≤ N.h) :
    weightedTerminalColumns n N = Node.weightedRegionSpec n N := by
  classical
  rw [weightedTerminalColumns_eq_sum_floor, weightedRegionSpec_eq_columns]
  apply Finset.sum_congr rfl
  intro u hu
  have hset :
      (Finset.Icc (1 : ℕ) N.h).filter (fun v => N.H u v ≤ (n : ℤ)) =
        Finset.Icc 1 (N.Vfloor n u).toNat := by
    ext v
    constructor
    · intro hv
      rcases Finset.mem_filter.mp hv with ⟨hvIcc, hH⟩
      rcases Finset.mem_Icc.mp hvIcc with ⟨hv1, hvh⟩
      have hvq := (hV u hu v (Finset.mem_Icc.mpr ⟨hv1, hvh⟩)).mp hH
      exact Finset.mem_Icc.mpr ⟨hv1, hvq⟩
    · intro hvq
      rcases Finset.mem_Icc.mp hvq with ⟨hv1, hvq⟩
      have hvh : v ≤ N.h := hvq.trans (hVbound u hu)
      have hvIcc : v ∈ Finset.Icc (1 : ℕ) N.h :=
        Finset.mem_Icc.mpr ⟨hv1, hvh⟩
      have hH := (hV u hu v hvIcc).mpr hvq
      exact Finset.mem_filter.mpr ⟨hvIcc, hH⟩
  calc
    (∑ v ∈ Finset.Icc 1 (N.Vfloor n u).toNat, weightedPoint n N u v) =
        ∑ v ∈ (Finset.Icc (1 : ℕ) N.h).filter
          (fun v => N.H u v ≤ (n : ℤ)), weightedPoint n N u v := by
            rw [hset]
    _ = ∑ v ∈ Finset.Icc (1 : ℕ) N.h,
          if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0 := by
            rw [Finset.sum_filter]

/--
If Ufloor gives the exact last point of every row, then the terminal
row formula is exactly the weighted sum over the whole node region.
The width bound ensures that the Ufloor cutoffs stay inside the node.
-/
theorem weightedTerminalRows_eq_regionSpec_of_Ufloor
    (n : ℕ) (N : Node)
    (hU : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
        (N.H u v ≤ (n : ℤ) ↔ u ≤ (N.Ufloor n v).toNat))
    (hUbound : ∀ v ∈ Finset.Icc (1 : ℕ) N.h,
      (N.Ufloor n v).toNat ≤ N.w) :
    weightedTerminalRows n N = Node.weightedRegionSpec n N := by
  classical
  rw [weightedTerminalRows_eq_sum_floor, weightedRegionSpec_eq_columns]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro v hv
  have hset :
      (Finset.Icc (1 : ℕ) N.w).filter (fun u => N.H u v ≤ (n : ℤ)) =
        Finset.Icc 1 (N.Ufloor n v).toNat := by
    ext u
    constructor
    · intro hu
      rcases Finset.mem_filter.mp hu with ⟨huIcc, hH⟩
      rcases Finset.mem_Icc.mp huIcc with ⟨hu1, huw⟩
      have huq := (hU v hv u (Finset.mem_Icc.mpr ⟨hu1, huw⟩)).mp hH
      exact Finset.mem_Icc.mpr ⟨hu1, huq⟩
    · intro huq
      rcases Finset.mem_Icc.mp huq with ⟨hu1, huq⟩
      have huw : u ≤ N.w := huq.trans (hUbound v hv)
      have huIcc : u ∈ Finset.Icc (1 : ℕ) N.w :=
        Finset.mem_Icc.mpr ⟨hu1, huw⟩
      have hH := (hU v hv u huIcc).mpr huq
      exact Finset.mem_filter.mpr ⟨huIcc, hH⟩
  calc
    (∑ u ∈ Finset.Icc 1 (N.Ufloor n v).toNat, weightedPoint n N u v) =
        ∑ u ∈ (Finset.Icc (1 : ℕ) N.w).filter
          (fun u => N.H u v ≤ (n : ℤ)), weightedPoint n N u v := by
            rw [hset]
    _ = ∑ u ∈ Finset.Icc (1 : ℕ) N.w,
          if N.H u v ≤ (n : ℤ) then weightedPoint n N u v else 0 := by
            rw [Finset.sum_filter]


/--
When every point of the node rectangle is under the hyperbola, the node
region specification is simply the full weighted rectangle sum.
-/
theorem weightedRegionSpec_eq_fullBox_of_all_under
    (n : ℕ) (N : Node)
    (hAll : ∀ u ∈ Finset.Icc (1 : ℕ) N.w,
      ∀ v ∈ Finset.Icc (1 : ℕ) N.h, N.H u v ≤ (n : ℤ)) :
    Node.weightedRegionSpec n N =
      ∑ u ∈ Finset.Icc (1 : ℕ) N.w,
        ∑ v ∈ Finset.Icc (1 : ℕ) N.h,
          weightedPoint n N u v := by
  rw [weightedRegionSpec_eq_columns]
  apply Finset.sum_congr rfl
  intro u hu
  apply Finset.sum_congr rfl
  intro v hv
  simp [hAll u hu v hv]


end Sladkey
end DirichletDivisor
