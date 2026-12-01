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
  calc
    (q0 : ℤ) *
        ((n : ℤ) + 1 + (N.F.q : ℤ) * ((u : ℤ) + (N.c1 : ℤ)) ^ 2)
      - (N.F.K : ℤ) * ((u : ℤ) + (N.c1 : ℤ)) *
          (∑ v ∈ Finset.Icc (1 : ℕ) q0, (v : ℤ) + (N.c2 : ℤ))
      + (N.F.p : ℤ) *
          (∑ v ∈ Finset.Icc (1 : ℕ) q0, ((v : ℤ) + (N.c2 : ℤ)) ^ 2)
      =
        (q0 : ℤ) *
          (((n : ℤ) + 1) + (N.F.q : ℤ) * ((u : ℤ) + (N.c1 : ℤ)) ^ 2)
        + (N.F.p : ℤ) *
            (∑ v ∈ Finset.Icc (1 : ℕ) q0, ((v : ℤ) + (N.c2 : ℤ)) ^ 2)
        - (N.F.K : ℤ) * ((u : ℤ) + (N.c1 : ℤ)) *
            (∑ v ∈ Finset.Icc (1 : ℕ) q0, (v : ℤ) + (N.c2 : ℤ)) := by ring
    _ = ∑ v ∈ Finset.Icc (1 : ℕ) q0,
          ((n : ℤ) + 1 + (N.F.p : ℤ) * ((v : ℤ) + (N.c2 : ℤ)) ^ 2
            - (N.F.K : ℤ) * ((u : ℤ) + (N.c1 : ℤ)) *
                ((v : ℤ) + (N.c2 : ℤ))
            + (N.F.q : ℤ) * ((u : ℤ) + (N.c1 : ℤ)) ^ 2) :=
      (terminal_sum_shifted_quadratic_line q0
        ((n : ℤ) + 1) (N.F.p : ℤ) (N.F.K : ℤ) (N.F.q : ℤ)
        (N.c2 : ℤ) ((u : ℤ) + (N.c1 : ℤ))).symm
    _ = ∑ v ∈ Finset.Icc (1 : ℕ) q0, weightedPoint n N u v := by
      apply Finset.sum_congr rfl
      intro v hv
      simp [weightedPoint]
      ring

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
  calc
    (q0 : ℤ) *
        ((n : ℤ) + 1 + (N.F.p : ℤ) * ((v : ℤ) + (N.c2 : ℤ)) ^ 2)
      + (N.F.q : ℤ) *
          (∑ u ∈ Finset.Icc (1 : ℕ) q0, ((u : ℤ) + (N.c1 : ℤ)) ^ 2)
      - (N.F.K : ℤ) * ((v : ℤ) + (N.c2 : ℤ)) *
          (∑ u ∈ Finset.Icc (1 : ℕ) q0, (u : ℤ) + (N.c1 : ℤ))
      =
        (q0 : ℤ) *
          (((n : ℤ) + 1) + (N.F.p : ℤ) * ((v : ℤ) + (N.c2 : ℤ)) ^ 2)
        + (N.F.q : ℤ) *
            (∑ u ∈ Finset.Icc (1 : ℕ) q0, ((u : ℤ) + (N.c1 : ℤ)) ^ 2)
        - (N.F.K : ℤ) * ((v : ℤ) + (N.c2 : ℤ)) *
            (∑ u ∈ Finset.Icc (1 : ℕ) q0, (u : ℤ) + (N.c1 : ℤ)) := by ring
    _ = ∑ u ∈ Finset.Icc (1 : ℕ) q0,
          ((n : ℤ) + 1 + (N.F.q : ℤ) * ((u : ℤ) + (N.c1 : ℤ)) ^ 2
            - (N.F.K : ℤ) * ((u : ℤ) + (N.c1 : ℤ)) *
                ((v : ℤ) + (N.c2 : ℤ))
            + (N.F.p : ℤ) * ((v : ℤ) + (N.c2 : ℤ)) ^ 2) :=
      (terminal_sum_shifted_quadratic_line q0
        ((n : ℤ) + 1) (N.F.q : ℤ) (N.F.K : ℤ) (N.F.p : ℤ)
        (N.c1 : ℤ) ((v : ℤ) + (N.c2 : ℤ))).symm
    _ = ∑ u ∈ Finset.Icc (1 : ℕ) q0, weightedPoint n N u v := by
      apply Finset.sum_congr rfl
      intro u hu
      simp [weightedPoint]
      ring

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

end Sladkey
end DirichletDivisor
