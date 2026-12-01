import DirichletDivisor.Sladkey.WeightedPowerSums

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- The sum of a constant over the positive integers through q. -/
private theorem sum_Icc_one_const (q : ℕ) (z : ℤ) :
    (∑ j ∈ Finset.Icc 1 q, z) = (q : ℤ) * z := by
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
    (∑ i ∈ Finset.Icc 1 w,
      A + α * ((i : ℤ) + c) ^ 2
        - β * ((i : ℤ) + c) * d + γ * d ^ 2) =
      (w : ℤ) * (A + γ * d ^ 2)
        + α * (∑ i ∈ Finset.Icc 1 w, ((i : ℤ) + c) ^ 2)
        - β * d * (∑ i ∈ Finset.Icc 1 w, ((i : ℤ) + c)) := by
  classical
  calc
    (∑ i ∈ Finset.Icc 1 w,
      A + α * ((i : ℤ) + c) ^ 2
        - β * ((i : ℤ) + c) * d + γ * d ^ 2) =
      ∑ i ∈ Finset.Icc 1 w,
        A + α * ((i : ℤ) + c) ^ 2
          - (β * d) * ((i : ℤ) + c) + γ * d ^ 2 := by
            apply Finset.sum_congr rfl
            intro i hi
            ring
    _ =
      (∑ i ∈ Finset.Icc 1 w, A)
        + (∑ i ∈ Finset.Icc 1 w,
            α * ((i : ℤ) + c) ^ 2)
        - (∑ i ∈ Finset.Icc 1 w,
            (β * d) * ((i : ℤ) + c))
        + (∑ i ∈ Finset.Icc 1 w, γ * d ^ 2) := by
          simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib]
    _ =
      (w : ℤ) * (A + γ * d ^ 2)
        + α * (∑ i ∈ Finset.Icc 1 w, ((i : ℤ) + c) ^ 2)
        - β * d * (∑ i ∈ Finset.Icc 1 w, ((i : ℤ) + c)) := by
          rw [← Finset.mul_sum, ← Finset.mul_sum]
          rw [sum_Icc_one_const, sum_Icc_one_const]
          ring

/--
The closed row formula is exactly the sum of weightedPoint over the
complete first row v = 1.
-/
theorem weightedRowV1_eq_sum (n : ℕ) (N : Node) :
    weightedRowV1 n N =
      ∑ u ∈ Finset.Icc 1 N.w, weightedPoint n N u 1 := by
  classical
  dsimp [weightedRowV1]
  rw [weightedP1_int_eq_sum, weightedP2_int_eq_sum]
  calc
    (N.w : ℤ) *
        ((n : ℤ) + 1 + (N.F.p : ℤ) * ((N.c2 : ℤ) + 1) ^ 2)
      + (N.F.q : ℤ) *
          (∑ u ∈ Finset.Icc 1 N.w,
            ((u : ℤ) + (N.c1 : ℤ)) ^ 2)
      - (N.F.K : ℤ) * ((N.c2 : ℤ) + 1) *
          (∑ u ∈ Finset.Icc 1 N.w, (u : ℤ) + (N.c1 : ℤ)) =
      ∑ u ∈ Finset.Icc 1 N.w,
        (n : ℤ) + 1
          + (N.F.q : ℤ) * ((u : ℤ) + (N.c1 : ℤ)) ^ 2
          - (N.F.K : ℤ) * ((u : ℤ) + (N.c1 : ℤ)) *
              ((N.c2 : ℤ) + 1)
          + (N.F.p : ℤ) * ((N.c2 : ℤ) + 1) ^ 2 := by
        exact (sum_shifted_quadratic_line N.w
          ((n : ℤ) + 1) (N.F.q : ℤ) (N.F.K : ℤ) (N.F.p : ℤ)
          (N.c1 : ℤ) ((N.c2 : ℤ) + 1)).symm
    _ = ∑ u ∈ Finset.Icc 1 N.w, weightedPoint n N u 1 := by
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
      ∑ v ∈ Finset.Icc 1 N.h, weightedPoint n N 1 v := by
  classical
  dsimp [weightedColU1]
  rw [weightedP1_int_eq_sum, weightedP2_int_eq_sum]
  calc
    (N.h : ℤ) *
        ((n : ℤ) + 1
          + (N.F.q : ℤ) * ((N.c1 : ℤ) + 1) ^ 2)
      - (N.F.K : ℤ) * ((N.c1 : ℤ) + 1) *
          (∑ v ∈ Finset.Icc 1 N.h, (v : ℤ) + (N.c2 : ℤ))
      + (N.F.p : ℤ) *
          (∑ v ∈ Finset.Icc 1 N.h,
            ((v : ℤ) + (N.c2 : ℤ)) ^ 2) =
      ∑ v ∈ Finset.Icc 1 N.h,
        (n : ℤ) + 1
          + (N.F.p : ℤ) * ((v : ℤ) + (N.c2 : ℤ)) ^ 2
          - (N.F.K : ℤ) * ((v : ℤ) + (N.c2 : ℤ)) *
              ((N.c1 : ℤ) + 1)
          + (N.F.q : ℤ) * ((N.c1 : ℤ) + 1) ^ 2 := by
        calc
          _ = (N.h : ℤ) *
                ((n : ℤ) + 1
                  + (N.F.q : ℤ) * ((N.c1 : ℤ) + 1) ^ 2)
                + (N.F.p : ℤ) *
                  (∑ v ∈ Finset.Icc 1 N.h,
                    ((v : ℤ) + (N.c2 : ℤ)) ^ 2)
                - (N.F.K : ℤ) * ((N.c1 : ℤ) + 1) *
                  (∑ v ∈ Finset.Icc 1 N.h,
                    (v : ℤ) + (N.c2 : ℤ)) := by
                    ring
          _ = _ := (sum_shifted_quadratic_line N.h
            ((n : ℤ) + 1) (N.F.p : ℤ) (N.F.K : ℤ) (N.F.q : ℤ)
            (N.c2 : ℤ) ((N.c1 : ℤ) + 1)).symm
    _ = ∑ v ∈ Finset.Icc 1 N.h, weightedPoint n N 1 v := by
        apply Finset.sum_congr rfl
        intro v hv
        simp [weightedPoint]
        ring

end Sladkey
end DirichletDivisor
