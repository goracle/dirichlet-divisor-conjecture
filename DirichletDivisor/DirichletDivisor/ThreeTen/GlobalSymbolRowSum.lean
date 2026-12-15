module

public import Mathlib.Analysis.PSeries
public import DirichletDivisor.ThreeTen.GlobalSymbolVBound

set_option linter.style.whitespace false

@[expose] public section

/-!
# Summing the K=8 stationary-row remainder

The order-16 global-symbol theorem is uniform in the sinc parameter. For
stationary rows with positive indices n,k, the scale factors are

  x₀² = nN/k,       λ² = nNk.

After the existing n⁻² outer weight, the K=8 factor
x₀² λ⁻⁸ / n² is exactly N⁻³ n⁻⁵ k⁻⁵. The shifted p-series below bounds the
sum over any finite set of rows, even after dropping the cone restriction
k ≥ Qn. The only remaining numerical condition for a 1/N allocation is that
the constant times R^16 is at most N².
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The shifted reciprocal fifth power; its sum is ζ(5). -/
noncomputable def rowInvFive (n : ℕ) : ℝ :=
  (((n : ℝ) + 1) ^ 5)⁻¹

theorem rowInvFive_nonneg (n : ℕ) : 0 ≤ rowInvFive n := by
  unfold rowInvFive
  positivity

theorem summable_rowInvFive : Summable rowInvFive := by
  have h0 : Summable (fun n : ℕ => ((n : ℝ) ^ (5 : ℝ))⁻¹) :=
    (Real.summable_nat_rpow_inv).2 (by norm_num : 1 < (5 : ℝ))
  have hshift : Summable
      (fun n : ℕ => (((n + 1 : ℕ) : ℝ) ^ (5 : ℝ))⁻¹) :=
    (summable_nat_add_iff
      (f := fun n : ℕ => ((n : ℝ) ^ (5 : ℝ))⁻¹) 1).2 h0
  change Summable (fun n : ℕ => rowInvFive n)
  rw [show (fun n : ℕ => rowInvFive n) =
      (fun n : ℕ => (((n + 1 : ℕ) : ℝ) ^ (5 : ℝ))⁻¹) by
        funext n
        simp [rowInvFive, Nat.cast_add, Real.rpow_natCast]]
  exact hshift

/-- The convergent shifted p-series, written as a named constant. -/
noncomputable def rowZetaFive : ℝ := ∑' n : ℕ, rowInvFive n

theorem rowZetaFive_nonneg : 0 ≤ rowZetaFive := by
  unfold rowZetaFive
  exact tsum_nonneg (fun n => rowInvFive_nonneg n)

/-- The two-dimensional product majorant is summable. -/
theorem summable_rowInvFive_pair :
    Summable (fun p : ℕ × ℕ => rowInvFive p.1 * rowInvFive p.2) :=
  (summable_rowInvFive).mul_of_nonneg summable_rowInvFive
    rowInvFive_nonneg rowInvFive_nonneg

/-- The full lattice mass factors as ζ(5)². -/
theorem tsum_rowInvFive_pair :
    (∑' p : ℕ × ℕ, rowInvFive p.1 * rowInvFive p.2) = rowZetaFive ^ 2 := by
  have h := (summable_rowInvFive).tsum_mul_tsum
    summable_rowInvFive summable_rowInvFive_pair
  calc
    (∑' p : ℕ × ℕ, rowInvFive p.1 * rowInvFive p.2)
        = (∑' n : ℕ, rowInvFive n) * (∑' n : ℕ, rowInvFive n) := h.symm
    _ = rowZetaFive ^ 2 := by
      unfold rowZetaFive
      ring

/-- Every finite set of stationary row indices has total reciprocal-fifth
mass at most ζ(5)². In particular, imposing k ≥ Qn can only decrease it. -/
theorem finite_rowInvFive_pair_le (S : Finset (ℕ × ℕ)) :
    (∑ p ∈ S, rowInvFive p.1 * rowInvFive p.2) ≤ rowZetaFive ^ 2 := by
  calc
    (∑ p ∈ S, rowInvFive p.1 * rowInvFive p.2)
        ≤ ∑' p : ℕ × ℕ, rowInvFive p.1 * rowInvFive p.2 :=
          Summable.sum_le_tsum S
            (fun p _ => mul_nonneg (rowInvFive_nonneg p.1) (rowInvFive_nonneg p.2))
            summable_rowInvFive_pair
    _ = rowZetaFive ^ 2 := tsum_rowInvFive_pair

/-- The row-sum majorant with the geometric N⁻³ factor and an arbitrary
nonnegative constant A (which may include the chirp, Hadamard, and L¹
envelope constants, as well as R^16). -/
noncomputable def rowKernel (A N : ℝ) (p : ℕ × ℕ) : ℝ :=
  (A / N ^ 3) * (rowInvFive p.1 * rowInvFive p.2)

theorem rowKernel_nonneg (A N : ℝ) (hA : 0 ≤ A) (hN : 0 < N)
    (p : ℕ × ℕ) : 0 ≤ rowKernel A N p := by
  unfold rowKernel
  exact mul_nonneg
    (div_nonneg hA (pow_nonneg hN.le 3))
    (mul_nonneg (rowInvFive_nonneg p.1) (rowInvFive_nonneg p.2))

/-- Sum of the row majorant over any finite active call set. -/
theorem finite_rowKernel_sum_le (A N : ℝ) (hA : 0 ≤ A) (hN : 0 < N)
    (S : Finset (ℕ × ℕ)) :
    (∑ p ∈ S, rowKernel A N p) ≤ (A / N ^ 3) * rowZetaFive ^ 2 := by
  change (∑ p ∈ S, (A / N ^ 3) *
      (rowInvFive p.1 * rowInvFive p.2)) ≤ _
  rw [← Finset.mul_sum]
  exact mul_le_mul_of_nonneg_left (finite_rowInvFive_pair_le S)
    (div_nonneg hA (pow_nonneg hN.le 3))

/-- If A·ζ(5)² ≤ N², the complete finite row-remainder majorant fits
inside the 1/N error allocation. -/
theorem finite_rowKernel_sum_le_one_div (A N : ℝ) (hA : 0 ≤ A) (hN : 0 < N)
    (S : Finset (ℕ × ℕ)) (hbudget : A * rowZetaFive ^ 2 ≤ N ^ 2) :
    (∑ p ∈ S, rowKernel A N p) ≤ N⁻¹ := by
  calc
    (∑ p ∈ S, rowKernel A N p)
        ≤ (A / N ^ 3) * rowZetaFive ^ 2 :=
          finite_rowKernel_sum_le A N hA hN S
    _ = (A * rowZetaFive ^ 2) / N ^ 3 := by ring
    _ ≤ N ^ 2 / N ^ 3 :=
      div_le_div_of_nonneg_right hbudget (by positivity)
    _ = N⁻¹ := by
      field_simp [hN.ne']
      <;> ring

/-- Exact scale identity for the K=8 row remainder, including the n⁻²
outer weight. The positive integer row indices are represented by n+1,k+1
in the ℕ × ℕ call set. -/
theorem stationary_row_weight_identity (N : ℝ) (n k : ℕ) (hN : 0 < N) :
    (((n : ℝ) + 1) ^ 2)⁻¹ *
        (((n : ℝ) + 1) * N / ((k : ℝ) + 1)) *
        ((((n : ℝ) + 1) * N * ((k : ℝ) + 1)) ^ 4)⁻¹
      = (N ^ 3)⁻¹ * rowInvFive n * rowInvFive k := by
  have hn : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  have hk : (0 : ℝ) < (k : ℝ) + 1 := by positivity
  unfold rowInvFive
  field_simp [hN.ne', ne_of_gt hn, ne_of_gt hk]
  <;> ring

/-- The same weight identity with genuinely positive row indices.
The call set uses zero-based coordinates, so the pair (n-1,k-1) represents
the analytic row (n,k) with n,k ≥ 1. -/
theorem stationary_row_weight_identity_pos
    (N : ℝ) (n k : ℕ) (hN : 0 < N)
    (hn : 1 ≤ n) (hk : 1 ≤ k) :
    ((n : ℝ) ^ 2)⁻¹ *
        ((n : ℝ) * N / (k : ℝ)) *
        (((n : ℝ) * N * (k : ℝ)) ^ 4)⁻¹
      = (N ^ 3)⁻¹ * rowInvFive (n - 1) * rowInvFive (k - 1) := by
  have hnc : ((n - 1 : ℕ) : ℝ) + 1 = (n : ℝ) := by
    norm_cast
    omega
  have hkc : ((k - 1 : ℕ) : ℝ) + 1 = (k : ℝ) := by
    norm_cast
    omega
  rw [← hnc, ← hkc]
  exact stationary_row_weight_identity N (n - 1) (k - 1) hN


/-- Exact total mass of the reciprocal-fifth row kernel over the full
zero-based lattice. This is the infinite Poisson row domain, not a finite
truncation of the k-index. -/
theorem tsum_rowKernel_eq (A N : ℝ) :
    (∑' p : ℕ × ℕ, rowKernel A N p) =
      (A / N ^ 3) * rowZetaFive ^ 2 := by
  calc
    (∑' p : ℕ × ℕ, rowKernel A N p)
        = (A / N ^ 3) *
            (∑' p : ℕ × ℕ, rowInvFive p.1 * rowInvFive p.2) := by
              simp only [rowKernel]
              rw [summable_rowInvFive_pair.tsum_mul_left]
    _ = (A / N ^ 3) * rowZetaFive ^ 2 := by
          rw [tsum_rowInvFive_pair]

/-- The full-lattice row-kernel sum fits the 1/N allocation under the
same coefficient budget used for finite row sets. -/
theorem tsum_rowKernel_le_one_div (A N : ℝ) (hN : 0 < N)
    (hbudget : A * rowZetaFive ^ 2 ≤ N ^ 2) :
    (∑' p : ℕ × ℕ, rowKernel A N p) ≤ N⁻¹ := by
  calc
    (∑' p : ℕ × ℕ, rowKernel A N p)
        = (A / N ^ 3) * rowZetaFive ^ 2 := tsum_rowKernel_eq A N
    _ = (A * rowZetaFive ^ 2) / N ^ 3 := by ring
    _ ≤ N ^ 2 / N ^ 3 :=
      div_le_div_of_nonneg_right hbudget (by positivity)
    _ = N⁻¹ := by
      field_simp [hN.ne']
      <;> ring


/-- The row kernel is summable on the full lattice, since it is a scalar
multiple of the reciprocal-fifth product. -/
theorem summable_rowKernel (A N : ℝ) :
    Summable (fun p : ℕ × ℕ => rowKernel A N p) := by
  change Summable (fun p : ℕ × ℕ =>
    (A / N ^ 3) * (rowInvFive p.1 * rowInvFive p.2))
  exact summable_rowInvFive_pair.mul_left (A / N ^ 3)

end ThreeTen
end DirichletDivisor
