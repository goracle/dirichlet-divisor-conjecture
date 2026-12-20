module

public import DirichletDivisor.FrequencyLocalized.HighBandWindowCost
public import DirichletDivisor.FrequencyLocalized.HighBandKernelRegularity

@[expose] public section

/-!
# Finite-grid approximation of the high-band product-fiber sum

The high-band Poisson/fiber theorem reduces the arithmetic interior to
finite sums of highBandPairKernelContribution.  This module propagates
the explicit Lipschitz error for highBandKernel through those sums.

The result is an analytic discretization bound.  The construction and
bit-cost of certified grid values remain a separate numerical task.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Replace the exact Fourier-kernel value in one divisor-pair contribution
by a value sampled at a nearby frequency-grid point. -/
noncomputable def highBandPairKernelGridContribution
    (N : ℝ) (T : ℝ) (p : ℕ × ℕ) (grid : ℝ → ℝ) : ℝ :=
  ((p.1 : ℝ) / T) *
    highBandKernel
      (grid ((T / (p.1 : ℝ)) *
        (N - (p.1 : ℝ) * (p.2 : ℝ))))

/-- Pointwise error for one pair: the Poisson prefactor multiplies the
kernel's 12*pi*delta grid error. -/
theorem highBandPairKernelContribution_grid_error
    (N T δ W : ℝ) (p : ℕ × ℕ) (grid : ℝ → ℝ)
    (hT : 0 < T) (hδ : 0 ≤ δ)
    (hgrid : ∀ ξ : ℝ, |ξ - grid ξ| ≤ δ)
    (hweight_le : (p.1 : ℝ) / T ≤ W) :
    |highBandPairKernelContribution N T p -
        highBandPairKernelGridContribution N T p grid| ≤
      W * (12 * Real.pi * δ) := by
  let ξ : ℝ := (T / (p.1 : ℝ)) *
    (N - (p.1 : ℝ) * (p.2 : ℝ))
  have hkernel :
      |highBandKernel ξ - highBandKernel (grid ξ)| ≤
        12 * Real.pi * δ :=
    highBandKernel_grid_error ξ (grid ξ) δ (hgrid ξ)
  have hweight : 0 ≤ (p.1 : ℝ) / T :=
    div_nonneg (Nat.cast_nonneg _) hT.le
  have herror_nonneg : 0 ≤ 12 * Real.pi * δ := by positivity
  calc
    |highBandPairKernelContribution N T p -
        highBandPairKernelGridContribution N T p grid|
      = |((p.1 : ℝ) / T) *
          (highBandKernel ξ - highBandKernel (grid ξ))| := by
            simp [highBandPairKernelContribution,
              highBandPairKernelGridContribution, ξ, mul_sub]
    _ = ((p.1 : ℝ) / T) *
          |highBandKernel ξ - highBandKernel (grid ξ)| := by
            rw [abs_mul, abs_of_nonneg hweight]
    _ ≤ ((p.1 : ℝ) / T) * (12 * Real.pi * δ) :=
      mul_le_mul_of_nonneg_left hkernel hweight
    _ ≤ W * (12 * Real.pi * δ) :=
      mul_le_mul_of_nonneg_right hweight_le herror_nonneg

/-- Finite-sum propagation of the grid error.  If every pair in a finite
set has Poisson prefactor at most W, replacing every exact kernel value by
a grid value within delta changes the entire sum by at most
|S| * W * 12*pi*delta. -/
theorem highBandPairKernelGrid_sum_error
    (N T δ W : ℝ) (S : Finset (ℕ × ℕ)) (grid : ℝ → ℝ)
    (hT : 0 < T) (hδ : 0 ≤ δ)
    (hgrid : ∀ ξ : ℝ, |ξ - grid ξ| ≤ δ)
    (hweight_le : ∀ p ∈ S, (p.1 : ℝ) / T ≤ W) :
    |(∑ p ∈ S, highBandPairKernelContribution N T p) -
        (∑ p ∈ S, highBandPairKernelGridContribution N T p grid)| ≤
      (S.card : ℝ) * W * (12 * Real.pi * δ) := by
  have hsum :
      (∑ p ∈ S, highBandPairKernelContribution N T p) -
          (∑ p ∈ S, highBandPairKernelGridContribution N T p grid) =
        ∑ p ∈ S,
          (highBandPairKernelContribution N T p -
            highBandPairKernelGridContribution N T p grid) := by
    rw [Finset.sum_sub_distrib]
  calc
    |(∑ p ∈ S, highBandPairKernelContribution N T p) -
        (∑ p ∈ S, highBandPairKernelGridContribution N T p grid)|
      = |∑ p ∈ S,
          (highBandPairKernelContribution N T p -
            highBandPairKernelGridContribution N T p grid)| := by
              rw [hsum]
    _ ≤ ∑ p ∈ S,
          |highBandPairKernelContribution N T p -
            highBandPairKernelGridContribution N T p grid| :=
      Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _p ∈ S, W * (12 * Real.pi * δ) := by
      apply Finset.sum_le_sum
      intro p hp
      exact highBandPairKernelContribution_grid_error
        N T δ W p grid hT hδ hgrid (hweight_le p hp)
    _ = (S.card : ℝ) * (W * (12 * Real.pi * δ)) := by
      rw [Finset.sum_const, nsmul_eq_mul]
    _ = (S.card : ℝ) * W * (12 * Real.pi * δ) := by ring



/-- Aggregate grid error over a finite dyadic family.  The frequency scale,
interior pair set, and grid may vary by band.  If every band has at most C
pairs and every Poisson prefactor is at most W, the complete sum has error
at most J*C*W*12*pi*delta. -/
theorem highBandPairKernelGrid_bands_sum_error
    (N δ W C : ℝ) (J : ℕ)
    (T : ℕ → ℝ) (S : ℕ → Finset (ℕ × ℕ))
    (grid : ℕ → ℝ → ℝ)
    (hδ : 0 ≤ δ) (hW : 0 ≤ W) (hC : 0 ≤ C)
    (hT : ∀ j ∈ Finset.range J, 0 < T j)
    (hgrid : ∀ j ∈ Finset.range J, ∀ ξ : ℝ,
      |ξ - grid j ξ| ≤ δ)
    (hweight : ∀ j ∈ Finset.range J, ∀ p ∈ S j,
      (p.1 : ℝ) / T j ≤ W)
    (hcard : ∀ j ∈ Finset.range J, (S j).card ≤ C) :
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ S j, highBandPairKernelContribution N (T j) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ S j, highBandPairKernelGridContribution N (T j) p
          (grid j))| ≤
      (J : ℝ) * C * W * (12 * Real.pi * δ) := by
  let bandError : ℕ → ℝ := fun j =>
    (∑ p ∈ S j, highBandPairKernelContribution N (T j) p) -
      (∑ p ∈ S j, highBandPairKernelGridContribution N (T j) p
        (grid j))
  have hbandError :
      ∀ j ∈ Finset.range J,
        |bandError j| ≤ C * (W * (12 * Real.pi * δ)) := by
    intro j hj
    have hsingle := highBandPairKernelGrid_sum_error
      N (T j) δ W (S j) (grid j)
      (hT j hj) hδ (hgrid j hj) (hweight j hj)
    have hcardR : ((S j).card : ℝ) ≤ C := by
      exact_mod_cast hcard j hj
    calc
      |bandError j|
          ≤ ((S j).card : ℝ) * (W * (12 * Real.pi * δ)) := by
            simpa [bandError, mul_assoc] using hsingle
      _ ≤ C * (W * (12 * Real.pi * δ)) :=
        mul_le_mul_of_nonneg_right hcardR (by positivity)
  have hsum :
      (∑ j ∈ Finset.range J,
          ∑ p ∈ S j, highBandPairKernelContribution N (T j) p) -
        (∑ j ∈ Finset.range J,
          ∑ p ∈ S j, highBandPairKernelGridContribution N (T j) p
            (grid j)) =
        ∑ j ∈ Finset.range J, bandError j := by
    simp only [bandError]
    rw [Finset.sum_sub_distrib]
  calc
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ S j, highBandPairKernelContribution N (T j) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ S j, highBandPairKernelGridContribution N (T j) p
          (grid j))|
      = |∑ j ∈ Finset.range J, bandError j| := by rw [hsum]
    _ ≤ ∑ j ∈ Finset.range J, |bandError j| :=
      Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j ∈ Finset.range J, C * (W * (12 * Real.pi * δ)) := by
      apply Finset.sum_le_sum
      intro j hj
      exact hbandError j hj
    _ = (J : ℝ) * (C * (W * (12 * Real.pi * δ))) := by
      rw [Finset.sum_const, nsmul_eq_mul]
    _ = (J : ℝ) * C * W * (12 * Real.pi * δ) := by ring


end ThreeTen
end DirichletDivisor
