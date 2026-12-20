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
    (hT : 0 < T) (hδ : 0 ≤ δ) (hW : 0 ≤ W)
    (hgrid : ∀ ξ : ℝ, |ξ - grid ξ| ≤ δ)
    (hweight : 0 ≤ (p.1 : ℝ) / T)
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
    (hT : 0 < T) (hδ : 0 ≤ δ) (hW : 0 ≤ W)
    (hgrid : ∀ ξ : ℝ, |ξ - grid ξ| ≤ δ)
    (hweight : ∀ p ∈ S, 0 ≤ (p.1 : ℝ) / T)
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
        N T δ W p grid hT hδ hW hgrid (hweight p hp) (hweight_le p hp)
    _ = (S.card : ℝ) * (W * (12 * Real.pi * δ)) := by
      rw [Finset.sum_const, nsmul_eq_mul]
    _ = (S.card : ℝ) * W * (12 * Real.pi * δ) := by ring

end ThreeTen
end DirichletDivisor
