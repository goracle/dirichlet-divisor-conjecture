module

public import DirichletDivisor.FrequencyLocalized.HighBandWindowCost
public import DirichletDivisor.FrequencyLocalized.FourierB2

@[expose] public section

set_option linter.style.whitespace false

/-!
# Bernoulli Fourier coefficients split exactly into transition and high bands

FourierB2 identifies the reciprocal-square cosine series with the
second Bernoulli function. HighBandWindowCost gives a pointwise
partition of the reciprocal-square coefficient into the middle transition
and the active high bands. This file combines those two facts at the
finite-sum level, with no discarded transition frequencies.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- On every finite harmonic interval covered by the dyadic schedule,
the middle-transition and high-band cosine sums add exactly to the
corresponding partial Bernoulli Fourier sum. This is the coefficient-level
bridge from the Bernoulli oscillatory term to the high-band Poisson
decomposition; the middle term remains explicit for the middle evaluator. -/
theorem highBand_bernoulli_fourier_partition
    (M J : ℕ) (H x : ℝ) (hH : 0 < H)
    (hM : (M : ℝ) ≤ H * 2 ^ J) :
    (∑ h ∈ Finset.Icc 1 M,
      highBandMiddleWeight H (h : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * x)) +
    (∑ j ∈ Finset.range J,
      ∑ h ∈ Finset.Icc 1 M,
        highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) *
          Real.cos (2 * Real.pi * (h : ℝ) * x)) =
    ∑ h ∈ Finset.Icc 1 M,
      (h : ℝ) ^ (-2 : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * x) := by
  have hswap :
      (∑ j ∈ Finset.range J,
        ∑ h ∈ Finset.Icc 1 M,
          highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * x)) =
      ∑ h ∈ Finset.Icc 1 M,
        ∑ j ∈ Finset.range J,
          highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) *
            Real.cos (2 * Real.pi * (h : ℝ) * x) := by
    rw [Finset.sum_comm]
  rw [hswap, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro h hh
  have hpart := highBand_integer_weight_partition h H hH J
    (le_trans (Nat.cast_le.mpr (Finset.mem_Icc.mp hh).2) hM)
  calc
    highBandMiddleWeight H (h : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * x) +
      ∑ j ∈ Finset.range J,
        highBandWeight (H * 2 ^ (j + 1)) (h : ℝ) *
          Real.cos (2 * Real.pi * (h : ℝ) * x) =
      (highBandMiddleWeight H (h : ℝ) +
        ∑ j ∈ Finset.range J,
          highBandWeight (H * 2 ^ (j + 1)) (h : ℝ)) *
        Real.cos (2 * Real.pi * (h : ℝ) * x) := by
          rw [← Finset.sum_mul]
          ring
    _ = (h : ℝ) ^ (-2 : ℝ) *
        Real.cos (2 * Real.pi * (h : ℝ) * x) := by rw [hpart]

end ThreeTen
end DirichletDivisor
