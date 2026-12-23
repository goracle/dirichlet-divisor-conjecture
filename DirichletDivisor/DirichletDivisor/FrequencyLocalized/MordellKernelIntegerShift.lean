module

public import DirichletDivisor.FrequencyLocalized.MordellKernel

@[expose] public section

set_option linter.style.whitespace false

/-!
# Exact integer shifts of the Mordell kernel

The fixed-point half-line evaluator is most convenient when its kernel
argument lies in [-1/2, 1/2]. Actual theta-boundary arguments need not already
lie there. The Mordell step-1 equation gives an exact finite correction for
shifting an arbitrary nonnegative integer number of units.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The Gaussian term in the Mordell kernel's step-1 difference equation. -/
noncomputable def mordellKShiftGaussian (τ x : ℝ) : ℂ :=
  2 / (Real.sqrt (2 * τ) : ℂ) *
    unitPhase (-1 / 8 - (x + 1 / 2) ^ 2 / (4 * τ))

/-- The Mordell difference equation written as a one-sided recurrence. -/
theorem mordellK_succ_shift (τ x : ℝ) (hτ : 0 < τ) :
    mordellK τ (x + 1) =
      mordellKShiftGaussian τ x - mordellK τ x := by
  have h := (mordellK_diff1 τ hτ) x
  change mordellK τ x + mordellK τ (x + 1) =
    mordellKShiftGaussian τ x at h
  linear_combination h

/-- Exact reduction of an integer-shifted Mordell argument.

For shift length one this is K(v+1) = G(v)-K(v). For shift length two it
gives K(v+2) = G(v+1)-G(v)+K(v). The finite alternating sum is retained
explicitly so the theorem can be used with any shift length. -/
theorem mordellK_integerShift (τ v : ℝ) (hτ : 0 < τ) (b : ℕ) :
    mordellK τ (v + (b : ℝ)) =
      (-1 : ℂ) ^ b * mordellK τ v +
        ∑ j ∈ Finset.range b,
          (-1 : ℂ) ^ (b - 1 - j) * mordellKShiftGaussian τ (v + j) := by
  induction b with
  | zero =>
      simp
  | succ b ih =>
      have hnext : mordellK τ (v + ((b + 1 : ℕ) : ℝ)) =
          mordellKShiftGaussian τ (v + (b : ℝ)) -
            mordellK τ (v + (b : ℝ)) := by
        have harg : v + ((b + 1 : ℕ) : ℝ) =
            (v + (b : ℝ)) + 1 := by
          push_cast
          ring
        rw [harg]
        exact mordellK_succ_shift τ (v + (b : ℝ)) hτ
      rw [hnext, ih, Finset.sum_range_succ]
      have hprefix :
          (∑ j ∈ Finset.range b,
            (-1 : ℂ) ^ ((b + 1) - 1 - j) *
              mordellKShiftGaussian τ (v + j)) =
          ∑ j ∈ Finset.range b,
            (-1 : ℂ) ^ (b - j) *
              mordellKShiftGaussian τ (v + j) := by
        apply Finset.sum_congr rfl
        intro j hj
        congr 1
      have hlast :
          (-1 : ℂ) ^ ((b + 1) - 1 - b) *
              mordellKShiftGaussian τ (v + b) =
            mordellKShiftGaussian τ (v + b) := by
        have he : (b + 1) - 1 - b = 0 := by omega
        rw [he, pow_zero, one_mul]
      have hcoeff : -((-1 : ℂ) ^ b) = (-1 : ℂ) ^ (b + 1) := by
        rw [pow_succ]
        ring
      have hsum :
          -(∑ j ∈ Finset.range b,
              (-1 : ℂ) ^ (b - 1 - j) *
                mordellKShiftGaussian τ (v + j)) =
            ∑ j ∈ Finset.range b,
              (-1 : ℂ) ^ (b - j) *
                mordellKShiftGaussian τ (v + j) := by
        rw [← Finset.sum_neg_distrib]
        apply Finset.sum_congr rfl
        intro j hj
        have hjlt : j < b := Finset.mem_range.mp hj
        have he : b - j = (b - 1 - j) + 1 := by omega
        rw [he, pow_succ]
        ring
      rw [hprefix, hlast, ← hcoeff, ← hsum]
      ring

end ThreeTen
end DirichletDivisor
