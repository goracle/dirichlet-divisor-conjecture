module

public import DirichletDivisor.FrequencyLocalized.CubicXSplit
public import DirichletDivisor.FrequencyLocalized.TruncatedThetaReduction
public import DirichletDivisor.FrequencyLocalized.QuadraticPrefixMoment

@[expose] public section

set_option linter.style.whitespace false

/-!
# Hiary (4.6): the exact halving identity for the weighted cubic sum

`Q(2m, j; x, c) + Q(2m, j; x + 1/2, c) = 2^{j+1} Q(m, j; 2x, 8c)`.

This is (4.6) of 0711.5005 in unnormalised form: the shift `x ↦ x + 1/2` multiplies the `k`-th term
by `(-1)^k`, so the sum of the two keeps exactly the even `k = 2i`, which is a cubic sum of half the
length with `x ↦ 2x`, `c ↦ 8c` and weight `2^j`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem cubicQ_shift_half_term (j : ℕ) (c x : ℝ) (k : ℕ) :
    ((k : ℕ) : ℂ) ^ j * unitPhase ((x + 1 / 2) * (k : ℝ) + c * (k : ℝ) ^ 3) =
      (-1 : ℂ) ^ k * (((k : ℕ) : ℂ) ^ j * unitPhase (x * (k : ℝ) + c * (k : ℝ) ^ 3)) := by
  have e : (x + 1 / 2) * (k : ℝ) + c * (k : ℝ) ^ 3 =
      (x * (k : ℝ) + c * (k : ℝ) ^ 3) + (k : ℝ) * (1 / 2) := by ring
  rw [e, unitPhase_add, unitPhase_nat_mul, unitPhase_half]
  ring

theorem cubicQ_even_odd_halving (m j : ℕ) (c x : ℝ) :
    cubicQ (2 * m) j c x + cubicQ (2 * m) j c (x + 1 / 2) =
      2 ^ (j + 1) * cubicQ m j (8 * c) (2 * x) := by
  unfold cubicQ
  have h1 : ∀ k : ℕ, ((k : ℕ) : ℂ) ^ j * unitPhase ((x + 1 / 2) * (k : ℝ) + c * (k : ℝ) ^ 3) =
      (-1 : ℂ) ^ k * (((k : ℕ) : ℂ) ^ j * unitPhase (x * (k : ℝ) + c * (k : ℝ) ^ 3)) :=
    fun k => cubicQ_shift_half_term j c x k
  simp only [h1]
  rw [← Finset.sum_add_distrib]
  have h2 : ∀ k : ℕ, ((k : ℕ) : ℂ) ^ j * unitPhase (x * (k : ℝ) + c * (k : ℝ) ^ 3) +
      (-1 : ℂ) ^ k * (((k : ℕ) : ℂ) ^ j * unitPhase (x * (k : ℝ) + c * (k : ℝ) ^ 3)) =
      (1 + (-1 : ℂ) ^ k) * (((k : ℕ) : ℂ) ^ j * unitPhase (x * (k : ℝ) + c * (k : ℝ) ^ 3)) :=
    fun k => by ring
  simp only [h2]
  rw [sum_range_two_mul_even_odd]
  have hev : ∀ i : ℕ, (1 + (-1 : ℂ) ^ (2 * i)) * (((2 * i : ℕ) : ℂ) ^ j *
      unitPhase (x * ((2 * i : ℕ) : ℝ) + c * ((2 * i : ℕ) : ℝ) ^ 3)) =
      2 ^ (j + 1) * (((i : ℕ) : ℂ) ^ j * unitPhase (2 * x * (i : ℝ) + 8 * c * (i : ℝ) ^ 3)) := by
    intro i
    have e : unitPhase (x * ((2 * i : ℕ) : ℝ) + c * ((2 * i : ℕ) : ℝ) ^ 3) =
        unitPhase (2 * x * (i : ℝ) + 8 * c * (i : ℝ) ^ 3) := by
      congr 1; push_cast; ring
    rw [e, pow_mul]
    norm_num
    push_cast
    ring
  have hod : ∀ i : ℕ, (1 + (-1 : ℂ) ^ (2 * i + 1)) * (((2 * i + 1 : ℕ) : ℂ) ^ j *
      unitPhase (x * ((2 * i + 1 : ℕ) : ℝ) + c * ((2 * i + 1 : ℕ) : ℝ) ^ 3)) = 0 := by
    intro i
    rw [pow_succ, pow_mul]
    norm_num
  simp only [hev, hod, Finset.sum_const_zero, add_zero]
  rw [← Finset.mul_sum]

end ThreeTen
end DirichletDivisor
