import Mathlib

set_option linter.style.whitespace false

namespace DirichletDivisor

open Finset

/-! # Binomial series of the square root: coefficient bound and the Taylor tail

`(1+u)^{1/2} = ∑ C(1/2,j) u^j` on `‖u‖ < 1` with `|C(1/2,j)| ≤ 1`.  Used for the bound
`‖V‖ ≤ const` on the Bernstein ellipse (paper Lemma 8, "|V(t)| < 32"). -/

theorem choose_succ_mul (a : ℂ) (n : ℕ) :
    Ring.choose a (n + 1) * ((n : ℂ) + 1) = Ring.choose a n * (a - n) := by
  rw [Ring.choose_eq_smul, Ring.choose_eq_smul]
  simp only [Nat.factorial_succ, Nat.cast_mul, Nat.cast_add, Nat.cast_one, smul_eq_mul]
  rw [descPochhammer_succ_right, Polynomial.smeval_mul]
  simp [Polynomial.smeval_natCast]
  have h1 : (n.factorial : ℂ) ≠ 0 := by exact_mod_cast n.factorial_ne_zero
  have h2 : ((n : ℂ) + 1) ≠ 0 := by exact_mod_cast n.succ_ne_zero
  field_simp

theorem norm_choose_half_le (n : ℕ) : ‖Ring.choose (1 / 2 : ℂ) n‖ ≤ 1 := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h := choose_succ_mul (1 / 2 : ℂ) n
    have hn : (0 : ℝ) < n + 1 := by positivity
    have e : ‖Ring.choose (1 / 2 : ℂ) (n + 1)‖ * (n + 1) = ‖Ring.choose (1 / 2 : ℂ) n‖ * ‖(1 / 2 : ℂ) - n‖ := by
      have := congrArg norm h
      rw [norm_mul, norm_mul] at this
      have h3 : ‖((n : ℂ) + 1)‖ = (n : ℝ) + 1 := by
        have : ((n : ℂ) + 1) = (((n : ℝ) + 1 : ℝ) : ℂ) := by push_cast; ring
        rw [this, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hn]
      rwa [h3] at this
    have h4 : ‖(1 / 2 : ℂ) - n‖ ≤ n + 1 := by
      have : ((1 / 2 : ℂ) - n) = (((1 / 2 : ℝ) - n : ℝ) : ℂ) := by push_cast; ring
      rw [this, Complex.norm_real, Real.norm_eq_abs, abs_le]
      constructor <;> nlinarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
    have : ‖Ring.choose (1 / 2 : ℂ) (n + 1)‖ * (n + 1) ≤ 1 * (n + 1) := by
      rw [e]
      exact mul_le_mul ih h4 (norm_nonneg _) zero_le_one
    exact le_of_mul_le_mul_right this hn

theorem sqrt_hasSum (u : ℂ) (hu : ‖u‖ < 1) :
    HasSum (fun n : ℕ => Ring.choose (1 / 2 : ℂ) n * u ^ n) ((1 + u) ^ (1 / 2 : ℂ)) := by
  have h := (Complex.one_add_cpow_hasFPowerSeriesOnBall_zero (a := (1 / 2 : ℂ))).hasSum
    (y := u) (by
      rw [Metric.mem_eball, edist_zero_right]
      rw [show ‖u‖ₑ = ENNReal.ofReal ‖u‖ from (ofReal_norm u).symm]
      exact ENNReal.ofReal_lt_one.2 hu)
  simp only [zero_add] at h
  convert h using 2 with n
  simp [binomialSeries, FormalMultilinearSeries.coeff_ofScalars, mul_comm]

/-- Taylor tail of `(1+u)^{1/2}` beyond degree 4. -/
theorem sqrt_tail_le (u : ℂ) (hu : ‖u‖ < 1) :
    ‖(1 + u) ^ (1 / 2 : ℂ) - ∑ j ∈ range 5, Ring.choose (1 / 2 : ℂ) j * u ^ j‖
      ≤ ‖u‖ ^ 5 / (1 - ‖u‖) := by
  have hs := sqrt_hasSum u hu
  have h5 := (hasSum_nat_add_iff' 5).2 hs
  have hg : HasSum (fun n : ℕ => ‖u‖ ^ (n + 5)) (‖u‖ ^ 5 / (1 - ‖u‖)) := by
    have := (hasSum_geometric_of_lt_one (norm_nonneg u) hu).mul_left (‖u‖ ^ 5)
    convert this using 1
    · ext n; ring
    · ring
  refine h5.norm_le_of_bounded hg fun n => ?_
  rw [norm_mul, norm_pow]
  calc ‖Ring.choose (1 / 2 : ℂ) (n + 5)‖ * ‖u‖ ^ (n + 5) ≤ 1 * ‖u‖ ^ (n + 5) :=
        mul_le_mul_of_nonneg_right (norm_choose_half_le _) (by positivity)
    _ = _ := one_mul _

end DirichletDivisor
