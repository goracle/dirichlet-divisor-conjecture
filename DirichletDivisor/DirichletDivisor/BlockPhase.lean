import DirichletDivisor.SqrtSeries
import DirichletDivisor.BlockPoly

set_option linter.style.whitespace false

namespace DirichletDivisor

open Finset

/-- Residual phase `V(t) = A (1+ρt)^{1/2} − ∑_{j<5} q_j t^j` (paper Lemma 8). -/
noncomputable def phaseV (A ρ : ℝ) (q : ℕ → ℤ) (t : ℂ) : ℂ :=
  (A : ℂ) * (1 + (ρ : ℂ) * t) ^ (1 / 2 : ℂ) - ∑ j ∈ range 5, (q j : ℂ) * t ^ j

/-- `‖V(t)‖ ≤ 32` when the first five coefficients are rounded (`|A C(1/2,j) ρ^j − q_j| ≤ 1/2`),
`ρ ≤ 1/8`, `‖t‖ ≤ 3/2` and the tail scale `A ρ^5 ≤ 1`. -/
theorem norm_phaseV_le (A ρ : ℝ) (q : ℕ → ℤ) (t : ℂ) (hA : 0 ≤ A) (hρ0 : 0 ≤ ρ) (hρ : ρ ≤ 1 / 8)
    (ht : ‖t‖ ≤ 3 / 2) (hq : ∀ j < 5, ‖(A : ℂ) * Ring.choose (1 / 2 : ℂ) j * (ρ : ℂ) ^ j - q j‖ ≤ 1 / 2)
    (hAρ : A * ρ ^ 5 ≤ 1) : ‖phaseV A ρ q t‖ ≤ 32 := by
  set u : ℂ := (ρ : ℂ) * t with hu
  have hun : ‖u‖ ≤ 3 / 16 := by
    rw [hu, norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hρ0]
    nlinarith [norm_nonneg t]
  have hu1 : ‖u‖ < 1 := by linarith
  have hdec : phaseV A ρ q t = (A : ℂ) * ((1 + u) ^ (1 / 2 : ℂ)
        - ∑ j ∈ range 5, Ring.choose (1 / 2 : ℂ) j * u ^ j)
      + ∑ j ∈ range 5, ((A : ℂ) * Ring.choose (1 / 2 : ℂ) j * (ρ : ℂ) ^ j - q j) * t ^ j := by
    unfold phaseV
    have hs : ∑ j ∈ range 5, ((A : ℂ) * Ring.choose (1 / 2 : ℂ) j * (ρ : ℂ) ^ j - q j) * t ^ j
        = ∑ j ∈ range 5, (A : ℂ) * (Ring.choose (1 / 2 : ℂ) j * u ^ j)
          - ∑ j ∈ range 5, (q j : ℂ) * t ^ j := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp only [hu, mul_pow]; ring
    rw [hs, mul_sub, ← Finset.mul_sum]
    ring
  rw [hdec]
  refine (norm_add_le _ _).trans ?_
  have h1 : ‖(A : ℂ) * ((1 + u) ^ (1 / 2 : ℂ)
        - ∑ j ∈ range 5, Ring.choose (1 / 2 : ℂ) j * u ^ j)‖ ≤ 16 := by
    rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hA]
    have ht5 := sqrt_tail_le u hu1
    have hn5 : ‖u‖ ^ 5 ≤ ρ ^ 5 * (3 / 2) ^ 5 := by
      rw [hu, norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hρ0, mul_pow]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) ht 5) (by positivity)
    have hd : (13 / 16 : ℝ) ≤ 1 - ‖u‖ := by linarith
    have h2 : ‖u‖ ^ 5 / (1 - ‖u‖) ≤ ρ ^ 5 * (3 / 2) ^ 5 / (13 / 16) :=
      (div_le_div_of_nonneg_left (by positivity) (by norm_num) hd).trans'
        (div_le_div_of_nonneg_right hn5 (by linarith))
    calc A * ‖(1 + u) ^ (1 / 2 : ℂ) - ∑ j ∈ range 5, Ring.choose (1 / 2 : ℂ) j * u ^ j‖
        ≤ A * (ρ ^ 5 * (3 / 2) ^ 5 / (13 / 16)) :=
          mul_le_mul_of_nonneg_left (ht5.trans h2) hA
      _ = (A * ρ ^ 5) * ((3 / 2) ^ 5 / (13 / 16)) := by ring
      _ ≤ 1 * ((3 / 2) ^ 5 / (13 / 16)) := mul_le_mul_of_nonneg_right hAρ (by positivity)
      _ ≤ 16 := by norm_num
  have h2 : ‖∑ j ∈ range 5, ((A : ℂ) * Ring.choose (1 / 2 : ℂ) j * (ρ : ℂ) ^ j - q j) * t ^ j‖
      ≤ 16 := by
    refine (norm_sum_le _ _).trans ?_
    calc ∑ j ∈ range 5, ‖((A : ℂ) * Ring.choose (1 / 2 : ℂ) j * (ρ : ℂ) ^ j - q j) * t ^ j‖
        ≤ ∑ j ∈ range 5, (1 / 2) * (3 / 2 : ℝ) ^ j := by
          refine Finset.sum_le_sum fun j hj => ?_
          rw [norm_mul, norm_pow]
          exact mul_le_mul (hq j (Finset.mem_range.1 hj)) (pow_le_pow_left₀ (norm_nonneg _) ht j)
            (by positivity) (by norm_num)
      _ ≤ 16 := by simp [Finset.sum_range_succ]; norm_num
  linarith

end DirichletDivisor
