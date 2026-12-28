module

public import DirichletDivisor.FrequencyLocalized.MordellKernelParams

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- At `K = 11 Jr`, `Jr ≥ 1`, `u ≥ -1/2`: `RerrBd ≤ 32 · 2^{-Jr}`. -/
theorem RerrBd_le_schedule (σ u : ℝ) (hσ0 : 0 ≤ σ) (hσ1 : σ ≤ 1) (Jr : ℕ) (hJ : 1 ≤ Jr)
    (hu : -(1 / 2 : ℝ) ≤ u) :
    RerrBd σ u (11 * Jr) Jr ≤ 32 * (1 / 2 : ℝ) ^ Jr := by
  have hJR : (1 : ℝ) ≤ Jr := by exact_mod_cast hJ
  have hK : ((11 * Jr : ℕ) : ℝ) = 11 * (Jr : ℝ) := by push_cast; ring
  have hpos : 0 ≤ u + ((11 * Jr : ℕ) : ℝ) := by rw [hK]; linarith
  have hre := rate_re_ge u ((11 * Jr : ℕ) : ℝ) hpos
  have hpi := Real.pi_gt_d2
  apply RerrBd_le σ u hσ0 hσ1 (11 * Jr) Jr
  · rw [hK] at hre ⊢
    nlinarith [mul_le_mul_of_nonneg_right hpi.le (by linarith : 0 ≤ u + 11 * (Jr:ℝ))]
  · rw [hK] at hre ⊢
    nlinarith [mul_le_mul_of_nonneg_right hpi.le (by linarith : 0 ≤ u + 11 * (Jr:ℝ))]

end ThreeTen
end DirichletDivisor
