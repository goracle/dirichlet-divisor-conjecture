module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleChoice

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit size of the Gaussian-moment sum (Hiary Lemma 5.5; WP C7)

`‖saddleMomentCoeff i c m‖ = (2 pi |c|)^m / m!`, so the moment sum in the
tail condition is at most `n · max(1, 2 pi |c|)^n · (i + 3n + 1)!`, whose
logarithm is polynomial in `n`.  This replaces the opaque sum in `hC` of
`saddleTotalErr_le_choice` by a closed expression.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem saddleMomentCoeff_norm (i : ℕ) (c : ℝ) (m : ℕ) :
    ‖saddleMomentCoeff i c m‖ = (2 * Real.pi * |c|) ^ m / (m.factorial : ℝ) := by
  unfold saddleMomentCoeff
  simp only [norm_div, norm_mul, norm_pow, uRot_norm, Complex.norm_real, Complex.norm_I,
    Real.norm_eq_abs, abs_of_pos Real.pi_pos, Complex.norm_natCast, one_pow, one_mul,
    mul_one]
  try norm_num
  try ring

theorem saddle_moment_sum_le (i : ℕ) (c : ℝ) (n : ℕ) :
    ∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * (((i + 3 * m + 1).factorial : ℕ) : ℝ) ≤
      (n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ) := by
  have hx : 0 ≤ 2 * Real.pi * |c| := by have := Real.pi_pos; positivity
  have hM1 : (1 : ℝ) ≤ max 1 (2 * Real.pi * |c|) := le_max_left _ _
  have hM0 : (0 : ℝ) ≤ max 1 (2 * Real.pi * |c|) := by linarith
  calc ∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * (((i + 3 * m + 1).factorial : ℕ) : ℝ)
      ≤ ∑ m ∈ Finset.range n,
          (max 1 (2 * Real.pi * |c|)) ^ n * (((i + 3 * n + 1).factorial : ℕ) : ℝ) := by
        refine Finset.sum_le_sum (fun m hm => ?_)
        have hmn : m < n := Finset.mem_range.1 hm
        rw [saddleMomentCoeff_norm]
        have hf : (1 : ℝ) ≤ (m.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos m
        have h1 : (2 * Real.pi * |c|) ^ m / (m.factorial : ℝ) ≤
            (max 1 (2 * Real.pi * |c|)) ^ n :=
          calc (2 * Real.pi * |c|) ^ m / (m.factorial : ℝ)
              ≤ (2 * Real.pi * |c|) ^ m := div_le_self (pow_nonneg hx m) hf
            _ ≤ (max 1 (2 * Real.pi * |c|)) ^ m :=
                pow_le_pow_left₀ hx (le_max_right _ _) m
            _ ≤ (max 1 (2 * Real.pi * |c|)) ^ n := pow_le_pow_right₀ hM1 hmn.le
        have h2 : (((i + 3 * m + 1).factorial : ℕ) : ℝ) ≤
            (((i + 3 * n + 1).factorial : ℕ) : ℝ) := by
          exact_mod_cast Nat.factorial_le (by omega)
        exact mul_le_mul h1 h2 (by positivity) (pow_nonneg hM0 n)
    _ = (n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
          (((i + 3 * n + 1).factorial : ℕ) : ℝ) := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        ring

/-- The moment-sum condition `hC` follows from the closed-form bound. -/
theorem saddle_hC_of_closed (i : ℕ) (c : ℝ) (n : ℕ) (hn : 1 ≤ n) (ε L : ℝ) (hε : 0 < ε)
    (h : Real.log (((n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ)) / (ε / 6)) ≤ 2 * L) :
    Real.log ((∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * (((i + 3 * m + 1).factorial : ℕ) : ℝ)) / (ε / 6)) ≤
      2 * L := by
  have hε6 : 0 < ε / 6 := by positivity
  have h0 : ‖saddleMomentCoeff i c 0‖ * (((i + 3 * 0 + 1).factorial : ℕ) : ℝ) ≤
      ∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * (((i + 3 * m + 1).factorial : ℕ) : ℝ) :=
    Finset.single_le_sum (f := fun m =>
      ‖saddleMomentCoeff i c m‖ * (((i + 3 * m + 1).factorial : ℕ) : ℝ))
      (fun m _ => by positivity) (Finset.mem_range.2 (by omega))
  have hpos0 : 0 < ‖saddleMomentCoeff i c 0‖ * (((i + 3 * 0 + 1).factorial : ℕ) : ℝ) := by
    rw [saddleMomentCoeff_norm]
    simp only [pow_zero, Nat.factorial_zero, Nat.cast_one, div_one, one_mul, mul_zero,
      add_zero]
    positivity
  have hS : 0 < ∑ m ∈ Finset.range n,
        ‖saddleMomentCoeff i c m‖ * (((i + 3 * m + 1).factorial : ℕ) : ℝ) :=
    lt_of_lt_of_le hpos0 h0
  have hle := saddle_moment_sum_le i c n
  refine le_trans (Real.log_le_log (div_pos hS hε6)
    (div_le_div_of_nonneg_right hle hε6.le)) h

end ThreeTen
end DirichletDivisor
