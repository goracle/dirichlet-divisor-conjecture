module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Bridge

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1, boundary stop `N_m < Λ`

At the stop `main m = ∫_{-1/4}^{1/4} G_m(x) Q(n, j; x, c_m) dx` with `n = 2^(R-m)·s` terms, and `Q`
is a sum, so exactly
`main m = ∑_{k<n} k^j e(c_m k³) · ∫_{-1/4}^{1/4} G_m(x) e(k x) dx`.
Each integral is a boundary integral (`boundary_near_accuracy`); an `η`-accurate value for each gives
`main m` to within `n^{j+1} η`.
-/

open intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_main_expand (G₀ : ℝ → ℂ) (hG : Continuous G₀) (R s j : ℕ) (c : ℝ) (i : ℕ) :
    phase1Main G₀ R s j c i =
      ∑ k ∈ Finset.range (2 ^ (R - i) * s), ((k : ℕ) : ℂ) ^ j * unitPhase (8 ^ i * c * (k : ℝ) ^ 3) *
        ∫ x in (-1 / 4 : ℝ)..(1 / 4), phase1G G₀ i x * unitPhase ((k : ℝ) * x) := by
  have hc := phase1G_continuous G₀ hG i
  unfold phase1Main cubicS cubicQ
  have h : ∀ x : ℝ, phase1G G₀ i x * ∑ k ∈ Finset.range (2 ^ (R - i) * s),
        ((k : ℕ) : ℂ) ^ j * unitPhase (x * (k : ℝ) + 8 ^ i * c * (k : ℝ) ^ 3) =
      ∑ k ∈ Finset.range (2 ^ (R - i) * s), (((k : ℕ) : ℂ) ^ j * unitPhase (8 ^ i * c * (k : ℝ) ^ 3)) *
        (phase1G G₀ i x * unitPhase ((k : ℝ) * x)) := by
    intro x
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [unitPhase_add, mul_comm x]
    ring
  simp_rw [h]
  rw [intervalIntegral.integral_finsetSum]
  · refine Finset.sum_congr rfl fun k _ => ?_
    rw [intervalIntegral.integral_const_mul]
  · intro k _
    exact (continuous_const.mul (hc.mul
      (unitPhase_continuous.comp (continuous_const.mul continuous_id)))).intervalIntegrable _ _

theorem phase1_main_boundary_error (G₀ : ℝ → ℂ) (hG : Continuous G₀) (R s j : ℕ) (c : ℝ) (i : ℕ)
    (η : ℝ) (V : ℕ → ℂ)
    (hV : ∀ k < 2 ^ (R - i) * s,
      ‖V k - ∫ x in (-1 / 4 : ℝ)..(1 / 4), phase1G G₀ i x * unitPhase ((k : ℝ) * x)‖ ≤ η) :
    ‖phase1Main G₀ R s j c i -
        ∑ k ∈ Finset.range (2 ^ (R - i) * s),
          ((k : ℕ) : ℂ) ^ j * unitPhase (8 ^ i * c * (k : ℝ) ^ 3) * V k‖ ≤
      ((2 ^ (R - i) * s : ℕ) : ℝ) ^ (j + 1) * η := by
  rw [phase1_main_expand G₀ hG R s j c i, ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  have hb : ∀ k ∈ Finset.range (2 ^ (R - i) * s),
      ‖((k : ℕ) : ℂ) ^ j * unitPhase (8 ^ i * c * (k : ℝ) ^ 3) *
          (∫ x in (-1 / 4 : ℝ)..(1 / 4), phase1G G₀ i x * unitPhase ((k : ℝ) * x)) -
        ((k : ℕ) : ℂ) ^ j * unitPhase (8 ^ i * c * (k : ℝ) ^ 3) * V k‖ ≤
        ((2 ^ (R - i) * s : ℕ) : ℝ) ^ j * η := by
    intro k hk
    have hk' := Finset.mem_range.mp hk
    rw [← mul_sub, norm_mul, norm_mul, unitPhase_norm, mul_one, norm_pow, Complex.norm_natCast,
      norm_sub_rev]
    have hkn : (k : ℝ) ≤ ((2 ^ (R - i) * s : ℕ) : ℝ) := by exact_mod_cast hk'.le
    exact mul_le_mul (pow_le_pow_left₀ (Nat.cast_nonneg _) hkn j) (hV k hk') (norm_nonneg _)
      (by positivity)
  calc _ ≤ ∑ k ∈ Finset.range (2 ^ (R - i) * s), ((2 ^ (R - i) * s : ℕ) : ℝ) ^ j * η :=
        Finset.sum_le_sum hb
    _ = _ := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]; ring

end ThreeTen
end DirichletDivisor
