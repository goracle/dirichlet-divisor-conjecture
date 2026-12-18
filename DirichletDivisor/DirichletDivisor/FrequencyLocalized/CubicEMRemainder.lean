module

public import DirichletDivisor.FrequencyLocalized.CubicDerivativeBound
public import Mathlib.NumberTheory.ZetaValues

@[expose] public section

set_option linter.style.whitespace false

/-!
# Euler–Maclaurin remainder for the cubic phase (Hiary Lemmas 5.1–5.2, WP C3, part 3)

1. An explicit bound on periodic Bernoulli functions from Mathlib's Fourier expansion
   (`hasSum_one_div_nat_pow_mul_fourier`) and `ζ(2) = π²/6`:
   `|B_k(x)| ≤ 4 k!/(2π)^k` for `k ≥ 2`, `x ∈ [0,1]`.  (Hiary quotes constant 10; ours is smaller.)
2. The Euler–Maclaurin remainder of `cubicIntegrand` is at most
   `8/(2π)^{2M} · K · (2π(|x|+3|c|K²) + (4M+j)/K)^{2M}`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset Set intervalIntegral
open scoped Nat

theorem abs_bernoulliFun_le {k : ℕ} (hk : 2 ≤ k) {x : ℝ} (hx : x ∈ Icc (0 : ℝ) 1) :
    |bernoulliFun k x| ≤ 4 * (k ! : ℝ) / (2 * Real.pi) ^ k := by
  have h := hasSum_one_div_nat_pow_mul_fourier hk hx
  have hg : HasSum (fun n : ℕ => 2 * (1 / (n : ℝ) ^ 2)) (2 * (Real.pi ^ 2 / 6)) :=
    hasSum_zeta_two.mul_left 2
  have hb := h.norm_le_of_bounded hg (fun n => by
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp [zero_pow (show k ≠ 0 by omega)]
    · have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
      have hf : ∀ m : ℤ, ‖fourier m (x : UnitAddCircle)‖ = 1 := fun m => by
        first
          | simp [AddCircle.fourier_apply]
          | (rw [AddCircle.fourier_coe_apply]
             simp [Complex.norm_exp])
          | simp
      have h1 : ‖(1 : ℂ) / (n : ℂ) ^ k‖ ≤ 1 / (n : ℝ) ^ 2 := by
        rw [norm_div, norm_one, norm_pow, Complex.norm_natCast]
        apply one_div_le_one_div_of_le (by positivity)
        exact pow_le_pow_right₀ hn1 hk
      have h2 : ‖fourier (n : ℤ) (x : UnitAddCircle) +
          (-1 : ℂ) ^ k * fourier (-(n : ℤ)) (x : UnitAddCircle)‖ ≤ 2 := by
        refine (norm_add_le _ _).trans ?_
        rw [norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul, hf, hf]
        norm_num
      calc _ = ‖(1 : ℂ) / (n : ℂ) ^ k‖ * ‖fourier (n : ℤ) (x : UnitAddCircle) +
              (-1 : ℂ) ^ k * fourier (-(n : ℤ)) (x : UnitAddCircle)‖ := norm_mul _ _
        _ ≤ (1 / (n : ℝ) ^ 2) * 2 := mul_le_mul h1 h2 (norm_nonneg _) (by positivity)
        _ = 2 * (1 / (n : ℝ) ^ 2) := by ring)
  have hnorm : ‖-(2 * Real.pi * Complex.I) ^ k / (k ! : ℂ) * (bernoulliFun k x : ℂ)‖ =
      (2 * Real.pi) ^ k / (k ! : ℝ) * |bernoulliFun k x| := by
    rw [norm_mul, norm_div, norm_neg, norm_pow, norm_mul, norm_mul, Complex.norm_I,
      Complex.norm_natCast, Complex.norm_real, Real.norm_eq_abs]
    simp [abs_of_pos Real.pi_pos]
  rw [hnorm] at hb
  have hpi := Real.pi_lt_d2
  have hpi0 := Real.pi_pos
  have hbound : (2 * Real.pi) ^ k / (k ! : ℝ) * |bernoulliFun k x| ≤ 4 := by
    refine hb.trans ?_
    nlinarith
  have hf0 : (0 : ℝ) < (k ! : ℝ) := by exact_mod_cast Nat.factorial_pos k
  have hp0 : (0 : ℝ) < (2 * Real.pi) ^ k := by positivity
  rw [le_div_iff₀ hp0]
  rw [div_mul_eq_mul_div, div_le_iff₀ hf0] at hbound
  linarith

theorem bernoulli_kernel_le {M : ℕ} (hM : 1 ≤ M) (t : ℝ) :
    |(bernoulli (2 * M) : ℝ) - bernoulliFun (2 * M) (Int.fract t)| ≤
      8 * ((2 * M)! : ℝ) / (2 * Real.pi) ^ (2 * M) := by
  have hk : 2 ≤ 2 * M := by omega
  have h0 := abs_bernoulliFun_le hk (x := 0) ⟨le_rfl, zero_le_one⟩
  rw [bernoulliFun_eval_zero] at h0
  have h1 := abs_bernoulliFun_le hk (x := Int.fract t)
    ⟨Int.fract_nonneg t, (Int.fract_lt_one t).le⟩
  have h2 := abs_add_le ((bernoulli (2 * M) : ℝ)) (-bernoulliFun (2 * M) (Int.fract t))
  rw [abs_neg, ← sub_eq_add_neg] at h2
  calc _ ≤ _ := h2
    _ ≤ 4 * ((2 * M)! : ℝ) / (2 * Real.pi) ^ (2 * M) +
        4 * ((2 * M)! : ℝ) / (2 * Real.pi) ^ (2 * M) := add_le_add h0 h1
    _ = _ := by ring

/-- **Euler–Maclaurin remainder bound for the cubic phase.** -/
theorem cubicIntegrand_em_remainder_le (K j : ℕ) (hK : 0 < K) (x c : ℝ) {M : ℕ}
    (hM : 1 ≤ M) :
    ‖∫ y in (0 : ℝ)..(K : ℝ),
        ((bernoulli (2 * M) - bernoulliFun (2 * M) (Int.fract y)) / (2 * M)! : ℝ) •
          iteratedDerivWithin (2 * M) (cubicIntegrand K j x c) (Icc (0 : ℝ) K) y‖ ≤
      8 / (2 * Real.pi) ^ (2 * M) * ((K : ℝ) *
        (2 * Real.pi * (|x| + 3 * |c| * (K : ℝ) ^ 2) + (2 * ((2 * M : ℕ) : ℝ) + j) / (K : ℝ)) ^
          (2 * M)) := by
  have hKr : (0 : ℝ) < K := by exact_mod_cast hK
  have hf := cubicIntegrand_contDiff K j x c (2 * M)
  have hU : UniqueDiffOn ℝ (Icc (0 : ℝ) K) := uniqueDiffOn_Icc hKr
  have hv : ContinuousOn
      (iteratedDerivWithin (2 * M) (cubicIntegrand K j x c) (Icc (0 : ℝ) K))
      (Icc (0 : ℝ) K) :=
    hf.contDiffOn.continuousOn_iteratedDerivWithin le_rfl hU
  have hrem := em_remainder_norm_le hKr.le hv M (bernoulli_kernel_le hM)
  have hpt : ∀ y ∈ Icc (0 : ℝ) K,
      ‖iteratedDerivWithin (2 * M) (cubicIntegrand K j x c) (Icc (0 : ℝ) K) y‖ ≤
        (2 * Real.pi * (|x| + 3 * |c| * (K : ℝ) ^ 2) + (2 * ((2 * M : ℕ) : ℝ) + j) / (K : ℝ)) ^
          (2 * M) := by
    intro y hy
    rw [iteratedDerivWithin_eq_iteratedDeriv hU hf.contDiffAt hy]
    exact cubicIntegrand_iteratedDeriv_norm_le K j hK x c (2 * M)
      (by rw [abs_of_nonneg hy.1]; exact hy.2)
  have hint : ∫ y in (0 : ℝ)..(K : ℝ),
      ‖iteratedDerivWithin (2 * M) (cubicIntegrand K j x c) (Icc (0 : ℝ) K) y‖ ≤
      (K : ℝ) * (2 * Real.pi * (|x| + 3 * |c| * (K : ℝ) ^ 2) +
        (2 * ((2 * M : ℕ) : ℝ) + j) / (K : ℝ)) ^ (2 * M) := by
    have hint1 : IntervalIntegrable
        (fun y => ‖iteratedDerivWithin (2 * M) (cubicIntegrand K j x c) (Icc (0 : ℝ) K) y‖)
        MeasureTheory.volume 0 K := by
      apply ContinuousOn.intervalIntegrable
      rw [Set.uIcc_of_le hKr.le]
      exact hv.norm
    have hle : ∫ y in (0 : ℝ)..(K : ℝ),
        ‖iteratedDerivWithin (2 * M) (cubicIntegrand K j x c) (Icc (0 : ℝ) K) y‖ ≤
        ∫ _y in (0 : ℝ)..(K : ℝ), (2 * Real.pi * (|x| + 3 * |c| * (K : ℝ) ^ 2) +
          (2 * ((2 * M : ℕ) : ℝ) + j) / (K : ℝ)) ^ (2 * M) :=
      intervalIntegral.integral_mono_on hKr.le hint1 intervalIntegrable_const hpt
    simpa using hle
  have hC : 8 * ((2 * M)! : ℝ) / (2 * Real.pi) ^ (2 * M) / ((2 * M)! : ℝ) =
      8 / (2 * Real.pi) ^ (2 * M) := by
    have : ((2 * M)! : ℝ) ≠ 0 := by exact_mod_cast (Nat.factorial_pos _).ne'
    field_simp
  rw [hC] at hrem
  exact hrem.trans (mul_le_mul_of_nonneg_left hint (by positivity))

end ThreeTen
end DirichletDivisor
