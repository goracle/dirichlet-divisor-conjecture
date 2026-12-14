import DirichletDivisor.BandFastAssembly

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem partWeight_nonneg' (T t : ℝ) (hT : 0 < T) (ht : 0 ≤ t) : 0 ≤ partWeight T t := by
  unfold partWeight
  exact mul_nonneg (thetaBand_nonneg _ (div_nonneg ht hT.le)) (Real.rpow_nonneg ht _)

theorem partWeight_le_inv_sq (T t : ℝ) (hT : 0 < T) (ht : 0 ≤ t) :
    partWeight T t ≤ 1 / t ^ 2 := by
  unfold partWeight
  rw [rpow_neg_two_eq t ht]
  have h1 := thetaBand_le_one (t / T) (div_nonneg ht hT.le)
  have h2 : 0 ≤ 1 / t ^ 2 := by positivity
  calc thetaBand (t / T) * (1 / t ^ 2) ≤ 1 * (1 / t ^ 2) :=
        mul_le_mul_of_nonneg_right h1 h2
    _ = 1 / t ^ 2 := one_mul _

/-- Tail of `Σ h⁻²`. -/
theorem inv_sq_tail (Hmax M : ℕ) (h1 : 1 ≤ Hmax) (hHM : Hmax ≤ M) :
    ∑ h ∈ Ioc Hmax M, 1 / ((h : ℝ) ^ 2) ≤ 1 / (Hmax : ℝ) := by
  have key : ∑ h ∈ Ioc Hmax M, 1 / ((h : ℝ) ^ 2) ≤ 1 / (Hmax : ℝ) - 1 / (M : ℝ) := by
    induction M, hHM using Nat.le_induction with
    | base => simp
    | succ M hM ih =>
      rw [Finset.sum_Ioc_succ_top hM]
      push_cast
      have hM1 : (1 : ℝ) ≤ M := by exact_mod_cast h1.trans hM
      have hM0 : (0 : ℝ) < M := by linarith
      have hM2 : (0 : ℝ) < (M : ℝ) + 1 := by linarith
      have hk : 1 / ((M : ℝ) + 1) ^ 2 ≤ 1 / (M : ℝ) - 1 / ((M : ℝ) + 1) := by
        rw [div_sub_div _ _ hM0.ne' hM2.ne', div_le_div_iff₀ (by positivity) (by positivity)]
        nlinarith
      linarith
  have hM : (0 : ℝ) < M := by
    have : (1 : ℝ) ≤ Hmax := by exact_mod_cast h1
    have : (Hmax : ℝ) ≤ M := by exact_mod_cast hHM
    linarith
  have : 0 ≤ 1 / (M : ℝ) := by positivity
  linarith

theorem hiF_abs_le (c : ℕ → ℝ) (C : ℝ) (hc : ∀ a, |c a| ≤ C) (N : ℝ) (Y h : ℕ) :
    |hiF c N Y h| ≤ (Y : ℝ) * C := by
  unfold hiF
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  have hC : 0 ≤ C := le_trans (abs_nonneg _) (hc 0)
  calc ∑ a ∈ Icc 1 Y, |c a * Real.cos (2 * Real.pi * (h : ℝ) * (N / (a : ℝ)))|
      ≤ ∑ a ∈ Icc 1 Y, C := by
        apply Finset.sum_le_sum
        intro a _
        rw [abs_mul]
        calc |c a| * |Real.cos _| ≤ C * 1 :=
              mul_le_mul (hc a) (Real.abs_cos_le_one _) (abs_nonneg _) hC
          _ = C := mul_one C
    _ = (Y : ℝ) * C := by simp

/-- **Overhang bound.**  The mass of the `J` bands beyond `Hmax` is at most `J · Y · C / Hmax`. -/
theorem overhang_le (H : ℝ) (hH : 0 < H) (J : ℕ) (Hmax M : ℕ) (h1 : 1 ≤ Hmax) (hHM : Hmax ≤ M)
    (N : ℝ) (Y : ℕ) (c : ℕ → ℝ) (C : ℝ) (hc : ∀ a, |c a| ≤ C) :
    |∑ j ∈ Finset.range J, ∑ h ∈ Ioc Hmax M,
        partWeight (H * 2 ^ j) (h : ℝ) * hiF c N Y h|
      ≤ (J : ℝ) * ((Y : ℝ) * C / (Hmax : ℝ)) := by
  have hC : 0 ≤ C := le_trans (abs_nonneg _) (hc 0)
  have hYC : 0 ≤ (Y : ℝ) * C := mul_nonneg (Nat.cast_nonneg _) hC
  have hterm : ∀ j ∈ Finset.range J,
      |∑ h ∈ Ioc Hmax M, partWeight (H * 2 ^ j) (h : ℝ) * hiF c N Y h|
        ≤ (Y : ℝ) * C / (Hmax : ℝ) := by
    intro j _
    have hT : 0 < H * 2 ^ j := by positivity
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc ∑ h ∈ Ioc Hmax M, |partWeight (H * 2 ^ j) (h : ℝ) * hiF c N Y h|
        ≤ ∑ h ∈ Ioc Hmax M, (Y : ℝ) * C * (1 / ((h : ℝ) ^ 2)) := by
          apply Finset.sum_le_sum
          intro h _
          rw [abs_mul, abs_of_nonneg (partWeight_nonneg' _ _ hT (Nat.cast_nonneg h))]
          calc partWeight (H * 2 ^ j) (h : ℝ) * |hiF c N Y h|
              ≤ (1 / ((h : ℝ) ^ 2)) * ((Y : ℝ) * C) :=
                mul_le_mul (partWeight_le_inv_sq _ _ hT (Nat.cast_nonneg h))
                  (hiF_abs_le c C hc N Y h) (abs_nonneg _) (by positivity)
            _ = (Y : ℝ) * C * (1 / ((h : ℝ) ^ 2)) := by ring
      _ = (Y : ℝ) * C * ∑ h ∈ Ioc Hmax M, 1 / ((h : ℝ) ^ 2) := by rw [Finset.mul_sum]
      _ ≤ (Y : ℝ) * C * (1 / (Hmax : ℝ)) :=
          mul_le_mul_of_nonneg_left (inv_sq_tail Hmax M h1 hHM) hYC
      _ = (Y : ℝ) * C / (Hmax : ℝ) := by ring
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ j ∈ Finset.range J,
        |∑ h ∈ Ioc Hmax M, partWeight (H * 2 ^ j) (h : ℝ) * hiF c N Y h|
      ≤ ∑ j ∈ Finset.range J, (Y : ℝ) * C / (Hmax : ℝ) := Finset.sum_le_sum hterm
    _ = (J : ℝ) * ((Y : ℝ) * C / (Hmax : ℝ)) := by simp

end ThreeTen
end DirichletDivisor
