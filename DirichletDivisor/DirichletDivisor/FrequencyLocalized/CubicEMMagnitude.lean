module

public import DirichletDivisor.FrequencyLocalized.CubicEMClosed
public import DirichletDivisor.FrequencyLocalized.ApproxProduct

@[expose] public section

set_option linter.style.whitespace false

/-!
# Magnitude of the Euler–Maclaurin main term

`decoupled_integrand_approx` needs `‖cubicEMMain K j M x c‖ ≤ BM`, because in a product each
factor's accuracy is scaled by the other factor's magnitude.  This file supplies the bound.

Every part is already available:

* the integrand has modulus at most one on `[0, K]`, since `|(y/K)^j| ≤ 1` there, so the integral
  contributes at most `K`;
* the two endpoint values contribute `½` each;
* the Bernoulli terms are bounded by `cubicIntegrand_iteratedDeriv_norm_le`, which gives
  `‖f^(m)(y)‖ ≤ (2π(|x| + 3|c|K²) + (2m+j)/K)^m` for `|y| ≤ K`, applied at `m = 2s-1` and at both
  endpoints.

So `BM = K + 1 + ∑_{s<M} ‖B_{2s}/(2s)!‖ · 2(2π(|x| + 3|c|K²) + (2(2s-1)+j)/K)^{2s-1}`.  Under the
paper's regime — `|c|K² ≤ 1/48`, `|x| ≤ 3/4`, `4M + j ≤ K/4` — the bracket is `O(1)` and the sum is
dominated by the Bernoulli decay, so `BM = O(K)`; that estimate is for the ledger, not proved here.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset Set intervalIntegral
open scoped Nat

/-- The cubic integrand has modulus at most one on `[0, K]`. -/
theorem cubicIntegrand_norm_le_one (K j : ℕ) (x c : ℝ) (hK : 0 < K) {y : ℝ}
    (hy0 : 0 ≤ y) (hyK : y ≤ (K : ℝ)) : ‖cubicIntegrand K j x c y‖ ≤ 1 := by
  have hKR : (0:ℝ) < (K : ℝ) := by exact_mod_cast hK
  have hdiv0 : (0:ℝ) ≤ y / (K : ℝ) := div_nonneg hy0 hKR.le
  have hdiv1 : y / (K : ℝ) ≤ 1 := by
    rw [div_le_one hKR]
    exact hyK
  unfold cubicIntegrand
  rw [norm_mul, unitPhase_norm, mul_one, norm_pow, Complex.norm_real, Real.norm_eq_abs,
    abs_of_nonneg hdiv0]
  first
  | exact pow_le_one₀ hdiv0 hdiv1
  | exact pow_le_one _ hdiv0 hdiv1

/-- The explicit magnitude budget for the Euler–Maclaurin main term. -/
noncomputable def cubicEMMainBound (K j M : ℕ) (x c : ℝ) : ℝ :=
  (K : ℝ) + 1 +
    ∑ s ∈ Finset.Ico 1 M, ‖(((bernoulli (2 * s) / (2 * s)! : ℝ)) : ℂ)‖ *
      (2 * (2 * Real.pi * (|x| + 3 * |c| * (K : ℝ) ^ 2) +
        (2 * ((2 * s - 1 : ℕ) : ℝ) + (j : ℝ)) / (K : ℝ)) ^ (2 * s - 1))

/-- **Magnitude of the Euler–Maclaurin main term.** -/
theorem cubicEMMain_norm_le (K j M : ℕ) (x c : ℝ) (hK : 0 < K) :
    ‖cubicEMMain K j M x c‖ ≤ cubicEMMainBound K j M x c := by
  have hKR : (0:ℝ) < (K : ℝ) := by exact_mod_cast hK
  have hmemK : (K : ℝ) ∈ Icc (0 : ℝ) (K : ℝ) := ⟨hKR.le, le_rfl⟩
  have hmem0 : (0 : ℝ) ∈ Icc (0 : ℝ) (K : ℝ) := ⟨le_rfl, hKR.le⟩
  -- the integral
  have hintb : ∀ y ∈ Set.uIoc (0:ℝ) (K : ℝ), ‖cubicIntegrand K j x c y‖ ≤ 1 := by
    intro y hy
    rw [Set.uIoc_of_le hKR.le] at hy
    exact cubicIntegrand_norm_le_one K j x c hK (le_of_lt hy.1) hy.2
  have hint : ‖∫ y in (0:ℝ)..(K : ℝ), cubicIntegrand K j x c y‖ ≤ (K : ℝ) := by
    have h := intervalIntegral.norm_integral_le_of_norm_le_const hintb
    rwa [abs_of_nonneg (by linarith : (0:ℝ) ≤ (K : ℝ) - 0), sub_zero, one_mul] at h
  -- the endpoints
  have h0 : ‖(2 : ℝ)⁻¹ • cubicIntegrand K j x c 0‖ ≤ 1 / 2 := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (by norm_num : (0:ℝ) ≤ (2:ℝ)⁻¹)]
    have := cubicIntegrand_norm_le_one K j x c hK (le_refl (0:ℝ)) hKR.le
    linarith
  have hKpt : ‖(2 : ℝ)⁻¹ • cubicIntegrand K j x c (K : ℝ)‖ ≤ 1 / 2 := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (by norm_num : (0:ℝ) ≤ (2:ℝ)⁻¹)]
    have := cubicIntegrand_norm_le_one K j x c hK hKR.le (le_refl ((K : ℝ)))
    linarith
  -- the Bernoulli terms
  have hderiv : ∀ (m : ℕ) {y : ℝ}, y ∈ Icc (0 : ℝ) (K : ℝ) →
      ‖iteratedDerivWithin m (cubicIntegrand K j x c) (Icc (0 : ℝ) (K : ℝ)) y‖ ≤
        (2 * Real.pi * (|x| + 3 * |c| * (K : ℝ) ^ 2) + (2 * m + j) / (K : ℝ)) ^ m := by
    intro m y hy
    have habs : |y| ≤ (K : ℝ) := by
      rw [abs_of_nonneg hy.1]
      exact hy.2
    have heq := cubicIntegrand_iteratedDerivWithin_eq K j hK x c m hy
    have hbound := cubicIntegrand_iteratedDeriv_norm_le K j hK x c m habs
    have hwithin : iteratedDerivWithin m (cubicIntegrand K j x c) (Icc (0 : ℝ) (K : ℝ)) y =
        iteratedDeriv m (cubicIntegrand K j x c) y := by
      have hU : UniqueDiffOn ℝ (Icc (0 : ℝ) (K : ℝ)) := uniqueDiffOn_Icc hKR
      exact iteratedDerivWithin_eq_iteratedDeriv hU
        (cubicIntegrand_contDiff K j x c m).contDiffAt hy
    rw [hwithin]
    exact hbound
  have hsum : ‖∑ s ∈ Finset.Ico 1 M, ((bernoulli (2 * s) / (2 * s)! : ℝ)) •
        (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
            (Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
          iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
            (Icc (0 : ℝ) (K : ℝ)) 0)‖ ≤
      ∑ s ∈ Finset.Ico 1 M, ‖(((bernoulli (2 * s) / (2 * s)! : ℝ)) : ℂ)‖ *
        (2 * (2 * Real.pi * (|x| + 3 * |c| * (K : ℝ) ^ 2) +
          (2 * ((2 * s - 1 : ℕ) : ℝ) + (j : ℝ)) / (K : ℝ)) ^ (2 * s - 1)) := by
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum ?_)
    intro s _
    rw [norm_smul, Real.norm_eq_abs]
    have hcoef : |((bernoulli (2 * s) / (2 * s)! : ℝ))| =
        ‖(((bernoulli (2 * s) / (2 * s)! : ℝ)) : ℂ)‖ := by
      rw [Complex.norm_real, Real.norm_eq_abs]
    rw [hcoef]
    refine mul_le_mul_of_nonneg_left ?_ (norm_nonneg _)
    refine (norm_sub_le _ _).trans ?_
    have hK' := hderiv (2 * s - 1) hmemK
    have h0' := hderiv (2 * s - 1) hmem0
    linarith
  unfold cubicEMMain cubicEMMainBound
  refine le_trans (norm_add_le _ _) ?_
  refine le_trans (add_le_add (le_trans (norm_add_le _ _)
    (add_le_add (le_trans (norm_add_le _ _) (add_le_add hint h0)) hKpt)) hsum) ?_
  linarith

end ThreeTen
end DirichletDivisor
