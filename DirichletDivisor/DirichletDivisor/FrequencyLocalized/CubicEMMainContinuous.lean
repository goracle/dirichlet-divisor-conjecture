module

public import DirichletDivisor.FrequencyLocalized.CubicXSplit
public import DirichletDivisor.FrequencyLocalized.CubicEMRemainder

@[expose] public section

set_option linter.style.whitespace false

/-!
# Continuity of `cubicEMMain` in `x` (discharges `hEMint`, WP C5)

`cubicIntegrand K j x c y` is jointly smooth in `(x, y)`, so every `y`-derivative is jointly
continuous; the Euler–Maclaurin main part is therefore continuous in `x`, and
`F · cubicEMMain` is interval integrable.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset Set intervalIntegral
open scoped Nat

/-- Joint smoothness of the cubic integrand in `(x, y)`. -/
theorem cubicIntegrand_joint_contDiff (K j : ℕ) (c : ℝ) (m : ℕ) :
    ContDiff ℝ m (fun p : ℝ × ℝ => cubicIntegrand K j p.1 c p.2) := by
  unfold cubicIntegrand unitPhase
  have hr : ContDiff ℝ m (fun p : ℝ × ℝ => (((p.2 / (K : ℝ) : ℝ)) : ℂ)) :=
    Complex.ofRealCLM.contDiff.comp (contDiff_snd.div_const _)
  have hq : ContDiff ℝ m (fun p : ℝ × ℝ => c * p.2 ^ 3 + p.1 * p.2) :=
    (contDiff_const.mul (contDiff_snd.pow 3)).add (contDiff_fst.mul contDiff_snd)
  have hp : ContDiff ℝ m
      (fun p : ℝ × ℝ => 2 * (Real.pi : ℂ) * Complex.I * ((c * p.2 ^ 3 + p.1 * p.2 : ℝ) : ℂ)) :=
    contDiff_const.mul (Complex.ofRealCLM.contDiff.comp hq)
  exact (hr.pow j).mul (Complex.contDiff_exp.comp hp)

/-- The `y`-derivative of a jointly smooth function is jointly smooth. -/
theorem deriv_second_contDiff (Φ : ℝ × ℝ → ℂ) (hΦ : ∀ m : ℕ, ContDiff ℝ m Φ) (m : ℕ) :
    ContDiff ℝ m (fun p : ℝ × ℝ => deriv (fun y => Φ (p.1, y)) p.2) := by
  have hdiff : Differentiable ℝ Φ := (hΦ 1).differentiable (by norm_num)
  have e : (fun p : ℝ × ℝ => deriv (fun y => Φ (p.1, y)) p.2) =
      fun p : ℝ × ℝ => fderiv ℝ Φ p (0, 1) := by
    funext p
    have hpair : HasDerivAt (fun y : ℝ => ((p.1, y) : ℝ × ℝ)) ((0, 1) : ℝ × ℝ) p.2 :=
      (hasDerivAt_const p.2 p.1).prodMk (hasDerivAt_id p.2)
    have h := (hdiff (p.1, p.2)).hasFDerivAt.comp_hasDerivAt p.2 hpair
    exact h.deriv
  rw [e]
  have h1 : ContDiff ℝ m (fderiv ℝ Φ) := by
    first
      | exact (hΦ (m + 1)).fderiv_right (by norm_cast)
      | exact (hΦ (m + 1)).fderiv_right le_rfl
  exact h1.clm_apply contDiff_const

/-- Every `y`-derivative of the cubic integrand is a jointly smooth function of `(x, y)`. -/
theorem cubicIntegrand_iteratedDeriv_joint (K j : ℕ) (c : ℝ) (n : ℕ) :
    ∃ Φ : ℝ × ℝ → ℂ, (∀ m : ℕ, ContDiff ℝ m Φ) ∧
      ∀ x y : ℝ, iteratedDeriv n (cubicIntegrand K j x c) y = Φ (x, y) := by
  induction n with
  | zero =>
      refine ⟨fun p => cubicIntegrand K j p.1 c p.2,
        fun m => cubicIntegrand_joint_contDiff K j c m, ?_⟩
      intro x y
      simp
  | succ n ih =>
      obtain ⟨Φ, hΦ, hE⟩ := ih
      refine ⟨fun p => deriv (fun y => Φ (p.1, y)) p.2,
        fun m => deriv_second_contDiff Φ hΦ m, ?_⟩
      intro x y
      rw [iteratedDeriv_succ]
      have : iteratedDeriv n (cubicIntegrand K j x c) = fun y => Φ (x, y) := by
        funext y'
        exact hE x y'
      rw [this]

/-- For fixed `y`, the `n`-th `y`-derivative of the integrand is continuous in `x`. -/
theorem cubicIntegrand_iteratedDeriv_continuous_x (K j : ℕ) (c : ℝ) (n : ℕ) (y : ℝ) :
    Continuous fun x : ℝ => iteratedDeriv n (cubicIntegrand K j x c) y := by
  obtain ⟨Φ, hΦ, hE⟩ := cubicIntegrand_iteratedDeriv_joint K j c n
  have : (fun x : ℝ => iteratedDeriv n (cubicIntegrand K j x c) y) = fun x => Φ (x, y) := by
    funext x
    exact hE x y
  rw [this]
  exact (hΦ 0).continuous.comp (continuous_id.prodMk continuous_const)

/-- At the endpoints of `[0, K]`, the within-derivative is the ordinary derivative. -/
theorem cubicIntegrand_iteratedDerivWithin_endpoint_continuous (K j : ℕ) (hK : 0 < K) (c : ℝ)
    (n : ℕ) {y : ℝ} (hy : y ∈ Icc (0 : ℝ) K) :
    Continuous fun x : ℝ =>
      iteratedDerivWithin n (cubicIntegrand K j x c) (Icc (0 : ℝ) K) y := by
  have hU : UniqueDiffOn ℝ (Icc (0 : ℝ) K) :=
    uniqueDiffOn_Icc (by exact_mod_cast hK)
  have : (fun x : ℝ => iteratedDerivWithin n (cubicIntegrand K j x c) (Icc (0 : ℝ) K) y) =
      fun x : ℝ => iteratedDeriv n (cubicIntegrand K j x c) y := by
    funext x
    exact iteratedDerivWithin_eq_iteratedDeriv hU
      (cubicIntegrand_contDiff K j x c n).contDiffAt hy
  rw [this]
  exact cubicIntegrand_iteratedDeriv_continuous_x K j c n y

/-- **`cubicEMMain` is continuous in `x`.** -/
theorem cubicEMMain_continuous (K j M : ℕ) (hK : 0 < K) (c : ℝ) :
    Continuous fun x : ℝ => cubicEMMain K j M x c := by
  have hH : Continuous fun p : ℝ × ℝ => cubicIntegrand K j p.1 c p.2 :=
    (cubicIntegrand_joint_contDiff K j c 0).continuous
  have hpt : ∀ y : ℝ, Continuous fun x : ℝ => cubicIntegrand K j x c y := fun y =>
    hH.comp (continuous_id.prodMk continuous_const)
  have hint : Continuous fun x : ℝ => ∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y := by
    first
      | exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous'
          (f := fun x y => cubicIntegrand K j x c y) hH 0 (K : ℝ)
      | exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous
          (f := fun x y => cubicIntegrand K j x c y) (a₀ := 0) hH continuous_const
  have hends0 : Continuous fun x : ℝ => (2 : ℝ)⁻¹ • cubicIntegrand K j x c 0 :=
    by
    first
      | fun_prop
      | exact (continuous_const_smul ((2 : ℝ)⁻¹)).comp (hpt 0)
  have hendsK : Continuous fun x : ℝ => (2 : ℝ)⁻¹ • cubicIntegrand K j x c (K : ℝ) :=
    by
    first
      | fun_prop
      | exact (continuous_const_smul ((2 : ℝ)⁻¹)).comp (hpt K)
  have hsum : Continuous fun x : ℝ => ∑ s ∈ Ico 1 M, (bernoulli (2 * s) / (2 * s)! : ℝ) •
      (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Icc (0 : ℝ) K) (K : ℝ) -
        iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Icc (0 : ℝ) K) 0) := by
    refine continuous_finite_sum_aux _ _ fun s _ => ?_
    refine (continuous_const_smul ((bernoulli (2 * s) / (2 * s)! : ℝ))).comp ?_
    exact (cubicIntegrand_iteratedDerivWithin_endpoint_continuous K j hK c _
        ⟨(Nat.cast_nonneg K), le_rfl⟩).sub
      (cubicIntegrand_iteratedDerivWithin_endpoint_continuous K j hK c _
        ⟨le_rfl, (Nat.cast_nonneg K)⟩)
  unfold cubicEMMain
  exact ((hint.add hends0).add hendsK).add hsum

/-- **`hEMint` discharged:** `F · cubicEMMain` is interval integrable in `x`. -/
theorem cubic_EMMain_intervalIntegrable (K j M : ℕ) (hK : 0 < K) (a b c u v : ℝ) :
    IntervalIntegrable
      (fun x : ℝ => quadSumF (K + 1) a b x * cubicEMMain K j M x c) MeasureTheory.volume u v :=
  ((quadSumF_continuous (K + 1) a b).mul (cubicEMMain_continuous K j M hK c)).intervalIntegrable _ _

/-- The integrated Euler–Maclaurin step with no integrability hypothesis. -/
theorem cubic_integral_EM_split' (K j : ℕ) (hK : 4 ≤ K) (a b c : ℝ)
    (hc : |c| * (K : ℝ) ^ 2 ≤ 1 / 48) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    {M : ℕ} (hM1 : 1 ≤ M) (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ))
    (hΛ : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4) {u v : ℝ} (hu : |u| ≤ 3 / 4) (hv : |v| ≤ 3 / 4) :
    ‖((K : ℂ) ^ j)⁻¹ * (∫ x in u..v, quadSumF (K + 1) a b x * cubicSumW (K + 1) j x 0 c) -
        ∫ x in u..v, quadSumF (K + 1) a b x * cubicEMMain K j M x c‖ ≤
      ((K : ℝ) + 1) * ε * |v - u| :=
  cubic_integral_EM_split K j hK a b c hc hε0 hε1 hM1 hM hΛ hu hv
    (cubic_EMMain_intervalIntegrable K j M (by omega) a b c u v)

end ThreeTen
end DirichletDivisor
