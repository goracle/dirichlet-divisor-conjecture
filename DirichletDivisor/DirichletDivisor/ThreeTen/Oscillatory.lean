module

public import Mathlib

set_option linter.style.whitespace false

@[expose] public section

/-!
# Oscillatory integrals: the exact integration-by-parts step and its bound

Building block for the non-stationary parts of the B-process
(`notes/3-10_stationary_phase_plan.md`, Lemma A).  With `e(F) = exp(2πi F)`:

* `osc_ibp`       : for `q` and `F` differentiable on `[a, b]` (no sign condition),
  `∫_a^b q · 2πi F' · e(F) = q(b) e(F(b)) - q(a) e(F(a)) - ∫_a^b q' e(F)`;
* `osc_ibp_bound` : `‖∫_a^b q · 2πi F' · e(F)‖ ≤ ‖q a‖ + ‖q b‖ + ∫_a^b ‖q'‖`.

Applied with `q = g / (2πi F')` where `F' ≠ 0`, this is the first-derivative test with
explicit boundary terms; iterating it gives the order-`J` non-stationary expansion.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex intervalIntegral MeasureTheory

/-- `e(F(x)) = exp(2πi F(x))`. -/
noncomputable def eF (F : ℝ → ℝ) (x : ℝ) : ℂ := Complex.exp (2 * Real.pi * I * (F x))

theorem norm_eF (F : ℝ → ℝ) (x : ℝ) : ‖eF F x‖ = 1 := by
  unfold eF
  have e : 2 * (Real.pi : ℂ) * I * (F x : ℂ) = ((2 * Real.pi * F x : ℝ) : ℂ) * I := by
    push_cast
    ring
  rw [e]
  exact Complex.norm_exp_ofReal_mul_I _

theorem hasDerivAt_eF (F : ℝ → ℝ) (F1 : ℝ) (x : ℝ) (hF : HasDerivAt F F1 x) :
    HasDerivAt (eF F) (eF F x * (2 * Real.pi * I * (F1 : ℂ))) x := by
  unfold eF
  exact (hF.ofReal_comp.const_mul (2 * (Real.pi : ℂ) * I)).cexp

theorem continuousOn_eF (F : ℝ → ℝ) (s : Set ℝ) (hF : ContinuousOn F s) :
    ContinuousOn (eF F) s := by
  unfold eF
  exact (continuousOn_const.mul (Complex.continuous_ofReal.comp_continuousOn hF)).cexp

/-- **Exact oscillatory integration by parts.** -/
theorem osc_ibp (F F1 : ℝ → ℝ) (q q' : ℝ → ℂ) (a b : ℝ) (hab : a ≤ b)
    (hF : ∀ x ∈ Set.Icc a b, HasDerivAt F (F1 x) x) (hF1 : ContinuousOn F1 (Set.Icc a b))
    (hq : ∀ x ∈ Set.Icc a b, HasDerivAt q (q' x) x) (hq' : ContinuousOn q' (Set.Icc a b)) :
    ∫ x in a..b, q x * (2 * Real.pi * I * (F1 x : ℂ)) * eF F x
      = q b * eF F b - q a * eF F a - ∫ x in a..b, q' x * eF F x := by
  have huIcc : Set.uIcc a b = Set.Icc a b := Set.uIcc_of_le hab
  have hFc : ContinuousOn F (Set.Icc a b) :=
    fun x hx => (hF x hx).continuousAt.continuousWithinAt
  have hu : ∀ x ∈ Set.uIcc a b, HasDerivAt q (q' x) x := by
    intro x hx
    rw [huIcc] at hx
    exact hq x hx
  have hv : ∀ x ∈ Set.uIcc a b,
      HasDerivAt (eF F) (eF F x * (2 * Real.pi * I * (F1 x : ℂ))) x := by
    intro x hx
    rw [huIcc] at hx
    exact hasDerivAt_eF F (F1 x) x (hF x hx)
  have hu' : IntervalIntegrable q' volume a b := by
    apply ContinuousOn.intervalIntegrable
    rw [huIcc]
    exact hq'
  have hv' : IntervalIntegrable (fun x => eF F x * (2 * Real.pi * I * (F1 x : ℂ))) volume a b := by
    apply ContinuousOn.intervalIntegrable
    rw [huIcc]
    exact (continuousOn_eF F _ hFc).mul
      (continuousOn_const.mul (Complex.continuous_ofReal.comp_continuousOn hF1))
  have h := integral_mul_deriv_eq_deriv_mul hu hv hu' hv'
  have hfun : (fun x => q x * (2 * Real.pi * I * (F1 x : ℂ)) * eF F x)
      = fun x => q x * (eF F x * (2 * Real.pi * I * (F1 x : ℂ))) := by
    funext x
    ring
  rw [hfun, h]

/-- **First-derivative test with explicit boundary terms.** -/
theorem osc_ibp_bound (F F1 : ℝ → ℝ) (q q' : ℝ → ℂ) (a b : ℝ) (hab : a ≤ b)
    (hF : ∀ x ∈ Set.Icc a b, HasDerivAt F (F1 x) x) (hF1 : ContinuousOn F1 (Set.Icc a b))
    (hq : ∀ x ∈ Set.Icc a b, HasDerivAt q (q' x) x) (hq' : ContinuousOn q' (Set.Icc a b)) :
    ‖∫ x in a..b, q x * (2 * Real.pi * I * (F1 x : ℂ)) * eF F x‖
      ≤ ‖q a‖ + ‖q b‖ + ∫ x in a..b, ‖q' x‖ := by
  rw [osc_ibp F F1 q q' a b hab hF hF1 hq hq']
  have h1 : ‖q b * eF F b‖ = ‖q b‖ := by rw [norm_mul, norm_eF, mul_one]
  have h2 : ‖q a * eF F a‖ = ‖q a‖ := by rw [norm_mul, norm_eF, mul_one]
  have h3 : ‖∫ x in a..b, q' x * eF F x‖ ≤ ∫ x in a..b, ‖q' x‖ := by
    calc ‖∫ x in a..b, q' x * eF F x‖ ≤ ∫ x in a..b, ‖q' x * eF F x‖ :=
          norm_integral_le_integral_norm hab
      _ = ∫ x in a..b, ‖q' x‖ := by
          congr 1
          funext x
          rw [norm_mul, norm_eF, mul_one]
  calc ‖q b * eF F b - q a * eF F a - ∫ x in a..b, q' x * eF F x‖
      ≤ ‖q b * eF F b - q a * eF F a‖ + ‖∫ x in a..b, q' x * eF F x‖ := norm_sub_le _ _
    _ ≤ (‖q b * eF F b‖ + ‖q a * eF F a‖) + ‖∫ x in a..b, q' x * eF F x‖ := by
        gcongr
        exact norm_sub_le _ _
    _ ≤ ‖q a‖ + ‖q b‖ + ∫ x in a..b, ‖q' x‖ := by
        rw [h1, h2]
        linarith

end ThreeTen
end DirichletDivisor
