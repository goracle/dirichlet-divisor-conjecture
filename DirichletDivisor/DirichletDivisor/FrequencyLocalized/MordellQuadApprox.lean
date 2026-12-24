module

public import DirichletDivisor.FrequencyLocalized.MordellTaylorBound
public import DirichletDivisor.FrequencyLocalized.QuadOuterPolyWeight

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Mordell boundary kernel `M₀(u₀ + αx)` as a polynomial in `x` on `[0, w]`

Centering the Taylor expansion at `u₀` (the value at `x = 0`), the shift `u = u₀ + αx` gives the
polynomial `∑_{k<n} M_k(u₀) (αx)^k / k!` with explicit remainder `C_n (αw)^n / n!`, where
`C_n = ∫ mordellDom n`.  Integrating against `quadPhase` on `[0, w]` gives a `quadPolyInner` value
with error `≤ C_n (αw)^n/n! · w`, which is the `x`-side input for the Lemma 5.5 machinery.
-/

open MeasureTheory Set

namespace DirichletDivisor
namespace ThreeTen

/-- The continuous-on version of `quadPoly_approx_err`. -/
theorem quadPoly_approx_err_on (a β w ε : ℝ) (hw : 0 ≤ w) (p : ℕ → ℂ) (d : ℕ) (F : ℝ → ℂ)
    (hF : ContinuousOn F (Icc 0 w))
    (hε : ∀ x ∈ Icc (0 : ℝ) w, ‖F x - ∑ r ∈ Finset.range d, p r * (x : ℂ) ^ r‖ ≤ ε) :
    ‖(∫ x in (0 : ℝ)..w, F x * quadPhase a β (x : ℂ)) - quadPolyInner a β w p d‖ ≤ ε * w := by
  unfold quadPolyInner
  have hu : uIcc (0 : ℝ) w = Icc 0 w := uIcc_of_le hw
  have hpc : Continuous fun x : ℝ => (∑ r ∈ Finset.range d, p r * (x : ℂ) ^ r) := by fun_prop
  have hFq : ContinuousOn (fun x : ℝ => F x * quadPhase a β (x : ℂ)) (uIcc 0 w) := by
    rw [hu]
    exact hF.mul (quadPhase_real_continuous a β).continuousOn
  have h1 : IntervalIntegrable (fun x : ℝ => F x * quadPhase a β (x : ℂ)) volume 0 w :=
    hFq.intervalIntegrable
  have h2 : IntervalIntegrable (fun x : ℝ =>
      (∑ r ∈ Finset.range d, p r * (x : ℂ) ^ r) * quadPhase a β (x : ℂ)) volume 0 w :=
    (hpc.mul (quadPhase_real_continuous a β)).intervalIntegrable _ _
  rw [← intervalIntegral.integral_sub h1 h2]
  have := intervalIntegral.norm_integral_le_of_norm_le_const (a := 0) (b := w) (C := ε)
    (f := fun x : ℝ => F x * quadPhase a β (x : ℂ) -
      (∑ r ∈ Finset.range d, p r * (x : ℂ) ^ r) * quadPhase a β (x : ℂ))
    (fun x hx => by
      rw [Set.uIoc_of_le hw] at hx
      rw [← sub_mul, norm_mul, quadPhase_real_norm, mul_one]
      exact hε x ⟨hx.1.le, hx.2⟩)
  simpa [abs_of_nonneg hw, mul_comm] using this

/-- **Polynomial approximation of the Mordell kernel along `u = u₀ + αx`, pointwise on `[0, w]`.** -/
theorem mordellMoment_poly_approx (σ U u0 α w : ℝ) (hσ : 0 < σ) (hα : 0 ≤ α) (hw : 0 ≤ w)
    (hab : ∀ t ∈ Icc u0 (u0 + α * w), |t| < U) (n : ℕ) (x : ℝ) (hx : x ∈ Icc (0 : ℝ) w) :
    ‖mordellMoment σ 0 (u0 + α * x) -
        ∑ k ∈ Finset.range n, mordellMoment σ k u0 * (((α * x) ^ k / (k.factorial : ℝ) : ℝ) : ℂ)‖ ≤
      (∫ y : ℝ, mordellDom n σ U y) * (α * w) ^ n / (n.factorial : ℝ) := by
  have hmem : u0 + α * x ∈ Icc u0 (u0 + α * w) := by
    constructor
    · nlinarith [hx.1]
    · nlinarith [hx.2]
  have h := mordellMoment_taylor_remainder σ U hσ u0 (u0 + α * w) (u0 + α * x) n hab hmem
  have hsub : u0 + α * x - u0 = α * x := by ring
  have hcoef : ∀ k : ℕ, taylorCoef u0 (u0 + α * x) k = (α * x) ^ k / (k.factorial : ℝ) := by
    intro k; unfold taylorCoef; rw [hsub]
  simp only [hcoef, hsub] at h
  have hC : 0 ≤ ∫ y : ℝ, mordellDom n σ U y :=
    MeasureTheory.integral_nonneg fun y => by unfold mordellDom; positivity
  have hpow : (α * x) ^ n ≤ (α * w) ^ n :=
    pow_le_pow_left₀ (mul_nonneg hα hx.1) (mul_le_mul_of_nonneg_left hx.2 hα) n
  have hbound : (∫ y : ℝ, mordellDom n σ U y) * (α * x) ^ n / (n.factorial : ℝ) ≤
      (∫ y : ℝ, mordellDom n σ U y) * (α * w) ^ n / (n.factorial : ℝ) := by
    gcongr
  exact h.trans hbound

/-- **Integrated error on `[0, w]`:** the Mordell kernel against `quadPhase`, replaced by the
polynomial `∑ M_r(u₀) (α/1)^r x^r / r!` (the `quadPolyInner` coefficients). -/
theorem mordellMoment_quadPoly_error (σ U u0 α w a β : ℝ) (hσ : 0 < σ) (hα : 0 ≤ α) (hw : 0 ≤ w)
    (hab : ∀ t ∈ Icc u0 (u0 + α * w), |t| < U) (n : ℕ) :
    ‖(∫ x in (0 : ℝ)..w, mordellMoment σ 0 (u0 + α * x) * quadPhase a β (x : ℂ)) -
        quadPolyInner a β w
          (fun r => mordellMoment σ r u0 * ((α : ℂ) ^ r / ((r.factorial : ℝ) : ℂ))) n‖ ≤
      (((∫ y : ℝ, mordellDom n σ U y) * (α * w) ^ n / (n.factorial : ℝ)) * w) := by
  have hF : ContinuousOn (fun x : ℝ => mordellMoment σ 0 (u0 + α * x)) (Icc 0 w) := by
    intro x hx
    have hmem : u0 + α * x ∈ Icc u0 (u0 + α * w) := by
      constructor
      · nlinarith [hx.1]
      · nlinarith [hx.2]
    have hc : ContinuousAt (mordellMoment σ 0) (u0 + α * x) :=
      (hasDerivAt_mordellD 0 σ U _ hσ (hab _ hmem)).continuousAt
    have hf : ContinuousAt (fun x : ℝ => u0 + α * x) x :=
      (by fun_prop : Continuous fun x : ℝ => u0 + α * x).continuousAt
    exact (ContinuousAt.comp (f := fun x : ℝ => u0 + α * x) hc hf).continuousWithinAt
  have hε : ∀ x ∈ Icc (0 : ℝ) w,
      ‖mordellMoment σ 0 (u0 + α * x) -
          ∑ r ∈ Finset.range n, (fun r => mordellMoment σ r u0 * ((α : ℂ) ^ r /
            ((r.factorial : ℝ) : ℂ))) r * (x : ℂ) ^ r‖ ≤
        (∫ y : ℝ, mordellDom n σ U y) * (α * w) ^ n / (n.factorial : ℝ) := by
    intro x hx
    have hs : ∑ r ∈ Finset.range n, (fun r => mordellMoment σ r u0 * ((α : ℂ) ^ r /
        ((r.factorial : ℝ) : ℂ))) r * (x : ℂ) ^ r =
        ∑ k ∈ Finset.range n, mordellMoment σ k u0 *
          ((((α * x) ^ k / (k.factorial : ℝ) : ℝ)) : ℂ) :=
      Finset.sum_congr rfl (fun r _ => by push_cast; ring)
    rw [hs]
    exact mordellMoment_poly_approx σ U u0 α w hσ hα hw hab n x hx
  exact quadPoly_approx_err_on a β w _ hw _ n _ hF hε

end ThreeTen
end DirichletDivisor
