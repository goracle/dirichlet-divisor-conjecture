module

public import DirichletDivisor.FrequencyLocalized.QuadFresnelTail

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

/-- Real-variable derivative of the quadratic phase `ψ(x) = e(α x − β x²)`. -/
theorem quadPhase_real_hasDerivAt (α β x : ℝ) :
    HasDerivAt (fun t : ℝ => quadPhase α β (t : ℂ))
      (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) - 2 * (β : ℂ) * (x : ℂ)) *
        quadPhase α β (x : ℂ)) x := by
  have h1 : HasDerivAt (fun w : ℂ => 2 * (Real.pi : ℂ) * Complex.I *
      ((α : ℂ) * w - (β : ℂ) * w ^ 2))
      (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) * 1 - (β : ℂ) * (2 * (x : ℂ)))) (x : ℂ) := by
    have hid : HasDerivAt (fun w : ℂ => w) 1 (x : ℂ) := hasDerivAt_id _
    have hpow : HasDerivAt (fun w : ℂ => w ^ 2) (2 * (x : ℂ)) (x : ℂ) := by
      simpa using hasDerivAt_pow 2 (x : ℂ)
    exact ((hid.const_mul (α : ℂ)).sub (hpow.const_mul (β : ℂ))).const_mul _
  have h2 := h1.cexp
  have h3 := h2.comp_ofReal
  unfold quadPhase
  convert h3 using 1
  ring

/-- **Integration by parts against the quadratic phase.** With `D(x) = α − 2βx`,
`∫₀ʷ (2πi D k) ψ = k(w)ψ(w) − k(0)ψ(0) − ∫₀ʷ k' ψ`. Iterating with `k = h/D` produces the expansion of
`∫ h ψ` in powers of `1/D` (the (5.26) structure). -/
theorem quad_ibp (α β w : ℝ) (k k' : ℝ → ℂ) (hk : ∀ x, HasDerivAt k (k' x) x)
    (hk' : Continuous k') :
    (∫ x in (0 : ℝ)..w, (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) - 2 * (β : ℂ) * (x : ℂ)) * k x) *
        quadPhase α β (x : ℂ)) =
      k w * quadPhase α β (w : ℂ) - k 0 * quadPhase α β ((0 : ℝ) : ℂ) -
        ∫ x in (0 : ℝ)..w, k' x * quadPhase α β (x : ℂ) := by
  have hkc : Continuous k := continuous_iff_continuousAt.2 (fun x => (hk x).continuousAt)
  have hψc : Continuous (fun t : ℝ => quadPhase α β (t : ℂ)) :=
    ((quadPhase_differentiable α β).continuous).comp Complex.continuous_ofReal
  have hF : ∀ x ∈ Set.uIcc (0 : ℝ) w, HasDerivAt (fun t : ℝ => k t * quadPhase α β (t : ℂ))
      (k' x * quadPhase α β (x : ℂ) +
        (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) - 2 * (β : ℂ) * (x : ℂ)) * k x) *
          quadPhase α β (x : ℂ)) x := by
    intro x _
    have := (hk x).mul (quadPhase_real_hasDerivAt α β x)
    convert this using 1
    ring
  have hcont : Continuous fun x : ℝ => k' x * quadPhase α β (x : ℂ) +
        (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) - 2 * (β : ℂ) * (x : ℂ)) * k x) *
          quadPhase α β (x : ℂ) := by
    have : Continuous fun x : ℝ => (2 * (Real.pi : ℂ) * Complex.I *
        ((α : ℂ) - 2 * (β : ℂ) * (x : ℂ)) * k x) := by
      have hc : Continuous fun x : ℝ => (x : ℂ) := Complex.continuous_ofReal
      fun_prop
    exact (hk'.mul hψc).add (this.mul hψc)
  have hFTC := intervalIntegral.integral_eq_sub_of_hasDerivAt hF
    (hcont.intervalIntegrable _ _)
  have hi1 : IntervalIntegrable (fun x : ℝ => k' x * quadPhase α β (x : ℂ)) MeasureTheory.volume 0 w :=
    (hk'.mul hψc).intervalIntegrable _ _
  have hi2 : IntervalIntegrable (fun x : ℝ => (2 * (Real.pi : ℂ) * Complex.I *
      ((α : ℂ) - 2 * (β : ℂ) * (x : ℂ)) * k x) * quadPhase α β (x : ℂ)) MeasureTheory.volume 0 w := by
    have hc : Continuous fun x : ℝ => (x : ℂ) := Complex.continuous_ofReal
    have : Continuous fun x : ℝ => (2 * (Real.pi : ℂ) * Complex.I *
        ((α : ℂ) - 2 * (β : ℂ) * (x : ℂ)) * k x) := by fun_prop
    exact (this.mul hψc).intervalIntegrable _ _
  rw [intervalIntegral.integral_add hi1 hi2] at hFTC
  simp only at hFTC
  linear_combination -hFTC
