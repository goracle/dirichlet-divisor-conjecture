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
`∫₀ʷ (2πi D k) ψ = k(w)ψ(w) − k(0)ψ(0) − ∫₀ʷ k' ψ`, for `k` differentiable with continuous derivative
on `[0,w]` (only on the interval, so `k = h/D` is allowed when `D ≠ 0` there). Iterating with `k = h/D`
produces the expansion of `∫ h ψ` in powers of `1/D` (the (5.26) structure). -/
theorem quad_ibp (α β w : ℝ) (hw : 0 ≤ w) (k k' : ℝ → ℂ)
    (hk : ∀ x ∈ Set.Icc (0 : ℝ) w, HasDerivAt k (k' x) x)
    (hk' : ContinuousOn k' (Set.Icc (0 : ℝ) w)) :
    (∫ x in (0 : ℝ)..w, (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) - 2 * (β : ℂ) * (x : ℂ)) * k x) *
        quadPhase α β (x : ℂ)) =
      k w * quadPhase α β (w : ℂ) - k 0 * quadPhase α β ((0 : ℝ) : ℂ) -
        ∫ x in (0 : ℝ)..w, k' x * quadPhase α β (x : ℂ) := by
  have hkc : ContinuousOn k (Set.Icc (0 : ℝ) w) :=
    fun x hx => (hk x hx).continuousAt.continuousWithinAt
  have hψc : Continuous (fun t : ℝ => quadPhase α β (t : ℂ)) :=
    ((quadPhase_differentiable α β).continuous).comp Complex.continuous_ofReal
  have hcc : Continuous fun x : ℝ => (x : ℂ) := Complex.continuous_ofReal
  have hDc : Continuous fun x : ℝ => (2 * (Real.pi : ℂ) * Complex.I *
      ((α : ℂ) - 2 * (β : ℂ) * (x : ℂ))) := by fun_prop
  have hF : ∀ x ∈ Set.uIcc (0 : ℝ) w, HasDerivAt (fun t : ℝ => k t * quadPhase α β (t : ℂ))
      (k' x * quadPhase α β (x : ℂ) +
        (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) - 2 * (β : ℂ) * (x : ℂ)) * k x) *
          quadPhase α β (x : ℂ)) x := by
    intro x hx
    rw [Set.uIcc_of_le hw] at hx
    have := (hk x hx).mul (quadPhase_real_hasDerivAt α β x)
    convert this using 1
    ring
  have hi1 : IntervalIntegrable (fun x : ℝ => k' x * quadPhase α β (x : ℂ)) MeasureTheory.volume 0 w := by
    refine ContinuousOn.intervalIntegrable ?_
    rw [Set.uIcc_of_le hw]
    exact hk'.mul hψc.continuousOn
  have hi2 : IntervalIntegrable (fun x : ℝ => (2 * (Real.pi : ℂ) * Complex.I *
      ((α : ℂ) - 2 * (β : ℂ) * (x : ℂ)) * k x) * quadPhase α β (x : ℂ)) MeasureTheory.volume 0 w := by
    refine ContinuousOn.intervalIntegrable ?_
    rw [Set.uIcc_of_le hw]
    exact (hDc.continuousOn.mul hkc).mul hψc.continuousOn
  have hFTC := intervalIntegral.integral_eq_sub_of_hasDerivAt hF (hi1.add hi2)
  rw [intervalIntegral.integral_add hi1 hi2] at hFTC
  linear_combination hFTC

/-- The antiderivative-weight `k_r = h_r / (2πi D)` with `D(x) = α − 2βx`. -/
noncomputable def quadIbpK (α β : ℝ) (h : ℕ → ℝ → ℂ) (r : ℕ) (x : ℝ) : ℂ :=
  h r x / (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) - 2 * (β : ℂ) * (x : ℂ)))

/-- **One integration-by-parts step.** `∫ h_r ψ = k_r(w)ψ(w) − k_r(0)ψ(0) − ∫ h_{r+1} ψ`. -/
theorem quad_ibp_step (α β w : ℝ) (hw : 0 ≤ w) (h : ℕ → ℝ → ℂ) (r : ℕ)
    (hD : ∀ x ∈ Set.Icc (0 : ℝ) w, (α : ℂ) - 2 * (β : ℂ) * (x : ℂ) ≠ 0)
    (hder : ∀ x ∈ Set.Icc (0 : ℝ) w, HasDerivAt (quadIbpK α β h r) (h (r + 1) x) x)
    (hcont : ContinuousOn (h (r + 1)) (Set.Icc (0 : ℝ) w)) :
    (∫ x in (0 : ℝ)..w, h r x * quadPhase α β (x : ℂ)) =
      quadIbpK α β h r w * quadPhase α β (w : ℂ) -
        quadIbpK α β h r 0 * quadPhase α β ((0 : ℝ) : ℂ) -
        ∫ x in (0 : ℝ)..w, h (r + 1) x * quadPhase α β (x : ℂ) := by
  have hI := quad_ibp α β w hw (quadIbpK α β h r) (h (r + 1)) hder hcont
  rw [← hI]
  rw [intervalIntegral.integral_of_le hw, intervalIntegral.integral_of_le hw]
  refine MeasureTheory.setIntegral_congr_fun measurableSet_Ioc (fun x hx => ?_)
  have hx' : x ∈ Set.Icc (0 : ℝ) w := ⟨hx.1.le, hx.2⟩
  have hne := hD x hx'
  have hpi : (2 * (Real.pi : ℂ) * Complex.I) ≠ 0 := by
    simp [Real.pi_ne_zero]
  simp only [quadIbpK]
  field_simp

/-- **Iterated integration by parts.** `∫ h₀ψ = Σ_{r<R} (−1)^r [k_rψ]₀ʷ + (−1)^R ∫ h_R ψ`. -/
theorem quad_ibp_iter (α β w : ℝ) (hw : 0 ≤ w) (h : ℕ → ℝ → ℂ)
    (hD : ∀ x ∈ Set.Icc (0 : ℝ) w, (α : ℂ) - 2 * (β : ℂ) * (x : ℂ) ≠ 0)
    (hder : ∀ r, ∀ x ∈ Set.Icc (0 : ℝ) w, HasDerivAt (quadIbpK α β h r) (h (r + 1) x) x)
    (hcont : ∀ r, ContinuousOn (h r) (Set.Icc (0 : ℝ) w)) (R : ℕ) :
    (∫ x in (0 : ℝ)..w, h 0 x * quadPhase α β (x : ℂ)) =
      (∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
        (quadIbpK α β h r w * quadPhase α β (w : ℂ) -
          quadIbpK α β h r 0 * quadPhase α β ((0 : ℝ) : ℂ))) +
      (-1 : ℂ) ^ R * ∫ x in (0 : ℝ)..w, h R x * quadPhase α β (x : ℂ) := by
  induction R with
  | zero => simp
  | succ R ih =>
    rw [ih, Finset.sum_range_succ, quad_ibp_step α β w hw h R hD (hder R) (hcont (R + 1))]
    ring

/-- Coefficients of the iterated expansion of `∫ ψ`: `c₀ = 1`, `c_{r+1} = c_r (2r+1)(2β)/(2πi)`. -/
noncomputable def quadIbpC (β : ℝ) : ℕ → ℂ
  | 0 => 1
  | (r + 1) => quadIbpC β r * ((2 * (r : ℂ) + 1) * (2 * (β : ℂ))) /
      (2 * (Real.pi : ℂ) * Complex.I)

/-- The weight sequence `h_r = c_r / D^(2r)` for the inner `x`-integral (`h₀ = 1`). -/
noncomputable def quadIbpH (α β : ℝ) (r : ℕ) (x : ℝ) : ℂ :=
  quadIbpC β r / ((α : ℂ) - 2 * (β : ℂ) * (x : ℂ)) ^ (2 * r)

theorem quadIbpH_zero (α β : ℝ) (x : ℝ) : quadIbpH α β 0 x = 1 := by
  simp [quadIbpH, quadIbpC]

/-- `k_r' = h_{r+1}` for the weight sequence, wherever `D ≠ 0`. -/
theorem quadIbpK_hasDerivAt (α β : ℝ) (r : ℕ) (x : ℝ)
    (hD : (α : ℂ) - 2 * (β : ℂ) * (x : ℂ) ≠ 0) :
    HasDerivAt (quadIbpK α β (quadIbpH α β) r) (quadIbpH α β (r + 1) x) x := by
  have hpi : (2 * (Real.pi : ℂ) * Complex.I) ≠ 0 := by simp [Real.pi_ne_zero]
  have hDx : HasDerivAt (fun t : ℝ => (α : ℂ) - 2 * (β : ℂ) * (t : ℂ)) (-(2 * (β : ℂ))) x := by
    have h1 : HasDerivAt (fun t : ℝ => (t : ℂ)) 1 x := (hasDerivAt_id (x : ℂ)).comp_ofReal
    have := (h1.const_mul (2 * (β : ℂ))).const_sub (α : ℂ)
    simpa using this
  have hpow := hDx.pow (2 * r + 1)
  have hne : ((α : ℂ) - 2 * (β : ℂ) * (x : ℂ)) ^ (2 * r + 1) ≠ 0 := pow_ne_zero _ hD
  have hinv := (hpow.inv hne).const_mul (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I))
  have hfun : quadIbpK α β (quadIbpH α β) r = fun t : ℝ =>
      (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)) *
        (((α : ℂ) - 2 * (β : ℂ) * (t : ℂ)) ^ (2 * r + 1))⁻¹ := by
    funext t
    simp only [quadIbpK, quadIbpH, div_eq_mul_inv, mul_inv, pow_succ]
    ring
  rw [hfun]
  convert hinv using 1
  simp only [quadIbpH, quadIbpC]
  push_cast
  field_simp
  change
    quadIbpC β r * (2 * (r : ℂ) + 1) * (β : ℂ) *
        (((α : ℂ) - 2 * (β : ℂ) * (x : ℂ)) ^ (2 * r + 1)) ^ 2 =
      quadIbpC β r * (2 * (r : ℂ) + 1) * (β : ℂ) *
        ((α : ℂ) - 2 * (β : ℂ) * (x : ℂ)) ^ (2 * (r + 1)) *
          ((α : ℂ) - 2 * (β : ℂ) * (x : ℂ)) ^ (2 * r)
  have hexp : (2 * r + 1) * 2 = 2 * (r + 1) + 2 * r := by omega
  rw [← pow_mul, hexp, pow_add]
  ring

theorem quadPhase_real_norm (α β x : ℝ) : ‖quadPhase α β (x : ℂ)‖ = 1 := by
  unfold quadPhase
  have h : 2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) * (x : ℂ) - (β : ℂ) * (x : ℂ) ^ 2) =
      ((2 * Real.pi * (α * x - β * x ^ 2) : ℝ) : ℂ) * Complex.I := by push_cast; ring
  rw [h, Complex.norm_exp_ofReal_mul_I]

/-- **Expansion of the finite half-line integral.** If `|D| ≥ δ > 0` on `[0,w]`, then
`∫₀ʷ ψ = Σ_{r<R} (−1)^r [k_r ψ]₀ʷ` up to an error `‖c_R‖ w / δ^(2R)`, with `D = α − 2βx`,
`k_r = c_r/(2πi D^(2r+1))`. Letting `R` grow gives the (5.26) expansion in odd powers of `1/D`. -/
theorem quad_halfline_expansion (α β w δ : ℝ) (hw : 0 ≤ w) (hδ : 0 < δ)
    (hD : ∀ x ∈ Set.Icc (0 : ℝ) w, δ ≤ ‖(α : ℂ) - 2 * (β : ℂ) * (x : ℂ)‖) (R : ℕ) :
    ‖(∫ x in (0 : ℝ)..w, quadPhase α β (x : ℂ)) -
        ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadIbpK α β (quadIbpH α β) r w * quadPhase α β (w : ℂ) -
            quadIbpK α β (quadIbpH α β) r 0 * quadPhase α β ((0 : ℝ) : ℂ))‖ ≤
      ‖quadIbpC β R‖ / δ ^ (2 * R) * w := by
  have hne : ∀ x ∈ Set.Icc (0 : ℝ) w, (α : ℂ) - 2 * (β : ℂ) * (x : ℂ) ≠ 0 := by
    intro x hx h
    have := hD x hx
    rw [h, norm_zero] at this
    linarith
  have hcont : ∀ r, ContinuousOn (quadIbpH α β r) (Set.Icc (0 : ℝ) w) := by
    intro r
    unfold quadIbpH
    refine ContinuousOn.div continuousOn_const ?_ (fun x hx => pow_ne_zero _ (hne x hx))
    fun_prop
  have hit := quad_ibp_iter α β w hw (quadIbpH α β) hne
    (fun r x hx => quadIbpK_hasDerivAt α β r x (hne x hx)) hcont R
  have h0 : (∫ x in (0 : ℝ)..w, quadIbpH α β 0 x * quadPhase α β (x : ℂ)) =
      ∫ x in (0 : ℝ)..w, quadPhase α β (x : ℂ) := by
    simp only [quadIbpH_zero, one_mul]
  rw [h0] at hit
  have hrem : ‖(-1 : ℂ) ^ R * ∫ x in (0 : ℝ)..w, quadIbpH α β R x * quadPhase α β (x : ℂ)‖ ≤
      ‖quadIbpC β R‖ / δ ^ (2 * R) * w := by
    rw [norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul]
    have := intervalIntegral.norm_integral_le_of_norm_le_const (a := 0) (b := w)
      (f := fun x => quadIbpH α β R x * quadPhase α β (x : ℂ))
      (C := ‖quadIbpC β R‖ / δ ^ (2 * R)) (by
        intro x hx
        rw [Set.uIoc_of_le hw] at hx
        have hxI : x ∈ Set.Icc (0 : ℝ) w := ⟨hx.1.le, hx.2⟩
        rw [norm_mul, quadPhase_real_norm, mul_one]
        unfold quadIbpH
        rw [norm_div, norm_pow]
        have hpowle : δ ^ (2 * R) ≤ ‖(α : ℂ) - 2 * (β : ℂ) * (x : ℂ)‖ ^ (2 * R) :=
          pow_le_pow_left₀ hδ.le (hD x hxI) _
        exact div_le_div_of_nonneg_left (norm_nonneg _) (pow_pos hδ _) hpowle)
    rw [sub_zero, abs_of_nonneg hw] at this
    exact this
  have : (∫ x in (0 : ℝ)..w, quadPhase α β (x : ℂ)) -
      ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
        (quadIbpK α β (quadIbpH α β) r w * quadPhase α β (w : ℂ) -
          quadIbpK α β (quadIbpH α β) r 0 * quadPhase α β ((0 : ℝ) : ℂ)) =
      (-1 : ℂ) ^ R * ∫ x in (0 : ℝ)..w, quadIbpH α β R x * quadPhase α β (x : ℂ) := by
    rw [hit]; ring
  rw [this]
  exact hrem

/-- Size of the weights `k_r = c_r / (2πi D^(2r+1))` when `|D| ≥ δ`. -/
theorem quadIbpK_norm_le (α β δ x : ℝ) (r : ℕ) (hδ : 0 < δ)
    (hD : δ ≤ ‖(α : ℂ) - 2 * (β : ℂ) * (x : ℂ)‖) :
    ‖quadIbpK α β (quadIbpH α β) r x‖ ≤ ‖quadIbpC β r‖ / (2 * Real.pi * δ ^ (2 * r + 1)) := by
  have hpi := Real.pi_pos
  unfold quadIbpK quadIbpH
  have h2 : ‖(2 : ℂ) * (Real.pi : ℂ)‖ = 2 * Real.pi := by
    rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hpi]
    simp
  rw [norm_div, norm_div, norm_pow, norm_mul, norm_mul, h2, Complex.norm_I, mul_one]
  have hpow : δ ^ (2 * r) ≤ ‖(α : ℂ) - 2 * (β : ℂ) * (x : ℂ)‖ ^ (2 * r) :=
    pow_le_pow_left₀ hδ.le hD _
  have hp1 : 0 < δ ^ (2 * r) := pow_pos hδ _
  have hp2 : 0 < ‖(α : ℂ) - 2 * (β : ℂ) * (x : ℂ)‖ ^ (2 * r) := lt_of_lt_of_le hp1 hpow
  have hnd : 0 < ‖(α : ℂ) - 2 * (β : ℂ) * (x : ℂ)‖ := lt_of_lt_of_le hδ hD
  rw [div_div, show δ ^ (2 * r + 1) = δ ^ (2 * r) * δ by ring]
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  have h3 : δ ^ (2 * r) * δ ≤ ‖(α : ℂ) - 2 * (β : ℂ) * (x : ℂ)‖ ^ (2 * r) *
      ‖(α : ℂ) - 2 * (β : ℂ) * (x : ℂ)‖ := mul_le_mul hpow hD hδ.le hp2.le
  have hc := norm_nonneg (quadIbpC β r)
  nlinarith [mul_le_mul_of_nonneg_left h3 (mul_nonneg hc (by positivity : (0:ℝ) ≤ 2 * Real.pi))]

/-- **Fully explicit finite expansion.** Under `|D| ≥ δ` on `[0,w]`,
`‖∫₀ʷ ψ − Σ_{r<R} (−1)^r [k_r ψ]₀ʷ‖ ≤ ‖c_R‖ w / δ^(2R)` and each boundary bracket has norm at most
`2 ‖c_r‖ / (2π δ^(2r+1))`. -/
theorem quad_halfline_boundary_le (α β w δ : ℝ) (hw : 0 ≤ w) (hδ : 0 < δ)
    (hD : ∀ x ∈ Set.Icc (0 : ℝ) w, δ ≤ ‖(α : ℂ) - 2 * (β : ℂ) * (x : ℂ)‖) (r : ℕ) :
    ‖quadIbpK α β (quadIbpH α β) r w * quadPhase α β (w : ℂ) -
        quadIbpK α β (quadIbpH α β) r 0 * quadPhase α β ((0 : ℝ) : ℂ)‖ ≤
      2 * (‖quadIbpC β r‖ / (2 * Real.pi * δ ^ (2 * r + 1))) := by
  have h1 := quadIbpK_norm_le α β δ w r hδ (hD w ⟨hw, le_rfl⟩)
  have h2 := quadIbpK_norm_le α β δ 0 r hδ (hD 0 ⟨le_rfl, hw⟩)
  calc _ ≤ ‖quadIbpK α β (quadIbpH α β) r w * quadPhase α β (w : ℂ)‖ +
          ‖quadIbpK α β (quadIbpH α β) r 0 * quadPhase α β ((0 : ℝ) : ℂ)‖ := norm_sub_le _ _
    _ ≤ _ := by
      rw [norm_mul, norm_mul, quadPhase_real_norm, quadPhase_real_norm, mul_one, mul_one]
      linarith

/-- Uniform lower bound on `|D|` over the I1 box: if `|α1| ≥ δ + Y + 2|β| w`, `|θ| ≤ 1`,
`0 ≤ y ≤ Y`, `0 ≤ x ≤ w`, then `δ ≤ ‖(α1 - θ y) - 2 β x‖`. -/
theorem quad_D_lower_box (α1 θ β y x Y w δ : ℝ) (hθ : |θ| ≤ 1) (hy0 : 0 ≤ y) (hyY : y ≤ Y)
    (hx0 : 0 ≤ x) (hxw : x ≤ w) (hα : δ + Y + 2 * |β| * w ≤ |α1|) :
    δ ≤ ‖((α1 - θ * y : ℝ) : ℂ) - 2 * (β : ℂ) * (x : ℂ)‖ := by
  have hc : ((α1 - θ * y : ℝ) : ℂ) - 2 * (β : ℂ) * (x : ℂ) =
      (((α1 - θ * y) - 2 * β * x : ℝ) : ℂ) := by push_cast; ring
  rw [hc, Complex.norm_real, Real.norm_eq_abs]
  have h1 : |θ * y| ≤ y := by
    rw [abs_mul, abs_of_nonneg hy0]
    exact mul_le_of_le_one_left hy0 hθ
  have h2 : |2 * β * x| ≤ 2 * |β| * w := by
    rw [abs_mul, abs_mul, abs_of_nonneg hx0, abs_of_pos (by norm_num : (0:ℝ) < 2)]
    nlinarith [mul_le_mul_of_nonneg_left hxw (abs_nonneg β)]
  have h3 : |α1| - |θ * y| - |2 * β * x| ≤ |(α1 - θ * y) - 2 * β * x| := by
    have := abs_sub_abs_le_abs_sub α1 (θ * y + 2 * β * x)
    have h4 := abs_add_le (θ * y) (2 * β * x)
    have : α1 - θ * y - 2 * β * x = α1 - (θ * y + 2 * β * x) := by ring
    rw [this]
    linarith [abs_sub_abs_le_abs_sub α1 (θ * y + 2 * β * x)]
  linarith

/-- The finite `x`-expansion at the shifted frequency `α := α1 - θ y`, uniformly for `y ∈ [0,Y]`
under the box lower bound.  Direct specialization of `quad_halfline_expansion` with
`quad_D_lower_box`. -/
theorem quad_halfline_expansion_box (α1 θ β w Y y δ : ℝ) (hθ : |θ| ≤ 1) (hy0 : 0 ≤ y)
    (hyY : y ≤ Y) (hw : 0 ≤ w) (hδ : 0 < δ) (hα : δ + Y + 2 * |β| * w ≤ |α1|) (R : ℕ) :
    ‖(∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
        ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r w *
              quadPhase (α1 - θ * y) β (w : ℂ) -
            quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r 0 *
              quadPhase (α1 - θ * y) β ((0 : ℝ) : ℂ))‖ ≤
      ‖quadIbpC β R‖ / δ ^ (2 * R) * w :=
  quad_halfline_expansion (α1 - θ * y) β w δ hw hδ
    (fun x hx => quad_D_lower_box α1 θ β y x Y w δ hθ hy0 hyY hx.1 hx.2 hα) R

/-- **I1 `y`-integral of the `x`-expansion.**  Weighted by any `wt` with `‖wt y‖ ≤ B` on `[a,b]`
(for the Lemma 5.5 weight `y^j e(c y^3)`, `B = Y^j`), the inner integral may be replaced by its
finite expansion `S_R` at total cost `B · (‖c_R‖ w / δ^(2R)) · (b - a)`.  Integrability of the two
`y`-integrands is taken as a hypothesis. -/
theorem quad_I1_expansion (α1 θ β w Y δ B a b : ℝ) (wt : ℝ → ℂ) (hθ : |θ| ≤ 1)
    (hab : a ≤ b) (ha : 0 ≤ a) (hbY : b ≤ Y) (hw : 0 ≤ w) (hδ : 0 < δ)
    (hα : δ + Y + 2 * |β| * w ≤ |α1|) (R : ℕ)
    (hwt : ∀ y ∈ Set.Icc a b, ‖wt y‖ ≤ B)
    (hi1 : IntervalIntegrable
      (fun y => wt y * ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ))
      MeasureTheory.volume a b)
    (hi2 : IntervalIntegrable
      (fun y => wt y * ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r w *
              quadPhase (α1 - θ * y) β (w : ℂ) -
            quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r 0 *
              quadPhase (α1 - θ * y) β ((0 : ℝ) : ℂ)))
      MeasureTheory.volume a b) :
    ‖(∫ y in a..b, wt y * ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
        ∫ y in a..b, wt y * ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r w *
              quadPhase (α1 - θ * y) β (w : ℂ) -
            quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r 0 *
              quadPhase (α1 - θ * y) β ((0 : ℝ) : ℂ))‖ ≤
      B * (‖quadIbpC β R‖ / δ ^ (2 * R) * w) * (b - a) := by
  rw [← intervalIntegral.integral_sub hi1 hi2]
  refine le_trans (intervalIntegral.norm_integral_le_of_norm_le_const
    (C := B * (‖quadIbpC β R‖ / δ ^ (2 * R) * w)) ?_) (le_of_eq ?_)
  · intro y hy
    beta_reduce
    rw [Set.uIoc_of_le hab] at hy
    have hy' : y ∈ Set.Icc a b := ⟨hy.1.le, hy.2⟩
    have hexp := quad_halfline_expansion_box α1 θ β w Y y δ hθ (le_trans ha hy'.1)
      (le_trans hy'.2 hbY) hw hδ hα R
    rw [← mul_sub, norm_mul]
    exact mul_le_mul (hwt y hy') hexp (norm_nonneg _)
      (le_trans (norm_nonneg _) (hwt y hy'))
  · rw [abs_of_nonneg (sub_nonneg.mpr hab)]

/-- A boundary term of the `x`-expansion at `α := α1 - θ y`, rewritten as an inverse power of the
affine function `(α1 - 2 β x0) - θ y` of `y` times a linear phase in `y`:
`k_r(x0) ψ(x0) = (c_r / 2πi) · (1/((α1-2βx0) - θ y))^(2r+1) · e(-θ x0 · y + (α1 x0 - β x0²))`.
This is the form consumed by `airy_inv_power_eval` after `airyPhase_mul_linear`. -/
theorem quad_boundary_term_eq (α1 θ β x0 y : ℝ) (r : ℕ) :
    quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r x0 *
        quadPhase (α1 - θ * y) β (x0 : ℂ) =
      (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)) *
        (1 / (((α1 - 2 * β * x0 : ℝ) : ℂ) - (θ : ℂ) * (y : ℂ))) ^ (2 * r + 1) *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
          (((-(θ * x0) : ℝ) : ℂ) * (y : ℂ) + (((α1 * x0 - β * x0 ^ 2 : ℝ)) : ℂ))) := by
  have hD : ((α1 - θ * y : ℝ) : ℂ) - 2 * (β : ℂ) * (x0 : ℂ) =
      ((α1 - 2 * β * x0 : ℝ) : ℂ) - (θ : ℂ) * (y : ℂ) := by push_cast; ring
  have hE : quadPhase (α1 - θ * y) β (x0 : ℂ) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        (((-(θ * x0) : ℝ) : ℂ) * (y : ℂ) + (((α1 * x0 - β * x0 ^ 2 : ℝ)) : ℂ))) := by
    unfold quadPhase
    congr 1
    push_cast
    ring
  rw [hE]
  unfold quadIbpK quadIbpH
  rw [hD]
  generalize (((α1 - 2 * β * x0 : ℝ) : ℂ) - (θ : ℂ) * (y : ℂ)) = D
  generalize Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
    (((-(θ * x0) : ℝ) : ℂ) * (y : ℂ) + (((α1 * x0 - β * x0 ^ 2 : ℝ)) : ℂ))) = E
  ring

/-- The boundary term `k_r(x0) ψ(x0)` of the `x`-expansion at `α := α1 - θ y`. -/
noncomputable def quadBdy (α1 θ β x0 : ℝ) (r : ℕ) (y : ℝ) : ℂ :=
  quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r x0 * quadPhase (α1 - θ * y) β (x0 : ℂ)

/-- **Linearity over the finite expansion.**  The weighted `y`-integral of `S_R` splits into
`Σ_{r<R} (-1)^r (∫ wt·bdy_w − ∫ wt·bdy_0)`, given integrability of each boundary term. -/
theorem quad_S_integral_split (α1 θ β w a b : ℝ) (wt : ℝ → ℂ) (R : ℕ)
    (hw : ∀ r ∈ Finset.range R, IntervalIntegrable (fun y => wt y * quadBdy α1 θ β w r y)
      MeasureTheory.volume a b)
    (h0 : ∀ r ∈ Finset.range R, IntervalIntegrable (fun y => wt y * quadBdy α1 θ β 0 r y)
      MeasureTheory.volume a b) :
    (∫ y in a..b, wt y * ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r w *
              quadPhase (α1 - θ * y) β (w : ℂ) -
            quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r 0 *
              quadPhase (α1 - θ * y) β ((0 : ℝ) : ℂ))) =
      ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
        ((∫ y in a..b, wt y * quadBdy α1 θ β w r y) -
          ∫ y in a..b, wt y * quadBdy α1 θ β 0 r y) := by
  have hpt : ∀ y : ℝ, wt y * ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r w *
              quadPhase (α1 - θ * y) β (w : ℂ) -
            quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r 0 *
              quadPhase (α1 - θ * y) β ((0 : ℝ) : ℂ)) =
      ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
        (wt y * quadBdy α1 θ β w r y - wt y * quadBdy α1 θ β 0 r y) := by
    intro y
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro r _
    unfold quadBdy
    ring
  simp_rw [hpt]
  rw [intervalIntegral.integral_finsetSum]
  · apply Finset.sum_congr rfl
    intro r hr
    rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_sub (hw r hr) (h0 r hr)]
  · intro r hr
    exact ((hw r hr).sub (h0 r hr)).const_mul _

/-- Norm recursion for the IBP weights: `‖c_{r+1}‖ = ‖c_r‖ (2r+1) |β| / π`. -/
theorem quadIbpC_norm_succ (β : ℝ) (r : ℕ) :
    ‖quadIbpC β (r + 1)‖ = ‖quadIbpC β r‖ * ((2 * r + 1) * |β| / Real.pi) := by
  have hpi := Real.pi_pos
  have h1 : ‖(2 * (r : ℂ) + 1) * (2 * (β : ℂ))‖ = (2 * r + 1) * (2 * |β|) := by
    have : (2 * (r : ℂ) + 1) * (2 * (β : ℂ)) = (((2 * r + 1) * (2 * β) : ℝ) : ℂ) := by
      push_cast; ring
    rw [this, Complex.norm_real, Real.norm_eq_abs, abs_mul, abs_mul,
      abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2 * r + 1), abs_two]
  have h2 : ‖2 * (Real.pi : ℂ) * Complex.I‖ = 2 * Real.pi := by
    rw [norm_mul, Complex.norm_I, mul_one]
    have : (2 * (Real.pi : ℂ)) = ((2 * Real.pi : ℝ) : ℂ) := by push_cast; ring
    rw [this, Complex.norm_real, Real.norm_eq_abs, abs_of_pos (by positivity)]
  rw [quadIbpC, norm_div, norm_mul, h1, h2]
  field_simp

/-- Growth of the IBP weights: `‖c_R‖ ≤ (2 R |β| / π)^R`. -/
theorem quadIbpC_norm_le (β : ℝ) : ∀ R : ℕ, ‖quadIbpC β R‖ ≤ (2 * R * |β| / Real.pi) ^ R := by
  have hpi := Real.pi_pos
  intro R
  induction R with
  | zero => simp [quadIbpC]
  | succ R ih =>
    rw [quadIbpC_norm_succ]
    have hb : 0 ≤ |β| := abs_nonneg β
    have h1 : (2 * (R : ℝ) * |β| / Real.pi) ≤ 2 * ((R + 1 : ℕ) : ℝ) * |β| / Real.pi := by
      push_cast
      apply div_le_div_of_nonneg_right _ hpi.le
      nlinarith
    have h2 : (2 * (R : ℝ) + 1) * |β| / Real.pi ≤ 2 * ((R + 1 : ℕ) : ℝ) * |β| / Real.pi := by
      push_cast
      apply div_le_div_of_nonneg_right _ hpi.le
      nlinarith
    calc ‖quadIbpC β R‖ * ((2 * R + 1) * |β| / Real.pi)
        ≤ (2 * (R : ℝ) * |β| / Real.pi) ^ R * (2 * ((R + 1 : ℕ) : ℝ) * |β| / Real.pi) :=
          mul_le_mul ih h2 (by positivity) (by positivity)
      _ ≤ (2 * ((R + 1 : ℕ) : ℝ) * |β| / Real.pi) ^ R *
            (2 * ((R + 1 : ℕ) : ℝ) * |β| / Real.pi) :=
          mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (by positivity) h1 R) (by positivity)
      _ = _ := by rw [pow_succ]

/-- If `4 R |β| ≤ π δ²` the IBP remainder constant is geometric: `‖c_R‖ / δ^(2R) ≤ (1/2)^R`. -/
theorem quadIbpC_div_le (β δ : ℝ) (hδ : 0 < δ) (R : ℕ)
    (hR : 4 * (R : ℝ) * |β| ≤ Real.pi * δ ^ 2) :
    ‖quadIbpC β R‖ / δ ^ (2 * R) ≤ (1 / 2 : ℝ) ^ R := by
  have hpi := Real.pi_pos
  have hd2 : 0 < δ ^ 2 := by positivity
  have hpow : 0 < (δ ^ 2) ^ R := by positivity
  have h1 := quadIbpC_norm_le β R
  have hq : (2 * (R : ℝ) * |β| / Real.pi) / δ ^ 2 ≤ 1 / 2 := by
    rw [div_div, div_le_iff₀ (by positivity)]
    nlinarith
  calc ‖quadIbpC β R‖ / δ ^ (2 * R)
      ≤ (2 * (R : ℝ) * |β| / Real.pi) ^ R / (δ ^ 2) ^ R := by
        rw [pow_mul]
        exact div_le_div_of_nonneg_right h1 hpow.le
    _ = ((2 * (R : ℝ) * |β| / Real.pi) / δ ^ 2) ^ R := (div_pow _ _ _).symm
    _ ≤ (1 / 2 : ℝ) ^ R :=
        pow_le_pow_left₀ (by positivity) hq R

/-- **Choice of the expansion order `R`.**  For `ε > 0` there is `R` such that for every `δ`
with `4 R |β| ≤ π δ²` the `x`-expansion remainder of `quad_I1_expansion` is at most `ε`. -/
theorem exists_expansion_order (β Y w a b ε : ℝ) (j : ℕ) (hε : 0 < ε) (hY0 : 0 ≤ Y)
    (hw : 0 ≤ w) (hab : a ≤ b) :
    ∃ R : ℕ, ∀ δ : ℝ, 0 < δ → 4 * (R : ℝ) * |β| ≤ Real.pi * δ ^ 2 →
      Y ^ j * (‖quadIbpC β R‖ / δ ^ (2 * R) * w) * (b - a) ≤ ε := by
  set K : ℝ := Y ^ j * w * (b - a) with hK
  have hK0 : 0 ≤ K := by
    rw [hK]
    exact mul_nonneg (mul_nonneg (pow_nonneg hY0 j) hw) (sub_nonneg.mpr hab)
  obtain ⟨R, hRlt⟩ := exists_pow_lt_of_lt_one (by positivity : 0 < ε / (K + 1))
    (by norm_num : (1 / 2 : ℝ) < 1)
  refine ⟨R, fun δ hδ hR => ?_⟩
  have hd := quadIbpC_div_le β δ hδ R hR
  have hpos : 0 < K + 1 := by linarith
  have h3 : (1 / 2 : ℝ) ^ R * (K + 1) < ε := by
    have := mul_lt_mul_of_pos_right hRlt hpos
    rwa [div_mul_cancel₀ _ hpos.ne'] at this
  have e : Y ^ j * (‖quadIbpC β R‖ / δ ^ (2 * R) * w) * (b - a) =
      K * (‖quadIbpC β R‖ / δ ^ (2 * R)) := by rw [hK]; ring
  rw [e]
  have h4 : K * (‖quadIbpC β R‖ / δ ^ (2 * R)) ≤ K * (1 / 2 : ℝ) ^ R :=
    mul_le_mul_of_nonneg_left hd hK0
  nlinarith [pow_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2) R]

end ThreeTen
end DirichletDivisor
