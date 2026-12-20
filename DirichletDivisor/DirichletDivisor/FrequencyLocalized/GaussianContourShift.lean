module

public import DirichletDivisor.FrequencyLocalized.CubicContourShift

@[expose] public section

set_option linter.style.whitespace false

/-!
# Rotated-contour Gaussian (Hiary Lemmas 5.5 / 5.6, `x`-contour at angle `-π/4`; WP C6)

For the quadratic phase `e(α y - β y²)` the real segment `[0, K]` is deformed to the ray at angle
`-π/4` plus a vertical closing segment.  On the ray `y = r u` with `u = e^{-iπ/4}` we have
`u² = -i`, so the pure Gaussian `e(-β y²)` becomes the real Gaussian `e^{-2πβ r²}`.  The closing
segment is a vertical segment at `Re y = K = R√2/2` and has size at most `1/(4πβK)`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The rotation `u = e^{-iπ/4}`. -/
noncomputable def uRot : ℂ := ⟨Real.sqrt 2 / 2, -(Real.sqrt 2 / 2)⟩

theorem uRot_sq : uRot ^ 2 = -Complex.I := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  apply Complex.ext <;> simp [uRot, pow_two] <;> nlinarith [h2]

/-- The quadratic phase `e(α y - β y²)`. -/
noncomputable def quadPhase (α β : ℝ) (y : ℂ) : ℂ :=
  Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) * y - (β : ℂ) * y ^ 2))

theorem quadPhase_differentiable (α β : ℝ) : Differentiable ℂ (quadPhase α β) := by
  unfold quadPhase
  fun_prop

/-- Ray parametrisation along an arbitrary direction. -/
theorem ray_param_gen (g : ℂ → ℂ) (u : ℂ) (R : ℝ) (hR : R ≠ 0) :
    (∫ t in (0 : ℝ)..1, g (0 + (t : ℂ) * (((R : ℂ) * u) - 0)) * (((R : ℂ) * u) - 0)) =
      u * ∫ r in (0 : ℝ)..R, g ((r : ℂ) * u) := by
  have h1 : ∀ t : ℝ, g (0 + (t : ℂ) * (((R : ℂ) * u) - 0)) * (((R : ℂ) * u) - 0) =
      ((R : ℂ) * u) * g (((R * t : ℝ) : ℂ) * u) := by
    intro t
    have : (0 : ℂ) + (t : ℂ) * (((R : ℂ) * u) - 0) = ((R * t : ℝ) : ℂ) * u := by
      push_cast; ring
    rw [this]; ring
  simp only [h1]
  rw [intervalIntegral.integral_const_mul]
  have h2 := intervalIntegral.integral_comp_mul_left
    (fun r : ℝ => g ((r : ℂ) * u)) (a := 0) (b := 1) hR
  simp only [mul_zero, mul_one] at h2
  rw [h2, Complex.real_smul]
  have hRc : (R : ℂ) ≠ 0 := by exact_mod_cast hR
  push_cast
  field_simp

/-- Decomposition of the real integral into the `-π/4` ray and a closing segment. -/
theorem quad_ray_decomposition (α β K R : ℝ) (hR : R ≠ 0) :
    (∫ y in (0 : ℝ)..K, quadPhase α β (y : ℂ)) =
      uRot * (∫ r in (0 : ℝ)..R, quadPhase α β ((r : ℂ) * uRot)) +
        ∫ t in (0 : ℝ)..1,
          quadPhase α β (((R : ℂ) * uRot) + (t : ℂ) * ((K : ℂ) - ((R : ℂ) * uRot))) *
            ((K : ℂ) - ((R : ℂ) * uRot)) := by
  rw [real_segment_integral_eq_two_segments _ (quadPhase_differentiable α β) K
    ((R : ℂ) * uRot), ray_param_gen _ uRot R hR]

/-- On the ray the pure Gaussian phase is the real Gaussian `e^{-2πβ r²}`. -/
theorem quadPhase_zero_ray (β r : ℝ) :
    quadPhase 0 β ((r : ℂ) * uRot) = ((Real.exp (-(2 * Real.pi * β * r ^ 2)) : ℝ) : ℂ) := by
  unfold quadPhase
  rw [Complex.ofReal_exp]
  congr 1
  push_cast
  linear_combination (-(2 * (Real.pi : ℂ) * (β : ℂ) * (r : ℂ) ^ 2 * Complex.I)) * uRot_sq
    + (2 * (Real.pi : ℂ) * (β : ℂ) * (r : ℂ) ^ 2) * Complex.I_sq

/-- Modulus of the pure Gaussian phase at `a + i s`. -/
theorem quadPhase_zero_norm (β a s : ℝ) :
    ‖quadPhase 0 β (⟨a, s⟩ : ℂ)‖ = Real.exp (4 * Real.pi * β * a * s) := by
  unfold quadPhase
  rw [Complex.norm_exp]
  congr 1
  simp [Complex.mul_re, Complex.mul_im, pow_two]
  ring

/-- Elementary integral `∫₀¹ e^{-c(1-t)} dt ≤ 1/c`. -/
theorem integral_exp_one_sub_le (c : ℝ) (hc : 0 < c) :
    (∫ t in (0 : ℝ)..1, Real.exp (-c * (1 - t))) ≤ 1 / c := by
  have hder : ∀ t : ℝ, HasDerivAt (fun t : ℝ => Real.exp (-c * (1 - t)) / c)
      (Real.exp (-c * (1 - t))) t := by
    intro t
    have h1 : HasDerivAt (fun t : ℝ => -c * (1 - t)) c t := by
      have h := ((hasDerivAt_id' t).const_sub 1).const_mul (-c)
      have e : (-c * -1 : ℝ) = c := by ring
      rw [e] at h
      exact h
    have h2 := h1.exp.div_const c
    convert h2 using 1
    field_simp
  have hcont : Continuous fun t : ℝ => Real.exp (-c * (1 - t)) := by fun_prop
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hder t)
    (hcont.intervalIntegrable _ _)]
  have : Real.exp (-c * (1 - 1)) / c - Real.exp (-c * (1 - 0)) / c =
      (1 - Real.exp (-c)) / c := by
    simp
    ring
  rw [this]
  have hpos := Real.exp_pos (-c)
  rw [div_le_div_iff_of_pos_right hc]
  linarith

/-- **Closing segment bound** for the pure Gaussian at `K = R√2/2`. -/
theorem gaussian_vertical_le (β R : ℝ) (hβ : 0 < β) (hR : 0 < R) :
    ‖∫ t in (0 : ℝ)..1,
        quadPhase 0 β (((R : ℂ) * uRot) + (t : ℂ) *
          (((R * (Real.sqrt 2 / 2) : ℝ) : ℂ) - ((R : ℂ) * uRot))) *
          (((R * (Real.sqrt 2 / 2) : ℝ) : ℂ) - ((R : ℂ) * uRot))‖ ≤
      1 / (4 * Real.pi * β * (R * (Real.sqrt 2 / 2))) := by
  set K : ℝ := R * (Real.sqrt 2 / 2) with hK
  have hKpos : 0 < K := by positivity
  have hpt : ∀ t : ℝ, ((R : ℂ) * uRot) + (t : ℂ) * (((K : ℝ) : ℂ) - ((R : ℂ) * uRot)) =
      (⟨K, K * (t - 1)⟩ : ℂ) := by
    intro t
    apply Complex.ext <;> simp [uRot, hK] <;> ring
  have hdiff : ((K : ℝ) : ℂ) - ((R : ℂ) * uRot) = ((K : ℝ) : ℂ) * Complex.I := by
    apply Complex.ext <;> simp [uRot, hK] <;> ring
  have hnorm : ∀ t : ℝ,
      ‖quadPhase 0 β (((R : ℂ) * uRot) + (t : ℂ) * (((K : ℝ) : ℂ) - ((R : ℂ) * uRot))) *
        (((K : ℝ) : ℂ) - ((R : ℂ) * uRot))‖ =
      K * Real.exp (-(4 * Real.pi * β * K ^ 2) * (1 - t)) := by
    intro t
    rw [hpt t, hdiff, norm_mul, quadPhase_zero_norm, norm_mul, Complex.norm_real,
      Complex.norm_I, mul_one, Real.norm_eq_abs, abs_of_pos hKpos, mul_comm]
    congr 2
    ring
  set c : ℝ := 4 * Real.pi * β * K ^ 2 with hc
  have hcpos : 0 < c := by positivity
  refine (intervalIntegral.norm_integral_le_integral_norm (by norm_num : (0 : ℝ) ≤ 1)).trans ?_
  simp only [hnorm]
  rw [intervalIntegral.integral_const_mul]
  have h := integral_exp_one_sub_le c hcpos
  calc K * ∫ t in (0 : ℝ)..1, Real.exp (-c * (1 - t)) ≤ K * (1 / c) :=
        mul_le_mul_of_nonneg_left h hKpos.le
    _ = 1 / (4 * Real.pi * β * K) := by
        rw [hc]; field_simp

/-- **Rotated Gaussian (Lemma 5.5/5.6 building block).**  The Fresnel-type integral
`∫₀^K e(-β x²) dx` equals `e^{-iπ/4} ∫₀^R e^{-2πβ r²} dr` up to `1/(4πβK)`, `K = R√2/2`. -/
theorem gaussian_rotation (β R : ℝ) (hβ : 0 < β) (hR : 0 < R) :
    ‖(∫ x in (0 : ℝ)..(R * (Real.sqrt 2 / 2)), quadPhase 0 β (x : ℂ)) -
        uRot * (((∫ r in (0 : ℝ)..R, Real.exp (-(2 * Real.pi * β * r ^ 2)) : ℝ)) : ℂ)‖ ≤
      1 / (4 * Real.pi * β * (R * (Real.sqrt 2 / 2))) := by
  have hdec := quad_ray_decomposition 0 β (R * (Real.sqrt 2 / 2)) R hR.ne'
  have hray : (∫ r in (0 : ℝ)..R, quadPhase 0 β ((r : ℂ) * uRot)) =
      (((∫ r in (0 : ℝ)..R, Real.exp (-(2 * Real.pi * β * r ^ 2)) : ℝ)) : ℂ) := by
    rw [← intervalIntegral.integral_ofReal]
    exact intervalIntegral.integral_congr fun r _ => quadPhase_zero_ray β r
  rw [hdec, hray, add_sub_cancel_left]
  exact gaussian_vertical_le β R hβ hR

/-- Modulus of the general quadratic phase at `a + i s`. -/
theorem quadPhase_norm (α β a s : ℝ) :
    ‖quadPhase α β (⟨a, s⟩ : ℂ)‖ =
      Real.exp (-(2 * Real.pi * α * s) + 4 * Real.pi * β * a * s) := by
  unfold quadPhase
  rw [Complex.norm_exp]
  congr 1
  simp [Complex.mul_re, Complex.mul_im, pow_two]
  ring

/-- **Closing segment bound with a linear phase.**  If `α < 2βK` (`K = R√2/2`) the vertical
closing segment has size at most `1/(2π(2βK - α))`. -/
theorem quad_vertical_le (α β R : ℝ) (hβ : 0 < β) (hR : 0 < R)
    (hα : α < 2 * β * (R * (Real.sqrt 2 / 2))) :
    ‖∫ t in (0 : ℝ)..1,
        quadPhase α β (((R : ℂ) * uRot) + (t : ℂ) *
          (((R * (Real.sqrt 2 / 2) : ℝ) : ℂ) - ((R : ℂ) * uRot))) *
          (((R * (Real.sqrt 2 / 2) : ℝ) : ℂ) - ((R : ℂ) * uRot))‖ ≤
      1 / (2 * Real.pi * (2 * β * (R * (Real.sqrt 2 / 2)) - α)) := by
  set K : ℝ := R * (Real.sqrt 2 / 2) with hK
  have hKpos : 0 < K := by positivity
  have hgap : 0 < 2 * β * K - α := by linarith
  have hpt : ∀ t : ℝ, ((R : ℂ) * uRot) + (t : ℂ) * (((K : ℝ) : ℂ) - ((R : ℂ) * uRot)) =
      (⟨K, K * (t - 1)⟩ : ℂ) := by
    intro t
    apply Complex.ext <;> simp [uRot, hK] <;> ring
  have hdiff : ((K : ℝ) : ℂ) - ((R : ℂ) * uRot) = ((K : ℝ) : ℂ) * Complex.I := by
    apply Complex.ext <;> simp [uRot, hK] <;> ring
  have hnorm : ∀ t : ℝ,
      ‖quadPhase α β (((R : ℂ) * uRot) + (t : ℂ) * (((K : ℝ) : ℂ) - ((R : ℂ) * uRot))) *
        (((K : ℝ) : ℂ) - ((R : ℂ) * uRot))‖ =
      K * Real.exp (-(2 * Real.pi * K * (2 * β * K - α)) * (1 - t)) := by
    intro t
    rw [hpt t, hdiff, norm_mul, quadPhase_norm, norm_mul, Complex.norm_real,
      Complex.norm_I, mul_one, Real.norm_eq_abs, abs_of_pos hKpos, mul_comm]
    congr 2
    ring
  set c : ℝ := 2 * Real.pi * K * (2 * β * K - α) with hc
  have hcpos : 0 < c := by positivity
  refine (intervalIntegral.norm_integral_le_integral_norm (by norm_num : (0 : ℝ) ≤ 1)).trans ?_
  simp only [hnorm]
  rw [intervalIntegral.integral_const_mul]
  have h := integral_exp_one_sub_le c hcpos
  calc K * ∫ t in (0 : ℝ)..1, Real.exp (-c * (1 - t)) ≤ K * (1 / c) :=
        mul_le_mul_of_nonneg_left h hKpos.le
    _ = 1 / (2 * Real.pi * (2 * β * K - α)) := by
        rw [hc]; field_simp

/-- **Rotated quadratic phase with linear term.**  For `α < 2βK`, `K = R√2/2`,
`∫₀^K e(αx - βx²) dx` equals `e^{-iπ/4} ∫₀^R e(α r u - β (r u)²) dr` up to
`1/(2π(2βK - α))`. -/
theorem quad_rotation (α β R : ℝ) (hβ : 0 < β) (hR : 0 < R)
    (hα : α < 2 * β * (R * (Real.sqrt 2 / 2))) :
    ‖(∫ x in (0 : ℝ)..(R * (Real.sqrt 2 / 2)), quadPhase α β (x : ℂ)) -
        uRot * ∫ r in (0 : ℝ)..R, quadPhase α β ((r : ℂ) * uRot)‖ ≤
      1 / (2 * Real.pi * (2 * β * (R * (Real.sqrt 2 / 2)) - α)) := by
  have hdec := quad_ray_decomposition α β (R * (Real.sqrt 2 / 2)) R hR.ne'
  rw [hdec, add_sub_cancel_left]
  exact quad_vertical_le α β R hβ hR hα

theorem uRot_norm : ‖uRot‖ = 1 := by
  have h : ‖uRot‖ ^ 2 = 1 := by
    rw [← norm_pow, uRot_sq, norm_neg, Complex.norm_I]
  exact (pow_eq_one_iff_of_nonneg (norm_nonneg _) (by norm_num)).mp h

/-- Modulus of the phase on the ray: `exp(-2πβ r² + π√2 α r)`. -/
theorem quad_ray_norm (α β r : ℝ) :
    ‖quadPhase α β ((r : ℂ) * uRot)‖ =
      Real.exp (-(2 * Real.pi * β * r ^ 2) + Real.pi * Real.sqrt 2 * α * r) := by
  have h2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have hz : ((r : ℂ) * uRot) = (⟨r * (Real.sqrt 2 / 2), -(r * (Real.sqrt 2 / 2))⟩ : ℂ) := by
    apply Complex.ext <;> simp [uRot]
  rw [hz, quadPhase_norm]
  congr 1
  linear_combination (-(Real.pi * β * r ^ 2)) * h2

/-- **Size of the ray integral** (completing the square):
`‖∫₀^R e(α r u - β (r u)²) dr‖ ≤ e^{2πβ m²} √(π/(2πβ))`, `m = π√2 α/(4πβ)`. -/
theorem quad_ray_integral_le (α β R : ℝ) (hβ : 0 < β) (hR : 0 ≤ R) :
    ‖∫ r in (0 : ℝ)..R, quadPhase α β ((r : ℂ) * uRot)‖ ≤
      Real.exp (2 * Real.pi * β * (Real.pi * Real.sqrt 2 * α / (4 * Real.pi * β)) ^ 2) *
        Real.sqrt (Real.pi / (2 * Real.pi * β)) := by
  obtain ⟨m, hm⟩ : ∃ m : ℝ, m = Real.pi * Real.sqrt 2 * α / (4 * Real.pi * β) := ⟨_, rfl⟩
  rw [← hm]
  have hπ : 0 < Real.pi := Real.pi_pos
  have hb : 0 < 2 * Real.pi * β := by positivity
  have hL : Real.pi * Real.sqrt 2 * α = 4 * Real.pi * β * m := by
    rw [hm]; field_simp
  have hint : MeasureTheory.Integrable
      (fun r : ℝ => Real.exp (-(2 * Real.pi * β) * (r - m) ^ 2)) :=
    (integrable_exp_neg_mul_sq hb).comp_sub_right m
  have hI : ∫ r : ℝ, Real.exp (-(2 * Real.pi * β) * (r - m) ^ 2) =
      Real.sqrt (Real.pi / (2 * Real.pi * β)) :=
    (integral_sub_right_eq_self (fun r : ℝ => Real.exp (-(2 * Real.pi * β) * r ^ 2)) m).trans
      (integral_gaussian _)
  refine (intervalIntegral.norm_integral_le_integral_norm hR).trans ?_
  calc (∫ r in (0 : ℝ)..R, ‖quadPhase α β ((r : ℂ) * uRot)‖)
      = ∫ r in (0 : ℝ)..R, Real.exp (2 * Real.pi * β * m ^ 2) *
          Real.exp (-(2 * Real.pi * β) * (r - m) ^ 2) := by
        refine intervalIntegral.integral_congr fun r _ => ?_
        simp only [quad_ray_norm]
        rw [← Real.exp_add]
        congr 1
        linear_combination r * hL
    _ = Real.exp (2 * Real.pi * β * m ^ 2) *
          ∫ r in (0 : ℝ)..R, Real.exp (-(2 * Real.pi * β) * (r - m) ^ 2) :=
        intervalIntegral.integral_const_mul _ _
    _ ≤ Real.exp (2 * Real.pi * β * m ^ 2) *
          ∫ r : ℝ, Real.exp (-(2 * Real.pi * β) * (r - m) ^ 2) := by
        refine mul_le_mul_of_nonneg_left ?_ (Real.exp_pos _).le
        rw [intervalIntegral.integral_of_le hR]
        exact MeasureTheory.setIntegral_le_integral hint
          (Filter.Eventually.of_forall fun r => (Real.exp_pos _).le)
    _ = _ := by rw [hI]

/-- **Lemma 5.5-type bound (large `β`).**  For `α < 2βK`, `K = R√2/2`:
`‖∫₀^K e(αx - βx²) dx‖ ≤ e^{2πβ m²}√(π/(2πβ)) + 1/(2π(2βK-α))`, uniformly in `R`. -/
theorem quad_integral_le (α β R : ℝ) (hβ : 0 < β) (hR : 0 < R)
    (hα : α < 2 * β * (R * (Real.sqrt 2 / 2))) :
    ‖∫ x in (0 : ℝ)..(R * (Real.sqrt 2 / 2)), quadPhase α β (x : ℂ)‖ ≤
      Real.exp (2 * Real.pi * β * (Real.pi * Real.sqrt 2 * α / (4 * Real.pi * β)) ^ 2) *
          Real.sqrt (Real.pi / (2 * Real.pi * β)) +
        1 / (2 * Real.pi * (2 * β * (R * (Real.sqrt 2 / 2)) - α)) := by
  have h1 := quad_rotation α β R hβ hR hα
  have h2 := quad_ray_integral_le α β R hβ hR.le
  set I := ∫ x in (0 : ℝ)..(R * (Real.sqrt 2 / 2)), quadPhase α β (x : ℂ)
  set J := ∫ r in (0 : ℝ)..R, quadPhase α β ((r : ℂ) * uRot)
  have hu : ‖uRot * J‖ = ‖J‖ := by rw [norm_mul, uRot_norm, one_mul]
  have : ‖I‖ ≤ ‖I - uRot * J‖ + ‖uRot * J‖ := by
    have := norm_add_le (I - uRot * J) (uRot * J)
    simpa using this
  linarith

/-! ### Tail segments `[L, L+K]` with `α < 2βL` (Lemma 5.6-type first-derivative bound) -/

/-- The quadratic phase translated to start at `L`. -/
noncomputable def quadShift (α β L : ℝ) (y : ℂ) : ℂ := quadPhase α β ((L : ℂ) + y)

theorem quadShift_differentiable (α β L : ℝ) : Differentiable ℂ (quadShift α β L) :=
  (quadPhase_differentiable α β).comp (by fun_prop : Differentiable ℂ fun y : ℂ => (L : ℂ) + y)

/-- Elementary `∫₀^R e^{-κ r} ≤ 1/κ`. -/
theorem integral_exp_neg_le (κ R : ℝ) (hκ : 0 < κ) (hR : 0 ≤ R) :
    (∫ r in (0 : ℝ)..R, Real.exp (-κ * r)) ≤ 1 / κ := by
  have hder : ∀ r : ℝ, HasDerivAt (fun r : ℝ => -(Real.exp (-κ * r)) / κ)
      (Real.exp (-κ * r)) r := by
    intro r
    have h1 : HasDerivAt (fun r : ℝ => -κ * r) (-κ) r := by
      simpa using (hasDerivAt_id' r).const_mul (-κ)
    have h2 := h1.exp.neg.div_const κ
    convert h2 using 1
    field_simp
  have hcont : Continuous fun r : ℝ => Real.exp (-κ * r) := by fun_prop
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun r _ => hder r)
    (hcont.intervalIntegrable _ _)]
  have : -(Real.exp (-κ * R)) / κ - -(Real.exp (-κ * 0)) / κ =
      (1 - Real.exp (-κ * R)) / κ := by
    simp
    ring
  rw [this]
  have hpos := Real.exp_pos (-κ * R)
  rw [div_le_div_iff_of_pos_right hκ]
  linarith

/-- Modulus on the translated ray. -/
theorem quadShift_ray_norm (α β L r : ℝ) :
    ‖quadShift α β L ((r : ℂ) * uRot)‖ =
      Real.exp (-(Real.sqrt 2 * Real.pi * (2 * β * L - α) * r) - 2 * Real.pi * β * r ^ 2) := by
  have h2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have hz : (L : ℂ) + (r : ℂ) * uRot =
      (⟨L + r * (Real.sqrt 2 / 2), -(r * (Real.sqrt 2 / 2))⟩ : ℂ) := by
    apply Complex.ext <;> simp [uRot]
  unfold quadShift
  rw [hz, quadPhase_norm]
  congr 1
  linear_combination (-(Real.pi * β * r ^ 2)) * h2

/-- Ray part of a tail segment. -/
theorem quadShift_ray_le (α β L R : ℝ) (hβ : 0 < β) (hR : 0 ≤ R) (hg : α < 2 * β * L) :
    ‖∫ r in (0 : ℝ)..R, quadShift α β L ((r : ℂ) * uRot)‖ ≤
      1 / (Real.sqrt 2 * Real.pi * (2 * β * L - α)) := by
  have hκ : 0 < Real.sqrt 2 * Real.pi * (2 * β * L - α) := by
    have : 0 < 2 * β * L - α := by linarith
    positivity
  set κ := Real.sqrt 2 * Real.pi * (2 * β * L - α) with hκdef
  refine (intervalIntegral.norm_integral_le_integral_norm hR).trans ?_
  have hc1 : Continuous fun r : ℝ => Real.exp (-κ * r) := by fun_prop
  have hc2 : Continuous fun r : ℝ =>
      Real.exp (-κ * r - 2 * Real.pi * β * r ^ 2) := by fun_prop
  calc (∫ r in (0 : ℝ)..R, ‖quadShift α β L ((r : ℂ) * uRot)‖)
      = ∫ r in (0 : ℝ)..R, Real.exp (-κ * r - 2 * Real.pi * β * r ^ 2) := by
        refine intervalIntegral.integral_congr fun r _ => ?_
        simp only [quadShift_ray_norm]
        congr 1
        rw [hκdef]; ring
    _ ≤ ∫ r in (0 : ℝ)..R, Real.exp (-κ * r) := by
        refine intervalIntegral.integral_mono_on hR (hc2.intervalIntegrable _ _)
          (hc1.intervalIntegrable _ _) fun r _ => ?_
        refine Real.exp_le_exp.mpr ?_
        nlinarith [sq_nonneg r, Real.pi_pos, mul_pos Real.pi_pos hβ,
          mul_nonneg (mul_pos Real.pi_pos hβ).le (sq_nonneg r)]
    _ ≤ 1 / κ := integral_exp_neg_le κ R hκ hR

/-- Closing segment of a tail segment. -/
theorem quadShift_vertical_le (α β L R : ℝ) (hβ : 0 < β) (hR : 0 < R) (hg : α < 2 * β * L) :
    ‖∫ t in (0 : ℝ)..1,
        quadShift α β L (((R : ℂ) * uRot) + (t : ℂ) *
          (((R * (Real.sqrt 2 / 2) : ℝ) : ℂ) - ((R : ℂ) * uRot))) *
          (((R * (Real.sqrt 2 / 2) : ℝ) : ℂ) - ((R : ℂ) * uRot))‖ ≤
      1 / (2 * Real.pi * (2 * β * L - α)) := by
  set K : ℝ := R * (Real.sqrt 2 / 2) with hK
  have hKpos : 0 < K := by positivity
  have hgap : 0 < 2 * β * L - α := by linarith
  have hgap' : 0 < 2 * β * (L + K) - α := by nlinarith
  have hpt : ∀ t : ℝ, (L : ℂ) + (((R : ℂ) * uRot) + (t : ℂ) *
      (((K : ℝ) : ℂ) - ((R : ℂ) * uRot))) = (⟨L + K, K * (t - 1)⟩ : ℂ) := by
    intro t
    apply Complex.ext <;> simp [uRot, hK] <;> ring
  have hdiff : ((K : ℝ) : ℂ) - ((R : ℂ) * uRot) = ((K : ℝ) : ℂ) * Complex.I := by
    apply Complex.ext <;> simp [uRot, hK] <;> ring
  have hnorm : ∀ t : ℝ,
      ‖quadShift α β L (((R : ℂ) * uRot) + (t : ℂ) * (((K : ℝ) : ℂ) - ((R : ℂ) * uRot))) *
        (((K : ℝ) : ℂ) - ((R : ℂ) * uRot))‖ =
      K * Real.exp (-(2 * Real.pi * K * (2 * β * (L + K) - α)) * (1 - t)) := by
    intro t
    unfold quadShift
    rw [hpt t, hdiff, norm_mul, quadPhase_norm, norm_mul, Complex.norm_real,
      Complex.norm_I, mul_one, Real.norm_eq_abs, abs_of_pos hKpos, mul_comm]
    congr 2
    ring
  set c : ℝ := 2 * Real.pi * K * (2 * β * (L + K) - α) with hc
  have hcpos : 0 < c := by positivity
  refine (intervalIntegral.norm_integral_le_integral_norm (by norm_num : (0 : ℝ) ≤ 1)).trans ?_
  simp only [hnorm]
  rw [intervalIntegral.integral_const_mul]
  have h := integral_exp_one_sub_le c hcpos
  have h1 : K * ∫ t in (0 : ℝ)..1, Real.exp (-c * (1 - t)) ≤ K * (1 / c) :=
    mul_le_mul_of_nonneg_left h hKpos.le
  have h2 : K * (1 / c) = 1 / (2 * Real.pi * (2 * β * (L + K) - α)) := by
    rw [hc]; field_simp
  have h3 : 1 / (2 * Real.pi * (2 * β * (L + K) - α)) ≤ 1 / (2 * Real.pi * (2 * β * L - α)) := by
    apply one_div_le_one_div_of_le (by positivity)
    nlinarith [Real.pi_pos, mul_pos Real.pi_pos (mul_pos hβ hKpos)]
  linarith

/-- **Tail segment bound (first-derivative test by contour rotation).**  If `α < 2βL`, then
for every `R > 0` and `K = R√2/2`,
`‖∫_L^{L+K} e(αx - βx²) dx‖ ≤ 1/(√2 π g) + 1/(2π g)`, `g = 2βL - α`. -/
theorem quad_tail_le (α β L R : ℝ) (hβ : 0 < β) (hR : 0 < R) (hg : α < 2 * β * L) :
    ‖∫ x in L..(L + R * (Real.sqrt 2 / 2)), quadPhase α β (x : ℂ)‖ ≤
      1 / (Real.sqrt 2 * Real.pi * (2 * β * L - α)) + 1 / (2 * Real.pi * (2 * β * L - α)) := by
  have hshift : (∫ x in L..(L + R * (Real.sqrt 2 / 2)), quadPhase α β (x : ℂ)) =
      ∫ y in (0 : ℝ)..(R * (Real.sqrt 2 / 2)), quadShift α β L (y : ℂ) := by
    have := intervalIntegral.integral_comp_add_left
      (fun x : ℝ => quadPhase α β (x : ℂ)) (a := 0) (b := R * (Real.sqrt 2 / 2)) L
    simp only [add_zero] at this
    rw [← this]
    refine intervalIntegral.integral_congr fun y _ => ?_
    simp [quadShift]
  rw [hshift]
  have hdec := real_segment_integral_eq_two_segments (quadShift α β L)
    (quadShift_differentiable α β L) (R * (Real.sqrt 2 / 2)) ((R : ℂ) * uRot)
  rw [hdec, ray_param_gen _ uRot R hR.ne']
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul, uRot_norm, one_mul]
  have h1 := quadShift_ray_le α β L R hβ hR.le hg
  have h2 := quadShift_vertical_le α β L R hβ hR hg
  simp only [sub_zero, zero_add] at *
  linarith

/-- **Tail bound on an arbitrary interval.**  If `α < 2βa` and `a ≤ b`, then
`‖∫_a^b e(αx - βx²) dx‖ ≤ 1/(√2 π g) + 1/(2π g)` with `g = 2βa - α`. -/
theorem quad_interval_le (α β a b : ℝ) (hβ : 0 < β) (hab : a ≤ b) (hg : α < 2 * β * a) :
    ‖∫ x in a..b, quadPhase α β (x : ℂ)‖ ≤
      1 / (Real.sqrt 2 * Real.pi * (2 * β * a - α)) + 1 / (2 * Real.pi * (2 * β * a - α)) := by
  have hgap : 0 < 2 * β * a - α := by linarith
  have hs : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  rcases hab.eq_or_lt with h | h
  · subst h
    simp only [intervalIntegral.integral_same, norm_zero]
    positivity
  · set R : ℝ := (b - a) * 2 / Real.sqrt 2 with hRdef
    have hR : 0 < R := by
      rw [hRdef]; apply div_pos _ hs; linarith
    have hK : R * (Real.sqrt 2 / 2) = b - a := by
      rw [hRdef]; field_simp
    have := quad_tail_le α β a R hβ hR hg
    rw [hK, show a + (b - a) = b by ring] at this
    exact this

end ThreeTen
end DirichletDivisor
