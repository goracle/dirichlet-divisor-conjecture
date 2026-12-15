module
public import DirichletDivisor.FrequencyLocalized.FourierB2
public import DirichletDivisor.ThreeTen.BoxSpline

@[expose] public section
set_option linter.style.whitespace false

/-!
# The box-spline multiplier `ψ̂ = sinc^r`

`oscS_fourier_symm` (`FourierB2.lean`) writes the oscillatory part with the multiplier
`ψ̂(ξ) = ∫ cos(2πξt) dψ`, for any `ψ` with vanishing sine moments.  For the box spline:

* `cosM_conv`, `sinM_conv` : cosine/sine moments of a convolution (angle addition);
* `cosM_unifH`, `sinM_unifH` : `∫ cos(ct) dU_h = sin(ch)/(ch)`, `∫ sin(ct) dU_h = 0`;
* `sinM_boxSpline`, `cosM_boxSpline` : sine moments vanish; `ψ̂ = (sin(ch)/(ch))^r`;
* `abs_cosM_unifH_le` : `|sin(ch)/(ch)| ≤ 1/(|c| h)` — the `r`-th power decay used for the
  dual tail;
* `oscS_boxSpline` : (3.2) for the box spline, unconditionally.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory Real

/-- Cosine moment `∫ cos(c t) dψ`. -/
noncomputable def cosM (ψ : Measure ℝ) (c : ℝ) : ℝ := ∫ t, Real.cos (c * t) ∂ψ

/-- Sine moment `∫ sin(c t) dψ`. -/
noncomputable def sinM (ψ : Measure ℝ) (c : ℝ) : ℝ := ∫ t, Real.sin (c * t) ∂ψ

theorem integrable_cos_affine (ψ : Measure ℝ) [IsFiniteMeasure ψ] (θ c : ℝ) :
    Integrable (fun t : ℝ => Real.cos (θ + c * t)) ψ :=
  Integrable.of_bound
    (by fun_prop : Continuous fun t : ℝ => Real.cos (θ + c * t)).aestronglyMeasurable
    1 (ae_of_all _ (fun t => by
      rw [Real.norm_eq_abs]
      exact Real.abs_cos_le_one _))

theorem integrable_sin_affine (ψ : Measure ℝ) [IsFiniteMeasure ψ] (θ c : ℝ) :
    Integrable (fun t : ℝ => Real.sin (θ + c * t)) ψ :=
  Integrable.of_bound
    (by fun_prop : Continuous fun t : ℝ => Real.sin (θ + c * t)).aestronglyMeasurable
    1 (ae_of_all _ (fun t => by
      rw [Real.norm_eq_abs]
      exact Real.abs_sin_le_one _))

theorem integrable_cos_mul (ψ : Measure ℝ) [IsFiniteMeasure ψ] (c : ℝ) :
    Integrable (fun t : ℝ => Real.cos (c * t)) ψ := by
  simpa using integrable_cos_affine ψ 0 c

theorem integrable_sin_mul (ψ : Measure ℝ) [IsFiniteMeasure ψ] (c : ℝ) :
    Integrable (fun t : ℝ => Real.sin (c * t)) ψ := by
  simpa using integrable_sin_affine ψ 0 c

/-- `∫ cos(θ + ct) dψ = cos θ · C(c) − sin θ · S(c)`. -/
theorem integral_cos_affine (ψ : Measure ℝ) [IsFiniteMeasure ψ] (θ c : ℝ) :
    ∫ t, Real.cos (θ + c * t) ∂ψ = Real.cos θ * cosM ψ c - Real.sin θ * sinM ψ c := by
  have hfun : (fun t : ℝ => Real.cos (θ + c * t))
      = fun t : ℝ => Real.cos θ * Real.cos (c * t) - Real.sin θ * Real.sin (c * t) := by
    funext t
    exact Real.cos_add _ _
  rw [hfun, integral_sub ((integrable_cos_mul ψ c).const_mul _)
    ((integrable_sin_mul ψ c).const_mul _), integral_const_mul, integral_const_mul]
  rfl

/-- `∫ sin(θ + ct) dψ = sin θ · C(c) + cos θ · S(c)`. -/
theorem integral_sin_affine (ψ : Measure ℝ) [IsFiniteMeasure ψ] (θ c : ℝ) :
    ∫ t, Real.sin (θ + c * t) ∂ψ = Real.sin θ * cosM ψ c + Real.cos θ * sinM ψ c := by
  have hfun : (fun t : ℝ => Real.sin (θ + c * t))
      = fun t : ℝ => Real.sin θ * Real.cos (c * t) + Real.cos θ * Real.sin (c * t) := by
    funext t
    exact Real.sin_add _ _
  rw [hfun, integral_add ((integrable_cos_mul ψ c).const_mul _)
    ((integrable_sin_mul ψ c).const_mul _), integral_const_mul, integral_const_mul]
  rfl

/-! ## Convolution -/

theorem cosM_conv (μ ν : Measure ℝ) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    (c : ℝ) : cosM (Measure.conv μ ν) c = cosM μ c * cosM ν c - sinM μ c * sinM ν c := by
  have hin : ∀ x : ℝ, ∫ y, Real.cos (c * (x + y)) ∂ν
      = Real.cos (c * x) * cosM ν c - Real.sin (c * x) * sinM ν c := by
    intro x
    simp_rw [mul_add]
    exact integral_cos_affine ν (c * x) c
  unfold cosM
  rw [integral_conv (integrable_cos_mul (Measure.conv μ ν) c)]
  simp only [hin]
  rw [integral_sub ((integrable_cos_mul μ c).mul_const _) ((integrable_sin_mul μ c).mul_const _),
    integral_mul_const, integral_mul_const]
  rfl

theorem sinM_conv (μ ν : Measure ℝ) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    (c : ℝ) : sinM (Measure.conv μ ν) c = sinM μ c * cosM ν c + cosM μ c * sinM ν c := by
  have hin : ∀ x : ℝ, ∫ y, Real.sin (c * (x + y)) ∂ν
      = Real.sin (c * x) * cosM ν c + Real.cos (c * x) * sinM ν c := by
    intro x
    simp_rw [mul_add]
    exact integral_sin_affine ν (c * x) c
  unfold sinM
  rw [integral_conv (integrable_sin_mul (Measure.conv μ ν) c)]
  simp only [hin]
  rw [integral_add ((integrable_sin_mul μ c).mul_const _) ((integrable_cos_mul μ c).mul_const _),
    integral_mul_const, integral_mul_const]
  rfl

/-! ## The uniform law -/

theorem unifH_integral_eq {h : ℝ} (hh : 0 < h) (f : ℝ → ℝ) :
    ∫ t, f t ∂(unifH h) = (2 * h)⁻¹ * ∫ t in (-h)..h, f t := by
  have hvol : volume (Set.Icc (-h) h) = ENNReal.ofReal (h - -h) := Real.volume_Icc
  show ∫ t, f t ∂((volume (Set.Icc (-h) h))⁻¹ • volume.restrict (Set.Icc (-h) h)) = _
  rw [integral_smul_measure, integral_Icc_eq_integral_Ioc,
    ← intervalIntegral.integral_of_le (by linarith : -h ≤ h), hvol,
    ENNReal.toReal_inv, ENNReal.toReal_ofReal (by linarith), smul_eq_mul,
    show h - -h = 2 * h by ring]

theorem sinM_unifH {h : ℝ} (hh : 0 < h) (c : ℝ) : sinM (unifH h) c = 0 := by
  unfold sinM
  rw [unifH_integral_eq hh]
  rcases eq_or_ne c 0 with hc | hc
  · simp [hc]
  · rw [intervalIntegral.integral_comp_mul_left Real.sin hc, integral_sin, mul_neg,
      Real.cos_neg]
    simp

theorem cosM_unifH {h : ℝ} (hh : 0 < h) {c : ℝ} (hc : c ≠ 0) :
    cosM (unifH h) c = Real.sin (c * h) / (c * h) := by
  unfold cosM
  rw [unifH_integral_eq hh, intervalIntegral.integral_comp_mul_left Real.cos hc, integral_cos,
    mul_neg, Real.sin_neg, smul_eq_mul]
  have hh' : h ≠ 0 := hh.ne'
  first
    | (field_simp; ring)
    | field_simp

theorem cosM_zero (ψ : Measure ℝ) [IsProbabilityMeasure ψ] : cosM ψ 0 = 1 := by
  simp [cosM]

/-- `|sin(ch)/(ch)| ≤ 1/(|c| h)`. -/
theorem abs_cosM_unifH_le {h : ℝ} (hh : 0 < h) {c : ℝ} (hc : c ≠ 0) :
    |cosM (unifH h) c| ≤ 1 / (|c| * h) := by
  rw [cosM_unifH hh hc, abs_div, abs_mul, abs_of_pos hh]
  exact div_le_div_of_nonneg_right (Real.abs_sin_le_one _)
    (mul_pos (abs_pos.mpr hc) hh).le

theorem abs_cosM_le_one (ψ : Measure ℝ) [IsProbabilityMeasure ψ] (c : ℝ) :
    |cosM ψ c| ≤ 1 := by
  unfold cosM
  calc |∫ t, Real.cos (c * t) ∂ψ| ≤ ∫ t, |Real.cos (c * t)| ∂ψ :=
        abs_integral_le_integral_abs
    _ ≤ ∫ _t, (1 : ℝ) ∂ψ :=
        integral_mono (integrable_cos_mul ψ c).abs (integrable_const _)
          (fun t => Real.abs_cos_le_one _)
    _ = 1 := by simp

/-! ## The box spline -/

instance boxSpline_prob {h : ℝ} [Fact (0 < h)] (r : ℕ) : IsProbabilityMeasure (boxSpline h r) :=
  (compactMeanZero_boxSpline (Fact.out) r).prob

theorem sinM_boxSpline {h : ℝ} (hh : 0 < h) (r : ℕ) (c : ℝ) : sinM (boxSpline h r) c = 0 := by
  haveI : Fact (0 < h) := ⟨hh⟩
  haveI : IsProbabilityMeasure (unifH h) := (compactMeanZero_unifH hh).prob
  induction r with
  | zero =>
    show ∫ t, Real.sin (c * t) ∂(Measure.dirac (0 : ℝ)) = 0
    rw [integral_dirac]
    simp
  | succ r ih =>
    show sinM (Measure.conv (boxSpline h r) (unifH h)) c = 0
    rw [sinM_conv, ih, sinM_unifH hh]
    ring

/-- **`ψ̂ = sinc^r`.**  The cosine moments of the box spline are the `r`-th power of the
uniform law's. -/
theorem cosM_boxSpline {h : ℝ} (hh : 0 < h) (r : ℕ) (c : ℝ) :
    cosM (boxSpline h r) c = cosM (unifH h) c ^ r := by
  haveI : Fact (0 < h) := ⟨hh⟩
  haveI : IsProbabilityMeasure (unifH h) := (compactMeanZero_unifH hh).prob
  induction r with
  | zero =>
    show ∫ t, Real.cos (c * t) ∂(Measure.dirac (0 : ℝ)) = cosM (unifH h) c ^ 0
    rw [integral_dirac]
    simp
  | succ r ih =>
    show cosM (Measure.conv (boxSpline h r) (unifH h)) c = cosM (unifH h) c ^ (r + 1)
    rw [cosM_conv, ih, sinM_boxSpline hh r c, pow_succ]
    ring

/-- `cosHat` of the box spline. -/
theorem cosHat_boxSpline {h : ℝ} (hh : 0 < h) (r : ℕ) (ξ : ℝ) :
    cosHat (boxSpline h r) ξ = cosM (unifH h) (2 * π * ξ) ^ r :=
  cosM_boxSpline hh r (2 * π * ξ)

/-- **(3.2) for the box spline.**  For `r h ≤ N`:
`Osc = -(1/(2π²)) Σ_{a≤Y} a Σ_n cos(2πnN/a) sinc(2πnh/a)^r / n²`. -/
theorem oscS_boxSpline {h : ℝ} (hh : 0 < h) (r : ℕ) (N : ℝ) (hN : (r : ℝ) * h ≤ N) (Y : ℕ) :
    oscS (boxSpline h r) N Y = -(1 / (2 * π ^ 2)) * ∑ a ∈ Finset.Ioc 0 Y, (a : ℝ) *
      ∑' n : ℕ, 1 / (n : ℝ) ^ 2
        * (Real.cos (2 * π * n * N / a) * cosM (unifH h) (2 * π * (n / a)) ^ r) := by
  rw [oscS_fourier_symm (compactMeanZero_boxSpline hh r) (sinM_boxSpline hh r) N hN Y]
  congr 1
  refine Finset.sum_congr rfl (fun a _ => ?_)
  congr 1
  refine tsum_congr (fun n => ?_)
  rw [cosHat_boxSpline hh r]

end ThreeTen
end DirichletDivisor
