module

public import DirichletDivisor.FrequencyLocalized.CubicLemma53

@[expose] public section

set_option linter.style.whitespace false

/-!
# Contour shift for the cubic `y`-integral (Hiary Lemma 5.4, first step; WP C6)

For an entire integrand `g`, the integral over the real segment `[0, K]` equals the integral along
the two-segment path `0 → p → K` for any `p : ℂ` (Cauchy for the triangle `0, p, K`), proved from a
primitive on a large disc and the fundamental theorem of calculus along straight segments.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- An entire function has a primitive on every disc about `0`. -/
theorem entire_primitive_ball (g : ℂ → ℂ) (hg : Differentiable ℂ g) (R : ℝ) :
    ∃ G : ℂ → ℂ, ∀ z ∈ Metric.ball (0 : ℂ) R, HasDerivAt G (g z) z := by
  first
    | exact hg.differentiableOn.isExactOn_ball
    | exact Complex.DifferentiableOn.isExactOn_ball hg.differentiableOn
    | exact (hg.differentiableOn.isConservativeOn).isExactOn_ball hg.continuous.continuousOn
    | exact Complex.IsConservativeOn.isExactOn_ball hg.differentiableOn.isConservativeOn
        hg.continuous.continuousOn

/-- FTC along a straight segment inside a disc carrying a primitive. -/
theorem segment_integral_eq_primitive_sub (g G : ℂ → ℂ) (hgc : Continuous g) (R : ℝ)
    (hG : ∀ z ∈ Metric.ball (0 : ℂ) R, HasDerivAt G (g z) z) (a b : ℂ)
    (ha : ‖a‖ < R) (hb : ‖b‖ < R) :
    ∫ t in (0 : ℝ)..1, g (a + (t : ℂ) * (b - a)) * (b - a) = G b - G a := by
  have hmem : ∀ t ∈ Set.uIcc (0 : ℝ) 1, a + (t : ℂ) * (b - a) ∈ Metric.ball (0 : ℂ) R := by
    intro t ht
    rw [Set.uIcc_of_le zero_le_one] at ht
    obtain ⟨h0, h1⟩ := ht
    rw [mem_ball_zero_iff]
    have : a + (t : ℂ) * (b - a) = (1 - (t : ℂ)) * a + (t : ℂ) * b := by ring
    rw [this]
    calc ‖(1 - (t : ℂ)) * a + (t : ℂ) * b‖ ≤ ‖(1 - (t : ℂ)) * a‖ + ‖(t : ℂ) * b‖ := norm_add_le _ _
      _ = (1 - t) * ‖a‖ + t * ‖b‖ := by
        rw [norm_mul, norm_mul]
        have e1 : ‖(1 - (t : ℂ))‖ = 1 - t := by
          have : (1 - (t : ℂ)) = ((1 - t : ℝ) : ℂ) := by push_cast; ring
          rw [this, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (by linarith)]
        have e2 : ‖(t : ℂ)‖ = t := by
          rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg h0]
        rw [e1, e2]
      _ < R := by
        have hm : max ‖a‖ ‖b‖ < R := max_lt ha hb
        have ha' := le_max_left ‖a‖ ‖b‖
        have hb' := le_max_right ‖a‖ ‖b‖
        nlinarith [mul_nonneg (sub_nonneg.2 h1) (sub_nonneg.2 ha'),
          mul_nonneg h0 (sub_nonneg.2 hb')]
  have hder : ∀ t ∈ Set.uIcc (0 : ℝ) 1,
      HasDerivAt (fun s : ℝ => G (a + (s : ℂ) * (b - a)))
        (g (a + (t : ℂ) * (b - a)) * (b - a)) t := by
    intro t ht
    have h1 : HasDerivAt (fun s : ℝ => a + (s : ℂ) * (b - a)) (b - a) t := by
      have := ((hasDerivAt_id t).ofReal_comp).mul_const (b - a)
      simpa using this.const_add a
    have h2 := (hG _ (hmem t ht)).scomp t h1
    simpa [Function.comp_def, mul_comm] using h2
  have hint : IntervalIntegrable (fun t : ℝ => g (a + (t : ℂ) * (b - a)) * (b - a))
      MeasureTheory.volume 0 1 := by
    apply Continuous.intervalIntegrable
    have := hgc
    fun_prop
  rw [integral_eq_sub_of_hasDerivAt hder hint]
  simp

/-- **Triangle contour shift.**  For entire `g`, `∫_0^K g` equals the integral over the path
`0 → p → K` (both segments parametrised on `[0,1]`). -/
theorem real_segment_integral_eq_two_segments (g : ℂ → ℂ) (hg : Differentiable ℂ g) (K : ℝ)
    (p : ℂ) :
    (∫ y in (0 : ℝ)..K, g y) =
      (∫ t in (0 : ℝ)..1, g (0 + (t : ℂ) * (p - 0)) * (p - 0)) +
        ∫ t in (0 : ℝ)..1, g (p + (t : ℂ) * ((K : ℂ) - p)) * ((K : ℂ) - p) := by
  obtain ⟨G, hG⟩ := entire_primitive_ball g hg (‖p‖ + |K| + 1)
  have hp : ‖p‖ < ‖p‖ + |K| + 1 := by linarith [abs_nonneg K]
  have hK : ‖(K : ℂ)‖ < ‖p‖ + |K| + 1 := by
    rw [Complex.norm_real, Real.norm_eq_abs]; linarith [norm_nonneg p]
  have h0 : ‖(0 : ℂ)‖ < ‖p‖ + |K| + 1 := by
    rw [norm_zero]; linarith [norm_nonneg p, abs_nonneg K]
  rw [segment_integral_eq_primitive_sub g G hg.continuous _ hG 0 p h0 hp,
    segment_integral_eq_primitive_sub g G hg.continuous _ hG p K hp hK]
  have hreal : ∫ y in (0 : ℝ)..K, g y = G K - G 0 := by
    have hder : ∀ y ∈ Set.uIcc (0 : ℝ) K, HasDerivAt (fun s : ℝ => G (s : ℂ)) (g y) y := by
      intro y hy
      have hy' : ‖(y : ℂ)‖ < ‖p‖ + |K| + 1 := by
        rw [Complex.norm_real, Real.norm_eq_abs]
        have : |y| ≤ |K| := by
          rcases Set.mem_uIcc.1 hy with ⟨h1, h2⟩ | ⟨h1, h2⟩
          · exact abs_le.2 ⟨by linarith [abs_nonneg K], by linarith [le_abs_self K]⟩
          · exact abs_le.2 ⟨by linarith [neg_abs_le K], by linarith [abs_nonneg K]⟩
        linarith [norm_nonneg p]
      exact ((hG _ (mem_ball_zero_iff.2 hy')).comp_ofReal)
    have hint : IntervalIntegrable (fun y : ℝ => g y) MeasureTheory.volume 0 K :=
      (hg.continuous.comp Complex.continuous_ofReal).intervalIntegrable _ _
    rw [integral_eq_sub_of_hasDerivAt hder hint]
    simp
  rw [hreal]
  ring

/-- The cubic phase integrand `y ↦ y^j e(c y^3 - x y)` is entire. -/
theorem cubic_integrand_differentiable (j : ℕ) (c x : ℝ) :
    Differentiable ℂ (fun y : ℂ => y ^ j *
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * y ^ 3 - (x : ℂ) * y))) := by
  fun_prop

/-- **Cubic contour shift** (Lemma 5.4, step 1). -/
theorem cubic_contour_shift (j : ℕ) (c x K : ℝ) (p : ℂ) :
    (∫ y in (0 : ℝ)..K, (y : ℂ) ^ j *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 - (x : ℂ) * y))) =
      (∫ t in (0 : ℝ)..1,
        ((0 + (t : ℂ) * (p - 0)) ^ j *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c : ℂ) * (0 + (t : ℂ) * (p - 0)) ^ 3 - (x : ℂ) * (0 + (t : ℂ) * (p - 0))))) *
          (p - 0)) +
        ∫ t in (0 : ℝ)..1,
          ((p + (t : ℂ) * ((K : ℂ) - p)) ^ j *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
              ((c : ℂ) * (p + (t : ℂ) * ((K : ℂ) - p)) ^ 3 -
                (x : ℂ) * (p + (t : ℂ) * ((K : ℂ) - p))))) * ((K : ℂ) - p) :=
  real_segment_integral_eq_two_segments _ (cubic_integrand_differentiable j c x) K p

/-! ### Decay on the ray at angle `-π/6` -/

/-- `ω = e^{-iπ/6} = √3/2 - i/2`. -/
noncomputable def omega6 : ℂ := ⟨Real.sqrt 3 / 2, -1 / 2⟩

theorem omega6_norm : ‖omega6‖ = 1 := by
  have h3 : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have hn : Complex.normSq omega6 = 1 := by
    simp only [Complex.normSq_apply, omega6]
    nlinarith [h3]
  have h2 : ‖omega6‖ ^ 2 = 1 := by rw [Complex.sq_norm]; exact hn
  exact (pow_eq_one_iff_of_nonneg (norm_nonneg _) (by norm_num)).1 h2

theorem omega6_cube : omega6 ^ 3 = -Complex.I := by
  have h3 : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  apply Complex.ext
  · simp [pow_succ, omega6, Complex.mul_re, Complex.mul_im]
    first
      | linear_combination (Real.sqrt 3 / 8) * h3
      | nlinarith [h3, Real.sqrt_nonneg 3]
  · simp [pow_succ, omega6, Complex.mul_re, Complex.mul_im]
    nlinarith [h3]

/-- On the ray `y = r ω`, the cubic integrand has modulus `r^j exp(2π c r³ - π x r)`. -/
theorem ray_cubic_norm (j : ℕ) (c x r : ℝ) (hr : 0 ≤ r) :
    ‖((r : ℂ) * omega6) ^ j * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        ((c : ℂ) * ((r : ℂ) * omega6) ^ 3 - (x : ℂ) * ((r : ℂ) * omega6)))‖ =
      r ^ j * Real.exp (2 * Real.pi * c * r ^ 3 - Real.pi * x * r) := by
  rw [norm_mul, norm_pow, norm_mul, Complex.norm_real, omega6_norm, mul_one,
    Real.norm_eq_abs, abs_of_nonneg hr, Complex.norm_exp]
  congr 2
  have hre : ((r : ℂ) ^ 3).re = r ^ 3 := by
    rw [← Complex.ofReal_pow]; exact Complex.ofReal_re _
  rw [mul_pow, omega6_cube]
  simp [omega6, Complex.mul_re, Complex.mul_im, hre]
  ring_nf

/-- Exponential decay on the ray when `x ≥ 1/4` and `|c| r² ≤ 1/36`. -/
theorem ray_cubic_norm_le (j : ℕ) (c x r : ℝ) (hr : 0 ≤ r) (hx : 1 / 4 ≤ x)
    (hc : |c| * r ^ 2 ≤ 1 / 36) :
    ‖((r : ℂ) * omega6) ^ j * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        ((c : ℂ) * ((r : ℂ) * omega6) ^ 3 - (x : ℂ) * ((r : ℂ) * omega6)))‖ ≤
      r ^ j * Real.exp (-(r / 2)) := by
  rw [ray_cubic_norm j c x r hr]
  refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (pow_nonneg hr j)
  have hpi := Real.pi_gt_three
  have h1 : c * r ^ 3 ≤ r / 36 := by
    have : c * r ^ 3 ≤ |c| * r ^ 2 * r := by
      calc c * r ^ 3 ≤ |c| * r ^ 3 := mul_le_mul_of_nonneg_right (le_abs_self c) (by positivity)
        _ = |c| * r ^ 2 * r := by ring
    nlinarith [mul_le_mul_of_nonneg_right hc hr]
  nlinarith [mul_le_mul_of_nonneg_left h1 (by positivity : (0 : ℝ) ≤ 2 * Real.pi),
    mul_le_mul_of_nonneg_left hx (by positivity : (0 : ℝ) ≤ Real.pi * r), Real.pi_pos,
    mul_nonneg Real.pi_pos.le hr]

/-- `r^j e^{-r/2} ≤ 4^j j! e^{-r/4}`. -/
theorem pow_mul_exp_neg_half_le (j : ℕ) (r : ℝ) (hr : 0 ≤ r) :
    r ^ j * Real.exp (-(r / 2)) ≤ 4 ^ j * (j.factorial : ℝ) * Real.exp (-(r / 4)) := by
  have h := Real.pow_div_factorial_le_exp (r / 4) (by positivity) j
  have hf : (0 : ℝ) < (j.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos j
  have h1 : r ^ j ≤ 4 ^ j * (j.factorial : ℝ) * Real.exp (r / 4) := by
    rw [div_pow, div_le_iff₀ hf] at h
    have : r ^ j = 4 ^ j * ((r / 4) ^ j) := by rw [div_pow]; field_simp
    rw [this]
    calc 4 ^ j * (r / 4) ^ j ≤ 4 ^ j * (Real.exp (r / 4) * (j.factorial : ℝ)) :=
          mul_le_mul_of_nonneg_left (by simpa [div_pow] using h) (by positivity)
      _ = 4 ^ j * (j.factorial : ℝ) * Real.exp (r / 4) := by ring
  calc r ^ j * Real.exp (-(r / 2))
      ≤ (4 ^ j * (j.factorial : ℝ) * Real.exp (r / 4)) * Real.exp (-(r / 2)) :=
        mul_le_mul_of_nonneg_right h1 (Real.exp_pos _).le
    _ = 4 ^ j * (j.factorial : ℝ) * Real.exp (-(r / 4)) := by
        rw [mul_assoc, ← Real.exp_add]
        congr 2
        ring

/-- **Tail of the ray integral.**  For `x ≥ 1/4` and `|c| R² ≤ 1/36`, the part of the ray integral
beyond `r = T` is at most `4^(j+1) j! e^{-T/4}`. -/
theorem ray_tail_integral_le (j : ℕ) (c x T R : ℝ) (hT : 0 ≤ T) (hTR : T ≤ R)
    (hx : 1 / 4 ≤ x) (hc : |c| * R ^ 2 ≤ 1 / 36) :
    ‖∫ r in T..R, ((r : ℂ) * omega6) ^ j * Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        ((c : ℂ) * ((r : ℂ) * omega6) ^ 3 - (x : ℂ) * ((r : ℂ) * omega6)))‖ ≤
      4 ^ (j + 1) * (j.factorial : ℝ) * Real.exp (-(T / 4)) := by
  have hcont : Continuous fun r : ℝ => ((r : ℂ) * omega6) ^ j *
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        ((c : ℂ) * ((r : ℂ) * omega6) ^ 3 - (x : ℂ) * ((r : ℂ) * omega6))) := by
    fun_prop
  have hpt : ∀ r ∈ Set.Icc T R, ‖((r : ℂ) * omega6) ^ j * Complex.exp (2 * (Real.pi : ℂ) *
      Complex.I * ((c : ℂ) * ((r : ℂ) * omega6) ^ 3 - (x : ℂ) * ((r : ℂ) * omega6)))‖ ≤
      4 ^ j * (j.factorial : ℝ) * Real.exp (-(r / 4)) := by
    intro r hr
    have hr0 : 0 ≤ r := hT.trans hr.1
    have hcr : |c| * r ^ 2 ≤ 1 / 36 := by
      refine le_trans (mul_le_mul_of_nonneg_left ?_ (abs_nonneg c)) hc
      exact pow_le_pow_left₀ hr0 hr.2 2
    exact (ray_cubic_norm_le j c x r hr0 hx hcr).trans (pow_mul_exp_neg_half_le j r hr0)
  have hderiv : ∀ r ∈ Set.uIcc T R,
      HasDerivAt (fun r : ℝ => -4 * Real.exp (-(r / 4))) (Real.exp (-(r / 4))) r := by
    intro r _
    have h1 : HasDerivAt (fun r : ℝ => -(r / 4)) (-(1 / 4)) r :=
      ((hasDerivAt_id r).div_const 4).neg
    have h2 := (h1.exp).const_mul (-4)
    convert h2 using 1
    ring
  have hint : IntervalIntegrable (fun r : ℝ => Real.exp (-(r / 4))) MeasureTheory.volume T R :=
    (by fun_prop : Continuous fun r : ℝ => Real.exp (-(r / 4))).intervalIntegrable _ _
  have hI : ∫ r in T..R, Real.exp (-(r / 4)) = -4 * Real.exp (-(R / 4)) - -4 * Real.exp (-(T / 4)) :=
    integral_eq_sub_of_hasDerivAt hderiv hint
  have hK : 0 ≤ 4 ^ j * (j.factorial : ℝ) := by positivity
  calc _ ≤ ∫ r in T..R, ‖((r : ℂ) * omega6) ^ j * Complex.exp (2 * (Real.pi : ℂ) *
        Complex.I * ((c : ℂ) * ((r : ℂ) * omega6) ^ 3 - (x : ℂ) * ((r : ℂ) * omega6)))‖ :=
        intervalIntegral.norm_integral_le_integral_norm hTR
    _ ≤ ∫ r in T..R, 4 ^ j * (j.factorial : ℝ) * Real.exp (-(r / 4)) := by
        refine intervalIntegral.integral_mono_on hTR ?_ (hint.const_mul _) fun r hr => hpt r hr
        exact hcont.norm.intervalIntegrable _ _
    _ = 4 ^ j * (j.factorial : ℝ) * (-4 * Real.exp (-(R / 4)) - -4 * Real.exp (-(T / 4))) := by
        rw [intervalIntegral.integral_const_mul, hI]
    _ ≤ 4 ^ (j + 1) * (j.factorial : ℝ) * Real.exp (-(T / 4)) := by
        have hR := (Real.exp_pos (-(R / 4))).le
        have : 4 ^ (j + 1) = 4 ^ j * (4 : ℝ) := by ring
        rw [this]
        nlinarith [mul_nonneg hK hR, Real.exp_pos (-(T / 4))]

/-! ### Ray reparametrisation and decomposition (Lemma 5.4, step 2) -/

/-- The cubic phase integrand `y ↦ y^j e(c y^3 - x y)`. -/
noncomputable def cubicPhaseIntegrand (j : ℕ) (c x : ℝ) (y : ℂ) : ℂ :=
  y ^ j * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * y ^ 3 - (x : ℂ) * y))

theorem cubicPhaseIntegrand_differentiable (j : ℕ) (c x : ℝ) :
    Differentiable ℂ (cubicPhaseIntegrand j c x) :=
  cubic_integrand_differentiable j c x

theorem cubicPhaseIntegrand_continuous (j : ℕ) (c x : ℝ) : Continuous (cubicPhaseIntegrand j c x) :=
  (cubicPhaseIntegrand_differentiable j c x).continuous

/-- Reparametrising the segment `0 → R ω` by `r = R t`. -/
theorem ray_param (g : ℂ → ℂ) (R : ℝ) (hR : R ≠ 0) :
    (∫ t in (0 : ℝ)..1, g (0 + (t : ℂ) * (((R : ℂ) * omega6) - 0)) * (((R : ℂ) * omega6) - 0)) =
      omega6 * ∫ r in (0 : ℝ)..R, g ((r : ℂ) * omega6) := by
  have h1 : ∀ t : ℝ, g (0 + (t : ℂ) * (((R : ℂ) * omega6) - 0)) * (((R : ℂ) * omega6) - 0) =
      ((R : ℂ) * omega6) * g (((R * t : ℝ) : ℂ) * omega6) := by
    intro t
    have : (0 : ℂ) + (t : ℂ) * (((R : ℂ) * omega6) - 0) = ((R * t : ℝ) : ℂ) * omega6 := by
      push_cast; ring
    rw [this]; ring
  simp only [h1]
  rw [intervalIntegral.integral_const_mul]
  have h2 := intervalIntegral.integral_comp_mul_left
    (fun r : ℝ => g ((r : ℂ) * omega6)) (a := 0) (b := 1) hR
  simp only [mul_zero, mul_one] at h2
  rw [h2, Complex.real_smul]
  have hRc : (R : ℂ) ≠ 0 := by exact_mod_cast hR
  push_cast
  field_simp

/-- **Lemma 5.4, decomposition.**  The real integral equals the integral along the ray at angle
`-π/6` out to `R ω`, plus the closing segment from `R ω` back to `K`. -/
theorem cubic_ray_decomposition (j : ℕ) (c x K R : ℝ) (hR : R ≠ 0) :
    (∫ y in (0 : ℝ)..K, cubicPhaseIntegrand j c x (y : ℂ)) =
      omega6 * (∫ r in (0 : ℝ)..R, cubicPhaseIntegrand j c x ((r : ℂ) * omega6)) +
        ∫ t in (0 : ℝ)..1,
          cubicPhaseIntegrand j c x (((R : ℂ) * omega6) + (t : ℂ) * ((K : ℂ) - ((R : ℂ) * omega6))) *
            ((K : ℂ) - ((R : ℂ) * omega6)) := by
  rw [real_segment_integral_eq_two_segments _ (cubicPhaseIntegrand_differentiable j c x) K
    ((R : ℂ) * omega6), ray_param _ R hR]

/-- **Lemma 5.4, truncation.**  Cutting the ray at `T` costs at most `4^(j+1) j! e^{-T/4}`. -/
theorem ray_truncate (j : ℕ) (c x T R : ℝ) (hT : 0 ≤ T) (hTR : T ≤ R)
    (hx : 1 / 4 ≤ x) (hc : |c| * R ^ 2 ≤ 1 / 36) :
    ‖(∫ r in (0 : ℝ)..R, cubicPhaseIntegrand j c x ((r : ℂ) * omega6)) -
        ∫ r in (0 : ℝ)..T, cubicPhaseIntegrand j c x ((r : ℂ) * omega6)‖ ≤
      4 ^ (j + 1) * (j.factorial : ℝ) * Real.exp (-(T / 4)) := by
  have hcont : Continuous fun r : ℝ => cubicPhaseIntegrand j c x ((r : ℂ) * omega6) :=
    (cubicPhaseIntegrand_continuous j c x).comp (by fun_prop)
  rw [intervalIntegral.integral_interval_sub_left (hcont.intervalIntegrable _ _)
    (hcont.intervalIntegrable _ _)]
  exact ray_tail_integral_le j c x T R hT hTR hx hc

/-! ### The closing vertical segment `Re y = K`, `Im y = s ≤ 0` -/

/-- Modulus of the cubic phase integrand at an arbitrary complex point. -/
theorem cubicPhase_norm (j : ℕ) (c x : ℝ) (y : ℂ) :
    ‖cubicPhaseIntegrand j c x y‖ =
      ‖y‖ ^ j * Real.exp (-(2 * Real.pi) * (c * (y ^ 3).im - x * y.im)) := by
  unfold cubicPhaseIntegrand
  rw [norm_mul, norm_pow, Complex.norm_exp]
  congr 2
  simp [Complex.mul_re, Complex.mul_im, Complex.sub_re, Complex.sub_im]

theorem vertical_cube_im (K s : ℝ) :
    (((⟨K, s⟩ : ℂ)) ^ 3).im = 3 * K ^ 2 * s - s ^ 3 := by
  simp [pow_succ, Complex.mul_re, Complex.mul_im]
  ring

/-- On the closing vertical segment (below the real axis) the integrand is no larger than
`‖y‖^j`, provided `x ≥ 1/4` and `|c| (3K² + s²) ≤ 1/8`. -/
theorem vertical_cubic_norm_le (j : ℕ) (c x K s : ℝ) (hx : 1 / 4 ≤ x) (hs : s ≤ 0)
    (hc : |c| * (3 * K ^ 2 + s ^ 2) ≤ 1 / 8) :
    ‖cubicPhaseIntegrand j c x (⟨K, s⟩ : ℂ)‖ ≤ ‖(⟨K, s⟩ : ℂ)‖ ^ j := by
  rw [cubicPhase_norm, vertical_cube_im]
  have him : (⟨K, s⟩ : ℂ).im = s := rfl
  rw [him]
  have hA : |3 * K ^ 2 - s ^ 2| ≤ 3 * K ^ 2 + s ^ 2 :=
    abs_le.2 ⟨by nlinarith [sq_nonneg K, sq_nonneg s], by nlinarith [sq_nonneg K, sq_nonneg s]⟩
  have hcA : |c * (3 * K ^ 2 * s - s ^ 3)| ≤ -s / 8 := by
    have e : 3 * K ^ 2 * s - s ^ 3 = s * (3 * K ^ 2 - s ^ 2) := by ring
    rw [e, abs_mul, abs_mul, abs_of_nonpos hs, ← mul_assoc]
    have h1 : |c| * |3 * K ^ 2 - s ^ 2| ≤ 1 / 8 :=
      (mul_le_mul_of_nonneg_left hA (abs_nonneg c)).trans hc
    have : 0 ≤ -s := by linarith
    calc |c| * -s * |3 * K ^ 2 - s ^ 2| = -s * (|c| * |3 * K ^ 2 - s ^ 2|) := by ring
      _ ≤ -s * (1 / 8) := mul_le_mul_of_nonneg_left h1 this
      _ = -s / 8 := by ring
  have hlow := neg_abs_le (c * (3 * K ^ 2 * s - s ^ 3))
  have hxs : x * s ≤ s / 4 := by nlinarith
  have hE : -(2 * Real.pi) * (c * (3 * K ^ 2 * s - s ^ 3) - x * s) ≤ 0 := by
    have hpi := Real.pi_pos
    nlinarith [mul_nonneg hpi.le (by linarith : 0 ≤ -s)]
  calc ‖(⟨K, s⟩ : ℂ)‖ ^ j * Real.exp (-(2 * Real.pi) * (c * (3 * K ^ 2 * s - s ^ 3) - x * s))
      ≤ ‖(⟨K, s⟩ : ℂ)‖ ^ j * 1 :=
        mul_le_mul_of_nonneg_left (Real.exp_le_one_iff.2 hE) (by positivity)
    _ = ‖(⟨K, s⟩ : ℂ)‖ ^ j := mul_one _

/-! ### Unit-piece splitting and the real cubic factor on the ray -/

/-- A truncated ray integral over `[0, N]` is the sum of its unit pieces. -/
theorem ray_integral_unit_split (f : ℝ → ℂ) (hf : Continuous f) (N : ℕ) :
    (∫ r in (0 : ℝ)..(N : ℝ), f r) =
      ∑ m ∈ Finset.range N, ∫ r in (m : ℝ)..((m : ℝ) + 1), f r := by
  have h := intervalIntegral.sum_integral_adjacent_intervals (f := f)
    (μ := MeasureTheory.volume) (a := fun k : ℕ => (k : ℝ)) (n := N)
    (fun k _ => hf.intervalIntegrable _ _)
  simpa [Nat.cast_succ] using h.symm

/-- On the ray the cubic term is real: `2πi c (rω)³ = 2π c r³`. -/
theorem ray_cubic_term (c r : ℝ) :
    2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * ((r : ℂ) * omega6) ^ 3) =
      ((2 * Real.pi * c * r ^ 3 : ℝ) : ℂ) := by
  rw [mul_pow, omega6_cube]
  push_cast
  linear_combination (-(2 * (Real.pi : ℂ) * (c : ℂ) * (r : ℂ) ^ 3)) * Complex.I_sq

/-- Factorisation on the ray: oscillatory/decaying part times the real factor `e^{2π c r³}`. -/
theorem cubicPhase_ray_factor (j : ℕ) (c x r : ℝ) :
    cubicPhaseIntegrand j c x ((r : ℂ) * omega6) =
      ((r : ℂ) * omega6) ^ j *
        Complex.exp (-(2 * (Real.pi : ℂ) * Complex.I * ((x : ℂ) * ((r : ℂ) * omega6)))) *
        ((Real.exp (2 * Real.pi * c * r ^ 3) : ℝ) : ℂ) := by
  unfold cubicPhaseIntegrand
  rw [Complex.ofReal_exp, mul_assoc (((r : ℂ) * omega6) ^ j), ← Complex.exp_add]
  congr 2
  rw [← ray_cubic_term c r]
  ring

/-- **Taylor step on the ray.**  Replacing the real cubic factor `e^{2π c r³}` by its degree-`n-1`
Taylor polynomial costs at most `‖g(r)‖ · |2π c r³|ⁿ (n+1)/(n! n)`, where `g` is the
oscillatory part of the integrand. -/
theorem ray_integrand_taylor (j : ℕ) (c x r : ℝ) (n : ℕ) (hn : 0 < n)
    (hz : |2 * Real.pi * c * r ^ 3| ≤ 1) :
    ‖cubicPhaseIntegrand j c x ((r : ℂ) * omega6) -
        ((∑ m ∈ Finset.range n, (2 * Real.pi * c * r ^ 3) ^ m / (m.factorial : ℝ) : ℝ) : ℂ) *
          (((r : ℂ) * omega6) ^ j *
            Complex.exp (-(2 * (Real.pi : ℂ) * Complex.I * ((x : ℂ) * ((r : ℂ) * omega6)))))‖ ≤
      ‖((r : ℂ) * omega6) ^ j *
          Complex.exp (-(2 * (Real.pi : ℂ) * Complex.I * ((x : ℂ) * ((r : ℂ) * omega6))))‖ *
        (|2 * Real.pi * c * r ^ 3| ^ n * ((n.succ : ℝ) / ((n.factorial : ℝ) * n))) := by
  rw [cubicPhase_ray_factor]
  have h : ((r : ℂ) * omega6) ^ j *
        Complex.exp (-(2 * (Real.pi : ℂ) * Complex.I * ((x : ℂ) * ((r : ℂ) * omega6)))) *
        ((Real.exp (2 * Real.pi * c * r ^ 3) : ℝ) : ℂ) -
      ((∑ m ∈ Finset.range n, (2 * Real.pi * c * r ^ 3) ^ m / (m.factorial : ℝ) : ℝ) : ℂ) *
        (((r : ℂ) * omega6) ^ j *
          Complex.exp (-(2 * (Real.pi : ℂ) * Complex.I * ((x : ℂ) * ((r : ℂ) * omega6))))) =
      (((r : ℂ) * omega6) ^ j *
          Complex.exp (-(2 * (Real.pi : ℂ) * Complex.I * ((x : ℂ) * ((r : ℂ) * omega6))))) *
        ((Real.exp (2 * Real.pi * c * r ^ 3) -
          ∑ m ∈ Finset.range n, (2 * Real.pi * c * r ^ 3) ^ m / (m.factorial : ℝ) : ℝ) : ℂ) := by
    rw [Complex.ofReal_sub]; ring
  rw [h, norm_mul, Complex.norm_real, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_left (Real.exp_bound hz hn) (norm_nonneg _)

/-- Modulus of the oscillatory part `g(r) = (rω)^j e^{-2πi x rω}` on the ray. -/
theorem ray_osc_norm (j : ℕ) (x r : ℝ) (hr : 0 ≤ r) :
    ‖((r : ℂ) * omega6) ^ j *
        Complex.exp (-(2 * (Real.pi : ℂ) * Complex.I * ((x : ℂ) * ((r : ℂ) * omega6))))‖ =
      r ^ j * Real.exp (-(Real.pi * x * r)) := by
  rw [norm_mul, norm_pow, norm_mul, Complex.norm_real, omega6_norm, mul_one,
    Real.norm_eq_abs, abs_of_nonneg hr, Complex.norm_exp]
  congr 2
  simp [omega6, Complex.mul_re, Complex.mul_im]
  ring

/-- **Integrated Taylor step.**  On `[0, T]` with `2π|c|T³ ≤ 1` and `x ≥ 1/4`, replacing the real
cubic factor by its degree-`n-1` Taylor polynomial changes the ray integral by at most
`4^(j+1) j! · (2π|c|T³)ⁿ (n+1)/(n! n)`. -/
theorem ray_taylor_integral (j : ℕ) (c x T : ℝ) (n : ℕ) (hT : 0 ≤ T) (hn : 0 < n)
    (hx : 1 / 4 ≤ x) (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1) :
    ‖(∫ r in (0 : ℝ)..T, cubicPhaseIntegrand j c x ((r : ℂ) * omega6)) -
        ∫ r in (0 : ℝ)..T,
          ((∑ m ∈ Finset.range n, (2 * Real.pi * c * r ^ 3) ^ m / (m.factorial : ℝ) : ℝ) : ℂ) *
            (((r : ℂ) * omega6) ^ j *
              Complex.exp (-(2 * (Real.pi : ℂ) * Complex.I * ((x : ℂ) * ((r : ℂ) * omega6)))))‖ ≤
      4 ^ (j + 1) * (j.factorial : ℝ) *
        ((2 * Real.pi * |c| * T ^ 3) ^ n * ((n.succ : ℝ) / ((n.factorial : ℝ) * n))) := by
  have hc1 : Continuous fun r : ℝ => cubicPhaseIntegrand j c x ((r : ℂ) * omega6) :=
    (cubicPhaseIntegrand_continuous j c x).comp (by fun_prop)
  have hc2 : Continuous fun r : ℝ =>
      ((∑ m ∈ Finset.range n, (2 * Real.pi * c * r ^ 3) ^ m / (m.factorial : ℝ) : ℝ) : ℂ) *
        (((r : ℂ) * omega6) ^ j *
          Complex.exp (-(2 * (Real.pi : ℂ) * Complex.I * ((x : ℂ) * ((r : ℂ) * omega6))))) := by
    have hS : Continuous fun r : ℝ =>
        (∑ m ∈ Finset.range n, (2 * Real.pi * c * r ^ 3) ^ m / (m.factorial : ℝ) : ℝ) := by
      first
        | fun_prop
        | exact continuous_finset_sum _ (fun m _ => by fun_prop)
        | exact Continuous.finset_sum _ (fun m _ => by fun_prop)
        | exact continuous_finsetSum _ (fun m _ => by fun_prop)
    exact (Complex.continuous_ofReal.comp hS).mul (by fun_prop)
  rw [← intervalIntegral.integral_sub (hc1.intervalIntegrable _ _) (hc2.intervalIntegrable _ _)]
  set Kc : ℝ := (2 * Real.pi * |c| * T ^ 3) ^ n * ((n.succ : ℝ) / ((n.factorial : ℝ) * n))
    with hKc
  have hKnn : 0 ≤ Kc := by positivity
  have hpt : ∀ r ∈ Set.Icc (0 : ℝ) T,
      ‖cubicPhaseIntegrand j c x ((r : ℂ) * omega6) -
        ((∑ m ∈ Finset.range n, (2 * Real.pi * c * r ^ 3) ^ m / (m.factorial : ℝ) : ℝ) : ℂ) *
          (((r : ℂ) * omega6) ^ j *
            Complex.exp (-(2 * (Real.pi : ℂ) * Complex.I * ((x : ℂ) * ((r : ℂ) * omega6)))))‖ ≤
      4 ^ j * (j.factorial : ℝ) * Real.exp (-(r / 4)) * Kc := by
    intro r hr
    have hr0 : 0 ≤ r := hr.1
    have hrT : r ≤ T := hr.2
    have habs : |2 * Real.pi * c * r ^ 3| ≤ 2 * Real.pi * |c| * T ^ 3 := by
      rw [abs_mul, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 2 * Real.pi),
        abs_of_nonneg (pow_nonneg hr0 3)]
      have h3 : r ^ 3 ≤ T ^ 3 := pow_le_pow_left₀ hr0 hrT 3
      have : 0 ≤ 2 * Real.pi * |c| := by positivity
      nlinarith [mul_le_mul_of_nonneg_left h3 this]
    have hz1 : |2 * Real.pi * c * r ^ 3| ≤ 1 := habs.trans hz
    refine (ray_integrand_taylor j c x r n hn hz1).trans ?_
    rw [ray_osc_norm j x r hr0]
    have hg : r ^ j * Real.exp (-(Real.pi * x * r)) ≤
        4 ^ j * (j.factorial : ℝ) * Real.exp (-(r / 4)) := by
      refine le_trans (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (pow_nonneg hr0 j))
        (pow_mul_exp_neg_half_le j r hr0)
      have hpi := Real.pi_gt_three
      nlinarith [mul_nonneg hr0 (by linarith : (0 : ℝ) ≤ x - 1 / 4), Real.pi_pos]
    have hK : |2 * Real.pi * c * r ^ 3| ^ n * ((n.succ : ℝ) / ((n.factorial : ℝ) * n)) ≤ Kc := by
      refine mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg _) habs n) (by positivity)
    exact mul_le_mul hg hK (by positivity) (by positivity)
  have hderiv : ∀ r ∈ Set.uIcc (0 : ℝ) T,
      HasDerivAt (fun r : ℝ => -4 * Real.exp (-(r / 4))) (Real.exp (-(r / 4))) r := by
    intro r _
    have h1 : HasDerivAt (fun r : ℝ => -(r / 4)) (-(1 / 4)) r :=
      ((hasDerivAt_id r).div_const 4).neg
    have h2 := (h1.exp).const_mul (-4)
    convert h2 using 1
    ring
  have hint : IntervalIntegrable (fun r : ℝ => Real.exp (-(r / 4))) MeasureTheory.volume 0 T :=
    (by fun_prop : Continuous fun r : ℝ => Real.exp (-(r / 4))).intervalIntegrable _ _
  have hI : ∫ r in (0 : ℝ)..T, Real.exp (-(r / 4)) =
      -4 * Real.exp (-(T / 4)) - -4 * Real.exp (-(0 / 4)) :=
    integral_eq_sub_of_hasDerivAt hderiv hint
  have hI4 : ∫ r in (0 : ℝ)..T, Real.exp (-(r / 4)) ≤ 4 := by
    rw [hI]; simp; nlinarith [Real.exp_pos (-(T / 4))]
  have hA : 0 ≤ 4 ^ j * (j.factorial : ℝ) := by positivity
  calc _ ≤ ∫ r in (0 : ℝ)..T, ‖cubicPhaseIntegrand j c x ((r : ℂ) * omega6) -
        ((∑ m ∈ Finset.range n, (2 * Real.pi * c * r ^ 3) ^ m / (m.factorial : ℝ) : ℝ) : ℂ) *
          (((r : ℂ) * omega6) ^ j *
            Complex.exp (-(2 * (Real.pi : ℂ) * Complex.I * ((x : ℂ) * ((r : ℂ) * omega6)))))‖ :=
        intervalIntegral.norm_integral_le_integral_norm hT
    _ ≤ ∫ r in (0 : ℝ)..T, 4 ^ j * (j.factorial : ℝ) * Real.exp (-(r / 4)) * Kc := by
        refine intervalIntegral.integral_mono_on hT ?_ ?_ fun r hr => hpt r hr
        · exact (hc1.sub hc2).norm.intervalIntegrable _ _
        · exact (hint.const_mul (4 ^ j * (j.factorial : ℝ))).mul_const Kc
    _ = 4 ^ j * (j.factorial : ℝ) * Kc * ∫ r in (0 : ℝ)..T, Real.exp (-(r / 4)) := by
        have : ∀ r : ℝ, 4 ^ j * (j.factorial : ℝ) * Real.exp (-(r / 4)) * Kc =
            (4 ^ j * (j.factorial : ℝ) * Kc) * Real.exp (-(r / 4)) := fun r => by ring
        simp_rw [this]
        rw [intervalIntegral.integral_const_mul]
    _ ≤ 4 ^ (j + 1) * (j.factorial : ℝ) * Kc := by
        have hnn : 0 ≤ 4 ^ j * (j.factorial : ℝ) * Kc := by positivity
        calc 4 ^ j * (j.factorial : ℝ) * Kc * ∫ r in (0 : ℝ)..T, Real.exp (-(r / 4))
            ≤ 4 ^ j * (j.factorial : ℝ) * Kc * 4 := mul_le_mul_of_nonneg_left hI4 hnn
          _ = 4 ^ (j + 1) * (j.factorial : ℝ) * Kc := by ring

/-- A finite sum of continuous complex functions is continuous. -/
theorem continuous_sum_aux (s : Finset ℕ) (f : ℕ → ℝ → ℂ) (hf : ∀ i, Continuous (f i)) :
    Continuous fun x : ℝ => ∑ i ∈ s, f i x := by
  induction s using Finset.induction_on with
  | empty =>
      simp only [Finset.sum_empty]
      exact continuous_const
  | insert i s hi ih =>
      simp only [Finset.sum_insert hi]
      exact (hf i).add ih

/-- The interval integral of a finite sum of continuous functions is the sum of the integrals. -/
theorem interval_integral_sum_aux (s : Finset ℕ) (f : ℕ → ℝ → ℂ) (hf : ∀ i, Continuous (f i))
    (a b : ℝ) :
    ∫ x in a..b, ∑ i ∈ s, f i x = ∑ i ∈ s, ∫ x in a..b, f i x := by
  induction s using Finset.induction_on with
  | empty => simp
  | insert i s hi ih =>
      simp only [Finset.sum_insert hi]
      rw [intervalIntegral.integral_add ((hf i).intervalIntegrable _ _)
        ((continuous_sum_aux s f hf).intervalIntegrable _ _), ih]

/-! ### Moment decomposition of the Taylor main term -/

/-- The oscillatory part `g(r) = (rω)^j e^{-2πi x rω}` of the ray integrand. -/
noncomputable def rayOsc (j : ℕ) (x r : ℝ) : ℂ :=
  ((r : ℂ) * omega6) ^ j *
    Complex.exp (-(2 * (Real.pi : ℂ) * Complex.I * ((x : ℂ) * ((r : ℂ) * omega6))))

theorem rayOsc_continuous (j : ℕ) (x : ℝ) : Continuous (rayOsc j x) := by
  unfold rayOsc
  fun_prop

/-- **Moment decomposition.**  The Taylor main term is a finite combination of the moments
`∫₀ᵀ r^{3m} g(r) dr`, which are the quadratic-sum inputs of Lemma 5.4. -/
theorem ray_taylor_main_eq (j : ℕ) (c x T : ℝ) (n : ℕ) :
    (∫ r in (0 : ℝ)..T,
        ((∑ m ∈ Finset.range n, (2 * Real.pi * c * r ^ 3) ^ m / (m.factorial : ℝ) : ℝ) : ℂ) *
          rayOsc j x r) =
      ∑ m ∈ Finset.range n,
        (((2 * Real.pi * c) ^ m / (m.factorial : ℝ) : ℝ) : ℂ) *
          ∫ r in (0 : ℝ)..T, ((r : ℂ) ^ (3 * m)) * rayOsc j x r := by
  have e : ∀ r : ℝ,
      ((∑ m ∈ Finset.range n, (2 * Real.pi * c * r ^ 3) ^ m / (m.factorial : ℝ) : ℝ) : ℂ) *
          rayOsc j x r =
        ∑ m ∈ Finset.range n,
          (((2 * Real.pi * c) ^ m / (m.factorial : ℝ) : ℝ) : ℂ) *
            (((r : ℂ) ^ (3 * m)) * rayOsc j x r) := by
    intro r
    push_cast
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun m _ => ?_
    ring
  simp_rw [e]
  have hcont : ∀ m : ℕ, Continuous fun r : ℝ =>
      (((2 * Real.pi * c) ^ m / (m.factorial : ℝ) : ℝ) : ℂ) *
        (((r : ℂ) ^ (3 * m)) * rayOsc j x r) := fun m => by
    have := rayOsc_continuous j x
    fun_prop
  rw [interval_integral_sum_aux (Finset.range n) _ hcont]
  refine Finset.sum_congr rfl fun m _ => ?_
  rw [intervalIntegral.integral_const_mul]

/-! ### Lemma 5.4 assembly: real integral = moment sum + vertical segment + explicit errors -/

/-- **Lemma 5.4 (analytic reduction).**  For `x ≥ 1/4`, and a ray length `R ≥ T` with
`|c| R² ≤ 1/36` and `2π|c|T³ ≤ 1`, the real cubic integral is, up to an explicit error, `ω` times
a finite combination of the moments `∫₀ᵀ r^{3m} g(r) dr` plus the closing vertical segment.
The error is the truncation tail plus the Taylor remainder. -/
theorem cubic_lemma54_decomp (j : ℕ) (c x K R T : ℝ) (n : ℕ) (hR : R ≠ 0) (hT : 0 ≤ T)
    (hTR : T ≤ R) (hn : 0 < n) (hx : 1 / 4 ≤ x) (hcR : |c| * R ^ 2 ≤ 1 / 36)
    (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1) :
    ‖(∫ y in (0 : ℝ)..K, cubicPhaseIntegrand j c x (y : ℂ)) -
        omega6 * (∑ m ∈ Finset.range n,
          (((2 * Real.pi * c) ^ m / (m.factorial : ℝ) : ℝ) : ℂ) *
            ∫ r in (0 : ℝ)..T, ((r : ℂ) ^ (3 * m)) * rayOsc j x r) -
        (∫ t in (0 : ℝ)..1,
          cubicPhaseIntegrand j c x (((R : ℂ) * omega6) + (t : ℂ) * ((K : ℂ) - ((R : ℂ) * omega6))) *
            ((K : ℂ) - ((R : ℂ) * omega6)))‖ ≤
      4 ^ (j + 1) * (j.factorial : ℝ) * Real.exp (-(T / 4)) +
        4 ^ (j + 1) * (j.factorial : ℝ) *
          ((2 * Real.pi * |c| * T ^ 3) ^ n * ((n.succ : ℝ) / ((n.factorial : ℝ) * n))) := by
  have hdec := cubic_ray_decomposition j c x K R hR
  have h1 := ray_truncate j c x T R hT hTR hx hcR
  have h2 := ray_taylor_integral j c x T n hT hn hx hz
  have hmain := ray_taylor_main_eq j c x T n
  rw [hdec]
  set A := ∫ r in (0 : ℝ)..R, cubicPhaseIntegrand j c x ((r : ℂ) * omega6) with hA
  set B := ∫ r in (0 : ℝ)..T, cubicPhaseIntegrand j c x ((r : ℂ) * omega6) with hB
  set Mn := ∫ r in (0 : ℝ)..T,
    ((∑ m ∈ Finset.range n, (2 * Real.pi * c * r ^ 3) ^ m / (m.factorial : ℝ) : ℝ) : ℂ) *
      rayOsc j x r with hMn
  have h2' : ‖B - Mn‖ ≤ 4 ^ (j + 1) * (j.factorial : ℝ) *
      ((2 * Real.pi * |c| * T ^ 3) ^ n * ((n.succ : ℝ) / ((n.factorial : ℝ) * n))) := h2
  rw [← hmain]
  have e : omega6 * A + (∫ t in (0 : ℝ)..1,
          cubicPhaseIntegrand j c x (((R : ℂ) * omega6) +
            (t : ℂ) * ((K : ℂ) - ((R : ℂ) * omega6))) * ((K : ℂ) - ((R : ℂ) * omega6))) -
        omega6 * Mn - (∫ t in (0 : ℝ)..1,
          cubicPhaseIntegrand j c x (((R : ℂ) * omega6) +
            (t : ℂ) * ((K : ℂ) - ((R : ℂ) * omega6))) * ((K : ℂ) - ((R : ℂ) * omega6))) =
      omega6 * (A - B) + omega6 * (B - Mn) := by ring
  rw [e]
  calc ‖omega6 * (A - B) + omega6 * (B - Mn)‖
      ≤ ‖omega6 * (A - B)‖ + ‖omega6 * (B - Mn)‖ := norm_add_le _ _
    _ = ‖A - B‖ + ‖B - Mn‖ := by rw [norm_mul, norm_mul, omega6_norm, one_mul, one_mul]
    _ ≤ _ := add_le_add h1 h2'

/-! ### Exponential moments by integration by parts -/

/-- Antiderivative of `e^{-a z}`. -/
theorem hasDerivAt_neg_exp_div (a : ℂ) (ha : a ≠ 0) (z : ℂ) :
    HasDerivAt (fun z : ℂ => -Complex.exp (-a * z) / a) (Complex.exp (-a * z)) z := by
  have h := (((hasDerivAt_id' z).const_mul (-a)).cexp).neg.div_const a
  convert h using 1
  first
    | (field_simp; done)
    | (field_simp; ring)

/-- **Integration by parts for exponential moments.**
`∫₀ᵀ r^{p+1} e^{-a r} = -T^{p+1} e^{-aT}/a + ((p+1)/a) ∫₀ᵀ r^p e^{-a r}`. -/
theorem exp_moment_rec (a : ℂ) (ha : a ≠ 0) (p : ℕ) (T : ℝ) :
    (∫ r in (0 : ℝ)..T, ((r : ℂ) ^ (p + 1)) * Complex.exp (-a * (r : ℂ))) =
      -((T : ℂ) ^ (p + 1) * Complex.exp (-a * (T : ℂ))) / a +
        (((p : ℂ) + 1) / a) * ∫ r in (0 : ℝ)..T, ((r : ℂ) ^ p) * Complex.exp (-a * (r : ℂ)) := by
  have hu : ∀ x ∈ Set.uIcc (0 : ℝ) T,
      HasDerivAt (fun r : ℝ => (r : ℂ) ^ (p + 1)) (((p : ℂ) + 1) * (x : ℂ) ^ p) x := by
    intro x _
    have h := (hasDerivAt_pow (p + 1) (x : ℂ)).comp_ofReal
    convert h using 1
    simp
  have hv : ∀ x ∈ Set.uIcc (0 : ℝ) T,
      HasDerivAt (fun r : ℝ => -Complex.exp (-a * (r : ℂ)) / a)
        (Complex.exp (-a * (x : ℂ))) x := by
    intro x _
    exact (hasDerivAt_neg_exp_div a ha (x : ℂ)).comp_ofReal
  have hu' : IntervalIntegrable (fun x : ℝ => ((p : ℂ) + 1) * (x : ℂ) ^ p)
      MeasureTheory.volume 0 T :=
    (by fun_prop : Continuous fun x : ℝ => ((p : ℂ) + 1) * (x : ℂ) ^ p).intervalIntegrable _ _
  have hv' : IntervalIntegrable (fun x : ℝ => Complex.exp (-a * (x : ℂ)))
      MeasureTheory.volume 0 T :=
    (by fun_prop : Continuous fun x : ℝ => Complex.exp (-a * (x : ℂ))).intervalIntegrable _ _
  have hparts := intervalIntegral.integral_mul_deriv_eq_deriv_mul hu hv hu' hv'
  rw [hparts]
  have hpt : ∀ r : ℝ, ((p : ℂ) + 1) * (r : ℂ) ^ p * (-Complex.exp (-a * (r : ℂ)) / a) =
      -(((p : ℂ) + 1) / a) * ((r : ℂ) ^ p * Complex.exp (-a * (r : ℂ))) := by
    intro r; ring
  simp_rw [hpt]
  rw [intervalIntegral.integral_const_mul]
  simp
  ring

/-- Base case: `∫₀ᵀ e^{-a r} dr = (1 - e^{-aT})/a`. -/
theorem exp_moment_zero (a : ℂ) (ha : a ≠ 0) (T : ℝ) :
    (∫ r in (0 : ℝ)..T, Complex.exp (-a * (r : ℂ))) =
      (1 - Complex.exp (-a * (T : ℂ))) / a := by
  have hv : ∀ x ∈ Set.uIcc (0 : ℝ) T,
      HasDerivAt (fun r : ℝ => -Complex.exp (-a * (r : ℂ)) / a)
        (Complex.exp (-a * (x : ℂ))) x := fun x _ =>
    (hasDerivAt_neg_exp_div a ha (x : ℂ)).comp_ofReal
  have hint : IntervalIntegrable (fun x : ℝ => Complex.exp (-a * (x : ℂ)))
      MeasureTheory.volume 0 T :=
    (by fun_prop : Continuous fun x : ℝ => Complex.exp (-a * (x : ℂ))).intervalIntegrable _ _
  rw [integral_eq_sub_of_hasDerivAt hv hint]
  simp
  field_simp
  ring

/-- The frequency `a = 2π i x ω` of the oscillatory part along the ray. -/
noncomputable def rayFreq (x : ℝ) : ℂ := 2 * (Real.pi : ℂ) * Complex.I * ((x : ℂ) * omega6)

theorem rayFreq_ne_zero (x : ℝ) (hx : x ≠ 0) : rayFreq x ≠ 0 := by
  unfold rayFreq
  have hω : omega6 ≠ 0 := by
    intro h
    have := omega6_norm
    rw [h, norm_zero] at this
    exact zero_ne_one this
  have hπ : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_pos.ne'
  have hx' : (x : ℂ) ≠ 0 := by exact_mod_cast hx
  simp [hπ, hx', hω, Complex.I_ne_zero]

/-- Moments of the oscillatory part are exponential moments:
`∫ r^k g(r) = ω^j ∫ r^{j+k} e^{-a r}` with `a = 2π i x ω`. -/
theorem rayOsc_moment_eq (j k : ℕ) (x T : ℝ) :
    (∫ r in (0 : ℝ)..T, ((r : ℂ) ^ k) * rayOsc j x r) =
      omega6 ^ j * ∫ r in (0 : ℝ)..T,
        ((r : ℂ) ^ (j + k)) * Complex.exp (-rayFreq x * (r : ℂ)) := by
  rw [← intervalIntegral.integral_const_mul]
  refine intervalIntegral.integral_congr fun r _ => ?_
  simp only [rayOsc, rayFreq]
  rw [mul_pow, pow_add]
  have : -(2 * (Real.pi : ℂ) * Complex.I * ((x : ℂ) * ((r : ℂ) * omega6))) =
      -(2 * (Real.pi : ℂ) * Complex.I * ((x : ℂ) * omega6)) * (r : ℂ) := by ring
  rw [this]
  ring

/-- **Size of exponential moments.**  If `Re a ≥ b > 0` then
`‖∫₀ᵀ r^p e^{-a r} dr‖ ≤ (2/b)^{p+1} p!`, uniformly in `T ≥ 0`. -/
theorem exp_moment_norm_le (a : ℂ) (b : ℝ) (hb : 0 < b) (hab : b ≤ a.re) (p : ℕ)
    (T : ℝ) (hT : 0 ≤ T) :
    ‖∫ r in (0 : ℝ)..T, ((r : ℂ) ^ p) * Complex.exp (-a * (r : ℂ))‖ ≤
      (2 / b) ^ (p + 1) * (p.factorial : ℝ) := by
  set K : ℝ := (2 / b) ^ p * (p.factorial : ℝ) with hK
  have hKnn : 0 ≤ K := by positivity
  have hcont : Continuous fun r : ℝ => ((r : ℂ) ^ p) * Complex.exp (-a * (r : ℂ)) := by
    fun_prop
  have hpt : ∀ r ∈ Set.Icc (0 : ℝ) T,
      ‖((r : ℂ) ^ p) * Complex.exp (-a * (r : ℂ))‖ ≤ K * Real.exp (-(b / 2) * r) := by
    intro r hr
    have hr0 : 0 ≤ r := hr.1
    rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hr0,
      Complex.norm_exp]
    have hre : (-a * (r : ℂ)).re = -a.re * r := by
      simp [Complex.mul_re]
    rw [hre]
    have h1 : r ^ p * Real.exp (-a.re * r) ≤ r ^ p * Real.exp (-b * r) :=
      mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by nlinarith)) (pow_nonneg hr0 p)
    refine h1.trans ?_
    have hf : (0 : ℝ) < (p.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos p
    have h := Real.pow_div_factorial_le_exp (b * r / 2) (by positivity) p
    rw [div_le_iff₀ hf] at h
    have hrp : r ^ p = (2 / b) ^ p * (b * r / 2) ^ p := by
      rw [← mul_pow]; field_simp
    have hexp : Real.exp (b * r / 2) * Real.exp (-b * r) = Real.exp (-(b / 2) * r) := by
      rw [← Real.exp_add]; congr 1; ring
    calc r ^ p * Real.exp (-b * r)
        = (2 / b) ^ p * ((b * r / 2) ^ p * Real.exp (-b * r)) := by rw [hrp]; ring
      _ ≤ (2 / b) ^ p * ((Real.exp (b * r / 2) * (p.factorial : ℝ)) * Real.exp (-b * r)) := by
          refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h (Real.exp_pos _).le)
            (by positivity)
      _ = K * Real.exp (-(b / 2) * r) := by rw [hK, ← hexp]; ring
  have hderiv : ∀ r ∈ Set.uIcc (0 : ℝ) T,
      HasDerivAt (fun r : ℝ => -(2 / b) * Real.exp (-(b / 2) * r)) (Real.exp (-(b / 2) * r)) r := by
    intro r _
    have h1 : HasDerivAt (fun r : ℝ => -(b / 2) * r) (-(b / 2) * 1) r :=
      (hasDerivAt_id' r).const_mul _
    have h2 := (h1.exp).const_mul (-(2 / b))
    convert h2 using 1
    field_simp
  have hint : IntervalIntegrable (fun r : ℝ => Real.exp (-(b / 2) * r)) MeasureTheory.volume 0 T :=
    (by fun_prop : Continuous fun r : ℝ => Real.exp (-(b / 2) * r)).intervalIntegrable _ _
  have hI : ∫ r in (0 : ℝ)..T, Real.exp (-(b / 2) * r) =
      -(2 / b) * Real.exp (-(b / 2) * T) - -(2 / b) * Real.exp (-(b / 2) * 0) :=
    integral_eq_sub_of_hasDerivAt hderiv hint
  have hI2 : ∫ r in (0 : ℝ)..T, Real.exp (-(b / 2) * r) ≤ 2 / b := by
    rw [hI]
    have hE := Real.exp_pos (-(b / 2) * T)
    have h2b : 0 < 2 / b := by positivity
    have h0 : -(b / 2) * (0 : ℝ) = 0 := by ring
    rw [h0, Real.exp_zero]
    nlinarith [mul_pos h2b hE]
  calc ‖∫ r in (0 : ℝ)..T, ((r : ℂ) ^ p) * Complex.exp (-a * (r : ℂ))‖
      ≤ ∫ r in (0 : ℝ)..T, ‖((r : ℂ) ^ p) * Complex.exp (-a * (r : ℂ))‖ :=
        intervalIntegral.norm_integral_le_integral_norm hT
    _ ≤ ∫ r in (0 : ℝ)..T, K * Real.exp (-(b / 2) * r) :=
        intervalIntegral.integral_mono_on hT (hcont.norm.intervalIntegrable _ _)
          (hint.const_mul K) fun r hr => hpt r hr
    _ = K * ∫ r in (0 : ℝ)..T, Real.exp (-(b / 2) * r) := by
        rw [intervalIntegral.integral_const_mul]
    _ ≤ K * (2 / b) := mul_le_mul_of_nonneg_left hI2 hKnn
    _ = (2 / b) ^ (p + 1) * (p.factorial : ℝ) := by rw [hK]; ring

/-! ### Size of the closing vertical integral -/

/-- With `K = R √3/2` the closing segment from `R ω` to `K` is vertical, and its integral is at
most `R^{j+1}` when `x ≥ 1/4` and `|c| R² ≤ 1/36`. -/
theorem vertical_integral_norm_le (j : ℕ) (c x R : ℝ) (hR : 0 ≤ R) (hx : 1 / 4 ≤ x)
    (hc : |c| * R ^ 2 ≤ 1 / 36) :
    ‖∫ t in (0 : ℝ)..1,
        cubicPhaseIntegrand j c x (((R : ℂ) * omega6) +
          (t : ℂ) * (((R * (Real.sqrt 3 / 2) : ℝ) : ℂ) - ((R : ℂ) * omega6))) *
          (((R * (Real.sqrt 3 / 2) : ℝ) : ℂ) - ((R : ℂ) * omega6))‖ ≤ R ^ (j + 1) := by
  have h3 : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  set K : ℝ := R * (Real.sqrt 3 / 2) with hKdef
  have hK2 : K ^ 2 = 3 * R ^ 2 / 4 := by
    rw [hKdef]; nlinarith [h3]
  have hdiff : ((K : ℝ) : ℂ) - ((R : ℂ) * omega6) = (((R / 2 : ℝ)) : ℂ) * Complex.I := by
    apply Complex.ext <;> simp [omega6, hKdef] <;> ring
  have hdn : ‖((K : ℝ) : ℂ) - ((R : ℂ) * omega6)‖ = R / 2 := by
    rw [hdiff, norm_mul, Complex.norm_real, Complex.norm_I, mul_one, Real.norm_eq_abs,
      abs_of_nonneg (by positivity)]
  have hpt : ∀ t ∈ Set.uIoc (0 : ℝ) 1,
      ‖cubicPhaseIntegrand j c x (((R : ℂ) * omega6) +
          (t : ℂ) * (((K : ℝ) : ℂ) - ((R : ℂ) * omega6))) *
          (((K : ℝ) : ℂ) - ((R : ℂ) * omega6))‖ ≤ R ^ j * (R / 2) := by
    intro t ht
    rw [Set.uIoc_of_le zero_le_one] at ht
    obtain ⟨ht0, ht1⟩ := ht
    have hpoint : ((R : ℂ) * omega6) + (t : ℂ) * (((K : ℝ) : ℂ) - ((R : ℂ) * omega6)) =
        (⟨K, -((1 - t) * R / 2)⟩ : ℂ) := by
      apply Complex.ext <;> simp [omega6, hKdef] <;> ring
    rw [hpoint, norm_mul, hdn]
    have hs : -((1 - t) * R / 2) ≤ 0 := by
      have : 0 ≤ (1 - t) * R / 2 := by
        have : 0 ≤ 1 - t := by linarith
        positivity
      linarith
    have hs2 : (-((1 - t) * R / 2)) ^ 2 ≤ R ^ 2 / 4 := by
      have h0 : 0 ≤ 1 - t := by linarith
      have h1 : 1 - t ≤ 1 := by linarith
      nlinarith [mul_nonneg h0 hR, sq_nonneg R, mul_nonneg (mul_nonneg h0 h0) (sq_nonneg R),
        mul_nonneg (sub_nonneg.2 h1) h0]
    have hcc : |c| * (3 * K ^ 2 + (-((1 - t) * R / 2)) ^ 2) ≤ 1 / 8 := by
      have : 3 * K ^ 2 + (-((1 - t) * R / 2)) ^ 2 ≤ 5 * R ^ 2 / 2 := by
        rw [hK2]; linarith
      calc |c| * (3 * K ^ 2 + (-((1 - t) * R / 2)) ^ 2) ≤ |c| * (5 * R ^ 2 / 2) :=
            mul_le_mul_of_nonneg_left this (abs_nonneg c)
        _ = 5 / 2 * (|c| * R ^ 2) := by ring
        _ ≤ 1 / 8 := by nlinarith [abs_nonneg c, sq_nonneg R]
    have hv := vertical_cubic_norm_le j c x K _ hx hs hcc
    have hn : ‖(⟨K, -((1 - t) * R / 2)⟩ : ℂ)‖ ≤ R := by
      have hsq : ‖(⟨K, -((1 - t) * R / 2)⟩ : ℂ)‖ ^ 2 = K ^ 2 + (-((1 - t) * R / 2)) ^ 2 := by
        rw [Complex.sq_norm, Complex.normSq_apply]
        simp
        ring
      by_contra hcon
      push Not at hcon
      nlinarith [norm_nonneg (⟨K, -((1 - t) * R / 2)⟩ : ℂ)]
    have hvR : ‖cubicPhaseIntegrand j c x (⟨K, -((1 - t) * R / 2)⟩ : ℂ)‖ ≤ R ^ j :=
      hv.trans (pow_le_pow_left₀ (norm_nonneg _) hn j)
    exact mul_le_mul_of_nonneg_right hvR (by positivity)
  have hb := intervalIntegral.norm_integral_le_of_norm_le_const hpt
  refine hb.trans ?_
  rw [abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 - 0)]
  have : R ^ (j + 1) = R ^ j * R := pow_succ R j
  rw [this]
  nlinarith [pow_nonneg hR j, mul_nonneg (pow_nonneg hR j) hR]

/-- The real part of the ray frequency is `π x`. -/
theorem rayFreq_re (x : ℝ) : (rayFreq x).re = Real.pi * x := by
  simp [rayFreq, omega6, Complex.mul_re, Complex.mul_im] <;> ring

/-- Size of each ray moment: `‖∫₀ᵀ r^k g(r) dr‖ ≤ (2/(π x))^{j+k+1} (j+k)!`. -/
theorem rayOsc_moment_norm_le (j k : ℕ) (x T : ℝ) (hx : 1 / 4 ≤ x) (hT : 0 ≤ T) :
    ‖∫ r in (0 : ℝ)..T, ((r : ℂ) ^ k) * rayOsc j x r‖ ≤
      (2 / (Real.pi * x)) ^ (j + k + 1) * ((j + k).factorial : ℝ) := by
  rw [rayOsc_moment_eq, norm_mul, norm_pow, omega6_norm, one_pow, one_mul]
  exact exp_moment_norm_le (rayFreq x) (Real.pi * x)
    (mul_pos Real.pi_pos (by linarith)) (le_of_eq (rayFreq_re x).symm) (j + k) T hT

/-- **Lemma 5.4, end-to-end form.**  For `x ≥ 1/4`, `|c| R² ≤ 1/36`,
`0 ≤ T ≤ R`, `2π|c|T³ ≤ 1`, the real-line integral on `[0, R√3/2]` is bounded by
truncation error + Taylor error + the closing vertical segment `R^{j+1}` + the explicit
moment sum `∑_{m<n} (2π|c|)^m/m! · (2/(πx))^{j+3m+1} (j+3m)!`. -/
theorem cubic_lemma54_final (j : ℕ) (c x R T : ℝ) (n : ℕ) (hR : 0 < R) (hT : 0 ≤ T)
    (hTR : T ≤ R) (hn : 0 < n) (hx : 1 / 4 ≤ x) (hcR : |c| * R ^ 2 ≤ 1 / 36)
    (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1) :
    ‖∫ y in (0 : ℝ)..(R * (Real.sqrt 3 / 2)), cubicPhaseIntegrand j c x (y : ℂ)‖ ≤
      4 ^ (j + 1) * (j.factorial : ℝ) * Real.exp (-(T / 4)) +
        4 ^ (j + 1) * (j.factorial : ℝ) *
          ((2 * Real.pi * |c| * T ^ 3) ^ n * ((n.succ : ℝ) / ((n.factorial : ℝ) * n))) +
        R ^ (j + 1) +
        ∑ m ∈ Finset.range n, (2 * Real.pi * |c|) ^ m / (m.factorial : ℝ) *
          ((2 / (Real.pi * x)) ^ (j + 3 * m + 1) * ((j + 3 * m).factorial : ℝ)) := by
  have hdec := cubic_lemma54_decomp j c x (R * (Real.sqrt 3 / 2)) R T n hR.ne' hT hTR hn hx
    hcR hz
  have hV := vertical_integral_norm_le j c x R hR.le hx hcR
  set I := ∫ y in (0 : ℝ)..(R * (Real.sqrt 3 / 2)), cubicPhaseIntegrand j c x (y : ℂ) with hI
  set Mn : ℂ := omega6 * (∑ m ∈ Finset.range n,
          (((2 * Real.pi * c) ^ m / (m.factorial : ℝ) : ℝ) : ℂ) *
            ∫ r in (0 : ℝ)..T, ((r : ℂ) ^ (3 * m)) * rayOsc j x r) with hMn
  set V : ℂ := ∫ t in (0 : ℝ)..1,
          cubicPhaseIntegrand j c x (((R : ℂ) * omega6) + (t : ℂ) *
            (((R * (Real.sqrt 3 / 2) : ℝ) : ℂ) - ((R : ℂ) * omega6))) *
            (((R * (Real.sqrt 3 / 2) : ℝ) : ℂ) - ((R : ℂ) * omega6)) with hVdef
  have hM : ‖Mn‖ ≤ ∑ m ∈ Finset.range n, (2 * Real.pi * |c|) ^ m / (m.factorial : ℝ) *
          ((2 / (Real.pi * x)) ^ (j + 3 * m + 1) * ((j + 3 * m).factorial : ℝ)) := by
    rw [hMn, norm_mul, omega6_norm, one_mul]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun m _ => ?_)
    rw [norm_mul]
    have hco : ‖((((2 * Real.pi * c) ^ m / (m.factorial : ℝ) : ℝ)) : ℂ)‖ =
        (2 * Real.pi * |c|) ^ m / (m.factorial : ℝ) := by
      rw [Complex.norm_real, Real.norm_eq_abs]
      simp [abs_div, abs_mul, abs_pow, abs_of_pos Real.pi_pos]
    rw [hco]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    exact rayOsc_moment_norm_le j (3 * m) x T hx hT
  have hsplit : I = (I - Mn - V) + V + Mn := by ring
  calc ‖I‖ = ‖(I - Mn - V) + V + Mn‖ := by rw [← hsplit]
    _ ≤ ‖I - Mn - V‖ + ‖V‖ + ‖Mn‖ := by
        refine (norm_add_le _ _).trans ?_
        have := norm_add_le (I - Mn - V) V
        linarith
    _ ≤ _ := by linarith [hdec, hV, hM]

end ThreeTen
end DirichletDivisor
