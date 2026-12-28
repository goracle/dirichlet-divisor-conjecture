import DirichletDivisor.QuadFull

set_option linter.style.whitespace false

namespace DirichletDivisor

/-! # `FsC` off the real line (paper eq. (8) ingredients)

Growth bound `‖F_{s,δ}(ξ)‖ ≤ (3/2)^s e^{2π|Im ξ|}` for all complex `ξ` (`Fint_norm_le` only had
`|Im ξ| ≤ 1`).  Used for the Bernstein-ellipse sup bound of the block weight. -/

theorem Fint_norm_le_im (δ s : ℝ) (ξ : ℂ) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s)
    (u : ℝ) (hu : u ∈ Set.Icc (-1 : ℝ) 1) :
    ‖Fint δ s ξ u‖ ≤ ((3 / 2 : ℝ) ^ s * Real.exp (2 * Real.pi * |ξ.im|)) * eta u := by
  have hb : ‖(1 + (δ : ℂ) * (u : ℂ))‖ ≤ 3 / 2 := by
    have e : (1 + (δ : ℂ) * (u : ℂ)) = ((1 + δ * u : ℝ) : ℂ) := by push_cast; ring
    rw [e, Complex.norm_real, Real.norm_eq_abs, abs_le]
    constructor
    · nlinarith [mul_nonneg hδ0 (show 0 ≤ u + 1 by linarith [hu.1])]
    · nlinarith [mul_nonneg hδ0 (show 0 ≤ 1 - u by linarith [hu.2])]
  have e2 := norm_cpow_real_le (1 + (δ : ℂ) * (u : ℂ)) s (3 / 2) hs hb
  have e3 : ‖Complex.exp (2 * Real.pi * Complex.I * ξ * (u : ℂ))‖
      ≤ Real.exp (2 * Real.pi * |ξ.im|) := by
    have h := norm_phase_le ξ (u : ℂ) 0 1 (by simp)
      (by rw [Complex.ofReal_re]; exact abs_le.2 ⟨hu.1, hu.2⟩)
    refine h.trans (Real.exp_le_exp.2 ?_)
    simp
  calc ‖Fint δ s ξ u‖
      = eta u * ‖(1 + (δ : ℂ) * (u : ℂ)) ^ (s : ℂ)‖
        * ‖Complex.exp (2 * Real.pi * Complex.I * ξ * (u : ℂ))‖ := by
        unfold Fint
        rw [norm_mul, norm_mul, Complex.norm_real, Real.norm_eq_abs,
          abs_of_nonneg (eta_nonneg u)]
    _ ≤ eta u * (3 / 2 : ℝ) ^ s * Real.exp (2 * Real.pi * |ξ.im|) :=
        mul_le_mul (mul_le_mul_of_nonneg_left e2 (eta_nonneg u)) e3 (norm_nonneg _)
          (mul_nonneg (eta_nonneg u) (by positivity))
    _ = ((3 / 2 : ℝ) ^ s * Real.exp (2 * Real.pi * |ξ.im|)) * eta u := by ring

/-- **Eq. (8) form**: `‖F_{s,δ}(ξ)‖ ≤ (3/2)^s e^{2π|Im ξ|}` for every complex `ξ`. -/
theorem norm_FsC_le (δ s : ℝ) (ξ : ℂ) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s) :
    ‖FsC δ s ξ‖ ≤ (3 / 2 : ℝ) ^ s * Real.exp (2 * Real.pi * |ξ.im|) := by
  unfold FsC
  have h := intervalIntegral.norm_integral_le_of_norm_le (a := (-1 : ℝ)) (b := 1)
    (by norm_num : (-1 : ℝ) ≤ 1)
    (g := fun u => ((3 / 2 : ℝ) ^ s * Real.exp (2 * Real.pi * |ξ.im|)) * eta u)
    (Filter.Eventually.of_forall fun u hu =>
      Fint_norm_le_im δ s ξ hδ0 hδ1 hs u ⟨hu.1.le, hu.2⟩)
    (by
      have : Continuous eta := by
        first | exact continuous_eta | exact eta_continuous
      exact (this.const_mul _).intervalIntegrable (μ := MeasureTheory.volume) _ _)
  rw [intervalIntegral.integral_const_mul, eta_integral, mul_one] at h
  simpa using h

/-- Derivative integrand in `ξ`. -/
noncomputable def FintD (δ s : ℝ) (ξ : ℂ) (u : ℝ) : ℂ :=
  Fint δ s ξ u * (2 * Real.pi * Complex.I * (u : ℂ))

theorem hasDerivAt_Fint (δ s : ℝ) (ξ : ℂ) (u : ℝ) :
    HasDerivAt (fun z => Fint δ s z u) (FintD δ s ξ u) ξ := by
  unfold FintD
  unfold Fint
  have h1 : HasDerivAt (fun z : ℂ => 2 * Real.pi * Complex.I * z * (u : ℂ))
      (2 * Real.pi * Complex.I * (u : ℂ)) ξ := by
    have := ((hasDerivAt_id ξ).const_mul (2 * Real.pi * Complex.I)).mul_const (u : ℂ)
    simpa using this
  have h2 := h1.cexp
  have h3 := h2.const_mul ((eta u : ℂ) * (1 + (δ : ℂ) * (u : ℂ)) ^ (s : ℂ))
  convert h3 using 1
  ring

theorem hasDerivAt_FsC (δ s : ℝ) (ξ0 : ℂ) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s) :
    HasDerivAt (fun ξ => FsC δ s ξ) (∫ u in (-1 : ℝ)..1, FintD δ s ξ0 u) ξ0 := by
  have hcont : ∀ ξ : ℂ, ContinuousOn (Fint δ s ξ) (Set.Icc (-1 : ℝ) 1) :=
    fun ξ => Fint_continuousOn δ s ξ hδ0 hδ1
  have hcontD : ∀ ξ : ℂ, ContinuousOn (FintD δ s ξ) (Set.Icc (-1 : ℝ) 1) := fun ξ => by
    unfold FintD
    exact (hcont ξ).mul (by fun_prop)
  have hmeas : ∀ ξ : ℂ, MeasureTheory.AEStronglyMeasurable (Fint δ s ξ)
      (MeasureTheory.volume.restrict (Set.uIoc (-1 : ℝ) 1)) := fun ξ =>
    ((hcont ξ).mono (by
      intro x hx
      rw [Set.uIoc_of_le (by norm_num)] at hx
      exact ⟨hx.1.le, hx.2⟩)).aestronglyMeasurable measurableSet_uIoc
  have hmeasD : MeasureTheory.AEStronglyMeasurable (FintD δ s ξ0)
      (MeasureTheory.volume.restrict (Set.uIoc (-1 : ℝ) 1)) :=
    ((hcontD ξ0).mono (by
      intro x hx
      rw [Set.uIoc_of_le (by norm_num)] at hx
      exact ⟨hx.1.le, hx.2⟩)).aestronglyMeasurable measurableSet_uIoc
  have hint0 : IntervalIntegrable (Fint δ s ξ0) MeasureTheory.volume (-1) 1 :=
    (hcont ξ0).intervalIntegrable_of_Icc (by norm_num)
  set c : ℝ := 2 * Real.pi * ((3 / 2 : ℝ) ^ s * Real.exp (2 * Real.pi * (|ξ0.im| + 1))) with hc
  have hbi : IntervalIntegrable (fun u => c * eta u) MeasureTheory.volume (-1) 1 :=
    (eta_continuous.const_mul c).intervalIntegrable _ _
  have := intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (μ := MeasureTheory.volume) (a := (-1 : ℝ)) (b := 1) (F := fun ξ u => Fint δ s ξ u)
    (F' := fun ξ u => FintD δ s ξ u) (x₀ := ξ0) (s := Metric.ball ξ0 1) (Metric.ball_mem_nhds _ one_pos)
    (Filter.Eventually.of_forall hmeas) hint0 hmeasD
    (bound := fun u => c * eta u)
    (Filter.Eventually.of_forall fun u hu ξ hξ => by
      rw [Set.uIoc_of_le (by norm_num)] at hu
      have hu1 : u ∈ Set.Icc (-1 : ℝ) 1 := ⟨hu.1.le, hu.2⟩
      have him : |ξ.im| ≤ |ξ0.im| + 1 := by
        have : |ξ.im - ξ0.im| ≤ ‖ξ - ξ0‖ := by simpa using Complex.abs_im_le_norm (ξ - ξ0)
        have hd : ‖ξ - ξ0‖ < 1 := by simpa [dist_eq_norm] using hξ
        calc |ξ.im| = |ξ0.im + (ξ.im - ξ0.im)| := by ring_nf
          _ ≤ |ξ0.im| + |ξ.im - ξ0.im| := abs_add_le _ _
          _ ≤ _ := by linarith
      have h1 := Fint_norm_le_im δ s ξ hδ0 hδ1 hs u hu1
      have hex : Real.exp (2 * Real.pi * |ξ.im|) ≤ Real.exp (2 * Real.pi * (|ξ0.im| + 1)) :=
        Real.exp_le_exp.2 (by nlinarith [Real.pi_pos])
      have hnu : ‖(2 * Real.pi * Complex.I * (u : ℂ))‖ ≤ 2 * Real.pi := by
        have : ‖(2 * Real.pi * Complex.I * (u : ℂ))‖ = 2 * Real.pi * |u| := by
          simp [norm_mul, abs_of_pos Real.pi_pos]
        rw [this]
        have : |u| ≤ 1 := abs_le.2 ⟨hu1.1, hu1.2⟩
        nlinarith [Real.pi_pos]
      unfold FintD
      rw [norm_mul]
      have he0 := eta_nonneg u
      calc ‖Fint δ s ξ u‖ * ‖(2 * Real.pi * Complex.I * (u : ℂ))‖
          ≤ (((3 / 2 : ℝ) ^ s * Real.exp (2 * Real.pi * (|ξ0.im| + 1))) * eta u)
              * (2 * Real.pi) := by
            refine mul_le_mul ?_ hnu (norm_nonneg _) (by positivity)
            refine h1.trans ?_
            exact mul_le_mul_of_nonneg_right
              (mul_le_mul_of_nonneg_left hex (by positivity)) he0
        _ = c * eta u := by rw [hc]; ring)
    hbi
    (Filter.Eventually.of_forall fun u _ ξ _ => hasDerivAt_Fint δ s ξ u)
  exact this.2

theorem differentiable_FsC (δ s : ℝ) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s) :
    Differentiable ℂ (fun ξ => FsC δ s ξ) := fun ξ0 =>
  (hasDerivAt_FsC δ s ξ0 hδ0 hδ1 hs).differentiableAt

end DirichletDivisor
