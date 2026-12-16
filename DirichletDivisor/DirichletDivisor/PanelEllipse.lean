module
public import DirichletDivisor.Composite

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor

/-! # Panel-ellipse geometry and the sup bound (7) of §4

Everything needed to feed `composite_quad_error` for the Fourier integrand
`f(u) = C · exp(-1/(1-u²)) · (1+δu)^s · e^{2πiξu}`:

* `filledE2_bounds`: points of `E₂` (for `[0,1]`) satisfy `-1/8 ≤ Re t ≤ 9/8`, `|Im t| ≤ 3/8`;
* `panel_point_bounds`: a panel `[α, α+h] ⊆ [-1+ε, 1-ε]` with `h ≤ ε/2` has ellipse points
  with `|Re u| ≤ 1 - 15ε/16`, `|Im u| ≤ 3ε/16`;
* `bump_re_pos`: hence `Re(1-u²) ≥ 15ε/16 > 0`, so the bump is analytic and `|exp(-1/(1-u²))| ≤ 1`;
* `fsInt_panel`: the open set, differentiability, and the bound
  `|C| (7/4)^s exp(2π(|Re ξ| 3ε/16 + |Im ξ|))` required by `composite_quad_error`.
-/

/-! ## Real-variable inequalities -/

theorem ellipse_aux1 (ρ x : ℝ) (hρ1 : 1 / 2 ≤ ρ) (hρ2 : ρ ≤ 2) (hx : |x| ≤ ρ) :
    |x + x / ρ ^ 2| ≤ 5 / 2 := by
  have hρ0 : 0 < ρ := by linarith
  have hE : x + x / ρ ^ 2 = x * (1 + 1 / ρ ^ 2) := by field_simp
  have hpos : 0 < 1 + 1 / ρ ^ 2 := by positivity
  have key : ρ * (1 + 1 / ρ ^ 2) ≤ 5 / 2 := by
    have h : ρ * (1 + 1 / ρ ^ 2) = (ρ ^ 2 + 1) / ρ := by field_simp
    rw [h]
    first
      | rw [div_le_iff₀ hρ0]
      | rw [div_le_iff hρ0]
    nlinarith [mul_nonneg (sub_nonneg.2 hρ2) (sub_nonneg.2 hρ1)]
  rw [hE, abs_mul, abs_of_pos hpos]
  exact (mul_le_mul_of_nonneg_right hx hpos.le).trans key

theorem ellipse_aux2 (ρ y : ℝ) (hρ1 : 1 / 2 ≤ ρ) (hρ2 : ρ ≤ 2) (hy : |y| ≤ ρ) :
    |y - y / ρ ^ 2| ≤ 3 / 2 := by
  have hρ0 : 0 < ρ := by linarith
  have hE : y - y / ρ ^ 2 = y * (1 - 1 / ρ ^ 2) := by field_simp
  have h1 : |y * (1 - 1 / ρ ^ 2)| ≤ ρ * |1 - 1 / ρ ^ 2| := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right hy (abs_nonneg _)
  have h2 : ρ * |1 - 1 / ρ ^ 2| = |(ρ ^ 2 - 1) / ρ| := by
    rw [← abs_of_pos hρ0, ← abs_mul, abs_of_pos hρ0]
    congr 1
    field_simp
  have h3 : |(ρ ^ 2 - 1) / ρ| ≤ 3 / 2 := by
    rw [abs_le]
    constructor
    · first
        | rw [le_div_iff₀ hρ0]
        | rw [le_div_iff hρ0]
      nlinarith [mul_nonneg (sub_nonneg.2 hρ1) (show (0 : ℝ) ≤ ρ + 2 by linarith)]
    · first
        | rw [div_le_iff₀ hρ0]
        | rw [div_le_iff hρ0]
      nlinarith [mul_nonneg (sub_nonneg.2 hρ2) (show (0 : ℝ) ≤ ρ + 1 / 2 by linarith)]
  rw [hE]
  linarith

/-! ## The ellipse `E₂` -/

theorem jouk01_re (z : ℂ) :
    (jouk01 z).re = 1 / 2 + (z.re + z.re / Complex.normSq z) / 4 := by
  unfold jouk01
  first
    | (norm_num [Complex.inv_re]; done)
    | (simp [Complex.inv_re]; done)
    | (simp [Complex.inv_re]; ring)
    | (simp [Complex.inv_re]; field_simp; ring)
    | (norm_num [Complex.inv_re]; ring)

theorem jouk01_im (z : ℂ) :
    (jouk01 z).im = (z.im - z.im / Complex.normSq z) / 4 := by
  unfold jouk01
  first
    | (norm_num [Complex.inv_im]; done)
    | (simp [Complex.inv_im]; done)
    | (simp [Complex.inv_im]; ring)
    | (simp [Complex.inv_im]; field_simp; ring)
    | (norm_num [Complex.inv_im]; ring)

theorem normSq_eq_sq_norm (z : ℂ) : Complex.normSq z = ‖z‖ ^ 2 := by
  first
    | exact (Complex.sq_norm z).symm
    | exact (Complex.sq_abs z).symm
    | (rw [Complex.normSq_eq_norm_sq])

theorem filledE2_bounds {t : ℂ} (ht : t ∈ filledE2) :
    -1 / 8 ≤ t.re ∧ t.re ≤ 9 / 8 ∧ |t.im| ≤ 3 / 8 := by
  obtain ⟨z, h1, h2, rfl⟩ := ht
  have hre := ellipse_aux1 ‖z‖ z.re h1 h2 (Complex.abs_re_le_norm z)
  have him := ellipse_aux2 ‖z‖ z.im h1 h2 (Complex.abs_im_le_norm z)
  rw [← normSq_eq_sq_norm] at hre him
  rw [jouk01_re, jouk01_im]
  obtain ⟨hre1, hre2⟩ := abs_le.1 hre
  obtain ⟨him1, him2⟩ := abs_le.1 him
  refine ⟨by linarith, by linarith, ?_⟩
  rw [abs_le]
  constructor <;> linarith

/-! ## Panel points -/

theorem panel_point_bounds (α h ε : ℝ) (t : ℂ) (ht : t ∈ filledE2)
    (hε0 : 0 < ε) (hα : -1 + ε ≤ α) (hαh : α + h ≤ 1 - ε) (hh0 : 0 < h)
    (hh1 : h ≤ ε / 2) :
    |((α : ℂ) + (h : ℂ) * t).re| ≤ 1 - 15 * ε / 16 ∧
      |((α : ℂ) + (h : ℂ) * t).im| ≤ 3 * ε / 16 := by
  obtain ⟨hr1, hr2, hi⟩ := filledE2_bounds ht
  have hre : ((α : ℂ) + (h : ℂ) * t).re = α + h * t.re := by simp
  have him : ((α : ℂ) + (h : ℂ) * t).im = h * t.im := by simp
  obtain ⟨hi1, hi2⟩ := abs_le.1 hi
  have a1 : h * (-1 / 8) ≤ h * t.re := mul_le_mul_of_nonneg_left hr1 hh0.le
  have a2 : h * t.re ≤ h * (9 / 8) := mul_le_mul_of_nonneg_left hr2 hh0.le
  have a3 : h * (-(3 / 8)) ≤ h * t.im := mul_le_mul_of_nonneg_left hi1 hh0.le
  have a4 : h * t.im ≤ h * (3 / 8) := mul_le_mul_of_nonneg_left hi2 hh0.le
  rw [hre, him]
  constructor
  · rw [abs_le]
    constructor <;> nlinarith
  · rw [abs_le]
    constructor <;> nlinarith

theorem bump_re_pos (u : ℂ) (ε : ℝ) (_hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (hr : |u.re| ≤ 1 - 15 * ε / 16) : 15 * ε / 16 ≤ (1 - u ^ 2).re := by
  have h : (1 - u ^ 2).re = 1 - (u.re * u.re - u.im * u.im) := by
    simp [pow_two]
  rw [h]
  obtain ⟨h1, h2⟩ := abs_le.1 hr
  have hsq : u.re * u.re ≤ (1 - 15 * ε / 16) ^ 2 := by
    nlinarith [mul_nonneg (sub_nonneg.2 h2) (show 0 ≤ u.re + (1 - 15 * ε / 16) by linarith)]
  nlinarith [mul_self_nonneg u.im]

/-- `|exp(-1/w)| ≤ 1` when `Re w ≥ 0`. -/
theorem norm_exp_neg_inv_le (w : ℂ) (hw : 0 ≤ w.re) :
    ‖Complex.exp (-(1 / w))‖ ≤ 1 := by
  have hre : 0 ≤ (1 / w).re := by
    rw [one_div, Complex.inv_re]
    exact div_nonneg hw (Complex.normSq_nonneg w)
  have h : ‖Complex.exp (-(1 / w))‖ = Real.exp (-(1 / w).re) := by
    first
      | (rw [Complex.norm_exp]; simp)
      | (rw [Complex.norm_exp, Complex.neg_re])
      | (rw [Complex.abs_exp, Complex.neg_re])
  rw [h]
  exact Real.exp_le_one_iff.2 (by linarith)

/-! ## The Fourier integrand -/

/-- `f_{s,δ,ξ}(u) = C · exp(-1/(1-u²)) · (1+δu)^s · e^{2πiξu}`. -/
noncomputable def fsInt (C δ s : ℝ) (ξ : ℂ) (u : ℂ) : ℂ :=
  (C : ℂ) * Complex.exp (-(1 / (1 - u ^ 2))) * (1 + (δ : ℂ) * u) ^ (s : ℂ)
    * Complex.exp (2 * Real.pi * Complex.I * ξ * u)

theorem norm_cpow_real_le (b : ℂ) (s B : ℝ) (hs : 0 ≤ s) (hb : ‖b‖ ≤ B) :
    ‖b ^ (s : ℂ)‖ ≤ B ^ s := by
  have h : ‖b ^ (s : ℂ)‖ = ‖b‖ ^ s := by
    first
      | exact Complex.norm_cpow_real b s
      | exact Complex.abs_cpow_real b s
  rw [h]
  exact Real.rpow_le_rpow (norm_nonneg _) hb hs

theorem norm_phase_le (ξ u : ℂ) (A B : ℝ) (hA : |u.im| ≤ A) (hB : |u.re| ≤ B) :
    ‖Complex.exp (2 * Real.pi * Complex.I * ξ * u)‖
      ≤ Real.exp (2 * Real.pi * (|ξ.re| * A + |ξ.im| * B)) := by
  have hre : (2 * Real.pi * Complex.I * ξ * u).re
      = -(2 * Real.pi) * (ξ.re * u.im + ξ.im * u.re) := by
    simp [Complex.mul_re, Complex.mul_im]
    ring
  have h : ‖Complex.exp (2 * Real.pi * Complex.I * ξ * u)‖
      = Real.exp (2 * Real.pi * Complex.I * ξ * u).re := by
    first
      | rw [Complex.norm_exp]
      | rw [Complex.abs_exp]
  rw [h, hre]
  apply Real.exp_le_exp.2
  have h1 : -(ξ.re * u.im + ξ.im * u.re) ≤ |ξ.re| * A + |ξ.im| * B := by
    calc -(ξ.re * u.im + ξ.im * u.re) ≤ |ξ.re * u.im + ξ.im * u.re| := neg_le_abs _
      _ ≤ |ξ.re * u.im| + |ξ.im * u.re| := abs_add_le _ _
      _ = |ξ.re| * |u.im| + |ξ.im| * |u.re| := by rw [abs_mul, abs_mul]
      _ ≤ |ξ.re| * A + |ξ.im| * B :=
          add_le_add (mul_le_mul_of_nonneg_left hA (abs_nonneg _))
            (mul_le_mul_of_nonneg_left hB (abs_nonneg _))
  have hπ : 0 < 2 * Real.pi := by positivity
  nlinarith [mul_le_mul_of_nonneg_left h1 hπ.le]

/-- Facts at an ellipse point `u = α + h t` of a panel. -/
theorem panel_point_facts (δ ε α h : ℝ) (t : ℂ) (ht : t ∈ filledE2)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (hα : -1 + ε ≤ α) (hαh : α + h ≤ 1 - ε) (hh0 : 0 < h) (hh1 : h ≤ ε / 2) :
    0 < (1 - ((α : ℂ) + (h : ℂ) * t) ^ 2).re
      ∧ 0 < (1 + (δ : ℂ) * ((α : ℂ) + (h : ℂ) * t)).re
      ∧ ‖(1 + (δ : ℂ) * ((α : ℂ) + (h : ℂ) * t))‖ ≤ 7 / 4
      ∧ |((α : ℂ) + (h : ℂ) * t).re| ≤ 1
      ∧ |((α : ℂ) + (h : ℂ) * t).im| ≤ 3 * ε / 16 := by
  obtain ⟨hr, hi⟩ := panel_point_bounds α h ε t ht hε0 hα hαh hh0 hh1
  have hb := bump_re_pos _ ε hε0 hε1 hr
  set u : ℂ := (α : ℂ) + (h : ℂ) * t with hu
  have hr1 : |u.re| ≤ 1 := by
    have : (0 : ℝ) ≤ 15 * ε / 16 := by positivity
    linarith
  obtain ⟨hr2, hr3⟩ := abs_le.1 hr1
  have hre : (1 + (δ : ℂ) * u).re = 1 + δ * u.re := by simp
  refine ⟨by linarith, ?_, ?_, hr1, hi⟩
  · rw [hre]
    nlinarith
  · have hu1 : ‖u‖ ≤ |u.re| + |u.im| := by
      first
        | exact Complex.norm_le_abs_re_add_abs_im u
        | exact Complex.abs_le_abs_re_add_abs_im u
    have hu2 : ‖u‖ ≤ 3 / 2 := by
      have : 3 * ε / 16 ≤ 3 / 16 := by linarith
      linarith
    calc ‖(1 + (δ : ℂ) * u)‖ ≤ ‖(1 : ℂ)‖ + ‖(δ : ℂ) * u‖ := norm_add_le _ _
      _ = 1 + δ * ‖u‖ := by
          rw [norm_one, norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hδ0]
      _ ≤ 7 / 4 := by nlinarith [norm_nonneg u]

/-- **Panel hypotheses and the sup bound (7).**  For a panel `[α, α+h] ⊆ [-1+ε, 1-ε]` with
`h ≤ ε/2`, the Fourier integrand is holomorphic on an open neighbourhood of the panel ellipse
and bounded there by `|C| (7/4)^s exp(2π(|Re ξ| 3ε/16 + |Im ξ|))`. -/
theorem fsInt_panel (C δ s ε α h : ℝ) (ξ : ℂ)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s) (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (hα : -1 + ε ≤ α) (hαh : α + h ≤ 1 - ε) (hh0 : 0 < h) (hh1 : h ≤ ε / 2) :
    ∃ U : Set ℂ, IsOpen U ∧ filledE2 ⊆ U ∧
      DifferentiableOn ℂ (fun z : ℂ => fsInt C δ s ξ ((α : ℂ) + (h : ℂ) * z)) U ∧
      ∀ z ∈ filledE2, ‖fsInt C δ s ξ ((α : ℂ) + (h : ℂ) * z)‖
        ≤ |C| * (7 / 4 : ℝ) ^ s
          * Real.exp (2 * Real.pi * (|ξ.re| * (3 * ε / 16) + |ξ.im| * 1)) := by
  refine ⟨{z : ℂ | 0 < (1 - ((α : ℂ) + (h : ℂ) * z) ^ 2).re
      ∧ 0 < (1 + (δ : ℂ) * ((α : ℂ) + (h : ℂ) * z)).re}, ?_, ?_, ?_, ?_⟩
  · have c1 : Continuous (fun z : ℂ => (1 - ((α : ℂ) + (h : ℂ) * z) ^ 2).re) := by fun_prop
    have c2 : Continuous
        (fun z : ℂ => (1 + (δ : ℂ) * ((α : ℂ) + (h : ℂ) * z)).re) := by fun_prop
    exact (isOpen_lt (continuous_const (y := (0 : ℝ))) c1).inter
      (isOpen_lt (continuous_const (y := (0 : ℝ))) c2)
  · intro z hz
    obtain ⟨a1, a2, -⟩ := panel_point_facts δ ε α h z hz hδ0 hδ1 hε0 hε1 hα hαh hh0 hh1
    exact ⟨a1, a2⟩
  · intro z hz
    obtain ⟨hz1, hz2⟩ := hz
    have hw0 : (1 - ((α : ℂ) + (h : ℂ) * z) ^ 2) ≠ 0 := by
      intro h0
      rw [h0] at hz1
      simp at hz1
    have hw : DifferentiableAt ℂ (fun z : ℂ => 1 - ((α : ℂ) + (h : ℂ) * z) ^ 2) z := by
      fun_prop
    have hb : DifferentiableAt ℂ (fun z : ℂ => 1 + (δ : ℂ) * ((α : ℂ) + (h : ℂ) * z)) z := by
      fun_prop
    have hslit : (1 + (δ : ℂ) * ((α : ℂ) + (h : ℂ) * z)) ∈ Complex.slitPlane :=
      Complex.mem_slitPlane_iff.2 (Or.inl hz2)
    have h1 : DifferentiableAt ℂ
        (fun z : ℂ => 1 / (1 - ((α : ℂ) + (h : ℂ) * z) ^ 2)) z :=
      (differentiableAt_const (1 : ℂ)).div hw hw0
    have h2 : DifferentiableAt ℂ
        (fun z : ℂ => Complex.exp (-(1 / (1 - ((α : ℂ) + (h : ℂ) * z) ^ 2)))) z :=
      h1.neg.cexp
    have h3 : DifferentiableAt ℂ
        (fun z : ℂ => (1 + (δ : ℂ) * ((α : ℂ) + (h : ℂ) * z)) ^ (s : ℂ)) z := by
      first
        | exact hb.cpow (differentiableAt_const (s : ℂ)) hslit
        | exact hb.cpow_const hslit
    have h4 : DifferentiableAt ℂ
        (fun z : ℂ => Complex.exp
          (2 * Real.pi * Complex.I * ξ * ((α : ℂ) + (h : ℂ) * z))) z := by
      fun_prop
    have hall : DifferentiableAt ℂ (fun z : ℂ => (C : ℂ)
        * Complex.exp (-(1 / (1 - ((α : ℂ) + (h : ℂ) * z) ^ 2)))
        * (1 + (δ : ℂ) * ((α : ℂ) + (h : ℂ) * z)) ^ (s : ℂ)
        * Complex.exp (2 * Real.pi * Complex.I * ξ * ((α : ℂ) + (h : ℂ) * z))) z :=
      (((differentiableAt_const (C : ℂ)).mul h2).mul h3).mul h4
    exact hall.differentiableWithinAt
  · intro z hz
    obtain ⟨a1, a2, a3, a4, a5⟩ :=
      panel_point_facts δ ε α h z hz hδ0 hδ1 hε0 hε1 hα hαh hh0 hh1
    set u : ℂ := (α : ℂ) + (h : ℂ) * z with hu
    unfold fsInt
    have e1 : ‖Complex.exp (-(1 / (1 - u ^ 2)))‖ ≤ 1 :=
      norm_exp_neg_inv_le _ a1.le
    have e2 : ‖(1 + (δ : ℂ) * u) ^ (s : ℂ)‖ ≤ (7 / 4 : ℝ) ^ s :=
      norm_cpow_real_le _ s _ hs a3
    have e3 := norm_phase_le ξ u (3 * ε / 16) 1 a5 a4
    rw [norm_mul, norm_mul, norm_mul, Complex.norm_real, Real.norm_eq_abs]
    have p1 : 0 ≤ ‖Complex.exp (-(1 / (1 - u ^ 2)))‖ := norm_nonneg _
    have p2 : 0 ≤ ‖(1 + (δ : ℂ) * u) ^ (s : ℂ)‖ := norm_nonneg _
    have p3 : 0 ≤ ‖Complex.exp (2 * Real.pi * Complex.I * ξ * u)‖ := norm_nonneg _
    have q1 : |C| * ‖Complex.exp (-(1 / (1 - u ^ 2)))‖ ≤ |C| * 1 :=
      mul_le_mul_of_nonneg_left e1 (abs_nonneg _)
    have q2 : |C| * ‖Complex.exp (-(1 / (1 - u ^ 2)))‖
        * ‖(1 + (δ : ℂ) * u) ^ (s : ℂ)‖ ≤ |C| * 1 * (7 / 4 : ℝ) ^ s :=
      mul_le_mul q1 e2 p2 (by positivity)
    have q3 := mul_le_mul q2 e3 p3 (by positivity)
    calc _ ≤ |C| * 1 * (7 / 4 : ℝ) ^ s
          * Real.exp (2 * Real.pi * (|ξ.re| * (3 * ε / 16) + |ξ.im| * 1)) := q3
      _ = _ := by ring

end DirichletDivisor
