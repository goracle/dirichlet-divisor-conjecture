module

public import DirichletDivisor.FrequencyLocalized.QuadFresnel

@[expose] public section

set_option linter.style.whitespace false

/-!
# General first-derivative (van der Corput) test

For a real `C²` phase `φ` with `φ' ≥ λ > 0` and `φ'' ≥ 0` on `[a,b]`,
`‖∫_a^b e(φ(x)) dx‖ ≤ 3/(2πλ)`.  This is the no-stationary-point estimate used for the
`y`-integrals of Hiary's Lemmas 5.5/5.6 away from the saddle region.
Proof: `E = G' + E·c` with `G = E/(2πi φ')` and `c = φ''/(2πi φ'²)`; the remainder is bounded by
`∫ φ''/(2π φ'²) = (1/2π)(1/φ'(a) - 1/φ'(b))`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The unimodular oscillation `e(φ(x)) = exp(2π i φ(x))`. -/
noncomputable def vdcE (φ : ℝ → ℝ) (x : ℝ) : ℂ :=
  Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (φ x : ℂ))

/-- The constant `2π i`. -/
noncomputable def vdcKappa : ℂ := 2 * (Real.pi : ℂ) * Complex.I

theorem vdcE_norm (φ : ℝ → ℝ) (x : ℝ) : ‖vdcE φ x‖ = 1 := by
  unfold vdcE
  rw [Complex.norm_exp]
  simp

theorem vdcKappa_norm : ‖vdcKappa‖ = 2 * Real.pi := by
  unfold vdcKappa
  simp [abs_of_pos Real.pi_pos]

theorem vdcKappa_ne : vdcKappa ≠ 0 := by
  unfold vdcKappa
  simp [Real.pi_ne_zero]

theorem vdc_first_derivative (φ φ' φ'' : ℝ → ℝ) (a b lam : ℝ) (hab : a ≤ b)
    (hlam : 0 < lam)
    (hφ : ∀ x, HasDerivAt φ (φ' x) x) (hφ' : ∀ x, HasDerivAt φ' (φ'' x) x)
    (hφ'' : Continuous φ'')
    (hge : ∀ x ∈ Set.Icc a b, lam ≤ φ' x)
    (hmono : ((∀ x ∈ Set.Icc a b, 0 ≤ φ'' x) ∨ (∀ x ∈ Set.Icc a b, φ'' x ≤ 0))) :
    ‖∫ x in a..b, vdcE φ x‖ ≤ 3 / (2 * Real.pi * lam) := by
  have hpi : (0 : ℝ) < Real.pi := Real.pi_pos
  have hφ'c : Continuous φ' :=
    continuous_iff_continuousAt.2 fun x => (hφ' x).continuousAt
  have hpos : ∀ x ∈ Set.Icc a b, 0 < φ' x :=
    fun x hx => lt_of_lt_of_le hlam (hge x hx)
  have hE : ∀ x, HasDerivAt (vdcE φ)
      (vdcE φ x * (vdcKappa * (φ' x : ℂ))) x := by
    intro x
    have h1 : HasDerivAt (fun y : ℝ => (φ y : ℂ)) (φ' x : ℂ) x :=
      (hφ x).ofReal_comp
    have h2 : HasDerivAt (fun y : ℝ => vdcKappa * (φ y : ℂ))
        (vdcKappa * (φ' x : ℂ)) x := h1.const_mul vdcKappa
    exact h2.cexp
  have hEc : Continuous (vdcE φ) :=
    continuous_iff_continuousAt.2 fun x => (hE x).continuousAt
  -- G and its derivative
  let G : ℝ → ℂ := fun x => vdcE φ x / (vdcKappa * (φ' x : ℂ))
  let cc : ℝ → ℂ := fun x => (φ'' x : ℂ) / (vdcKappa * (φ' x : ℂ) ^ 2)
  let D : ℝ → ℂ := fun x => vdcE φ x - vdcE φ x * cc x
  have hG : ∀ x ∈ Set.uIcc a b, HasDerivAt G (D x) x := by
    intro x hx
    rw [Set.uIcc_of_le hab] at hx
    have hne : (φ' x : ℂ) ≠ 0 := by exact_mod_cast (hpos x hx).ne'
    have hd : HasDerivAt (fun y : ℝ => vdcKappa * (φ' y : ℂ))
        (vdcKappa * (φ'' x : ℂ)) x :=
      ((hφ' x).ofReal_comp).const_mul vdcKappa
    have hden : vdcKappa * (φ' x : ℂ) ≠ 0 := mul_ne_zero vdcKappa_ne hne
    have hq := (hE x).div hd hden
    refine hq.congr_deriv ?_
    have hk := vdcKappa_ne
    simp only [D, cc]
    field_simp
  have hccont : ContinuousOn cc (Set.Icc a b) := by
    apply ContinuousOn.div
    · exact (Complex.continuous_ofReal.comp hφ'').continuousOn
    · exact (continuous_const.mul
        ((Complex.continuous_ofReal.comp hφ'c).pow 2)).continuousOn
    · intro x hx
      have hne : (φ' x : ℂ) ≠ 0 := by exact_mod_cast (hpos x hx).ne'
      exact mul_ne_zero vdcKappa_ne (pow_ne_zero 2 hne)
  have hEcc : ContinuousOn (fun x => vdcE φ x * cc x) (Set.uIcc a b) := by
    rw [Set.uIcc_of_le hab]
    exact hEc.continuousOn.mul hccont
  have hDcont : ContinuousOn D (Set.uIcc a b) := by
    rw [Set.uIcc_of_le hab]
    exact hEc.continuousOn.sub (by
      have := hEcc
      rw [Set.uIcc_of_le hab] at this
      exact this)
  have hDint : IntervalIntegrable D volume a b :=
    hDcont.intervalIntegrable
  have hEccint : IntervalIntegrable (fun x => vdcE φ x * cc x) volume a b :=
    hEcc.intervalIntegrable
  have hFTC : ∫ x in a..b, D x = G b - G a :=
    integral_eq_sub_of_hasDerivAt hG hDint
  have hsplit : ∫ x in a..b, vdcE φ x =
      (∫ x in a..b, D x) + ∫ x in a..b, vdcE φ x * cc x := by
    rw [← intervalIntegral.integral_add hDint hEccint]
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    simp only [D]
    ring
  -- bounds on G
  have hGnorm : ∀ x ∈ Set.Icc a b, ‖G x‖ ≤ 1 / (2 * Real.pi * lam) := by
    intro x hx
    show ‖vdcE φ x / (vdcKappa * (φ' x : ℂ))‖ ≤ _
    rw [norm_div, vdcE_norm, norm_mul, vdcKappa_norm, Complex.norm_real,
      Real.norm_of_nonneg (hpos x hx).le]
    apply one_div_le_one_div_of_le (by positivity)
    exact mul_le_mul_of_nonneg_left (hge x hx) (by positivity)
  -- bound on the remainder
  have hnormcc : ∀ x ∈ Set.Icc a b,
      ‖vdcE φ x * cc x‖ = |φ'' x| / (2 * Real.pi * φ' x ^ 2) := by
    intro x hx
    show ‖vdcE φ x * ((φ'' x : ℂ) / (vdcKappa * (φ' x : ℂ) ^ 2))‖ = _
    rw [norm_mul, vdcE_norm, one_mul, norm_div, norm_mul, norm_pow,
      vdcKappa_norm, Complex.norm_real, Complex.norm_real,
      Real.norm_eq_abs, Real.norm_of_nonneg (hpos x hx).le]
  have hH : ∀ x ∈ Set.uIcc a b,
      HasDerivAt (fun y => -(1 / (2 * Real.pi)) * (φ' y)⁻¹)
        (φ'' x / (2 * Real.pi * φ' x ^ 2)) x := by
    intro x hx
    rw [Set.uIcc_of_le hab] at hx
    have hne : φ' x ≠ 0 := (hpos x hx).ne'
    have h := ((hφ' x).inv hne).const_mul (-(1 / (2 * Real.pi)))
    refine h.congr_deriv ?_
    have hp : Real.pi ≠ 0 := Real.pi_ne_zero
    field_simp
  have hHcont : ContinuousOn (fun x => φ'' x / (2 * Real.pi * φ' x ^ 2))
      (Set.uIcc a b) := by
    rw [Set.uIcc_of_le hab]
    apply ContinuousOn.div hφ''.continuousOn
    · exact (continuous_const.mul (hφ'c.pow 2)).continuousOn
    · intro x hx
      have := hpos x hx
      positivity
  have hHint : IntervalIntegrable
      (fun x => φ'' x / (2 * Real.pi * φ' x ^ 2)) volume a b :=
    hHcont.intervalIntegrable
  have hHFTC : ∫ x in a..b, φ'' x / (2 * Real.pi * φ' x ^ 2) =
      -(1 / (2 * Real.pi)) * (φ' b)⁻¹ - (-(1 / (2 * Real.pi)) * (φ' a)⁻¹) :=
    integral_eq_sub_of_hasDerivAt hH hHint
  have hTail : ‖∫ x in a..b, vdcE φ x * cc x‖ ≤ 1 / (2 * Real.pi * lam) := by
    have h1 := intervalIntegral.norm_integral_le_integral_norm
      (μ := MeasureTheory.volume) (f := fun x => vdcE φ x * cc x) (a := a) (b := b) hab
    have hapos : 0 < (φ' a)⁻¹ := inv_pos.mpr (hpos a ⟨le_rfl, hab⟩)
    have hbpos : 0 < (φ' b)⁻¹ := inv_pos.mpr (hpos b ⟨hab, le_rfl⟩)
    have hainv : (φ' a)⁻¹ ≤ lam⁻¹ := by
      rw [← one_div, ← one_div]
      exact one_div_le_one_div_of_le hlam (hge a ⟨le_rfl, hab⟩)
    have hbinv : (φ' b)⁻¹ ≤ lam⁻¹ := by
      rw [← one_div, ← one_div]
      exact one_div_le_one_div_of_le hlam (hge b ⟨hab, le_rfl⟩)
    have h3 : 0 < 1 / (2 * Real.pi) := by positivity
    have hfin : (1 / (2 * Real.pi)) * lam⁻¹ = 1 / (2 * Real.pi * lam) := by
      field_simp
    rcases hmono with hm | hm
    · have h2 : ∫ x in a..b, ‖vdcE φ x * cc x‖ =
          ∫ x in a..b, φ'' x / (2 * Real.pi * φ' x ^ 2) := by
        refine intervalIntegral.integral_congr (fun x hx => ?_)
        rw [Set.uIcc_of_le hab] at hx
        rw [hnormcc x hx, abs_of_nonneg (hm x hx)]
      rw [h2, hHFTC] at h1
      refine h1.trans ?_
      have h4 : -(1 / (2 * Real.pi)) * (φ' b)⁻¹ -
          (-(1 / (2 * Real.pi)) * (φ' a)⁻¹) ≤
          (1 / (2 * Real.pi)) * lam⁻¹ := by
        nlinarith [mul_pos h3 hbpos, mul_le_mul_of_nonneg_left hainv h3.le]
      exact h4.trans (le_of_eq hfin)
    · have h2 : ∫ x in a..b, ‖vdcE φ x * cc x‖ =
          -(∫ x in a..b, φ'' x / (2 * Real.pi * φ' x ^ 2)) := by
        rw [← intervalIntegral.integral_neg]
        refine intervalIntegral.integral_congr (fun x hx => ?_)
        rw [Set.uIcc_of_le hab] at hx
        rw [hnormcc x hx, abs_of_nonpos (hm x hx), neg_div]
      rw [h2, hHFTC] at h1
      refine h1.trans ?_
      have h4 : -(-(1 / (2 * Real.pi)) * (φ' b)⁻¹ -
          (-(1 / (2 * Real.pi)) * (φ' a)⁻¹)) ≤
          (1 / (2 * Real.pi)) * lam⁻¹ := by
        nlinarith [mul_pos h3 hapos, mul_le_mul_of_nonneg_left hbinv h3.le]
      exact h4.trans (le_of_eq hfin)
  calc
    ‖∫ x in a..b, vdcE φ x‖
        = ‖(G b - G a) + ∫ x in a..b, vdcE φ x * cc x‖ := by
      rw [hsplit, hFTC]
    _ ≤ ‖G b - G a‖ + ‖∫ x in a..b, vdcE φ x * cc x‖ := norm_add_le _ _
    _ ≤ (‖G b‖ + ‖G a‖) + ‖∫ x in a..b, vdcE φ x * cc x‖ := by
      have := norm_sub_le (G b) (G a)
      linarith
    _ ≤ (1 / (2 * Real.pi * lam) + 1 / (2 * Real.pi * lam)) +
          1 / (2 * Real.pi * lam) :=
      add_le_add (add_le_add (hGnorm b ⟨hab, le_rfl⟩) (hGnorm a ⟨le_rfl, hab⟩))
        hTail
    _ = 3 / (2 * Real.pi * lam) := by ring

theorem vdcE_continuous (φ φ' : ℝ → ℝ) (hφ : ∀ x, HasDerivAt φ (φ' x) x) :
    Continuous (vdcE φ) := by
  have hφc : Continuous φ :=
    continuous_iff_continuousAt.2 fun x => (hφ x).continuousAt
  unfold vdcE
  exact Complex.continuous_exp.comp
    (continuous_const.mul (Complex.continuous_ofReal.comp hφc))

/-- **Weighted first-derivative test.**  For a nonnegative nondecreasing `C¹` weight `g`,
`‖∫_a^b g e(φ)‖ ≤ 2 g(b) · 3/(2πλ)`. -/
theorem vdc_weighted (φ φ' φ'' g g' : ℝ → ℝ) (a b lam : ℝ) (hab : a ≤ b)
    (hlam : 0 < lam)
    (hφ : ∀ x, HasDerivAt φ (φ' x) x) (hφ' : ∀ x, HasDerivAt φ' (φ'' x) x)
    (hφ'' : Continuous φ'')
    (hge : ∀ x ∈ Set.Icc a b, lam ≤ φ' x)
    (hmono : ((∀ x ∈ Set.Icc a b, 0 ≤ φ'' x) ∨ (∀ x ∈ Set.Icc a b, φ'' x ≤ 0)))
    (hg : ∀ x, HasDerivAt g (g' x) x) (hg' : Continuous g')
    (hg0 : ∀ x ∈ Set.Icc a b, 0 ≤ g x)
    (hgm : ∀ x ∈ Set.Icc a b, 0 ≤ g' x) :
    ‖∫ x in a..b, (g x : ℂ) * vdcE φ x‖ ≤
      2 * g b * (3 / (2 * Real.pi * lam)) := by
  have hpi : (0 : ℝ) < Real.pi := Real.pi_pos
  have hC : 0 ≤ 3 / (2 * Real.pi * lam) := by positivity
  have hEc := vdcE_continuous φ φ' hφ
  let F : ℝ → ℂ := fun x => ∫ t in a..x, vdcE φ t
  have hFd : ∀ x, HasDerivAt F (vdcE φ x) x := fun x =>
    (hEc.integral_hasStrictDerivAt a x).hasDerivAt
  have hFc : Continuous F :=
    continuous_iff_continuousAt.2 fun x => (hFd x).continuousAt
  have hFa : F a = 0 := by
    simp [F]
  have hFbound : ∀ x ∈ Set.Icc a b, ‖F x‖ ≤ 3 / (2 * Real.pi * lam) := by
    intro x hx
    exact vdc_first_derivative φ φ' φ'' a x lam hx.1 hlam hφ hφ' hφ''
      (fun y hy => hge y ⟨hy.1, hy.2.trans hx.2⟩)
      (hmono.imp (fun h y hy => h y ⟨hy.1, hy.2.trans hx.2⟩)
        (fun h y hy => h y ⟨hy.1, hy.2.trans hx.2⟩))
  have hgc : Continuous g :=
    continuous_iff_continuousAt.2 fun x => (hg x).continuousAt
  have hIBP := intervalIntegral.integral_mul_deriv_eq_deriv_mul
    (a := a) (b := b) (u := fun x => (g x : ℂ)) (u' := fun x => (g' x : ℂ))
    (v := F) (v' := fun x => vdcE φ x)
    (fun x _ => (hg x).ofReal_comp) (fun x _ => hFd x)
    ((Complex.continuous_ofReal.comp hg').intervalIntegrable _ _)
    (hEc.intervalIntegrable _ _)
  rw [hFa, mul_zero, sub_zero] at hIBP
  rw [hIBP]
  have hT : ‖∫ x in a..b, (g' x : ℂ) * F x‖ ≤
      (g b - g a) * (3 / (2 * Real.pi * lam)) := by
    have hint : IntervalIntegrable
        (fun x => g' x * (3 / (2 * Real.pi * lam))) MeasureTheory.volume a b :=
      (hg'.mul continuous_const).intervalIntegrable _ _
    have h1 := intervalIntegral.norm_integral_le_of_norm_le hab
      (f := fun x => (g' x : ℂ) * F x)
      (g := fun x => g' x * (3 / (2 * Real.pi * lam)))
      (Filter.Eventually.of_forall fun x hx => by
        have hx' : x ∈ Set.Icc a b := ⟨hx.1.le, hx.2⟩
        rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg (hgm x hx')]
        exact mul_le_mul_of_nonneg_left (hFbound x hx') (hgm x hx'))
      hint
    refine h1.trans (le_of_eq ?_)
    rw [intervalIntegral.integral_mul_const]
    congr 1
    exact intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun x _ => hg x) ((hg'.intervalIntegrable _ _))
  have hB : ‖(g b : ℂ) * F b‖ ≤ g b * (3 / (2 * Real.pi * lam)) := by
    rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg (hg0 b ⟨hab, le_rfl⟩)]
    exact mul_le_mul_of_nonneg_left (hFbound b ⟨hab, le_rfl⟩)
      (hg0 b ⟨hab, le_rfl⟩)
  have hga := hg0 a ⟨le_rfl, hab⟩
  calc
    ‖(g b : ℂ) * F b - ∫ x in a..b, (g' x : ℂ) * F x‖
        ≤ ‖(g b : ℂ) * F b‖ + ‖∫ x in a..b, (g' x : ℂ) * F x‖ :=
      norm_sub_le _ _
    _ ≤ g b * (3 / (2 * Real.pi * lam)) +
          (g b - g a) * (3 / (2 * Real.pi * lam)) := add_le_add hB hT
    _ ≤ 2 * g b * (3 / (2 * Real.pi * lam)) := by nlinarith [mul_nonneg hga hC]

/-- **Cubic-phase weighted bound without a stationary point.**  For the phase
`φ(y) = c y³ + d y² + e y` with `φ' ≥ λ > 0` and `φ'' ≥ 0` on `[a,b] ⊂ [0,∞)`, and the weight
`(y/K₁)^j`, the oscillatory integral is at most `2 (b/K₁)^j · 3/(2πλ)`. -/
theorem cubic_vdc_weighted (c d e : ℝ) (a b lam K1 : ℝ) (j : ℕ)
    (hab : a ≤ b) (ha : 0 ≤ a) (hlam : 0 < lam) (hK1 : 0 < K1)
    (hge : ∀ x ∈ Set.Icc a b, lam ≤ 3 * c * x ^ 2 + 2 * d * x + e)
    (hmono : ∀ x ∈ Set.Icc a b, 0 ≤ 6 * c * x + 2 * d) :
    ‖∫ x in a..b, (((x / K1) ^ j : ℝ) : ℂ) *
        vdcE (fun y => c * y ^ 3 + d * y ^ 2 + e * y) x‖ ≤
      2 * (b / K1) ^ j * (3 / (2 * Real.pi * lam)) := by
  have hφ : ∀ x : ℝ, HasDerivAt (fun y : ℝ => c * y ^ 3 + d * y ^ 2 + e * y)
      (3 * c * x ^ 2 + 2 * d * x + e) x := by
    intro x
    have h := (((hasDerivAt_pow 3 x).const_mul c).add
      ((hasDerivAt_pow 2 x).const_mul d)).add ((hasDerivAt_id x).const_mul e)
    refine h.congr_deriv ?_
    first
      | (norm_num <;> ring)
      | ring
  have hφ' : ∀ x : ℝ, HasDerivAt (fun y : ℝ => 3 * c * y ^ 2 + 2 * d * y + e)
      (6 * c * x + 2 * d) x := by
    intro x
    have h := ((((hasDerivAt_pow 2 x).const_mul (3 * c)).add
      ((hasDerivAt_id x).const_mul (2 * d))).add_const e)
    refine h.congr_deriv ?_
    first
      | (norm_num <;> ring)
      | ring
  have hφ'' : Continuous (fun x : ℝ => 6 * c * x + 2 * d) := by fun_prop
  have hg : ∀ x : ℝ, HasDerivAt (fun y : ℝ => (y / K1) ^ j)
      ((j : ℝ) * (x / K1) ^ (j - 1) * (1 / K1)) x := by
    intro x
    have h := (hasDerivAt_pow j (x / K1)).comp x
      ((hasDerivAt_id x).div_const K1)
    exact h.congr_deriv (by first | rfl | simp)
  have hg' : Continuous (fun x : ℝ => (j : ℝ) * (x / K1) ^ (j - 1) * (1 / K1)) := by
    fun_prop
  exact (vdc_weighted (fun y => c * y ^ 3 + d * y ^ 2 + e * y)
    (fun y => 3 * c * y ^ 2 + 2 * d * y + e) (fun x => 6 * c * x + 2 * d)
    (fun y => (y / K1) ^ j) (fun x => (j : ℝ) * (x / K1) ^ (j - 1) * (1 / K1))
    a b lam hab hlam hφ hφ' hφ'' hge (Or.inl hmono) hg hg'
    (fun x hx => by
      have : 0 ≤ x := ha.trans hx.1
      positivity)
    (fun x hx => by
      have : 0 ≤ x := ha.trans hx.1
      positivity))

theorem vdcE_neg_conj (φ : ℝ → ℝ) (x : ℝ) :
    vdcE φ x = (starRingEnd ℂ) (vdcE (fun y => -φ y) x) := by
  unfold vdcE
  rw [← Complex.exp_conj]
  congr 1
  have h2 : (starRingEnd ℂ) (2 : ℂ) = 2 := map_ofNat (starRingEnd ℂ) 2
  simp [map_mul, h2, Complex.conj_ofReal, Complex.conj_I] <;> ring

/-- **Mirror case of the weighted first-derivative test** (`φ' ≤ -λ`, `φ'' ≤ 0`), by
conjugation. -/
theorem vdc_weighted_neg (φ φ' φ'' g g' : ℝ → ℝ) (a b lam : ℝ) (hab : a ≤ b)
    (hlam : 0 < lam)
    (hφ : ∀ x, HasDerivAt φ (φ' x) x) (hφ' : ∀ x, HasDerivAt φ' (φ'' x) x)
    (hφ'' : Continuous φ'')
    (hle : ∀ x ∈ Set.Icc a b, φ' x ≤ -lam)
    (hmono : ((∀ x ∈ Set.Icc a b, 0 ≤ φ'' x) ∨ (∀ x ∈ Set.Icc a b, φ'' x ≤ 0)))
    (hg : ∀ x, HasDerivAt g (g' x) x) (hg' : Continuous g')
    (hg0 : ∀ x ∈ Set.Icc a b, 0 ≤ g x)
    (hgm : ∀ x ∈ Set.Icc a b, 0 ≤ g' x) :
    ‖∫ x in a..b, (g x : ℂ) * vdcE φ x‖ ≤
      2 * g b * (3 / (2 * Real.pi * lam)) := by
  have h := vdc_weighted (fun y => -φ y) (fun y => -φ' y) (fun y => -φ'' y)
    g g' a b lam hab hlam (fun x => (hφ x).neg) (fun x => (hφ' x).neg)
    hφ''.neg (fun x hx => by have := hle x hx; linarith)
    (hmono.symm.imp (fun h x hx => by have := h x hx; linarith)
      (fun h x hx => by have := h x hx; linarith)) hg hg' hg0 hgm
  have hconj : ∫ x in a..b, (g x : ℂ) * vdcE φ x =
      (starRingEnd ℂ) (∫ x in a..b, (g x : ℂ) * vdcE (fun y => -φ y) x) := by
    have hc : ∫ x in Set.Ioc a b,
        (starRingEnd ℂ) ((g x : ℂ) * vdcE (fun y => -φ y) x) =
        (starRingEnd ℂ) (∫ x in Set.Ioc a b,
          (g x : ℂ) * vdcE (fun y => -φ y) x) := by
      first
        | exact integral_conj
        | exact MeasureTheory.integral_conj
    rw [intervalIntegral.integral_of_le hab, intervalIntegral.integral_of_le hab,
      ← hc]
    refine MeasureTheory.setIntegral_congr_fun measurableSet_Ioc (fun x _ => ?_)
    show (g x : ℂ) * vdcE φ x =
      (starRingEnd ℂ) ((g x : ℂ) * vdcE (fun y => -φ y) x)
    rw [vdcE_neg_conj φ x, map_mul, Complex.conj_ofReal]
  rw [hconj, RCLike.norm_conj]
  exact h

end ThreeTen
end DirichletDivisor
