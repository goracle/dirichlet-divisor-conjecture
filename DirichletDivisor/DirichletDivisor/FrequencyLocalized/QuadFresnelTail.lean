module

public import DirichletDivisor.FrequencyLocalized.QuadOuterAiry

@[expose] public section

set_option linter.style.whitespace false

/-!
# First-order asymptotics of the Fresnel tail (Hiary Lemma 5.5, `(α₁ - θy)^{-r}` reduction)

With `φ(u) = e(-βu²)` and `K = 4πiβ` we have `φ'(u) = -K u φ(u)`.  The explicit antiderivative
`Ψ(u) = φ(u) (A/u + B/u³)`, `A = -1/K`, `B = 1/K²`, satisfies
`Ψ'(u) = φ(u) (1 - 3B/u⁴)`.  Hence for `0 < s ≤ t`
`∫_s^t φ = Ψ(t) - Ψ(s) + 3B ∫_s^t φ u⁻⁴`, with `‖∫_s^t φ u⁻⁴‖ ≤ s⁻³/3`.
Letting `t → ∞` gives the exact first-order expansion
`F∞ - F(s) = φ(s)/(K s) + O(1/(β² s³))`.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

/-- `K = 4πiβ`. -/
noncomputable def fresnelK (β : ℝ) : ℂ := 4 * (Real.pi : ℂ) * Complex.I * (β : ℂ)

theorem fresnelK_ne_zero (β : ℝ) (hβ : 0 < β) : fresnelK β ≠ 0 := by
  unfold fresnelK
  have hπ : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_pos.ne'
  have hb : (β : ℂ) ≠ 0 := by exact_mod_cast hβ.ne'
  exact mul_ne_zero (mul_ne_zero (mul_ne_zero (by norm_num) hπ) Complex.I_ne_zero) hb

theorem fresnelK_norm (β : ℝ) (hβ : 0 < β) : ‖fresnelK β‖ = 4 * Real.pi * β := by
  unfold fresnelK
  rw [norm_mul, norm_mul, norm_mul, Complex.norm_I, Complex.norm_real, Complex.norm_real]
  simp [abs_of_pos hβ, abs_of_pos Real.pi_pos]

theorem quadPhase_zero_real_norm (β x : ℝ) : ‖quadPhase 0 β (x : ℂ)‖ = 1 := by
  have h : (x : ℂ) = (⟨x, 0⟩ : ℂ) := by apply Complex.ext <;> simp
  rw [h, quadPhase_norm]
  simp

/-- Derivative of the complex Gaussian phase `φ(z) = e(-βz²)`. -/
theorem quadPhase_zero_hasDerivAt (β : ℝ) (z : ℂ) :
    HasDerivAt (fun w : ℂ => quadPhase 0 β w)
      (quadPhase 0 β z * (-(fresnelK β * z))) z := by
  have h1 : HasDerivAt (fun w : ℂ => 2 * (Real.pi : ℂ) * Complex.I *
      (((0 : ℝ) : ℂ) * w - (β : ℂ) * w ^ 2))
      (2 * (Real.pi : ℂ) * Complex.I * (((0 : ℝ) : ℂ) * 1 - (β : ℂ) * (2 * z))) z := by
    have hid : HasDerivAt (fun w : ℂ => w) 1 z := hasDerivAt_id z
    have hpow : HasDerivAt (fun w : ℂ => w ^ 2) (2 * z) z := by
      simpa using hasDerivAt_pow 2 z
    exact ((hid.const_mul ((0 : ℝ) : ℂ)).sub (hpow.const_mul (β : ℂ))).const_mul _
  have h2 := h1.cexp
  unfold quadPhase
  convert h2 using 1
  unfold fresnelK
  push_cast
  ring

/-- The explicit antiderivative `Ψ(z) = φ(z) (A/z + B/z³)`, `A = -1/K`, `B = 1/K²`. -/
noncomputable def fresnelPsi (β : ℝ) (z : ℂ) : ℂ :=
  quadPhase 0 β z * ((-1 / fresnelK β) * z⁻¹ + (1 / fresnelK β ^ 2) * (z ^ 3)⁻¹)

theorem fresnelPsi_hasDerivAt (β : ℝ) (hβ : 0 < β) (z : ℂ) (hz : z ≠ 0) :
    HasDerivAt (fresnelPsi β)
      (quadPhase 0 β z * (1 - 3 * (1 / fresnelK β ^ 2) * (z ^ 4)⁻¹)) z := by
  have hK := fresnelK_ne_zero β hβ
  have hz3 : z ^ 3 ≠ 0 := pow_ne_zero 3 hz
  have hinv : HasDerivAt (fun w : ℂ => w⁻¹) (-(z ^ 2)⁻¹) z := hasDerivAt_inv hz
  have hpow3 : HasDerivAt (fun w : ℂ => w ^ 3) (3 * z ^ 2) z := by
    simpa using hasDerivAt_pow 3 z
  have hinv3 : HasDerivAt (fun w : ℂ => (w ^ 3)⁻¹) (-(3 * z ^ 2) / (z ^ 3) ^ 2) z :=
    hpow3.inv hz3
  have hg := (hinv.const_mul (-1 / fresnelK β)).add (hinv3.const_mul (1 / fresnelK β ^ 2))
  have hmul := (quadPhase_zero_hasDerivAt β z).mul hg
  have hmul' : HasDerivAt
      (fun w : ℂ => quadPhase 0 β w *
        ((-1 / fresnelK β) * w⁻¹ + (1 / fresnelK β ^ 2) * (w ^ 3)⁻¹))
      (quadPhase 0 β z * (-(fresnelK β * z)) *
          ((-1 / fresnelK β) * z⁻¹ + (1 / fresnelK β ^ 2) * (z ^ 3)⁻¹) +
        quadPhase 0 β z * ((-1 / fresnelK β) * (-(z ^ 2)⁻¹) +
          (1 / fresnelK β ^ 2) * (-(3 * z ^ 2) / (z ^ 3) ^ 2))) z := hmul
  unfold fresnelPsi
  convert hmul' using 1
  field_simp
  ring

/-- The real-variable derivative along the real axis. -/
theorem fresnelPsi_real_hasDerivAt (β : ℝ) (hβ : 0 < β) (u : ℝ) (hu : u ≠ 0) :
    HasDerivAt (fun x : ℝ => fresnelPsi β (x : ℂ))
      (quadPhase 0 β (u : ℂ) * (1 - 3 * (1 / fresnelK β ^ 2) * ((u : ℂ) ^ 4)⁻¹)) u := by
  have hz : (u : ℂ) ≠ 0 := by exact_mod_cast hu
  exact (fresnelPsi_hasDerivAt β hβ (u : ℂ) hz).comp_ofReal

theorem quadPhase_zero_real_continuous (β : ℝ) :
    Continuous fun x : ℝ => quadPhase 0 β (x : ℂ) :=
  (quadPhase_differentiable 0 β).continuous.comp Complex.continuous_ofReal

/-- **Finite tail identity.** For `0 < s ≤ t`,
`∫_s^t φ = Ψ(t) - Ψ(s) + 3B ∫_s^t φ(u) u⁻⁴ du`. -/
theorem fresnel_tail_identity (β : ℝ) (hβ : 0 < β) (s t : ℝ) (hs : 0 < s) (hst : s ≤ t) :
    (∫ x in s..t, quadPhase 0 β (x : ℂ)) =
      fresnelPsi β (t : ℂ) - fresnelPsi β (s : ℂ) +
        3 * (1 / fresnelK β ^ 2) *
          ∫ x in s..t, quadPhase 0 β (x : ℂ) * ((x : ℂ) ^ 4)⁻¹ := by
  have hcont := quadPhase_zero_real_continuous β
  have hpos : ∀ x ∈ Set.uIcc s t, 0 < x := by
    intro x hx
    rw [Set.uIcc_of_le hst] at hx
    linarith [hx.1]
  have hderiv : ∀ x ∈ Set.uIcc s t,
      HasDerivAt (fun x : ℝ => fresnelPsi β (x : ℂ))
        (quadPhase 0 β (x : ℂ) * (1 - 3 * (1 / fresnelK β ^ 2) * ((x : ℂ) ^ 4)⁻¹)) x :=
    fun x hx => fresnelPsi_real_hasDerivAt β hβ x (hpos x hx).ne'
  have hcI : ContinuousOn (fun x : ℝ =>
      quadPhase 0 β (x : ℂ) * (1 - 3 * (1 / fresnelK β ^ 2) * ((x : ℂ) ^ 4)⁻¹))
      (Set.uIcc s t) := by
    refine hcont.continuousOn.mul (ContinuousOn.sub continuousOn_const ?_)
    refine ContinuousOn.mul continuousOn_const ?_
    refine ContinuousOn.inv₀ (by fun_prop) fun x hx => ?_
    have : (x : ℂ) ≠ 0 := by exact_mod_cast (hpos x hx).ne'
    exact pow_ne_zero 4 this
  have hFTC := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv
    (hcI.intervalIntegrable)
  have hcI2 : ContinuousOn (fun x : ℝ => quadPhase 0 β (x : ℂ) * ((x : ℂ) ^ 4)⁻¹)
      (Set.uIcc s t) := by
    refine hcont.continuousOn.mul (ContinuousOn.inv₀ (by fun_prop) fun x hx => ?_)
    have : (x : ℂ) ≠ 0 := by exact_mod_cast (hpos x hx).ne'
    exact pow_ne_zero 4 this
  have hsplit : (∫ x in s..t,
      quadPhase 0 β (x : ℂ) * (1 - 3 * (1 / fresnelK β ^ 2) * ((x : ℂ) ^ 4)⁻¹)) =
      (∫ x in s..t, quadPhase 0 β (x : ℂ)) -
        3 * (1 / fresnelK β ^ 2) *
          ∫ x in s..t, quadPhase 0 β (x : ℂ) * ((x : ℂ) ^ 4)⁻¹ := by
    have hg2 : IntervalIntegrable (fun x : ℝ =>
        3 * (1 / fresnelK β ^ 2) * (quadPhase 0 β (x : ℂ) * ((x : ℂ) ^ 4)⁻¹))
        MeasureTheory.volume s t :=
      (continuousOn_const.mul hcI2).intervalIntegrable
    have h1 := intervalIntegral.integral_sub (hcont.intervalIntegrable s t) hg2
    have h2 : (∫ x in s..t,
        quadPhase 0 β (x : ℂ) * (1 - 3 * (1 / fresnelK β ^ 2) * ((x : ℂ) ^ 4)⁻¹)) =
        ∫ x in s..t, (quadPhase 0 β (x : ℂ) -
          3 * (1 / fresnelK β ^ 2) * (quadPhase 0 β (x : ℂ) * ((x : ℂ) ^ 4)⁻¹)) :=
      intervalIntegral.integral_congr fun x _ => by ring
    rw [h2, h1, intervalIntegral.integral_const_mul]
  rw [hsplit] at hFTC
  linear_combination hFTC

/-- `‖∫_s^t φ u⁻⁴‖ ≤ s⁻³/3`. -/
theorem fresnel_tail_remainder_le (β : ℝ) (s t : ℝ) (hs : 0 < s) (hst : s ≤ t) :
    ‖∫ x in s..t, quadPhase 0 β (x : ℂ) * ((x : ℂ) ^ 4)⁻¹‖ ≤ 1 / (3 * s ^ 3) := by
  have hpos : ∀ x ∈ Set.uIcc s t, 0 < x := by
    intro x hx
    rw [Set.uIcc_of_le hst] at hx
    linarith [hx.1]
  have hnorm : ∀ x ∈ Set.uIcc s t,
      ‖quadPhase 0 β (x : ℂ) * ((x : ℂ) ^ 4)⁻¹‖ ≤ (x ^ 4)⁻¹ := by
    intro x hx
    rw [norm_mul, quadPhase_zero_real_norm, one_mul, norm_inv, norm_pow, Complex.norm_real,
      Real.norm_eq_abs, abs_of_pos (hpos x hx)]
  have hint : ∫ x in s..t, (x ^ 4)⁻¹ = (s ^ 3)⁻¹ / 3 - (t ^ 3)⁻¹ / 3 := by
    have hd : ∀ x ∈ Set.uIcc s t,
        HasDerivAt (fun x : ℝ => -(x ^ 3)⁻¹ / 3) ((x ^ 4)⁻¹) x := by
      intro x hx
      have hx0 := (hpos x hx).ne'
      have h3 : HasDerivAt (fun x : ℝ => x ^ 3) (3 * x ^ 2) x := by
        simpa using hasDerivAt_pow 3 x
      have := (h3.inv (pow_ne_zero 3 hx0)).neg.div_const 3
      convert this using 1
      field_simp <;> ring
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd]
    · ring
    · exact (continuousOn_id.pow 4 |>.inv₀ fun x hx => pow_ne_zero 4 (hpos x hx).ne')
        |>.intervalIntegrable
  have hle : ‖∫ x in s..t, quadPhase 0 β (x : ℂ) * ((x : ℂ) ^ 4)⁻¹‖ ≤
      ∫ x in s..t, (x ^ 4)⁻¹ := by
    refine (intervalIntegral.norm_integral_le_of_norm_le hst ?_ ?_)
    · exact Filter.Eventually.of_forall fun x hx =>
        hnorm x (by rw [Set.uIcc_of_le hst]; exact ⟨hx.1.le, hx.2⟩)
    · exact (continuousOn_id.pow 4 |>.inv₀ fun x hx => pow_ne_zero 4 (hpos x hx).ne')
        |>.intervalIntegrable
  rw [hint] at hle
  have ht3 : 0 ≤ (t ^ 3)⁻¹ / 3 := by
    have : 0 < t := lt_of_lt_of_le hs hst
    positivity
  calc _ ≤ (s ^ 3)⁻¹ / 3 - (t ^ 3)⁻¹ / 3 := hle
    _ ≤ (s ^ 3)⁻¹ / 3 := by linarith
    _ = 1 / (3 * s ^ 3) := by field_simp

theorem fresnelPsi_norm_le (β : ℝ) (hβ : 0 < β) (t : ℝ) (ht : 1 ≤ t) :
    ‖fresnelPsi β (t : ℂ)‖ ≤ (‖1 / fresnelK β‖ + ‖1 / fresnelK β ^ 2‖) / t := by
  have ht0 : 0 < t := by linarith
  unfold fresnelPsi
  have hφ : ‖quadPhase 0 β (t : ℂ)‖ = 1 := quadPhase_zero_real_norm β t
  have hA : ‖(-1 / fresnelK β) * (t : ℂ)⁻¹‖ ≤ ‖1 / fresnelK β‖ / t := by
    rw [norm_mul, norm_inv, Complex.norm_real, Real.norm_eq_abs, abs_of_pos ht0, neg_div,
      norm_neg, div_eq_mul_inv ‖1 / fresnelK β‖ t]
  have hB : ‖(1 / fresnelK β ^ 2) * ((t : ℂ) ^ 3)⁻¹‖ ≤ ‖1 / fresnelK β ^ 2‖ / t := by
    rw [norm_mul, norm_inv, norm_pow, Complex.norm_real, Real.norm_eq_abs, abs_of_pos ht0]
    have h1 : (t ^ 3)⁻¹ ≤ t⁻¹ := by
      apply inv_anti₀ ht0
      nlinarith [sq_nonneg t, mul_pos ht0 ht0]
    rw [div_eq_mul_inv]
    exact mul_le_mul_of_nonneg_left h1 (norm_nonneg _)
  rw [norm_mul, hφ, one_mul]
  refine (norm_add_le _ _).trans ?_
  calc _ ≤ ‖1 / fresnelK β‖ / t + ‖1 / fresnelK β ^ 2‖ / t := add_le_add hA hB
    _ = _ := by ring

/-- **Exact first-order Fresnel tail.**  For `s > 0`,
`‖(F∞ - F(s)) - φ(s)/(K s)‖ ≤ 2‖B‖ / s³` with `K = 4πiβ`, `‖B‖ = 1/(4πβ)²`,
`φ(s) = e(-βs²)`. -/
theorem fresnelInf_sub_prim_first_order (β s : ℝ) (hβ : 0 < β) (hs : 0 < s) :
    ‖(fresnelInf β - fresnelPrim β s) - quadPhase 0 β (s : ℂ) / (fresnelK β * (s : ℂ))‖ ≤
      2 * ‖1 / fresnelK β ^ 2‖ / s ^ 3 := by
  have hlim := quad_half_line_tendsto' 0 β hβ
  rw [quadHalfLineValue_zero] at hlim
  set E : ℝ → ℂ := fun t =>
    (fresnelPrim β t - fresnelPrim β s) + fresnelPsi β (s : ℂ) with hE
  have hcont := quadPhase_zero_real_continuous β
  have hI : ∀ a b : ℝ, IntervalIntegrable (fun x : ℝ => quadPhase 0 β (x : ℂ))
      MeasureTheory.volume a b := fun a b => hcont.intervalIntegrable a b
  have hbound : ∀ᶠ t : ℝ in atTop, ‖E t‖ ≤
      (‖1 / fresnelK β‖ + ‖1 / fresnelK β ^ 2‖) / t + ‖1 / fresnelK β ^ 2‖ / s ^ 3 := by
    filter_upwards [eventually_ge_atTop (max s 1)] with t ht
    have hst : s ≤ t := le_trans (le_max_left _ _) ht
    have ht1 : 1 ≤ t := le_trans (le_max_right _ _) ht
    have hid := fresnel_tail_identity β hβ s t hs hst
    have hdiff : (∫ x in s..t, quadPhase 0 β (x : ℂ)) =
        fresnelPrim β t - fresnelPrim β s := by
      unfold fresnelPrim
      rw [intervalIntegral.integral_interval_sub_left (hI 0 t) (hI 0 s)]
    have hEeq : E t = fresnelPsi β (t : ℂ) +
        3 * (1 / fresnelK β ^ 2) * ∫ x in s..t, quadPhase 0 β (x : ℂ) * ((x : ℂ) ^ 4)⁻¹ := by
      simp only [hE]
      rw [← hdiff, hid]
      ring
    rw [hEeq]
    refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
    · exact fresnelPsi_norm_le β hβ t ht1
    · rw [norm_mul]
      have hr := fresnel_tail_remainder_le β s t hs hst
      calc ‖3 * (1 / fresnelK β ^ 2)‖ * ‖∫ x in s..t, quadPhase 0 β (x : ℂ) * ((x : ℂ) ^ 4)⁻¹‖
          ≤ ‖3 * (1 / fresnelK β ^ 2)‖ * (1 / (3 * s ^ 3)) := mul_le_mul_of_nonneg_left hr (norm_nonneg _)
        _ = ‖1 / fresnelK β ^ 2‖ / s ^ 3 := by
          rw [norm_mul]
          have : ‖(3 : ℂ)‖ = 3 := by simp
          rw [this]
          field_simp
  have hEt : Tendsto (fun t : ℝ => ‖E t‖) atTop
      (𝓝 ‖(fresnelInf β - fresnelPrim β s) + fresnelPsi β (s : ℂ)‖) := by
    have h1 : Tendsto E atTop (𝓝 ((fresnelInf β - fresnelPrim β s) + fresnelPsi β (s : ℂ))) :=
      (hlim.sub tendsto_const_nhds).add tendsto_const_nhds
    exact h1.norm
  have hg : Tendsto (fun t : ℝ => (‖1 / fresnelK β‖ + ‖1 / fresnelK β ^ 2‖) / t + ‖1 / fresnelK β ^ 2‖ / s ^ 3) atTop
      (𝓝 (0 + ‖1 / fresnelK β ^ 2‖ / s ^ 3)) :=
    (tendsto_const_nhds.div_atTop tendsto_id).add tendsto_const_nhds
  rw [zero_add] at hg
  have hmain : ‖(fresnelInf β - fresnelPrim β s) + fresnelPsi β (s : ℂ)‖ ≤ ‖1 / fresnelK β ^ 2‖ / s ^ 3 :=
    le_of_tendsto_of_tendsto hEt hg hbound
  -- relate `-Ψ(s)` to the first-order term
  have hK := fresnelK_ne_zero β hβ
  have hs0 : (s : ℂ) ≠ 0 := by exact_mod_cast hs.ne'
  have hrel : (fresnelInf β - fresnelPrim β s) - quadPhase 0 β (s : ℂ) / (fresnelK β * (s : ℂ)) =
      ((fresnelInf β - fresnelPrim β s) + fresnelPsi β (s : ℂ)) -
        quadPhase 0 β (s : ℂ) * ((1 / fresnelK β ^ 2) * ((s : ℂ) ^ 3)⁻¹) := by
    unfold fresnelPsi
    field_simp
    ring
  rw [hrel]
  refine (norm_sub_le _ _).trans ?_
  have hφB : ‖quadPhase 0 β (s : ℂ) * ((1 / fresnelK β ^ 2) * ((s : ℂ) ^ 3)⁻¹)‖ = ‖1 / fresnelK β ^ 2‖ / s ^ 3 := by
    rw [norm_mul, quadPhase_zero_real_norm, one_mul, norm_mul, norm_inv, norm_pow,
      Complex.norm_real, Real.norm_eq_abs, abs_of_pos hs] <;> ring
  rw [hφB]
  calc _ ≤ ‖1 / fresnelK β ^ 2‖ / s ^ 3 + ‖1 / fresnelK β ^ 2‖ / s ^ 3 := add_le_add hmain le_rfl
    _ = 2 * ‖1 / fresnelK β ^ 2‖ / s ^ 3 := by ring

end ThreeTen
end DirichletDivisor
