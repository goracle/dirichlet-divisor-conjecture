module

public import DirichletDivisor.FrequencyLocalized.QuadAssemble

@[expose] public section

set_option linter.style.whitespace false

/-!
# Uniform van der Corput bound for the quadratic phase (WP C6)

Completing the square, `e(αx - βx²) = e(α²/(4β)) · e(-β (x - α/(2β))²)`, so
`∫₀^b e(αx - βx²) dx` is a unimodular constant times a Fresnel integral
`∫_{-x₀}^{b-x₀} e(-β u²) du`.  The Fresnel integral over any interval is `O(1/√β)`:
`quad_uniform_le : ‖∫₀^b e(αx - βx²) dx‖ ≤ 4/√β` for every `α`, `b ≥ 0`, `β > 0`.
This avoids the `exp(π α²/(4β))` loss of the origin-centred rotation.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quadPhase_zero_even (β x : ℝ) :
    quadPhase 0 β (((-x : ℝ)) : ℂ) = quadPhase 0 β (x : ℂ) := by
  unfold quadPhase
  congr 1
  push_cast
  ring

/-- Fresnel integral over `[0, L]`, `L ≥ 0`. -/
theorem fresnel_pos_le (β L : ℝ) (hβ : 0 < β) (hL : 0 ≤ L) :
    ‖∫ x in (0 : ℝ)..L, quadPhase 0 β (x : ℂ)‖ ≤ 2 / Real.sqrt β := by
  have ht : 0 < Real.sqrt β := Real.sqrt_pos.mpr hβ
  have hts : Real.sqrt β ^ 2 = β := Real.sq_sqrt hβ.le
  generalize Real.sqrt β = t at ht hts ⊢
  by_cases hsmall : L < 1 / t
  · have h := quad_trivial_le 0 β L hL
    have h1 : 1 / t ≤ 2 / t :=
      div_le_div_of_nonneg_right (by norm_num) ht.le
    linarith
  · have hsmall' : 1 / t ≤ L := not_lt.mp hsmall
    have hLpos : 0 < L := lt_of_lt_of_le (by positivity) hsmall'
    have hpos : 0 < 2 * β * L := by positivity
    have h := quad_zero_le_simple 0 β L hβ hLpos (by linarith)
    have e0 : Real.exp (Real.pi * (0 : ℝ) ^ 2 / (4 * β)) = 1 := by simp
    rw [e0, one_mul, sub_zero] at h
    have hsq : Real.sqrt (Real.pi / (2 * Real.pi * β)) ≤ 1 / t := by
      refine Real.sqrt_le_iff.mpr ⟨by positivity, ?_⟩
      rw [div_pow, one_pow, hts]
      rw [div_le_div_iff₀ (by positivity) hβ]
      have : 0 < Real.pi * β := by positivity
      nlinarith
    have htL : 1 ≤ t * L := by
      have := mul_le_mul_of_nonneg_left hsmall' ht.le
      rwa [mul_one_div_cancel ht.ne'] at this
    have hbL : t ≤ β * L := by nlinarith
    have hgap : 1 / (2 * Real.pi * (2 * β * L)) ≤ 1 / t := by
      apply one_div_le_one_div_of_le ht
      nlinarith [Real.pi_gt_three]
    have h2 : 2 / t = 1 / t + 1 / t := by ring
    linarith

/-- Fresnel integral from `0` to an arbitrary real endpoint. -/
theorem fresnel_le (β L : ℝ) (hβ : 0 < β) :
    ‖∫ x in (0 : ℝ)..L, quadPhase 0 β (x : ℂ)‖ ≤ 2 / Real.sqrt β := by
  rcases le_or_gt 0 L with hL | hL
  · exact fresnel_pos_le β L hβ hL
  · have h := fresnel_pos_le β (-L) hβ (by linarith)
    have hcomp := intervalIntegral.integral_comp_neg (a := 0) (b := -L)
      (fun x : ℝ => quadPhase 0 β (x : ℂ))
    beta_reduce at hcomp
    simp only [quadPhase_zero_even, neg_neg, neg_zero] at hcomp
    rw [intervalIntegral.integral_symm L 0, norm_neg, ← hcomp]
    exact h

/-- **Uniform van der Corput bound**: for every `α`, `β > 0`, `b ≥ 0`. -/
theorem quad_uniform_le (α β b : ℝ) (hβ : 0 < β) (hb : 0 ≤ b) :
    ‖∫ x in (0 : ℝ)..b, quadPhase α β (x : ℂ)‖ ≤ 4 / Real.sqrt β := by
  have hβc : (β : ℂ) ≠ 0 := by exact_mod_cast hβ.ne'
  have hpt : ∀ x : ℝ, quadPhase α β (x : ℂ) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((α ^ 2 / (4 * β) : ℝ)) : ℂ)) *
        quadPhase 0 β ((x - α / (2 * β) : ℝ) : ℂ) := by
    intro x
    unfold quadPhase
    rw [← Complex.exp_add]
    congr 1
    push_cast
    field_simp
    ring
  have hC : ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      (((α ^ 2 / (4 * β) : ℝ)) : ℂ))‖ = 1 := by
    have := lin_exp_norm (α ^ 2 / (4 * β)) 1
    simpa using this
  have hc : Continuous fun x : ℝ => quadPhase 0 β (x : ℂ) :=
    (quadPhase_differentiable 0 β).continuous.comp Complex.continuous_ofReal
  have hshift := intervalIntegral.integral_comp_sub_right (a := 0) (b := b)
    (fun x : ℝ => quadPhase 0 β (x : ℂ)) (α / (2 * β))
  beta_reduce at hshift
  simp_rw [hpt]
  rw [intervalIntegral.integral_const_mul, norm_mul, hC, one_mul, hshift]
  have hi1 : IntervalIntegrable (fun x : ℝ => quadPhase 0 β (x : ℂ)) MeasureTheory.volume
      (0 - α / (2 * β)) 0 := hc.intervalIntegrable _ _
  have hi2 : IntervalIntegrable (fun x : ℝ => quadPhase 0 β (x : ℂ)) MeasureTheory.volume
      0 (b - α / (2 * β)) := hc.intervalIntegrable _ _
  have hsplit := intervalIntegral.integral_add_adjacent_intervals hi1 hi2
  rw [← hsplit]
  refine (norm_add_le _ _).trans ?_
  have h1 : ‖∫ x in (0 - α / (2 * β))..0, quadPhase 0 β (x : ℂ)‖ ≤ 2 / Real.sqrt β := by
    have := fresnel_le β (0 - α / (2 * β)) hβ
    rw [intervalIntegral.integral_symm (0 - α / (2 * β)) 0, norm_neg] at this
    exact this
  have h2 := fresnel_le β (b - α / (2 * β)) hβ
  have h3 : 4 / Real.sqrt β = 2 / Real.sqrt β + 2 / Real.sqrt β := by ring
  linarith

/-- **Lemma 5.5, outer `y`-integral, uniform in `α` and `θ`.**  The inner `x`-integral is
`O(1/√β)` for every `y`, hence the double integral of `y^j e(c y³) ∫₀^w e((α-θy)x - βx²) dx`
over `y ∈ [0,K]` is at most `K^{j+1} · 4/√β`. -/
theorem lemma55_uniform (α β θ c K w : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K) (hw : 0 ≤ w) :
    ‖∫ y in (0 : ℝ)..K,
        (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
          ∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)‖ ≤
      K ^ j * (4 / Real.sqrt β) * K := by
  have hB : ∀ y ∈ Set.uIoc (0 : ℝ) K,
      ‖(((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
          ∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)‖ ≤
        K ^ j * (4 / Real.sqrt β) := by
    intro y hy
    rw [Set.uIoc_of_le hK] at hy
    obtain ⟨hy0, hyK⟩ := hy
    have hinner := quad_uniform_le (α - θ * y) β w hβ hw
    have hexp : ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))‖ = 1 := by
      have := lin_exp_norm (c * y ^ 3) 1
      push_cast at this
      simpa using this
    rw [norm_mul, norm_mul, hexp, mul_one, norm_pow, Complex.norm_real, Real.norm_eq_abs,
      abs_of_nonneg hy0.le]
    exact mul_le_mul (pow_le_pow_left₀ hy0.le hyK j) hinner (norm_nonneg _) (pow_nonneg hK j)
  have := intervalIntegral.norm_integral_le_of_norm_le_const hB
  rw [abs_of_nonneg (by linarith : (0 : ℝ) ≤ K - 0), sub_zero] at this
  exact this

/-- **Uniform bound on an arbitrary interval** (Lemma 5.6 tail, any `a, b`). -/
theorem quad_uniform_interval_le (α β a b : ℝ) (hβ : 0 < β) :
    ‖∫ x in a..b, quadPhase α β (x : ℂ)‖ ≤ 4 / Real.sqrt β := by
  have hβc : (β : ℂ) ≠ 0 := by exact_mod_cast hβ.ne'
  have hpt : ∀ x : ℝ, quadPhase α β (x : ℂ) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((α ^ 2 / (4 * β) : ℝ)) : ℂ)) *
        quadPhase 0 β ((x - α / (2 * β) : ℝ) : ℂ) := by
    intro x
    unfold quadPhase
    rw [← Complex.exp_add]
    congr 1
    push_cast
    field_simp
    ring
  have hC : ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      (((α ^ 2 / (4 * β) : ℝ)) : ℂ))‖ = 1 := by
    have := lin_exp_norm (α ^ 2 / (4 * β)) 1
    simpa using this
  have hc : Continuous fun x : ℝ => quadPhase 0 β (x : ℂ) :=
    (quadPhase_differentiable 0 β).continuous.comp Complex.continuous_ofReal
  have hshift := intervalIntegral.integral_comp_sub_right (a := a) (b := b)
    (fun x : ℝ => quadPhase 0 β (x : ℂ)) (α / (2 * β))
  beta_reduce at hshift
  simp_rw [hpt]
  rw [intervalIntegral.integral_const_mul, norm_mul, hC, one_mul, hshift]
  have hi1 : IntervalIntegrable (fun x : ℝ => quadPhase 0 β (x : ℂ)) MeasureTheory.volume
      0 (b - α / (2 * β)) := hc.intervalIntegrable _ _
  have hi2 : IntervalIntegrable (fun x : ℝ => quadPhase 0 β (x : ℂ)) MeasureTheory.volume
      0 (a - α / (2 * β)) := hc.intervalIntegrable _ _
  have hs := intervalIntegral.integral_interval_sub_left hi1 hi2
  rw [← hs]
  refine (norm_sub_le _ _).trans ?_
  have h1 := fresnel_le β (b - α / (2 * β)) hβ
  have h2 := fresnel_le β (a - α / (2 * β)) hβ
  have h3 : 4 / Real.sqrt β = 2 / Real.sqrt β + 2 / Real.sqrt β := by ring
  linarith

/-- **The infinite tail converges** (Lemma 5.6): `∫_a^n e(αx - βx²) dx` converges as
`n → ∞` along the naturals, and the limit has norm at most `4/√β`. -/
theorem quad_tail_converges (α β a : ℝ) (hβ : 0 < β) :
    ∃ L : ℂ, Filter.Tendsto (fun n : ℕ => ∫ x in a..(n : ℝ), quadPhase α β (x : ℂ))
        Filter.atTop (nhds L) ∧ ‖L‖ ≤ 4 / Real.sqrt β := by
  have hc : Continuous fun x : ℝ => quadPhase α β (x : ℂ) :=
    (quadPhase_differentiable α β).continuous.comp Complex.continuous_ofReal
  have hI : ∀ s t : ℝ, IntervalIntegrable (fun x : ℝ => quadPhase α β (x : ℂ))
      MeasureTheory.volume s t := fun s t => hc.intervalIntegrable s t
  have hs2 : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hK0 : 0 < 1 / (Real.sqrt 2 * Real.pi) + 1 / (2 * Real.pi) := by positivity
  have hcauchy : CauchySeq (fun n : ℕ => ∫ x in a..(n : ℝ), quadPhase α β (x : ℂ)) := by
    rw [Metric.cauchySeq_iff']
    intro ε hε
    obtain ⟨N, hN⟩ := exists_nat_gt
      (((1 / (Real.sqrt 2 * Real.pi) + 1 / (2 * Real.pi)) / ε + α) / (2 * β))
    refine ⟨N, fun n hn => ?_⟩
    have hN' := (div_lt_iff₀ (by positivity : (0 : ℝ) < 2 * β)).mp hN
    have hgt : (1 / (Real.sqrt 2 * Real.pi) + 1 / (2 * Real.pi)) / ε < 2 * β * N - α := by
      nlinarith
    have hg : 0 < 2 * β * N - α := lt_trans (by positivity) hgt
    have hlt : α < 2 * β * N := by linarith
    have hint := intervalIntegral.integral_interval_sub_left
      (hI a (n : ℝ)) (hI a (N : ℝ))
    rw [dist_eq_norm, hint]
    have hb := quad_interval_le α β (N : ℝ) (n : ℝ) hβ (Nat.cast_le.mpr hn) hlt
    have key : 1 / (Real.sqrt 2 * Real.pi * (2 * β * N - α)) +
        1 / (2 * Real.pi * (2 * β * N - α)) =
        (1 / (Real.sqrt 2 * Real.pi) + 1 / (2 * Real.pi)) / (2 * β * N - α) := by
      field_simp
    rw [key] at hb
    refine hb.trans_lt ?_
    rw [div_lt_iff₀ hg]
    have := (div_lt_iff₀ hε).mp hgt
    linarith
  obtain ⟨L, hL⟩ := cauchySeq_tendsto_of_complete hcauchy
  exact ⟨L, hL, le_of_tendsto' hL.norm
    (fun n => quad_uniform_interval_le α β a (n : ℝ) hβ)⟩

/-- **Lemma 5.5, stationary point beyond the interval for every `y`.**  If
`α - θK > 2βw` (and `θ ≥ 0`), then for each `y ∈ [0,K]` the coefficient `α - θy` exceeds `2βw`,
so the inner integral is `O(1/(α - θK - 2βw))` by `quad_far_alpha_le`, uniformly in `y`. -/
theorem lemma55_far (α β θ c K w : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K) (hw : 0 ≤ w)
    (hθ : 0 ≤ θ) (hα : 2 * β * w + θ * K < α) :
    ‖∫ y in (0 : ℝ)..K,
        (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
          ∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)‖ ≤
      K ^ j * (1 / (Real.sqrt 2 * Real.pi * (α - θ * K - 2 * β * w)) +
        1 / (2 * Real.pi * (α - θ * K - 2 * β * w))) * K := by
  have hs2 : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hg : 0 < α - θ * K - 2 * β * w := by linarith
  have hB : ∀ y ∈ Set.uIoc (0 : ℝ) K,
      ‖(((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
          ∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)‖ ≤
        K ^ j * (1 / (Real.sqrt 2 * Real.pi * (α - θ * K - 2 * β * w)) +
          1 / (2 * Real.pi * (α - θ * K - 2 * β * w))) := by
    intro y hy
    rw [Set.uIoc_of_le hK] at hy
    obtain ⟨hy0, hyK⟩ := hy
    have hθy : θ * y ≤ θ * K := mul_le_mul_of_nonneg_left hyK hθ
    have hgy : 2 * β * w < α - θ * y := by linarith
    have hin := quad_far_alpha_le (α - θ * y) β w hβ hw hgy
    have hst : α - θ * K - 2 * β * w ≤ (α - θ * y) - 2 * β * w := by linarith
    have h1 : 1 / (Real.sqrt 2 * Real.pi * ((α - θ * y) - 2 * β * w)) ≤
        1 / (Real.sqrt 2 * Real.pi * (α - θ * K - 2 * β * w)) :=
      one_div_le_one_div_of_le (mul_pos (mul_pos hs2 Real.pi_pos) hg)
        (mul_le_mul_of_nonneg_left hst (mul_pos hs2 Real.pi_pos).le)
    have h2 : 1 / (2 * Real.pi * ((α - θ * y) - 2 * β * w)) ≤
        1 / (2 * Real.pi * (α - θ * K - 2 * β * w)) :=
      one_div_le_one_div_of_le (mul_pos (mul_pos two_pos Real.pi_pos) hg)
        (mul_le_mul_of_nonneg_left hst (mul_pos two_pos Real.pi_pos).le)
    have hinner := hin.trans (add_le_add h1 h2)
    have hexp : ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))‖ = 1 := by
      have := lin_exp_norm (c * y ^ 3) 1
      push_cast at this
      simpa using this
    rw [norm_mul, norm_mul, hexp, mul_one, norm_pow, Complex.norm_real, Real.norm_eq_abs,
      abs_of_nonneg hy0.le]
    exact mul_le_mul (pow_le_pow_left₀ hy0.le hyK j) hinner (norm_nonneg _) (pow_nonneg hK j)
  have := intervalIntegral.norm_integral_le_of_norm_le_const hB
  rw [abs_of_nonneg (by linarith : (0 : ℝ) ≤ K - 0), sub_zero] at this
  exact this

end ThreeTen
end DirichletDivisor
