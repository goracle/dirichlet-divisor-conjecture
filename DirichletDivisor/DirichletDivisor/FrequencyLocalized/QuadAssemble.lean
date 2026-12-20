module

public import DirichletDivisor.FrequencyLocalized.LinearPhaseMoments

@[expose] public section

set_option linter.style.whitespace false

/-!
# Assembling Hiary Lemma 5.5 / 5.6 for the quadratic phase (WP C6)

`∫₀^b e(αx - βx²) dx` is split at a point `a ≤ b` with `α < 2βa` (no stationary point to the
right of `a`).  The tail `∫_a^b` is bounded by the first-derivative estimate
`quad_interval_le`; the head `∫₀^a` is bounded either by the large-`β` Gaussian estimate
`quad_zero_le` or by the small-`β` Taylor/Airy estimate `quad_small_beta_explicit`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- Large-`β` head bound in terms of the endpoint `a`. -/
theorem quad_zero_le (α β a : ℝ) (hβ : 0 < β) (ha : 0 < a) (hα : α < 2 * β * a) :
    ‖∫ x in (0 : ℝ)..a, quadPhase α β (x : ℂ)‖ ≤
      Real.exp (2 * Real.pi * β * (Real.pi * Real.sqrt 2 * α / (4 * Real.pi * β)) ^ 2) *
          Real.sqrt (Real.pi / (2 * Real.pi * β)) +
        1 / (2 * Real.pi * (2 * β * a - α)) := by
  have hs : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have h2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have hK : (a * Real.sqrt 2) * (Real.sqrt 2 / 2) = a := by
    calc (a * Real.sqrt 2) * (Real.sqrt 2 / 2)
        = a * (Real.sqrt 2 * Real.sqrt 2) / 2 := by ring
      _ = a := by rw [h2]; ring
  have hR : 0 < a * Real.sqrt 2 := mul_pos ha hs
  have h := quad_integral_le α β (a * Real.sqrt 2) hβ hR (by rw [hK]; exact hα)
  rw [hK] at h
  exact h

/-- Split at `a`: head plus first-derivative tail. -/
theorem quad_split_le (α β a b : ℝ) (hβ : 0 < β) (hab : a ≤ b) (hα : α < 2 * β * a) :
    ‖∫ x in (0 : ℝ)..b, quadPhase α β (x : ℂ)‖ ≤
      ‖∫ x in (0 : ℝ)..a, quadPhase α β (x : ℂ)‖ +
        (1 / (Real.sqrt 2 * Real.pi * (2 * β * a - α)) +
          1 / (2 * Real.pi * (2 * β * a - α))) := by
  have hc : Continuous fun x : ℝ => quadPhase α β (x : ℂ) :=
    (quadPhase_differentiable α β).continuous.comp Complex.continuous_ofReal
  rw [← intervalIntegral.integral_add_adjacent_intervals (hc.intervalIntegrable 0 a)
    (hc.intervalIntegrable a b)]
  exact (norm_add_le _ _).trans (add_le_add le_rfl (quad_interval_le α β a b hβ hab hα))

/-- **Lemma 5.5 / 5.6, large `β` assembled.** -/
theorem quad_large_beta_assembled (α β a b : ℝ) (hβ : 0 < β) (ha : 0 < a) (hab : a ≤ b)
    (hα : α < 2 * β * a) :
    ‖∫ x in (0 : ℝ)..b, quadPhase α β (x : ℂ)‖ ≤
      (Real.exp (2 * Real.pi * β * (Real.pi * Real.sqrt 2 * α / (4 * Real.pi * β)) ^ 2) *
          Real.sqrt (Real.pi / (2 * Real.pi * β)) +
        1 / (2 * Real.pi * (2 * β * a - α))) +
      (1 / (Real.sqrt 2 * Real.pi * (2 * β * a - α)) +
        1 / (2 * Real.pi * (2 * β * a - α))) :=
  (quad_split_le α β a b hβ hab hα).trans
    (add_le_add (quad_zero_le α β a hβ ha hα) le_rfl)

/-- **Lemma 5.5 / 5.6, small `β` assembled.** -/
theorem quad_small_beta_assembled (α β a b c : ℝ) (n : ℕ) (hn : 0 < n) (hα0 : α ≠ 0)
    (hβ : 0 < β) (ha : 0 ≤ a) (hab : a ≤ b) (hα : α < 2 * β * a)
    (hz : 2 * Real.pi * β * a ^ 2 ≤ 1) (hc : c = (2 * Real.pi * |α|)⁻¹) :
    ‖∫ x in (0 : ℝ)..b, quadPhase α β (x : ℂ)‖ ≤
      (∑ m ∈ Finset.range n, ((2 * Real.pi * β) ^ m / (m.factorial : ℝ)) *
          (2 * (((2 * m + 1).factorial : ℕ) : ℝ) * c * (max a c) ^ (2 * m)) +
        a * ((2 * Real.pi * β * a ^ 2) ^ n * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹))) +
      (1 / (Real.sqrt 2 * Real.pi * (2 * β * a - α)) +
        1 / (2 * Real.pi * (2 * β * a - α))) :=
  (quad_split_le α β a b hβ hab hα).trans
    (add_le_add
      (quad_small_beta_explicit α β a c n hn hα0 hβ.le ha hz hc) le_rfl)

/-- On the real line the quadratic phase has modulus one. -/
theorem quad_real_norm (α β x : ℝ) : ‖quadPhase α β (x : ℂ)‖ = 1 := by
  have h := quadPhase_norm α β x 0
  have e : Real.exp (-(2 * Real.pi * α * 0) + 4 * Real.pi * β * x * 0) = 1 := by simp
  rw [e] at h
  exact h

/-- Trivial bound `‖∫₀^b e(αx - βx²) dx‖ ≤ b`. -/
theorem quad_trivial_le (α β b : ℝ) (hb : 0 ≤ b) :
    ‖∫ x in (0 : ℝ)..b, quadPhase α β (x : ℂ)‖ ≤ b := by
  have hpt : ∀ x ∈ Set.uIoc (0 : ℝ) b, ‖quadPhase α β (x : ℂ)‖ ≤ 1 :=
    fun x _ => (quad_real_norm α β x).le
  have := intervalIntegral.norm_integral_le_of_norm_le_const hpt
  rw [abs_of_nonneg (by linarith : (0 : ℝ) ≤ b - 0), sub_zero] at this
  linarith

/-- **No stationary point** (`α < 0`): the whole integral is `O(1/|α|)`. -/
theorem quad_neg_alpha_le (α β b : ℝ) (hβ : 0 < β) (hb : 0 ≤ b) (hα : α < 0) :
    ‖∫ x in (0 : ℝ)..b, quadPhase α β (x : ℂ)‖ ≤
      1 / (Real.sqrt 2 * Real.pi * (-α)) + 1 / (2 * Real.pi * (-α)) := by
  have h := quad_split_le α β 0 b hβ hb (by simpa using hα)
  simpa [intervalIntegral.integral_same] using h

/-- **Lemma 5.5, `α < 0` regime, outer `y`-integral.**  With no stationary point for any
`y ∈ [0,K]` (`α - θy < 0` since `θ, y ≥ 0`), the inner `x`-integral is uniformly `O(1/|α|)`,
so the double integral of `y^j e(c y³) ∫₀^w e((α-θy)x - βx²) dx` is at most
`K^{j+1} (1/(√2π|α|) + 1/(2π|α|))`. -/
theorem lemma55_neg_alpha (α β θ c K w : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hw : 0 ≤ w) (hθ : 0 ≤ θ) (hα : α < 0) :
    ‖∫ y in (0 : ℝ)..K,
        (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
          ∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)‖ ≤
      K ^ j * (1 / (Real.sqrt 2 * Real.pi * (-α)) + 1 / (2 * Real.pi * (-α))) * K := by
  have hs : 0 < -α := by linarith
  have hs2 : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hB : ∀ y ∈ Set.uIoc (0 : ℝ) K,
      ‖(((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
          ∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)‖ ≤
        K ^ j * (1 / (Real.sqrt 2 * Real.pi * (-α)) + 1 / (2 * Real.pi * (-α))) := by
    intro y hy
    rw [Set.uIoc_of_le hK] at hy
    obtain ⟨hy0, hyK⟩ := hy
    have hyθ : 0 ≤ θ * y := mul_nonneg hθ hy0.le
    have hneg : α - θ * y < 0 := by linarith
    have hin := quad_neg_alpha_le (α - θ * y) β w hβ hw hneg
    have hst : -α ≤ -(α - θ * y) := by linarith
    have h1 : 1 / (Real.sqrt 2 * Real.pi * (-(α - θ * y))) ≤
        1 / (Real.sqrt 2 * Real.pi * (-α)) :=
      one_div_le_one_div_of_le (mul_pos (mul_pos hs2 Real.pi_pos) hs)
        (mul_le_mul_of_nonneg_left hst (mul_pos hs2 Real.pi_pos).le)
    have h2 : 1 / (2 * Real.pi * (-(α - θ * y))) ≤ 1 / (2 * Real.pi * (-α)) :=
      one_div_le_one_div_of_le (mul_pos (mul_pos two_pos Real.pi_pos) hs)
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

/-- **Stationary point beyond the interval** (`α > 2βb`): reflecting `x ↦ b - x` turns the
phase into `e(αb - βb²) · e((2βb - α)u - βu²)` with a negative linear coefficient, so the
integral is `O(1/(α - 2βb))`. -/
theorem quad_far_alpha_le (α β b : ℝ) (hβ : 0 < β) (hb : 0 ≤ b) (hα : 2 * β * b < α) :
    ‖∫ x in (0 : ℝ)..b, quadPhase α β (x : ℂ)‖ ≤
      1 / (Real.sqrt 2 * Real.pi * (α - 2 * β * b)) + 1 / (2 * Real.pi * (α - 2 * β * b)) := by
  have hneg : 2 * β * b - α < 0 := by linarith
  have h := quad_neg_alpha_le (2 * β * b - α) β b hβ hb hneg
  have e : -(2 * β * b - α) = α - 2 * β * b := by ring
  rw [e] at h
  have hrefl : (∫ x in (0 : ℝ)..b, quadPhase α β (x : ℂ)) =
      ∫ u in (0 : ℝ)..b, quadPhase α β ((b - u : ℝ) : ℂ) := by
    have := intervalIntegral.integral_comp_sub_left
      (fun x : ℝ => quadPhase α β (x : ℂ)) (a := 0) (b := b) b
    simp only [sub_zero, sub_self] at this
    exact this.symm
  have hpt : ∀ u : ℝ, quadPhase α β ((b - u : ℝ) : ℂ) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((α * b - β * b ^ 2 : ℝ)) : ℂ)) *
        quadPhase (2 * β * b - α) β (u : ℂ) := by
    intro u
    unfold quadPhase
    rw [← Complex.exp_add]
    congr 1
    push_cast
    ring
  have hC : ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((α * b - β * b ^ 2 : ℝ)) : ℂ))‖ = 1 := by
    have := lin_exp_norm (α * b - β * b ^ 2) 1
    simpa using this
  rw [hrefl]
  simp_rw [hpt]
  rw [intervalIntegral.integral_const_mul, norm_mul, hC, one_mul]
  exact h

/-- The Gaussian exponent in `quad_zero_le` simplifies to `π α² / (4β)`. -/
theorem quad_gauss_exponent (α β : ℝ) (hβ : 0 < β) :
    2 * Real.pi * β * (Real.pi * Real.sqrt 2 * α / (4 * Real.pi * β)) ^ 2 =
      Real.pi * α ^ 2 / (4 * β) := by
  have h2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  have hb : β ≠ 0 := hβ.ne'
  rw [div_pow, mul_pow, mul_pow, h2]
  field_simp
  ring

/-- Simplified head bound. -/
theorem quad_zero_le_simple (α β a : ℝ) (hβ : 0 < β) (ha : 0 < a) (hα : α < 2 * β * a) :
    ‖∫ x in (0 : ℝ)..a, quadPhase α β (x : ℂ)‖ ≤
      Real.exp (Real.pi * α ^ 2 / (4 * β)) * Real.sqrt (Real.pi / (2 * Real.pi * β)) +
        1 / (2 * Real.pi * (2 * β * a - α)) := by
  have h := quad_zero_le α β a hβ ha hα
  rw [quad_gauss_exponent α β hβ] at h
  exact h

end ThreeTen
end DirichletDivisor
