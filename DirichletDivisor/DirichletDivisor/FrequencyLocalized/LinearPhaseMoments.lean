module

public import DirichletDivisor.FrequencyLocalized.QuadSmallBeta

@[expose] public section

set_option linter.style.whitespace false

/-!
# Linear-phase moments (Hiary Lemma 5.5, small-`β` branch; WP C6)

The main terms in `quad_small_beta` are the moments `∫₀^w x^p e(α x) dx`.  For `α ≠ 0`
they satisfy the integration-by-parts recursion
`M_{p+1} = -(w^{p+1} e(αw))/a + ((p+1)/a) M_p`, `a = -2πiα`, `M_0 = (1 - e(αw))/a`,
and the bound `‖M_p‖ ≤ 2 (p+1)! c max(w,c)^p`, `c = 1/(2π|α|)`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The linear-phase moment `∫₀^w x^p e(αx) dx`. -/
noncomputable def linMom (α : ℝ) (p : ℕ) (w : ℝ) : ℂ :=
  ∫ x in (0 : ℝ)..w, ((x : ℂ) ^ p) *
    Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) * (x : ℂ)))

/-- The constant `a = -2πiα`. -/
noncomputable def linA (α : ℝ) : ℂ := -(2 * (Real.pi : ℂ) * Complex.I * (α : ℂ))

theorem linA_ne (α : ℝ) (hα : α ≠ 0) : linA α ≠ 0 := by
  unfold linA
  have h : (2 * (Real.pi : ℂ) * Complex.I * (α : ℂ)) ≠ 0 := by
    simp [Real.pi_ne_zero, hα]
  exact neg_ne_zero.mpr h

theorem linA_norm (α : ℝ) : ‖linA α‖ = 2 * Real.pi * |α| := by
  first
    | (simp [linA, abs_of_pos Real.pi_pos]; done)
    | (simp [linA, abs_of_pos Real.pi_pos]; ring)

theorem lin_exp_norm (α r : ℝ) :
    ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) * (r : ℂ)))‖ = 1 := by
  rw [Complex.norm_exp]
  simp [Complex.mul_re, Complex.mul_im]

theorem linA_exp (α w : ℝ) :
    Complex.exp (-linA α * (w : ℂ)) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) * (w : ℂ))) := by
  congr 1
  unfold linA
  ring

theorem linMom_eq (α : ℝ) (p : ℕ) (w : ℝ) :
    linMom α p w = ∫ r in (0 : ℝ)..w, ((r : ℂ) ^ p) * Complex.exp (-linA α * (r : ℂ)) := by
  unfold linMom
  refine intervalIntegral.integral_congr (fun x _ => ?_)
  dsimp only
  rw [linA_exp]

theorem linMom_zero (α : ℝ) (hα : α ≠ 0) (w : ℝ) :
    linMom α 0 w =
      (1 - Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) * (w : ℂ)))) / linA α := by
  rw [linMom_eq]
  simp only [pow_zero, one_mul]
  rw [exp_moment_zero _ (linA_ne α hα), linA_exp]

theorem linMom_succ (α : ℝ) (hα : α ≠ 0) (p : ℕ) (w : ℝ) :
    linMom α (p + 1) w =
      -((w : ℂ) ^ (p + 1) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) * (w : ℂ)))) / linA α +
        (((p : ℂ) + 1) / linA α) * linMom α p w := by
  rw [linMom_eq, linMom_eq]
  rw [exp_moment_rec _ (linA_ne α hα) p w, linA_exp]

theorem linMom_norm_zero (α w c : ℝ) (hα : α ≠ 0) (hc : c = (2 * Real.pi * |α|)⁻¹) :
    ‖linMom α 0 w‖ ≤ 2 * c := by
  rw [linMom_zero α hα, norm_div, linA_norm, hc, div_eq_mul_inv]
  have hn : ‖(1 : ℂ) - Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) * (w : ℂ)))‖ ≤ 2 := by
    refine (norm_sub_le _ _).trans ?_
    rw [norm_one, lin_exp_norm]
    norm_num
  exact mul_le_mul_of_nonneg_right hn (by positivity)

/-- **Moment bound.** `‖∫₀^w x^p e(αx) dx‖ ≤ 2 (p+1)! c max(w,c)^p`, `c = 1/(2π|α|)`. -/
theorem linMom_norm_le (α w c : ℝ) (hα : α ≠ 0) (hw : 0 ≤ w)
    (hc : c = (2 * Real.pi * |α|)⁻¹) (p : ℕ) :
    ‖linMom α p w‖ ≤ 2 * (((p + 1).factorial : ℕ) : ℝ) * c * (max w c) ^ p := by
  have hc0 : 0 < c := by
    rw [hc]
    have : 0 < |α| := abs_pos.mpr hα
    positivity
  have hcm : c ≤ max w c := le_max_right _ _
  have hwm : w ≤ max w c := le_max_left _ _
  have hm0 : 0 ≤ max w c := hc0.le.trans hcm
  induction p with
  | zero =>
    have h := linMom_norm_zero α w c hα hc
    simpa [Nat.factorial] using h
  | succ p ih =>
    have hrec := linMom_succ α hα p w
    have h1 : ‖-((w : ℂ) ^ (p + 1) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α : ℂ) * (w : ℂ)))) / linA α‖ =
        c * w ^ (p + 1) := by
      rw [norm_div, norm_neg, norm_mul, norm_pow, Complex.norm_real, lin_exp_norm, mul_one,
        linA_norm, Real.norm_eq_abs, abs_of_nonneg hw, hc, div_eq_inv_mul]
    have hpn : ‖(p : ℂ) + 1‖ = (p : ℝ) + 1 := by
      have : ((p : ℂ) + 1) = (((p + 1 : ℕ)) : ℂ) := by push_cast; ring
      rw [this, Complex.norm_natCast]
      push_cast
      ring
    have h2 : ‖(((p : ℂ) + 1) / linA α) * linMom α p w‖ =
        ((p : ℝ) + 1) * c * ‖linMom α p w‖ := by
      rw [norm_mul, norm_div, linA_norm, hpn, hc]
      ring
    have hbd : ‖linMom α (p + 1) w‖ ≤ c * w ^ (p + 1) + ((p : ℝ) + 1) * c * ‖linMom α p w‖ := by
      rw [hrec]
      refine (norm_add_le _ _).trans ?_
      rw [h1, h2]
    have hfac : (((p + 1 + 1).factorial : ℕ) : ℝ) =
        ((p : ℝ) + 1 + 1) * (((p + 1).factorial : ℕ) : ℝ) := by
      rw [Nat.factorial_succ (p + 1)]
      push_cast
      ring
    have hF1 : (1 : ℝ) ≤ (((p + 1).factorial : ℕ) : ℝ) :=
      Nat.one_le_cast.mpr (Nat.factorial_pos _)
    rw [hfac]
    generalize (((p + 1).factorial : ℕ) : ℝ) = F at hF1 ih ⊢
    have hp0 : (0 : ℝ) ≤ (p : ℝ) := Nat.cast_nonneg p
    have t1 : c * w ^ (p + 1) ≤ c * (max w c) ^ (p + 1) :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hw hwm _) hc0.le
    have t2 : ((p : ℝ) + 1) * c * ‖linMom α p w‖ ≤
        ((p : ℝ) + 1) * c * (2 * F * c * (max w c) ^ p) :=
      mul_le_mul_of_nonneg_left ih (by positivity)
    have t3 : ((p : ℝ) + 1) * c * (2 * F * c * (max w c) ^ p) ≤
        ((p : ℝ) + 1) * c * (2 * F * (max w c) * (max w c) ^ p) := by
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      have hF0 : 0 ≤ F := by linarith
      have : 0 ≤ 2 * F * (max w c) ^ p := by positivity
      nlinarith [mul_le_mul_of_nonneg_left hcm this]
    have hX : 0 ≤ c * (max w c) ^ p * max w c := by positivity
    have hF0 : 0 ≤ F := by linarith
    rw [pow_succ] at t1 ⊢
    nlinarith [mul_nonneg hX (sub_nonneg.2 hF1), mul_nonneg hX hF0]

end ThreeTen
end DirichletDivisor
