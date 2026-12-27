module

public import DirichletDivisor.FrequencyLocalized.QuadKTermValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# The rem double integral as a linear functional of the weight, with explicit error calculus
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

/-- The rem double integral as a functional of the weight `G`. -/
noncomputable def remI (c K : ℝ) (j : ℕ) (xa xb q0 q1 q2 : ℝ) (G : ℝ → ℂ) : ℂ :=
  ∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
    ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x

theorem remI_add (c K : ℝ) (j : ℕ) (xa xb q0 q1 q2 : ℝ) (G₁ G₂ : ℝ → ℂ) (h1 : Continuous G₁)
    (h2 : Continuous G₂) :
    remI c K j xa xb q0 q1 q2 (fun x => G₁ x + G₂ x) =
      remI c K j xa xb q0 q1 q2 G₁ + remI c K j xa xb q0 q1 q2 G₂ := by
  unfold remI
  have hairyc := airyPhaseTerm_continuous c 0 0 0 j
  have i1 : IntervalIntegrable (fun y : ℝ => airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G₁ x) volume 0 K :=
    (hairyc.mul (continuous_phase_window q0 q1 q2 xa xb G₁ h1)).intervalIntegrable _ _
  have i2 : IntervalIntegrable (fun y : ℝ => airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G₂ x) volume 0 K :=
    (hairyc.mul (continuous_phase_window q0 q1 q2 xa xb G₂ h2)).intervalIntegrable _ _
  rw [← intervalIntegral.integral_add i1 i2]
  refine intervalIntegral.integral_congr (fun y _ => ?_)
  show _ = _
  rw [← mul_add]
  congr 1
  have ha : IntervalIntegrable (fun x : ℝ => unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G₁ x)
      volume xa xb := ((unitPhase_continuous.comp (by fun_prop)).mul h1).intervalIntegrable _ _
  have hb : IntervalIntegrable (fun x : ℝ => unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G₂ x)
      volume xa xb := ((unitPhase_continuous.comp (by fun_prop)).mul h2).intervalIntegrable _ _
  rw [← intervalIntegral.integral_add ha hb]
  exact intervalIntegral.integral_congr (fun x _ => by show _ = _; ring)

theorem remI_smul (c K : ℝ) (j : ℕ) (xa xb q0 q1 q2 : ℝ) (G : ℝ → ℂ) (γ : ℂ) :
    remI c K j xa xb q0 q1 q2 (fun x => γ * G x) = γ * remI c K j xa xb q0 q1 q2 G := by
  unfold remI
  rw [← intervalIntegral.integral_const_mul]
  refine intervalIntegral.integral_congr (fun y _ => ?_)
  show _ = _
  rw [show (∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * (γ * G x)) =
    γ * ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x by
      rw [← intervalIntegral.integral_const_mul]
      exact intervalIntegral.integral_congr (fun x _ => by show _ = _; ring)]
  ring

theorem remI_sum (c K : ℝ) (j : ℕ) (xa xb q0 q1 q2 : ℝ) (n : ℕ) (G : ℕ → ℝ → ℂ)
    (hG : ∀ k, Continuous (G k)) :
    remI c K j xa xb q0 q1 q2 (fun x => ∑ k ∈ range n, G k x) =
      ∑ k ∈ range n, remI c K j xa xb q0 q1 q2 (G k) := by
  induction n with
  | zero =>
    simp only [Finset.sum_range_zero]
    unfold remI
    simp
  | succ n ih =>
    simp only [Finset.sum_range_succ]
    rw [remI_add c K j xa xb q0 q1 q2 _ _ (continuous_finsetSum _ (fun k _ => hG k)) (hG n), ih]

theorem remI_err (c K : ℝ) (j : ℕ) (xa xb q0 q1 q2 : ℝ) (G G' : ℝ → ℂ) (δ : ℝ)
    (hG : Continuous G) (hG' : Continuous G') (hK : 0 ≤ K) (hxab : xa ≤ xb)
    (h : ∀ x : ℝ, xa ≤ x → x ≤ xb → ‖G x - G' x‖ ≤ δ) :
    ‖remI c K j xa xb q0 q1 q2 G - remI c K j xa xb q0 q1 q2 G'‖ ≤
      K ^ j * K * ((xb - xa) * δ) := by
  have hsub : remI c K j xa xb q0 q1 q2 G - remI c K j xa xb q0 q1 q2 G' =
      remI c K j xa xb q0 q1 q2 (fun x => G x - G' x) := by
    have := remI_add c K j xa xb q0 q1 q2 (fun x => G x - G' x) G' (hG.sub hG') hG'
    simp only [sub_add_cancel] at this
    rw [this]; ring
  rw [hsub]
  unfold remI
  have h1 : ∀ y ∈ Set.uIoc (0 : ℝ) K, ‖airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * (G x - G' x)‖ ≤
      K ^ j * ((xb - xa) * δ) := by
    intro y hy
    rw [Set.uIoc_of_le hK] at hy
    rw [norm_mul]
    have h1 : ‖airyPhaseTerm c 0 0 0 j y‖ ≤ K ^ j :=
      airyPhaseTerm_bound_Icc c 0 0 0 K j hK y (by rw [Set.uIcc_of_le hK]; exact ⟨hy.1.le, hy.2⟩)
    have h2 : ‖∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * (G x - G' x)‖ ≤
        δ * |xb - xa| := by
      refine intervalIntegral.norm_integral_le_of_norm_le_const (fun x hx => ?_)
      rw [Set.uIoc_of_le hxab] at hx
      rw [norm_mul, unitPhase_norm, one_mul]
      exact h x hx.1.le hx.2
    rw [abs_of_nonneg (sub_nonneg.2 hxab)] at h2
    calc _ ≤ K ^ j * (δ * (xb - xa)) :=
          mul_le_mul h1 h2 (norm_nonneg _) (by positivity)
      _ = _ := by ring
  refine (intervalIntegral.norm_integral_le_of_norm_le_const h1).trans ?_
  rw [sub_zero, abs_of_nonneg hK]
  nlinarith [le_refl K]

end ThreeTen
end DirichletDivisor
