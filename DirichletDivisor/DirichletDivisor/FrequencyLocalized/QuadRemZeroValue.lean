module

public import DirichletDivisor.FrequencyLocalized.QuadRemTermPosValue
public import DirichletDivisor.FrequencyLocalized.QuadRemEv

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit perturbation to `q₂ = 0`
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem rem_perturb_of (c K : ℝ) (j : ℕ) (xa xb q0 q1 q2 q2' B : ℝ) (G : ℝ → ℂ) (hG : Continuous G)
    (hK : 0 ≤ K) (hxab : xa ≤ xb) (hB : ∀ x : ℝ, xa ≤ x → x ≤ xb → ‖G x‖ ≤ B)
    (V : ℂ) (d : ℝ) (hv : ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2' * x ^ 2 + x * y) * G x) - V‖ ≤ d) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) - V‖ ≤
      d + K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2)))) := by
  set I0 := ∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x with hI0
  set I1 := ∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2' * x ^ 2 + x * y) * G x with hI1
  have hairyc := airyPhaseTerm_continuous c 0 0 0 j
  have hc0 : IntervalIntegrable (fun y : ℝ => airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) volume 0 K :=
    (hairyc.mul (continuous_phase_window q0 q1 q2 xa xb G hG)).intervalIntegrable _ _
  have hc1 : IntervalIntegrable (fun y : ℝ => airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2' * x ^ 2 + x * y) * G x) volume 0 K :=
    (hairyc.mul (continuous_phase_window q0 q1 q2' xa xb G hG)).intervalIntegrable _ _
  have hsub : I0 - I1 = ∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
      ((∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) -
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2' * x ^ 2 + x * y) * G x) := by
    rw [hI0, hI1, ← intervalIntegral.integral_sub hc0 hc1]
    exact intervalIntegral.integral_congr (fun y _ => by show _ = _; rw [mul_sub])
  have hbd : ‖I0 - I1‖ ≤ K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2)))) := by
    rw [hsub]
    refine (intervalIntegral.norm_integral_le_of_norm_le_const (C := K ^ j *
      ((xb - xa) * (B * (2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2))))) (fun y hy => ?_)).trans
      (by rw [sub_zero, abs_of_nonneg hK]; nlinarith [le_refl K])
    rw [Set.uIoc_of_le hK] at hy
    rw [norm_mul]
    have h1 : ‖airyPhaseTerm c 0 0 0 j y‖ ≤ K ^ j :=
      airyPhaseTerm_bound_Icc c 0 0 0 K j hK y (by rw [Set.uIcc_of_le hK]; exact ⟨hy.1.le, hy.2⟩)
    have hI : ‖(∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) -
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2' * x ^ 2 + x * y) * G x‖ ≤
        (B * (2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2))) * |xb - xa| := by
      have hi0 : IntervalIntegrable (fun x : ℝ => unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x)
          volume xa xb :=
        ((unitPhase_continuous.comp (by fun_prop)).mul hG).intervalIntegrable _ _
      have hi1 : IntervalIntegrable (fun x : ℝ => unitPhase (q0 + q1 * x + q2' * x ^ 2 + x * y) * G x)
          volume xa xb :=
        ((unitPhase_continuous.comp (by fun_prop)).mul hG).intervalIntegrable _ _
      rw [← intervalIntegral.integral_sub hi0 hi1]
      refine intervalIntegral.norm_integral_le_of_norm_le_const (fun x hx => ?_)
      rw [Set.uIoc_of_le hxab] at hx
      rw [← sub_mul, norm_mul]
      have hx2 : x ^ 2 ≤ (|xa| + |xb|) ^ 2 := by
        have : |x| ≤ |xa| + |xb| := by
          rcases abs_cases x with ⟨h, _⟩ | ⟨h, _⟩ <;>
            rcases abs_cases xa with ⟨h2, _⟩ | ⟨h2, _⟩ <;>
            rcases abs_cases xb with ⟨h3, _⟩ | ⟨h3, _⟩ <;> linarith [hx.1, hx.2]
        calc x ^ 2 = |x| ^ 2 := (sq_abs x).symm
          _ ≤ _ := pow_le_pow_left₀ (abs_nonneg x) this 2
      have hdiff : ‖unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) -
          unitPhase (q0 + q1 * x + q2' * x ^ 2 + x * y)‖ ≤
          2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2) := by
        refine (norm_unitPhase_sub_le_tight _ _).trans ?_
        have : |q0 + q1 * x + q2 * x ^ 2 + x * y - (q0 + q1 * x + q2' * x ^ 2 + x * y)| =
            |q2 - q2'| * x ^ 2 := by
          rw [show q0 + q1 * x + q2 * x ^ 2 + x * y - (q0 + q1 * x + q2' * x ^ 2 + x * y) =
            (q2 - q2') * x ^ 2 by ring, abs_mul, abs_of_nonneg (sq_nonneg x)]
        rw [this]
        have := Real.pi_pos
        nlinarith [mul_le_mul_of_nonneg_left hx2 (abs_nonneg (q2 - q2'))]
      calc _ ≤ (2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2)) * B :=
            mul_le_mul hdiff (hB x hx.1.le hx.2) (norm_nonneg _) (by positivity)
        _ = _ := by ring
    rw [abs_of_nonneg (sub_nonneg.2 hxab)] at hI
    calc _ ≤ K ^ j * ((B * (2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2))) * (xb - xa)) :=
          mul_le_mul h1 hI (norm_nonneg _) (by positivity)
      _ = _ := by ring
  calc _ = ‖(I0 - I1) + (I1 - V)‖ := by congr 1; ring
    _ ≤ _ := (norm_add_le _ _).trans (by linarith [hbd, hv])

/-- `q₂ = 0`: perturb to `q₂ = -η` (explicit `η > 0`) and use the negative-`q₂` explicit value. -/
theorem rem_term_value_zero (q0 q1 η c K xa xb ε εA εP B : ℝ) (j n R m : ℕ) (G : ℝ → ℂ)
    (cf : ℕ → ℂ) (hG : Continuous G) (hη : 0 < η) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hεP : 0 ≤ εP) (hB : ∀ x : ℝ, xa ≤ x → x ≤ xb → ‖G x‖ ≤ B)
    (hGP : ∀ x : ℝ, xa ≤ x → x ≤ xb →
      ‖G x - ∑ k ∈ range n, cf k * ((x - xa : ℝ) : ℂ) ^ k‖ ≤ εP) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + 0 * x ^ 2 + x * y) * G x) -
      (∑ k ∈ range n, (unitPhase q0 * cf k) * xmomentShiftVal 0 q1 (-(-η)) c K xa xb ε εA j k R m)‖ ≤
      ((∑ k ∈ range n, ‖unitPhase q0 * cf k‖ * xmomentShiftErr 0 q1 (-(-η)) c K xa xb ε εA j k R m) +
        K ^ j * K * ((xb - xa) * εP)) +
      K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|0 - -η| * (|xa| + |xb|) ^ 2)))) :=
  rem_perturb_of c K j xa xb q0 q1 0 (-η) B G hG hK.le hxab hB _ _
    (rem_term_value_neg q0 q1 (-η) c K xa xb ε εA εP j n R m G cf hG (by linarith) hK hxab hε hεA
      hεP hGP)

end ThreeTen
end DirichletDivisor
