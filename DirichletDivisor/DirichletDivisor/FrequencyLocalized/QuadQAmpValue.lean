module

public import DirichletDivisor.FrequencyLocalized.RemIFun

@[expose] public section

set_option linter.style.whitespace false

/-!
# A pure quadratic-phase weight in the rem integral, explicit value
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem remI_qphase_eq (lam : ℂ) (a0 a1 a2 q0 q1 q2 c K xa xb : ℝ) (j : ℕ) :
    remI c K j xa xb q0 q1 q2 (fun x => lam * unitPhase (a0 + a1 * x + a2 * x ^ 2)) =
      lam * ∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase ((q0 + a0) + (q1 + a1) * x + (q2 + a2) * x ^ 2 + x * y) *
          (fun _ : ℝ => (1 : ℂ)) x := by
  unfold remI
  rw [← intervalIntegral.integral_const_mul]
  refine intervalIntegral.integral_congr (fun y _ => ?_)
  show _ = _
  rw [show (∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
      (lam * unitPhase (a0 + a1 * x + a2 * x ^ 2))) =
    lam * ∫ x in xa..xb, unitPhase ((q0 + a0) + (q1 + a1) * x + (q2 + a2) * x ^ 2 + x * y) *
      (fun _ : ℝ => (1 : ℂ)) x by
    rw [← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    show _ = _
    have e := unitPhase_add (q0 + q1 * x + q2 * x ^ 2 + x * y) (a0 + a1 * x + a2 * x ^ 2)
    rw [show (q0 + a0) + (q1 + a1) * x + (q2 + a2) * x ^ 2 + x * y =
      (q0 + q1 * x + q2 * x ^ 2 + x * y) + (a0 + a1 * x + a2 * x ^ 2) by ring, e]
    generalize unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) = A
    generalize unitPhase (a0 + a1 * x + a2 * x ^ 2) = B
    ring]
  ring

theorem qamp_rem_value_neg (lam : ℂ) (a0 a1 a2 q0 q1 q2 c K xa xb ε εA : ℝ) (j R m : ℕ)
    (hq2 : q2 + a2 < 0) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => lam * unitPhase (a0 + a1 * x + a2 * x ^ 2)) -
      lam * (unitPhase (q0 + a0) * xmomentShiftVal 0 (q1 + a1) (-(q2 + a2)) c K xa xb ε εA j 0 R m)‖ ≤
      ‖lam‖ * xmomentShiftErr 0 (q1 + a1) (-(q2 + a2)) c K xa xb ε εA j 0 R m := by
  have hv := rem_term_value_neg (q0 + a0) (q1 + a1) (q2 + a2) c K xa xb ε εA 0 j 1 R m
    (fun _ => (1 : ℂ)) (fun _ => (1 : ℂ)) continuous_const hq2 hK hxab hε hεA le_rfl
    (fun x _ _ => by simp)
  rw [remI_qphase_eq, ← mul_sub, norm_mul]
  simp only [Finset.sum_range_one, one_mul, mul_zero, add_zero, norm_mul, unitPhase_norm, norm_one] at hv ⊢
  rw [mul_one] at hv
  exact mul_le_mul_of_nonneg_left hv (norm_nonneg _)


theorem qamp_rem_value_pos (lam : ℂ) (a0 a1 a2 q0 q1 q2 c K xa xb ε εA : ℝ) (j R m : ℕ)
    (hq2 : 0 < q2 + a2) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => lam * unitPhase (a0 + a1 * x + a2 * x ^ 2)) -
      lam * (starRingEnd ℂ) (unitPhase (-(q0 + a0)) *
        xmomentReflVal 0 (-(q1 + a1)) (q2 + a2) (-c) K xa xb ε εA j 0 R m)‖ ≤
      ‖lam‖ * xmomentReflErr 0 (-(q1 + a1)) (q2 + a2) (-c) K xa xb ε εA j 0 R m := by
  have hv := rem_term_value_pos (q0 + a0) (q1 + a1) (q2 + a2) c K xa xb ε εA 0 j 1 R m
    (fun _ => (1 : ℂ)) (fun _ => (1 : ℂ)) continuous_const hq2 hK hxab hε hεA le_rfl
    (fun x _ _ => by simp)
  rw [remI_qphase_eq, ← mul_sub, norm_mul]
  simp only [Finset.sum_range_one, map_one, mul_one, one_mul, mul_zero, add_zero, norm_mul,
    unitPhase_norm, norm_one] at hv ⊢
  exact mul_le_mul_of_nonneg_left hv (norm_nonneg _)

theorem qamp_rem_value_zero (lam : ℂ) (a0 a1 a2 q0 q1 q2 c K xa xb ε εA η : ℝ) (j R m : ℕ)
    (hq2 : q2 + a2 = 0) (hη : 0 < η) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => lam * unitPhase (a0 + a1 * x + a2 * x ^ 2)) -
      lam * (unitPhase (q0 + a0) * xmomentShiftVal 0 (q1 + a1) (-(-η)) c K xa xb ε εA j 0 R m)‖ ≤
      ‖lam‖ * (xmomentShiftErr 0 (q1 + a1) (-(-η)) c K xa xb ε εA j 0 R m +
        K ^ j * K * ((xb - xa) * (1 * (2 * Real.pi * (|0 - -η| * (|xa| + |xb|) ^ 2))))) := by
  have hv := rem_term_value_zero (q0 + a0) (q1 + a1) η c K xa xb ε εA 0 1 j 1 R m
    (fun _ => (1 : ℂ)) (fun _ => (1 : ℂ)) continuous_const hη hK hxab hε hεA le_rfl
    (fun x _ _ => by simp) (fun x _ _ => by simp)
  rw [remI_qphase_eq, show q2 + a2 = 0 from hq2, ← mul_sub, norm_mul]
  simp only [Finset.sum_range_one, one_mul, mul_zero, add_zero, norm_mul, unitPhase_norm,
    norm_one, mul_one] at hv ⊢
  exact mul_le_mul_of_nonneg_left hv (norm_nonneg _)


/-- The dispatched explicit value of a quadratic-phase weight (any sign of `q₂ + a₂`). -/
noncomputable def qampVal (lam : ℂ) (a0 a1 a2 q0 q1 q2 c K xa xb ε εA η : ℝ) (j R m : ℕ) : ℂ :=
  if q2 + a2 < 0 then
    lam * (unitPhase (q0 + a0) * xmomentShiftVal 0 (q1 + a1) (-(q2 + a2)) c K xa xb ε εA j 0 R m)
  else if 0 < q2 + a2 then
    lam * (starRingEnd ℂ) (unitPhase (-(q0 + a0)) *
      xmomentReflVal 0 (-(q1 + a1)) (q2 + a2) (-c) K xa xb ε εA j 0 R m)
  else
    lam * (unitPhase (q0 + a0) * xmomentShiftVal 0 (q1 + a1) (-(-η)) c K xa xb ε εA j 0 R m)

noncomputable def qampErr (lam : ℂ) (a0 a1 a2 q0 q1 q2 c K xa xb ε εA η : ℝ) (j R m : ℕ) : ℝ :=
  if q2 + a2 < 0 then ‖lam‖ * xmomentShiftErr 0 (q1 + a1) (-(q2 + a2)) c K xa xb ε εA j 0 R m
  else if 0 < q2 + a2 then
    ‖lam‖ * xmomentReflErr 0 (-(q1 + a1)) (q2 + a2) (-c) K xa xb ε εA j 0 R m
  else
    ‖lam‖ * (xmomentShiftErr 0 (q1 + a1) (-(-η)) c K xa xb ε εA j 0 R m +
        K ^ j * K * ((xb - xa) * (1 * (2 * Real.pi * (|0 - -η| * (|xa| + |xb|) ^ 2)))))

theorem qamp_rem_value (lam : ℂ) (a0 a1 a2 q0 q1 q2 c K xa xb ε εA η : ℝ) (j R m : ℕ)
    (hη : 0 < η) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => lam * unitPhase (a0 + a1 * x + a2 * x ^ 2)) -
      qampVal lam a0 a1 a2 q0 q1 q2 c K xa xb ε εA η j R m‖ ≤
      qampErr lam a0 a1 a2 q0 q1 q2 c K xa xb ε εA η j R m := by
  unfold qampVal qampErr
  by_cases h1 : q2 + a2 < 0
  · simp only [if_pos h1]
    exact qamp_rem_value_neg lam a0 a1 a2 q0 q1 q2 c K xa xb ε εA j R m h1 hK hxab hε hεA
  · by_cases h2 : 0 < q2 + a2
    · simp only [if_neg h1, if_pos h2]
      exact qamp_rem_value_pos lam a0 a1 a2 q0 q1 q2 c K xa xb ε εA j R m h2 hK hxab hε hεA
    · simp only [if_neg h1, if_neg h2]
      exact qamp_rem_value_zero lam a0 a1 a2 q0 q1 q2 c K xa xb ε εA η j R m
        (le_antisymm (not_lt.1 h2) (not_lt.1 h1)) hη hK hxab hε hεA

end ThreeTen
end DirichletDivisor
