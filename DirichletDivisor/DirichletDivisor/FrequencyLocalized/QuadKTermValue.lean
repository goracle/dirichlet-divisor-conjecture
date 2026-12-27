module

public import DirichletDivisor.FrequencyLocalized.QuadRemZeroValue
public import DirichletDivisor.FrequencyLocalized.MordellAllFixed
public import DirichletDivisor.FrequencyLocalized.QuadRemKTerm

@[expose] public section

set_option linter.style.whitespace false

/-!
# A Mordell-kernel term on a window with explicit value (principal branch, `q₂ + b₂ < 0`)
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem kterm_rem_value_neg (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ : ℝ)
    (j R m : ℕ) (hτ : 0 < τ) (hq2 : q2 + b2 < 0) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hδ : 0 < δ) (hs : |β| * (xb - xa) ≤ 1 / 20)
    (hseg : ∀ t : ℝ, 0 ≤ t → t ≤ xb - xa → |(u0 + β * xa) + β * t| ≤ 1 / 2)
    (hcell : EdgeCell (2 * τ) (u0 + β * xa) β (xb - xa)) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
          (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * mordellK τ (u0 + β * x))) -
      γ * (∑ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa) δ),
        (unitPhase (q0 + b0) * mordellKCoeff τ (u0 + β * xa) β δ k) *
          xmomentShiftVal 0 (q1 + b1) (-(q2 + b2)) c K xa xb ε εA j k R m)‖ ≤
      ‖γ‖ * ((∑ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa) δ),
        ‖unitPhase (q0 + b0) * mordellKCoeff τ (u0 + β * xa) β δ k‖ *
          xmomentShiftErr 0 (q1 + b1) (-(q2 + b2)) c K xa xb ε εA j k R m) +
        K ^ j * K * ((xb - xa) * δ)) := by
  have hG : Continuous fun x : ℝ => mordellK τ (u0 + β * x) :=
    (mordellK_continuous τ hτ).comp (by fun_prop)
  have hw : 0 ≤ xb - xa := by linarith
  have hv := rem_term_value_neg (q0 + b0) (q1 + b1) (q2 + b2) c K xa xb ε εA δ j
    (mordellAllN (2 * τ) (u0 + β * xa) δ) R m (fun x => mordellK τ (u0 + β * x))
    (fun k => mordellKCoeff τ (u0 + β * xa) β δ k) hG hq2 hK hxab hε hεA hδ.le
    (fun x hx1 hx2 => by
      have h := mordellK_all_fixed τ (u0 + β * xa) β (xb - xa) δ hτ hw hs hseg hδ hcell (x - xa)
        (by linarith) (by linarith)
      have e : u0 + β * x = (u0 + β * xa) + β * (x - xa) := by ring
      simp only [e]
      exact h)
  have hint : ∀ y : ℝ, ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
      (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * mordellK τ (u0 + β * x)) =
      γ * ∫ x in xa..xb, unitPhase ((q0 + b0) + (q1 + b1) * x + (q2 + b2) * x ^ 2 + x * y) *
        mordellK τ (u0 + β * x) := by
    intro y
    rw [← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    show _ = _
    have e := unitPhase_add (q0 + q1 * x + q2 * x ^ 2 + x * y) (b0 + b1 * x + b2 * x ^ 2)
    rw [show (q0 + b0) + (q1 + b1) * x + (q2 + b2) * x ^ 2 + x * y =
      (q0 + q1 * x + q2 * x ^ 2 + x * y) + (b0 + b1 * x + b2 * x ^ 2) by ring, e]
    generalize unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) = A
    generalize unitPhase (b0 + b1 * x + b2 * x ^ 2) = B
    ring
  have hfun : (fun y : ℝ => airyPhaseTerm c 0 0 0 j y * ∫ x in xa..xb,
      unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
        (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * mordellK τ (u0 + β * x))) =
      fun y => γ * (airyPhaseTerm c 0 0 0 j y * ∫ x in xa..xb,
        unitPhase ((q0 + b0) + (q1 + b1) * x + (q2 + b2) * x ^ 2 + x * y) *
          mordellK τ (u0 + β * x)) := by
    funext y; rw [hint y]; ring
  rw [hfun, intervalIntegral.integral_const_mul, ← mul_sub, norm_mul]
  have hsum : γ * (∑ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa) δ),
        (unitPhase (q0 + b0) * mordellKCoeff τ (u0 + β * xa) β δ k) *
          xmomentShiftVal 0 (q1 + b1) (-(q2 + b2)) c K xa xb ε εA j k R m) = γ * _ := rfl
  exact mul_le_mul_of_nonneg_left hv (norm_nonneg _)

theorem kterm_rem_value_pos (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ : ℝ)
    (j R m : ℕ) (hτ : 0 < τ) (hq2 : 0 < q2 + b2) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hδ : 0 < δ) (hs : |-β| * (xb - xa) ≤ 1 / 20)
    (hseg : ∀ t : ℝ, 0 ≤ t → t ≤ xb - xa → |(u0 + β * xb) + (-β) * t| ≤ 1 / 2)
    (hcell : EdgeCell (2 * τ) (u0 + β * xb) (-β) (xb - xa)) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
          (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * mordellK τ (u0 + β * x))) -
      γ * (starRingEnd ℂ) (∑ k ∈ range (mordellAllN (2 * τ) (u0 + β * xb) δ),
        (unitPhase (-(q0 + b0)) * (starRingEnd ℂ) (mordellKCoeff τ (u0 + β * xb) (-β) δ k)) *
          xmomentReflVal 0 (-(q1 + b1)) (q2 + b2) (-c) K xa xb ε εA j k R m)‖ ≤
      ‖γ‖ * ((∑ k ∈ range (mordellAllN (2 * τ) (u0 + β * xb) δ),
        ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) (mordellKCoeff τ (u0 + β * xb) (-β) δ k)‖ *
          xmomentReflErr 0 (-(q1 + b1)) (q2 + b2) (-c) K xa xb ε εA j k R m) +
        K ^ j * K * ((xb - xa) * δ)) := by
  have hG : Continuous fun x : ℝ => mordellK τ (u0 + β * x) :=
    (mordellK_continuous τ hτ).comp (by fun_prop)
  have hw : 0 ≤ xb - xa := by linarith
  have hv := rem_term_value_pos (q0 + b0) (q1 + b1) (q2 + b2) c K xa xb ε εA δ j
    (mordellAllN (2 * τ) (u0 + β * xb) δ) R m (fun x => mordellK τ (u0 + β * x))
    (fun k => mordellKCoeff τ (u0 + β * xb) (-β) δ k) hG hq2 hK hxab hε hεA hδ.le
    (fun x hx1 hx2 => by
      have h := mordellK_all_fixed τ (u0 + β * xb) (-β) (xb - xa) δ hτ hw hs hseg hδ hcell (xb - x)
        (by linarith) (by linarith)
      have e : u0 + β * x = (u0 + β * xb) + (-β) * (xb - x) := by ring
      simp only [e]
      exact h)
  have hint : ∀ y : ℝ, ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
      (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * mordellK τ (u0 + β * x)) =
      γ * ∫ x in xa..xb, unitPhase ((q0 + b0) + (q1 + b1) * x + (q2 + b2) * x ^ 2 + x * y) *
        mordellK τ (u0 + β * x) := by
    intro y
    rw [← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    show _ = _
    have e := unitPhase_add (q0 + q1 * x + q2 * x ^ 2 + x * y) (b0 + b1 * x + b2 * x ^ 2)
    rw [show (q0 + b0) + (q1 + b1) * x + (q2 + b2) * x ^ 2 + x * y =
      (q0 + q1 * x + q2 * x ^ 2 + x * y) + (b0 + b1 * x + b2 * x ^ 2) by ring, e]
    generalize unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) = A
    generalize unitPhase (b0 + b1 * x + b2 * x ^ 2) = B
    ring
  have hfun : (fun y : ℝ => airyPhaseTerm c 0 0 0 j y * ∫ x in xa..xb,
      unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
        (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * mordellK τ (u0 + β * x))) =
      fun y => γ * (airyPhaseTerm c 0 0 0 j y * ∫ x in xa..xb,
        unitPhase ((q0 + b0) + (q1 + b1) * x + (q2 + b2) * x ^ 2 + x * y) *
          mordellK τ (u0 + β * x)) := by
    funext y; rw [hint y]; ring
  rw [hfun, intervalIntegral.integral_const_mul, ← mul_sub, norm_mul]
  exact mul_le_mul_of_nonneg_left hv (norm_nonneg _)

theorem kterm_rem_value_zero (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ : ℝ)
    (j R m : ℕ) (hτ : 0 < τ) (hq2 : q2 + b2 = 0) (η B : ℝ) (hη : 0 < η)
    (hB : ∀ x : ℝ, xa ≤ x → x ≤ xb → ‖mordellK τ (u0 + β * x)‖ ≤ B) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hδ : 0 < δ) (hs : |β| * (xb - xa) ≤ 1 / 20)
    (hseg : ∀ t : ℝ, 0 ≤ t → t ≤ xb - xa → |(u0 + β * xa) + β * t| ≤ 1 / 2)
    (hcell : EdgeCell (2 * τ) (u0 + β * xa) β (xb - xa)) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
          (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * mordellK τ (u0 + β * x))) -
      γ * (∑ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa) δ),
        (unitPhase (q0 + b0) * mordellKCoeff τ (u0 + β * xa) β δ k) *
          xmomentShiftVal 0 (q1 + b1) (-(-η)) c K xa xb ε εA j k R m)‖ ≤
      ‖γ‖ * ((∑ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa) δ),
        ‖unitPhase (q0 + b0) * mordellKCoeff τ (u0 + β * xa) β δ k‖ *
          xmomentShiftErr 0 (q1 + b1) (-(-η)) c K xa xb ε εA j k R m) +
        K ^ j * K * ((xb - xa) * δ) +
      K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|0 - -η| * (|xa| + |xb|) ^ 2))))) := by
  have hG : Continuous fun x : ℝ => mordellK τ (u0 + β * x) :=
    (mordellK_continuous τ hτ).comp (by fun_prop)
  have hw : 0 ≤ xb - xa := by linarith
  have hv := rem_term_value_zero (q0 + b0) (q1 + b1) η c K xa xb ε εA δ B j
    (mordellAllN (2 * τ) (u0 + β * xa) δ) R m (fun x => mordellK τ (u0 + β * x))
    (fun k => mordellKCoeff τ (u0 + β * xa) β δ k) hG hη hK hxab hε hεA hδ.le hB
    (fun x hx1 hx2 => by
      have h := mordellK_all_fixed τ (u0 + β * xa) β (xb - xa) δ hτ hw hs hseg hδ hcell (x - xa)
        (by linarith) (by linarith)
      have e : u0 + β * x = (u0 + β * xa) + β * (x - xa) := by ring
      simp only [e]
      exact h)
  have hint : ∀ y : ℝ, ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
      (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * mordellK τ (u0 + β * x)) =
      γ * ∫ x in xa..xb, unitPhase ((q0 + b0) + (q1 + b1) * x + 0 * x ^ 2 + x * y) *
        mordellK τ (u0 + β * x) := by
    intro y
    rw [← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    show _ = _
    have e := unitPhase_add (q0 + q1 * x + q2 * x ^ 2 + x * y) (b0 + b1 * x + b2 * x ^ 2)
    rw [show (q0 + b0) + (q1 + b1) * x + 0 * x ^ 2 + x * y =
      (q0 + q1 * x + q2 * x ^ 2 + x * y) + (b0 + b1 * x + b2 * x ^ 2) by
        rw [show q2 = -b2 by linarith]; ring, e]
    generalize unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) = A
    generalize unitPhase (b0 + b1 * x + b2 * x ^ 2) = B
    ring
  have hfun : (fun y : ℝ => airyPhaseTerm c 0 0 0 j y * ∫ x in xa..xb,
      unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
        (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * mordellK τ (u0 + β * x))) =
      fun y => γ * (airyPhaseTerm c 0 0 0 j y * ∫ x in xa..xb,
        unitPhase ((q0 + b0) + (q1 + b1) * x + 0 * x ^ 2 + x * y) *
          mordellK τ (u0 + β * x)) := by
    funext y; rw [hint y]; ring
  rw [hfun, intervalIntegral.integral_const_mul, ← mul_sub, norm_mul]
  have hsum : γ * (∑ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa) δ),
        (unitPhase (q0 + b0) * mordellKCoeff τ (u0 + β * xa) β δ k) *
          xmomentShiftVal 0 (q1 + b1) (-(-η)) c K xa xb ε εA j k R m) = γ * _ := rfl
  exact mul_le_mul_of_nonneg_left hv (norm_nonneg _)


theorem conj_poly_err (a : ℂ) (c : ℕ → ℂ) (n : ℕ) (t : ℝ) :
    ‖(starRingEnd ℂ) a - ∑ k ∈ range n, (starRingEnd ℂ) (c k) * (t : ℂ) ^ k‖ =
      ‖a - ∑ k ∈ range n, c k * (t : ℂ) ^ k‖ := by
  have h : (starRingEnd ℂ) (a - ∑ k ∈ range n, c k * (t : ℂ) ^ k) =
      (starRingEnd ℂ) a - ∑ k ∈ range n, (starRingEnd ℂ) (c k) * (t : ℂ) ^ k := by
    rw [map_sub, map_sum]
    congr 1
    refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [map_mul, map_pow, Complex.conj_ofReal]
  rw [← h, Complex.norm_conj]

theorem kterm_conj_rem_value_neg (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ : ℝ)
    (j R m : ℕ) (hτ : 0 < τ) (hq2 : q2 + b2 < 0) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hδ : 0 < δ) (hs : |β| * (xb - xa) ≤ 1 / 20)
    (hseg : ∀ t : ℝ, 0 ≤ t → t ≤ xb - xa → |(u0 + β * xa) + β * t| ≤ 1 / 2)
    (hcell : EdgeCell (2 * τ) (u0 + β * xa) β (xb - xa)) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
          (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * (starRingEnd ℂ) (mordellK τ (u0 + β * x)))) -
      γ * (∑ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa) δ),
        (unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ (u0 + β * xa) β δ k)) *
          xmomentShiftVal 0 (q1 + b1) (-(q2 + b2)) c K xa xb ε εA j k R m)‖ ≤
      ‖γ‖ * ((∑ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa) δ),
        ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ (u0 + β * xa) β δ k)‖ *
          xmomentShiftErr 0 (q1 + b1) (-(q2 + b2)) c K xa xb ε εA j k R m) +
        K ^ j * K * ((xb - xa) * δ)) := by
  have hG : Continuous fun x : ℝ => (starRingEnd ℂ) (mordellK τ (u0 + β * x)) :=
    Complex.continuous_conj.comp ((mordellK_continuous τ hτ).comp (by fun_prop : Continuous fun x : ℝ => u0 + β * x) :)
  have hw : 0 ≤ xb - xa := by linarith
  have hv := rem_term_value_neg (q0 + b0) (q1 + b1) (q2 + b2) c K xa xb ε εA δ j
    (mordellAllN (2 * τ) (u0 + β * xa) δ) R m (fun x => (starRingEnd ℂ) (mordellK τ (u0 + β * x)))
    (fun k => (starRingEnd ℂ) (mordellKCoeff τ (u0 + β * xa) β δ k)) hG hq2 hK hxab hε hεA hδ.le
    (fun x hx1 hx2 => by
      have h := mordellK_all_fixed τ (u0 + β * xa) β (xb - xa) δ hτ hw hs hseg hδ hcell (x - xa)
        (by linarith) (by linarith)
      have e : u0 + β * x = (u0 + β * xa) + β * (x - xa) := by ring
      simp only [e]
      rw [conj_poly_err]
      exact h)
  have hint : ∀ y : ℝ, ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
      (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * (starRingEnd ℂ) (mordellK τ (u0 + β * x))) =
      γ * ∫ x in xa..xb, unitPhase ((q0 + b0) + (q1 + b1) * x + (q2 + b2) * x ^ 2 + x * y) *
        (starRingEnd ℂ) (mordellK τ (u0 + β * x)) := by
    intro y
    rw [← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    show _ = _
    have e := unitPhase_add (q0 + q1 * x + q2 * x ^ 2 + x * y) (b0 + b1 * x + b2 * x ^ 2)
    rw [show (q0 + b0) + (q1 + b1) * x + (q2 + b2) * x ^ 2 + x * y =
      (q0 + q1 * x + q2 * x ^ 2 + x * y) + (b0 + b1 * x + b2 * x ^ 2) by ring, e]
    generalize unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) = A
    generalize unitPhase (b0 + b1 * x + b2 * x ^ 2) = B
    ring
  have hfun : (fun y : ℝ => airyPhaseTerm c 0 0 0 j y * ∫ x in xa..xb,
      unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
        (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * (starRingEnd ℂ) (mordellK τ (u0 + β * x)))) =
      fun y => γ * (airyPhaseTerm c 0 0 0 j y * ∫ x in xa..xb,
        unitPhase ((q0 + b0) + (q1 + b1) * x + (q2 + b2) * x ^ 2 + x * y) *
          (starRingEnd ℂ) (mordellK τ (u0 + β * x))) := by
    funext y; rw [hint y]; ring
  rw [hfun, intervalIntegral.integral_const_mul, ← mul_sub, norm_mul]
  have hsum : γ * (∑ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa) δ),
        (unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ (u0 + β * xa) β δ k)) *
          xmomentShiftVal 0 (q1 + b1) (-(q2 + b2)) c K xa xb ε εA j k R m) = γ * _ := rfl
  exact mul_le_mul_of_nonneg_left hv (norm_nonneg _)

theorem kterm_conj_rem_value_pos (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ : ℝ)
    (j R m : ℕ) (hτ : 0 < τ) (hq2 : 0 < q2 + b2) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hδ : 0 < δ) (hs : |-β| * (xb - xa) ≤ 1 / 20)
    (hseg : ∀ t : ℝ, 0 ≤ t → t ≤ xb - xa → |(u0 + β * xb) + (-β) * t| ≤ 1 / 2)
    (hcell : EdgeCell (2 * τ) (u0 + β * xb) (-β) (xb - xa)) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
          (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * (starRingEnd ℂ) (mordellK τ (u0 + β * x)))) -
      γ * (starRingEnd ℂ) (∑ k ∈ range (mordellAllN (2 * τ) (u0 + β * xb) δ),
        (unitPhase (-(q0 + b0)) * (starRingEnd ℂ) ((starRingEnd ℂ) (mordellKCoeff τ (u0 + β * xb) (-β) δ k))) *
          xmomentReflVal 0 (-(q1 + b1)) (q2 + b2) (-c) K xa xb ε εA j k R m)‖ ≤
      ‖γ‖ * ((∑ k ∈ range (mordellAllN (2 * τ) (u0 + β * xb) δ),
        ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) ((starRingEnd ℂ) (mordellKCoeff τ (u0 + β * xb) (-β) δ k))‖ *
          xmomentReflErr 0 (-(q1 + b1)) (q2 + b2) (-c) K xa xb ε εA j k R m) +
        K ^ j * K * ((xb - xa) * δ)) := by
  have hG : Continuous fun x : ℝ => (starRingEnd ℂ) (mordellK τ (u0 + β * x)) :=
    Complex.continuous_conj.comp ((mordellK_continuous τ hτ).comp (by fun_prop : Continuous fun x : ℝ => u0 + β * x) :)
  have hw : 0 ≤ xb - xa := by linarith
  have hv := rem_term_value_pos (q0 + b0) (q1 + b1) (q2 + b2) c K xa xb ε εA δ j
    (mordellAllN (2 * τ) (u0 + β * xb) δ) R m (fun x => (starRingEnd ℂ) (mordellK τ (u0 + β * x)))
    (fun k => (starRingEnd ℂ) (mordellKCoeff τ (u0 + β * xb) (-β) δ k)) hG hq2 hK hxab hε hεA hδ.le
    (fun x hx1 hx2 => by
      have h := mordellK_all_fixed τ (u0 + β * xb) (-β) (xb - xa) δ hτ hw hs hseg hδ hcell (xb - x)
        (by linarith) (by linarith)
      have e : u0 + β * x = (u0 + β * xb) + (-β) * (xb - x) := by ring
      simp only [e]
      rw [conj_poly_err]
      exact h)
  have hint : ∀ y : ℝ, ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
      (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * (starRingEnd ℂ) (mordellK τ (u0 + β * x))) =
      γ * ∫ x in xa..xb, unitPhase ((q0 + b0) + (q1 + b1) * x + (q2 + b2) * x ^ 2 + x * y) *
        (starRingEnd ℂ) (mordellK τ (u0 + β * x)) := by
    intro y
    rw [← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    show _ = _
    have e := unitPhase_add (q0 + q1 * x + q2 * x ^ 2 + x * y) (b0 + b1 * x + b2 * x ^ 2)
    rw [show (q0 + b0) + (q1 + b1) * x + (q2 + b2) * x ^ 2 + x * y =
      (q0 + q1 * x + q2 * x ^ 2 + x * y) + (b0 + b1 * x + b2 * x ^ 2) by ring, e]
    generalize unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) = A
    generalize unitPhase (b0 + b1 * x + b2 * x ^ 2) = B
    ring
  have hfun : (fun y : ℝ => airyPhaseTerm c 0 0 0 j y * ∫ x in xa..xb,
      unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
        (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * (starRingEnd ℂ) (mordellK τ (u0 + β * x)))) =
      fun y => γ * (airyPhaseTerm c 0 0 0 j y * ∫ x in xa..xb,
        unitPhase ((q0 + b0) + (q1 + b1) * x + (q2 + b2) * x ^ 2 + x * y) *
          (starRingEnd ℂ) (mordellK τ (u0 + β * x))) := by
    funext y; rw [hint y]; ring
  rw [hfun, intervalIntegral.integral_const_mul, ← mul_sub, norm_mul]
  exact mul_le_mul_of_nonneg_left hv (norm_nonneg _)

theorem kterm_conj_rem_value_zero (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ : ℝ)
    (j R m : ℕ) (hτ : 0 < τ) (hq2 : q2 + b2 = 0) (η B : ℝ) (hη : 0 < η)
    (hB : ∀ x : ℝ, xa ≤ x → x ≤ xb → ‖(starRingEnd ℂ) (mordellK τ (u0 + β * x))‖ ≤ B) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hδ : 0 < δ) (hs : |β| * (xb - xa) ≤ 1 / 20)
    (hseg : ∀ t : ℝ, 0 ≤ t → t ≤ xb - xa → |(u0 + β * xa) + β * t| ≤ 1 / 2)
    (hcell : EdgeCell (2 * τ) (u0 + β * xa) β (xb - xa)) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
          (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * (starRingEnd ℂ) (mordellK τ (u0 + β * x)))) -
      γ * (∑ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa) δ),
        (unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ (u0 + β * xa) β δ k)) *
          xmomentShiftVal 0 (q1 + b1) (-(-η)) c K xa xb ε εA j k R m)‖ ≤
      ‖γ‖ * ((∑ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa) δ),
        ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ (u0 + β * xa) β δ k)‖ *
          xmomentShiftErr 0 (q1 + b1) (-(-η)) c K xa xb ε εA j k R m) +
        K ^ j * K * ((xb - xa) * δ) +
      K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|0 - -η| * (|xa| + |xb|) ^ 2))))) := by
  have hG : Continuous fun x : ℝ => (starRingEnd ℂ) (mordellK τ (u0 + β * x)) :=
    Complex.continuous_conj.comp ((mordellK_continuous τ hτ).comp (by fun_prop : Continuous fun x : ℝ => u0 + β * x) :)
  have hw : 0 ≤ xb - xa := by linarith
  have hv := rem_term_value_zero (q0 + b0) (q1 + b1) η c K xa xb ε εA δ B j
    (mordellAllN (2 * τ) (u0 + β * xa) δ) R m (fun x => (starRingEnd ℂ) (mordellK τ (u0 + β * x)))
    (fun k => (starRingEnd ℂ) (mordellKCoeff τ (u0 + β * xa) β δ k)) hG hη hK hxab hε hεA hδ.le hB
    (fun x hx1 hx2 => by
      have h := mordellK_all_fixed τ (u0 + β * xa) β (xb - xa) δ hτ hw hs hseg hδ hcell (x - xa)
        (by linarith) (by linarith)
      have e : u0 + β * x = (u0 + β * xa) + β * (x - xa) := by ring
      simp only [e]
      rw [conj_poly_err]
      exact h)
  have hint : ∀ y : ℝ, ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
      (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * (starRingEnd ℂ) (mordellK τ (u0 + β * x))) =
      γ * ∫ x in xa..xb, unitPhase ((q0 + b0) + (q1 + b1) * x + 0 * x ^ 2 + x * y) *
        (starRingEnd ℂ) (mordellK τ (u0 + β * x)) := by
    intro y
    rw [← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    show _ = _
    have e := unitPhase_add (q0 + q1 * x + q2 * x ^ 2 + x * y) (b0 + b1 * x + b2 * x ^ 2)
    rw [show (q0 + b0) + (q1 + b1) * x + 0 * x ^ 2 + x * y =
      (q0 + q1 * x + q2 * x ^ 2 + x * y) + (b0 + b1 * x + b2 * x ^ 2) by
        rw [show q2 = -b2 by linarith]; ring, e]
    generalize unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) = A
    generalize unitPhase (b0 + b1 * x + b2 * x ^ 2) = B
    ring
  have hfun : (fun y : ℝ => airyPhaseTerm c 0 0 0 j y * ∫ x in xa..xb,
      unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) *
        (γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * (starRingEnd ℂ) (mordellK τ (u0 + β * x)))) =
      fun y => γ * (airyPhaseTerm c 0 0 0 j y * ∫ x in xa..xb,
        unitPhase ((q0 + b0) + (q1 + b1) * x + 0 * x ^ 2 + x * y) *
          (starRingEnd ℂ) (mordellK τ (u0 + β * x))) := by
    funext y; rw [hint y]; ring
  rw [hfun, intervalIntegral.integral_const_mul, ← mul_sub, norm_mul]
  have hsum : γ * (∑ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa) δ),
        (unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ (u0 + β * xa) β δ k)) *
          xmomentShiftVal 0 (q1 + b1) (-(-η)) c K xa xb ε εA j k R m) = γ * _ := rfl
  exact mul_le_mul_of_nonneg_left hv (norm_nonneg _)



end ThreeTen
end DirichletDivisor
