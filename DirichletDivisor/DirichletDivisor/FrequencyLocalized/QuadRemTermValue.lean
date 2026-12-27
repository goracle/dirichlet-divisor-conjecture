module

public import DirichletDivisor.FrequencyLocalized.QuadOuterWeightValue
public import DirichletDivisor.FrequencyLocalized.QuadRemTerm

@[expose] public section

set_option linter.style.whitespace false

/-!
# The remainder outer integral against a polynomially approximable weight, explicit value (`q₂ < 0`)
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem rem_term_value_neg (q0 q1 q2 c K xa xb ε εA εP : ℝ) (j n R m : ℕ) (G : ℝ → ℂ) (cf : ℕ → ℂ)
    (hG : Continuous G) (hq2 : q2 < 0) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA)
    (hεP : 0 ≤ εP)
    (hGP : ∀ x : ℝ, xa ≤ x → x ≤ xb →
      ‖G x - ∑ k ∈ range n, cf k * ((x - xa : ℝ) : ℂ) ^ k‖ ≤ εP) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) -
      (∑ k ∈ range n, (unitPhase q0 * cf k) * xmomentShiftVal 0 q1 (-q2) c K xa xb ε εA j k R m)‖ ≤
      (∑ k ∈ range n, ‖unitPhase q0 * cf k‖ * xmomentShiftErr 0 q1 (-q2) c K xa xb ε εA j k R m) + K ^ j * K * ((xb - xa) * εP) := by

  have hv := outer_weight_value 0 q1 (-q2) c K xa xb ε εA εP j n R m
    (fun t => unitPhase q0 * G (xa + t)) (fun k => unitPhase q0 * cf k)
    (continuous_const.mul (hG.comp (continuous_const.add continuous_id)))
    (by linarith) hK hxab hε hεA hεP (fun x hx1 hx2 => by
      have := hGP x hx1 hx2
      have h2 : unitPhase q0 * G (xa + (x - xa)) -
          ∑ k ∈ range n, unitPhase q0 * cf k * ((x - xa : ℝ) : ℂ) ^ k =
          unitPhase q0 * (G x - ∑ k ∈ range n, cf k * ((x - xa : ℝ) : ℂ) ^ k) := by
        rw [show xa + (x - xa) = x by ring, mul_sub, Finset.mul_sum]
        congr 1
        exact Finset.sum_congr rfl (fun k _ => by ring)
      rw [h2, norm_mul, unitPhase_norm, one_mul]
      exact this)
  have hfun : ∀ y : ℝ, (∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) =
      ∫ x in xa..xb, (unitPhase q0 * G (xa + (x - xa))) * quadPhase (q1 - (-1) * y) (-q2) (x : ℂ) := by
    intro y
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    show _ = _
    rw [unitPhase_eq_quadPhase q0 q1 q2 (-1) x y rfl, show xa + (x - xa) = x by ring]
    ring
  simp only [hfun]
  exact hv

end ThreeTen
end DirichletDivisor
