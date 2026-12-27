module

public import DirichletDivisor.FrequencyLocalized.QuadOuterWeightReflValue
public import DirichletDivisor.FrequencyLocalized.QuadRemTermValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# The remainder outer integral against a polynomial-approximable weight, `q₂ > 0`, explicit value
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem rem_term_value_pos (q0 q1 q2 c K xa xb ε εA εP : ℝ) (j n R m : ℕ) (G : ℝ → ℂ) (cf : ℕ → ℂ)
    (hG : Continuous G) (hq2 : 0 < q2) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA)
    (hεP : 0 ≤ εP)
    (hGP : ∀ x : ℝ, xa ≤ x → x ≤ xb →
      ‖G x - ∑ k ∈ range n, cf k * ((xb - x : ℝ) : ℂ) ^ k‖ ≤ εP) :
    ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) -
      (starRingEnd ℂ) (∑ k ∈ range n, (unitPhase (-q0) * (starRingEnd ℂ) (cf k)) * xmomentReflVal 0 (-q1) q2 (-c) K xa xb ε εA j k R m)‖ ≤
      (∑ k ∈ range n, ‖unitPhase (-q0) * (starRingEnd ℂ) (cf k)‖ * xmomentReflErr 0 (-q1) q2 (-c) K xa xb ε εA j k R m) + K ^ j * K * ((xb - xa) * εP) := by

  have hv := outer_weight_value_refl 0 (-q1) q2 (-c) K xa xb ε εA εP j n R m
    (fun t => unitPhase (-q0) * (starRingEnd ℂ) (G (xb - t)))
    (fun k => unitPhase (-q0) * (starRingEnd ℂ) (cf k))
    (continuous_const.mul ((Complex.continuous_conj).comp
      (hG.comp (continuous_const.sub continuous_id))))
    hq2 hK hxab hε hεA hεP (fun x hx1 hx2 => by
      have := hGP x hx1 hx2
      have h2 : unitPhase (-q0) * (starRingEnd ℂ) (G (xb - (xb - x))) -
          ∑ k ∈ range n, unitPhase (-q0) * (starRingEnd ℂ) (cf k) * ((xb - x : ℝ) : ℂ) ^ k =
          unitPhase (-q0) * (starRingEnd ℂ) (G x - ∑ k ∈ range n, cf k * ((xb - x : ℝ) : ℂ) ^ k) := by
        rw [show xb - (xb - x) = x by ring, map_sub, map_sum, mul_sub, Finset.mul_sum]
        congr 1
        refine Finset.sum_congr rfl (fun k _ => ?_)
        rw [map_mul, map_pow, Complex.conj_ofReal]; ring
      rw [h2, norm_mul, unitPhase_norm, one_mul, Complex.norm_conj]
      exact this)
  rw [← Complex.norm_conj, map_sub, Complex.conj_conj]
  have hfun : ∀ y : ℝ, (starRingEnd ℂ) (airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) =
      airyPhaseTerm (-c) 0 0 0 j y *
        ∫ x in xa..xb, (unitPhase (-q0) * (starRingEnd ℂ) (G (xb - (xb - x)))) *
          quadPhase (-q1 - 1 * y) q2 (x : ℂ) := by
    intro y
    rw [map_mul, conj_airyPhaseTerm0, iconj_integral]
    congr 1
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    show _ = _
    rw [show xb - (xb - x) = x by ring, map_mul, ← unitPhase_neg_eq_conj]
    have : unitPhase (-(q0 + q1 * x + q2 * x ^ 2 + x * y)) =
        unitPhase (-q0) * quadPhase (-q1 - 1 * y) q2 (x : ℂ) := by
      unfold unitPhase quadPhase
      rw [← Complex.exp_add]
      congr 1
      push_cast
      ring
    rw [this]; ring
  have hcongr : (starRingEnd ℂ) (∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
      ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) =
      ∫ y in (0 : ℝ)..K, airyPhaseTerm (-c) 0 0 0 j y *
        ∫ x in xa..xb, (unitPhase (-q0) * (starRingEnd ℂ) (G (xb - (xb - x)))) *
          quadPhase (-q1 - 1 * y) q2 (x : ℂ) := by
    rw [iconj_integral]
    exact intervalIntegral.integral_congr (fun y _ => hfun y)
  rw [hcongr]
  exact hv

end ThreeTen
end DirichletDivisor
