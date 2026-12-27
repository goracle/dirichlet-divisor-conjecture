module

public import DirichletDivisor.FrequencyLocalized.QuadKernelWindowOuterRefl

@[expose] public section

set_option linter.style.whitespace false

/-!
# One boundary term of `rem`: unit-phase form (WP4 assembly)

`∫₀^K airyPhaseTerm c 0 0 0 j y · ∫_{xa}^{xb} e(q0 + q1 x + q2 x² + x y) G(x) dx dy`, for continuous `G`
uniformly polynomial-approximable on the window, is within `δ + K^{j+1}(xb-xa)ε` of an evaluator value,
for either sign of `q2 ≠ 0` (the positive case by complex conjugation and the reflected window).
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem unitPhase_eq_quadPhase (q0 q1 q2 θ x y : ℝ) (hθ : θ = -1) :
    unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) =
      unitPhase q0 * quadPhase (q1 - θ * y) (-q2) (x : ℂ) := by
  subst hθ
  unfold unitPhase quadPhase
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

theorem rem_term_approx_neg (q0 q1 q2 c K xa xb δ ε : ℝ) (j n : ℕ) (G : ℝ → ℂ) (cf : ℕ → ℂ)
    (hG : Continuous G) (hq2 : q2 < 0) (hK : 0 ≤ K) (hxab : xa ≤ xb) (hδ : 0 < δ) (hε : 0 ≤ ε)
    (hGP : ∀ x : ℝ, xa ≤ x → x ≤ xb →
      ‖G x - ∑ k ∈ range n, cf k * ((x - xa : ℝ) : ℂ) ^ k‖ ≤ ε) :
    ∃ v : ℂ, ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) - v‖ ≤
      δ + K ^ j * K * ((xb - xa) * ε) := by
  obtain ⟨v, hv⟩ := outer_weight_approx 0 q1 (-q2) (-1) c K xa xb δ ε j n
    (fun t => unitPhase q0 * G (xa + t)) (fun k => unitPhase q0 * cf k)
    (continuous_const.mul (hG.comp (continuous_const.add continuous_id)))
    (by linarith) hK hxab (by norm_num) hδ hε (fun x hx1 hx2 => by
      have := hGP x hx1 hx2
      have h2 : unitPhase q0 * G (xa + (x - xa)) -
          ∑ k ∈ range n, unitPhase q0 * cf k * ((x - xa : ℝ) : ℂ) ^ k =
          unitPhase q0 * (G x - ∑ k ∈ range n, cf k * ((x - xa : ℝ) : ℂ) ^ k) := by
        rw [show xa + (x - xa) = x by ring, mul_sub, Finset.mul_sum]
        congr 1
        exact Finset.sum_congr rfl (fun k _ => by ring)
      rw [h2, norm_mul, unitPhase_norm, one_mul]
      exact this)
  refine ⟨v, ?_⟩
  have hfun : ∀ y : ℝ, (∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) =
      ∫ x in xa..xb, (unitPhase q0 * G (xa + (x - xa))) * quadPhase (q1 - (-1) * y) (-q2) (x : ℂ) := by
    intro y
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    show _ = _
    rw [unitPhase_eq_quadPhase q0 q1 q2 (-1) x y rfl, show xa + (x - xa) = x by ring]
    ring
  simp only [hfun]
  exact hv

theorem iconj_integral (f : ℝ → ℂ) (a b : ℝ) :
    (starRingEnd ℂ) (∫ x in a..b, f x) = ∫ x in a..b, (starRingEnd ℂ) (f x) := by
  simp only [intervalIntegral, map_sub, integral_conj]

theorem conj_airyPhaseTerm0 (c : ℝ) (j : ℕ) (y : ℝ) :
    (starRingEnd ℂ) (airyPhaseTerm c 0 0 0 j y) = airyPhaseTerm (-c) 0 0 0 j y := by
  unfold airyPhaseTerm
  rw [map_mul, map_pow, Complex.conj_ofReal, ← Complex.exp_conj]
  congr 2
  simp only [map_mul, map_add, map_pow, Complex.conj_ofReal, Complex.conj_I, map_ofNat]
  push_cast
  ring

theorem rem_term_approx_pos (q0 q1 q2 c K xa xb δ ε : ℝ) (j n : ℕ) (G : ℝ → ℂ) (cf : ℕ → ℂ)
    (hG : Continuous G) (hq2 : 0 < q2) (hK : 0 ≤ K) (hxab : xa ≤ xb) (hδ : 0 < δ) (hε : 0 ≤ ε)
    (hGP : ∀ x : ℝ, xa ≤ x → x ≤ xb →
      ‖G x - ∑ k ∈ range n, cf k * ((xb - x : ℝ) : ℂ) ^ k‖ ≤ ε) :
    ∃ v : ℂ, ‖(∫ y in (0 : ℝ)..K, airyPhaseTerm c 0 0 0 j y *
        ∫ x in xa..xb, unitPhase (q0 + q1 * x + q2 * x ^ 2 + x * y) * G x) - v‖ ≤
      δ + K ^ j * K * ((xb - xa) * ε) := by
  obtain ⟨v, hv⟩ := outer_weight_approx_refl 0 (-q1) q2 1 (-c) K xa xb δ ε j n
    (fun t => unitPhase (-q0) * (starRingEnd ℂ) (G (xb - t)))
    (fun k => unitPhase (-q0) * (starRingEnd ℂ) (cf k))
    (continuous_const.mul ((Complex.continuous_conj).comp
      (hG.comp (continuous_const.sub continuous_id))))
    hq2 hK hxab one_pos hδ hε (fun x hx1 hx2 => by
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
  refine ⟨(starRingEnd ℂ) v, ?_⟩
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
