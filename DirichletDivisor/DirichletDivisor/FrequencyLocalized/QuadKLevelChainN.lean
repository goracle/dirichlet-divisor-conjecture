module

public import DirichletDivisor.FrequencyLocalized.QuadKLevelChainC

@[expose] public section

set_option linter.style.whitespace false

/-!
# Levels with `β < 0` (mirror `(u₀, β) ↦ (-u₀, -β)`)
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem kterm_level_value_negβ (τ : ℝ) (γ : ℂ) (u0 β : ℝ) (b0 b1 b2 u1 β1 q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (cs : Cuts (2 * τ)) (j R m : ℕ) (n0 : ℤ) (N : ℕ) (B : ℕ → ℝ) (hτ : 0 < τ) (hu1 : u1 = -u0) (hb1 : β1 = -β) (hβ : 0 < β1) (hK : 0 < K)
    (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η)
    (hℓ0 : ellK u1 β1 n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u1 β1 n0 1)
    (hℓN1 : ellK u1 β1 n0 (N - 1) ≤ xb) (hℓN : xb ≤ ellK u1 β1 n0 N)
    (hB : ∀ i ∈ range (cs.W * N), ∀ x : ℝ, rSub cs u1 β1 xa xb n0 i ≤ x → x ≤ rSub cs u1 β1 xa xb n0 (i + 1) →
      ‖∑ k ∈ range (mordellAllN (2 * τ) ((intU (n0 + ((i / cs.W : ℕ) : ℤ)) u1 +
          intB (n0 + ((i / cs.W : ℕ) : ℤ)) β1 * rSub cs u1 β1 xa xb n0 i) -
          ((n0 + ((i / cs.W : ℕ) : ℤ)).natAbs : ℕ)) δ),
        mordellKCoeff τ ((intU (n0 + ((i / cs.W : ℕ) : ℤ)) u1 +
          intB (n0 + ((i / cs.W : ℕ) : ℤ)) β1 * rSub cs u1 β1 xa xb n0 i) -
          ((n0 + ((i / cs.W : ℕ) : ℤ)).natAbs : ℕ)) (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β1) δ k *
          ((x - rSub cs u1 β1 xa xb n0 i : ℝ) : ℂ) ^ k‖ ≤ B i) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        mordellK τ (u0 + β * x)) -
      ∑ i ∈ range (cs.W * N), kwinValAll τ γ b0 b1 b2 (intU (n0 + ((i / cs.W : ℕ) : ℤ)) u1)
        (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β1) q0 q1 q2 c K (rSub cs u1 β1 xa xb n0 i)
        (rSub cs u1 β1 xa xb n0 (i + 1)) ε εA δ η j R m (n0 + ((i / cs.W : ℕ) : ℤ)).natAbs‖ ≤
      ∑ i ∈ range (cs.W * N), kwinErrAll τ γ b0 b1 b2 (intU (n0 + ((i / cs.W : ℕ) : ℤ)) u1)
        (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β1) q0 q1 q2 c K (rSub cs u1 β1 xa xb n0 i)
        (rSub cs u1 β1 xa xb n0 (i + 1)) ε εA δ η (B i) j R m (n0 + ((i / cs.W : ℕ) : ℤ)).natAbs := by
  have hcg : remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * mordellK τ (u0 + β * x)) =
      remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * mordellK τ (u1 + β1 * x)) := by
    unfold remI
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    show _ = _
    congr 1
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    show _ = _
    beta_reduce
    rw [show u1 + β1 * x = -(u0 + β * x) by rw [hu1, hb1]; ring, mordellK_neg]
  rw [hcg]
  exact kterm_level_value τ γ b0 b1 b2 u1 β1 q0 q1 q2 c K xa xb ε εA δ η cs j R m n0 N B hτ hβ hK hxab hε hεA hδ hη
    hℓ0 hℓ1 hℓN1 hℓN hB

theorem kterm_conj_level_value_negβ (τ : ℝ) (γ : ℂ) (u0 β : ℝ) (b0 b1 b2 u1 β1 q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (cs : Cuts (2 * τ)) (j R m : ℕ) (n0 : ℤ) (N : ℕ) (B : ℕ → ℝ) (hτ : 0 < τ) (hu1 : u1 = -u0) (hb1 : β1 = -β) (hβ : 0 < β1) (hK : 0 < K)
    (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η)
    (hℓ0 : ellK u1 β1 n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u1 β1 n0 1)
    (hℓN1 : ellK u1 β1 n0 (N - 1) ≤ xb) (hℓN : xb ≤ ellK u1 β1 n0 N)
    (hB : ∀ i ∈ range (cs.W * N), ∀ x : ℝ, rSub cs u1 β1 xa xb n0 i ≤ x → x ≤ rSub cs u1 β1 xa xb n0 (i + 1) →
      ‖∑ k ∈ range (mordellAllN (2 * τ) ((intU (n0 + ((i / cs.W : ℕ) : ℤ)) u1 +
          intB (n0 + ((i / cs.W : ℕ) : ℤ)) β1 * rSub cs u1 β1 xa xb n0 i) -
          ((n0 + ((i / cs.W : ℕ) : ℤ)).natAbs : ℕ)) δ),
        (starRingEnd ℂ) (mordellKCoeff τ ((intU (n0 + ((i / cs.W : ℕ) : ℤ)) u1 +
          intB (n0 + ((i / cs.W : ℕ) : ℤ)) β1 * rSub cs u1 β1 xa xb n0 i) -
          ((n0 + ((i / cs.W : ℕ) : ℤ)).natAbs : ℕ)) (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β1) δ k) *
          ((x - rSub cs u1 β1 xa xb n0 i : ℝ) : ℂ) ^ k‖ ≤ B i) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        (starRingEnd ℂ) (mordellK τ (u0 + β * x))) -
      ∑ i ∈ range (cs.W * N), kwinValAllc τ γ b0 b1 b2 (intU (n0 + ((i / cs.W : ℕ) : ℤ)) u1)
        (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β1) q0 q1 q2 c K (rSub cs u1 β1 xa xb n0 i)
        (rSub cs u1 β1 xa xb n0 (i + 1)) ε εA δ η j R m (n0 + ((i / cs.W : ℕ) : ℤ)).natAbs‖ ≤
      ∑ i ∈ range (cs.W * N), kwinErrAllc τ γ b0 b1 b2 (intU (n0 + ((i / cs.W : ℕ) : ℤ)) u1)
        (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β1) q0 q1 q2 c K (rSub cs u1 β1 xa xb n0 i)
        (rSub cs u1 β1 xa xb n0 (i + 1)) ε εA δ η (B i) j R m (n0 + ((i / cs.W : ℕ) : ℤ)).natAbs := by
  have hcg : remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * (starRingEnd ℂ) (mordellK τ (u0 + β * x))) =
      remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * (starRingEnd ℂ) (mordellK τ (u1 + β1 * x))) := by
    unfold remI
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    show _ = _
    congr 1
    refine intervalIntegral.integral_congr (fun x _ => ?_)
    show _ = _
    beta_reduce
    rw [show u1 + β1 * x = -(u0 + β * x) by rw [hu1, hb1]; ring, mordellK_neg]
  rw [hcg]
  exact kterm_conj_level_value τ γ b0 b1 b2 u1 β1 q0 q1 q2 c K xa xb ε εA δ η cs j R m n0 N B hτ hβ hK hxab hε hεA hδ hη
    hℓ0 hℓ1 hℓN1 hℓN hB

end ThreeTen
end DirichletDivisor
