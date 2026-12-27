module

public import DirichletDivisor.FrequencyLocalized.QuadKLevelChainN

@[expose] public section

set_option linter.style.whitespace false

/-!
# Levels with the zero-case bound chosen automatically
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

/-- The automatic bound on the polynomial part of a window. -/
noncomputable def polyBnd (τ u β δ : ℝ) (n : ℕ) (w : ℝ) : ℝ :=
  ∑ k ∈ range n, ‖mordellKCoeff τ u β δ k‖ * w ^ k

theorem poly_norm_le (cf : ℕ → ℂ) (n : ℕ) (x xa xb : ℝ) (h1 : xa ≤ x) (h2 : x ≤ xb) :
    ‖∑ k ∈ range n, cf k * ((x - xa : ℝ) : ℂ) ^ k‖ ≤ ∑ k ∈ range n, ‖cf k‖ * (xb - xa) ^ k := by
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun k _ => ?_))
  rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (by linarith)]
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by linarith) (by linarith) k) (norm_nonneg _)

theorem poly_norm_le_conj (cf : ℕ → ℂ) (n : ℕ) (x xa xb : ℝ) (h1 : xa ≤ x) (h2 : x ≤ xb) :
    ‖∑ k ∈ range n, (starRingEnd ℂ) (cf k) * ((x - xa : ℝ) : ℂ) ^ k‖ ≤
      ∑ k ∈ range n, ‖cf k‖ * (xb - xa) ^ k := by
  have := poly_norm_le (fun k => (starRingEnd ℂ) (cf k)) n x xa xb h1 h2
  simpa [Complex.norm_conj] using this


/-- The automatic zero-case bound of refined window `i`. -/
noncomputable def lvB (τ : ℝ) (cs : Cuts (2 * τ)) (u0 β xa xb δ : ℝ) (n0 : ℤ) (i : ℕ) : ℝ :=
  polyBnd τ ((intU (n0 + ((i / cs.W : ℕ) : ℤ)) u0 + intB (n0 + ((i / cs.W : ℕ) : ℤ)) β * rSub cs u0 β xa xb n0 i) -
      ((n0 + ((i / cs.W : ℕ) : ℤ)).natAbs : ℕ)) (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β) δ
    (mordellAllN (2 * τ) ((intU (n0 + ((i / cs.W : ℕ) : ℤ)) u0 +
      intB (n0 + ((i / cs.W : ℕ) : ℤ)) β * rSub cs u0 β xa xb n0 i) -
      ((n0 + ((i / cs.W : ℕ) : ℤ)).natAbs : ℕ)) δ) (rSub cs u0 β xa xb n0 (i + 1) - rSub cs u0 β xa xb n0 i)

theorem kterm_level_auto (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (cs : Cuts (2 * τ)) (j R m : ℕ) (n0 : ℤ) (N : ℕ) (hτ : 0 < τ) (hβ : 0 < β) (hK : 0 < K)
    (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η)
    (hℓ0 : ellK u0 β n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u0 β n0 1)
    (hℓN1 : ellK u0 β n0 (N - 1) ≤ xb) (hℓN : xb ≤ ellK u0 β n0 N) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        mordellK τ (u0 + β * x)) -
      ∑ i ∈ range (cs.W * N), kwinValAll τ γ b0 b1 b2 (intU (n0 + ((i / cs.W : ℕ) : ℤ)) u0)
        (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub cs u0 β xa xb n0 i)
        (rSub cs u0 β xa xb n0 (i + 1)) ε εA δ η j R m (n0 + ((i / cs.W : ℕ) : ℤ)).natAbs‖ ≤
      ∑ i ∈ range (cs.W * N), kwinErrAll τ γ b0 b1 b2 (intU (n0 + ((i / cs.W : ℕ) : ℤ)) u0)
        (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub cs u0 β xa xb n0 i)
        (rSub cs u0 β xa xb n0 (i + 1)) ε εA δ η (lvB τ cs u0 β xa xb δ n0 i) j R m (n0 + ((i / cs.W : ℕ) : ℤ)).natAbs := by
  exact kterm_level_value τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η cs j R m n0 N (lvB τ cs u0 β xa xb δ n0) hτ hβ hK hxab hε hεA hδ hη hℓ0 hℓ1 hℓN1 hℓN
    (fun i _ x h1 h2 => by
      unfold lvB polyBnd
      exact poly_norm_le _ _ x _ _ h1 h2)

theorem kterm_conj_level_auto (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (cs : Cuts (2 * τ)) (j R m : ℕ) (n0 : ℤ) (N : ℕ) (hτ : 0 < τ) (hβ : 0 < β) (hK : 0 < K)
    (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η)
    (hℓ0 : ellK u0 β n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u0 β n0 1)
    (hℓN1 : ellK u0 β n0 (N - 1) ≤ xb) (hℓN : xb ≤ ellK u0 β n0 N) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        (starRingEnd ℂ) (mordellK τ (u0 + β * x))) -
      ∑ i ∈ range (cs.W * N), kwinValAllc τ γ b0 b1 b2 (intU (n0 + ((i / cs.W : ℕ) : ℤ)) u0)
        (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub cs u0 β xa xb n0 i)
        (rSub cs u0 β xa xb n0 (i + 1)) ε εA δ η j R m (n0 + ((i / cs.W : ℕ) : ℤ)).natAbs‖ ≤
      ∑ i ∈ range (cs.W * N), kwinErrAllc τ γ b0 b1 b2 (intU (n0 + ((i / cs.W : ℕ) : ℤ)) u0)
        (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub cs u0 β xa xb n0 i)
        (rSub cs u0 β xa xb n0 (i + 1)) ε εA δ η (lvB τ cs u0 β xa xb δ n0 i) j R m (n0 + ((i / cs.W : ℕ) : ℤ)).natAbs := by
  exact kterm_conj_level_value τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η cs j R m n0 N (lvB τ cs u0 β xa xb δ n0) hτ hβ hK hxab hε hεA hδ hη hℓ0 hℓ1 hℓN1 hℓN
    (fun i _ x h1 h2 => by
      unfold lvB polyBnd
      exact poly_norm_le_conj _ _ x _ _ h1 h2)

theorem kterm_level_auto_negβ (τ : ℝ) (γ : ℂ) (u0 β : ℝ) (b0 b1 b2 u1 β1 q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (cs : Cuts (2 * τ)) (j R m : ℕ) (n0 : ℤ) (N : ℕ) (hτ : 0 < τ) (hu1 : u1 = -u0) (hb1 : β1 = -β) (hβ : 0 < β1) (hK : 0 < K)
    (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η)
    (hℓ0 : ellK u1 β1 n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u1 β1 n0 1)
    (hℓN1 : ellK u1 β1 n0 (N - 1) ≤ xb) (hℓN : xb ≤ ellK u1 β1 n0 N) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        mordellK τ (u0 + β * x)) -
      ∑ i ∈ range (cs.W * N), kwinValAll τ γ b0 b1 b2 (intU (n0 + ((i / cs.W : ℕ) : ℤ)) u1)
        (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β1) q0 q1 q2 c K (rSub cs u1 β1 xa xb n0 i)
        (rSub cs u1 β1 xa xb n0 (i + 1)) ε εA δ η j R m (n0 + ((i / cs.W : ℕ) : ℤ)).natAbs‖ ≤
      ∑ i ∈ range (cs.W * N), kwinErrAll τ γ b0 b1 b2 (intU (n0 + ((i / cs.W : ℕ) : ℤ)) u1)
        (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β1) q0 q1 q2 c K (rSub cs u1 β1 xa xb n0 i)
        (rSub cs u1 β1 xa xb n0 (i + 1)) ε εA δ η (lvB τ cs u1 β1 xa xb δ n0 i) j R m (n0 + ((i / cs.W : ℕ) : ℤ)).natAbs := by
  exact kterm_level_value_negβ τ γ u0 β b0 b1 b2 u1 β1 q0 q1 q2 c K xa xb ε εA δ η cs j R m n0 N (lvB τ cs u1 β1 xa xb δ n0) hτ hu1 hb1 hβ hK hxab hε hεA hδ hη hℓ0 hℓ1 hℓN1 hℓN
    (fun i _ x h1 h2 => by
      unfold lvB polyBnd
      exact poly_norm_le _ _ x _ _ h1 h2)

theorem kterm_conj_level_auto_negβ (τ : ℝ) (γ : ℂ) (u0 β : ℝ) (b0 b1 b2 u1 β1 q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (cs : Cuts (2 * τ)) (j R m : ℕ) (n0 : ℤ) (N : ℕ) (hτ : 0 < τ) (hu1 : u1 = -u0) (hb1 : β1 = -β) (hβ : 0 < β1) (hK : 0 < K)
    (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η)
    (hℓ0 : ellK u1 β1 n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u1 β1 n0 1)
    (hℓN1 : ellK u1 β1 n0 (N - 1) ≤ xb) (hℓN : xb ≤ ellK u1 β1 n0 N) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        (starRingEnd ℂ) (mordellK τ (u0 + β * x))) -
      ∑ i ∈ range (cs.W * N), kwinValAllc τ γ b0 b1 b2 (intU (n0 + ((i / cs.W : ℕ) : ℤ)) u1)
        (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β1) q0 q1 q2 c K (rSub cs u1 β1 xa xb n0 i)
        (rSub cs u1 β1 xa xb n0 (i + 1)) ε εA δ η j R m (n0 + ((i / cs.W : ℕ) : ℤ)).natAbs‖ ≤
      ∑ i ∈ range (cs.W * N), kwinErrAllc τ γ b0 b1 b2 (intU (n0 + ((i / cs.W : ℕ) : ℤ)) u1)
        (intB (n0 + ((i / cs.W : ℕ) : ℤ)) β1) q0 q1 q2 c K (rSub cs u1 β1 xa xb n0 i)
        (rSub cs u1 β1 xa xb n0 (i + 1)) ε εA δ η (lvB τ cs u1 β1 xa xb δ n0 i) j R m (n0 + ((i / cs.W : ℕ) : ℤ)).natAbs := by
  exact kterm_conj_level_value_negβ τ γ u0 β b0 b1 b2 u1 β1 q0 q1 q2 c K xa xb ε εA δ η cs j R m n0 N (lvB τ cs u1 β1 xa xb δ n0) hτ hu1 hb1 hβ hK hxab hε hεA hδ hη hℓ0 hℓ1 hℓN1 hℓN
    (fun i _ x h1 h2 => by
      unfold lvB polyBnd
      exact poly_norm_le_conj _ _ x _ _ h1 h2)

end ThreeTen
end DirichletDivisor
