module

public import DirichletDivisor.FrequencyLocalized.QuadKLevelChain

@[expose] public section

set_option linter.style.whitespace false

/-!
# Conjugate chains and levels
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

/-- A Mordell-kernel term over a chain of windows, each with its own integer branch and zero-case bound. -/
theorem kterm_conj_chain_value_int (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K ε εA δ η : ℝ)
    (j R m : ℕ) (p : ℕ → ℝ) (N : ℕ) (nb : ℕ → ℤ) (B : ℕ → ℝ) (hτ : 0 < τ) (hK : 0 < K)
    (hε : 0 < ε) (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η)
    (hp : ∀ i ∈ range N, p i ≤ p (i + 1))
    (hs : ∀ i ∈ range N, |β| * (p (i + 1) - p i) ≤ 1 / 20)
    (hseg : ∀ i ∈ range N, ∀ x : ℝ, p i ≤ x → x ≤ p (i + 1) → |u0 + β * x - nb i| ≤ 1 / 2)
    (hB : ∀ i ∈ range N, ∀ x : ℝ, p i ≤ x → x ≤ p (i + 1) →
      ‖∑ k ∈ range (mordellAllN (2 * τ) ((intU (nb i) u0 + intB (nb i) β * p i) - ((nb i).natAbs : ℕ)) δ),
        (starRingEnd ℂ) (mordellKCoeff τ ((intU (nb i) u0 + intB (nb i) β * p i) - ((nb i).natAbs : ℕ))
          (intB (nb i) β) δ k) * ((x - p i : ℝ) : ℂ) ^ k‖ ≤ B i) :
    ‖remI c K j (p 0) (p N) q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        (starRingEnd ℂ) (mordellK τ (u0 + β * x))) -
      ∑ i ∈ range N, kwinValAllc τ γ b0 b1 b2 (intU (nb i) u0) (intB (nb i) β) q0 q1 q2 c K (p i)
        (p (i + 1)) ε εA δ η j R m (nb i).natAbs‖ ≤
      ∑ i ∈ range N, kwinErrAllc τ γ b0 b1 b2 (intU (nb i) u0) (intB (nb i) β) q0 q1 q2 c K (p i)
        (p (i + 1)) ε εA δ η (B i) j R m (nb i).natAbs := by
  have hcW : Continuous fun x : ℝ => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
      (starRingEnd ℂ) (mordellK τ (u0 + β * x)) :=
    (continuous_const.mul (unitPhase_continuous.comp (by fun_prop))).mul
      (Complex.continuous_conj.comp ((mordellK_continuous τ hτ).comp (by fun_prop : Continuous fun x : ℝ => u0 + β * x)))
  exact remI_chain_value c K j q0 q1 q2 _ hcW p N _ _ (fun i hi =>
    kterm_conj_window_value_int τ γ b0 b1 b2 u0 β q0 q1 q2 c K (p i) (p (i + 1)) ε εA δ η (B i) j R m
      (nb i) hτ hK (hp i hi) hε hεA hδ hη (hs i hi) (hseg i hi) (hB i hi))

theorem kterm_conj_level_value (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m : ℕ) (n0 : ℤ) (N : ℕ) (B : ℕ → ℝ) (hτ : 0 < τ) (hβ : 0 < β) (hK : 0 < K)
    (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η)
    (hℓ0 : ellK u0 β n0 0 ≤ xa) (hℓ1 : xa ≤ ellK u0 β n0 1)
    (hℓN1 : ellK u0 β n0 (N - 1) ≤ xb) (hℓN : xb ≤ ellK u0 β n0 N)
    (hB : ∀ i ∈ range (20 * N), ∀ x : ℝ, rSub u0 β xa xb n0 i ≤ x → x ≤ rSub u0 β xa xb n0 (i + 1) →
      ‖∑ k ∈ range (mordellAllN (2 * τ) ((intU (n0 + ((i / 20 : ℕ) : ℤ)) u0 +
          intB (n0 + ((i / 20 : ℕ) : ℤ)) β * rSub u0 β xa xb n0 i) -
          ((n0 + ((i / 20 : ℕ) : ℤ)).natAbs : ℕ)) δ),
        (starRingEnd ℂ) (mordellKCoeff τ ((intU (n0 + ((i / 20 : ℕ) : ℤ)) u0 +
          intB (n0 + ((i / 20 : ℕ) : ℤ)) β * rSub u0 β xa xb n0 i) -
          ((n0 + ((i / 20 : ℕ) : ℤ)).natAbs : ℕ)) (intB (n0 + ((i / 20 : ℕ) : ℤ)) β) δ k) *
          ((x - rSub u0 β xa xb n0 i : ℝ) : ℂ) ^ k‖ ≤ B i) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        (starRingEnd ℂ) (mordellK τ (u0 + β * x))) -
      ∑ i ∈ range (20 * N), kwinValAllc τ γ b0 b1 b2 (intU (n0 + ((i / 20 : ℕ) : ℤ)) u0)
        (intB (n0 + ((i / 20 : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub u0 β xa xb n0 i)
        (rSub u0 β xa xb n0 (i + 1)) ε εA δ η j R m (n0 + ((i / 20 : ℕ) : ℤ)).natAbs‖ ≤
      ∑ i ∈ range (20 * N), kwinErrAllc τ γ b0 b1 b2 (intU (n0 + ((i / 20 : ℕ) : ℤ)) u0)
        (intB (n0 + ((i / 20 : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub u0 β xa xb n0 i)
        (rSub u0 β xa xb n0 (i + 1)) ε εA δ η (B i) j R m (n0 + ((i / 20 : ℕ) : ℤ)).natAbs := by
  have h0 := rSub_zero u0 β xa xb n0 hℓ0 hxab
  have hN := rSub_last u0 β xa xb n0 N hℓN hxab
  have := kterm_conj_chain_value_int τ γ b0 b1 b2 u0 β q0 q1 q2 c K ε εA δ η j R m
    (rSub u0 β xa xb n0) (20 * N) (fun i => n0 + ((i / 20 : ℕ) : ℤ)) B hτ hK hε hεA hδ hη
    (fun i _ => by
      rw [rSub_succ]
      have := pClamp_mono u0 β xa xb n0 (i / 20) hβ
      linarith)
    (fun i _ => by
      rw [rSub_succ, abs_of_pos hβ]
      have h1 := pClamp_step u0 β xa xb n0 (i / 20) hβ hxab
      have : β * (pClamp u0 β xa xb n0 (i / 20 + 1) - pClamp u0 β xa xb n0 (i / 20)) ≤ 1 := by
        calc _ ≤ β * (1 / β) := mul_le_mul_of_nonneg_left h1 hβ.le
          _ = 1 := by field_simp
      nlinarith)
    (fun i hi x hx1 hx2 => rSub_branch u0 β xa xb n0 N i hβ hxab hℓ1 hℓN1 (Finset.mem_range.1 hi) x
      hx1 hx2)
    hB
  rw [h0, hN] at this
  exact this

end ThreeTen
end DirichletDivisor
