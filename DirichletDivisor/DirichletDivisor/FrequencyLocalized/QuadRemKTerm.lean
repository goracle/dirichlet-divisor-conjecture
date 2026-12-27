module

public import DirichletDivisor.FrequencyLocalized.MordellKerGoodAll

@[expose] public section

set_option linter.style.whitespace false

/-!
# Kernel terms: `γ · e(b0 + b1 x + b2 x²) · K(u0 + βx)` (or its conjugate) are `RemEv` (WP4 assembly)
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- A kernel term: constant, times a quadratic unit phase, times the kernel (or its conjugate) at an
affine argument. -/
def KTerm (τ : ℝ) (f : ℝ → ℂ) : Prop :=
  ∃ (γ : ℂ) (b0 b1 b2 u0 β : ℝ),
    (∀ x, f x = γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * mordellK τ (u0 + β * x)) ∨
    (∀ x, f x = γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
      (starRingEnd ℂ) (mordellK τ (u0 + β * x)))

theorem kterm_continuous (τ : ℝ) (hτ : 0 < τ) {f : ℝ → ℂ} (h : KTerm τ f) : Continuous f := by
  obtain ⟨γ, b0, b1, b2, u0, β, h | h⟩ := h
  · have : f = fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * mordellK τ (u0 + β * x) := funext h
    rw [this]
    exact (continuous_const.mul (unitPhase_continuous.comp (by fun_prop))).mul
      ((mordellK_continuous τ hτ).comp (by fun_prop))
  · have : f = fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        (starRingEnd ℂ) (mordellK τ (u0 + β * x)) := funext h
    rw [this]
    exact (continuous_const.mul (unitPhase_continuous.comp (by fun_prop))).mul
      (Complex.continuous_conj.comp ((mordellK_continuous τ hτ).comp (by fun_prop)))

theorem kterm_remEv (τ : ℝ) (hτ : 0 < τ) {f : ℝ → ℂ} (h : KTerm τ f) (xa xb : ℝ) (hxab : xa ≤ xb)
    (c K : ℝ) (j : ℕ) (q0 q1 q2 : ℝ) (hK : 0 ≤ K) : RemEv c K j xa xb q0 q1 q2 f := by
  obtain ⟨γ, b0, b1, b2, u0, β, h | h⟩ := h
  · have hG := (kerP_all τ u0 β xa xb hτ hxab).1
    have e1 := rem_ev_phase c K j xa xb q0 q1 q2 b0 b1 b2 _ (hG.2 c K j _ _ _ hK)
    have e2 := rem_ev_smul c K j xa xb q0 q1 q2 _ γ e1
    exact rem_ev_congr c K j xa xb q0 q1 q2 _ _ hxab (fun x _ _ => by rw [h x]; ring) e2
  · have hG := (kerP_all τ u0 β xa xb hτ hxab).2
    have e1 := rem_ev_phase c K j xa xb q0 q1 q2 b0 b1 b2 _ (hG.2 c K j _ _ _ hK)
    have e2 := rem_ev_smul c K j xa xb q0 q1 q2 _ γ e1
    exact rem_ev_congr c K j xa xb q0 q1 q2 _ _ hxab (fun x _ _ => by rw [h x]; ring) e2

theorem KTerm.mul_phase {τ : ℝ} {f : ℝ → ℂ} (h : KTerm τ f) (lam : ℂ) (a0 a1 a2 : ℝ) :
    KTerm τ (fun x => lam * unitPhase (a0 + a1 * x + a2 * x ^ 2) * f x) := by
  obtain ⟨γ, b0, b1, b2, u0, β, h | h⟩ := h
  · refine ⟨lam * γ, a0 + b0, a1 + b1, a2 + b2, u0, β, Or.inl fun x => ?_⟩
    beta_reduce
    rw [h x, show a0 + b0 + (a1 + b1) * x + (a2 + b2) * x ^ 2 =
      (a0 + a1 * x + a2 * x ^ 2) + (b0 + b1 * x + b2 * x ^ 2) by ring,
      unitPhase_add (a0 + a1 * x + a2 * x ^ 2) (b0 + b1 * x + b2 * x ^ 2)]
    ring
  · refine ⟨lam * γ, a0 + b0, a1 + b1, a2 + b2, u0, β, Or.inr fun x => ?_⟩
    beta_reduce
    rw [h x, show a0 + b0 + (a1 + b1) * x + (a2 + b2) * x ^ 2 =
      (a0 + a1 * x + a2 * x ^ 2) + (b0 + b1 * x + b2 * x ^ 2) by ring,
      unitPhase_add (a0 + a1 * x + a2 * x ^ 2) (b0 + b1 * x + b2 * x ^ 2)]
    ring

theorem KTerm.neg {τ : ℝ} {f : ℝ → ℂ} (h : KTerm τ f) : KTerm τ (fun x => -f x) := by
  obtain ⟨γ, b0, b1, b2, u0, β, h | h⟩ := h
  · exact ⟨-γ, b0, b1, b2, u0, β, Or.inl fun x => by beta_reduce; rw [h x]; ring⟩
  · exact ⟨-γ, b0, b1, b2, u0, β, Or.inr fun x => by beta_reduce; rw [h x]; ring⟩

end ThreeTen
end DirichletDivisor
