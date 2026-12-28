import DirichletDivisor.FrequencyLocalized.LedgerCoeff
import DirichletDivisor.FrequencyLocalized.KTermDispatch
import DirichletDivisor.FrequencyLocalized.QuadKWindowValueAll
import DirichletDivisor.FrequencyLocalized.QuadKWindowValueAllc
import DirichletDivisor.FrequencyLocalized.QuadKWindowValueP
import DirichletDivisor.FrequencyLocalized.QuadKWindowValuePc
import DirichletDivisor.FrequencyLocalized.QuadKWindowValueZ
import DirichletDivisor.FrequencyLocalized.QuadKWindowValueZc
import DirichletDivisor.FrequencyLocalized.QuadKWindowValueDc

/-!
# Monotone-affine structure of the window error ledgers

Each `kwinErr*` is `‖γ‖ Σ_k A_k X_k + Σ_i Q_i + const`, with `X_k` the shift/reflection moment
errors and `Q_i` the boundary `qampErr`s.  Given monotone-affine bounds for those pieces, the
window error is monotone affine with the corresponding combined coefficients.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem kwinErrD_cmono (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ)
    (Ex EAx Eq EAq : ℕ → ℝ)
    (hX : ∀ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
      CMono (fun e eA => xmomentShiftErr 0 (q1 + b1) (-(q2 + b2)) c K xa xb e eA j k R m) (Ex k) (EAx k))
    (hQ : ∀ i ∈ range b, CMono (fun e eA => qampErr (γ * bdLam τ b i) (b0 + bdA0 τ β (u0 + β * xa) xa b i)
      (b1 + bdA1 τ β (u0 + β * xa) xa b i) (b2 + bdA2 τ β) q0 q1 q2 c K xa xb e eA η j R m) (Eq i) (EAq i)) :
    CMono (fun e eA => kwinErrD τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ), ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖ * Ex k + ∑ i ∈ range b, Eq i)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ), ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖ * EAx k + ∑ i ∈ range b, EAq i) := by
  have := CMono.window_shape (N := mordellAllN (2 * τ) ((u0 + β * xa) - b) δ) (b := b) ‖γ‖
    (K ^ j * K * ((xb - xa) * (‖γ‖ * δ))) (norm_nonneg _)
    (fun k => ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖) (fun k => norm_nonneg _)
    (fun k e eA => xmomentShiftErr 0 (q1 + b1) (-(q2 + b2)) c K xa xb e eA j k R m)
    (fun i e eA => qampErr (γ * bdLam τ b i) (b0 + bdA0 τ β (u0 + β * xa) xa b i)
      (b1 + bdA1 τ β (u0 + β * xa) xa b i) (b2 + bdA2 τ β) q0 q1 q2 c K xa xb e eA η j R m)
    Ex EAx Eq EAq hX hQ
  exact this.congr (fun e eA => by unfold kwinErrD; first | rfl | ring)

theorem kwinErrDc_cmono (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ)
    (Ex EAx Eq EAq : ℕ → ℝ)
    (hX : ∀ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
      CMono (fun e eA => xmomentShiftErr 0 (q1 + b1) (-(q2 + b2)) c K xa xb e eA j k R m) (Ex k) (EAx k))
    (hQ : ∀ i ∈ range b, CMono (fun e eA => qampErr (γ * bdLam τ b i) (b0 + -(bdA0 τ β (u0 + β * xa) xa b i))
      (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb e eA η j R m) (Eq i) (EAq i)) :
    CMono (fun e eA => kwinErrDc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ), ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖ * Ex k + ∑ i ∈ range b, Eq i)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ), ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖ * EAx k + ∑ i ∈ range b, EAq i) := by
  have := CMono.window_shape (N := mordellAllN (2 * τ) ((u0 + β * xa) - b) δ) (b := b) ‖γ‖
    (K ^ j * K * ((xb - xa) * (‖γ‖ * δ))) (norm_nonneg _)
    (fun k => ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖) (fun k => norm_nonneg _)
    (fun k e eA => xmomentShiftErr 0 (q1 + b1) (-(q2 + b2)) c K xa xb e eA j k R m)
    (fun i e eA => qampErr (γ * bdLam τ b i) (b0 + -(bdA0 τ β (u0 + β * xa) xa b i))
      (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb e eA η j R m)
    Ex EAx Eq EAq hX hQ
  exact this.congr (fun e eA => by unfold kwinErrDc; first | rfl | ring)

theorem kwinErrP_cmono (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ)
    (Ex EAx Eq EAq : ℕ → ℝ)
    (hX : ∀ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xb) - b) δ),
      CMono (fun e eA => xmomentReflErr 0 (-(q1 + b1)) (q2 + b2) (-c) K xa xb e eA j k R m) (Ex k) (EAx k))
    (hQ : ∀ i ∈ range b, CMono (fun e eA => qampErr (γ * bdLam τ b i) (b0 + bdR0 τ (-β) (u0 + β * xb) xb b i)
      (b1 + bdR1 τ (-β) (u0 + β * xb) xb b i) (b2 + bdR2 τ β) q0 q1 q2 c K xa xb e eA η j R m) (Eq i) (EAq i)) :
    CMono (fun e eA => kwinErrP τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xb) - b) δ), ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xb) - b) (-β) δ k)‖ * Ex k + ∑ i ∈ range b, Eq i)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xb) - b) δ), ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xb) - b) (-β) δ k)‖ * EAx k + ∑ i ∈ range b, EAq i) := by
  have := CMono.window_shape (N := mordellAllN (2 * τ) ((u0 + β * xb) - b) δ) (b := b) ‖γ‖
    (K ^ j * K * ((xb - xa) * (‖γ‖ * δ))) (norm_nonneg _)
    (fun k => ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xb) - b) (-β) δ k)‖) (fun k => norm_nonneg _)
    (fun k e eA => xmomentReflErr 0 (-(q1 + b1)) (q2 + b2) (-c) K xa xb e eA j k R m)
    (fun i e eA => qampErr (γ * bdLam τ b i) (b0 + bdR0 τ (-β) (u0 + β * xb) xb b i)
      (b1 + bdR1 τ (-β) (u0 + β * xb) xb b i) (b2 + bdR2 τ β) q0 q1 q2 c K xa xb e eA η j R m)
    Ex EAx Eq EAq hX hQ
  exact this.congr (fun e eA => by unfold kwinErrP; first | rfl | ring)

theorem kwinErrPc_cmono (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ)
    (Ex EAx Eq EAq : ℕ → ℝ)
    (hX : ∀ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xb) - b) δ),
      CMono (fun e eA => xmomentReflErr 0 (-(q1 + b1)) (q2 + b2) (-c) K xa xb e eA j k R m) (Ex k) (EAx k))
    (hQ : ∀ i ∈ range b, CMono (fun e eA => qampErr (γ * bdLam τ b i) (b0 + -(bdR0 τ (-β) (u0 + β * xb) xb b i))
      (b1 + -(bdR1 τ (-β) (u0 + β * xb) xb b i)) (b2 + -(bdR2 τ β)) q0 q1 q2 c K xa xb e eA η j R m) (Eq i) (EAq i)) :
    CMono (fun e eA => kwinErrPc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xb) - b) δ), ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) ((starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xb) - b) (-β) δ k))‖ * Ex k + ∑ i ∈ range b, Eq i)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xb) - b) δ), ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) ((starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xb) - b) (-β) δ k))‖ * EAx k + ∑ i ∈ range b, EAq i) := by
  have := CMono.window_shape (N := mordellAllN (2 * τ) ((u0 + β * xb) - b) δ) (b := b) ‖γ‖
    (K ^ j * K * ((xb - xa) * (‖γ‖ * δ))) (norm_nonneg _)
    (fun k => ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) ((starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xb) - b) (-β) δ k))‖) (fun k => norm_nonneg _)
    (fun k e eA => xmomentReflErr 0 (-(q1 + b1)) (q2 + b2) (-c) K xa xb e eA j k R m)
    (fun i e eA => qampErr (γ * bdLam τ b i) (b0 + -(bdR0 τ (-β) (u0 + β * xb) xb b i))
      (b1 + -(bdR1 τ (-β) (u0 + β * xb) xb b i)) (b2 + -(bdR2 τ β)) q0 q1 q2 c K xa xb e eA η j R m)
    Ex EAx Eq EAq hX hQ
  exact this.congr (fun e eA => by unfold kwinErrPc; first | rfl | ring)

theorem kwinErrZ_cmono (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (Ex EAx Eq EAq : ℕ → ℝ)
    (hX : ∀ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
      CMono (fun e eA => xmomentShiftErr 0 (q1 + b1) (-(-η)) c K xa xb e eA j k R m) (Ex k) (EAx k))
    (hQ : ∀ i ∈ range b, CMono (fun e eA => qampErr (γ * bdLam τ b i) (b0 + bdA0 τ β (u0 + β * xa) xa b i)
      (b1 + bdA1 τ β (u0 + β * xa) xa b i) (b2 + bdA2 τ β) q0 q1 q2 c K xa xb e eA η j R m) (Eq i) (EAq i)) :
    CMono (fun e eA => kwinErrZ τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ), ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖ * Ex k + ∑ i ∈ range b, Eq i)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ), ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖ * EAx k + ∑ i ∈ range b, EAq i) := by
  have := CMono.window_shape (N := mordellAllN (2 * τ) ((u0 + β * xa) - b) δ) (b := b) ‖γ‖
    (‖γ‖ * (K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|0 - -η| * (|xa| + |xb|) ^ 2))))) + K ^ j * K * ((xb - xa) * (‖γ‖ * δ))) (norm_nonneg _)
    (fun k => ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖) (fun k => norm_nonneg _)
    (fun k e eA => xmomentShiftErr 0 (q1 + b1) (-(-η)) c K xa xb e eA j k R m)
    (fun i e eA => qampErr (γ * bdLam τ b i) (b0 + bdA0 τ β (u0 + β * xa) xa b i)
      (b1 + bdA1 τ β (u0 + β * xa) xa b i) (b2 + bdA2 τ β) q0 q1 q2 c K xa xb e eA η j R m)
    Ex EAx Eq EAq hX hQ
  exact this.congr (fun e eA => by unfold kwinErrZ; first | rfl | ring)

theorem kwinErrZc_cmono (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (Ex EAx Eq EAq : ℕ → ℝ)
    (hX : ∀ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
      CMono (fun e eA => xmomentShiftErr 0 (q1 + b1) (-(-η)) c K xa xb e eA j k R m) (Ex k) (EAx k))
    (hQ : ∀ i ∈ range b, CMono (fun e eA => qampErr (γ * bdLam τ b i) (b0 + -(bdA0 τ β (u0 + β * xa) xa b i))
      (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb e eA η j R m) (Eq i) (EAq i)) :
    CMono (fun e eA => kwinErrZc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ), ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖ * Ex k + ∑ i ∈ range b, Eq i)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ), ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖ * EAx k + ∑ i ∈ range b, EAq i) := by
  have := CMono.window_shape (N := mordellAllN (2 * τ) ((u0 + β * xa) - b) δ) (b := b) ‖γ‖
    (‖γ‖ * (K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|0 - -η| * (|xa| + |xb|) ^ 2))))) + K ^ j * K * ((xb - xa) * (‖γ‖ * δ))) (norm_nonneg _)
    (fun k => ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖) (fun k => norm_nonneg _)
    (fun k e eA => xmomentShiftErr 0 (q1 + b1) (-(-η)) c K xa xb e eA j k R m)
    (fun i e eA => qampErr (γ * bdLam τ b i) (b0 + -(bdA0 τ β (u0 + β * xa) xa b i))
      (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb e eA η j R m)
    Ex EAx Eq EAq hX hQ
  exact this.congr (fun e eA => by unfold kwinErrZc; first | rfl | ring)

theorem kwinErrAll_cmono (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (E EA : ℝ)
    (h1 : q2 + b2 < 0 → CMono (fun e eA => kwinErrD τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b) E EA)
    (h2 : 0 < q2 + b2 → CMono (fun e eA => kwinErrP τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b) E EA)
    (h3 : ¬ q2 + b2 < 0 → ¬ 0 < q2 + b2 →
      CMono (fun e eA => kwinErrZ τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) E EA) :
    CMono (fun e eA => kwinErrAll τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) E EA := by
  unfold kwinErrAll
  by_cases c1 : q2 + b2 < 0
  · simpa [c1] using h1 c1
  · by_cases c2 : 0 < q2 + b2
    · simpa [c1, c2] using h2 c2
    · simpa [c1, c2] using h3 c1 c2

theorem kwinErrAllc_cmono (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (E EA : ℝ)
    (h1 : q2 + b2 < 0 → CMono (fun e eA => kwinErrDc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b) E EA)
    (h2 : 0 < q2 + b2 → CMono (fun e eA => kwinErrPc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b) E EA)
    (h3 : ¬ q2 + b2 < 0 → ¬ 0 < q2 + b2 →
      CMono (fun e eA => kwinErrZc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) E EA) :
    CMono (fun e eA => kwinErrAllc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) E EA := by
  unfold kwinErrAllc
  by_cases c1 : q2 + b2 < 0
  · simpa [c1] using h1 c1
  · by_cases c2 : 0 < q2 + b2
    · simpa [c1, c2] using h2 c2
    · simpa [c1, c2] using h3 c1 c2

theorem lvErrP_cmono (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ)
    (n0 : ℤ) (N : ℕ) (E EA : ℕ → ℝ)
    (h : ∀ i ∈ range ((csOf τ).W * N), CMono (fun e eA =>
      if cj then kwinErrAllc τ γ b0 b1 b2 (intU (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) u)
        (intB (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub (csOf τ) u β xa xb n0 i)
        (rSub (csOf τ) u β xa xb n0 (i + 1)) e eA δ η (lvB τ (csOf τ) u β xa xb δ n0 i) j R m
        (n0 + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs
      else kwinErrAll τ γ b0 b1 b2 (intU (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) u)
        (intB (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub (csOf τ) u β xa xb n0 i)
        (rSub (csOf τ) u β xa xb n0 (i + 1)) e eA δ η (lvB τ (csOf τ) u β xa xb δ n0 i) j R m
        (n0 + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs) (E i) (EA i)) :
    CMono (fun e eA => lvErrP cj τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb e eA δ η j R m n0 N)
      (∑ i ∈ range ((csOf τ).W * N), E i) (∑ i ∈ range ((csOf τ).W * N), EA i) := by
  have := CMono.sum (range ((csOf τ).W * N)) h
  exact this.congr (fun e eA => by unfold lvErrP; rfl)

theorem ktErr_cmono (τ : ℝ) (t : KTd) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ) (E EA : ℝ)
    (h1 : 0 < t.β → CMono (fun e eA => lvErrP t.cj τ t.γ t.b0 t.b1 t.b2 t.u0 t.β q0 q1 q2 c K xa xb e eA δ η j R m
      (nOf t.u0 t.β xa) (NOf t.u0 t.β xa xb)) E EA)
    (h2 : t.β < 0 → CMono (fun e eA => lvErrP t.cj τ t.γ t.b0 t.b1 t.b2 (-t.u0) (-t.β) q0 q1 q2 c K xa xb e eA δ η
      j R m (nOf (-t.u0) (-t.β) xa) (NOf (-t.u0) (-t.β) xa xb)) E EA)
    (h3 : t.β = 0 → CMono (fun e eA => zeroErr t.cj τ t.γ t.b0 t.b1 t.b2 t.u0 q0 q1 q2 c K xa xb e eA δ η j R m) E EA) :
    CMono (fun e eA => ktErr τ t q0 q1 q2 c K xa xb e eA δ η j R m) E EA := by
  unfold ktErr
  by_cases a1 : 0 < t.β
  · simpa [a1] using h1 a1
  · by_cases a2 : t.β < 0
    · simpa [a1, a2] using h2 a2
    · exact by
        have : t.β = 0 := le_antisymm (not_lt.1 a1) (not_lt.1 a2)
        simpa [a1, a2] using h3 this

theorem schedRemErr_cmono (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ)
    (E1 EA1 E2 EA2 : ℕ → ℝ)
    (h1 : ∀ l ∈ range L, CMono (fun e eA => ktErr |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|
      (lvTerm1 s0 n0 l) q0 q1 q2 c K xa xb e eA δ η j R m) (E1 l) (EA1 l))
    (h2 : ∀ l ∈ range L, CMono (fun e eA => ktErr |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|
      (lvTerm2 s0 l) q0 q1 q2 c K xa xb e eA δ η j R m) (E2 l) (EA2 l)) :
    CMono (fun e eA => schedRemErr s0 n0 L q0 q1 q2 c K xa xb e eA δ η j R m)
      (∑ l ∈ range L, (E1 l + E2 l)) (∑ l ∈ range L, (EA1 l + EA2 l)) := by
  have := CMono.sum (range L) (fun l hl => (h1 l hl).add (h2 l hl))
  exact this.congr (fun e eA => by unfold schedRemErr; rfl)

/-- Lower bound for the ε accuracy parameter from a monotone-affine bound on the rem ledger. -/
theorem remParEps_ge (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb : ℝ) (j R m : ℕ) (T E EA : ℝ)
    (hT : 0 < T)
    (hcm : CMono (fun e eA => schedRemErr s0 n0 L q0 q1 q2 c K xa xb e eA
      (remParDelta s0 n0 L K xa xb j T) (remParEta s0 n0 L K xa xb j T) j R m) E EA) :
    T / (4 * (E + 1)) ≤ remParEps s0 n0 L q0 q1 q2 c K xa xb j R m T := by
  have hab := hcm.coeff_one_zero
  have hE : 0 ≤ E := (abs_nonneg _).trans hab
  unfold remParEps
  apply div_le_div_of_nonneg_left hT.le (by positivity)
  linarith

theorem remParEpsA_ge (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb : ℝ) (j R m : ℕ) (T E EA : ℝ)
    (hT : 0 < T)
    (hcm : CMono (fun e eA => schedRemErr s0 n0 L q0 q1 q2 c K xa xb e eA
      (remParDelta s0 n0 L K xa xb j T) (remParEta s0 n0 L K xa xb j T) j R m) E EA) :
    T / (4 * (EA + 1)) ≤ remParEpsA s0 n0 L q0 q1 q2 c K xa xb j R m T := by
  have hab := hcm.coeff_zero_one
  have hE : 0 ≤ EA := (abs_nonneg _).trans hab
  unfold remParEpsA
  apply div_le_div_of_nonneg_left hT.le (by positivity)
  linarith

/-- Uniform bit-size form: if every level's two `ktErr` pieces are monotone-affine with coefficients
`≤ 2^e` (both in ε and εA), `L ≤ 2^ℓ` and `1/T ≤ 2^t`, then `1/ε` and `1/εA` are `≤ 2^(e+ℓ+t+4)`. -/
theorem remPar_eps_bits (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb : ℝ) (j R m : ℕ) (T : ℝ)
    (hT : 0 < T) (e ℓ t : ℕ) (hL : L ≤ 2 ^ ℓ) (hTt : 1 / T ≤ 2 ^ t)
    (h1 : ∀ l ∈ range L, ∃ E EA : ℝ, E ≤ 2 ^ e ∧ EA ≤ 2 ^ e ∧
      CMono (fun x y => ktErr |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|
        (lvTerm1 s0 n0 l) q0 q1 q2 c K xa xb x y (remParDelta s0 n0 L K xa xb j T)
        (remParEta s0 n0 L K xa xb j T) j R m) E EA)
    (h2 : ∀ l ∈ range L, ∃ E EA : ℝ, E ≤ 2 ^ e ∧ EA ≤ 2 ^ e ∧
      CMono (fun x y => ktErr |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|
        (lvTerm2 s0 l) q0 q1 q2 c K xa xb x y (remParDelta s0 n0 L K xa xb j T)
        (remParEta s0 n0 L K xa xb j T) j R m) E EA) :
    1 / remParEps s0 n0 L q0 q1 q2 c K xa xb j R m T ≤ 2 ^ (e + ℓ + t + 4) ∧
    1 / remParEpsA s0 n0 L q0 q1 q2 c K xa xb j R m T ≤ 2 ^ (e + ℓ + t + 4) := by
  choose! E1 EA1 hE1 hEA1 hc1 using h1
  choose! E2 EA2 hE2 hEA2 hc2 using h2
  have hcm := schedRemErr_cmono s0 n0 L q0 q1 q2 c K xa xb (remParDelta s0 n0 L K xa xb j T)
    (remParEta s0 n0 L K xa xb j T) j R m E1 EA1 E2 EA2 hc1 hc2
  set E := ∑ l ∈ range L, (E1 l + E2 l)
  set EA := ∑ l ∈ range L, (EA1 l + EA2 l)
  have hLr : (L : ℝ) ≤ 2 ^ ℓ := by exact_mod_cast hL
  have hEb : E ≤ 2 ^ (e + ℓ + 1) := by
    calc E ≤ ∑ l ∈ range L, (2 : ℝ) ^ (e + 1) := Finset.sum_le_sum (fun l hl => by
          have := hE1 l hl; have := hE2 l hl; rw [pow_succ]; linarith)
      _ = L * 2 ^ (e + 1) := by simp
      _ ≤ 2 ^ ℓ * 2 ^ (e + 1) := mul_le_mul_of_nonneg_right hLr (by positivity)
      _ = 2 ^ (e + ℓ + 1) := by rw [← pow_add]; congr 1; omega
  have hEAb : EA ≤ 2 ^ (e + ℓ + 1) := by
    calc EA ≤ ∑ l ∈ range L, (2 : ℝ) ^ (e + 1) := Finset.sum_le_sum (fun l hl => by
          have := hEA1 l hl; have := hEA2 l hl; rw [pow_succ]; linarith)
      _ = L * 2 ^ (e + 1) := by simp
      _ ≤ 2 ^ ℓ * 2 ^ (e + 1) := mul_le_mul_of_nonneg_right hLr (by positivity)
      _ = 2 ^ (e + ℓ + 1) := by rw [← pow_add]; congr 1; omega
  have hE0 : 0 ≤ E := (abs_nonneg _).trans hcm.coeff_one_zero
  have hEA0 : 0 ≤ EA := (abs_nonneg _).trans hcm.coeff_zero_one
  have g1 := remParEps_ge s0 n0 L q0 q1 q2 c K xa xb j R m T E EA hT hcm
  have g2 := remParEpsA_ge s0 n0 L q0 q1 q2 c K xa xb j R m T E EA hT hcm
  have hp1 : (1 : ℝ) ≤ 2 ^ (e + ℓ + 1) := one_le_pow₀ (by norm_num)
  have hpow : (2 : ℝ) ^ (e + ℓ + t + 4) = 4 * (2 * 2 ^ (e + ℓ + 1)) * 2 ^ t := by
    rw [show e + ℓ + t + 4 = (e + ℓ + 1) + t + 3 by omega, pow_add, pow_add]; norm_num; ring
  have key : ∀ X : ℝ, 0 ≤ X → X ≤ 2 ^ (e + ℓ + 1) → ∀ ε, T / (4 * (X + 1)) ≤ ε →
      1 / ε ≤ 2 ^ (e + ℓ + t + 4) := by
    intro X hX hXb ε hε
    have hpos : 0 < T / (4 * (X + 1)) := by positivity
    have hε0 : 0 < ε := lt_of_lt_of_le hpos hε
    calc 1 / ε ≤ 1 / (T / (4 * (X + 1))) := one_div_le_one_div_of_le hpos hε
      _ = 4 * (X + 1) * (1 / T) := by field_simp
      _ ≤ (4 * (2 * 2 ^ (e + ℓ + 1))) * 2 ^ t := by
          apply mul_le_mul _ hTt (by positivity) (by positivity)
          linarith
      _ = _ := hpow.symm
  exact ⟨key E hE0 hEb _ g1, key EA hEA0 hEAb _ g2⟩

end ThreeTen
end DirichletDivisor
