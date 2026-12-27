module

public import DirichletDivisor.FrequencyLocalized.QuadMomCoeffSize
public import DirichletDivisor.FrequencyLocalized.MordellCoeffSize
public import DirichletDivisor.FrequencyLocalized.KTermDispatch
public import DirichletDivisor.FrequencyLocalized.QuadErrAff
public import DirichletDivisor.FrequencyLocalized.QuadKWindowValueAll
public import DirichletDivisor.FrequencyLocalized.QuadKWindowValueAllc

@[expose] public section

set_option linter.style.whitespace false

/-!
# Coefficient bounds for the affine ε-ledger

`CoefLe f A B`: `f` is affine in `(ε, εA)` with `ε`-coefficient `≤ A` and `εA`-coefficient `≤ B`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

def CoefLe (f : ℝ → ℝ → ℝ) (A B : ℝ) : Prop :=
  AffE f ∧ f 1 0 - f 0 0 ≤ A ∧ f 0 1 - f 0 0 ≤ B

theorem CoefLe.const (a : ℝ) : CoefLe (fun _ _ => a) 0 0 :=
  ⟨AffE.const a, by simp, by simp⟩

theorem CoefLe.add {f g : ℝ → ℝ → ℝ} {A B A' B' : ℝ} (hf : CoefLe f A B) (hg : CoefLe g A' B') :
    CoefLe (fun a b => f a b + g a b) (A + A') (B + B') :=
  ⟨hf.1.add hg.1, by simp only; linarith [hf.2.1, hg.2.1], by simp only; linarith [hf.2.2, hg.2.2]⟩

theorem CoefLe.mul_left {f : ℝ → ℝ → ℝ} {A B : ℝ} (hf : CoefLe f A B) {c : ℝ} (hc : 0 ≤ c) :
    CoefLe (fun a b => c * f a b) (c * A) (c * B) :=
  ⟨hf.1.mul_left c, by simp only; nlinarith [hf.2.1], by simp only; nlinarith [hf.2.2]⟩

theorem CoefLe.sum {ι : Type*} (s : Finset ι) {f : ι → ℝ → ℝ → ℝ} {A B : ι → ℝ}
    (hf : ∀ i ∈ s, CoefLe (f i) (A i) (B i)) :
    CoefLe (fun a b => ∑ i ∈ s, f i a b) (∑ i ∈ s, A i) (∑ i ∈ s, B i) := by
  refine ⟨AffE.sum s (fun i hi => (hf i hi).1), ?_, ?_⟩
  · simp only [← Finset.sum_sub_distrib]
    exact Finset.sum_le_sum (fun i hi => (hf i hi).2.1)
  · simp only [← Finset.sum_sub_distrib]
    exact Finset.sum_le_sum (fun i hi => (hf i hi).2.2)

theorem CoefLe.mono {f : ℝ → ℝ → ℝ} {A B A' B' : ℝ} (hf : CoefLe f A B) (h1 : A ≤ A') (h2 : B ≤ B') :
    CoefLe f A' B' := ⟨hf.1, hf.2.1.trans h1, hf.2.2.trans h2⟩

theorem CoefLe.congr {f g : ℝ → ℝ → ℝ} {A B : ℝ} (h : ∀ a b, f a b = g a b) (hg : CoefLe g A B) :
    CoefLe f A B := by
  refine ⟨hg.1.congr h, ?_, ?_⟩
  · rw [h 1 0, h 0 0]; exact hg.2.1
  · rw [h 0 1, h 0 0]; exact hg.2.2

/-- The size parameter of one `xmomentErr` call. -/
noncomputable def xmRho (α β θ w : ℝ) : ℝ :=
  momRho ((α : ℂ) / (2 * (β : ℂ))) ((-(θ : ℂ)) / (2 * (β : ℂ)))
    (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) (w : ℂ)

theorem xmomentErr_coef (η α β θ c K w : ℝ) (j r : ℕ) :
    CoefLe (fun e eA => xmomentErr η α β θ c K w eA j r (fun _ => e))
      (xmRho α β θ w ^ r * ((r + 1).factorial : ℝ))
      (2 * (xmRho α β θ w ^ r * ((r + 1).factorial : ℝ))) := by
  refine ⟨xmomentErr_aff _ _ _ _ _ _ _ _ _, ?_, ?_⟩
  · have hA := Sm_momAP_le (r + 1) (by omega) ((α : ℂ) / (2 * (β : ℂ))) ((-(θ : ℂ)) / (2 * (β : ℂ)))
      (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) (w : ℂ) r
    unfold xmomentErr
    simp only [mul_one, mul_zero]
    unfold Sm at hA
    simpa [xmRho] using hA
  · have hC := Sm_momCP_le (r + 1) (by omega) ((α : ℂ) / (2 * (β : ℂ))) ((-(θ : ℂ)) / (2 * (β : ℂ)))
      (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) (w : ℂ) r
    have hD := Sm_momDP_le (r + 1) (by omega) ((α : ℂ) / (2 * (β : ℂ))) ((-(θ : ℂ)) / (2 * (β : ℂ)))
      (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) (w : ℂ) r
    unfold Sm at hC hD
    unfold xmomentErr
    simp only [mul_one, mul_zero, Finset.sum_const_zero, add_zero, zero_add]
    simp only [xmRho]
    linarith

theorem xmomentShiftErr_coef (η α β c K xa xb : ℝ) (j r R m : ℕ) :
    CoefLe (fun e eA => xmomentShiftErr η α β c K xa xb e eA j r R m)
      (xmRho (α - 2 * β * xa) β (-1) (xb - xa) ^ r * ((r + 1).factorial : ℝ))
      (2 * (xmRho (α - 2 * β * xa) β (-1) (xb - xa) ^ r * ((r + 1).factorial : ℝ))) := by
  unfold xmomentShiftErr; exact xmomentErr_coef _ _ _ _ _ _ _ _ _

theorem xmomentReflErr_coef (η α β c K xa xb : ℝ) (j r R m : ℕ) :
    CoefLe (fun e eA => xmomentReflErr η α β c K xa xb e eA j r R m)
      (xmRho (2 * β * xb - α) β (-1) (xb - xa) ^ r * ((r + 1).factorial : ℝ))
      (2 * (xmRho (2 * β * xb - α) β (-1) (xb - xa) ^ r * ((r + 1).factorial : ℝ))) := by
  unfold xmomentReflErr; exact xmomentErr_coef _ _ _ _ _ _ _ _ _

theorem qampErr_coef (lam : ℂ) (a0 a1 a2 q0 q1 q2 c K xa xb η : ℝ) (j R m : ℕ) :
    CoefLe (fun e eA => qampErr lam a0 a1 a2 q0 q1 q2 c K xa xb e eA η j R m) ‖lam‖ (‖lam‖ * 2) := by
  have hs := xmomentShiftErr_coef 0 (q1 + a1) (-(q2 + a2)) c K xa xb j 0 R m
  have hr := xmomentReflErr_coef 0 (-(q1 + a1)) (q2 + a2) (-c) K xa xb j 0 R m
  have hs' : CoefLe (fun e eA => xmomentShiftErr 0 (q1 + a1) (-(q2 + a2)) c K xa xb e eA j 0 R m) 1 2 := by
    simpa using hs
  have hr' : CoefLe (fun e eA => xmomentReflErr 0 (-(q1 + a1)) (q2 + a2) (-c) K xa xb e eA j 0 R m) 1 2 := by
    simpa using hr
  have hz := xmomentShiftErr_coef 0 (q1 + a1) (-(-η)) c K xa xb j 0 R m
  have hz' : CoefLe (fun e eA => xmomentShiftErr 0 (q1 + a1) (-(-η)) c K xa xb e eA j 0 R m) 1 2 := by
    simpa using hz
  unfold qampErr
  split_ifs
  · have := hs'.mul_left (norm_nonneg lam)
    simpa using this
  · have := hr'.mul_left (norm_nonneg lam)
    simpa using this
  · have := (hz'.add (CoefLe.const (K ^ j * K * ((xb - xa) * (1 * (2 * Real.pi * (|0 - -η| * (|xa| + |xb|) ^ 2)))))))
      |>.mul_left (norm_nonneg lam)
    simpa using this

/-- Generic shape of a window ledger: weighted moment errors plus band terms plus constants. -/
theorem window_coef (g : ℝ) (hg : 0 ≤ g) (n b : ℕ) (w a : ℕ → ℝ) (hw : ∀ k, 0 ≤ w k)
    (E : ℕ → ℝ → ℝ → ℝ) (hE : ∀ k, CoefLe (E k) (a k) (2 * a k)) (l : ℕ → ℝ) (Q : ℕ → ℝ → ℝ → ℝ)
    (hQ : ∀ i, CoefLe (Q i) (l i) (l i * 2)) (c : ℝ) :
    CoefLe (fun e eA => g * (∑ k ∈ range n, w k * E k e eA) + ∑ i ∈ range b, Q i e eA + c)
      (g * ∑ k ∈ range n, w k * a k + ∑ i ∈ range b, l i)
      (g * ∑ k ∈ range n, w k * (2 * a k) + ∑ i ∈ range b, l i * 2) := by
  have h1 : CoefLe (fun e eA => ∑ k ∈ range n, w k * E k e eA) (∑ k ∈ range n, w k * a k)
      (∑ k ∈ range n, w k * (2 * a k)) :=
    CoefLe.sum _ (fun k _ => (hE k).mul_left (hw k))
  have h2 : CoefLe (fun e eA => ∑ i ∈ range b, Q i e eA) (∑ i ∈ range b, l i) (∑ i ∈ range b, l i * 2) :=
    CoefLe.sum _ (fun i _ => hQ i)
  have := ((h1.mul_left hg).add h2).add (CoefLe.const c)
  simpa using this

theorem kwinErrD_coef (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ) :
    CoefLe (fun e eA => kwinErrD τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
          ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖ * (xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ)) +
        ∑ i ∈ range b, ‖γ * bdLam τ b i‖)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
          ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖ * (2 * (xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ))) +
        ∑ i ∈ range b, ‖γ * bdLam τ b i‖ * 2) := by
  have h := window_coef ‖γ‖ (norm_nonneg _) (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ) b
    (fun k => ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖)
    (fun k => xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ)) (fun k => norm_nonneg _)
    (fun k e eA => xmomentShiftErr 0 (q1 + b1) (-(q2 + b2)) c K xa xb e eA j k R m)
    (fun k => xmomentShiftErr_coef 0 (q1 + b1) (-(q2 + b2)) c K xa xb j k R m)
    (fun i => ‖γ * bdLam τ b i‖)
    (fun i e eA => qampErr (γ * bdLam τ b i) (b0 + bdA0 τ β (u0 + β * xa) xa b i) (b1 + bdA1 τ β (u0 + β * xa) xa b i) (b2 + bdA2 τ β) q0 q1 q2 c K xa xb e eA η j R m)
    (fun i => qampErr_coef _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)
    (K ^ j * K * ((xb - xa) * (‖γ‖ * δ)))
  exact CoefLe.congr (fun e eA => by unfold kwinErrD; rfl) h

theorem kwinErrDc_coef (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ) :
    CoefLe (fun e eA => kwinErrDc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
          ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖ * (xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ)) +
        ∑ i ∈ range b, ‖γ * bdLam τ b i‖)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
          ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖ * (2 * (xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ))) +
        ∑ i ∈ range b, ‖γ * bdLam τ b i‖ * 2) := by
  have h := window_coef ‖γ‖ (norm_nonneg _) (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ) b
    (fun k => ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖)
    (fun k => xmRho ((q1 + b1) - 2 * (-(q2 + b2)) * xa) (-(q2 + b2)) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ)) (fun k => norm_nonneg _)
    (fun k e eA => xmomentShiftErr 0 (q1 + b1) (-(q2 + b2)) c K xa xb e eA j k R m)
    (fun k => xmomentShiftErr_coef 0 (q1 + b1) (-(q2 + b2)) c K xa xb j k R m)
    (fun i => ‖γ * bdLam τ b i‖)
    (fun i e eA => qampErr (γ * bdLam τ b i) (b0 + -(bdA0 τ β (u0 + β * xa) xa b i)) (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb e eA η j R m)
    (fun i => qampErr_coef _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)
    (K ^ j * K * ((xb - xa) * (‖γ‖ * δ)))
  exact CoefLe.congr (fun e eA => by unfold kwinErrDc; rfl) h

theorem kwinErrP_coef (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ) :
    CoefLe (fun e eA => kwinErrP τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xb) - b) δ),
          ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xb) - b) (-β) δ k)‖ * (xmRho (2 * (q2 + b2) * xb - (-(q1 + b1))) (q2 + b2) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ)) +
        ∑ i ∈ range b, ‖γ * bdLam τ b i‖)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xb) - b) δ),
          ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xb) - b) (-β) δ k)‖ * (2 * (xmRho (2 * (q2 + b2) * xb - (-(q1 + b1))) (q2 + b2) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ))) +
        ∑ i ∈ range b, ‖γ * bdLam τ b i‖ * 2) := by
  have h := window_coef ‖γ‖ (norm_nonneg _) (mordellAllN (2 * τ) ((u0 + β * xb) - b) δ) b
    (fun k => ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xb) - b) (-β) δ k)‖)
    (fun k => xmRho (2 * (q2 + b2) * xb - (-(q1 + b1))) (q2 + b2) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ)) (fun k => norm_nonneg _)
    (fun k e eA => xmomentReflErr 0 (-(q1 + b1)) (q2 + b2) (-c) K xa xb e eA j k R m)
    (fun k => xmomentReflErr_coef 0 (-(q1 + b1)) (q2 + b2) (-c) K xa xb j k R m)
    (fun i => ‖γ * bdLam τ b i‖)
    (fun i e eA => qampErr (γ * bdLam τ b i) (b0 + bdR0 τ (-β) (u0 + β * xb) xb b i) (b1 + bdR1 τ (-β) (u0 + β * xb) xb b i) (b2 + bdR2 τ β) q0 q1 q2 c K xa xb e eA η j R m)
    (fun i => qampErr_coef _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)
    (K ^ j * K * ((xb - xa) * (‖γ‖ * δ)))
  exact CoefLe.congr (fun e eA => by unfold kwinErrP; rfl) h

theorem kwinErrPc_coef (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ) :
    CoefLe (fun e eA => kwinErrPc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xb) - b) δ),
          ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) ((starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xb) - b) (-β) δ k))‖ * (xmRho (2 * (q2 + b2) * xb - (-(q1 + b1))) (q2 + b2) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ)) +
        ∑ i ∈ range b, ‖γ * bdLam τ b i‖)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xb) - b) δ),
          ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) ((starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xb) - b) (-β) δ k))‖ * (2 * (xmRho (2 * (q2 + b2) * xb - (-(q1 + b1))) (q2 + b2) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ))) +
        ∑ i ∈ range b, ‖γ * bdLam τ b i‖ * 2) := by
  have h := window_coef ‖γ‖ (norm_nonneg _) (mordellAllN (2 * τ) ((u0 + β * xb) - b) δ) b
    (fun k => ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) ((starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xb) - b) (-β) δ k))‖)
    (fun k => xmRho (2 * (q2 + b2) * xb - (-(q1 + b1))) (q2 + b2) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ)) (fun k => norm_nonneg _)
    (fun k e eA => xmomentReflErr 0 (-(q1 + b1)) (q2 + b2) (-c) K xa xb e eA j k R m)
    (fun k => xmomentReflErr_coef 0 (-(q1 + b1)) (q2 + b2) (-c) K xa xb j k R m)
    (fun i => ‖γ * bdLam τ b i‖)
    (fun i e eA => qampErr (γ * bdLam τ b i) (b0 + -(bdR0 τ (-β) (u0 + β * xb) xb b i)) (b1 + -(bdR1 τ (-β) (u0 + β * xb) xb b i)) (b2 + -(bdR2 τ β)) q0 q1 q2 c K xa xb e eA η j R m)
    (fun i => qampErr_coef _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)
    (K ^ j * K * ((xb - xa) * (‖γ‖ * δ)))
  exact CoefLe.congr (fun e eA => by unfold kwinErrPc; rfl) h

theorem kwinErrZ_coef (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ) :
    CoefLe (fun e eA => kwinErrZ τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
          ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖ *
            (xmRho ((q1 + b1) - 2 * (-(-η)) * xa) (-(-η)) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ)) +
        ∑ i ∈ range b, ‖γ * bdLam τ b i‖)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
          ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖ *
            (2 * (xmRho ((q1 + b1) - 2 * (-(-η)) * xa) (-(-η)) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ))) +
        ∑ i ∈ range b, ‖γ * bdLam τ b i‖ * 2) := by
  have h := window_coef ‖γ‖ (norm_nonneg _) (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ) b
    (fun k => ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖)
    (fun k => xmRho ((q1 + b1) - 2 * (-(-η)) * xa) (-(-η)) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ))
    (fun k => norm_nonneg _)
    (fun k e eA => xmomentShiftErr 0 (q1 + b1) (-(-η)) c K xa xb e eA j k R m)
    (fun k => xmomentShiftErr_coef 0 (q1 + b1) (-(-η)) c K xa xb j k R m)
    (fun i => ‖γ * bdLam τ b i‖)
    (fun i e eA => qampErr (γ * bdLam τ b i) (b0 + bdA0 τ β (u0 + β * xa) xa b i) (b1 + bdA1 τ β (u0 + β * xa) xa b i) (b2 + bdA2 τ β) q0 q1 q2 c K xa xb e eA η j R m)
    (fun i => qampErr_coef _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)
    (‖γ‖ * (K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|0 - -η| * (|xa| + |xb|) ^ 2))))) +
      K ^ j * K * ((xb - xa) * (‖γ‖ * δ)))
  exact CoefLe.congr (fun e eA => by unfold kwinErrZ; ring) h

theorem kwinErrZc_coef (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ) :
    CoefLe (fun e eA => kwinErrZc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
          ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖ *
            (xmRho ((q1 + b1) - 2 * (-(-η)) * xa) (-(-η)) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ)) +
        ∑ i ∈ range b, ‖γ * bdLam τ b i‖)
      (‖γ‖ * ∑ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
          ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖ *
            (2 * (xmRho ((q1 + b1) - 2 * (-(-η)) * xa) (-(-η)) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ))) +
        ∑ i ∈ range b, ‖γ * bdLam τ b i‖ * 2) := by
  have h := window_coef ‖γ‖ (norm_nonneg _) (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ) b
    (fun k => ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖)
    (fun k => xmRho ((q1 + b1) - 2 * (-(-η)) * xa) (-(-η)) (-1) (xb - xa) ^ k * ((k + 1).factorial : ℝ))
    (fun k => norm_nonneg _)
    (fun k e eA => xmomentShiftErr 0 (q1 + b1) (-(-η)) c K xa xb e eA j k R m)
    (fun k => xmomentShiftErr_coef 0 (q1 + b1) (-(-η)) c K xa xb j k R m)
    (fun i => ‖γ * bdLam τ b i‖)
    (fun i e eA => qampErr (γ * bdLam τ b i) (b0 + -(bdA0 τ β (u0 + β * xa) xa b i)) (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb e eA η j R m)
    (fun i => qampErr_coef _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)
    (‖γ‖ * (K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|0 - -η| * (|xa| + |xb|) ^ 2))))) +
      K ^ j * K * ((xb - xa) * (‖γ‖ * δ)))
  exact CoefLe.congr (fun e eA => by unfold kwinErrZc; ring) h

/-- Leaf sum: Mordell coefficients against the moment growth `ρ^k (k+1)!`. -/
theorem leaf_sum_le (n : ℕ) (c : ℕ → ℝ) (A X ρ : ℝ) (hA : 0 ≤ A) (hX : 0 ≤ X) (hρ : 0 ≤ ρ)
    (hc : ∀ k, c k ≤ A * (X ^ k / (k.factorial : ℝ))) (hc0 : ∀ k, 0 ≤ c k) :
    ∑ k ∈ range n, c k * (ρ ^ k * ((k + 1).factorial : ℝ)) ≤
      A * ((n : ℝ) * n * (max 1 (X * ρ)) ^ n) := by
  have hM : (0 : ℝ) ≤ max 1 (X * ρ) := le_trans zero_le_one (le_max_left _ _)
  have h1 : ∀ k ∈ range n, c k * (ρ ^ k * ((k + 1).factorial : ℝ)) ≤ A * ((n : ℝ) * (max 1 (X * ρ)) ^ n) := by
    intro k hk
    have hk' := Finset.mem_range.1 hk
    have hF : (0 : ℝ) < k.factorial := by exact_mod_cast Nat.factorial_pos k
    have hf : ((k + 1).factorial : ℝ) = (k + 1) * k.factorial := by
      rw [Nat.factorial_succ]; push_cast; ring
    have e : c k * (ρ ^ k * ((k + 1).factorial : ℝ)) ≤ A * (X ^ k / k.factorial) * (ρ ^ k * ((k + 1) * k.factorial)) := by
      rw [hf]
      exact mul_le_mul_of_nonneg_right (hc k) (by positivity)
    have e2 : A * (X ^ k / k.factorial) * (ρ ^ k * ((k + 1) * k.factorial)) = A * ((k + 1) * (X * ρ) ^ k) := by
      field_simp
      rw [mul_pow]; ring
    have hk1 : ((k : ℝ) + 1) ≤ n := by exact_mod_cast hk'
    have hp : (X * ρ) ^ k ≤ (max 1 (X * ρ)) ^ n := by
      calc (X * ρ) ^ k ≤ (max 1 (X * ρ)) ^ k := pow_le_pow_left₀ (by positivity) (le_max_right _ _) k
        _ ≤ (max 1 (X * ρ)) ^ n := pow_le_pow_right₀ (le_max_left _ _) hk'.le
    calc _ ≤ A * ((k + 1) * (X * ρ) ^ k) := e.trans e2.le
      _ ≤ A * ((n : ℝ) * (max 1 (X * ρ)) ^ n) := by
          apply mul_le_mul_of_nonneg_left _ hA
          exact mul_le_mul hk1 hp (by positivity) (Nat.cast_nonneg _)
  refine (Finset.sum_le_sum h1).trans ?_
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  nlinarith [mul_nonneg hA (mul_nonneg (Nat.cast_nonneg (α := ℝ) n) (pow_nonneg hM n))]

theorem mordell_leaf_le (τ u0 β δ ρ a : ℝ) (hτ : 0 < τ) (hu : |u0| ≤ 1 / 2) (hρ : 0 ≤ ρ) (cj : Bool) :
    ∑ k ∈ range (mordellAllN (2 * τ) u0 δ),
      ‖unitPhase a * (if cj then (starRingEnd ℂ) (mordellKCoeff τ u0 β δ k) else mordellKCoeff τ u0 β δ k)‖ *
        (ρ ^ k * ((k + 1).factorial : ℝ)) ≤
      mordellCoeffAmp (2 * τ) δ * ((mordellAllN (2 * τ) u0 δ : ℝ) * mordellAllN (2 * τ) u0 δ *
        (max 1 (2 * Real.pi * |β| * mordellYmax (2 * τ) δ * ρ)) ^ mordellAllN (2 * τ) u0 δ) := by
  have hA : 0 ≤ mordellCoeffAmp (2 * τ) δ := by
    have h1 := centralY_nonneg δ
    have h2 : 0 ≤ edgeYp δ := centralY_nonneg _
    have h3 := edgeY_nonneg (2 * τ) δ
    unfold mordellCoeffAmp; linarith
  have hY : 0 ≤ mordellYmax (2 * τ) δ := by
    unfold mordellYmax; exact le_trans (centralY_nonneg δ) (le_max_left _ _)
  have hn : ∀ k, ‖unitPhase a * (if cj then (starRingEnd ℂ) (mordellKCoeff τ u0 β δ k) else mordellKCoeff τ u0 β δ k)‖ =
      ‖mordellAllCoeff (2 * τ) u0 β δ k‖ := by
    intro k
    rw [norm_mul, unitPhase_norm, one_mul, ← norm_mordellKCoeff_eq]
    split_ifs
    · exact RCLike.norm_conj _
    · rfl
  simp only [hn]
  exact leaf_sum_le _ (fun k => ‖mordellAllCoeff (2 * τ) u0 β δ k‖) _ _ ρ hA (by positivity) hρ
    (fun k => norm_mordellAllCoeff_le _ _ _ _ k (by linarith) hu) (fun k => norm_nonneg _)

theorem kwinErrAll_coef (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (Ab Bb : ℝ)
    (hD : q2 + b2 < 0 → CoefLe (fun e eA => kwinErrD τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b) Ab Bb)
    (hP : ¬ q2 + b2 < 0 → 0 < q2 + b2 →
      CoefLe (fun e eA => kwinErrP τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b) Ab Bb)
    (hZ : ¬ q2 + b2 < 0 → ¬ 0 < q2 + b2 →
      CoefLe (fun e eA => kwinErrZ τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) Ab Bb) :
    CoefLe (fun e eA => kwinErrAll τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) Ab Bb := by
  unfold kwinErrAll
  split_ifs with h1 h2
  · exact hD h1
  · exact hP h1 h2
  · exact hZ h1 h2

theorem kwinErrAllc_coef (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (Ab Bb : ℝ)
    (hD : q2 + b2 < 0 → CoefLe (fun e eA => kwinErrDc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b) Ab Bb)
    (hP : ¬ q2 + b2 < 0 → 0 < q2 + b2 →
      CoefLe (fun e eA => kwinErrPc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b) Ab Bb)
    (hZ : ¬ q2 + b2 < 0 → ¬ 0 < q2 + b2 →
      CoefLe (fun e eA => kwinErrZc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) Ab Bb) :
    CoefLe (fun e eA => kwinErrAllc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) Ab Bb := by
  unfold kwinErrAllc
  split_ifs with h1 h2
  · exact hD h1
  · exact hP h1 h2
  · exact hZ h1 h2

theorem lvErrP_coef (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ)
    (n0 : ℤ) (N : ℕ) (Ab Bb : ℝ)
    (hW : ∀ i ∈ range (20 * N), CoefLe (fun e eA =>
      if cj then kwinErrAllc τ γ b0 b1 b2 (intU (n0 + ((i / 20 : ℕ) : ℤ)) u)
        (intB (n0 + ((i / 20 : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub u β xa xb n0 i)
        (rSub u β xa xb n0 (i + 1)) e eA δ η (lvB τ u β xa xb δ n0 i) j R m
        (n0 + ((i / 20 : ℕ) : ℤ)).natAbs
      else kwinErrAll τ γ b0 b1 b2 (intU (n0 + ((i / 20 : ℕ) : ℤ)) u)
        (intB (n0 + ((i / 20 : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub u β xa xb n0 i)
        (rSub u β xa xb n0 (i + 1)) e eA δ η (lvB τ u β xa xb δ n0 i) j R m
        (n0 + ((i / 20 : ℕ) : ℤ)).natAbs) Ab Bb) :
    CoefLe (fun e eA => lvErrP cj τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb e eA δ η j R m n0 N)
      ((20 * N : ℕ) * Ab) ((20 * N : ℕ) * Bb) := by
  have h := CoefLe.sum (range (20 * N)) hW
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at h
  exact h

theorem ktErr_coef (τ : ℝ) (t : KTd) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ) (Ab Bb : ℝ)
    (h1 : 0 < t.β → CoefLe (fun e eA => lvErrP t.cj τ t.γ t.b0 t.b1 t.b2 t.u0 t.β q0 q1 q2 c K xa xb e eA δ η
      j R m (nOf t.u0 t.β xa) (NOf t.u0 t.β xa xb)) Ab Bb)
    (h2 : ¬ 0 < t.β → t.β < 0 → CoefLe (fun e eA => lvErrP t.cj τ t.γ t.b0 t.b1 t.b2 (-t.u0) (-t.β) q0 q1 q2 c K
      xa xb e eA δ η j R m (nOf (-t.u0) (-t.β) xa) (NOf (-t.u0) (-t.β) xa xb)) Ab Bb)
    (h3 : ¬ 0 < t.β → ¬ t.β < 0 → CoefLe (fun e eA => zeroErr t.cj τ t.γ t.b0 t.b1 t.b2 t.u0 q0 q1 q2 c K xa xb
      e eA δ η j R m) Ab Bb) :
    CoefLe (fun e eA => ktErr τ t q0 q1 q2 c K xa xb e eA δ η j R m) Ab Bb := by
  unfold ktErr
  split_ifs with a b
  · exact h1 a
  · exact h2 a b
  · exact h3 a b

theorem schedRemErr_coef (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ) (Ab Bb : ℝ)
    (h : ∀ l ∈ range L,
      CoefLe (fun e eA => ktErr |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| (lvTerm1 s0 n0 l)
        q0 q1 q2 c K xa xb e eA δ η j R m) Ab Bb ∧
      CoefLe (fun e eA => ktErr |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| (lvTerm2 s0 l)
        q0 q1 q2 c K xa xb e eA δ η j R m) Ab Bb) :
    CoefLe (fun e eA => schedRemErr s0 n0 L q0 q1 q2 c K xa xb e eA δ η j R m) (L * (Ab + Ab)) (L * (Bb + Bb)) := by
  have := CoefLe.sum (range L) (fun l hl => (h l hl).1.add (h l hl).2)
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at this
  exact this

end ThreeTen
end DirichletDivisor
