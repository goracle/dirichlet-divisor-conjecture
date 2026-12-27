module

public import DirichletDivisor.FrequencyLocalized.QuadMomCoeffSize
public import DirichletDivisor.FrequencyLocalized.QuadErrAff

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

end ThreeTen
end DirichletDivisor
