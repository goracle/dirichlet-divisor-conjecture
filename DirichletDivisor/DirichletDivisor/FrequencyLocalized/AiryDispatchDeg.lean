module

public import DirichletDivisor.FrequencyLocalized.AiryDegenerate
public import DirichletDivisor.FrequencyLocalized.AiryConvexSaddle

@[expose] public section

set_option linter.style.whitespace false

/-!
# Dispatcher with the degenerate branch discharged, and the `c < 0` side

`airy_dispatch_pos_deg` is `airy_dispatch_pos` with `hdeg` replaced by the piece evaluator
(`airyApprox_degenerate`), given the window `[A, B] ⊂ [0, Δ]` and that below-threshold roots lie in
`[-Δ, Δ]`.  `airyApprox_of_neg` transfers the approximation property across the complex
conjugation `(c, η4, η3, η0) ↦ (-c, -η4, -η3, -η0)`, which handles `c < 0`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem airyApprox_of_neg (c η4 η3 η0 : ℝ) (j : ℕ) (A B ε : ℝ)
    (h : AiryApprox (-c) (-η4) (-η3) (-η0) j A B ε) : AiryApprox c η4 η3 η0 j A B ε := by
  obtain ⟨v, hv⟩ := h
  refine ⟨starRingEnd ℂ v, ?_⟩
  have h1 := airy_integral_neg_conj (-c) (-η4) (-η3) (-η0) A B j
  simp only [neg_neg] at h1
  rw [h1, ← map_sub, Complex.norm_conj]
  exact hv

theorem airy_dispatch_pos_deg (c η4 η3 η0 : ℝ) (j : ℕ) (A B ε δ Δ : ℝ) (hc : 0 < c)
    (hε : 0 < ε) (hA : 0 ≤ A) (hAB : A ≤ B) (hBΔ : B ≤ Δ)
    (hroot : ∀ r1 r2 : ℝ, r1 ≤ r2 → η4 = -(3 * c * (r1 + r2) / 2) → η3 = 3 * c * (r1 * r2) →
      3 * c * (r2 - r1) / 2 < airySaddleThreshold δ → |r1| ≤ Δ ∧ |r2| ≤ Δ)
    (hno : η4 ^ 2 < 3 * c * η3 → AiryApprox c η4 η3 η0 j A B ε)
    (hsad : ∀ r1 r2 : ℝ, r1 < r2 → η4 = -(3 * c * (r1 + r2) / 2) → η3 = 3 * c * (r1 * r2) →
      airySaddleThreshold δ ≤ 3 * c * (r2 - r1) / 2 → AiryApprox c η4 η3 η0 j A B ε)
    (hthr : 0 < airySaddleThreshold δ) :
    AiryApprox c η4 η3 η0 j A B ε :=
  airy_dispatch_pos c η4 η3 η0 j A B ε δ hc hno
    (fun r1 r2 h12 h4 h3 hs =>
      airyApprox_degenerate c η4 η3 η0 r1 r2 Δ A B ε j hc h4 hε hA hAB hBΔ
        (hroot r1 r2 h12 h4 h3 hs).1 (hroot r1 r2 h12 h4 h3 hs).2)
    hsad hthr

/-- The `c < 0` side: apply the positive dispatcher to the conjugate phase. -/
theorem airy_dispatch_neg_deg (c η4 η3 η0 : ℝ) (j : ℕ) (A B ε δ Δ : ℝ) (hc : c < 0)
    (hε : 0 < ε) (hA : 0 ≤ A) (hAB : A ≤ B) (hBΔ : B ≤ Δ)
    (hroot : ∀ r1 r2 : ℝ, r1 ≤ r2 → -η4 = -(3 * (-c) * (r1 + r2) / 2) →
      -η3 = 3 * (-c) * (r1 * r2) → 3 * (-c) * (r2 - r1) / 2 < airySaddleThreshold δ →
      |r1| ≤ Δ ∧ |r2| ≤ Δ)
    (hno : (-η4) ^ 2 < 3 * (-c) * (-η3) → AiryApprox (-c) (-η4) (-η3) (-η0) j A B ε)
    (hsad : ∀ r1 r2 : ℝ, r1 < r2 → -η4 = -(3 * (-c) * (r1 + r2) / 2) →
      -η3 = 3 * (-c) * (r1 * r2) → airySaddleThreshold δ ≤ 3 * (-c) * (r2 - r1) / 2 →
      AiryApprox (-c) (-η4) (-η3) (-η0) j A B ε)
    (hthr : 0 < airySaddleThreshold δ) :
    AiryApprox c η4 η3 η0 j A B ε :=
  airyApprox_of_neg c η4 η3 η0 j A B ε
    (airy_dispatch_pos_deg (-c) (-η4) (-η3) (-η0) j A B ε δ Δ (by linarith) hε hA hAB hBΔ
      hroot hno hsad hthr)

end ThreeTen
end DirichletDivisor
