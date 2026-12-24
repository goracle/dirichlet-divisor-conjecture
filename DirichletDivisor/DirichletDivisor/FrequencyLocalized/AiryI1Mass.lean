module

public import DirichletDivisor.FrequencyLocalized.AiryI2Mass

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `I₁` weight mass

The `I₁` reduction (`quad_I1_eps`) is `∑_{r<R} (-1)^r (quadI1Approx at w − quadI1Approx at 0)`, and
each `quadI1Approx` carries the prefactor `quadIbpC β r / (2πi)` and the Taylor weights `coef'`.

`QuadIbp` already supplies the prefactor growth (`quadIbpC_norm_succ`, `quadIbpC_norm_le`:
`‖quadIbpC β R‖ ≤ (2R|β|/π)^R`, and `quadIbpC_div_le`), so only the assembly is needed here:
`quadI1Sum_approx` evaluates the whole `I₁` combination, given a bound `Cmass` on each
`∑_u ‖coef' u‖`.

The `coef'` families come from the existential in `quad_bdy_y_eval`, which does not currently
expose a bound on `∑_u ‖coef' u‖`; `Cmass` is therefore a hypothesis here.  Supplying it needs a
strengthened `quad_bdy_y_eval` (open item).
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem approx_sub (X Y : ℂ) (dX dY : ℝ) (hX : ∃ v : ℂ, ‖X - v‖ ≤ dX)
    (hY : ∃ v : ℂ, ‖Y - v‖ ≤ dY) : ∃ v : ℂ, ‖(X - Y) - v‖ ≤ dX + dY := by
  obtain ⟨vX, hvX⟩ := hX
  obtain ⟨vY, hvY⟩ := hY
  refine ⟨vX - vY, ?_⟩
  have e : X - Y - (vX - vY) = (X - vX) - (Y - vY) := by ring
  rw [e]
  exact (norm_sub_le _ _).trans (add_le_add hvX hvY)

theorem approx_mono (X : ℂ) (d d' : ℝ) (hdd : d ≤ d') (h : ∃ v : ℂ, ‖X - v‖ ≤ d) :
    ∃ v : ℂ, ‖X - v‖ ≤ d' := by
  obtain ⟨v, hv⟩ := h
  exact ⟨v, hv.trans hdd⟩

/-- The whole `I₁` combination, evaluated. -/
theorem quadI1Sum_approx (c η4 η3 η0 α1 θ β w a b : ℝ) (j R : ℕ)
    (mw m0 : ℕ → ℕ) (cw c0 : ℕ → ℕ → ℂ) (Cmass ε : ℝ) (hε : 0 ≤ ε) (hC : 0 ≤ Cmass)
    (hcw : ∀ r, ∑ u ∈ Finset.range (mw r), ‖cw r u‖ ≤ Cmass)
    (hc0 : ∀ r, ∑ u ∈ Finset.range (m0 r), ‖c0 r u‖ ≤ Cmass)
    (hAw : ∀ u : ℕ, AiryApprox c η4 (η3 + (-(θ * w))) (η0 + (α1 * w - β * w ^ 2)) (u + j) a b ε)
    (hA0 : ∀ u : ℕ, AiryApprox c η4 (η3 + (-(θ * 0))) (η0 + (α1 * 0 - β * 0 ^ 2)) (u + j) a b ε) :
    ∃ v : ℂ, ‖(∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) -
            quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r))) - v‖ ≤
      ∑ r ∈ Finset.range R,
        2 * (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ * (Cmass * ε)) := by
  have hterm : ∀ r ∈ Finset.range R, ∃ v : ℂ,
      ‖(quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) -
          quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r)) - v‖ ≤
        2 * (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ * (Cmass * ε)) := by
    intro r _
    have hW := quadI1Approx_approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) ε hε
      (fun u _ => hAw u)
    have hZ := quadI1Approx_approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r) ε hε
      (fun u _ => hA0 u)
    have hWm : ∃ v : ℂ, ‖quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) - v‖ ≤
        ‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ * (Cmass * ε) := by
      refine approx_mono _ _ _ ?_ hW
      refine mul_le_mul_of_nonneg_left ?_ (norm_nonneg _)
      exact mul_le_mul_of_nonneg_right (hcw r) hε
    have hZm : ∃ v : ℂ, ‖quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r) - v‖ ≤
        ‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ * (Cmass * ε) := by
      refine approx_mono _ _ _ ?_ hZ
      refine mul_le_mul_of_nonneg_left ?_ (norm_nonneg _)
      exact mul_le_mul_of_nonneg_right (hc0 r) hε
    have h := approx_sub _ _ _ _ hWm hZm
    refine approx_mono _ _ _ (le_of_eq ?_) h
    ring
  obtain ⟨v, hv⟩ := approx_weighted_sum (Finset.range R)
    (fun r => quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) -
      quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r))
    (fun r => (-1 : ℂ) ^ r)
    (fun r => 2 * (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ * (Cmass * ε))) hterm
  refine ⟨v, hv.trans (le_of_eq ?_)⟩
  refine Finset.sum_congr rfl (fun r _ => ?_)
  rw [norm_pow, norm_neg, norm_one, one_pow, one_mul]

end ThreeTen
end DirichletDivisor
