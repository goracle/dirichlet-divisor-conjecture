module

public import DirichletDivisor.FrequencyLocalized.AiryI2Mass

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `I₁` weight mass

The `I₁` reduction (`quad_I1_eps`) is `∑_{r<R} (-1)^r (quadI1Approx at w − quadI1Approx at 0)`, and
each `quadI1Approx` carries the prefactor `quadIbpC β r / (2πi)` and the Taylor weights `coef'`.

* `quadIbpC_norm`: `‖quadIbpC β r‖ = (|β|/π)^r ∏_{t<r} (2t+1)` — exact.
* `quadIbpC_norm_le`: `≤ (2r|β|/π)^r`.
* `quadI1Sum_approx`: the whole `I₁` combination, given a bound `Cmass` on each `∑_u ‖coef' u‖`.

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

theorem quadIbpC_norm (β : ℝ) (r : ℕ) :
    ‖quadIbpC β r‖ = (|β| / Real.pi) ^ r * ∏ t ∈ Finset.range r, ((2 * t + 1 : ℕ) : ℝ) := by
  induction r with
  | zero => simp [quadIbpC]
  | succ k ih =>
    have hπ := Real.pi_pos
    have hnum : ‖((2 * (k : ℂ) + 1) * (2 * (β : ℂ)))‖ = ((2 * k + 1 : ℕ) : ℝ) * (2 * |β|) := by
      have h1 : (2 * (k : ℂ) + 1) = (((2 * k + 1 : ℕ) : ℝ) : ℂ) := by push_cast; ring
      rw [h1, norm_mul, Complex.norm_real, Real.norm_eq_abs,
        abs_of_nonneg (by positivity : (0 : ℝ) ≤ ((2 * k + 1 : ℕ) : ℝ))]
      congr 1
      have h2 : (2 * (β : ℂ)) = ((2 * β : ℝ) : ℂ) := by push_cast; ring
      rw [h2, Complex.norm_real, Real.norm_eq_abs, abs_mul,
        abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
    have hden : ‖(2 * (Real.pi : ℂ) * Complex.I)‖ = 2 * Real.pi := by
      have h : 2 * (Real.pi : ℂ) * Complex.I = ((2 * Real.pi : ℝ) : ℂ) * Complex.I := by
        push_cast; ring
      rw [h, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs,
        abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2 * Real.pi)]
    rw [quadIbpC, norm_div, norm_mul, ih, hnum, hden, Finset.prod_range_succ]
    field_simp
    ring
  
theorem quadIbpC_norm_le (β : ℝ) (r : ℕ) :
    ‖quadIbpC β r‖ ≤ (2 * (r : ℝ) * |β| / Real.pi) ^ r := by
  have hπ := Real.pi_pos
  have hprod : ∏ t ∈ Finset.range r, ((2 * t + 1 : ℕ) : ℝ) ≤ (2 * (r : ℝ)) ^ r := by
    calc ∏ t ∈ Finset.range r, ((2 * t + 1 : ℕ) : ℝ)
        ≤ ∏ _t ∈ Finset.range r, (2 * (r : ℝ)) := by
          refine Finset.prod_le_prod (fun t _ => by positivity) (fun t ht => ?_)
          have htr : (t : ℝ) < (r : ℝ) := by exact_mod_cast Finset.mem_range.mp ht
          push_cast
          linarith
      _ = (2 * (r : ℝ)) ^ r := by rw [Finset.prod_const, Finset.card_range]
  rw [quadIbpC_norm]
  have hb : (2 * (r : ℝ) * |β| / Real.pi) ^ r = (|β| / Real.pi) ^ r * (2 * (r : ℝ)) ^ r := by
    rw [← mul_pow]
    congr 1
    field_simp
    ring
  rw [hb]
  exact mul_le_mul_of_nonneg_left hprod (by positivity)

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
