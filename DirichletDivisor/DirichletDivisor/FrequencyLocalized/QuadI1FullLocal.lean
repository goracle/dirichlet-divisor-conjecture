module

public import DirichletDivisor.FrequencyLocalized.QuadI1RecentreBdy
public import DirichletDivisor.FrequencyLocalized.QuadI1ExpansionLocal

@[expose] public section

set_option linter.style.whitespace false

/-!
# The window-local `I₁` reduction

`quad_I1_full_local` is `quad_I1_full` on a window of the paper's `I₁` region: the `x`-expansion uses
the local lower bound `δ + 2|β|w ≤ |α₁ - θy|`, and each boundary term is expanded around the window
centre `t₀`, so the output is a combination of recentred (5.27) integrals (`quadI1ApproxC`).  The
coefficient masses are returned alongside.

There is no constraint relating `|y|` to `|α₁|`: the window only has to be short compared with its
own distance to the pole, which an `I₁` window of length `≲ D` always is.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quad_I1_full_local (c η4 η3 η0 α1 θ β w t0 Y Y0 δ a b : ℝ) (j R m : ℕ)
    (hθ : |θ| = 1) (hab : a ≤ b) (hw : 0 ≤ w) (hδ : 0 < δ)
    (hloc : ∀ y ∈ Set.Icc a b, δ + 2 * |β| * w ≤ |α1 - θ * y|)
    (hαcw : α1 - 2 * β * w - θ * t0 ≠ 0) (hα1w : 1 ≤ |α1 - 2 * β * w - θ * t0|)
    (hαc0 : α1 - 2 * β * 0 - θ * t0 ≠ 0) (hα10 : 1 ≤ |α1 - 2 * β * 0 - θ * t0|)
    (hy : ∀ y ∈ Set.Icc a b, |y - t0| ≤ Y) (hY0 : 0 ≤ Y)
    (hYw : Y ≤ |α1 - 2 * β * w - θ * t0| / 2) (hY0' : Y ≤ |α1 - 2 * β * 0 - θ * t0| / 2)
    (hyabs : ∀ y ∈ Set.Icc a b, |y| ≤ Y0) (hY00 : 0 ≤ Y0)
    (hi1 : IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) MeasureTheory.volume a b)
    (hi2 : IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r w *
              quadPhase (α1 - θ * y) β (w : ℂ) -
            quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r 0 *
              quadPhase (α1 - θ * y) β ((0 : ℝ) : ℂ)))
      MeasureTheory.volume a b)
    (hiw : ∀ r ∈ Finset.range R, IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y)
      MeasureTheory.volume a b)
    (hi0 : ∀ r ∈ Finset.range R, IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y)
      MeasureTheory.volume a b) :
    ∃ (mw m0 : ℕ → ℕ) (cw c0 : ℕ → ℕ → ℂ),
      (∀ r, (∑ u ∈ Finset.range (mw r), ‖cw r u‖) ≤
        ((((2 * r + 1) * m : ℕ) : ℝ) + 1) *
          (((((2 * r + 1) * m : ℕ) : ℝ) + 1) ^ (2 * r + 1) *
            (1 / |α1 - 2 * β * w - θ * t0|) ^ (2 * r + 1))) ∧
      (∀ r, (∑ u ∈ Finset.range (m0 r), ‖c0 r u‖) ≤
        ((((2 * r + 1) * m : ℕ) : ℝ) + 1) *
          (((((2 * r + 1) * m : ℕ) : ℝ) + 1) ^ (2 * r + 1) *
            (1 / |α1 - 2 * β * 0 - θ * t0|) ^ (2 * r + 1))) ∧
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
          ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
            (quadI1ApproxC c η4 η3 η0 α1 θ β w t0 a b j r (mw r) (cw r) -
              quadI1ApproxC c η4 η3 η0 α1 θ β 0 t0 a b j r (m0 r) (c0 r))‖ ≤
        Y0 ^ j * (‖quadIbpC β R‖ / δ ^ (2 * R) * w) * (b - a) +
          ∑ r ∈ Finset.range R,
            ((‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
                (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
                  (4 / |α1 - 2 * β * w - θ * t0|) ^ (2 * r + 1 - 1) *
                  (2 * (Y / |α1 - 2 * β * w - θ * t0|) ^ m /
                    |α1 - 2 * β * w - θ * t0|)))) +
              (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
                (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
                  (4 / |α1 - 2 * β * 0 - θ * t0|) ^ (2 * r + 1 - 1) *
                  (2 * (Y / |α1 - 2 * β * 0 - θ * t0|) ^ m /
                    |α1 - 2 * β * 0 - θ * t0|))))) * (b - a) := by
  have hW : ∀ r : ℕ, ∃ (m' : ℕ) (coef' : ℕ → ℂ), m' ≤ (2 * r + 1) * m + 1 ∧
      (∑ u ∈ Finset.range m', ‖coef' u‖) ≤
        ((((2 * r + 1) * m : ℕ) : ℝ) + 1) *
          (((((2 * r + 1) * m : ℕ) : ℝ) + 1) ^ (2 * r + 1) *
            (1 / |α1 - 2 * β * w - θ * t0|) ^ (2 * r + 1)) ∧
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y) -
          quadI1ApproxC c η4 η3 η0 α1 θ β w t0 a b j r m' coef'‖ ≤
        (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
          (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
            (4 / |α1 - 2 * β * w - θ * t0|) ^ (2 * r + 1 - 1) *
            (2 * (Y / |α1 - 2 * β * w - θ * t0|) ^ m /
              |α1 - 2 * β * w - θ * t0|)))) * (b - a) :=
    fun r => quad_bdy_y_eval_mass_centre c η4 η3 η0 α1 θ β w t0 a b Y Y0 hab hθ hαcw hα1w
      hy hY0 hYw hyabs hY00 r m j
  have hZ : ∀ r : ℕ, ∃ (m' : ℕ) (coef' : ℕ → ℂ), m' ≤ (2 * r + 1) * m + 1 ∧
      (∑ u ∈ Finset.range m', ‖coef' u‖) ≤
        ((((2 * r + 1) * m : ℕ) : ℝ) + 1) *
          (((((2 * r + 1) * m : ℕ) : ℝ) + 1) ^ (2 * r + 1) *
            (1 / |α1 - 2 * β * 0 - θ * t0|) ^ (2 * r + 1)) ∧
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) -
          quadI1ApproxC c η4 η3 η0 α1 θ β 0 t0 a b j r m' coef'‖ ≤
        (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
          (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
            (4 / |α1 - 2 * β * 0 - θ * t0|) ^ (2 * r + 1 - 1) *
            (2 * (Y / |α1 - 2 * β * 0 - θ * t0|) ^ m /
              |α1 - 2 * β * 0 - θ * t0|)))) * (b - a) :=
    fun r => quad_bdy_y_eval_mass_centre c η4 η3 η0 α1 θ β 0 t0 a b Y Y0 hab hθ hαc0 hα10
      hy hY0 hY0' hyabs hY00 r m j
  choose mw cw hcw hmw hW using hW
  choose m0 c0 hc0 hm0 hZ using hZ
  refine ⟨mw, m0, cw, c0, hmw, hm0, ?_⟩
  have hwt : ∀ y ∈ Set.Icc a b, ‖(y : ℂ) ^ j * airyPhase c η4 η3 η0 y‖ ≤ Y0 ^ j := by
    intro y hyI
    rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs, airyPhase_norm, mul_one]
    exact pow_le_pow_left₀ (abs_nonneg y) (hyabs y hyI) j
  have h1 := quad_I1_expansion_local α1 θ β w δ (Y0 ^ j) a b
    (fun y => (y : ℂ) ^ j * airyPhase c η4 η3 η0 y) hab hw hδ hloc R hwt hi1 hi2
  rw [quad_S_integral_split α1 θ β w a b _ R hiw hi0] at h1
  set Sx : ℂ := ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
      ((∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y) -
        ∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) with hSx
  have h2 : ‖Sx - ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
      (quadI1ApproxC c η4 η3 η0 α1 θ β w t0 a b j r (mw r) (cw r) -
        quadI1ApproxC c η4 η3 η0 α1 θ β 0 t0 a b j r (m0 r) (c0 r))‖ ≤
      ∑ r ∈ Finset.range R,
        ((‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
            (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
              (4 / |α1 - 2 * β * w - θ * t0|) ^ (2 * r + 1 - 1) *
              (2 * (Y / |α1 - 2 * β * w - θ * t0|) ^ m /
                |α1 - 2 * β * w - θ * t0|)))) +
          (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
            (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
              (4 / |α1 - 2 * β * 0 - θ * t0|) ^ (2 * r + 1 - 1) *
              (2 * (Y / |α1 - 2 * β * 0 - θ * t0|) ^ m /
                |α1 - 2 * β * 0 - θ * t0|))))) * (b - a) := by
    rw [hSx, ← Finset.sum_sub_distrib]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum ?_)
    intro r _
    have e : (-1 : ℂ) ^ r * ((∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          quadBdy α1 θ β w r y) -
        ∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) -
        (-1 : ℂ) ^ r * (quadI1ApproxC c η4 η3 η0 α1 θ β w t0 a b j r (mw r) (cw r) -
          quadI1ApproxC c η4 η3 η0 α1 θ β 0 t0 a b j r (m0 r) (c0 r)) =
        (-1 : ℂ) ^ r *
          (((∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y) -
              quadI1ApproxC c η4 η3 η0 α1 θ β w t0 a b j r (mw r) (cw r)) -
            ((∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) -
              quadI1ApproxC c η4 η3 η0 α1 θ β 0 t0 a b j r (m0 r) (c0 r))) := by ring
    rw [e, norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul]
    calc _ ≤ _ := norm_sub_le _ _
      _ ≤ _ := add_le_add (hW r) (hZ r)
      _ = _ := by ring
  have h3 : ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
          ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
            (quadI1ApproxC c η4 η3 η0 α1 θ β w t0 a b j r (mw r) (cw r) -
              quadI1ApproxC c η4 η3 η0 α1 θ β 0 t0 a b j r (m0 r) (c0 r))‖ ≤
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) - Sx‖ +
        ‖Sx - ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadI1ApproxC c η4 η3 η0 α1 θ β w t0 a b j r (mw r) (cw r) -
            quadI1ApproxC c η4 η3 η0 α1 θ β 0 t0 a b j r (m0 r) (c0 r))‖ := by
    refine le_trans (le_of_eq ?_) (norm_add_le _ _)
    congr 1
    ring
  linarith

end ThreeTen
end DirichletDivisor
