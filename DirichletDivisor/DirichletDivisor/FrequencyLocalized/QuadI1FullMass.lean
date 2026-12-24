module

public import DirichletDivisor.FrequencyLocalized.QuadI1MassChain

@[expose] public section

set_option linter.style.whitespace false

/-!
# The full `I₁` reduction with coefficient masses

`quad_I1_full_mass` is `quad_I1_full` with the per-`r` coefficient masses returned alongside the
error bound, so that `quadI1Sum_approx` can be applied to the weights it produces.  The two extra
hypotheses `1 ≤ |α₁ - 2βw|` and `1 ≤ |α₁|` follow from `δ + Y + 2|β|w ≤ |α₁|` in the paper's range.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quad_I1_full_mass (c η4 η3 η0 α1 θ β w Y δ a b : ℝ) (j R m : ℕ) (hθ : |θ| = 1)
    (hα1w : 1 ≤ |α1 - 2 * β * w|) (hα10 : 1 ≤ |α1 - 2 * β * 0|)
    (hab : a ≤ b) (ha : 0 ≤ a) (hbY : b ≤ Y) (hw : 0 ≤ w) (hδ : 0 < δ)
    (hα : δ + Y + 2 * |β| * w ≤ |α1|)
    (hαw : α1 - 2 * β * w ≠ 0) (hYw : Y ≤ |α1 - 2 * β * w| / 2)
    (hα0 : α1 - 2 * β * 0 ≠ 0) (hY0' : Y ≤ |α1 - 2 * β * 0| / 2)
    (hyb : ∀ y ∈ Set.Icc a b, |y| ≤ Y) (hY0 : 0 ≤ Y)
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
            (1 / |α1 - 2 * β * w|) ^ (2 * r + 1))) ∧
      (∀ r, (∑ u ∈ Finset.range (m0 r), ‖c0 r u‖) ≤
        ((((2 * r + 1) * m : ℕ) : ℝ) + 1) *
          (((((2 * r + 1) * m : ℕ) : ℝ) + 1) ^ (2 * r + 1) *
            (1 / |α1 - 2 * β * 0|) ^ (2 * r + 1))) ∧
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
          ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
            (quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) -
              quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r))‖ ≤
        Y ^ j * (‖quadIbpC β R‖ / δ ^ (2 * R) * w) * (b - a) +
          ∑ r ∈ Finset.range R,
            (quadI1TermErr β α1 Y w j m r + quadI1TermErr β α1 Y 0 j m r) * (b - a) := by
  have hW : ∀ r : ℕ, ∃ (m' : ℕ) (coef' : ℕ → ℂ), m' ≤ (2 * r + 1) * m + 1 ∧
      (∑ u ∈ Finset.range m', ‖coef' u‖) ≤
        ((((2 * r + 1) * m : ℕ) : ℝ) + 1) *
          (((((2 * r + 1) * m : ℕ) : ℝ) + 1) ^ (2 * r + 1) *
            (1 / |α1 - 2 * β * w|) ^ (2 * r + 1)) ∧
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y) -
        quadI1Approx c η4 η3 η0 α1 θ β w a b j r m' coef'‖ ≤ quadI1TermErr β α1 Y w j m r * (b - a) :=
    fun r => quad_bdy_y_eval_mass c η4 η3 η0 α1 θ β w a b Y hab hαw hα1w hθ hyb hY0 hYw r m j
  have hZ : ∀ r : ℕ, ∃ (m' : ℕ) (coef' : ℕ → ℂ), m' ≤ (2 * r + 1) * m + 1 ∧
      (∑ u ∈ Finset.range m', ‖coef' u‖) ≤
        ((((2 * r + 1) * m : ℕ) : ℝ) + 1) *
          (((((2 * r + 1) * m : ℕ) : ℝ) + 1) ^ (2 * r + 1) *
            (1 / |α1 - 2 * β * 0|) ^ (2 * r + 1)) ∧
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) -
        quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r m' coef'‖ ≤ quadI1TermErr β α1 Y 0 j m r * (b - a) :=
    fun r => quad_bdy_y_eval_mass c η4 η3 η0 α1 θ β 0 a b Y hab hα0 hα10 hθ hyb hY0 hY0' r m j
  choose mw cw hcw hmw hW using hW
  choose m0 c0 hc0 hm0 hZ using hZ
  refine ⟨mw, m0, cw, c0, hmw, hm0, ?_⟩
  have hwt : ∀ y ∈ Set.Icc a b, ‖(y : ℂ) ^ j * airyPhase c η4 η3 η0 y‖ ≤ Y ^ j := by
    intro y hyI
    rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs, airyPhase_norm, mul_one]
    exact pow_le_pow_left₀ (abs_nonneg y) (hyb y hyI) j
  have h1 := quad_I1_expansion α1 θ β w Y δ (Y ^ j) a b
    (fun y => (y : ℂ) ^ j * airyPhase c η4 η3 η0 y) (le_of_eq hθ) hab ha hbY hw hδ hα R hwt hi1 hi2
  rw [quad_S_integral_split α1 θ β w a b _ R hiw hi0] at h1
  set Sx : ℂ := ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
      ((∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y) -
        ∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) with hSx
  have h2 : ‖Sx - ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
      (quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) -
        quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r))‖ ≤
      ∑ r ∈ Finset.range R,
        (quadI1TermErr β α1 Y w j m r + quadI1TermErr β α1 Y 0 j m r) * (b - a) := by
    rw [hSx, ← Finset.sum_sub_distrib]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum ?_)
    intro r _
    have e : (-1 : ℂ) ^ r * ((∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          quadBdy α1 θ β w r y) -
        ∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) -
        (-1 : ℂ) ^ r * (quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) -
          quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r)) =
        (-1 : ℂ) ^ r *
          (((∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y) -
              quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r)) -
            ((∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) -
              quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r))) := by ring
    rw [e, norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul]
    calc _ ≤ _ := norm_sub_le _ _
      _ ≤ quadI1TermErr β α1 Y w j m r * (b - a) + quadI1TermErr β α1 Y 0 j m r * (b - a) :=
          add_le_add (hW r) (hZ r)
      _ = _ := by ring
  have h3 : ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
          ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
            (quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) -
              quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r))‖ ≤
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) - Sx‖ +
        ‖Sx - ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) -
            quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r))‖ := by
    refine le_trans (le_of_eq ?_) (norm_add_le _ _)
    congr 1
    ring
  linarith


end ThreeTen
end DirichletDivisor
