module

public import DirichletDivisor.FrequencyLocalized.AiryWinGen
public import DirichletDivisor.FrequencyLocalized.QuadI1CoefChain
public import DirichletDivisor.FrequencyLocalized.QuadI1Region

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `I₁` window with explicit value
Explicit Taylor coefficients (`invPowM`, `invPowC`) and explicit Airy windows (`airyWinGen`).
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- Explicit value of one `I₁` window. -/
noncomputable def quadI1WinVal (c η4 η3 η0 α1 θ β w t0 a b : ℝ) (j R m : ℕ) (εA : ℝ) : ℂ :=
  ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
            (quadI1ApproxCV c η4 η3 η0 α1 θ β w t0 a b j r
                (invPowM (α1 - 2 * β * w - θ * t0) θ m (2 * r + 1))
                (invPowC (α1 - 2 * β * w - θ * t0) θ m (2 * r + 1)) εA -
              quadI1ApproxCV c η4 η3 η0 α1 θ β 0 t0 a b j r
                (invPowM (α1 - 2 * β * 0 - θ * t0) θ m (2 * r + 1))
                (invPowC (α1 - 2 * β * 0 - θ * t0) θ m (2 * r + 1)) εA)

/-- Ledger of the window value's Airy substitution. -/
noncomputable def quadI1WinValErr (β α1 θ w t0 : ℝ) (j R m : ℕ) (εA : ℝ) : ℝ :=
  ∑ r ∈ Finset.range R,
        (quadI1ApproxCVErr β t0 j r (invPowM (α1 - 2 * β * w - θ * t0) θ m (2 * r + 1))
                (invPowC (α1 - 2 * β * w - θ * t0) θ m (2 * r + 1)) εA +
          quadI1ApproxCVErr β t0 j r (invPowM (α1 - 2 * β * 0 - θ * t0) θ m (2 * r + 1))
                (invPowC (α1 - 2 * β * 0 - θ * t0) θ m (2 * r + 1)) εA)

theorem quad_I1_window_value (c η4 η3 η0 α1 θ β w t0 Y Y0 δ a b : ℝ) (j R m : ℕ)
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
      MeasureTheory.volume a b)
    (εA : ℝ) (hεA : 0 < εA) :
    ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
        quadI1WinVal c η4 η3 η0 α1 θ β w t0 a b j R m εA‖ ≤
      (Y0 ^ j * (‖quadIbpC β R‖ / δ ^ (2 * R) * w) * (b - a) +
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
                    |α1 - 2 * β * 0 - θ * t0|))))) * (b - a)) +
        quadI1WinValErr β α1 θ w t0 j R m εA := by
  have hmain := quad_I1_full_local_coef c η4 η3 η0 α1 θ β w t0 Y Y0 δ a b j R m hθ hab hw hδ hloc
    hαcw hα1w hαc0 hα10 hy hY0 hYw hY0' hyabs hY00 hi1 hi2 hiw hi0
    (fun r => invPowM (α1 - 2 * β * w - θ * t0) θ m (2 * r + 1))
    (fun r => invPowM (α1 - 2 * β * 0 - θ * t0) θ m (2 * r + 1))
    (fun r => invPowC (α1 - 2 * β * w - θ * t0) θ m (2 * r + 1))
    (fun r => invPowC (α1 - 2 * β * 0 - θ * t0) θ m (2 * r + 1))
    (fun r y => invPow_hcoef _ θ m (2 * r + 1) y)
    (fun r y => invPow_hcoef _ θ m (2 * r + 1) y)
  have hsub : ‖(∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
            (quadI1ApproxC c η4 η3 η0 α1 θ β w t0 a b j r
                (invPowM (α1 - 2 * β * w - θ * t0) θ m (2 * r + 1))
                (invPowC (α1 - 2 * β * w - θ * t0) θ m (2 * r + 1)) -
              quadI1ApproxC c η4 η3 η0 α1 θ β 0 t0 a b j r
                (invPowM (α1 - 2 * β * 0 - θ * t0) θ m (2 * r + 1))
                (invPowC (α1 - 2 * β * 0 - θ * t0) θ m (2 * r + 1)))) - quadI1WinVal c η4 η3 η0 α1 θ β w t0 a b j R m εA‖ ≤
      quadI1WinValErr β α1 θ w t0 j R m εA := by
    unfold quadI1WinVal quadI1WinValErr
    rw [← Finset.sum_sub_distrib]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun r _ => ?_))
    rw [← mul_sub, norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul]
    have e : ∀ A B A' B' : ℂ, (A - B) - (A' - B') = (A - A') - (B - B') := by intros; ring
    rw [e]
    refine (norm_sub_le _ _).trans (add_le_add ?_ ?_)
    · exact quadI1ApproxC_value_err _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hεA hab
    · exact quadI1ApproxC_value_err _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hεA hab
  have := norm_sub_le_norm_sub_add_norm_sub (∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) (∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
            (quadI1ApproxC c η4 η3 η0 α1 θ β w t0 a b j r
                (invPowM (α1 - 2 * β * w - θ * t0) θ m (2 * r + 1))
                (invPowC (α1 - 2 * β * w - θ * t0) θ m (2 * r + 1)) -
              quadI1ApproxC c η4 η3 η0 α1 θ β 0 t0 a b j r
                (invPowM (α1 - 2 * β * 0 - θ * t0) θ m (2 * r + 1))
                (invPowC (α1 - 2 * β * 0 - θ * t0) θ m (2 * r + 1))))
    (quadI1WinVal c η4 η3 η0 α1 θ β w t0 a b j R m εA)
  exact this.trans (add_le_add hmain hsub)

end ThreeTen
end DirichletDivisor
