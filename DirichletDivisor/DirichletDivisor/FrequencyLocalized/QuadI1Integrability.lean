module

public import DirichletDivisor.FrequencyLocalized.QuadI1FullLocal

@[expose] public section

set_option linter.style.whitespace false

/-!
# Integrability for the window-local `I₁` reduction

`quad_I1_full_local` takes four integrability hypotheses.  `hiw` and `hi0` are `quad_bdy_integrable`;
the other two are supplied here: `hi1` from joint continuity of the inner `x`-integrand, and `hi2`
from `hiw`/`hi0`, since the expansion's summand *is* the boundary term by definition of `quadBdy`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quad_I1_hi1 (c η4 η3 η0 α1 θ β w a b : ℝ) (j : ℕ) :
    IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) MeasureTheory.volume a b := by
  have hjoint : Continuous (Function.uncurry fun (y x : ℝ) =>
      quadPhase (α1 - θ * y) β (x : ℂ)) := by
    unfold quadPhase
    fun_prop
  have hpar : Continuous fun y : ℝ => ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ) := by
    first
      | exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous'
          (f := fun y x => quadPhase (α1 - θ * y) β (x : ℂ)) hjoint 0 w
      | exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous
          (f := fun y x => quadPhase (α1 - θ * y) β (x : ℂ)) (a₀ := 0) hjoint continuous_const
  exact ((((by fun_prop : Continuous fun y : ℝ => (y : ℂ) ^ j)).mul
    (airyPhase_continuous c η4 η3 η0)).mul hpar).intervalIntegrable a b

theorem quad_I1_hi2_of_bdy (c η4 η3 η0 α1 θ β w a b : ℝ) (j R : ℕ)
    (hiw : ∀ r ∈ Finset.range R, IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y)
      MeasureTheory.volume a b)
    (hi0 : ∀ r ∈ Finset.range R, IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y)
      MeasureTheory.volume a b) :
    IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r w *
              quadPhase (α1 - θ * y) β (w : ℂ) -
            quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r 0 *
              quadPhase (α1 - θ * y) β ((0 : ℝ) : ℂ)))
      MeasureTheory.volume a b := by
  have hfun : (fun y : ℝ => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r w *
              quadPhase (α1 - θ * y) β (w : ℂ) -
            quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r 0 *
              quadPhase (α1 - θ * y) β ((0 : ℝ) : ℂ))) =
      ∑ r ∈ Finset.range R, (fun y : ℝ => (-1 : ℂ) ^ r *
        (((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y -
          ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y)) := by
    funext y
    first
      | rw [Finset.sum_apply]
      | simp only [Finset.sum_apply]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun r _ => ?_)
    unfold quadBdy
    ring
  rw [hfun]
  exact IntervalIntegrable.sum (Finset.range R)
    (f := fun r y => (-1 : ℂ) ^ r *
      (((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y -
        ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y))
    (fun r hr => ((hiw r hr).sub (hi0 r hr)).const_mul _)

end ThreeTen
end DirichletDivisor
