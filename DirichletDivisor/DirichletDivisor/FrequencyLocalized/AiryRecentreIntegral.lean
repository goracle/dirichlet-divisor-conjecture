module

public import DirichletDivisor.FrequencyLocalized.InvPowerRecentre
public import DirichletDivisor.FrequencyLocalized.AiryPieces

@[expose] public section

set_option linter.style.whitespace false

/-!
# Recentred amplitudes against the Airy phase

Two identities needed by the recentred `I₁` layer:

* `airyPhaseTerm_recentre_integral`: `∫_a^b (y-t₀)^K e(φ(y)) dy` is the (5.27) integral of order `K`
  for the phase recentred at `t₀`, over the shifted window.
* `pow_eq_shift_binom`: `y^j = ∑_{k≤j} C(j,k) t₀^{j-k} (y-t₀)^k`, so an amplitude `y^j` becomes a
  combination of recentred amplitudes.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem airyPhase_recentre (c η4 η3 η0 t0 u : ℝ) :
    airyPhase c η4 η3 η0 (t0 + u) =
      airyPhase c (3 * c * t0 + η4) (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3)
        (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0) u := by
  unfold airyPhase
  congr 2
  push_cast
  ring

theorem airyPhaseTerm_recentre_integral (c η4 η3 η0 t0 a b : ℝ) (K : ℕ) :
    (∫ y in a..b, ((y - t0 : ℝ) : ℂ) ^ K * airyPhase c η4 η3 η0 y) =
      ∫ v in (a - t0)..(b - t0), airyPhaseTerm c (3 * c * t0 + η4)
        (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3) (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0) K v := by
  have h1 := intervalIntegral.integral_comp_add_left
    (fun y : ℝ => ((y - t0 : ℝ) : ℂ) ^ K * airyPhase c η4 η3 η0 y)
    (a := a - t0) (b := b - t0) t0
  rw [add_sub_cancel, add_sub_cancel] at h1
  rw [← h1]
  refine intervalIntegral.integral_congr (fun u _ => ?_)
  have hsub : ((t0 + u - t0 : ℝ) : ℂ) = ((u : ℝ) : ℂ) := by push_cast; ring
  unfold airyPhaseTerm
  rw [hsub, airyPhase_recentre c η4 η3 η0 t0 u]
  unfold airyPhase
  rfl

theorem pow_eq_shift_binom (t0 y : ℝ) (j : ℕ) :
    ((y : ℝ) : ℂ) ^ j =
      ∑ k ∈ Finset.range (j + 1),
        ((j.choose k : ℂ) * ((t0 : ℝ) : ℂ) ^ (j - k)) * ((y - t0 : ℝ) : ℂ) ^ k := by
  have h := add_pow (((y - t0 : ℝ)) : ℂ) (((t0 : ℝ)) : ℂ) j
  rw [show (((y - t0 : ℝ)) : ℂ) + (((t0 : ℝ)) : ℂ) = ((y : ℝ) : ℂ) by push_cast; ring] at h
  rw [h]
  refine Finset.sum_congr rfl (fun k _ => ?_)
  ring

theorem shiftTerm_continuous (c η4 η3 η0 t0 : ℝ) (K : ℕ) :
    Continuous fun y : ℝ => ((y - t0 : ℝ) : ℂ) ^ K * airyPhase c η4 η3 η0 y :=
  ((Complex.continuous_ofReal.comp (continuous_id.sub continuous_const)).pow K).mul
    (airyPhase_continuous c η4 η3 η0)

/-- The recentred amplitude expansion of a polynomial weight against the Airy phase. -/
theorem shift_poly_integral (c η4 η3 η0 t0 a b : ℝ) (j m' : ℕ) (coef' : ℕ → ℂ) :
    (∫ y in a..b, (y : ℂ) ^ j *
        (∑ u ∈ Finset.range m', coef' u * ((y - t0 : ℝ) : ℂ) ^ u) * airyPhase c η4 η3 η0 y) =
      ∑ u ∈ Finset.range m', coef' u * ∑ k ∈ Finset.range (j + 1),
        ((j.choose k : ℂ) * ((t0 : ℝ) : ℂ) ^ (j - k)) *
          ∫ v in (a - t0)..(b - t0), airyPhaseTerm c (3 * c * t0 + η4)
            (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3) (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0)
            (k + u) v := by
  have hpt : ∀ y : ℝ, (y : ℂ) ^ j *
      (∑ u ∈ Finset.range m', coef' u * ((y - t0 : ℝ) : ℂ) ^ u) * airyPhase c η4 η3 η0 y =
      ∑ u ∈ Finset.range m', ∑ k ∈ Finset.range (j + 1),
        (coef' u * ((j.choose k : ℂ) * ((t0 : ℝ) : ℂ) ^ (j - k))) *
          (((y - t0 : ℝ) : ℂ) ^ (k + u) * airyPhase c η4 η3 η0 y) := by
    intro y
    calc (y : ℂ) ^ j * (∑ u ∈ Finset.range m', coef' u * ((y - t0 : ℝ) : ℂ) ^ u) *
          airyPhase c η4 η3 η0 y
        = ∑ u ∈ Finset.range m',
            ((y : ℂ) ^ j * (coef' u * ((y - t0 : ℝ) : ℂ) ^ u) * airyPhase c η4 η3 η0 y) := by
          rw [Finset.mul_sum, Finset.sum_mul]
      _ = ∑ u ∈ Finset.range m', ∑ k ∈ Finset.range (j + 1),
            (coef' u * ((j.choose k : ℂ) * ((t0 : ℝ) : ℂ) ^ (j - k))) *
              (((y - t0 : ℝ) : ℂ) ^ (k + u) * airyPhase c η4 η3 η0 y) := by
          refine Finset.sum_congr rfl (fun u _ => ?_)
          rw [pow_eq_shift_binom t0 y j, Finset.sum_mul, Finset.sum_mul]
          refine Finset.sum_congr rfl (fun k _ => ?_)
          rw [pow_add]
          ring
  rw [intervalIntegral.integral_congr (fun y _ => hpt y)]
  have hint1 : ∀ u ∈ Finset.range m', IntervalIntegrable
      (fun y : ℝ => ∑ k ∈ Finset.range (j + 1),
        (coef' u * ((j.choose k : ℂ) * ((t0 : ℝ) : ℂ) ^ (j - k))) *
          (((y - t0 : ℝ) : ℂ) ^ (k + u) * airyPhase c η4 η3 η0 y))
      MeasureTheory.volume a b :=
    fun u _ => (continuous_finsetSum _ (fun k _ =>
      continuous_const.mul (shiftTerm_continuous c η4 η3 η0 t0 (k + u)))).intervalIntegrable a b
  rw [intervalIntegral.integral_finsetSum hint1]
  refine Finset.sum_congr rfl (fun u _ => ?_)
  have hint2 : ∀ k ∈ Finset.range (j + 1), IntervalIntegrable
      (fun y : ℝ => (coef' u * ((j.choose k : ℂ) * ((t0 : ℝ) : ℂ) ^ (j - k))) *
        (((y - t0 : ℝ) : ℂ) ^ (k + u) * airyPhase c η4 η3 η0 y))
      MeasureTheory.volume a b :=
    fun k _ => (continuous_const.mul
      (shiftTerm_continuous c η4 η3 η0 t0 (k + u))).intervalIntegrable a b
  rw [intervalIntegral.integral_finsetSum hint2, Finset.mul_sum]
  refine Finset.sum_congr rfl (fun k _ => ?_)
  rw [intervalIntegral.integral_const_mul, airyPhaseTerm_recentre_integral]
  ring

end ThreeTen
end DirichletDivisor
