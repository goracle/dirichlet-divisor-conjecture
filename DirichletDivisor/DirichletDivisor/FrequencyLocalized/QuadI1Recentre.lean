module

public import DirichletDivisor.FrequencyLocalized.AiryRecentreIntegral
public import DirichletDivisor.FrequencyLocalized.QuadI1MassChain

@[expose] public section

set_option linter.style.whitespace false

/-!
# The recentred `I₁` evaluation

`airy_pow_inv_power_eval_mass_centre` is the window-local form of the `I₁` Taylor reduction: the
inverse power is expanded around the window's own centre `t₀`, so the hypothesis is
`|y - t₀| ≤ |α - θt₀|/2` — the window is short compared with its distance to the pole — instead of
`|y| ≤ |α|/2`.  The output is a combination of (5.27) integrals for the phase recentred at `t₀`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem recentre_denom_lower (α θ t0 Y a b : ℝ) (hθ : |θ| = 1)
    (hy : ∀ y ∈ Set.Icc a b, |y - t0| ≤ Y) (hY : Y ≤ |α - θ * t0| / 2) :
    ∀ y ∈ Set.Icc a b, |α - θ * t0| / 2 ≤ |α - θ * y| := by
  intro y hyI
  have e : α - θ * y = (α - θ * t0) - θ * (y - t0) := by ring
  have h1 : |θ * (y - t0)| = |y - t0| := by rw [abs_mul, hθ, one_mul]
  have hge : |α - θ * t0| - |y - t0| ≤ |α - θ * y| := by
    calc |α - θ * t0| - |y - t0| = |α - θ * t0| - |θ * (y - t0)| := by rw [h1]
      _ ≤ |(α - θ * t0) - θ * (y - t0)| := abs_sub_abs_le_abs_sub _ _
      _ = |α - θ * y| := by rw [e]
  have := hy y hyI
  linarith

/-- **Recentred `I₁` Taylor reduction**, with coefficient count and mass. -/
theorem airy_pow_inv_power_eval_mass_centre (c η4 η3 η0 a b α θ t0 Y Y0 : ℝ) (hab : a ≤ b)
    (hθ : |θ| = 1) (hαc : α - θ * t0 ≠ 0) (hα1 : 1 ≤ |α - θ * t0|)
    (hy : ∀ y ∈ Set.Icc a b, |y - t0| ≤ Y) (hY0 : 0 ≤ Y) (hY : Y ≤ |α - θ * t0| / 2)
    (hyabs : ∀ y ∈ Set.Icc a b, |y| ≤ Y0) (hY00 : 0 ≤ Y0) (r m j : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ), m' ≤ r * m + 1 ∧
      (∑ u ∈ Finset.range m', ‖coef' u‖) ≤
        (((r * m : ℕ) : ℝ) + 1) *
          ((((r * m : ℕ) : ℝ) + 1) ^ r * (1 / |α - θ * t0|) ^ r) ∧
      ‖(∫ y in a..b, (y : ℂ) ^ j * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r *
            airyPhase c η4 η3 η0 y) -
          ∑ u ∈ Finset.range m', coef' u * ∑ k ∈ Finset.range (j + 1),
            ((j.choose k : ℂ) * ((t0 : ℝ) : ℂ) ^ (j - k)) *
              ∫ v in (a - t0)..(b - t0), airyPhaseTerm c (3 * c * t0 + η4)
                (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3) (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0)
                (k + u) v‖ ≤
        (Y0 ^ j * (r * (4 / |α - θ * t0|) ^ (r - 1) *
          (2 * (Y / |α - θ * t0|) ^ m / |α - θ * t0|))) * (b - a) := by
  obtain ⟨m', coef', hcount, hmass, hbd⟩ :=
    inv_power_poly_approx_mass_centre a b α θ t0 Y hθ hαc hα1 hy hY0 hY r m
  refine ⟨m', coef', hcount, hmass, ?_⟩
  rw [← shift_poly_integral c η4 η3 η0 t0 a b j m' coef']
  have hap : (0 : ℝ) < |α - θ * t0| := by linarith
  have hlow := recentre_denom_lower α θ t0 Y a b hθ hy hY
  have hcne : ∀ y ∈ Set.Icc a b, (α : ℂ) - (θ : ℂ) * (y : ℂ) ≠ 0 := by
    intro y hyI h
    have h2 := hlow y hyI
    have h3 : α - θ * y = 0 := by exact_mod_cast h
    rw [h3, abs_zero] at h2
    linarith
  have hgc : ContinuousOn (fun y : ℝ => (y : ℂ) ^ j *
      (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r * airyPhase c η4 η3 η0 y) (Set.Icc a b) := by
    have h1 : ContinuousOn (fun y : ℝ => (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r)
        (Set.Icc a b) :=
      ContinuousOn.pow (ContinuousOn.div continuousOn_const (by fun_prop) hcne) r
    exact (((by fun_prop : Continuous fun y : ℝ => (y : ℂ) ^ j).continuousOn).mul h1).mul
      (airyPhase_continuous c η4 η3 η0).continuousOn
  have hpc : ContinuousOn (fun y : ℝ => (y : ℂ) ^ j *
      (∑ u ∈ Finset.range m', coef' u * ((y - t0 : ℝ) : ℂ) ^ u) *
        airyPhase c η4 η3 η0 y) (Set.Icc a b) := by
    have h1 : Continuous fun y : ℝ => ∑ u ∈ Finset.range m', coef' u * ((y - t0 : ℝ) : ℂ) ^ u :=
      continuous_finsetSum _ (fun u _ => continuous_const.mul
        ((Complex.continuous_ofReal.comp (continuous_id.sub continuous_const)).pow u))
    exact (((by fun_prop : Continuous fun y : ℝ => (y : ℂ) ^ j).mul h1).continuousOn).mul
      (airyPhase_continuous c η4 η3 η0).continuousOn
  refine norm_integral_sub_le_of_pointwise hab hgc hpc (fun y hyI => ?_)
  have hA : ‖airyPhase c η4 η3 η0 y‖ = 1 := airyPhase_norm c η4 η3 η0 y
  have hdiff : (y : ℂ) ^ j * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r * airyPhase c η4 η3 η0 y -
      (y : ℂ) ^ j * (∑ u ∈ Finset.range m', coef' u * ((y - t0 : ℝ) : ℂ) ^ u) *
        airyPhase c η4 η3 η0 y =
      ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ((1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r -
          ∑ u ∈ Finset.range m', coef' u * ((y - t0 : ℝ) : ℂ) ^ u) := by ring
  rw [hdiff, norm_mul, norm_mul, hA, mul_one, norm_pow, Complex.norm_real, Real.norm_eq_abs]
  exact mul_le_mul (pow_le_pow_left₀ (abs_nonneg y) (hyabs y hyI) j) (hbd y hyI)
    (norm_nonneg _) (pow_nonneg hY00 j)

end ThreeTen
end DirichletDivisor
