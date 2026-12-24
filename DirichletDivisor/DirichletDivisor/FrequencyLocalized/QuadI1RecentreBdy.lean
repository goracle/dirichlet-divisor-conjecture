module

public import DirichletDivisor.FrequencyLocalized.QuadI1Recentre

@[expose] public section

set_option linter.style.whitespace false

/-!
# The recentred boundary term

The last two `I₁` layers in recentred form: the linear-phase absorption and the packaging of one
boundary term.  `quadI1ApproxC` is the recentred counterpart of `quadI1Approx` — the same
combination, but of (5.27) integrals for the phase recentred at the window centre `t₀`, over the
shifted window.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The recentred (5.27)-combination approximating one boundary term. -/
noncomputable def quadI1ApproxC (c η4 η3 η0 α1 θ β x0 t0 a b : ℝ) (j r m' : ℕ)
    (coef' : ℕ → ℂ) : ℂ :=
  (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)) * ∑ u ∈ Finset.range m',
    coef' u * ∑ k ∈ Finset.range (j + 1),
      ((j.choose k : ℂ) * ((t0 : ℝ) : ℂ) ^ (j - k)) *
        ∫ v in (a - t0)..(b - t0), airyPhaseTerm c (3 * c * t0 + η4)
          (3 * c * t0 ^ 2 + 2 * η4 * t0 + (η3 + (-(θ * x0))))
          (c * t0 ^ 3 + η4 * t0 ^ 2 + (η3 + (-(θ * x0))) * t0 + (η0 + (α1 * x0 - β * x0 ^ 2)))
          (k + u) v

/-- **Recentred linear-phase absorption.** -/
theorem airy_boundary_y_eval_mass_centre (c η4 η3 η0 lam mu a b α θ t0 Y Y0 : ℝ) (C0 : ℂ)
    (hab : a ≤ b) (hθ : |θ| = 1) (hαc : α - θ * t0 ≠ 0) (hα1 : 1 ≤ |α - θ * t0|)
    (hy : ∀ y ∈ Set.Icc a b, |y - t0| ≤ Y) (hY0 : 0 ≤ Y) (hY : Y ≤ |α - θ * t0| / 2)
    (hyabs : ∀ y ∈ Set.Icc a b, |y| ≤ Y0) (hY00 : 0 ≤ Y0) (r m j : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ), m' ≤ r * m + 1 ∧
      (∑ u ∈ Finset.range m', ‖coef' u‖) ≤
        (((r * m : ℕ) : ℝ) + 1) *
          ((((r * m : ℕ) : ℝ) + 1) ^ r * (1 / |α - θ * t0|) ^ r) ∧
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            (C0 * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r *
              Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((lam : ℂ) * (y : ℂ) + (mu : ℂ))))) -
          C0 * ∑ u ∈ Finset.range m', coef' u * ∑ k ∈ Finset.range (j + 1),
            ((j.choose k : ℂ) * ((t0 : ℝ) : ℂ) ^ (j - k)) *
              ∫ v in (a - t0)..(b - t0), airyPhaseTerm c (3 * c * t0 + η4)
                (3 * c * t0 ^ 2 + 2 * η4 * t0 + (η3 + lam))
                (c * t0 ^ 3 + η4 * t0 ^ 2 + (η3 + lam) * t0 + (η0 + mu)) (k + u) v‖ ≤
        (‖C0‖ * (Y0 ^ j * (r * (4 / |α - θ * t0|) ^ (r - 1) *
          (2 * (Y / |α - θ * t0|) ^ m / |α - θ * t0|)))) * (b - a) := by
  obtain ⟨m', coef', hcount, hmass, h⟩ := airy_pow_inv_power_eval_mass_centre c η4 (η3 + lam)
    (η0 + mu) a b α θ t0 Y Y0 hab hθ hαc hα1 hy hY0 hY hyabs hY00 r m j
  refine ⟨m', coef', hcount, hmass, ?_⟩
  have hpt : ∀ y : ℝ, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
      (C0 * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((lam : ℂ) * (y : ℂ) + (mu : ℂ)))) =
      C0 * ((y : ℂ) ^ j * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r *
        airyPhase c η4 (η3 + lam) (η0 + mu) y) := by
    intro y
    rw [← airyPhase_mul_linear c η4 η3 η0 lam mu y]
    ring
  simp_rw [hpt]
  rw [intervalIntegral.integral_const_mul, ← mul_sub, norm_mul]
  calc ‖C0‖ * _ ≤ ‖C0‖ * ((Y0 ^ j * (r * (4 / |α - θ * t0|) ^ (r - 1) *
        (2 * (Y / |α - θ * t0|) ^ m / |α - θ * t0|))) * (b - a)) :=
        mul_le_mul_of_nonneg_left h (norm_nonneg _)
    _ = _ := by ring

/-- **Recentred boundary term**, with coefficient count and mass. -/
theorem quad_bdy_y_eval_mass_centre (c η4 η3 η0 α1 θ β x0 t0 a b Y Y0 : ℝ) (hab : a ≤ b)
    (hθ : |θ| = 1) (hαc : α1 - 2 * β * x0 - θ * t0 ≠ 0)
    (hα1 : 1 ≤ |α1 - 2 * β * x0 - θ * t0|)
    (hy : ∀ y ∈ Set.Icc a b, |y - t0| ≤ Y) (hY0 : 0 ≤ Y)
    (hY : Y ≤ |α1 - 2 * β * x0 - θ * t0| / 2)
    (hyabs : ∀ y ∈ Set.Icc a b, |y| ≤ Y0) (hY00 : 0 ≤ Y0) (r m j : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ), m' ≤ (2 * r + 1) * m + 1 ∧
      (∑ u ∈ Finset.range m', ‖coef' u‖) ≤
        ((((2 * r + 1) * m : ℕ) : ℝ) + 1) *
          (((((2 * r + 1) * m : ℕ) : ℝ) + 1) ^ (2 * r + 1) *
            (1 / |α1 - 2 * β * x0 - θ * t0|) ^ (2 * r + 1)) ∧
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β x0 r y) -
          quadI1ApproxC c η4 η3 η0 α1 θ β x0 t0 a b j r m' coef'‖ ≤
        (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
          (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
            (4 / |α1 - 2 * β * x0 - θ * t0|) ^ (2 * r + 1 - 1) *
            (2 * (Y / |α1 - 2 * β * x0 - θ * t0|) ^ m /
              |α1 - 2 * β * x0 - θ * t0|)))) * (b - a) := by
  have hαeq : α1 - 2 * β * x0 - θ * t0 = (α1 - 2 * β * x0) - θ * t0 := by ring
  obtain ⟨m', coef', hcount, hmass, h⟩ := airy_boundary_y_eval_mass_centre c η4 η3 η0
    (-(θ * x0)) (α1 * x0 - β * x0 ^ 2) a b (α1 - 2 * β * x0) θ t0 Y Y0
    (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)) hab hθ (by rw [← hαeq]; exact hαc)
    (by rw [← hαeq]; exact hα1) hy hY0 (by rw [← hαeq]; exact hY) hyabs hY00 (2 * r + 1) m j
  refine ⟨m', coef', hcount, ?_, ?_⟩
  · rw [hαeq]
    exact hmass
  · have hpt : ∀ y : ℝ, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β x0 r y =
        ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I) *
            (1 / (((α1 - 2 * β * x0 : ℝ) : ℂ) - (θ : ℂ) * (y : ℂ))) ^ (2 * r + 1) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
              ((((-(θ * x0) : ℝ)) : ℂ) * (y : ℂ) + (((α1 * x0 - β * x0 ^ 2 : ℝ)) : ℂ)))) := by
      intro y
      unfold quadBdy
      rw [quad_boundary_term_eq]
    simp_rw [hpt]
    unfold quadI1ApproxC
    rw [hαeq]
    exact h

end ThreeTen
end DirichletDivisor
