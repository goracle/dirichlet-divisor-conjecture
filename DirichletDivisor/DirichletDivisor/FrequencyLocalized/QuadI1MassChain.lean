module

public import DirichletDivisor.FrequencyLocalized.InvPowerMass
public import DirichletDivisor.FrequencyLocalized.QuadI1Assemble

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `I₁` chain carrying the coefficient mass

`airy_pow_inv_power_eval`, `airy_boundary_y_eval` and `quad_bdy_y_eval` each hide their Taylor
weights behind an existential, so the mass bound of `inv_power_poly_approx_mass` does not reach
`quad_I1_eps`.  These are the same three steps with the mass carried through, so that
`quadI1Sum_approx`'s `Cmass` can be discharged.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- `airy_pow_inv_power_eval` with the coefficient count and mass. -/
theorem airy_pow_inv_power_eval_mass (c η4 η3 η0 a b α θ Y : ℝ) (hab : a ≤ b) (hα : α ≠ 0)
    (hθ : |θ| = 1) (hα1 : 1 ≤ |α|) (hy : ∀ y ∈ Set.Icc a b, |y| ≤ Y) (hY0 : 0 ≤ Y)
    (hY : Y ≤ |α| / 2) (r m j : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ), m' ≤ r * m + 1 ∧
      (∑ u ∈ Finset.range m', ‖coef' u‖) ≤
        (((r * m : ℕ) : ℝ) + 1) * ((((r * m : ℕ) : ℝ) + 1) ^ r * (1 / |α|) ^ r) ∧
      ‖(∫ y in a..b, (y : ℂ) ^ j * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r *
            airyPhase c η4 η3 η0 y) -
          ∑ u ∈ Finset.range m', coef' u * ∫ y in a..b, airyPhaseTerm c η4 η3 η0 (u + j) y‖ ≤
        (Y ^ j * (r * (4 / |α|) ^ (r - 1) * (2 * (Y / |α|) ^ m / |α|))) * (b - a) := by
  obtain ⟨m', coef', hcount, hmass, hbd⟩ :=
    inv_power_poly_approx_mass a b α θ Y hα hθ hα1 hy hY0 hY r m
  refine ⟨m', coef', hcount, hmass, ?_⟩
  have hlow : ∀ y ∈ Set.Icc a b, |α| / 2 ≤ |α - θ * y| := by
    intro y hyI
    have hty : |θ * y| = |y| := by rw [abs_mul, hθ, one_mul]
    have h1 : |α| - |θ * y| ≤ |α - θ * y| := abs_sub_abs_le_abs_sub α (θ * y)
    have := hy y hyI
    rw [hty] at h1
    linarith
  have hcne : ∀ y ∈ Set.Icc a b, (α : ℂ) - (θ : ℂ) * (y : ℂ) ≠ 0 := by
    intro y hyI h
    have h2 := hlow y hyI
    have h3 : α - θ * y = 0 := by exact_mod_cast h
    rw [h3, abs_zero] at h2
    have hap : 0 < |α| := by linarith
    linarith
  set coef'' : ℕ → ℂ := fun u => if j ≤ u then coef' (u - j) else 0 with hcoef''
  have hshiftgen : ∀ F : ℕ → ℂ, ∑ u ∈ Finset.range (j + m'), coef'' u * F u =
      ∑ x ∈ Finset.range m', coef' x * F (x + j) := by
    intro F
    rw [Finset.sum_range_add]
    have h0 : ∑ x ∈ Finset.range j, coef'' x * F x = 0 := by
      apply Finset.sum_eq_zero
      intro x hx
      have hjx : ¬ j ≤ x := by have := Finset.mem_range.mp hx; omega
      simp [hcoef'', hjx]
    rw [h0, zero_add]
    apply Finset.sum_congr rfl
    intro x _
    have hjx : j ≤ j + x := by omega
    simp [hcoef'', hjx, add_comm]
  have hshift : ∀ y : ℂ, ∑ u ∈ Finset.range (j + m'), coef'' u * y ^ u =
      y ^ j * ∑ u ∈ Finset.range m', coef' u * y ^ u := by
    intro y
    rw [hshiftgen (fun u => y ^ u), Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro x _
    ring
  have hmain := airy_taylor_weight_eval c η4 η3 η0 a b
    (Y ^ j * (r * (4 / |α|) ^ (r - 1) * (2 * (Y / |α|) ^ m / |α|))) hab (j + m') coef''
    (fun y => (y : ℂ) ^ j * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r)
    (by
      have h1 : ContinuousOn (fun y : ℝ => (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r)
          (Set.Icc a b) :=
        ContinuousOn.pow (ContinuousOn.div continuousOn_const (by fun_prop) hcne) r
      exact (by fun_prop : Continuous fun y : ℝ => (y : ℂ) ^ j).continuousOn.mul h1)
    (by
      intro y hyI
      show ‖(y : ℂ) ^ j * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r -
        ∑ u ∈ Finset.range (j + m'), coef'' u * (y : ℂ) ^ u‖ ≤ _
      rw [hshift, ← mul_sub, norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs]
      exact mul_le_mul (pow_le_pow_left₀ (abs_nonneg y) (hy y hyI) j) (hbd y hyI)
        (norm_nonneg _) (pow_nonneg hY0 j))
  rw [hshiftgen (fun u => ∫ y in a..b, airyPhaseTerm c η4 η3 η0 u y)] at hmain
  exact hmain

/-- `airy_boundary_y_eval` with the coefficient count and mass. -/
theorem airy_boundary_y_eval_mass (c η4 η3 η0 lam mu a b α θ Y : ℝ) (C0 : ℂ) (hab : a ≤ b)
    (hα : α ≠ 0) (hθ : |θ| = 1) (hα1 : 1 ≤ |α|) (hy : ∀ y ∈ Set.Icc a b, |y| ≤ Y) (hY0 : 0 ≤ Y)
    (hY : Y ≤ |α| / 2) (r m j : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ), m' ≤ r * m + 1 ∧
      (∑ u ∈ Finset.range m', ‖coef' u‖) ≤
        (((r * m : ℕ) : ℝ) + 1) * ((((r * m : ℕ) : ℝ) + 1) ^ r * (1 / |α|) ^ r) ∧
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            (C0 * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r *
              Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((lam : ℂ) * (y : ℂ) + (mu : ℂ))))) -
          C0 * ∑ u ∈ Finset.range m',
            coef' u * ∫ y in a..b, airyPhaseTerm c η4 (η3 + lam) (η0 + mu) (u + j) y‖ ≤
        (‖C0‖ * (Y ^ j * (r * (4 / |α|) ^ (r - 1) * (2 * (Y / |α|) ^ m / |α|)))) * (b - a) := by
  obtain ⟨m', coef', hcount, hmass, h⟩ := airy_pow_inv_power_eval_mass c η4 (η3 + lam) (η0 + mu)
    a b α θ Y hab hα hθ hα1 hy hY0 hY r m j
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
  calc ‖C0‖ * _ ≤ ‖C0‖ * ((Y ^ j * (r * (4 / |α|) ^ (r - 1) * (2 * (Y / |α|) ^ m / |α|))) *
        (b - a)) := mul_le_mul_of_nonneg_left h (norm_nonneg _)
    _ = _ := by ring

/-- `quad_bdy_y_eval` with the coefficient count and mass. -/
theorem quad_bdy_y_eval_mass (c η4 η3 η0 α1 θ β x0 a b Y : ℝ) (hab : a ≤ b)
    (hα : α1 - 2 * β * x0 ≠ 0) (hα1 : 1 ≤ |α1 - 2 * β * x0|) (hθ : |θ| = 1)
    (hy : ∀ y ∈ Set.Icc a b, |y| ≤ Y) (hY0 : 0 ≤ Y) (hY : Y ≤ |α1 - 2 * β * x0| / 2) (r m j : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ), m' ≤ (2 * r + 1) * m + 1 ∧
      (∑ u ∈ Finset.range m', ‖coef' u‖) ≤
        ((((2 * r + 1) * m : ℕ) : ℝ) + 1) *
          (((((2 * r + 1) * m : ℕ) : ℝ) + 1) ^ (2 * r + 1) *
            (1 / |α1 - 2 * β * x0|) ^ (2 * r + 1)) ∧
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β x0 r y) -
          quadI1Approx c η4 η3 η0 α1 θ β x0 a b j r m' coef'‖ ≤
        quadI1TermErr β α1 Y x0 j m r * (b - a) := by
  obtain ⟨m', coef', hcount, hmass, h⟩ := airy_boundary_y_eval_mass c η4 η3 η0 (-(θ * x0))
    (α1 * x0 - β * x0 ^ 2) a b (α1 - 2 * β * x0) θ Y
    (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)) hab hα hθ hα1 hy hY0 hY (2 * r + 1) m j
  refine ⟨m', coef', hcount, hmass, ?_⟩
  have hpt : ∀ y : ℝ, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β x0 r y =
      ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I) *
          (1 / (((α1 - 2 * β * x0 : ℝ) : ℂ) - (θ : ℂ) * (y : ℂ))) ^ (2 * r + 1) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((((-(θ * x0) : ℝ)) : ℂ) * (y : ℂ) + (((α1 * x0 - β * x0 ^ 2 : ℝ)) : ℂ)))) := by
    intro y
    unfold quadBdy
    rw [quad_boundary_term_eq]
  simp_rw [hpt]
  unfold quadI1Approx quadI1TermErr
  exact h

end ThreeTen
end DirichletDivisor
