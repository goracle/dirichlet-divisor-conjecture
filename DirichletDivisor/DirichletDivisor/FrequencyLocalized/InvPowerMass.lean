module

public import DirichletDivisor.FrequencyLocalized.PolyCoeffMass

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `I₁` Taylor weights with their coefficient mass

`inv_power_poly_approx` gives the Taylor weights of `(1/(α-θy))^r` but not their mass.  Here the
pointwise estimate is separated from the choice of weights (`inv_power_poly_pointwise`, the body of
the original proof with the coefficient family as a hypothesis), so it can be combined with
`poly_weight_pow_mass`:

`inv_power_poly_approx_mass`: weights with `m' ≤ r m + 1`,
`∑_u ‖coef' u‖ ≤ (r m + 1) ((r m + 1)/|α|)^r`, and the same pointwise bound.

This supplies the `Cmass` hypothesis of `quadI1Sum_approx`.
-/

open Complex

namespace DirichletDivisor
namespace ThreeTen

/-- The pointwise estimate, with the coefficient family as a hypothesis. -/
theorem inv_power_poly_pointwise (a b α θ Y : ℝ) (hα : α ≠ 0) (hθ : |θ| = 1)
    (hy : ∀ y ∈ Set.Icc a b, |y| ≤ Y) (hY0 : 0 ≤ Y) (hY : Y ≤ |α| / 2) (r m m' : ℕ)
    (coef' : ℕ → ℂ)
    (hcoef : ∀ y : ℂ,
      (∑ u ∈ Finset.range m, ((θ : ℂ) ^ u / (α : ℂ) ^ (u + 1)) * y ^ u) ^ r =
        ∑ u ∈ Finset.range m', coef' u * y ^ u) :
    ∀ y ∈ Set.Icc a b,
      ‖(1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r -
          ∑ u ∈ Finset.range m', coef' u * (y : ℂ) ^ u‖ ≤
        r * (4 / |α|) ^ (r - 1) * (2 * (Y / |α|) ^ m / |α|) := by
  have hap : 0 < |α| := abs_pos.2 hα
  have hlow : ∀ y ∈ Set.Icc a b, |α| / 2 ≤ |α - θ * y| := by
    intro y hyI
    have hty : |θ * y| = |y| := by rw [abs_mul, hθ, one_mul]
    have h1 : |α| - |θ * y| ≤ |α - θ * y| := abs_sub_abs_le_abs_sub α (θ * y)
    have := hy y hyI
    rw [hty] at h1
    linarith
  have hne : ∀ y ∈ Set.Icc a b, α - θ * y ≠ 0 := by
    intro y hyI h
    have := hlow y hyI
    rw [h, abs_zero] at this
    linarith
  intro y hyI
  have hyY := hy y hyI
  have hyα : |y| ≤ |α| / 2 := hyY.trans hY
  have hexp := inv_sub_theta_poly_remainder α θ y hα (hne y hyI) m
  have hrem := inv_sub_theta_remainder_norm α θ y hα hθ hyα m
  have hpw : (∑ u ∈ Finset.range m, ((θ : ℂ) ^ u / (α : ℂ) ^ (u + 1)) * (y : ℂ) ^ u) ^ r =
      ∑ u ∈ Finset.range m', coef' u * (y : ℂ) ^ u := hcoef (y : ℂ)
  set P1 : ℂ := ∑ u ∈ Finset.range m, ((θ : ℂ) ^ u / (α : ℂ) ^ (u + 1)) * (y : ℂ) ^ u with hP1
  set R1 : ℂ := ((θ : ℂ) * (y : ℂ)) ^ m / ((α : ℂ) ^ m * ((α : ℂ) - (θ : ℂ) * (y : ℂ))) with hR1
  set g1 : ℂ := 1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ)) with hg1def
  have hratio : Y / |α| ≤ 1 / 2 := by
    rw [div_le_iff₀ hap]; linarith
  have hpowle : (Y / |α|) ^ m ≤ 1 :=
    pow_le_one₀ (by positivity) (by linarith)
  have hrem' : ‖R1‖ ≤ 2 * (Y / |α|) ^ m / |α| := by
    refine hrem.trans ?_
    have h1 : (|y| / |α|) ^ m ≤ (Y / |α|) ^ m :=
      pow_le_pow_left₀ (by positivity) (div_le_div_of_nonneg_right hyY hap.le) m
    have h2 : 2 * (|y| / |α|) ^ m ≤ 2 * (Y / |α|) ^ m := by linarith
    exact div_le_div_of_nonneg_right h2 hap.le
  have hR1le : ‖R1‖ ≤ 2 / |α| := by
    refine hrem'.trans ?_
    exact div_le_div_of_nonneg_right (by linarith) hap.le
  have hg1le : ‖g1‖ ≤ 2 / |α| := by
    have hden : |α| / 2 ≤ ‖(α : ℂ) - (θ : ℂ) * (y : ℂ)‖ := by
      rw [← Complex.ofReal_mul, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
      exact hlow y hyI
    rw [hg1def, norm_div, norm_one, div_le_div_iff₀ (by linarith) hap]
    nlinarith
  have hP1eq : g1 = P1 + R1 := hexp
  have hP1le : ‖P1‖ ≤ 4 / |α| := by
    have hPe : P1 = g1 - R1 := by rw [hP1eq]; ring
    calc ‖P1‖ = ‖g1 - R1‖ := by rw [hPe]
      _ ≤ ‖g1‖ + ‖R1‖ := norm_sub_le _ _
      _ ≤ 2 / |α| + 2 / |α| := add_le_add hg1le hR1le
      _ = 4 / |α| := by ring
  have hg1le' : ‖g1‖ ≤ 4 / |α| :=
    hg1le.trans (div_le_div_of_nonneg_right (by norm_num) hap.le)
  have hdiff : ‖g1 ^ r - P1 ^ r‖ ≤ r * (4 / |α|) ^ (r - 1) * ‖g1 - P1‖ :=
    norm_pow_sub_pow_le' g1 P1 (4 / |α|) hg1le' hP1le r
  have hg1P1 : g1 - P1 = R1 := by rw [hP1eq]; ring
  rw [hg1P1] at hdiff
  show ‖g1 ^ r - ∑ u ∈ Finset.range m', coef' u * (y : ℂ) ^ u‖ ≤ _
  rw [← hpw]
  refine hdiff.trans ?_
  exact mul_le_mul_of_nonneg_left hrem' (by positivity)

theorem invPowCoef_norm_le (α θ : ℝ) (hθ : |θ| = 1) (hα1 : 1 ≤ |α|) (u : ℕ) :
    ‖((θ : ℂ) ^ u / (α : ℂ) ^ (u + 1))‖ ≤ 1 / |α| := by
  have hap : (0 : ℝ) < |α| := by linarith
  rw [norm_div, norm_pow, norm_pow, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs,
    Real.norm_eq_abs, hθ, one_pow]
  refine one_div_le_one_div_of_le hap ?_
  calc |α| = |α| ^ 1 := (pow_one _).symm
    _ ≤ |α| ^ (u + 1) := by
        first
          | exact pow_le_pow_right₀ hα1 (by omega)
          | exact pow_le_pow_right hα1 (by omega)
          | exact Nat.one_le_two_pow.elim

/-- The `I₁` Taylor weights together with their coefficient mass. -/
theorem inv_power_poly_approx_mass (a b α θ Y : ℝ) (hα : α ≠ 0) (hθ : |θ| = 1) (hα1 : 1 ≤ |α|)
    (hy : ∀ y ∈ Set.Icc a b, |y| ≤ Y) (hY0 : 0 ≤ Y) (hY : Y ≤ |α| / 2) (r m : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ), m' ≤ r * m + 1 ∧
      (∑ u ∈ Finset.range m', ‖coef' u‖) ≤
        (((r * m : ℕ) : ℝ) + 1) * ((((r * m : ℕ) : ℝ) + 1) ^ r * (1 / |α|) ^ r) ∧
      ∀ y ∈ Set.Icc a b,
        ‖(1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r -
            ∑ u ∈ Finset.range m', coef' u * (y : ℂ) ^ u‖ ≤
          r * (4 / |α|) ^ (r - 1) * (2 * (Y / |α|) ^ m / |α|) := by
  have hap : (0 : ℝ) < |α| := by linarith
  obtain ⟨m', coef', hcount, hmass, hcoef⟩ := poly_weight_pow_mass m
    (fun u => (θ : ℂ) ^ u / (α : ℂ) ^ (u + 1)) (1 / |α|) (by positivity)
    (invPowCoef_norm_le α θ hθ hα1) r
  exact ⟨m', coef', hcount, hmass,
    inv_power_poly_pointwise a b α θ Y hα hθ hy hY0 hY r m m' coef' hcoef⟩

end ThreeTen
end DirichletDivisor
