module

public import DirichletDivisor.FrequencyLocalized.InvPowerMass

@[expose] public section

set_option linter.style.whitespace false

/-!
# The inverse-power expansion recentred at `t₀`

`inv_power_poly_approx_mass` expands `(1/(α-θy))^r` in powers of `y`, so it needs `|y| ≤ |α|/2`:
the window must be close to the origin relative to the distance to the pole.  On the `I₁` region of
Lemma 5.5 that fails as soon as `|α₁|` is small compared with `K₁`, even though the region is
exactly where `|α₁ - θy|` is *large*.

The fix is the same recentring used on the Airy side: `α - θ y = α' - θ (y - t₀)` with
`α' = α - θ t₀`, so the expansion in powers of `y - t₀` needs only `|y - t₀| ≤ |α'|/2`, i.e. a window
short compared with its own distance to the pole.  Cutting an `I₁` window into pieces of length `≲ D`
(where `|α₁ - θy| ≥ D` on the region) then always satisfies it.
-/

open Complex

namespace DirichletDivisor
namespace ThreeTen

theorem inv_sub_theta_recentre (α θ t0 y : ℝ) :
    (α : ℂ) - (θ : ℂ) * (y : ℂ) =
      ((α - θ * t0 : ℝ) : ℂ) - (θ : ℂ) * ((y - t0 : ℝ) : ℂ) := by
  push_cast
  ring

/-- The recentred expansion, with coefficient count and mass. -/
theorem inv_power_poly_approx_mass_centre (a b α θ t0 Y : ℝ) (hθ : |θ| = 1)
    (hα : α - θ * t0 ≠ 0) (hα1 : 1 ≤ |α - θ * t0|)
    (hy : ∀ y ∈ Set.Icc a b, |y - t0| ≤ Y) (hY0 : 0 ≤ Y) (hY : Y ≤ |α - θ * t0| / 2) (r m : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ), m' ≤ r * m + 1 ∧
      (∑ u ∈ Finset.range m', ‖coef' u‖) ≤
        (((r * m : ℕ) : ℝ) + 1) *
          ((((r * m : ℕ) : ℝ) + 1) ^ r * (1 / |α - θ * t0|) ^ r) ∧
      ∀ y ∈ Set.Icc a b,
        ‖(1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r -
            ∑ u ∈ Finset.range m', coef' u * ((y - t0 : ℝ) : ℂ) ^ u‖ ≤
          r * (4 / |α - θ * t0|) ^ (r - 1) * (2 * (Y / |α - θ * t0|) ^ m / |α - θ * t0|) := by
  have hab' : ∀ u ∈ Set.Icc (a - t0) (b - t0), |u| ≤ Y := by
    intro u hu
    obtain ⟨h1, h2⟩ := hu
    have hmem : u + t0 ∈ Set.Icc a b := ⟨by linarith, by linarith⟩
    have := hy (u + t0) hmem
    simpa using this
  obtain ⟨m', coef', hcount, hmass, hbd⟩ :=
    inv_power_poly_approx_mass (a - t0) (b - t0) (α - θ * t0) θ Y hα hθ hα1 hab' hY0 hY r m
  refine ⟨m', coef', hcount, hmass, ?_⟩
  intro y hyI
  have hmem : y - t0 ∈ Set.Icc (a - t0) (b - t0) := ⟨by linarith [hyI.1], by linarith [hyI.2]⟩
  have h := hbd (y - t0) hmem
  rw [inv_sub_theta_recentre α θ t0 y]
  exact h

end ThreeTen
end DirichletDivisor
