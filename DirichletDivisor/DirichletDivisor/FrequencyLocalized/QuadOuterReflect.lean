module

public import DirichletDivisor.FrequencyLocalized.QuadOuterMainTerm

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

/-- Change of variable `y ↦ α1 - θ y` for `θ = 1` (the `I2` branch of Lemma 5.5). -/
theorem outer_reflect_pos (f : ℝ → ℂ) (α a b : ℝ) :
    (∫ y in a..b, f (α - 1 * y)) = ∫ u in (α - b)..(α - a), f u := by
  simpa using intervalIntegral.integral_comp_sub_left f α (a := a) (b := b)

/-- Change of variable `y ↦ α1 - θ y` for `θ = -1`. -/
theorem outer_reflect_neg (f : ℝ → ℂ) (α a b : ℝ) :
    (∫ y in a..b, f (α - (-1) * y)) = ∫ u in (α + a)..(α + b), f u := by
  have h := intervalIntegral.integral_comp_add_left f α (a := a) (b := b)
  simpa using h

end ThreeTen
end DirichletDivisor
