module

public import DirichletDivisor.FrequencyLocalized.MordellAllFixed

@[expose] public section

set_option linter.style.whitespace false

/-!
# Sizes of the explicit Mordell degrees
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The central degree is logarithmic in `1/δ`. -/
theorem centralN_le (δ : ℝ) :
    (centralN δ : ℝ) ≤ 5 * max 0 (Real.log (15 * (112 / Real.pi) / δ)) + 2 := by
  unfold centralN centralLam
  have h := Nat.ceil_lt_add_one (by positivity : 0 ≤ 5 * max 0 (Real.log (15 * (112 / Real.pi) / δ)))
  push_cast
  linarith

end ThreeTen
end DirichletDivisor
