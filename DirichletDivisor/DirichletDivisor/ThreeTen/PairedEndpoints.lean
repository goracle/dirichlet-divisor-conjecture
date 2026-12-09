module

public import Mathlib

set_option linter.style.whitespace false

@[expose] public section

/-!
# Summing first-order endpoint terms over `±k` (`3-10_stationary_phase_plan.md` §6)

Each Poisson row `2∫ cos(2πkt) g(t) dt` contributes, after one integration by parts, a
first-order endpoint term proportional to `1/(x − k) + 1/(x + k)` with `x = f'(Y)` (the two
signs come from `cos(2πkt) = (e(kt) + e(−kt))/2`, and `e(±kY) = 1` at the integer endpoint).
These are not absolutely summable one sign at a time, but paired they sum in closed form by
the Mittag-Leffler expansion of the cotangent (Mathlib's `cot_series_rep'`):

  `Σ_{k ≥ 1} (1/(x − k) + 1/(x + k)) = π cot(πx) − 1/x`   for `x ∉ ℤ`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Real Complex

/-- **Paired endpoint sum.** -/
theorem hasSum_paired_inv {x : ℂ} (hx : x ∈ Complex.integerComplement) :
    HasSum (fun k : ℕ => 1 / (x - (k + 1)) + 1 / (x + (k + 1)))
      ((π : ℂ) * Complex.cot ((π : ℂ) * x) - 1 / x) := by
  rw [cot_series_rep' hx]
  exact (summable_cotTerm hx).hasSum

/-- A real non-integer is in the integer complement. -/
theorem mem_integerComplement_of_real {x : ℝ} (hx : ∀ m : ℤ, x ≠ m) :
    (x : ℂ) ∈ Complex.integerComplement := by
  rintro ⟨m, hm⟩
  exact hx m (by exact_mod_cast hm.symm)

end ThreeTen
end DirichletDivisor
