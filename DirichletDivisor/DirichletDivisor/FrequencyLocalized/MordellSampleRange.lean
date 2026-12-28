module

public import DirichletDivisor.FrequencyLocalized.MordellHalfFixedPoint

@[expose] public section

set_option linter.style.whitespace false

/-!
# Range of the half-line E samples

For `|u| ≤ 1/2` and `l < K`, the sample `v = u + (2l+1)/2` lies in `[0, K]`; both signed streams.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem mordellHalfSample_range (u : ℝ) (l K : ℕ) (hlo : -(1 / 2 : ℝ) ≤ u) (hhi : u ≤ 1 / 2)
    (hl : l < K) :
    0 ≤ u + (2 * (l : ℝ) + 1) / 2 ∧ u + (2 * (l : ℝ) + 1) / 2 ≤ K := by
  have hl' : (l : ℝ) + 1 ≤ K := by exact_mod_cast hl
  have hl0 : (0 : ℝ) ≤ l := Nat.cast_nonneg l
  constructor <;> linarith

theorem mordellHalfPositiveSample_le
    (un : ℤ) (ud l K : ℕ) (u : ℝ) (hud : 0 < ud) (hu : u = (un : ℝ) / ud)
    (hlo : -(1 / 2 : ℝ) ≤ u) (hhi : u ≤ 1 / 2) (hl : l < K) :
    0 ≤ (mordellHalfPositiveShiftNumerator un ud l : ℝ) / (2 * (ud : ℝ)) ∧
      (mordellHalfPositiveShiftNumerator un ud l : ℝ) / (2 * (ud : ℝ)) ≤ K := by
  rw [mordellHalfPositiveShiftNumerator_eq un ud l u hud hu hlo]
  exact mordellHalfSample_range u l K hlo hhi hl

end ThreeTen
end DirichletDivisor
