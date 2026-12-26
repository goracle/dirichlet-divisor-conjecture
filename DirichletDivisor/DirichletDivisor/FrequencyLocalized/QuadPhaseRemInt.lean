module

public import DirichletDivisor.FrequencyLocalized.QuadPhaseLead55
public import DirichletDivisor.FrequencyLocalized.ThetaRemBound

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `rem` y-integral, trivial bound

`‖rem‖ ≤ 35 √(n0/n_L)` pointwise (`sched_rem_norm_le`), so the double integral of rem against the
unimodular weights is at most `35 √(n0/n_L) · (v-u) · Kn`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_rem_integral_le (s0 : RecipState) (n0 L : ℕ) (u v c : ℝ) (Kn j : ℕ)
    (huv : u ≤ v) (hL : 0 < schedLens s0 n0 L)
    (hx : ∀ x ∈ Set.Icc u v, ∀ l < L, |(schedStates s0 l).2.1 * x| ≤ 1 / 2) :
    ‖∫ y in (0 : ℝ)..(Kn : ℝ), (((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
        ∫ x in u..v, schedRem s0 n0 (schedKExact s0) L x * unitPhase (x * y)‖ ≤
      35 * Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 L : ℝ)) * (v - u) * Kn := by
  set M : ℝ := 35 * Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 L : ℝ)) with hM
  have hM0 : 0 ≤ M := by positivity
  have hin : ∀ y : ℝ, ‖∫ x in u..v, schedRem s0 n0 (schedKExact s0) L x * unitPhase (x * y)‖ ≤
      M * (v - u) := by
    intro y
    have hB : ∀ x ∈ Set.uIoc u v,
        ‖schedRem s0 n0 (schedKExact s0) L x * unitPhase (x * y)‖ ≤ M := by
      intro x hxm
      rw [Set.uIoc_of_le huv] at hxm
      rw [norm_mul, unitPhase_norm, mul_one]
      exact sched_rem_norm_le s0 n0 L x hL (hx x ⟨hxm.1.le, hxm.2⟩)
    have := intervalIntegral.norm_integral_le_of_norm_le_const hB
    rwa [abs_of_nonneg (sub_nonneg.2 huv)] at this
  have hout : ∀ y ∈ Set.uIoc (0 : ℝ) (Kn : ℝ),
      ‖(((y / (Kn : ℝ) : ℝ) : ℂ) ^ j * unitPhase (c * y ^ 3)) *
        ∫ x in u..v, schedRem s0 n0 (schedKExact s0) L x * unitPhase (x * y)‖ ≤ M * (v - u) := by
    intro y hy
    have hK0 : (0 : ℝ) ≤ Kn := Nat.cast_nonneg _
    rw [Set.uIoc_of_le hK0] at hy
    have hq0 : 0 ≤ y / (Kn : ℝ) := div_nonneg hy.1.le hK0
    have hq1 : y / (Kn : ℝ) ≤ 1 := (div_le_one (hy.1.trans_le hy.2)).2 hy.2
    rw [norm_mul, norm_mul, unitPhase_norm, mul_one, norm_pow, Complex.norm_real,
      Real.norm_eq_abs, abs_of_nonneg hq0]
    -- (q^j ≤ 1)
    calc _ ≤ 1 * (M * (v - u)) := by
          gcongr
          · exact pow_le_one₀ hq0 hq1
          · exact hin y
      _ = _ := one_mul _
  have := intervalIntegral.norm_integral_le_of_norm_le_const hout
  rw [abs_of_nonneg (by simp)] at this
  simpa [mul_comm, mul_assoc, mul_left_comm] using this

end ThreeTen
end DirichletDivisor
