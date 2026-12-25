module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Exists

@[expose] public section

set_option linter.style.whitespace false

/-!
# Hiary (4.9): parameter ranges at the end of Phase 1 (non-boundary case)

If the stop is by `1/Λ < c_m N_m²` and `Λ ≤ N_m`, with `c₀ K² ≤ Λ⁻⁴` and `c₀ K² ≤ B`:
`1/Λ < cN² ≤ 2/Λ`, `Λ ≤ N ≤ Λ B K`, `Λ/K ≤ α ≤ min (Λ B) (1/Λ)`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_ranges (Λ K c₀ B : ℝ) (R : ℕ) (hK : K = (2 : ℝ) ^ R) (hΛ : 1 < Λ)
    (hc : 0 ≤ c₀) (h4 : c₀ * K ^ 2 ≤ 1 / Λ ^ 4) (hB : c₀ * K ^ 2 ≤ B) (m : ℕ) (hm : m ≤ R)
    (hstop : 1 / Λ < phase1c c₀ m * phase1N K m ^ 2) (hN : Λ ≤ phase1N K m)
    (h2 : phase1c c₀ m * phase1N K m ^ 2 ≤ 2 / Λ) :
    1 / Λ < phase1c c₀ m * phase1N K m ^ 2 ∧ phase1c c₀ m * phase1N K m ^ 2 ≤ 2 / Λ ∧
      Λ ≤ phase1N K m ∧ phase1N K m ≤ Λ * B * K ∧
      Λ / K ≤ phase1α m ∧ phase1α m ≤ Λ * B ∧ phase1α m ≤ 1 / Λ := by
  have hΛ0 : 0 < Λ := by linarith
  have hK0 : 0 < K := by rw [hK]; positivity
  obtain ⟨hα, hNB⟩ := phase1_stop_bounds Λ K c₀ B hΛ0 hK0 hc hB m hstop
  have hlt := phase1_stop_alpha Λ K c₀ hΛ0 hK0 hc m hstop
  refine ⟨hstop, h2, hN, hNB, ?_, hα, ?_⟩
  · rw [div_le_iff₀ hK0, ← phase1_N_eq]
    linarith
  · have hΛ4 : 0 < Λ ^ 4 := by positivity
    have e : Λ * (1 / Λ ^ 4) = 1 / Λ ^ 3 := by field_simp
    have h3 : 1 / Λ ^ 3 ≤ 1 / Λ := by
      apply one_div_le_one_div_of_le hΛ0
      nlinarith [sq_nonneg Λ, mul_pos hΛ0 hΛ0]
    have : Λ * (c₀ * K ^ 2) ≤ Λ * (1 / Λ ^ 4) := by gcongr
    nlinarith

end ThreeTen
end DirichletDivisor
