module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Integral

@[expose] public section

set_option linter.style.whitespace false

/-!
# Hiary (4.5)-(4.9): parameter bookkeeping of Phase 1

With `N_m = K/2^m`, `c_m = 8^m c₀`, `α_m = 2^{-m}`: `c_m N_m² = 2^m c₀ K²`, `α_m N_m = ... = K·4^{-m}`
-- more precisely `α_m = 2^{-m}` and `N_m = α_m K`.  If the first phase stops because
`1/Λ < c_m N_m²` then `α_m < Λ c₀ K²`, and if moreover `c₀ ≤ K^{μ-3}`-type bounds hold
(`c₀ K² ≤ K^{μ-1}`) then `α_m ≤ Λ K^{μ-1}` and `N_m ≤ Λ K^μ`.
-/

namespace DirichletDivisor
namespace ThreeTen

noncomputable def phase1N (K : ℝ) (m : ℕ) : ℝ := K / 2 ^ m
noncomputable def phase1c (c₀ : ℝ) (m : ℕ) : ℝ := 8 ^ m * c₀
noncomputable def phase1α (m : ℕ) : ℝ := (1 / 2) ^ m

theorem phase1_cN_sq (K c₀ : ℝ) (m : ℕ) :
    phase1c c₀ m * phase1N K m ^ 2 = 2 ^ m * c₀ * K ^ 2 := by
  unfold phase1c phase1N
  have h2 : (2 : ℝ) ^ m ≠ 0 := by positivity
  have h8 : (8 : ℝ) ^ m = 2 ^ m * (2 ^ m) ^ 2 := by
    rw [← pow_mul, ← pow_add, show (8 : ℝ) = 2 ^ 3 by norm_num, ← pow_mul]
    congr 1; ring
  rw [h8]
  field_simp

theorem phase1_N_eq (K : ℝ) (m : ℕ) : phase1N K m = phase1α m * K := by
  unfold phase1N phase1α
  rw [one_div, inv_pow]; ring

/-- Stop by `1/Λ < c_m N_m²` gives `α_m < Λ c₀ K²`. -/
theorem phase1_stop_alpha (Λ K c₀ : ℝ) (hΛ : 0 < Λ) (hK : 0 < K) (hc : 0 ≤ c₀) (m : ℕ)
    (h : 1 / Λ < phase1c c₀ m * phase1N K m ^ 2) : phase1α m < Λ * c₀ * K ^ 2 := by
  rw [phase1_cN_sq] at h
  have h2 : (0 : ℝ) < 2 ^ m := by positivity
  unfold phase1α
  rw [one_div, inv_pow]
  rw [div_lt_iff₀ hΛ] at h
  rw [inv_lt_iff_one_lt_mul₀ h2]
  nlinarith

/-- With `c₀ K² ≤ K^{μ-1}` as `hμ : c₀ * K^2 ≤ B`, the stop gives `α_m ≤ Λ B` and `N_m ≤ Λ B K`. -/
theorem phase1_stop_bounds (Λ K c₀ B : ℝ) (hΛ : 0 < Λ) (hK : 0 < K) (hc : 0 ≤ c₀)
    (hB : c₀ * K ^ 2 ≤ B) (m : ℕ) (h : 1 / Λ < phase1c c₀ m * phase1N K m ^ 2) :
    phase1α m ≤ Λ * B ∧ phase1N K m ≤ Λ * B * K := by
  have h1 := phase1_stop_alpha Λ K c₀ hΛ hK hc m h
  have h2 : phase1α m ≤ Λ * B := by nlinarith
  refine ⟨h2, ?_⟩
  rw [phase1_N_eq]
  exact mul_le_mul_of_nonneg_right h2 hK.le

end ThreeTen
end DirichletDivisor
