module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Stop

@[expose] public section

set_option linter.style.whitespace false

/-!
# Hiary (4.7)-(4.9): the first phase stops after at most `R = log₂ K` steps, with `cN² ≤ 2/Λ`

For `K = 2^R`, `Λ > 1`, `c₀ K² ≤ 1/Λ`: there is a least `m ≤ R` with `N_m < Λ` or `1/Λ < c_m N_m²`.
Minimality gives, for `m ≥ 1`, `Λ ≤ N_{m-1}` and `c_{m-1} N_{m-1}² ≤ 1/Λ`, hence
`c_m N_m² = 2 c_{m-1} N_{m-1}² ≤ 2/Λ`; for `m = 0` the hypothesis gives it directly.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_stop_exists (Λ c₀ : ℝ) (R : ℕ) (hΛ : 1 < Λ) (hc : 0 ≤ c₀)
    (h0 : c₀ * ((2 : ℝ) ^ R) ^ 2 ≤ 1 / Λ) :
    ∃ m ≤ R, (phase1N ((2 : ℝ) ^ R) m < Λ ∨ 1 / Λ < phase1c c₀ m * phase1N ((2 : ℝ) ^ R) m ^ 2) ∧
      phase1c c₀ m * phase1N ((2 : ℝ) ^ R) m ^ 2 ≤ 2 / Λ ∧
      (phase1N ((2 : ℝ) ^ R) m < Λ ∨ 1 / Λ < phase1c c₀ m * phase1N ((2 : ℝ) ^ R) m ^ 2) := by
  classical
  set K : ℝ := (2 : ℝ) ^ R with hK
  let P : ℕ → Prop := fun m => phase1N K m < Λ ∨ 1 / Λ < phase1c c₀ m * phase1N K m ^ 2
  have hPR : P R := by
    left
    unfold phase1N
    rw [hK, div_self (by positivity)]
    exact hΛ
  have hex : ∃ m, P m := ⟨R, hPR⟩
  refine ⟨Nat.find hex, Nat.find_min' hex hPR, Nat.find_spec hex, ?_, Nat.find_spec hex⟩
  have hΛ0 : 0 < Λ := by linarith
  rcases Nat.eq_zero_or_pos (Nat.find hex) with h | h
  · rw [h, phase1_cN_sq]
    simp only [pow_zero, one_mul]
    have : (0 : ℝ) ≤ 1 / Λ := by positivity
    have h2 : 1 / Λ ≤ 2 / Λ := by gcongr; norm_num
    linarith
  · have hmin := Nat.find_min hex (show Nat.find hex - 1 < Nat.find hex by omega)
    simp only [P, not_or, not_lt] at hmin
    obtain ⟨_, hle⟩ := hmin
    rw [phase1_cN_sq] at hle ⊢
    have e : (2 : ℝ) ^ Nat.find hex = 2 * 2 ^ (Nat.find hex - 1) := by
      rw [← pow_succ']; congr 1; omega
    rw [e]
    have : 2 * 2 ^ (Nat.find hex - 1) * c₀ * K ^ 2 = 2 * (2 ^ (Nat.find hex - 1) * c₀ * K ^ 2) := by
      ring
    rw [this, show 2 / Λ = 2 * (1 / Λ) by ring]
    linarith

end ThreeTen
end DirichletDivisor
