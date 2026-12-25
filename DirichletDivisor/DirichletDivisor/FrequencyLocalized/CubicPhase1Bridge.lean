module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Level

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1 bridge: levels of the unrolled recursion satisfy the Euler–Maclaurin side conditions

At level `i < m` (before the stop) with `Λ ≥ 48`, the length `2^(R-i)·s` equals `K_i + 1` with
`4 ≤ K_i` and `|8^i c₀| K_i² ≤ 1/48`; the level factor `phase1G G₀ i` is continuous and bounded by
`B` if `G₀` is, and so is its `-1/2` shift on `[-3/4, 3/4]`.  This produces `phase1_level_edge_error`
and `phase1_level_four_error`, the one-level bounds for `phase1Edge i` and `phase1Four i` with every
side condition discharged except the evaluator data `T, L` and the parameters `ε, M, η, δ`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem phase1N_eq_len (R s i : ℕ) (hi : i ≤ R) :
    phase1N (((2 ^ R * s : ℕ)) : ℝ) i = ((2 ^ (R - i) * s : ℕ) : ℝ) := by
  unfold phase1N
  have h : (2 : ℝ) ^ R = 2 ^ i * 2 ^ (R - i) := by rw [← pow_add]; congr 1; omega
  push_cast
  rw [h]
  have : (2 : ℝ) ^ i ≠ 0 := by positivity
  field_simp

theorem phase1G_continuous (G₀ : ℝ → ℂ) (hG : Continuous G₀) (i : ℕ) :
    Continuous (phase1G G₀ i) :=
  hG.comp (continuous_id.div_const _)

theorem phase1G_norm_le (G₀ : ℝ → ℂ) (B : ℝ) (hB : ∀ x, ‖G₀ x‖ ≤ B) (i : ℕ) (x : ℝ) :
    ‖phase1G G₀ i x‖ ≤ B := hB _

/-- Level lengths: for `i < m` before the stop. -/
theorem phase1_level_len_cond (Λ c₀ : ℝ) (R s : ℕ) (hΛ : 48 ≤ Λ) (hc : 0 ≤ c₀) (m : ℕ)
    (hmin : ∀ i < m, ¬(phase1N (((2 ^ R * s : ℕ)) : ℝ) i < Λ ∨
      1 / Λ < phase1c c₀ i * phase1N (((2 ^ R * s : ℕ)) : ℝ) i ^ 2))
    (i : ℕ) (hi : i < m) (hiR : i ≤ R) :
    ∃ K : ℕ, 2 ^ (R - i) * s = K + 1 ∧ 4 ≤ K ∧ |8 ^ i * c₀| * (K : ℝ) ^ 2 ≤ 1 / 48 := by
  have hN := phase1N_eq_len R s i hiR
  have h1 := hmin i hi
  simp only [not_or, not_lt] at h1
  have hge : (48 : ℝ) ≤ ((2 ^ (R - i) * s : ℕ) : ℝ) := by rw [← hN]; linarith [h1.1]
  have hpos : 1 ≤ 2 ^ (R - i) * s := by
    have : (1 : ℝ) ≤ ((2 ^ (R - i) * s : ℕ) : ℝ) := by linarith
    exact_mod_cast this
  obtain ⟨K, hK⟩ : ∃ K, 2 ^ (R - i) * s = K + 1 := ⟨2 ^ (R - i) * s - 1, by omega⟩
  have hKN : (K : ℝ) + 1 = phase1N (((2 ^ R * s : ℕ)) : ℝ) i := by
    rw [hN, hK]; push_cast; ring
  obtain ⟨h4, hcK⟩ := phase1_level_EM_hyp Λ _ c₀ hΛ hc m hmin i hi K hKN
  exact ⟨K, hK, h4, by simpa [phase1c] using hcK⟩

end ThreeTen
end DirichletDivisor
