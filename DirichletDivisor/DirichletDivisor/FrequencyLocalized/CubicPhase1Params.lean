module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Bridge
public import DirichletDivisor.FrequencyLocalized.CubicEndpointL53Approx

@[expose] public section

set_option linter.style.whitespace false

/-!
# WP4: Phase 1 per-level parameters

Explicit choice of `(M, η, δ)` for a level of length `K` with truncation target `ε`, so that the
side conditions of `phase1_level_edge_error` / `phase1_level_four_error` hold and the total error
of a level is at most `B ε + ξ`:

* `M = ⌈8 log (K/ε)⌉` (`hM`, `1 ≤ M`), and `4M + j ≤ K/4` as soon as `32 log(K/ε) + 8 + j ≤ K/4`;
* `δ = ξ/4`, `η = ξ / (4 (w + 1))` with `w = cubicEndpointsWeight`, giving `η w + δ ≤ ξ/2`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_M_choice (K j : ℕ) (ε : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1)) (hK : 4 ≤ K)
    (hΛ : 32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4) :
    ∃ M : ℕ, 1 ≤ M ∧ 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ) ∧ 4 * (M : ℝ) + j ≤ (K : ℝ) / 4 := by
  have hKr : (4 : ℝ) ≤ K := by exact_mod_cast hK
  have hlog : 0 ≤ Real.log ((K : ℝ) / ε) := by
    apply Real.log_nonneg
    rw [le_div_iff₀ hε0]
    have : ε < 1 := lt_of_lt_of_le hε1 (by rw [Real.exp_neg]; exact inv_le_one_of_one_le₀ (Real.one_le_exp (by norm_num)))
    nlinarith
  refine ⟨⌈8 * Real.log ((K : ℝ) / ε)⌉₊ + 1, by omega, ?_, ?_⟩
  · have := Nat.le_ceil (8 * Real.log ((K : ℝ) / ε)); push_cast; linarith
  · have := Nat.ceil_lt_add_one (by positivity : 0 ≤ 8 * Real.log ((K : ℝ) / ε))
    push_cast; nlinarith

theorem phase1_eta_delta_choice (w ξ : ℝ) (hw : 0 ≤ w) (hξ : 0 < ξ) :
    ∃ η δ : ℝ, 0 < η ∧ 0 < δ ∧ η * w + δ ≤ ξ / 2 := by
  refine ⟨ξ / (4 * (w + 1)), ξ / 4, by positivity, by positivity, ?_⟩
  have : ξ / (4 * (w + 1)) * w ≤ ξ / 4 := by
    rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
    nlinarith
  linarith

end ThreeTen
end DirichletDivisor
