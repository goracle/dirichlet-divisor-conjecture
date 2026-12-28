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

/-- The Taylor degree chosen by `phase1_M_choice`, as an explicit formula. -/
noncomputable def phase1MVal (K : ℕ) (ε : ℝ) : ℕ := ⌈8 * Real.log ((K : ℝ) / ε)⌉₊ + 1

/-- The table accuracy chosen by `phase1_eta_delta_choice`. -/
noncomputable def phase1EtaVal (w ξ : ℝ) : ℝ := ξ / (4 * (w + 1))

/-- The lead accuracy chosen by `phase1_eta_delta_choice`. -/
noncomputable def phase1DeltaVal (ξ : ℝ) : ℝ := ξ / 4

theorem phase1_M_val (K j : ℕ) (ε : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1)) (hK : 4 ≤ K)
    (hΛ : 32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4) :
    1 ≤ phase1MVal K ε ∧ 8 * Real.log ((K : ℝ) / ε) ≤ (phase1MVal K ε : ℝ) ∧
      4 * (phase1MVal K ε : ℝ) + j ≤ (K : ℝ) / 4 := by
  have hKr : (4 : ℝ) ≤ K := by exact_mod_cast hK
  have hlog : 0 ≤ Real.log ((K : ℝ) / ε) := by
    apply Real.log_nonneg
    rw [le_div_iff₀ hε0]
    have : ε < 1 := lt_of_lt_of_le hε1 (by rw [Real.exp_neg]; exact inv_le_one_of_one_le₀ (Real.one_le_exp (by norm_num)))
    nlinarith
  refine ⟨by unfold phase1MVal; omega, ?_, ?_⟩
  · have := Nat.le_ceil (8 * Real.log ((K : ℝ) / ε)); unfold phase1MVal; push_cast; linarith
  · have := Nat.ceil_lt_add_one (by positivity : 0 ≤ 8 * Real.log ((K : ℝ) / ε))
    unfold phase1MVal; push_cast; nlinarith

theorem phase1_eta_delta_val (w ξ : ℝ) (hw : 0 ≤ w) (hξ : 0 < ξ) :
    0 < phase1EtaVal w ξ ∧ 0 < phase1DeltaVal ξ ∧
      phase1EtaVal w ξ * w + phase1DeltaVal ξ ≤ ξ / 2 := by
  obtain ⟨-, -, -, -, h⟩ : True ∧ True ∧ True ∧ True ∧ (ξ / (4 * (w + 1)) * w + ξ / 4 ≤ ξ / 2) := by
    refine ⟨trivial, trivial, trivial, trivial, ?_⟩
    have : ξ / (4 * (w + 1)) * w ≤ ξ / 4 := by
      rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
      nlinarith
    linarith
  exact ⟨by unfold phase1EtaVal; positivity, by unfold phase1DeltaVal; positivity, h⟩

/-- **One level, explicit parameters.**  For level `i < m` there is `K` with `2^(R-i) s = K + 1`;
if `K` is large enough for `phase1_M_choice` at `ε`, then there are `M, η, δ` (explicit) such that
any evaluator data of accuracy `η` (tables) and `δ` (lead) gives the level error `B ε/2 + ξ/2`. -/
theorem phase1_level_four_explicit (G₀ : ℝ → ℂ) (hG : Continuous G₀) (B : ℝ)
    (hB : ∀ x, ‖G₀ x‖ ≤ B) (Λ c₀ : ℝ) (R s j : ℕ) (hΛ : 48 ≤ Λ) (hc : 0 ≤ c₀) (m : ℕ)
    (hmin : ∀ i < m, ¬(phase1N (((2 ^ R * s : ℕ)) : ℝ) i < Λ ∨
      1 / Λ < phase1c c₀ i * phase1N (((2 ^ R * s : ℕ)) : ℝ) i ^ 2))
    (i : ℕ) (hi : i < m) (hiR : i ≤ R) (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    (hξ : 0 < ξ) :
    ∃ K : ℕ, 2 ^ (R - i) * s = K + 1 ∧ 4 ≤ K ∧
      (32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4 →
        ∃ (M : ℕ) (η δ : ℝ), M = phase1MVal K ε ∧
          η = phase1EtaVal (cubicEndpointsWeight K j M (8 ^ i * c₀)) ξ ∧
          δ = phase1DeltaVal ξ ∧ 0 < η ∧ 0 < δ ∧
          ∀ (T : ℝ → ℕ → ℂ) (L : ℂ)
            (hT0 : ∀ l ≤ 2 * M,
              ‖T 0 l - l53G (fun y => phase1G G₀ i (y - 1 / 2)) l 0 (1 / 4) (3 / 4)‖ ≤ η)
            (hTK : ∀ l ≤ 2 * M,
              ‖T (K : ℝ) l - l53G (fun y => phase1G G₀ i (y - 1 / 2)) l (K : ℝ) (1 / 4) (3 / 4)‖ ≤ η)
            (hL : ‖L - ∫ x in (1 / 4 : ℝ)..(3 / 4), phase1G G₀ i (x - 1 / 2) *
              (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x (8 ^ i * c₀) y)‖ ≤ δ),
            ‖((K : ℂ) ^ j)⁻¹ * phase1Four G₀ R s j c₀ i -
                (L + cubicEndpointsApprox K j M (8 ^ i * c₀) T)‖ ≤ B * ε * (1 / 2) + ξ / 2) := by
  obtain ⟨K, hlen, h4, hmain⟩ := phase1_level_four_error G₀ hG B hB Λ c₀ R s j hΛ hc m hmin i hi hiR
  refine ⟨K, hlen, h4, fun hΛ' => ?_⟩
  obtain ⟨hM1, hM, hM4⟩ := phase1_M_val K j ε hε0 hε1 h4 hΛ'
  obtain ⟨hη, hδ, hηδ⟩ := phase1_eta_delta_val
    (cubicEndpointsWeight K j (phase1MVal K ε) (8 ^ i * c₀)) ξ (cubicEndpointsWeight_nonneg _ _ _ _) hξ
  refine ⟨phase1MVal K ε, _, _, rfl, rfl, rfl, hη, hδ, fun T L hT0 hTK hL => ?_⟩
  have := hmain ε hε0 hε1 (phase1MVal K ε) hM1 hM hM4 _ _ T L hT0 hTK hL
  linarith

/-- **One level, edge pieces `S₁ + S₃`, explicit parameters** (error `2(Bε/4) + ξ`). -/
theorem phase1_level_edge_explicit (G₀ : ℝ → ℂ) (hG : Continuous G₀) (B : ℝ)
    (hB : ∀ x, ‖G₀ x‖ ≤ B) (Λ c₀ : ℝ) (R s j : ℕ) (hΛ : 48 ≤ Λ) (hc : 0 ≤ c₀) (m : ℕ)
    (hmin : ∀ i < m, ¬(phase1N (((2 ^ R * s : ℕ)) : ℝ) i < Λ ∨
      1 / Λ < phase1c c₀ i * phase1N (((2 ^ R * s : ℕ)) : ℝ) i ^ 2))
    (i : ℕ) (hi : i < m) (hiR : i ≤ R) (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    (hξ : 0 < ξ) :
    ∃ K : ℕ, 2 ^ (R - i) * s = K + 1 ∧ 4 ≤ K ∧
      (32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4 →
        ∃ (M : ℕ) (η δ : ℝ), M = phase1MVal K ε ∧
          η = phase1EtaVal (cubicEndpointsWeight K j M (8 ^ i * c₀)) ξ ∧
          δ = phase1DeltaVal ξ ∧ 0 < η ∧ 0 < δ ∧
          ∀ (T₁ T₃ : ℝ → ℕ → ℂ) (L₁ L₃ : ℂ)
            (hT10 : ∀ l ≤ 2 * M, ‖T₁ 0 l - l53G (phase1G G₀ i) l 0 (-1 / 2) (-1 / 4)‖ ≤ η)
            (hT1K : ∀ l ≤ 2 * M,
              ‖T₁ (K : ℝ) l - l53G (phase1G G₀ i) l (K : ℝ) (-1 / 2) (-1 / 4)‖ ≤ η)
            (hL1 : ‖L₁ - ∫ x in (-1 / 2 : ℝ)..(-1 / 4), phase1G G₀ i x *
              (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x (8 ^ i * c₀) y)‖ ≤ δ)
            (hT30 : ∀ l ≤ 2 * M, ‖T₃ 0 l - l53G (phase1G G₀ i) l 0 (1 / 4) (1 / 2)‖ ≤ η)
            (hT3K : ∀ l ≤ 2 * M,
              ‖T₃ (K : ℝ) l - l53G (phase1G G₀ i) l (K : ℝ) (1 / 4) (1 / 2)‖ ≤ η)
            (hL3 : ‖L₃ - ∫ x in (1 / 4 : ℝ)..(1 / 2), phase1G G₀ i x *
              (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x (8 ^ i * c₀) y)‖ ≤ δ),
            ‖((K : ℂ) ^ j)⁻¹ * phase1Edge G₀ R s j c₀ i -
                ((L₁ + cubicEndpointsApprox K j M (8 ^ i * c₀) T₁) +
                  (L₃ + cubicEndpointsApprox K j M (8 ^ i * c₀) T₃))‖ ≤
              2 * (B * ε * (1 / 4)) + ξ) := by
  obtain ⟨K, hlen, h4, hmain⟩ := phase1_level_edge_error G₀ hG B hB Λ c₀ R s j hΛ hc m hmin i hi hiR
  refine ⟨K, hlen, h4, fun hΛ' => ?_⟩
  obtain ⟨hM1, hM, hM4⟩ := phase1_M_val K j ε hε0 hε1 h4 hΛ'
  obtain ⟨hη, hδ, hηδ⟩ := phase1_eta_delta_val
    (cubicEndpointsWeight K j (phase1MVal K ε) (8 ^ i * c₀)) ξ (cubicEndpointsWeight_nonneg _ _ _ _) hξ
  refine ⟨phase1MVal K ε, _, _, rfl, rfl, rfl, hη, hδ, fun T₁ T₃ L₁ L₃ hT10 hT1K hL1 hT30 hT3K hL3 => ?_⟩
  have := hmain ε hε0 hε1 (phase1MVal K ε) hM1 hM hM4 _ _ T₁ T₃ L₁ L₃ hT10 hT1K hL1 hT30 hT3K hL3
  linarith

end ThreeTen
end DirichletDivisor
