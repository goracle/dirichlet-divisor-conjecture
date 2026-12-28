module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1StopMain
public import DirichletDivisor.FrequencyLocalized.QuadPhase1L53Data

@[expose] public section

set_option linter.style.whitespace false

/-!
# Stop level and level-0 edge with leaf-list tables (risk R8)

`phase1_stop_theta_l53_neg`, `phase1_edge0_theta_l53_neg`: as the `near` versions of
`CubicPhase1StopMain`, with the tables given by the polylog Lemma 5.3 evaluator (`IsL53Table`).
-/

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_stop_theta_l53_neg (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 : ℝ) (hα : αG < 0) (B : ℝ)
    (hB : ∀ x, ‖thetaG0 n0 a0 αG b0 x‖ ≤ B) (Λ c₀ : ℝ) (R s j r : ℕ) (hΛ : 96 ≤ Λ) (hc : 0 ≤ c₀)
    (hrR : r ≤ R) (hN : Λ ≤ phase1N (((2 ^ R * s : ℕ)) : ℝ) r)
    (hcN : phase1c c₀ r * phase1N (((2 ^ R * s : ℕ)) : ℝ) r ^ 2 ≤ 2 / Λ)
    (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1)) (hξ : 0 < ξ) (cc : ℕ) :
    ∃ K : ℕ, 2 ^ (R - r) * s = K + 1 ∧ 4 ≤ K ∧
      (32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4 →
        ∃ (M : ℕ) (η : ℝ) (T : ℝ → ℕ → ℂ) (L : ℂ), 0 < η ∧
          IsL53Table n0 a0 αG b0 0 (-1 / 4) (1 / 4) r η cc T ∧
          ‖((K : ℂ) ^ j)⁻¹ * phase1Main (thetaG0 n0 a0 αG b0) R s j c₀ r -
              (L + cubicEndpointsApprox K j M (8 ^ r * c₀) T)‖ ≤ B * ε * (1 / 2) + ξ / 2) := by
  have hG : Continuous (thetaG0 n0 a0 αG b0) := by
    unfold thetaG0; exact thetaSum_affine_continuous _ _ _ _
  obtain ⟨K, hlen, h4, hmain⟩ := phase1_stop_main_error (thetaG0 n0 a0 αG b0) hG B hB Λ c₀ R s j r
    hΛ hc hrR hN hcN
  refine ⟨K, hlen, h4, fun hΛ' => ?_⟩
  obtain ⟨M, hM1, hM, hM4⟩ := phase1_M_choice K j ε hε0 hε1 h4 hΛ'
  obtain ⟨η, δ, hη, hδ, hηδ⟩ := phase1_eta_delta_choice
    (cubicEndpointsWeight K j M (8 ^ r * c₀)) ξ (cubicEndpointsWeight_nonneg _ _ _ _) hξ
  obtain ⟨T, hTT, hacc⟩ := phase1_table_family_neg_l53' n0 hn0 a0 αG b0 0 hα r (-1 / 4) (1 / 4)
    (by norm_num) η hη cc
  have hKp : (0 : ℝ) < K := by exact_mod_cast (by omega : 0 < K)
  have hs : 0 < schedLens (phase1State a0 αG b0 r) n0 0 := by simpa [schedLens] using (by omega : 0 < n0)
  obtain ⟨L, hL⟩ := phase1_L_exists_edge n0 a0 αG b0 r 0 K j (8 ^ r * c₀) (-1 / 4) (1 / 4)
    (by norm_num) (fun l hl => absurd hl (Nat.not_lt_zero _)) hKp hs δ hδ
  refine ⟨M, η, T, L, hη, hTT, ?_⟩
  have := hmain ε hε0 hε1 M hM1 hM hM4 η δ T L
    (fun l _ => by rw [norm_sub_rev]; simpa using hacc 0 l)
    (fun l _ => by rw [norm_sub_rev]; simpa using hacc (K : ℝ) l) hL
  linarith

/-- **Level-0 edge for `αG < 0` with near-evaluator tables and leads.** -/
theorem phase1_edge0_theta_l53_neg (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 : ℝ) (hα : αG < 0) (B : ℝ)
    (hB : ∀ x, ‖thetaG0 n0 a0 αG b0 x‖ ≤ B) (Λ c : ℝ) (R j : ℕ) (hΛ : 96 ≤ Λ) (hc : 0 ≤ c)
    (hN : Λ ≤ (2 : ℝ) ^ R) (hcN : c * ((2 : ℝ) ^ R) ^ 2 ≤ 2 / Λ)
    (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1)) (hξ : 0 < ξ) (cc : ℕ) :
    ∃ K : ℕ, 2 ^ R = K + 1 ∧ 4 ≤ K ∧
      (32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4 →
        ∃ (M : ℕ) (η : ℝ) (T₁ T₃ : ℝ → ℕ → ℂ) (L₁ L₃ : ℂ), 0 < η ∧
          IsL53Table n0 a0 αG b0 0 (-1 / 2) (-1 / 4) 0 η cc T₁ ∧
          IsL53Table n0 a0 αG b0 0 (1 / 4) (1 / 2) 0 η cc T₃ ∧
          ‖((K : ℂ) ^ j)⁻¹ * phase1Edge (thetaG0 n0 a0 αG b0) R 1 j c 0 -
              ((L₁ + cubicEndpointsApprox K j M c T₁) +
                (L₃ + cubicEndpointsApprox K j M c T₃))‖ ≤ 2 * (B * ε * (1 / 4)) + ξ) := by
  have hG : Continuous (thetaG0 n0 a0 αG b0) := by
    unfold thetaG0; exact thetaSum_affine_continuous _ _ _ _
  obtain ⟨K, hlen, h4, hmain⟩ := phase1_edge0_error (thetaG0 n0 a0 αG b0) hG B hB Λ c R j hΛ hc hN hcN
  refine ⟨K, hlen, h4, fun hΛ' => ?_⟩
  obtain ⟨M, hM1, hM, hM4⟩ := phase1_M_choice K j ε hε0 hε1 h4 hΛ'
  obtain ⟨η, δ, hη, hδ, hηδ⟩ := phase1_eta_delta_choice
    (cubicEndpointsWeight K j M c) ξ (cubicEndpointsWeight_nonneg _ _ _ _) hξ
  obtain ⟨T₁, hT1, hacc1⟩ := phase1_table_family_neg_l53' n0 hn0 a0 αG b0 0 hα 0
    (-1 / 2) (-1 / 4) (by norm_num) η hη cc
  obtain ⟨T₃, hT3, hacc3⟩ := phase1_table_family_neg_l53' n0 hn0 a0 αG b0 0 hα 0
    (1 / 4) (1 / 2) (by norm_num) η hη cc
  have hKp : (0 : ℝ) < K := by exact_mod_cast (by omega : 0 < K)
  have hs : 0 < schedLens (phase1State a0 αG b0 0) n0 0 := by
    simpa [schedLens] using (by omega : 0 < n0)
  obtain ⟨L₁, hL1⟩ := phase1_L_exists_edge n0 a0 αG b0 0 0 K j c (-1 / 2) (-1 / 4)
    (by norm_num) (fun l hl => absurd hl (Nat.not_lt_zero _)) hKp hs δ hδ
  obtain ⟨L₃, hL3⟩ := phase1_L_exists_edge n0 a0 αG b0 0 0 K j c (1 / 4) (1 / 2)
    (by norm_num) (fun l hl => absurd hl (Nat.not_lt_zero _)) hKp hs δ hδ
  refine ⟨M, η, T₁, T₃, L₁, L₃, hη, hT1, hT3, ?_⟩
  have := hmain ε hε0 hε1 M hM1 hM hM4 η δ T₁ T₃ L₁ L₃
    (fun l _ => by rw [norm_sub_rev]; simpa using hacc1 0 l)
    (fun l _ => by rw [norm_sub_rev]; simpa using hacc1 (K : ℝ) l) hL1
    (fun l _ => by rw [norm_sub_rev]; simpa using hacc3 0 l)
    (fun l _ => by rw [norm_sub_rev]; simpa using hacc3 (K : ℝ) l) hL3
  linarith

end ThreeTen
end DirichletDivisor
