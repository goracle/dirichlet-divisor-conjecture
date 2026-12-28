module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Bridge
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Exists
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Piece
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Params
public import DirichletDivisor.FrequencyLocalized.QuadPhase1Hand
public import DirichletDivisor.FrequencyLocalized.QuadPhase1TableForm

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1, stop level with `N_r ≥ Λ` (WP5 part (b))

At the stop level `r` of `phase1_stop_exists` either `N_r < Λ` (boundary stop,
`CubicPhase1Stop2`) or `N_r ≥ Λ` and `c_r N_r² ≤ 2/Λ`.  In the second case Euler–Maclaurin applies
exactly as at a level: `cubic_phase1_piece` on `[-1/4, 1/4]` gives the same lead + endpoint
form with error `B ε /2 + η·w + δ`, provided `Λ ≥ 96` (so that `2/Λ ≤ 1/48`).
-/

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_stop_len_cond (Λ c₀ : ℝ) (R s r : ℕ) (hΛ : 96 ≤ Λ) (hc : 0 ≤ c₀) (hrR : r ≤ R)
    (hN : Λ ≤ phase1N (((2 ^ R * s : ℕ)) : ℝ) r)
    (hcN : phase1c c₀ r * phase1N (((2 ^ R * s : ℕ)) : ℝ) r ^ 2 ≤ 2 / Λ) :
    ∃ K : ℕ, 2 ^ (R - r) * s = K + 1 ∧ 4 ≤ K ∧ |8 ^ r * c₀| * (K : ℝ) ^ 2 ≤ 1 / 48 := by
  have hNe := phase1N_eq_len R s r hrR
  have hge : (96 : ℝ) ≤ ((2 ^ (R - r) * s : ℕ) : ℝ) := by rw [← hNe]; linarith
  have hpos : 1 ≤ 2 ^ (R - r) * s := by
    have : (1 : ℝ) ≤ ((2 ^ (R - r) * s : ℕ) : ℝ) := by linarith
    exact_mod_cast this
  obtain ⟨K, hK⟩ : ∃ K, 2 ^ (R - r) * s = K + 1 := ⟨2 ^ (R - r) * s - 1, by omega⟩
  have hKN : (K : ℝ) + 1 = phase1N (((2 ^ R * s : ℕ)) : ℝ) r := by
    rw [hNe, hK]; push_cast; ring
  have hK4 : 4 ≤ K := by
    have : (96 : ℝ) ≤ (K : ℝ) + 1 := by rw [hKN]; linarith
    have : (95 : ℝ) ≤ K := by linarith
    exact_mod_cast (show 4 ≤ K by
      have : (4 : ℝ) ≤ K := by linarith
      exact_mod_cast this)
  refine ⟨K, hK, hK4, ?_⟩
  have hc' : 0 ≤ 8 ^ r * c₀ := by positivity
  rw [abs_of_nonneg hc']
  have hKle : (K : ℝ) ≤ phase1N (((2 ^ R * s : ℕ)) : ℝ) r := by rw [← hKN]; linarith
  have h1 : (K : ℝ) ^ 2 ≤ phase1N (((2 ^ R * s : ℕ)) : ℝ) r ^ 2 :=
    pow_le_pow_left₀ (by positivity) hKle 2
  have h2 : 2 / Λ ≤ 1 / 48 := by
    rw [div_le_div_iff₀ (by linarith) (by norm_num)]; linarith
  unfold phase1c at hcN
  calc 8 ^ r * c₀ * (K : ℝ) ^ 2 ≤ 8 ^ r * c₀ * phase1N (((2 ^ R * s : ℕ)) : ℝ) r ^ 2 :=
        mul_le_mul_of_nonneg_left h1 hc'
    _ ≤ 2 / Λ := hcN
    _ ≤ 1 / 48 := h2

/-- **Stop level `r` with `N_r ≥ Λ`, EM form.** -/
theorem phase1_stop_main_error (G₀ : ℝ → ℂ) (hG : Continuous G₀) (B : ℝ)
    (hB : ∀ x, ‖G₀ x‖ ≤ B) (Λ c₀ : ℝ) (R s j r : ℕ) (hΛ : 96 ≤ Λ) (hc : 0 ≤ c₀) (hrR : r ≤ R)
    (hN : Λ ≤ phase1N (((2 ^ R * s : ℕ)) : ℝ) r)
    (hcN : phase1c c₀ r * phase1N (((2 ^ R * s : ℕ)) : ℝ) r ^ 2 ≤ 2 / Λ) :
    ∃ K : ℕ, 2 ^ (R - r) * s = K + 1 ∧ 4 ≤ K ∧
      ∀ (ε : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1)) (M : ℕ) (hM1 : 1 ≤ M)
        (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ)) (hΛ' : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4)
        (η δ : ℝ) (T : ℝ → ℕ → ℂ) (L : ℂ)
        (hT0 : ∀ l ≤ 2 * M, ‖T 0 l - l53G (phase1G G₀ r) l 0 (-1 / 4) (1 / 4)‖ ≤ η)
        (hTK : ∀ l ≤ 2 * M, ‖T (K : ℝ) l - l53G (phase1G G₀ r) l (K : ℝ) (-1 / 4) (1 / 4)‖ ≤ η)
        (hL : ‖L - ∫ x in (-1 / 4 : ℝ)..(1 / 4), phase1G G₀ r x *
          (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x (8 ^ r * c₀) y)‖ ≤ δ),
        ‖((K : ℂ) ^ j)⁻¹ * phase1Main G₀ R s j c₀ r -
            (L + cubicEndpointsApprox K j M (8 ^ r * c₀) T)‖ ≤
          B * ε * (1 / 2) + η * cubicEndpointsWeight K j M (8 ^ r * c₀) + δ := by
  obtain ⟨K, hlen, h4, hcK⟩ := phase1_stop_len_cond Λ c₀ R s r hΛ hc hrR hN hcN
  refine ⟨K, hlen, h4, fun ε hε0 hε1 M hM1 hM hΛ' η δ T L hT0 hTK hL => ?_⟩
  have := cubic_phase1_piece (phase1G G₀ r) (phase1G_continuous G₀ hG r) B
    (fun x _ => phase1G_norm_le G₀ B hB r x) K j h4 (8 ^ r * c₀) hcK hε0 hε1 hM1 hM hΛ'
    (u := -1 / 4) (v := 1 / 4) (by norm_num [abs_of_pos, abs_neg]) (by norm_num [abs_of_pos])
    η δ T L hT0 hTK hL
  have e : |(1 / 4 : ℝ) - -1 / 4| = 1 / 2 := by norm_num [abs_of_pos]
  rw [e] at this
  unfold phase1Main
  rw [hlen]
  exact this

/-- **Stop level (`N_r ≥ Λ`) for the theta sum with near-evaluator tables.**  There are `K`, a table
`T` of explicit `nearTotal` sums (data exposed through `phase1_table_family`) and a lead value `L`
such that, once `Λ`-largeness holds, `K^{-j} phase1Main r` is within `Bε/2 + ξ/2` of
`L + cubicEndpointsApprox`. -/
theorem phase1_stop_theta_near (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 : ℝ) (hα : 0 < αG) (B : ℝ)
    (hB : ∀ x, ‖thetaG0 n0 a0 αG b0 x‖ ≤ B) (Λ c₀ : ℝ) (R s j r : ℕ) (hΛ : 96 ≤ Λ) (hc : 0 ≤ c₀)
    (hrR : r ≤ R) (hN : Λ ≤ phase1N (((2 ^ R * s : ℕ)) : ℝ) r)
    (hcN : phase1c c₀ r * phase1N (((2 ^ R * s : ℕ)) : ℝ) r ^ 2 ≤ 2 / Λ)
    (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1)) (hξ : 0 < ξ) (cc : ℕ) :
    ∃ K : ℕ, 2 ^ (R - r) * s = K + 1 ∧ 4 ≤ K ∧
      (32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4 →
        ∃ (M : ℕ) (T : ℝ → ℕ → ℂ) (L : ℂ),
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
  obtain ⟨T, -, -, -, -, -, -, -, hacc⟩ := phase1_table_family n0 hn0 a0 αG b0 0 hα r (-1 / 4) (1 / 4)
    (by norm_num) η hη cc
  have hKp : (0 : ℝ) < K := by exact_mod_cast (by omega : 0 < K)
  have hs : 0 < schedLens (phase1State a0 αG b0 r) n0 0 := by simpa [schedLens] using (by omega : 0 < n0)
  obtain ⟨L, hL⟩ := phase1_L_exists_edge n0 a0 αG b0 r 0 K j (8 ^ r * c₀) (-1 / 4) (1 / 4)
    (by norm_num) (fun l hl => absurd hl (Nat.not_lt_zero _)) hKp hs δ hδ
  refine ⟨M, T, L, ?_⟩
  have := hmain ε hε0 hε1 M hM1 hM hM4 η δ T L
    (fun l _ => by rw [norm_sub_rev]; simpa using hacc 0 l)
    (fun l _ => by rw [norm_sub_rev]; simpa using hacc (K : ℝ) l) hL
  linarith

end ThreeTen
end DirichletDivisor
