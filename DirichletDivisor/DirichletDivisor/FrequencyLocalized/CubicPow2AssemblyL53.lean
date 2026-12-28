module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1StopL53

@[expose] public section

set_option linter.style.whitespace false

/-!
# Power-of-two cubic sum, assembled with leaf-list tables (risk R8)

`cubic_pow2_assembly_l53` is `cubic_pow2_assembly` with every table (levels, stop, level-0 edge)
exhibited as a leaf-list Lemma 5.3 evaluator (`IsL53Table`), so the table cost is polylog.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem cubic_pow2_assembly_l53 (R j : ℕ) (hR : 1 ≤ R) (a b c : ℝ) (B : ℝ)
    (hB : ∀ x, ‖thetaG0 (2 ^ R) a (-1) b x‖ ≤ B) (Λ : ℝ) (hΛ : 192 ≤ Λ) (hc : 0 ≤ c)
    (hN0 : Λ ≤ (2 : ℝ) ^ R) (h0 : c * ((2 : ℝ) ^ R) ^ 2 ≤ 1 / Λ)
    (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1)) (hξ : 0 < ξ) (cc : ℕ)
    (hlarge : ∀ K : ℕ, Λ / 2 ≤ (K : ℝ) + 1 → 32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4) :
    ∃ m ≤ R, ∃ (Kc Mf Me : ℕ → ℕ) (ηf ηe : ℕ → ℝ) (T Te₁ Te₃ : ℕ → ℝ → ℕ → ℂ) (L Le₁ Le₃ : ℕ → ℂ)
      (K0 M0 Ms : ℕ) (η0 ηs : ℝ) (T₁ T₃ Ts : ℝ → ℕ → ℂ) (L₁ L₃ Ls : ℂ),
      (∀ i ≤ m, 2 ^ (R - i) = Kc i + 1) ∧ 2 ^ R = K0 + 1 ∧
      (∀ i ≤ m, 0 < ηf i ∧ 0 < ηe i) ∧ 0 < η0 ∧ 0 < ηs ∧
      (∀ i ≤ m,
        IsL53Table (2 ^ R) a (-1) b (1 / 2) (1 / 4) (3 / 4) i (ηf i) cc (T i) ∧
        IsL53Table (2 ^ R) a (-1) b 0 (-1 / 2) (-1 / 4) i (ηe i) cc (Te₁ i) ∧
        IsL53Table (2 ^ R) a (-1) b 0 (1 / 4) (1 / 2) i (ηe i) cc (Te₃ i)) ∧
      IsL53Table (2 ^ R) a (-1) b 0 (-1 / 4) (1 / 4) m ηs cc Ts ∧
      IsL53Table (2 ^ R) a (-1) b 0 (-1 / 2) (-1 / 4) 0 η0 cc T₁ ∧
      IsL53Table (2 ^ R) a (-1) b 0 (1 / 4) (1 / 2) 0 η0 cc T₃ ∧
      ‖cubicSumW (2 ^ R) j a b c -
          (((K0 : ℂ) ^ j * ((L₁ + cubicEndpointsApprox K0 j M0 c T₁) +
              (L₃ + cubicEndpointsApprox K0 j M0 c T₃))) +
            (2 ^ (m * j) * ((Kc m : ℂ) ^ j * (Ls + cubicEndpointsApprox (Kc m) j Ms (8 ^ m * c) Ts)) +
              ∑ i ∈ Finset.range m, 2 ^ (i * j) *
                (2 ^ j * (((Kc (i + 1) : ℝ) : ℂ) ^ j *
                    ((Le₁ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                        (8 ^ (i + 1) * c) (Te₁ (i + 1))) +
                      (Le₃ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                        (8 ^ (i + 1) * c) (Te₃ (i + 1))))) -
                  ((Kc i : ℝ) : ℂ) ^ j *
                    (L i + cubicEndpointsApprox (Kc i) j (Mf i) (8 ^ i * c) (T i)))))‖ ≤
        (K0 : ℝ) ^ j * (2 * (B * ε * (1 / 4)) + ξ) +
          (2 ^ (m * j) * ((Kc m : ℝ) ^ j * (B * ε * (1 / 2) + ξ / 2)) +
            ∑ i ∈ Finset.range m, 2 ^ (i * j) *
              (2 ^ j * ((Kc (i + 1) : ℝ) ^ j * (2 * (B * ε * (1 / 4)) + ξ)) +
                (Kc i : ℝ) ^ j * (B * ε * (1 / 2) + ξ / 2))) := by
  have hΛ0 : 0 < Λ := by linarith
  have hn0 : 2 ≤ 2 ^ R := by
    calc 2 = 2 ^ 1 := by norm_num
      _ ≤ 2 ^ R := Nat.pow_le_pow_right (by norm_num) hR
  obtain ⟨m, hmR, hmin, hNm, hcm⟩ := phase1_dispatch_half Λ c R hΛ hc hN0 h0
  have hdiv : (2 : ℝ) / Λ ≤ 2 / (Λ / 2) := by
    rw [div_le_div_iff₀ hΛ0 (by linarith)]; nlinarith
  have hNm' : Λ / 2 ≤ ((2 ^ (R - m) * 1 : ℕ) : ℝ) := by
    rw [← phase1N_eq_len R 1 m hmR]; exact hNm
  have hN_i : ∀ i ≤ m, ∀ K : ℕ, 2 ^ (R - i) * 1 = K + 1 → Λ / 2 ≤ (K : ℝ) + 1 := by
    intro i hi K hK
    have hmono : ((2 ^ (R - m) * 1 : ℕ) : ℝ) ≤ ((2 ^ (R - i) * 1 : ℕ) : ℝ) := by
      exact_mod_cast Nat.mul_le_mul_right 1 (Nat.pow_le_pow_right (by norm_num) (by omega))
    rw [hK] at hmono
    have hNm'' := hNm'
    push_cast at hmono hNm''
    linarith
  -- totals over the levels `i < m`, with the stop level an ordinary EM level
  obtain ⟨Kc, Mf, Me, ηf, ηe, T, Te₁, Te₃, L, Le₁, Le₃, fl0, fl1, fl2, nl0, nl1, nl2, hKc, hηp,
    hTf, hTf1, hTf3, hBf0, hBf1, hBf3, htot⟩ :=
    phase1_total_theta_l53_neg (2 ^ R) hn0 a (-1) b (by norm_num) B hB (Λ / 2) c R 1 j
      (by linarith) hc (m + 1) hmin m (by omega) hmR ε ξ hε0 hε1 hξ cc
      (fun i hi K hK => hlarge K (hN_i i hi K hK))
  -- stop term
  have hcm' : phase1c c m * phase1N (((2 ^ R * 1 : ℕ)) : ℝ) m ^ 2 ≤ 2 / (Λ / 2) := hcm.trans hdiv
  obtain ⟨Ks, hlens, h4s, hms⟩ := phase1_stop_theta_l53_neg (2 ^ R) hn0 a (-1) b (by norm_num) B hB
    (Λ / 2) c R 1 j m (by linarith) hc hmR hNm hcm' ε ξ hε0 hε1 hξ cc
  have hKcm := (hKc m le_rfl)
  have hKeq : Ks = Kc m := by omega
  subst hKeq
  obtain ⟨Ms, ηs, Ts, Ls, hηs, hTs, hstop⟩ := hms (hlarge (Kc m) (hN_i m le_rfl (Kc m) hlens))
  -- level-0 edge
  have hN0' : Λ / 2 ≤ (2 : ℝ) ^ R := by linarith
  have hc0 : c * ((2 : ℝ) ^ R) ^ 2 ≤ 2 / (Λ / 2) := by
    refine h0.trans ?_
    rw [div_le_div_iff₀ hΛ0 (by linarith)]; nlinarith
  obtain ⟨K0, hK0, h40, hedge⟩ := phase1_edge0_theta_l53_neg (2 ^ R) hn0 a (-1) b (by norm_num) B hB
    (Λ / 2) c R j (by linarith) hc hN0' hc0 ε ξ hε0 hε1 hξ cc
  obtain ⟨M0, η0, T₁, T₃, L₁, L₃, hη0, hT1, hT3, hedge'⟩ := hedge (hlarge K0 (by
    have : ((2 ^ R : ℕ) : ℝ) = (K0 : ℝ) + 1 := by exact_mod_cast hK0
    push_cast at this; linarith))
  refine ⟨m, hmR, Kc, Mf, Me, ηf, ηe, T, Te₁, Te₃, L, Le₁, Le₃, K0, M0, Ms, η0, ηs, T₁, T₃, Ts,
    L₁, L₃, Ls, fun i hi => by simpa using (hKc i hi).1, hK0, hηp, hη0, hηs,
    (fun i hi => ⟨⟨fl0 i, nl0 i, hTf i, hBf0 i hi⟩, ⟨fl1 i, nl1 i, hTf1 i, hBf1 i hi⟩,
      ⟨fl2 i, nl2 i, hTf3 i, hBf3 i hi⟩⟩), hTs, hT1, hT3, ?_⟩
  set G0 := thetaG0 (2 ^ R) a (-1) b with hG0
  have hK0pos : (0 : ℝ) < (K0 : ℝ) := by exact_mod_cast (by omega : 0 < K0)
  have hKspos : (0 : ℝ) < (Kc m : ℝ) := by exact_mod_cast (by omega : 0 < Kc m)
  have e1 := norm_unnormalize (K0 : ℝ) hK0pos j _ _ _ (by simpa using hedge')
  have e2 := norm_unnormalize (Kc m : ℝ) hKspos j _ _ _ (by simpa using hstop)
  rw [cubicSumW_eq_phase1_zero R j a b c]
  have h2n : ‖(2 : ℂ) ^ (m * j)‖ = 2 ^ (m * j) := by simp
  have key : phase1Edge G0 R 1 j c 0 + phase1Main G0 R 1 j c 0 -
      (((K0 : ℂ) ^ j * ((L₁ + cubicEndpointsApprox K0 j M0 c T₁) +
              (L₃ + cubicEndpointsApprox K0 j M0 c T₃))) +
            (2 ^ (m * j) * ((Kc m : ℂ) ^ j * (Ls + cubicEndpointsApprox (Kc m) j Ms (8 ^ m * c) Ts)) +
              ∑ i ∈ Finset.range m, 2 ^ (i * j) *
                (2 ^ j * (((Kc (i + 1) : ℝ) : ℂ) ^ j *
                    ((Le₁ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                        (8 ^ (i + 1) * c) (Te₁ (i + 1))) +
                      (Le₃ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                        (8 ^ (i + 1) * c) (Te₃ (i + 1))))) -
                  ((Kc i : ℝ) : ℂ) ^ j *
                    (L i + cubicEndpointsApprox (Kc i) j (Mf i) (8 ^ i * c) (T i))))) =
      (phase1Edge G0 R 1 j c 0 - (K0 : ℂ) ^ j * ((L₁ + cubicEndpointsApprox K0 j M0 c T₁) +
              (L₃ + cubicEndpointsApprox K0 j M0 c T₃))) +
      ((phase1Main G0 R 1 j c 0 - 2 ^ (m * j) * phase1Main G0 R 1 j c m -
          ∑ i ∈ Finset.range m, 2 ^ (i * j) *
                (2 ^ j * (((Kc (i + 1) : ℝ) : ℂ) ^ j *
                    ((Le₁ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                        (8 ^ (i + 1) * c) (Te₁ (i + 1))) +
                      (Le₃ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                        (8 ^ (i + 1) * c) (Te₃ (i + 1))))) -
                  ((Kc i : ℝ) : ℂ) ^ j *
                    (L i + cubicEndpointsApprox (Kc i) j (Mf i) (8 ^ i * c) (T i))) ) +
        2 ^ (m * j) * (phase1Main G0 R 1 j c m - (Kc m : ℂ) ^ j *
          (Ls + cubicEndpointsApprox (Kc m) j Ms (8 ^ m * c) Ts))) := by
    ring
  rw [key]
  refine (norm_add_le _ _).trans ?_
  have hmul : ‖(2 : ℂ) ^ (m * j) * (phase1Main G0 R 1 j c m - (Kc m : ℂ) ^ j *
          (Ls + cubicEndpointsApprox (Kc m) j Ms (8 ^ m * c) Ts))‖ ≤
        2 ^ (m * j) * ((Kc m : ℝ) ^ j * (B * ε * (1 / 2) + ξ / 2)) := by
    rw [norm_mul, h2n]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    simpa using e2
  have h1 : ‖phase1Edge G0 R 1 j c 0 - (K0 : ℂ) ^ j * ((L₁ + cubicEndpointsApprox K0 j M0 c T₁) +
              (L₃ + cubicEndpointsApprox K0 j M0 c T₃))‖ ≤ (K0 : ℝ) ^ j * (2 * (B * ε * (1 / 4)) + ξ) := by
    simpa using e1
  have h3 := htot
  have h4 := norm_add_le ((phase1Main G0 R 1 j c 0 - 2 ^ (m * j) * phase1Main G0 R 1 j c m -
          ∑ i ∈ Finset.range m, 2 ^ (i * j) *
                (2 ^ j * (((Kc (i + 1) : ℝ) : ℂ) ^ j *
                    ((Le₁ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                        (8 ^ (i + 1) * c) (Te₁ (i + 1))) +
                      (Le₃ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                        (8 ^ (i + 1) * c) (Te₃ (i + 1))))) -
                  ((Kc i : ℝ) : ℂ) ^ j *
                    (L i + cubicEndpointsApprox (Kc i) j (Mf i) (8 ^ i * c) (T i))) ))
    (2 ^ (m * j) * (phase1Main G0 R 1 j c m - (Kc m : ℂ) ^ j *
          (Ls + cubicEndpointsApprox (Kc m) j Ms (8 ^ m * c) Ts))
    )
  linarith [h1, h3, hmul, h4]

end ThreeTen
end DirichletDivisor
