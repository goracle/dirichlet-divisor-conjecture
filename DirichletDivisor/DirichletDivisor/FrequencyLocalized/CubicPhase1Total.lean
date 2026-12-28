module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Params
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Bridge

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1, all levels: explicit parameters and the total error

`phase1_total_explicit` chooses, for every level `i ≤ r`, the sum length `K_i`, the Taylor degrees
`M` and the accuracies `η, δ` explicitly (via `phase1_level_four_explicit` and
`phase1_level_edge_explicit`), and gives the total error of `phase1_total_normalized` when the
evaluator families (tables `T`, lead values `L`) meet those accuracies at every level.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_total_explicit (G₀ : ℝ → ℂ) (hG : Continuous G₀) (B : ℝ)
    (hB : ∀ x, ‖G₀ x‖ ≤ B) (Λ c₀ : ℝ) (R s j : ℕ) (hΛ : 48 ≤ Λ) (hc : 0 ≤ c₀) (m : ℕ)
    (hmin : ∀ i < m, ¬(phase1N (((2 ^ R * s : ℕ)) : ℝ) i < Λ ∨
      1 / Λ < phase1c c₀ i * phase1N (((2 ^ R * s : ℕ)) : ℝ) i ^ 2))
    (r : ℕ) (hrm : r < m) (hrR : r ≤ R) (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    (hξ : 0 < ξ)
    (hlarge : ∀ i ≤ r, ∀ K : ℕ, 2 ^ (R - i) * s = K + 1 →
      32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4) :
    ∃ (Kc Mf Me : ℕ → ℕ) (ηf δf ηe δe : ℕ → ℝ),
      (∀ i ≤ r, 2 ^ (R - i) * s = Kc i + 1 ∧ 4 ≤ Kc i) ∧
      (∀ i ≤ r, 0 < ηf i ∧ 0 < δf i ∧ 0 < ηe i ∧ 0 < δe i) ∧
      (∀ i ≤ r, Mf i = phase1MVal (Kc i) ε ∧
        ηf i = phase1EtaVal (cubicEndpointsWeight (Kc i) j (Mf i) (8 ^ i * c₀)) ξ ∧
        δf i = phase1DeltaVal ξ ∧ Me i = phase1MVal (Kc i) ε ∧
        ηe i = phase1EtaVal (cubicEndpointsWeight (Kc i) j (Me i) (8 ^ i * c₀)) ξ ∧
        δe i = phase1DeltaVal ξ) ∧
      ∀ (T Te₁ Te₃ : ℕ → ℝ → ℕ → ℂ) (L Le₁ Le₃ : ℕ → ℂ)
        (hT0 : ∀ i < r, ∀ l ≤ 2 * Mf i,
          ‖T i 0 l - l53G (fun y => phase1G G₀ i (y - 1 / 2)) l 0 (1 / 4) (3 / 4)‖ ≤ ηf i)
        (hTK : ∀ i < r, ∀ l ≤ 2 * Mf i,
          ‖T i (Kc i : ℝ) l -
            l53G (fun y => phase1G G₀ i (y - 1 / 2)) l (Kc i : ℝ) (1 / 4) (3 / 4)‖ ≤ ηf i)
        (hL : ∀ i < r, ‖L i - ∫ x in (1 / 4 : ℝ)..(3 / 4), phase1G G₀ i (x - 1 / 2) *
          (∫ y in (0 : ℝ)..(Kc i : ℝ), cubicIntegrand (Kc i) j x (8 ^ i * c₀) y)‖ ≤ δf i)
        (hT10 : ∀ i < r, ∀ l ≤ 2 * Me (i + 1),
          ‖Te₁ (i + 1) 0 l - l53G (phase1G G₀ (i + 1)) l 0 (-1 / 2) (-1 / 4)‖ ≤ ηe (i + 1))
        (hT1K : ∀ i < r, ∀ l ≤ 2 * Me (i + 1),
          ‖Te₁ (i + 1) (Kc (i + 1) : ℝ) l -
            l53G (phase1G G₀ (i + 1)) l (Kc (i + 1) : ℝ) (-1 / 2) (-1 / 4)‖ ≤ ηe (i + 1))
        (hL1 : ∀ i < r, ‖Le₁ (i + 1) - ∫ x in (-1 / 2 : ℝ)..(-1 / 4), phase1G G₀ (i + 1) x *
          (∫ y in (0 : ℝ)..(Kc (i + 1) : ℝ),
            cubicIntegrand (Kc (i + 1)) j x (8 ^ (i + 1) * c₀) y)‖ ≤ δe (i + 1))
        (hT30 : ∀ i < r, ∀ l ≤ 2 * Me (i + 1),
          ‖Te₃ (i + 1) 0 l - l53G (phase1G G₀ (i + 1)) l 0 (1 / 4) (1 / 2)‖ ≤ ηe (i + 1))
        (hT3K : ∀ i < r, ∀ l ≤ 2 * Me (i + 1),
          ‖Te₃ (i + 1) (Kc (i + 1) : ℝ) l -
            l53G (phase1G G₀ (i + 1)) l (Kc (i + 1) : ℝ) (1 / 4) (1 / 2)‖ ≤ ηe (i + 1))
        (hL3 : ∀ i < r, ‖Le₃ (i + 1) - ∫ x in (1 / 4 : ℝ)..(1 / 2), phase1G G₀ (i + 1) x *
          (∫ y in (0 : ℝ)..(Kc (i + 1) : ℝ),
            cubicIntegrand (Kc (i + 1)) j x (8 ^ (i + 1) * c₀) y)‖ ≤ δe (i + 1)),
        ‖phase1Main G₀ R s j c₀ 0 - 2 ^ (r * j) * phase1Main G₀ R s j c₀ r -
            ∑ i ∈ Finset.range r, 2 ^ (i * j) *
              (2 ^ j * (((Kc (i + 1) : ℝ) : ℂ) ^ j *
                  ((Le₁ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                      (8 ^ (i + 1) * c₀) (Te₁ (i + 1))) +
                    (Le₃ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
                      (8 ^ (i + 1) * c₀) (Te₃ (i + 1))))) -
                ((Kc i : ℝ) : ℂ) ^ j *
                  (L i + cubicEndpointsApprox (Kc i) j (Mf i) (8 ^ i * c₀) (T i)))‖ ≤
          ∑ i ∈ Finset.range r, 2 ^ (i * j) *
            (2 ^ j * ((Kc (i + 1) : ℝ) ^ j * (2 * (B * ε * (1 / 4)) + ξ)) +
              (Kc i : ℝ) ^ j * (B * ε * (1 / 2) + ξ / 2)) := by
  classical
  have hF : ∀ i, ∃ K : ℕ, ∃ M : ℕ, ∃ η δ : ℝ, 4 ≤ K ∧ (i ≤ r → 2 ^ (R - i) * s = K + 1 ∧
      0 < η ∧ 0 < δ ∧ (i < r → ∀ (T : ℝ → ℕ → ℂ) (L : ℂ)
        (hT0 : ∀ l ≤ 2 * M,
          ‖T 0 l - l53G (fun y => phase1G G₀ i (y - 1 / 2)) l 0 (1 / 4) (3 / 4)‖ ≤ η)
        (hTK : ∀ l ≤ 2 * M,
          ‖T (K : ℝ) l - l53G (fun y => phase1G G₀ i (y - 1 / 2)) l (K : ℝ) (1 / 4) (3 / 4)‖ ≤ η)
        (hL : ‖L - ∫ x in (1 / 4 : ℝ)..(3 / 4), phase1G G₀ i (x - 1 / 2) *
          (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x (8 ^ i * c₀) y)‖ ≤ δ),
        ‖((K : ℂ) ^ j)⁻¹ * phase1Four G₀ R s j c₀ i -
          (L + cubicEndpointsApprox K j M (8 ^ i * c₀) T)‖ ≤ B * ε * (1 / 2) + ξ / 2) ∧
      M = phase1MVal K ε ∧
        η = phase1EtaVal (cubicEndpointsWeight K j M (8 ^ i * c₀)) ξ ∧ δ = phase1DeltaVal ξ) := by
    intro i
    by_cases hi : i ≤ r
    · obtain ⟨K, hlen, h4, hmain⟩ := phase1_level_four_explicit G₀ hG B hB Λ c₀ R s j hΛ hc m hmin
        i (by omega) (by omega) ε ξ hε0 hε1 hξ
      obtain ⟨M, η, δ, hM, hηe, hδe, hη, hδ, hd⟩ := hmain (hlarge i hi K hlen)
      exact ⟨K, M, η, δ, h4, fun _ => ⟨hlen, hη, hδ, fun _ => hd, hM, hηe, hδe⟩⟩
    · exact ⟨4, 0, 1, 1, le_rfl, fun h => absurd h hi⟩
  have hE : ∀ i, ∃ K : ℕ, ∃ M : ℕ, ∃ η δ : ℝ, 4 ≤ K ∧ (i ≤ r → 2 ^ (R - i) * s = K + 1 ∧
      0 < η ∧ 0 < δ ∧ (1 ≤ i → ∀ (T₁ T₃ : ℝ → ℕ → ℂ) (L₁ L₃ : ℂ)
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
            (L₃ + cubicEndpointsApprox K j M (8 ^ i * c₀) T₃))‖ ≤ 2 * (B * ε * (1 / 4)) + ξ) ∧
      M = phase1MVal K ε ∧
        η = phase1EtaVal (cubicEndpointsWeight K j M (8 ^ i * c₀)) ξ ∧ δ = phase1DeltaVal ξ) := by
    intro i
    by_cases hi : i ≤ r
    · obtain ⟨K, hlen, h4, hmain⟩ := phase1_level_edge_explicit G₀ hG B hB Λ c₀ R s j hΛ hc m hmin
        i (by omega) (by omega) ε ξ hε0 hε1 hξ
      obtain ⟨M, η, δ, hM, hηe, hδe, hη, hδ, hd⟩ := hmain (hlarge i hi K hlen)
      exact ⟨K, M, η, δ, h4, fun _ => ⟨hlen, hη, hδ, fun _ => hd, hM, hηe, hδe⟩⟩
    · exact ⟨4, 0, 1, 1, le_rfl, fun h => absurd h hi⟩
  choose Kc Mf ηf δf hFd using hF
  choose Ke Me ηe δe hEd using hE
  have hKeq : ∀ i ≤ r, Ke i = Kc i := by
    intro i hi
    have h1 := ((hFd i).2 hi).1
    have h2 := ((hEd i).2 hi).1
    omega
  refine ⟨Kc, Mf, Me, ηf, δf, ηe, δe, fun i hi => ⟨((hFd i).2 hi).1, (hFd i).1⟩,
    fun i hi => ⟨((hFd i).2 hi).2.1, ((hFd i).2 hi).2.2.1, ((hEd i).2 hi).2.1,
      ((hEd i).2 hi).2.2.1⟩, fun i hi => ?_, ?_⟩
  · obtain ⟨hMf, hηf, hδf⟩ := ((hFd i).2 hi).2.2.2.2
    obtain ⟨hMe, hηe, hδe⟩ := ((hEd i).2 hi).2.2.2.2
    have hk := hKeq i hi
    rw [hk] at hMe hηe
    exact ⟨hMf, hηf, hδf, hMe, hηe, hδe⟩
  intro T Te₁ Te₃ L Le₁ Le₃ hT0 hTK hL hT10 hT1K hL1 hT30 hT3K hL3
  have hKpos : ∀ i, 0 < (Kc i : ℝ) := fun i => by
    have := (hFd i).1; exact_mod_cast (by omega : 0 < Kc i)
  have hKe : ∀ i, i ≤ r → Ke i = Kc i := hKeq
  refine phase1_total_normalized G₀ R s j c₀ hG r hrR (fun i => (Kc i : ℝ)) hKpos
    (fun i => (Le₁ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
        (8 ^ (i + 1) * c₀) (Te₁ (i + 1))) +
      (Le₃ (i + 1) + cubicEndpointsApprox (Kc (i + 1)) j (Me (i + 1))
        (8 ^ (i + 1) * c₀) (Te₃ (i + 1))))
    (fun i => L i + cubicEndpointsApprox (Kc i) j (Mf i) (8 ^ i * c₀) (T i))
    (fun _ => 2 * (B * ε * (1 / 4)) + ξ) (fun _ => B * ε * (1 / 2) + ξ / 2) ?_ ?_
  · intro i hi
    have hk := hKe (i + 1) (by omega)
    have hd := ((hEd (i + 1)).2 (by omega)).2.2.2.1 (by omega)
    rw [hk] at hd
    exact hd (Te₁ (i + 1)) (Te₃ (i + 1)) (Le₁ (i + 1)) (Le₃ (i + 1)) (hT10 i hi) (hT1K i hi)
      (hL1 i hi) (hT30 i hi) (hT3K i hi) (hL3 i hi)
  · intro i hi
    exact ((hFd i).2 (by omega)).2.2.2.1 (by omega) (T i) (L i) (hT0 i hi) (hTK i hi) (hL i hi)
      
end ThreeTen
end DirichletDivisor
