module

public import DirichletDivisor.FrequencyLocalized.QuadPhase1Hand
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Total

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1 evaluator data exists at every accuracy (WP4, accuracy part)

For the theta sum `G₀ = thetaG0 n0 a0 αG b0` and any per-level lengths `Kc` and accuracies, there are
tables `T, Te₁, Te₃` and lead values `L, Le₁, Le₃` meeting every accuracy hypothesis of
`phase1_total_explicit`.  (Tables as exact moment functions; the lead values from
`phase1_L_exists_mid/_edge` at depth `0`.)  Costs of producing them are accounted elsewhere.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_data_exists (n0 : ℕ) (hn0 : 0 < n0) (a0 αG b0 : ℝ) (j : ℕ) (c₀ : ℝ) (r : ℕ)
    (Kc Mf Me : ℕ → ℕ) (ηf δf ηe δe : ℕ → ℝ)
    (hK : ∀ i ≤ r, 4 ≤ Kc i) (hpos : ∀ i ≤ r, 0 < ηf i ∧ 0 < δf i ∧ 0 < ηe i ∧ 0 < δe i) :
    ∃ (T Te₁ Te₃ : ℕ → ℝ → ℕ → ℂ) (L Le₁ Le₃ : ℕ → ℂ),
      (∀ i < r, ∀ l ≤ 2 * Mf i,
        ‖T i 0 l - l53G (fun y => phase1G (thetaG0 n0 a0 αG b0) i (y - 1 / 2)) l 0 (1 / 4) (3 / 4)‖
          ≤ ηf i) ∧
      (∀ i < r, ∀ l ≤ 2 * Mf i,
        ‖T i (Kc i : ℝ) l -
          l53G (fun y => phase1G (thetaG0 n0 a0 αG b0) i (y - 1 / 2)) l (Kc i : ℝ) (1 / 4) (3 / 4)‖
          ≤ ηf i) ∧
      (∀ i < r, ‖L i - ∫ x in (1 / 4 : ℝ)..(3 / 4), phase1G (thetaG0 n0 a0 αG b0) i (x - 1 / 2) *
        (∫ y in (0 : ℝ)..(Kc i : ℝ), cubicIntegrand (Kc i) j x (8 ^ i * c₀) y)‖ ≤ δf i) ∧
      (∀ i < r, ∀ l ≤ 2 * Me (i + 1),
        ‖Te₁ (i + 1) 0 l - l53G (phase1G (thetaG0 n0 a0 αG b0) (i + 1)) l 0 (-1 / 2) (-1 / 4)‖
          ≤ ηe (i + 1)) ∧
      (∀ i < r, ∀ l ≤ 2 * Me (i + 1),
        ‖Te₁ (i + 1) (Kc (i + 1) : ℝ) l -
          l53G (phase1G (thetaG0 n0 a0 αG b0) (i + 1)) l (Kc (i + 1) : ℝ) (-1 / 2) (-1 / 4)‖
          ≤ ηe (i + 1)) ∧
      (∀ i < r, ‖Le₁ (i + 1) - ∫ x in (-1 / 2 : ℝ)..(-1 / 4),
          phase1G (thetaG0 n0 a0 αG b0) (i + 1) x *
        (∫ y in (0 : ℝ)..(Kc (i + 1) : ℝ),
          cubicIntegrand (Kc (i + 1)) j x (8 ^ (i + 1) * c₀) y)‖ ≤ δe (i + 1)) ∧
      (∀ i < r, ∀ l ≤ 2 * Me (i + 1),
        ‖Te₃ (i + 1) 0 l - l53G (phase1G (thetaG0 n0 a0 αG b0) (i + 1)) l 0 (1 / 4) (1 / 2)‖
          ≤ ηe (i + 1)) ∧
      (∀ i < r, ∀ l ≤ 2 * Me (i + 1),
        ‖Te₃ (i + 1) (Kc (i + 1) : ℝ) l -
          l53G (phase1G (thetaG0 n0 a0 αG b0) (i + 1)) l (Kc (i + 1) : ℝ) (1 / 4) (1 / 2)‖
          ≤ ηe (i + 1)) ∧
      (∀ i < r, ‖Le₃ (i + 1) - ∫ x in (1 / 4 : ℝ)..(1 / 2),
          phase1G (thetaG0 n0 a0 αG b0) (i + 1) x *
        (∫ y in (0 : ℝ)..(Kc (i + 1) : ℝ),
          cubicIntegrand (Kc (i + 1)) j x (8 ^ (i + 1) * c₀) y)‖ ≤ δe (i + 1)) := by
  classical
  have hs : ∀ (a : ℝ) (i : ℕ), 0 < schedLens (phase1State a αG b0 i) n0 0 := by
    intro a i; simpa [schedLens] using hn0
  have hτ0 : ∀ (a : ℝ) (i : ℕ), ∀ l < 0, (schedLevel (schedStates (phase1State a αG b0 i) l)).τ'
      (schedStates (phase1State a αG b0 i) l) ≠ 0 := fun _ _ l hl => absurd hl (Nat.not_lt_zero _)
  have hKp : ∀ i ≤ r, 0 < (Kc i : ℝ) := fun i hi => by
    have := hK i hi; exact_mod_cast (by omega : 0 < Kc i)
  have hmid : ∀ i, ∃ w : ℂ, i ≤ r → ‖w - ∫ x in (1 / 4 : ℝ)..(3 / 4),
      phase1G (thetaG0 n0 a0 αG b0) i (x - 1 / 2) *
        (∫ y in (0 : ℝ)..(Kc i : ℝ), cubicIntegrand (Kc i) j x (8 ^ i * c₀) y)‖ ≤ δf i := by
    intro i
    by_cases hi : i ≤ r
    · obtain ⟨w, hw⟩ := phase1_L_exists_mid n0 a0 αG b0 i 0 (Kc i) j (8 ^ i * c₀) (hτ0 _ _)
        (hKp i hi) (hs _ _) (δf i) (hpos i hi).2.1
      exact ⟨w, fun _ => hw⟩
    · exact ⟨0, fun h => absurd h hi⟩
  have hed : ∀ (u v : ℝ), u ≤ v → ∀ i, ∃ w : ℂ, i ≤ r → ‖w - ∫ x in u..v,
      phase1G (thetaG0 n0 a0 αG b0) i x *
        (∫ y in (0 : ℝ)..(Kc i : ℝ), cubicIntegrand (Kc i) j x (8 ^ i * c₀) y)‖ ≤ δe i := by
    intro u v huv i
    by_cases hi : i ≤ r
    · obtain ⟨w, hw⟩ := phase1_L_exists_edge n0 a0 αG b0 i 0 (Kc i) j (8 ^ i * c₀) u v huv (hτ0 _ _)
        (hKp i hi) (hs _ _) (δe i) (hpos i hi).2.2.2
      exact ⟨w, fun _ => hw⟩
    · exact ⟨0, fun h => absurd h hi⟩
  choose L hL using hmid
  choose Le₁ hL1 using hed (-1 / 2) (-1 / 4) (by norm_num)
  choose Le₃ hL3 using hed (1 / 4) (1 / 2) (by norm_num)
  refine ⟨fun i y l => l53G (fun y => phase1G (thetaG0 n0 a0 αG b0) i (y - 1 / 2)) l y (1 / 4) (3 / 4),
    fun i y l => l53G (phase1G (thetaG0 n0 a0 αG b0) i) l y (-1 / 2) (-1 / 4),
    fun i y l => l53G (phase1G (thetaG0 n0 a0 αG b0) i) l y (1 / 4) (1 / 2), L, Le₁, Le₃,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i hi l _; simpa using (hpos i hi.le).1.le
  · intro i hi l _; simpa using (hpos i hi.le).1.le
  · intro i hi; exact hL i hi.le
  · intro i hi l _; simpa using (hpos (i + 1) hi).2.2.1.le
  · intro i hi l _; simpa using (hpos (i + 1) hi).2.2.1.le
  · intro i hi; exact hL1 (i + 1) hi
  · intro i hi l _; simpa using (hpos (i + 1) hi).2.2.1.le
  · intro i hi l _; simpa using (hpos (i + 1) hi).2.2.1.le
  · intro i hi; exact hL3 (i + 1) hi

/-- **Phase 1 total error for the theta sum, accuracy statement.**  Every hypothesis of
`phase1_total_explicit` about evaluator data is discharged: there are evaluator values (tables and lead
values) at every level for which the total error bound holds. -/
theorem phase1_total_theta (n0 : ℕ) (hn0 : 0 < n0) (a0 αG b0 : ℝ) (B : ℝ)
    (hB : ∀ x, ‖thetaG0 n0 a0 αG b0 x‖ ≤ B) (Λ c₀ : ℝ) (R s j : ℕ) (hΛ : 48 ≤ Λ) (hc : 0 ≤ c₀)
    (m : ℕ)
    (hmin : ∀ i < m, ¬(phase1N (((2 ^ R * s : ℕ)) : ℝ) i < Λ ∨
      1 / Λ < phase1c c₀ i * phase1N (((2 ^ R * s : ℕ)) : ℝ) i ^ 2))
    (r : ℕ) (hrm : r < m) (hrR : r ≤ R) (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    (hξ : 0 < ξ)
    (hlarge : ∀ i ≤ r, ∀ K : ℕ, 2 ^ (R - i) * s = K + 1 →
      32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4) :
    ∃ (Kc Mf Me : ℕ → ℕ) (T Te₁ Te₃ : ℕ → ℝ → ℕ → ℂ) (L Le₁ Le₃ : ℕ → ℂ),
      (∀ i ≤ r, 2 ^ (R - i) * s = Kc i + 1 ∧ 4 ≤ Kc i) ∧
      ‖phase1Main (thetaG0 n0 a0 αG b0) R s j c₀ 0 -
          2 ^ (r * j) * phase1Main (thetaG0 n0 a0 αG b0) R s j c₀ r -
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
  have hG : Continuous (thetaG0 n0 a0 αG b0) := by
    unfold thetaG0; exact thetaSum_affine_continuous _ _ _ _
  obtain ⟨Kc, Mf, Me, ηf, δf, ηe, δe, hK, hpos, hveq, hmain⟩ :=
    phase1_total_explicit (thetaG0 n0 a0 αG b0) hG B hB Λ c₀ R s j hΛ hc m hmin r hrm hrR ε ξ hε0 hε1
      hξ hlarge
  obtain ⟨T, Te₁, Te₃, L, Le₁, Le₃, h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ :=
    phase1_data_exists n0 hn0 a0 αG b0 j c₀ r Kc Mf Me ηf δf ηe δe (fun i hi => (hK i hi).2) hpos
  exact ⟨Kc, Mf, Me, T, Te₁, Te₃, L, Le₁, Le₃, hK,
    hmain T Te₁ Te₃ L Le₁ Le₃ h1 h2 h3 h4 h5 h6 h7 h8 h9⟩

end ThreeTen
end DirichletDivisor
