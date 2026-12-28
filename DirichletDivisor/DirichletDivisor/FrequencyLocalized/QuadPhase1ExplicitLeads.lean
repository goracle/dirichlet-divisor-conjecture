module

public import DirichletDivisor.FrequencyLocalized.QuadPhase1L53Data
public import DirichletDivisor.FrequencyLocalized.QuadPhaseAnyValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1 total error with explicit lead values (c4)

As `phase1_total_theta_l53_neg`, with the lead values `L, Le₁, Le₃` given by the explicit
`phase1LValAny` at schedule depth `0` (`phase1_L_total_explicit`, `phase1_L_explicit_mid`) instead of
the existential `phase1_data_exists`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_total_theta_explicit_neg (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 : ℝ) (hα : αG < 0) (B : ℝ)
    (hB : ∀ x, ‖thetaG0 n0 a0 αG b0 x‖ ≤ B) (Λ c₀ : ℝ) (R s j : ℕ) (hΛ : 48 ≤ Λ) (hc : 0 ≤ c₀)
    (m : ℕ)
    (hmin : ∀ i < m, ¬(phase1N (((2 ^ R * s : ℕ)) : ℝ) i < Λ ∨
      1 / Λ < phase1c c₀ i * phase1N (((2 ^ R * s : ℕ)) : ℝ) i ^ 2))
    (r : ℕ) (hrm : r < m) (hrR : r ≤ R) (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    (hξ : 0 < ξ) (cc : ℕ)
    (hlarge : ∀ i ≤ r, ∀ K : ℕ, 2 ^ (R - i) * s = K + 1 →
      32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4) :
    ∃ (Kc Mf Me : ℕ → ℕ) (ηf ηe δf δe : ℕ → ℝ) (T Te₁ Te₃ : ℕ → ℝ → ℕ → ℂ) (L Le₁ Le₃ : ℕ → ℂ)
      (fl0 fl1 fl2 : ℕ → ℝ → ℕ → List FarLeaf) (nl0 nl1 nl2 : ℕ → ℝ → ℕ → Option NearLeaf),
      (∀ i ≤ r, 2 ^ (R - i) * s = Kc i + 1 ∧ 4 ≤ Kc i) ∧
      (∀ i ≤ r, 0 < ηf i ∧ 0 < ηe i ∧ 0 < δf i ∧ 0 < δe i) ∧
      (∀ i ≤ r, Mf i = phase1MVal (Kc i) ε ∧
        ηf i = phase1EtaVal (cubicEndpointsWeight (Kc i) j (Mf i) (8 ^ i * c₀)) ξ ∧
        δf i = phase1DeltaVal ξ ∧ Me i = phase1MVal (Kc i) ε ∧
        ηe i = phase1EtaVal (cubicEndpointsWeight (Kc i) j (Me i) (8 ^ i * c₀)) ξ ∧
        δe i = phase1DeltaVal ξ) ∧
      (∀ i, L i = phase1LValAny n0 (a0 - αG / 2 ^ (i + 1)) αG b0 i 0 (1 / 4) (3 / 4) (8 ^ i * c₀)
        (Kc i) j (δf i)) ∧
      (∀ i, Le₁ i = phase1LValAny n0 a0 αG b0 i 0 (-1 / 2) (-1 / 4) (8 ^ i * c₀) (Kc i) j (δe i)) ∧
      (∀ i, Le₃ i = phase1LValAny n0 a0 αG b0 i 0 (1 / 4) (1 / 2) (8 ^ i * c₀) (Kc i) j (δe i)) ∧
      (∀ i y l, T i y l = ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        l53Value (a0 - αG / 2 ^ i * (1 / 2)) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * (1 / 4))
          ((-(αG / 2 ^ i)) * (3 / 4)) l (fl0 i y l) (nl0 i y l)) ∧
      (∀ i y l, Te₁ i y l = ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        l53Value (a0 - αG / 2 ^ i * 0) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * (-1 / 2))
          ((-(αG / 2 ^ i)) * (-1 / 4)) l (fl1 i y l) (nl1 i y l)) ∧
      (∀ i y l, Te₃ i y l = ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        l53Value (a0 - αG / 2 ^ i * 0) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * (1 / 4))
          ((-(αG / 2 ^ i)) * (1 / 2)) l (fl2 i y l) (nl2 i y l)) ∧
      (∀ i ≤ r, ∀ y l, TblBounds n0 αG i (ηf i) cc (1 / 4) (3 / 4) y l (fl0 i y l) (nl0 i y l)) ∧
      (∀ i ≤ r, ∀ y l, TblBounds n0 αG i (ηe i) cc (-1 / 2) (-1 / 4) y l (fl1 i y l) (nl1 i y l)) ∧
      (∀ i ≤ r, ∀ y l, TblBounds n0 αG i (ηe i) cc (1 / 4) (1 / 2) y l (fl2 i y l) (nl2 i y l)) ∧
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
              (Kc i : ℝ) ^ j * (B * ε * (1 / 2) + ξ / 2))   := by
  have hG : Continuous (thetaG0 n0 a0 αG b0) := by
    unfold thetaG0; exact thetaSum_affine_continuous _ _ _ _
  obtain ⟨Kc, Mf, Me, ηf, δf, ηe, δe, hK, hpos, hveq, hmain⟩ :=
    phase1_total_explicit (thetaG0 n0 a0 αG b0) hG B hB Λ c₀ R s j hΛ hc m hmin r hrm hrR ε ξ hε0 hε1
      hξ hlarge
  have hKp : ∀ i ≤ r, 0 < (Kc i : ℝ) := fun i hi => by
    have := (hK i hi).2; exact_mod_cast (by omega : 0 < Kc i)
  have hs : ∀ (a : ℝ) (i : ℕ), 0 < schedLens (phase1State a αG b0 i) n0 0 := by
    intro a i; simpa [schedLens] using (by omega : 0 < n0)
  have hτ0 : ∀ (a : ℝ) (i : ℕ), ∀ l < 0, (schedLevel (schedStates (phase1State a αG b0 i) l)).τ'
      (schedStates (phase1State a αG b0 i) l) ≠ 0 := fun _ _ l hl => absurd hl (Nat.not_lt_zero _)
  let L : ℕ → ℂ := fun i => phase1LValAny n0 (a0 - αG / 2 ^ (i + 1)) αG b0 i 0 (1 / 4) (3 / 4)
    (8 ^ i * c₀) (Kc i) j (δf i)
  let Le₁ : ℕ → ℂ := fun i => phase1LValAny n0 a0 αG b0 i 0 (-1 / 2) (-1 / 4) (8 ^ i * c₀) (Kc i) j (δe i)
  let Le₃ : ℕ → ℂ := fun i => phase1LValAny n0 a0 αG b0 i 0 (1 / 4) (1 / 2) (8 ^ i * c₀) (Kc i) j (δe i)
  have h3 : ∀ i < r, ‖L i - ∫ x in (1 / 4 : ℝ)..(3 / 4), phase1G (thetaG0 n0 a0 αG b0) i (x - 1 / 2) *
        (∫ y in (0 : ℝ)..(Kc i : ℝ), cubicIntegrand (Kc i) j x (8 ^ i * c₀) y)‖ ≤ δf i := by
    intro i hi
    rw [norm_sub_rev]
    exact phase1_L_explicit_mid n0 a0 αG b0 i 0 (hτ0 _ i) (8 ^ i * c₀) (Kc i) j (hKp i hi.le)
      (hs _ i) (δf i) (hpos i hi.le).2.1
  have h6 : ∀ i < r, ‖Le₁ (i + 1) - ∫ x in (-1 / 2 : ℝ)..(-1 / 4),
          phase1G (thetaG0 n0 a0 αG b0) (i + 1) x *
        (∫ y in (0 : ℝ)..(Kc (i + 1) : ℝ),
          cubicIntegrand (Kc (i + 1)) j x (8 ^ (i + 1) * c₀) y)‖ ≤ δe (i + 1) := by
    intro i hi
    rw [norm_sub_rev]
    exact phase1_L_total_explicit n0 a0 αG b0 (i + 1) 0 (hτ0 _ _) (-1 / 2) (-1 / 4) _ (Kc (i + 1)) j
      (by norm_num) (hKp (i + 1) hi) (hs _ _) (δe (i + 1)) (hpos (i + 1) hi).2.2.2
  have h9 : ∀ i < r, ‖Le₃ (i + 1) - ∫ x in (1 / 4 : ℝ)..(1 / 2),
          phase1G (thetaG0 n0 a0 αG b0) (i + 1) x *
        (∫ y in (0 : ℝ)..(Kc (i + 1) : ℝ),
          cubicIntegrand (Kc (i + 1)) j x (8 ^ (i + 1) * c₀) y)‖ ≤ δe (i + 1) := by
    intro i hi
    rw [norm_sub_rev]
    exact phase1_L_total_explicit n0 a0 αG b0 (i + 1) 0 (hτ0 _ _) (1 / 4) (1 / 2) _ (Kc (i + 1)) j
      (by norm_num) (hKp (i + 1) hi) (hs _ _) (δe (i + 1)) (hpos (i + 1) hi).2.2.2
  obtain ⟨T, Te₁, Te₃, fl0, fl1, fl2, nl0, nl1, nl2, hT, hT1, hT3, hB0, hB1, hB3, hA0, hA1, hA3⟩ :=
    phase1_tables_l53_neg n0 hn0 a0 αG b0 hα r ηf ηe
      (fun i hi => ⟨(hpos i hi).1, (hpos i hi).2.2.1⟩) cc
  exact ⟨Kc, Mf, Me, ηf, ηe, δf, δe, T, Te₁, Te₃, L, Le₁, Le₃, fl0, fl1, fl2, nl0, nl1, nl2, hK, (fun i hi => ⟨(hpos i hi).1, (hpos i hi).2.2.1, (hpos i hi).2.1, (hpos i hi).2.2.2⟩),
    hveq, fun _ => rfl, fun _ => rfl, fun _ => rfl, hT, hT1, hT3,
    hB0, hB1, hB3,
    hmain T Te₁ Te₃ L Le₁ Le₃ (fun i hi l _ => by rw [norm_sub_rev]; simpa using hA0 i hi.le 0 l)
      (fun i hi l _ => by rw [norm_sub_rev]; exact hA0 i hi.le _ l) h3
      (fun i hi l _ => by rw [norm_sub_rev]; simpa using hA1 (i + 1) hi 0 l)
      (fun i hi l _ => by rw [norm_sub_rev]; exact hA1 (i + 1) hi _ l) h6
      (fun i hi l _ => by rw [norm_sub_rev]; simpa using hA3 (i + 1) hi 0 l)
      (fun i hi l _ => by rw [norm_sub_rev]; exact hA3 (i + 1) hi _ l) h9⟩

end ThreeTen
end DirichletDivisor
