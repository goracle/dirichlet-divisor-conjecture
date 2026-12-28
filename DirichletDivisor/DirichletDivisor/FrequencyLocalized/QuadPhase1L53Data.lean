module

public import DirichletDivisor.FrequencyLocalized.QuadPhase1NearData
public import DirichletDivisor.FrequencyLocalized.QuadPhase1TableL53

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1 total error with leaf-list tables (risk R8)

`phase1_total_theta_l53_neg` is `phase1_total_theta_near_neg` with the three table families given
by the polylog Lemma 5.3 evaluator `l53Value` (leaf lists `fl`, `nl` exposed per level, shift `y` and
moment order `l`, with the size bounds `TblBounds`), so the table cost is polylog even at `y = K`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_total_theta_l53_neg (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 : ℝ) (hα : αG < 0) (B : ℝ)
    (hB : ∀ x, ‖thetaG0 n0 a0 αG b0 x‖ ≤ B) (Λ c₀ : ℝ) (R s j : ℕ) (hΛ : 48 ≤ Λ) (hc : 0 ≤ c₀)
    (m : ℕ)
    (hmin : ∀ i < m, ¬(phase1N (((2 ^ R * s : ℕ)) : ℝ) i < Λ ∨
      1 / Λ < phase1c c₀ i * phase1N (((2 ^ R * s : ℕ)) : ℝ) i ^ 2))
    (r : ℕ) (hrm : r < m) (hrR : r ≤ R) (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    (hξ : 0 < ξ) (cc : ℕ)
    (hlarge : ∀ i ≤ r, ∀ K : ℕ, 2 ^ (R - i) * s = K + 1 →
      32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4) :
    ∃ (Kc Mf Me : ℕ → ℕ) (ηf ηe : ℕ → ℝ) (T Te₁ Te₃ : ℕ → ℝ → ℕ → ℂ) (L Le₁ Le₃ : ℕ → ℂ)
      (fl0 fl1 fl2 : ℕ → ℝ → ℕ → List FarLeaf) (nl0 nl1 nl2 : ℕ → ℝ → ℕ → Option NearLeaf),
      (∀ i ≤ r, 2 ^ (R - i) * s = Kc i + 1 ∧ 4 ≤ Kc i) ∧
      (∀ i ≤ r, 0 < ηf i ∧ 0 < ηe i) ∧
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
  obtain ⟨-, -, -, L, Le₁, Le₃, -, -, h3, -, -, h6, -, -, h9⟩ :=
    phase1_data_exists n0 (by omega) a0 αG b0 j c₀ r Kc Mf Me ηf δf ηe δe (fun i hi => (hK i hi).2) hpos
  obtain ⟨T, Te₁, Te₃, fl0, fl1, fl2, nl0, nl1, nl2, hT, hT1, hT3, hB0, hB1, hB3, hA0, hA1, hA3⟩ :=
    phase1_tables_l53_neg n0 hn0 a0 αG b0 hα r ηf ηe
      (fun i hi => ⟨(hpos i hi).1, (hpos i hi).2.2.1⟩) cc
  exact ⟨Kc, Mf, Me, ηf, ηe, T, Te₁, Te₃, L, Le₁, Le₃, fl0, fl1, fl2, nl0, nl1, nl2, hK, (fun i hi => ⟨(hpos i hi).1, (hpos i hi).2.2.1⟩), hT, hT1, hT3,
    hB0, hB1, hB3,
    hmain T Te₁ Te₃ L Le₁ Le₃ (fun i hi l _ => by rw [norm_sub_rev]; simpa using hA0 i hi.le 0 l)
      (fun i hi l _ => by rw [norm_sub_rev]; exact hA0 i hi.le _ l) h3
      (fun i hi l _ => by rw [norm_sub_rev]; simpa using hA1 (i + 1) hi 0 l)
      (fun i hi l _ => by rw [norm_sub_rev]; exact hA1 (i + 1) hi _ l) h6
      (fun i hi l _ => by rw [norm_sub_rev]; simpa using hA3 (i + 1) hi 0 l)
      (fun i hi l _ => by rw [norm_sub_rev]; exact hA3 (i + 1) hi _ l) h9⟩

end ThreeTen
end DirichletDivisor
