module

public import DirichletDivisor.FrequencyLocalized.QuadPhase1TableForm
public import DirichletDivisor.FrequencyLocalized.QuadPhase1Tables

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1 tables as near-evaluator sums, at every level (WP4)

`phase1_tables_near`: the three table families `T, Te₁, Te₃` of `phase1_total_explicit` exist as explicit
`nearTotal` sums (data `N K D e` exposed per level, endpoint and moment order) meeting every table
accuracy hypothesis.  (Lead values are `phase1_data_exists`.)
-/

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_tables_near (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 : ℝ) (hα : 0 < αG) (r : ℕ)
    (Kc Mf Me : ℕ → ℕ) (ηf ηe : ℕ → ℝ) (hη : ∀ i ≤ r, 0 < ηf i ∧ 0 < ηe i) (c : ℕ) :
    ∃ (T Te₁ Te₃ : ℕ → ℝ → ℕ → ℂ) (N K D e : ℕ → ℕ → ℝ → ℕ → ℕ),
      (∀ i y l, T i y l = -((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        nearTotal (N 0 i y l) (K 0 i y l) (n0 - 1) (D 0 i y l) (e 0 i y l) l
          (a0 - αG / 2 ^ i * (1 / 2)) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * (3 / 4))
          ((-(αG / 2 ^ i)) * (1 / 4))) ∧
      (∀ i y l, Te₁ i y l = -((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        nearTotal (N 1 i y l) (K 1 i y l) (n0 - 1) (D 1 i y l) (e 1 i y l) l
          (a0 - αG / 2 ^ i * 0) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * (-1 / 4))
          ((-(αG / 2 ^ i)) * (-1 / 2))) ∧
      (∀ i y l, Te₃ i y l = -((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        nearTotal (N 2 i y l) (K 2 i y l) (n0 - 1) (D 2 i y l) (e 2 i y l) l
          (a0 - αG / 2 ^ i * 0) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * (1 / 2))
          ((-(αG / 2 ^ i)) * (1 / 4))) ∧
      (∀ i ≤ r, ∀ y l, ‖l53G (fun x => phase1G (thetaG0 n0 a0 αG b0) i (x - 1 / 2)) l y (1 / 4) (3 / 4)
          - T i y l‖ ≤ ηf i) ∧
      (∀ i ≤ r, ∀ y l, ‖l53G (phase1G (thetaG0 n0 a0 αG b0) i) l y (-1 / 2) (-1 / 4) - Te₁ i y l‖
          ≤ ηe i) ∧
      (∀ i ≤ r, ∀ y l, ‖l53G (phase1G (thetaG0 n0 a0 αG b0) i) l y (1 / 4) (1 / 2) - Te₃ i y l‖
          ≤ ηe i) := by
  classical
  have p1 : ∀ i, ∃ (T : ℝ → ℕ → ℂ) (N K D e : ℝ → ℕ → ℕ),
      (∀ y l, T y l = -((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        nearTotal (N y l) (K y l) (n0 - 1) (D y l) (e y l) l (a0 - αG / 2 ^ i * (1 / 2)) b0
          (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * (3 / 4)) ((-(αG / 2 ^ i)) * (1 / 4))) ∧
      (i ≤ r → ∀ y l, ‖l53G (fun x => phase1G (thetaG0 n0 a0 αG b0) i (x - 1 / 2)) l y (1 / 4) (3 / 4)
          - T y l‖ ≤ ηf i) := by
    intro i
    by_cases hi : i ≤ r
    · obtain ⟨T, N, K, D, e, -, hT, -, hacc⟩ := phase1_table_family n0 hn0 a0 αG b0 (1 / 2) hα i (1 / 4)
        (3 / 4) (by norm_num) (ηf i) (hη i hi).1 c
      exact ⟨T, N, K, D, e, hT, fun _ => hacc⟩
    · obtain ⟨T, N, K, D, e, -, hT, -, -⟩ := phase1_table_family n0 hn0 a0 αG b0 (1 / 2) hα i (1 / 4)
        (3 / 4) (by norm_num) 1 one_pos c
      exact ⟨T, N, K, D, e, hT, fun h => absurd h hi⟩
  have p2 : ∀ (w z : ℝ), w ≤ z → ∀ i, ∃ (T : ℝ → ℕ → ℂ) (N K D e : ℝ → ℕ → ℕ),
      (∀ y l, T y l = -((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        nearTotal (N y l) (K y l) (n0 - 1) (D y l) (e y l) l (a0 - αG / 2 ^ i * 0) b0
          (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * z) ((-(αG / 2 ^ i)) * w)) ∧
      (i ≤ r → ∀ y l, ‖l53G (fun x => phase1G (thetaG0 n0 a0 αG b0) i (x - 0)) l y w z - T y l‖
          ≤ ηe i) := by
    intro w z hwz i
    by_cases hi : i ≤ r
    · obtain ⟨T, N, K, D, e, -, hT, -, hacc⟩ := phase1_table_family n0 hn0 a0 αG b0 0 hα i w z hwz
        (ηe i) (hη i hi).2 c
      exact ⟨T, N, K, D, e, hT, fun _ => hacc⟩
    · obtain ⟨T, N, K, D, e, -, hT, -, -⟩ := phase1_table_family n0 hn0 a0 αG b0 0 hα i w z hwz
        1 one_pos c
      exact ⟨T, N, K, D, e, hT, fun h => absurd h hi⟩
  choose T0 N0 K0 D0 e0 hT0 hA0 using p1
  choose T1 N1 K1 D1 e1 hT1 hA1 using p2 (-1 / 2) (-1 / 4) (by norm_num)
  choose T3 N3 K3 D3 e3 hT3 hA3 using p2 (1 / 4) (1 / 2) (by norm_num)
  refine ⟨T0, T1, T3, fun k => if k = 0 then N0 else if k = 1 then N1 else N3,
    fun k => if k = 0 then K0 else if k = 1 then K1 else K3,
    fun k => if k = 0 then D0 else if k = 1 then D1 else D3,
    fun k => if k = 0 then e0 else if k = 1 then e1 else e3, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i y l; simpa using hT0 i y l
  · intro i y l; simpa using hT1 i y l
  · intro i y l; simpa [show (2 : ℕ) ≠ 0 from by norm_num, show (2 : ℕ) ≠ 1 from by norm_num] using
      hT3 i y l
  · exact fun i hi y l => hA0 i hi y l
  · intro i hi y l; simpa using hA1 i hi y l
  · intro i hi y l; simpa using hA3 i hi y l

/-- **Phase 1 total error for the theta sum with near-evaluator tables.** -/
theorem phase1_total_theta_near (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 : ℝ) (hα : 0 < αG) (B : ℝ)
    (hB : ∀ x, ‖thetaG0 n0 a0 αG b0 x‖ ≤ B) (Λ c₀ : ℝ) (R s j : ℕ) (hΛ : 48 ≤ Λ) (hc : 0 ≤ c₀)
    (m : ℕ)
    (hmin : ∀ i < m, ¬(phase1N (((2 ^ R * s : ℕ)) : ℝ) i < Λ ∨
      1 / Λ < phase1c c₀ i * phase1N (((2 ^ R * s : ℕ)) : ℝ) i ^ 2))
    (r : ℕ) (hrm : r < m) (hrR : r ≤ R) (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    (hξ : 0 < ξ) (cc : ℕ)
    (hlarge : ∀ i ≤ r, ∀ K : ℕ, 2 ^ (R - i) * s = K + 1 →
      32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4) :
    ∃ (Kc Mf Me : ℕ → ℕ) (T Te₁ Te₃ : ℕ → ℝ → ℕ → ℂ) (L Le₁ Le₃ : ℕ → ℂ)
      (N K D e : ℕ → ℕ → ℝ → ℕ → ℕ),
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
              (Kc i : ℝ) ^ j * (B * ε * (1 / 2) + ξ / 2))   := by
  have hG : Continuous (thetaG0 n0 a0 αG b0) := by
    unfold thetaG0; exact thetaSum_affine_continuous _ _ _ _
  obtain ⟨Kc, Mf, Me, ηf, δf, ηe, δe, hK, hpos, hveq, hmain⟩ :=
    phase1_total_explicit (thetaG0 n0 a0 αG b0) hG B hB Λ c₀ R s j hΛ hc m hmin r hrm hrR ε ξ hε0 hε1
      hξ hlarge
  obtain ⟨-, -, -, L, Le₁, Le₃, -, -, h3, -, -, h6, -, -, h9⟩ :=
    phase1_data_exists n0 (by omega) a0 αG b0 j c₀ r Kc Mf Me ηf δf ηe δe (fun i hi => (hK i hi).2) hpos
  obtain ⟨T, Te₁, Te₃, N, K, D, e, hT, hT1, hT3, hA0, hA1, hA3⟩ :=
    phase1_tables_near n0 hn0 a0 αG b0 hα r Kc Mf Me ηf ηe
      (fun i hi => ⟨(hpos i hi).1, (hpos i hi).2.2.1⟩) cc
  exact ⟨Kc, Mf, Me, T, Te₁, Te₃, L, Le₁, Le₃, N, K, D, e, hK,
    hmain T Te₁ Te₃ L Le₁ Le₃ (fun i hi l _ => by rw [norm_sub_rev]; simpa using hA0 i hi.le 0 l)
      (fun i hi l _ => by rw [norm_sub_rev]; exact hA0 i hi.le _ l) h3
      (fun i hi l _ => by rw [norm_sub_rev]; simpa using hA1 (i + 1) hi 0 l)
      (fun i hi l _ => by rw [norm_sub_rev]; exact hA1 (i + 1) hi _ l) h6
      (fun i hi l _ => by rw [norm_sub_rev]; simpa using hA3 (i + 1) hi 0 l)
      (fun i hi l _ => by rw [norm_sub_rev]; exact hA3 (i + 1) hi _ l) h9⟩

theorem phase1_tables_near_neg (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 : ℝ) (hα : αG < 0) (r : ℕ)
    (Kc Mf Me : ℕ → ℕ) (ηf ηe : ℕ → ℝ) (hη : ∀ i ≤ r, 0 < ηf i ∧ 0 < ηe i) (c : ℕ) :
    ∃ (T Te₁ Te₃ : ℕ → ℝ → ℕ → ℂ) (N K D e : ℕ → ℕ → ℝ → ℕ → ℕ),
      (∀ i y l, T i y l = ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        nearTotal (N 0 i y l) (K 0 i y l) (n0 - 1) (D 0 i y l) (e 0 i y l) l
          (a0 - αG / 2 ^ i * (1 / 2)) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * (1 / 4))
          ((-(αG / 2 ^ i)) * (3 / 4))) ∧
      (∀ i y l, Te₁ i y l = ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        nearTotal (N 1 i y l) (K 1 i y l) (n0 - 1) (D 1 i y l) (e 1 i y l) l
          (a0 - αG / 2 ^ i * 0) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * (-1 / 2))
          ((-(αG / 2 ^ i)) * (-1 / 4))) ∧
      (∀ i y l, Te₃ i y l = ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        nearTotal (N 2 i y l) (K 2 i y l) (n0 - 1) (D 2 i y l) (e 2 i y l) l
          (a0 - αG / 2 ^ i * 0) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * (1 / 4))
          ((-(αG / 2 ^ i)) * (1 / 2))) ∧
      (∀ i ≤ r, ∀ y l, ‖l53G (fun x => phase1G (thetaG0 n0 a0 αG b0) i (x - 1 / 2)) l y (1 / 4) (3 / 4)
          - T i y l‖ ≤ ηf i) ∧
      (∀ i ≤ r, ∀ y l, ‖l53G (phase1G (thetaG0 n0 a0 αG b0) i) l y (-1 / 2) (-1 / 4) - Te₁ i y l‖
          ≤ ηe i) ∧
      (∀ i ≤ r, ∀ y l, ‖l53G (phase1G (thetaG0 n0 a0 αG b0) i) l y (1 / 4) (1 / 2) - Te₃ i y l‖
          ≤ ηe i) := by
  classical
  have p1 : ∀ i, ∃ (T : ℝ → ℕ → ℂ) (N K D e : ℝ → ℕ → ℕ),
      (∀ y l, T y l = ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        nearTotal (N y l) (K y l) (n0 - 1) (D y l) (e y l) l (a0 - αG / 2 ^ i * (1 / 2)) b0
          (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * (1 / 4)) ((-(αG / 2 ^ i)) * (3 / 4))) ∧
      (i ≤ r → ∀ y l, ‖l53G (fun x => phase1G (thetaG0 n0 a0 αG b0) i (x - 1 / 2)) l y (1 / 4) (3 / 4)
          - T y l‖ ≤ ηf i) := by
    intro i
    by_cases hi : i ≤ r
    · obtain ⟨T, N, K, D, e, -, hT, -, hacc⟩ := phase1_table_family_neg n0 hn0 a0 αG b0 (1 / 2) hα i (1 / 4)
        (3 / 4) (by norm_num) (ηf i) (hη i hi).1 c
      exact ⟨T, N, K, D, e, hT, fun _ => hacc⟩
    · obtain ⟨T, N, K, D, e, -, hT, -, -⟩ := phase1_table_family_neg n0 hn0 a0 αG b0 (1 / 2) hα i (1 / 4)
        (3 / 4) (by norm_num) 1 one_pos c
      exact ⟨T, N, K, D, e, hT, fun h => absurd h hi⟩
  have p2 : ∀ (w z : ℝ), w ≤ z → ∀ i, ∃ (T : ℝ → ℕ → ℂ) (N K D e : ℝ → ℕ → ℕ),
      (∀ y l, T y l = ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        nearTotal (N y l) (K y l) (n0 - 1) (D y l) (e y l) l (a0 - αG / 2 ^ i * 0) b0
          (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * w) ((-(αG / 2 ^ i)) * z)) ∧
      (i ≤ r → ∀ y l, ‖l53G (fun x => phase1G (thetaG0 n0 a0 αG b0) i (x - 0)) l y w z - T y l‖
          ≤ ηe i) := by
    intro w z hwz i
    by_cases hi : i ≤ r
    · obtain ⟨T, N, K, D, e, -, hT, -, hacc⟩ := phase1_table_family_neg n0 hn0 a0 αG b0 0 hα i w z hwz
        (ηe i) (hη i hi).2 c
      exact ⟨T, N, K, D, e, hT, fun _ => hacc⟩
    · obtain ⟨T, N, K, D, e, -, hT, -, -⟩ := phase1_table_family_neg n0 hn0 a0 αG b0 0 hα i w z hwz
        1 one_pos c
      exact ⟨T, N, K, D, e, hT, fun h => absurd h hi⟩
  choose T0 N0 K0 D0 e0 hT0 hA0 using p1
  choose T1 N1 K1 D1 e1 hT1 hA1 using p2 (-1 / 2) (-1 / 4) (by norm_num)
  choose T3 N3 K3 D3 e3 hT3 hA3 using p2 (1 / 4) (1 / 2) (by norm_num)
  refine ⟨T0, T1, T3, fun k => if k = 0 then N0 else if k = 1 then N1 else N3,
    fun k => if k = 0 then K0 else if k = 1 then K1 else K3,
    fun k => if k = 0 then D0 else if k = 1 then D1 else D3,
    fun k => if k = 0 then e0 else if k = 1 then e1 else e3, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i y l; simpa using hT0 i y l
  · intro i y l; simpa using hT1 i y l
  · intro i y l; simpa [show (2 : ℕ) ≠ 0 from by norm_num, show (2 : ℕ) ≠ 1 from by norm_num] using
      hT3 i y l
  · exact fun i hi y l => hA0 i hi y l
  · intro i hi y l; simpa using hA1 i hi y l
  · intro i hi y l; simpa using hA3 i hi y l

/-- **Phase 1 total error for the theta sum with near-evaluator tables.** -/
theorem phase1_total_theta_near_neg (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 : ℝ) (hα : αG < 0) (B : ℝ)
    (hB : ∀ x, ‖thetaG0 n0 a0 αG b0 x‖ ≤ B) (Λ c₀ : ℝ) (R s j : ℕ) (hΛ : 48 ≤ Λ) (hc : 0 ≤ c₀)
    (m : ℕ)
    (hmin : ∀ i < m, ¬(phase1N (((2 ^ R * s : ℕ)) : ℝ) i < Λ ∨
      1 / Λ < phase1c c₀ i * phase1N (((2 ^ R * s : ℕ)) : ℝ) i ^ 2))
    (r : ℕ) (hrm : r < m) (hrR : r ≤ R) (ε ξ : ℝ) (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    (hξ : 0 < ξ) (cc : ℕ)
    (hlarge : ∀ i ≤ r, ∀ K : ℕ, 2 ^ (R - i) * s = K + 1 →
      32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4) :
    ∃ (Kc Mf Me : ℕ → ℕ) (T Te₁ Te₃ : ℕ → ℝ → ℕ → ℂ) (L Le₁ Le₃ : ℕ → ℂ)
      (N K D e : ℕ → ℕ → ℝ → ℕ → ℕ),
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
              (Kc i : ℝ) ^ j * (B * ε * (1 / 2) + ξ / 2))   := by
  have hG : Continuous (thetaG0 n0 a0 αG b0) := by
    unfold thetaG0; exact thetaSum_affine_continuous _ _ _ _
  obtain ⟨Kc, Mf, Me, ηf, δf, ηe, δe, hK, hpos, hveq, hmain⟩ :=
    phase1_total_explicit (thetaG0 n0 a0 αG b0) hG B hB Λ c₀ R s j hΛ hc m hmin r hrm hrR ε ξ hε0 hε1
      hξ hlarge
  obtain ⟨-, -, -, L, Le₁, Le₃, -, -, h3, -, -, h6, -, -, h9⟩ :=
    phase1_data_exists n0 (by omega) a0 αG b0 j c₀ r Kc Mf Me ηf δf ηe δe (fun i hi => (hK i hi).2) hpos
  obtain ⟨T, Te₁, Te₃, N, K, D, e, hT, hT1, hT3, hA0, hA1, hA3⟩ :=
    phase1_tables_near_neg n0 hn0 a0 αG b0 hα r Kc Mf Me ηf ηe
      (fun i hi => ⟨(hpos i hi).1, (hpos i hi).2.2.1⟩) cc
  exact ⟨Kc, Mf, Me, T, Te₁, Te₃, L, Le₁, Le₃, N, K, D, e, hK,
    hmain T Te₁ Te₃ L Le₁ Le₃ (fun i hi l _ => by rw [norm_sub_rev]; simpa using hA0 i hi.le 0 l)
      (fun i hi l _ => by rw [norm_sub_rev]; exact hA0 i hi.le _ l) h3
      (fun i hi l _ => by rw [norm_sub_rev]; simpa using hA1 (i + 1) hi 0 l)
      (fun i hi l _ => by rw [norm_sub_rev]; exact hA1 (i + 1) hi _ l) h6
      (fun i hi l _ => by rw [norm_sub_rev]; simpa using hA3 (i + 1) hi 0 l)
      (fun i hi l _ => by rw [norm_sub_rev]; exact hA3 (i + 1) hi _ l) h9⟩

end ThreeTen
end DirichletDivisor
