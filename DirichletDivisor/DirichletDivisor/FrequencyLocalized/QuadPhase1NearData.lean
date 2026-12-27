module

public import DirichletDivisor.FrequencyLocalized.QuadPhase1TableForm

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
    · obtain ⟨T, N, K, D, e, -, hT, hacc⟩ := phase1_table_family n0 hn0 a0 αG b0 (1 / 2) hα i (1 / 4)
        (3 / 4) (by norm_num) (ηf i) (hη i hi).1 c
      exact ⟨T, N, K, D, e, hT, fun _ => hacc⟩
    · obtain ⟨T, N, K, D, e, -, hT, -⟩ := phase1_table_family n0 hn0 a0 αG b0 (1 / 2) hα i (1 / 4)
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
    · obtain ⟨T, N, K, D, e, -, hT, hacc⟩ := phase1_table_family n0 hn0 a0 αG b0 0 hα i w z hwz
        (ηe i) (hη i hi).2 c
      exact ⟨T, N, K, D, e, hT, fun _ => hacc⟩
    · obtain ⟨T, N, K, D, e, -, hT, -⟩ := phase1_table_family n0 hn0 a0 αG b0 0 hα i w z hwz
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

end ThreeTen
end DirichletDivisor
