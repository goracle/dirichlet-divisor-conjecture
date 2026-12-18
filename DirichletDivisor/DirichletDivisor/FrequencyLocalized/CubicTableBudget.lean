module

public import DirichletDivisor.FrequencyLocalized.CubicQ3

@[expose] public section

set_option linter.style.whitespace false

/-!
# Middle band: the shell-dependent precomputation ledger (risk R3)

Hiary's cubic theorem (Thm 2.2 of arXiv 0711.5005) charges a precomputation of
`P · K^{4μ}` operations, where `P = poly(ν)` and the cubic coefficient satisfies
`c ∈ [0, K^{μ-3}]`, i.e. `|q₃| ≤ K^μ`, `μ ≤ 1`.  This file is pure bookkeeping around that
black box (no evaluator is constructed here).  It proves:

1. `cubic_Q3_shell_le` — the **shellwise coefficient bound**
   `h N K³ / B⁴ ≤ 2 N^{11/30} / X` on a shell `X ≥ N^{3/10}`, `K ≤ X/R`, `h ≤ 2N^{1/15}`.
   (At `X = N^{3/10}` this is `2 N^{1/15}`; at `X = N^{11/30}` it is `2`.)
2. `cubic_shell_mu_exists` / `cubic_shell_mu_budget` — a **lawful `μ_X ∈ [0,1]`**:
   for a block length `K > 1` and a coefficient cap `0 ≤ Q ≤ K` there is `μ` with `Q ≤ K^μ`
   and `K^{4μ} = (max 1 Q)^4`.
3. `cubic_table_budget_sum_le` — the **dyadic geometric sum**: over shells `X_j ≥ 2^j N^{3/10}`,
   `∑_{j<J} (max 1 (2N^{11/30}/X_j))^4 ≤ J + 18 N^{4/15}`.
4. `cubic_table_budget_balanced` — for any polylog factor `P` with `19 P ≤ N^{1/30}` and
   `J ≤ N^{4/15}`, the total table cost `P (J + 18 N^{4/15})` is `≤ N^{3/10}`.

What is **not** proved here: the table-cost theorem itself (that Hiary's table over the admissible
family really costs `P K^{4μ}`), nor the bit-cost of building it.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- **Shellwise cubic-coefficient bound.**  On a shell `N^{3/10} ≤ X ≤ B` with block length
`K ≤ X/R` and harmonic `h ≤ 2N^{1/15}`: `h N K³ / B⁴ ≤ 2 N^{11/30} / X`. -/
theorem cubic_Q3_shell_le (N : ℕ) (hN : 0 < N) (h K B X : ℝ) (hh : 0 ≤ h)
    (hhH : h ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ)) (hK0 : 0 ≤ K)
    (hK : K ≤ X / cubicScale N) (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ X) (hXB : X ≤ B) :
    h * (N : ℝ) * K ^ 3 / B ^ 4 ≤ 2 * (N : ℝ) ^ (11 / 30 : ℝ) / X := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hRpos : 0 < cubicScale N := cubicScale_pos N hN
  have hXpos : 0 < X := lt_of_lt_of_le (Real.rpow_pos_of_pos hNpos _) hXlow
  have hBpos : 0 < B := lt_of_lt_of_le hXpos hXB
  have hR3 : cubicScale N ^ 3 = (N : ℝ) ^ (7 / 10 : ℝ) := by
    unfold cubicScale
    rw [← Real.rpow_natCast, ← Real.rpow_mul hNpos.le]
    norm_num
  have hR3pos : 0 < cubicScale N ^ 3 := pow_pos hRpos 3
  have hK3 : K ^ 3 ≤ X ^ 3 / cubicScale N ^ 3 := by
    rw [← div_pow]
    exact pow_le_pow_left₀ hK0 hK 3
  have hnn : 0 ≤ h * (N : ℝ) * (X ^ 3 / cubicScale N ^ 3) :=
    mul_nonneg (mul_nonneg hh hNpos.le) (div_nonneg (pow_nonneg hXpos.le 3) hR3pos.le)
  have hs1 : h * (N : ℝ) * K ^ 3 / B ^ 4 ≤ h * (N : ℝ) * (X ^ 3 / cubicScale N ^ 3) / X ^ 4 := by
    have hnum : h * (N : ℝ) * K ^ 3 ≤ h * (N : ℝ) * (X ^ 3 / cubicScale N ^ 3) :=
      mul_le_mul_of_nonneg_left hK3 (mul_nonneg hh hNpos.le)
    have hden : X ^ 4 ≤ B ^ 4 := pow_le_pow_left₀ hXpos.le hXB 4
    calc h * (N : ℝ) * K ^ 3 / B ^ 4
        ≤ h * (N : ℝ) * (X ^ 3 / cubicScale N ^ 3) / B ^ 4 :=
          div_le_div_of_nonneg_right hnum (pow_nonneg hBpos.le 4)
      _ ≤ h * (N : ℝ) * (X ^ 3 / cubicScale N ^ 3) / X ^ 4 :=
          div_le_div_of_nonneg_left hnn (pow_pos hXpos 4) hden
  have hs2 : h * (N : ℝ) * (X ^ 3 / cubicScale N ^ 3) / X ^ 4
      = h * (N : ℝ) / (cubicScale N ^ 3 * X) := by
    have hXne : X ≠ 0 := hXpos.ne'
    have hRne' : cubicScale N ≠ 0 := hRpos.ne'
    have hRne : cubicScale N ^ 3 ≠ 0 := hR3pos.ne'
    field_simp <;> ring
  have hs3 : h * (N : ℝ) / (cubicScale N ^ 3 * X)
      ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) / (cubicScale N ^ 3 * X) :=
    div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hhH hNpos.le)
      (mul_pos hR3pos hXpos).le
  have e1 : (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) = (N : ℝ) ^ (16 / 15 : ℝ) := by
    rw [show (16 / 15 : ℝ) = 1 / 15 + 1 by norm_num, Real.rpow_add hNpos, Real.rpow_one]
  have e2 : (N : ℝ) ^ (11 / 30 : ℝ) * (N : ℝ) ^ (7 / 10 : ℝ) = (N : ℝ) ^ (16 / 15 : ℝ) := by
    rw [← Real.rpow_add hNpos]
    norm_num
  have hp : (N : ℝ) ^ (7 / 10 : ℝ) ≠ 0 := (Real.rpow_pos_of_pos hNpos _).ne'
  have hXne : X ≠ 0 := hXpos.ne'
  have hs4 : 2 * (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) / (cubicScale N ^ 3 * X)
      = 2 * (N : ℝ) ^ (11 / 30 : ℝ) / X := by
    have hnum : 2 * (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ)
        = 2 * (N : ℝ) ^ (11 / 30 : ℝ) * (N : ℝ) ^ (7 / 10 : ℝ) := by
      calc 2 * (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ)
          = 2 * ((N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ)) := by ring
        _ = 2 * ((N : ℝ) ^ (11 / 30 : ℝ) * (N : ℝ) ^ (7 / 10 : ℝ)) := by rw [e1, e2]
        _ = 2 * (N : ℝ) ^ (11 / 30 : ℝ) * (N : ℝ) ^ (7 / 10 : ℝ) := by ring
    rw [hnum, hR3]
    field_simp <;> ring
  calc h * (N : ℝ) * K ^ 3 / B ^ 4
      ≤ h * (N : ℝ) * (X ^ 3 / cubicScale N ^ 3) / X ^ 4 := hs1
    _ = h * (N : ℝ) / (cubicScale N ^ 3 * X) := hs2
    _ ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) / (cubicScale N ^ 3 * X) := hs3
    _ = 2 * (N : ℝ) ^ (11 / 30 : ℝ) / X := hs4

/-- `K^{4μ} = (K^μ)^4` for real `μ` and `K ≥ 0`. -/
theorem rpow_four_mul_eq (K μ : ℝ) (hK : 0 ≤ K) : K ^ (4 * μ) = (K ^ μ) ^ 4 := by
  rw [show (4 : ℝ) * μ = μ * ((4 : ℕ) : ℝ) by push_cast; ring, Real.rpow_mul hK,
    Real.rpow_natCast]

/-- **A lawful `μ`.**  For a block length `K > 1` and a coefficient cap `0 ≤ Q ≤ K`, there is
`μ ∈ [0,1]` with `Q ≤ K^μ` (Hiary's range `|q₃| ≤ K^μ`) and table factor
`K^{4μ} = (max 1 Q)^4`. -/
theorem cubic_shell_mu_exists (K Q : ℝ) (hK : 1 < K) (hQ0 : 0 ≤ Q) (hQK : Q ≤ K) :
    ∃ μ : ℝ, 0 ≤ μ ∧ μ ≤ 1 ∧ Q ≤ K ^ μ ∧ K ^ (4 * μ) = (max 1 Q) ^ 4 := by
  have hK0 : 0 < K := by linarith
  have hM1 : 1 ≤ max 1 Q := le_max_left _ _
  have hMK : max 1 Q ≤ K := max_le hK.le hQK
  have hM0 : 0 < max 1 Q := by linarith
  refine ⟨Real.logb K (max 1 Q), Real.logb_nonneg hK hM1, ?_, ?_, ?_⟩
  · rw [Real.logb_le_iff_le_rpow hK hM0, Real.rpow_one]
    exact hMK
  · rw [Real.rpow_logb hK0 hK.ne' hM0]
    exact le_max_right _ _
  · rw [rpow_four_mul_eq K _ hK0.le, Real.rpow_logb hK0 hK.ne' hM0]

/-- `(max 1 q)^4 ≤ 1 + q^4` for `q ≥ 0`. -/
theorem max_one_pow_four_le (q : ℝ) (hq : 0 ≤ q) : (max 1 q) ^ 4 ≤ 1 + q ^ 4 := by
  rcases le_total q 1 with h | h
  · rw [max_eq_left h, one_pow]
    have := pow_nonneg hq 4
    linarith
  · rw [max_eq_right h]
    linarith

/-- `μ` with table factor controlled by any upper bound `qs` for the coefficient cap:
`K^{4μ} ≤ 1 + qs^4`. -/
theorem cubic_shell_mu_budget (K Q qs : ℝ) (hK : 1 < K) (hQ0 : 0 ≤ Q) (hQK : Q ≤ K)
    (hQs : Q ≤ qs) :
    ∃ μ : ℝ, 0 ≤ μ ∧ μ ≤ 1 ∧ Q ≤ K ^ μ ∧ K ^ (4 * μ) ≤ 1 + qs ^ 4 := by
  obtain ⟨μ, h0, h1, h2, h3⟩ := cubic_shell_mu_exists K Q hK hQ0 hQK
  refine ⟨μ, h0, h1, h2, ?_⟩
  rw [h3]
  have hqs : 0 ≤ qs := le_trans hQ0 hQs
  calc (max 1 Q) ^ 4 ≤ (max 1 qs) ^ 4 :=
        pow_le_pow_left₀ (le_trans zero_le_one (le_max_left _ _)) (max_le_max le_rfl hQs) 4
    _ ≤ 1 + qs ^ 4 := max_one_pow_four_le qs hqs

/-- Partial geometric sums of ratio `1/16`. -/
theorem geom_sixteenth_le (J : ℕ) :
    ∑ j ∈ Finset.range J, (1 / 16 : ℝ) ^ j ≤ 16 / 15 := by
  have key : ∀ n : ℕ, ∑ j ∈ Finset.range n, (1 / 16 : ℝ) ^ j ≤
      16 / 15 - 16 / 15 * (1 / 16 : ℝ) ^ n := by
    intro n
    induction n with
    | zero => norm_num
    | succ n ih =>
      rw [Finset.sum_range_succ, pow_succ]
      linarith
  have h0 : (0 : ℝ) ≤ 16 / 15 * (1 / 16 : ℝ) ^ J := by positivity
  linarith [key J]

/-- One shell's table factor, bounded by a geometrically decaying term. -/
theorem cubic_table_term_le (N : ℕ) (hN : 0 < N) (Xj : ℝ) (j : ℕ)
    (hX : 2 ^ j * (N : ℝ) ^ (3 / 10 : ℝ) ≤ Xj) :
    (max 1 (2 * (N : ℝ) ^ (11 / 30 : ℝ) / Xj)) ^ 4 ≤
      1 + 16 * (N : ℝ) ^ (4 / 15 : ℝ) * (1 / 16 : ℝ) ^ j := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hb : 0 < (N : ℝ) ^ (3 / 10 : ℝ) := Real.rpow_pos_of_pos hNpos _
  have hbne : (N : ℝ) ^ (3 / 10 : ℝ) ≠ 0 := hb.ne'
  have ha : 0 < (N : ℝ) ^ (1 / 15 : ℝ) := Real.rpow_pos_of_pos hNpos _
  have hab : (N : ℝ) ^ (11 / 30 : ℝ) = (N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) ^ (3 / 10 : ℝ) := by
    rw [← Real.rpow_add hNpos]
    norm_num
  have ha4 : ((N : ℝ) ^ (1 / 15 : ℝ)) ^ 4 = (N : ℝ) ^ (4 / 15 : ℝ) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hNpos.le]
    norm_num
  have h2j : (0 : ℝ) < 2 ^ j := by positivity
  have hXj : 0 < 2 ^ j * (N : ℝ) ^ (3 / 10 : ℝ) := mul_pos h2j hb
  have hXpos : 0 < Xj := lt_of_lt_of_le hXj hX
  have hq0 : 0 ≤ 2 * (N : ℝ) ^ (11 / 30 : ℝ) / Xj := by
    have : 0 < (N : ℝ) ^ (11 / 30 : ℝ) := Real.rpow_pos_of_pos hNpos _
    positivity
  have hq : 2 * (N : ℝ) ^ (11 / 30 : ℝ) / Xj ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ) * (1 / 2 : ℝ) ^ j := by
    rw [hab]
    calc 2 * ((N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) ^ (3 / 10 : ℝ)) / Xj
        ≤ 2 * ((N : ℝ) ^ (1 / 15 : ℝ) * (N : ℝ) ^ (3 / 10 : ℝ)) /
            (2 ^ j * (N : ℝ) ^ (3 / 10 : ℝ)) :=
          div_le_div_of_nonneg_left (by positivity) hXj hX
      _ = 2 * (N : ℝ) ^ (1 / 15 : ℝ) * (1 / 2 : ℝ) ^ j := by
          rw [one_div_pow]
          field_simp <;> ring
  have hq4 : (2 * (N : ℝ) ^ (11 / 30 : ℝ) / Xj) ^ 4 ≤
      (2 * (N : ℝ) ^ (1 / 15 : ℝ) * (1 / 2 : ℝ) ^ j) ^ 4 :=
    pow_le_pow_left₀ hq0 hq 4
  have hr4 : ((1 / 2 : ℝ) ^ j) ^ 4 = (1 / 16 : ℝ) ^ j := by
    rw [← pow_mul, mul_comm, pow_mul]
    norm_num
  have hexp : (2 * (N : ℝ) ^ (1 / 15 : ℝ) * (1 / 2 : ℝ) ^ j) ^ 4 =
      16 * (N : ℝ) ^ (4 / 15 : ℝ) * (1 / 16 : ℝ) ^ j := by
    rw [mul_pow, mul_pow, hr4, ha4]
    norm_num
  calc (max 1 (2 * (N : ℝ) ^ (11 / 30 : ℝ) / Xj)) ^ 4
      ≤ 1 + (2 * (N : ℝ) ^ (11 / 30 : ℝ) / Xj) ^ 4 := max_one_pow_four_le _ hq0
    _ ≤ 1 + (2 * (N : ℝ) ^ (1 / 15 : ℝ) * (1 / 2 : ℝ) ^ j) ^ 4 := by linarith
    _ = 1 + 16 * (N : ℝ) ^ (4 / 15 : ℝ) * (1 / 16 : ℝ) ^ j := by rw [hexp]

/-- **Dyadic geometric sum of the table factors.**  Over shells `X_j ≥ 2^j N^{3/10}`
(`j < J`), `∑ (max 1 (2N^{11/30}/X_j))^4 ≤ J + 18 N^{4/15}`.  The bottom shell dominates:
`N^{4/15} = H^4`. -/
theorem cubic_table_budget_sum_le (N : ℕ) (hN : 0 < N) (X : ℕ → ℝ)
    (hX : ∀ j, 2 ^ j * (N : ℝ) ^ (3 / 10 : ℝ) ≤ X j) (J : ℕ) :
    ∑ j ∈ Finset.range J, (max 1 (2 * (N : ℝ) ^ (11 / 30 : ℝ) / X j)) ^ 4 ≤
      (J : ℝ) + 18 * (N : ℝ) ^ (4 / 15 : ℝ) := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hA : 0 ≤ (N : ℝ) ^ (4 / 15 : ℝ) := (Real.rpow_pos_of_pos hNpos _).le
  calc ∑ j ∈ Finset.range J, (max 1 (2 * (N : ℝ) ^ (11 / 30 : ℝ) / X j)) ^ 4
      ≤ ∑ j ∈ Finset.range J, (1 + 16 * (N : ℝ) ^ (4 / 15 : ℝ) * (1 / 16 : ℝ) ^ j) :=
        Finset.sum_le_sum (fun j _ => cubic_table_term_le N hN (X j) j (hX j))
    _ = (J : ℝ) + 16 * (N : ℝ) ^ (4 / 15 : ℝ) * ∑ j ∈ Finset.range J, (1 / 16 : ℝ) ^ j := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum]
        simp
    _ ≤ (J : ℝ) + 16 * (N : ℝ) ^ (4 / 15 : ℝ) * (16 / 15) := by
        have := geom_sixteenth_le J
        have h16 : 0 ≤ 16 * (N : ℝ) ^ (4 / 15 : ℝ) := by positivity
        nlinarith [mul_le_mul_of_nonneg_left this h16]
    _ ≤ (J : ℝ) + 18 * (N : ℝ) ^ (4 / 15 : ℝ) := by nlinarith

/-- **Balanced table budget.**  If the polylog factor `P` satisfies `19 P ≤ N^{1/30}` and the
number of shells is `≤ N^{4/15}`, the total table cost `P (J + 18 N^{4/15})` is `≤ N^{3/10}`. -/
theorem cubic_table_budget_balanced (N : ℕ) (hN : 0 < N) (J : ℕ) (P : ℝ) (hP : 0 ≤ P)
    (hJ : (J : ℝ) ≤ (N : ℝ) ^ (4 / 15 : ℝ))
    (hPN : 19 * P ≤ (N : ℝ) ^ (1 / 30 : ℝ)) :
    P * ((J : ℝ) + 18 * (N : ℝ) ^ (4 / 15 : ℝ)) ≤ (N : ℝ) ^ (3 / 10 : ℝ) := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hA : 0 ≤ (N : ℝ) ^ (4 / 15 : ℝ) := (Real.rpow_pos_of_pos hNpos _).le
  have e : (N : ℝ) ^ (1 / 30 : ℝ) * (N : ℝ) ^ (4 / 15 : ℝ) = (N : ℝ) ^ (3 / 10 : ℝ) := by
    rw [← Real.rpow_add hNpos]
    norm_num
  calc P * ((J : ℝ) + 18 * (N : ℝ) ^ (4 / 15 : ℝ))
      ≤ P * (19 * (N : ℝ) ^ (4 / 15 : ℝ)) := mul_le_mul_of_nonneg_left (by linarith) hP
    _ = (19 * P) * (N : ℝ) ^ (4 / 15 : ℝ) := by ring
    _ ≤ (N : ℝ) ^ (1 / 30 : ℝ) * (N : ℝ) ^ (4 / 15 : ℝ) := mul_le_mul_of_nonneg_right hPN hA
    _ = (N : ℝ) ^ (3 / 10 : ℝ) := e

end ThreeTen
end DirichletDivisor
