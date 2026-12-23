module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleParamsSized

@[expose] public section

set_option linter.style.whitespace false

/-!
# One pair of truncation orders for all `i ≤ j`

The Airy evaluators (`airy_eval_real_saddle`) use a single `(n, nE)` for the whole sum over
`i ≤ j`.  Here the orders are sized for the top index `j` and the cap `U ≥ T`, and
`saddleTotalErr i … n nE ≤ ε` is proved for every `i ≤ j` from the hypotheses stated at `j`
(each budget is monotone in `i`, and in `T ≤ U`).
-/

namespace DirichletDivisor
namespace ThreeTen

theorem saddleTotalErr_uniform (j : ℕ) (c β K R T T' U ε : ℝ)
    (hε : 0 < ε) (hβ : 0 < β) (hK : 0 < K) (hR1 : 1 ≤ R)
    (hT : 0 < T) (hT' : 0 < T') (hTU : T ≤ U) (hU1 : 1 ≤ U)
    (hK1 : 1 ≤ K) (hcK : |c| * K ≤ β / 3)
    (hb : 1 ≤ 2 * (2 * Real.pi * β)) (hbT : 1 ≤ 2 * (2 * Real.pi * β) * T)
    (hpbK : 1 ≤ Real.pi * β * K) (h1 : 1 ≤ 2 * Real.pi * K * β)
    (hQ : 4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1)
    (hA : Real.log (R ^ (j + 1) / (ε / 6)) ≤ Real.pi * β * T ^ 2)
    (hΛ : Real.log (satNBound (24 * U ^ (j + 1)) ε) +
        satNBound (24 * U ^ (j + 1)) ε * Real.log (max 1 (2 * Real.pi * |c|)) +
        ((j : ℝ) + 3 * satNBound (24 * U ^ (j + 1)) ε + 1) *
          Real.log ((j : ℝ) + 3 * satNBound (24 * U ^ (j + 1)) ε + 1) +
        ((j : ℝ) + 3 * satNBound (24 * U ^ (j + 1)) ε) * Real.log U +
        Real.log (6 / ε) ≤ 2 * Real.pi * β * T ^ 2)
    (hDb : (j : ℝ) * Real.log (2 * K) + Real.log (6 / ε) ≤ Real.pi * β * K * T')
    (hGB : ((j : ℝ) + 3 * satNBound (24 * ((2 * K) ^ j / (Real.pi * β * K))) ε + 1) *
        Real.log ((j : ℝ) + 3 * satNBound (24 * ((2 * K) ^ j / (Real.pi * β * K))) ε + 1) +
      ((j : ℝ) + 3 * satNBound (24 * ((2 * K) ^ j / (Real.pi * β * K))) ε) *
        Real.log (max 1 T') +
      (j : ℝ) * Real.log (K + 1) + 15 * β + Real.log (6 / ε) ≤
      2 * Real.pi * K * β * T') :
    ∃ n nE : ℕ, 1 ≤ n ∧ 1 ≤ nE ∧ (n : ℝ) ≤ satNBound (24 * U ^ (j + 1)) ε ∧
      (nE : ℝ) ≤ satNBound (24 * ((2 * K) ^ j / (Real.pi * β * K))) ε ∧
      ∀ i : ℕ, i ≤ j → saddleTotalErr i c β K R T T' n nE ≤ ε := by
  have hR : 0 < R := by linarith
  have hU0 : 0 < U := by linarith
  have hpb : 0 < Real.pi * β := mul_pos Real.pi_pos hβ
  have hCB : 0 < 24 * U ^ (j + 1) := by positivity
  have hCE : 0 < 24 * ((2 * K) ^ j / (Real.pi * β * K)) := by positivity
  obtain ⟨n, hn1, hn2, hn3⟩ := exists_trunc_order ε _ hε hCB
  obtain ⟨nE, hE1, hE2, hE3⟩ := exists_trunc_order ε _ hε hCE
  refine ⟨n, nE, hn1, hE1, hn3, hE3, ?_⟩
  intro i hij
  have hnN : (n : ℝ) ≤ satNBound (24 * U ^ (j + 1)) ε := hn3
  have hEN : (nE : ℝ) ≤ satNBound (24 * ((2 * K) ^ j / (Real.pi * β * K))) ε := hE3
  set N := satNBound (24 * U ^ (j + 1)) ε with hN
  set NE := satNBound (24 * ((2 * K) ^ j / (Real.pi * β * K))) ε with hNE
  have hn1' : (1 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn1
  have hE1' : (1 : ℝ) ≤ (nE : ℝ) := by exact_mod_cast hE1
  have hi0 : (0 : ℝ) ≤ (i : ℝ) := Nat.cast_nonneg i
  have hij' : (i : ℝ) ≤ (j : ℝ) := by exact_mod_cast hij
  have hlogM : 0 ≤ Real.log (max 1 (2 * Real.pi * |c|)) := Real.log_nonneg (le_max_left _ _)
  have hlogT' : 0 ≤ Real.log (max 1 T') := Real.log_nonneg (le_max_left _ _)
  have hlogU : 0 ≤ Real.log U := Real.log_nonneg hU1
  have hlog2K : 0 ≤ Real.log (2 * K) := Real.log_nonneg (by linarith)
  have hlogK1 : 0 ≤ Real.log (K + 1) := Real.log_nonneg (by linarith)
  -- hB
  have hB : 24 * T ^ (i + 1) ≤ ε * 2 ^ n := by
    have : T ^ (i + 1) ≤ U ^ (j + 1) :=
      le_trans (pow_le_pow_left₀ hT.le hTU _) (pow_le_pow_right₀ hU1 (by omega))
    linarith
  -- hA
  have hAi : Real.log (R ^ (i + 1) / (ε / 6)) ≤ Real.pi * β * T ^ 2 := by
    refine le_trans (Real.log_le_log (by positivity) ?_) hA
    exact div_le_div_of_nonneg_right (pow_le_pow_right₀ hR1 (by omega)) (by positivity)
  -- hC
  have hC : Real.log (((n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
      (((i + 3 * n + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ (i + 3 * n)) / (ε / 6)) ≤
      2 * Real.pi * β * T ^ 2 := by
    have hM0 : 0 < max 1 (2 * Real.pi * |c|) := lt_of_lt_of_le one_pos (le_max_left _ _)
    have hT0 : 0 < max 1 T := lt_of_lt_of_le one_pos (le_max_left _ _)
    have hn0 : (0 : ℝ) < (n : ℝ) := by linarith
    have hF : (((i + 3 * n + 1).factorial : ℕ) : ℝ) ≤ (((j + 3 * n + 1).factorial : ℕ) : ℝ) := by
      exact_mod_cast Nat.factorial_le (by omega)
    have hFpos : (0 : ℝ) < (((i + 3 * n + 1).factorial : ℕ) : ℝ) := by
      exact_mod_cast Nat.factorial_pos _
    have hmaxTU : max 1 T ≤ max 1 U := max_le_max le_rfl hTU
    have hP : (max 1 T) ^ (i + 3 * n) ≤ (max 1 U) ^ (j + 3 * n) :=
      le_trans (pow_le_pow_left₀ hT0.le hmaxTU _)
        (pow_le_pow_right₀ (le_max_left _ _) (by omega))
    have hMn : 0 < (max 1 (2 * Real.pi * |c|)) ^ n := pow_pos hM0 n
    have h1' : (n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ) ≤
        (n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((j + 3 * n + 1).factorial : ℕ) : ℝ) :=
      mul_le_mul_of_nonneg_left hF (by positivity)
    have hle : (n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ (i + 3 * n) ≤
        (n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((j + 3 * n + 1).factorial : ℕ) : ℝ) * (max 1 U) ^ (j + 3 * n) :=
      mul_le_mul h1' hP (by positivity) (by positivity)
    have hlog := Real.log_le_log (by positivity)
      (div_le_div_of_nonneg_right hle (show (0 : ℝ) ≤ ε / 6 by positivity))
    refine le_trans hlog (le_trans (log_closedC_le j c U ε n hn1 hε) (le_trans ?_ hΛ))
    rw [max_eq_right hU1]
    have a1 : Real.log (n : ℝ) ≤ Real.log N := Real.log_le_log (by linarith) hnN
    have a2 : (n : ℝ) * Real.log (max 1 (2 * Real.pi * |c|)) ≤
        N * Real.log (max 1 (2 * Real.pi * |c|)) := mul_le_mul_of_nonneg_right hnN hlogM
    have hj0 : (0 : ℝ) ≤ (j : ℝ) := Nat.cast_nonneg j
    have a3 := mul_log_mono ((j : ℝ) + 3 * n + 1) ((j : ℝ) + 3 * N + 1)
      (by linarith) (by linarith)
    have a4 : ((j : ℝ) + 3 * n) * Real.log U ≤ ((j : ℝ) + 3 * N) * Real.log U :=
      mul_le_mul_of_nonneg_right (by linarith) hlogU
    linarith
  -- hDb
  have hDbi : (i : ℝ) * Real.log (2 * K) + Real.log (6 / ε) ≤ Real.pi * β * K * T' := by
    have := mul_le_mul_of_nonneg_right hij' hlog2K
    linarith
  -- hE
  have hEi : 24 * ((2 * K) ^ i / (Real.pi * β * K)) ≤ ε * 2 ^ nE := by
    have : (2 * K) ^ i / (Real.pi * β * K) ≤ (2 * K) ^ j / (Real.pi * β * K) :=
      div_le_div_of_nonneg_right (pow_le_pow_right₀ (by linarith) hij) (by positivity)
    linarith
  -- hGb
  have hGbi : Real.log (((i + 3 * nE + 1).factorial : ℕ) : ℝ) +
      ((i + 3 * nE : ℕ) : ℝ) * Real.log (max 1 T') +
      (i : ℝ) * Real.log (K + 1) + 15 * β + Real.log (6 / ε) ≤
      2 * Real.pi * K * β * T' := by
    have hFpos : (0 : ℝ) < (((i + 3 * nE + 1).factorial : ℕ) : ℝ) := by
      exact_mod_cast Nat.factorial_pos _
    have hF : (((i + 3 * nE + 1).factorial : ℕ) : ℝ) ≤ (((j + 3 * nE + 1).factorial : ℕ) : ℝ) := by
      exact_mod_cast Nat.factorial_le (by omega)
    have hlf : Real.log (((i + 3 * nE + 1).factorial : ℕ) : ℝ) ≤
        Real.log (((j + 3 * nE + 1).factorial : ℕ) : ℝ) := Real.log_le_log hFpos hF
    have hfac := log_factorial_le (j + 3 * nE + 1)
    push_cast at hfac hlf ⊢
    have hj0 : (0 : ℝ) ≤ (j : ℝ) := Nat.cast_nonneg j
    have a3 := mul_log_mono ((j : ℝ) + 3 * nE + 1) ((j : ℝ) + 3 * NE + 1)
      (by linarith) (by linarith)
    have a4 : ((j : ℝ) + 3 * nE) * Real.log (max 1 T') ≤
        ((j : ℝ) + 3 * NE) * Real.log (max 1 T') :=
      mul_le_mul_of_nonneg_right (by linarith) hlogT'
    have b4 : ((i : ℝ) + 3 * nE) * Real.log (max 1 T') ≤
        ((j : ℝ) + 3 * nE) * Real.log (max 1 T') :=
      mul_le_mul_of_nonneg_right (by linarith) hlogT'
    have b5 : (i : ℝ) * Real.log (K + 1) ≤ (j : ℝ) * Real.log (K + 1) :=
      mul_le_mul_of_nonneg_right hij' hlogK1
    linarith
  exact saddleTotalErr_le_budget_gen i c β K R T T' n nE ε hε hβ hK hR hT hT' hK1 hcK hn1 hE1 hb
    hbT hpbK h1 hQ hAi hB hC hDbi hEi hGbi

end ThreeTen
end DirichletDivisor
