module

public import DirichletDivisor.FrequencyLocalized.CubicSaddleClosedGeneral
public import DirichletDivisor.FrequencyLocalized.CubicSaddleParamsPolylog

@[expose] public section

set_option linter.style.whitespace false

/-!
# Truncation orders of logarithmic size for the general-cutoff saddle bound

For arbitrary cutoffs `T, T' > 0`, `saddleTotalErr_le_sized` chooses the two truncation orders
`n, nE` (with `24 T^(i+1) ≤ ε 2^n`, `24 (2K)^i/(π β K) ≤ ε 2^nE`) and shows
`saddleTotalErr ≤ ε`, provided three explicit *polylog budget inequalities* hold, in which the
orders appear only through their upper bounds `N = max 0 (log₂ (C/ε)) + 2`:

* `πβT² ≥ log (R^(i+1)/(ε/6))`;
* `2πβT² ≥ log N + N log M + (i+3N+1) log (i+3N+1) + (i+3N) log (max 1 T) + log (6/ε)`;
* `πβKT' ≥ i log 2K + log (6/ε)`;
* `2πKβT' ≥ (i+3N_E+1) log (i+3N_E+1) + (i+3N_E) log (max 1 T') + i log (K+1) + 15β + log (6/ε)`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The upper bound for the truncation order produced by `exists_trunc_order`. -/
noncomputable def satNBound (C ε : ℝ) : ℝ := max 0 (Real.logb 2 (C / ε)) + 2

theorem mul_log_mono (a b : ℝ) (ha : 1 ≤ a) (hab : a ≤ b) :
    a * Real.log a ≤ b * Real.log b := by
  have hpa : 0 < a := by linarith
  exact mul_le_mul hab (Real.log_le_log hpa hab) (Real.log_nonneg ha) (by linarith)

theorem log_closedC_le (i : ℕ) (c T ε : ℝ) (n : ℕ) (hn : 1 ≤ n) (hε : 0 < ε) :
    Real.log (((n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ (i + 3 * n)) / (ε / 6)) ≤
      Real.log (n : ℝ) + (n : ℝ) * Real.log (max 1 (2 * Real.pi * |c|)) +
        ((i : ℝ) + 3 * n + 1) * Real.log ((i : ℝ) + 3 * n + 1) +
        ((i : ℝ) + 3 * n) * Real.log (max 1 T) + Real.log (6 / ε) := by
  have hn0 : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hM0 : 0 < max 1 (2 * Real.pi * |c|) := lt_of_lt_of_le one_pos (le_max_left _ _)
  have hT0 : 0 < max 1 T := lt_of_lt_of_le one_pos (le_max_left _ _)
  have hF : 0 < (((i + 3 * n + 1).factorial : ℕ) : ℝ) := by
    exact_mod_cast Nat.factorial_pos _
  have h6ε : 0 < 6 / ε := by positivity
  have hMn := pow_pos hM0 n
  have hTk := pow_pos hT0 (i + 3 * n)
  have heq : ((n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ (i + 3 * n)) / (ε / 6) =
      (n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ (i + 3 * n) * (6 / ε) := by
    field_simp
  rw [heq,
    Real.log_mul (mul_pos (mul_pos (mul_pos hn0 hMn) hF) hTk).ne' h6ε.ne',
    Real.log_mul (mul_pos (mul_pos hn0 hMn) hF).ne' hTk.ne',
    Real.log_mul (mul_pos hn0 hMn).ne' hF.ne',
    Real.log_mul hn0.ne' hMn.ne', Real.log_pow, Real.log_pow]
  have hfac := log_factorial_le (i + 3 * n + 1)
  push_cast at hfac ⊢
  linarith

/-- Truncation orders of logarithmic size with `saddleTotalErr ≤ ε`, for arbitrary cutoffs. -/
theorem saddleTotalErr_le_sized (i : ℕ) (c β K R T T' ε : ℝ)
    (hε : 0 < ε) (hβ : 0 < β) (hK : 0 < K) (hR : 0 < R)
    (hT : 0 < T) (hT' : 0 < T')
    (hK1 : 1 ≤ K) (hcK : |c| * K ≤ β / 3)
    (hb : 1 ≤ 2 * (2 * Real.pi * β)) (hbT : 1 ≤ 2 * (2 * Real.pi * β) * T)
    (hpbK : 1 ≤ Real.pi * β * K) (h1 : 1 ≤ 2 * Real.pi * K * β)
    (hQ : 4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1)
    (hA : Real.log (R ^ (i + 1) / (ε / 6)) ≤ Real.pi * β * T ^ 2)
    (hΛ : Real.log (satNBound (24 * T ^ (i + 1)) ε) +
        satNBound (24 * T ^ (i + 1)) ε * Real.log (max 1 (2 * Real.pi * |c|)) +
        ((i : ℝ) + 3 * satNBound (24 * T ^ (i + 1)) ε + 1) *
          Real.log ((i : ℝ) + 3 * satNBound (24 * T ^ (i + 1)) ε + 1) +
        ((i : ℝ) + 3 * satNBound (24 * T ^ (i + 1)) ε) * Real.log (max 1 T) +
        Real.log (6 / ε) ≤ 2 * Real.pi * β * T ^ 2)
    (hDb : (i : ℝ) * Real.log (2 * K) + Real.log (6 / ε) ≤ Real.pi * β * K * T')
    (hGB : ((i : ℝ) + 3 * satNBound (24 * ((2 * K) ^ i / (Real.pi * β * K))) ε + 1) *
        Real.log ((i : ℝ) + 3 * satNBound (24 * ((2 * K) ^ i / (Real.pi * β * K))) ε + 1) +
      ((i : ℝ) + 3 * satNBound (24 * ((2 * K) ^ i / (Real.pi * β * K))) ε) *
        Real.log (max 1 T') +
      (i : ℝ) * Real.log (K + 1) + 15 * β + Real.log (6 / ε) ≤
      2 * Real.pi * K * β * T') :
    ∃ n nE : ℕ, 1 ≤ n ∧ 1 ≤ nE ∧ (n : ℝ) ≤ satNBound (24 * T ^ (i + 1)) ε ∧
      (nE : ℝ) ≤ satNBound (24 * ((2 * K) ^ i / (Real.pi * β * K))) ε ∧
      saddleTotalErr i c β K R T T' n nE ≤ ε := by
  have hCB : 0 < 24 * T ^ (i + 1) := by positivity
  have hCE : 0 < 24 * ((2 * K) ^ i / (Real.pi * β * K)) := by positivity
  obtain ⟨n, hn1, hn2, hn3⟩ := exists_trunc_order ε _ hε hCB
  obtain ⟨nE, hE1, hE2, hE3⟩ := exists_trunc_order ε _ hε hCE
  refine ⟨n, nE, hn1, hE1, hn3, hE3, ?_⟩
  set N := satNBound (24 * T ^ (i + 1)) ε with hN
  set NE := satNBound (24 * ((2 * K) ^ i / (Real.pi * β * K))) ε with hNE
  have hn1' : (1 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn1
  have hE1' : (1 : ℝ) ≤ (nE : ℝ) := by exact_mod_cast hE1
  have hnN : (n : ℝ) ≤ N := hn3
  have hEN : (nE : ℝ) ≤ NE := hE3
  have hlogM : 0 ≤ Real.log (max 1 (2 * Real.pi * |c|)) := Real.log_nonneg (le_max_left _ _)
  have hlogT : 0 ≤ Real.log (max 1 T) := Real.log_nonneg (le_max_left _ _)
  have hlogT' : 0 ≤ Real.log (max 1 T') := Real.log_nonneg (le_max_left _ _)
  have hC : Real.log (((n : ℝ) * (max 1 (2 * Real.pi * |c|)) ^ n *
        (((i + 3 * n + 1).factorial : ℕ) : ℝ) * (max 1 T) ^ (i + 3 * n)) / (ε / 6)) ≤
      2 * Real.pi * β * T ^ 2 := by
    refine le_trans (log_closedC_le i c T ε n hn1 hε) (le_trans ?_ hΛ)
    have a1 : Real.log (n : ℝ) ≤ Real.log N := Real.log_le_log (by linarith) hnN
    have a2 : (n : ℝ) * Real.log (max 1 (2 * Real.pi * |c|)) ≤
        N * Real.log (max 1 (2 * Real.pi * |c|)) :=
      mul_le_mul_of_nonneg_right hnN hlogM
    have a3 := mul_log_mono ((i : ℝ) + 3 * n + 1) ((i : ℝ) + 3 * N + 1)
      (by have : (0 : ℝ) ≤ (i : ℝ) := Nat.cast_nonneg i; linarith) (by linarith)
    have a4 : ((i : ℝ) + 3 * n) * Real.log (max 1 T) ≤
        ((i : ℝ) + 3 * N) * Real.log (max 1 T) :=
      mul_le_mul_of_nonneg_right (by linarith) hlogT
    linarith
  have hGb : Real.log (((i + 3 * nE + 1).factorial : ℕ) : ℝ) +
      ((i + 3 * nE : ℕ) : ℝ) * Real.log (max 1 T') +
      (i : ℝ) * Real.log (K + 1) + 15 * β + Real.log (6 / ε) ≤
      2 * Real.pi * K * β * T' := by
    have hfac := log_factorial_le (i + 3 * nE + 1)
    push_cast at hfac ⊢
    have a3 := mul_log_mono ((i : ℝ) + 3 * nE + 1) ((i : ℝ) + 3 * NE + 1)
      (by have : (0 : ℝ) ≤ (i : ℝ) := Nat.cast_nonneg i; linarith) (by linarith)
    have a4 : ((i : ℝ) + 3 * nE) * Real.log (max 1 T') ≤
        ((i : ℝ) + 3 * NE) * Real.log (max 1 T') :=
      mul_le_mul_of_nonneg_right (by linarith) hlogT'
    linarith
  exact saddleTotalErr_le_budget_gen i c β K R T T' n nE ε hε hβ hK hR hT hT' hK1 hcK hn1 hE1 hb
    hbT hpbK h1 hQ hA hn2 hC hDb hE2 hGb

end ThreeTen
end DirichletDivisor
