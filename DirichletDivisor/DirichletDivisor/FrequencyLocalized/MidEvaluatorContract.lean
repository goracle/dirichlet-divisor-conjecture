module

public import DirichletDivisor.FrequencyLocalized.LowEvaluatorContract

@[expose] public section

set_option linter.style.whitespace false

/-!
# Middle band: the cubic evaluator contract, and everything downstream of it

`LowEvaluatorContract` packages the low band's remaining external input (a polylog-time
quadratic evaluator) as `LowEvaluatorFamily` and closes both the accuracy ledger and the cost
bound from it.  This file supplies the middle-band counterpart.

The middle band needs, for each block, the cubic prefix moments
`μ_m = ∑_{k<s} (k/K)^m e(q₁ k/K + q₂ (k/K)² + q₃ (k/K)³)` for `m ≤ cubicShellMomentDegree N`, at
every harmonic `h ≤ cubicCutoff N` and every dyadic block.  `MidEvaluatorFamily` packages exactly
what such an evaluator must deliver:

* `eval N` — the evaluator at scale `N` (arguments `K s m q₁ q₂ q₃`);
* accuracy `midEvalEps N Y = 1 / (N · Cc · S)` on every moment the middle band queries, where
  `Cc = 2Y · exp(2π(1/2+2))` is the coefficient mass and `S = 6(⌊log₂Y⌋+1)N^{7/30}`;
* per-query cost `cost N ≤ K0 (log N)^j`.

As with the low band, nothing here constructs the evaluator; `LowMidEvaluatorBridge` already
supplies one such evaluator (with accuracy `2ε` in place of `ε`) from any paper-form Hiary cubic
evaluator meeting `PaperCubicAccuracy`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The moment accuracy the middle band requires: `1 / (N · Cc · S)`. -/
noncomputable def midEvalEps (N Y : ℕ) : ℝ :=
  1 / ((N : ℝ) * (2 * (Y : ℝ) * Real.exp (2 * Real.pi * (1 / 2 + 2))) *
    (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N))

/-- A middle-band cubic evaluator family: accuracy `midEvalEps` and polylog per-query cost. -/
structure MidEvaluatorFamily where
  /-- The evaluator at scale `N`, with arguments `K s m q₁ q₂ q₃`. -/
  eval : ℕ → ℕ → ℕ → ℕ → ℤ → ℤ → ℤ → ℂ
  /-- Per-query cost at scale `N`. -/
  cost : ℕ → ℝ
  K0 : ℝ
  j : ℕ
  hK0 : 0 ≤ K0
  hcost0 : ∀ N, 0 ≤ cost N
  hcost : ∀ N : ℕ, 2 ^ 36 ≤ N → cost N ≤ K0 * (Real.log (N : ℝ)) ^ j
  hacc : ∀ N Y : ℕ, 2 ^ 36 ≤ N → 0 < Y → Y ≤ N →
    ∀ h ∈ Finset.Icc 1 (cubicCutoff N), ∀ p ∈ cubicDyadicBlocks N Y,
      ∀ m ≤ cubicShellMomentDegree N,
      ‖eval N (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2)
          (cubicShellKey3 h N p.1 p.2) -
        cubicPrefixMoment (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2)
          (cubicShellKey3 h N p.1 p.2)‖ ≤ midEvalEps N Y

/-- **Middle band closed, given an evaluator family.**  The weighted oracle error of the middle
band is `≤ 1/N`. -/
theorem MidEvaluatorFamily.oracle_error_le_inv (F : MidEvaluatorFamily)
    (N Y : ℕ) (hN : 2 ^ 36 ≤ N) (hY : 0 < Y) (hYN : Y ≤ N) :
    ∑ h ∈ Finset.Icc 1 (cubicCutoff N), (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖cubicShellOracleBlock (F.eval N) N p.1 h p.2 (cubicBlockLength N p.1) -
            cubicShellTaylorBlock N p.1 h p.2 (cubicBlockLength N p.1)‖ ≤
      1 / (N : ℝ) := by
  have hN0 : 0 < N := lt_of_lt_of_le (by norm_num) hN
  have hNr : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN0
  have hYr : (0 : ℝ) < (Y : ℝ) := by exact_mod_cast hY
  have hCc : 0 < 2 * (Y : ℝ) * Real.exp (2 * Real.pi * (1 / 2 + 2)) :=
    mul_pos (by positivity) (Real.exp_pos _)
  have hS : 0 < 6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N :=
    mul_pos (by positivity) (cubicScale_pos N hN0)
  have hε0 : 0 ≤ midEvalEps N Y := by
    unfold midEvalEps
    exact div_nonneg zero_le_one (mul_pos (mul_pos hNr hCc) hS).le
  exact cubicShell_oracle_error_le_inv_closed (F.eval N) (midEvalEps N Y) N Y hN
    (Finset.Icc 1 (cubicCutoff N)) (Finset.Subset.refl _) hε0 (F.hacc N Y hN hY hYN)
    (oracle_eps_sufficient N hN0 (midEvalEps N Y)
      (2 * (Y : ℝ) * Real.exp (2 * Real.pi * (1 / 2 + 2)))
      (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) hCc hS
      (by unfold midEvalEps; exact le_rfl))

/-- The middle band's own moment queries at cost `c` per query: `≤ 300000 N^{3/10} (log N)^2 c`.
Unlike the low band this needs no cutoff parameter `C`: every harmonic `h ≤ cubicCutoff N` is
charged, and `log₂ N` is already polylogarithmic in `N`. -/
theorem midBand_eval_cost_le (N Y : ℕ) (hN : 2 ^ 36 ≤ N) (hYN : Y ≤ N) (c : ℝ) (hc : 0 ≤ c) :
    ((cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)) *
        ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ) * c
    ≤ 300000 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ 2 * c := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  have hq := cubicDyadicBlocks_queryCount_le N Y hN
  have hlog1 : (1 : ℝ) ≤ Real.log (N : ℝ) := by
    have h36 : Real.log ((2 : ℝ) ^ 36) = 36 * Real.log 2 := by
      rw [Real.log_pow]; norm_num
    have hle : Real.log ((2 : ℝ) ^ 36) ≤ Real.log (N : ℝ) :=
      Real.log_le_log (by positivity) (by exact_mod_cast hN)
    have h2 := Real.log_two_gt_d9
    linarith
  set ℓ := Real.log (N : ℝ) with hℓ
  have hlogN : (Nat.log 2 N : ℝ) ≤ 2 * ℓ := natLog_two_le N N hN1 le_rfl
  have hlogY : (Nat.log 2 Y : ℝ) ≤ 2 * ℓ := natLog_two_le N Y hN1 hYN
  have hP : (0 : ℝ) ≤ (N : ℝ) ^ (3 / 10 : ℝ) := Real.rpow_nonneg (Nat.cast_nonneg _) _
  have ha : (Nat.log 2 Y : ℝ) + 1 ≤ 3 * ℓ := by linarith
  have hd : ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ) ≤ 7742 * ℓ := by
    push_cast
    nlinarith
  have hd0 : (0 : ℝ) ≤ ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ) := by positivity
  have hprod : ((Nat.log 2 Y : ℝ) + 1) * ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ) ≤
      (3 * ℓ) * (7742 * ℓ) :=
    mul_le_mul ha hd hd0 (by linarith)
  have hmain : 6 * (N : ℝ) ^ (3 / 10 : ℝ) * ((Nat.log 2 Y : ℝ) + 1) *
      ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ) ≤ 300000 * (N : ℝ) ^ (3 / 10 : ℝ) * ℓ ^ 2 := by
    calc 6 * (N : ℝ) ^ (3 / 10 : ℝ) * ((Nat.log 2 Y : ℝ) + 1) *
          ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ)
        = 6 * (N : ℝ) ^ (3 / 10 : ℝ) *
            (((Nat.log 2 Y : ℝ) + 1) * ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ)) := by ring
      _ ≤ 6 * (N : ℝ) ^ (3 / 10 : ℝ) * ((3 * ℓ) * (7742 * ℓ)) :=
          mul_le_mul_of_nonneg_left hprod (by positivity)
      _ = 139356 * ((N : ℝ) ^ (3 / 10 : ℝ) * ℓ ^ 2) := by ring
      _ ≤ 300000 * ((N : ℝ) ^ (3 / 10 : ℝ) * ℓ ^ 2) := by
          nlinarith [mul_nonneg hP (sq_nonneg ℓ)]
      _ = 300000 * (N : ℝ) ^ (3 / 10 : ℝ) * ℓ ^ 2 := by ring
  exact mul_le_mul_of_nonneg_right ((mul_le_mul_of_nonneg_right hq hd0).trans hmain) hc

/-- **Middle-band evaluator cost, polylog per query.**  With an evaluator family of per-query
cost `≤ K0 (log N)^j`, the middle band's total evaluator cost is `≤ 300000 K0 N^{3/10} (log N)^{2+j}`. -/
theorem MidEvaluatorFamily.mid_cost_le (F : MidEvaluatorFamily)
    (N Y : ℕ) (hN : 2 ^ 36 ≤ N) (hYN : Y ≤ N) :
    ((cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)) *
        ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ) * F.cost N
    ≤ 300000 * F.K0 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ (2 + F.j) := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  have hℓ : 0 ≤ Real.log (N : ℝ) := Real.log_nonneg (by exact_mod_cast hN1)
  have hP : (0 : ℝ) ≤ (N : ℝ) ^ (3 / 10 : ℝ) := Real.rpow_nonneg (Nat.cast_nonneg _) _
  have h := midBand_eval_cost_le N Y hN hYN (F.cost N) (F.hcost0 N)
  have hc := F.hcost N hN
  have hnn : 0 ≤ 300000 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ 2 :=
    mul_nonneg (mul_nonneg (by norm_num) hP) (sq_nonneg _)
  calc _ ≤ 300000 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ 2 * F.cost N := h
    _ ≤ 300000 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ 2 *
          (F.K0 * (Real.log (N : ℝ)) ^ F.j) := mul_le_mul_of_nonneg_left hc hnn
    _ = 300000 * F.K0 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ (2 + F.j) := by
        rw [pow_add]; ring

end ThreeTen
end DirichletDivisor
