module

public import DirichletDivisor.FrequencyLocalized.LowMidEvalCost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Low band: the quadratic evaluator contract, and everything downstream of it

The low band (`q₃ = 0`) needs, for each block, the quadratic prefix moments
`μ_m = ∑_{k<s} (k/K)^m e(q₁ k/K + q₂ (k/K)²)` for `m ≤ lowShellMomentDegree N L`.  Constructing an
evaluator with polylogarithmic per-query cost is the remaining external input of the low band.

`LowEvaluatorFamily C` packages exactly what such an evaluator must deliver, at `L = ⌈(log N)^C⌉`:

* `eval N` — the evaluator at scale `N` (arguments `K s m q₁ q₂`);
* accuracy `lowEvalEps C N Y = 1 / (N · Cc · S)` on every moment the low band queries, where
  `Cc = 2Y · exp(2π(L+2))` is the coefficient mass and `S = 6(⌊log₂Y⌋+1)N^{7/30}`
  (so `log (1/ε) = O(L + log N)` bits);
* per-query cost `cost N ≤ K0 (log N)^j`.

Theorems below show that any such family closes the low-band oracle error at `≤ 1/N` and bills the
low band at `N^{3/10}` times a polylogarithm.  Nothing here constructs the evaluator.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The moment accuracy the low band requires: `1 / (N · Cc · S)`. -/
noncomputable def lowEvalEps (C N Y : ℕ) : ℝ :=
  1 / ((N : ℝ) * (2 * (Y : ℝ) * Real.exp (2 * Real.pi * ((lowBandL N C : ℝ) + 2))) *
    (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N))

/-- A low-band quadratic evaluator family: accuracy `lowEvalEps` and polylog per-query cost. -/
structure LowEvaluatorFamily (C : ℕ) where
  /-- The evaluator at scale `N`, with arguments `K s m q₁ q₂`. -/
  eval : ℕ → ℕ → ℕ → ℕ → ℤ → ℤ → ℂ
  /-- Per-query cost at scale `N`. -/
  cost : ℕ → ℝ
  K0 : ℝ
  j : ℕ
  hK0 : 0 ≤ K0
  hcost0 : ∀ N, 0 ≤ cost N
  hcost : ∀ N : ℕ, 2 ^ 36 ≤ N → cost N ≤ K0 * (Real.log (N : ℝ)) ^ j
  hacc : ∀ N Y : ℕ, 2 ^ 36 ≤ N → 0 < Y →
    ∀ h ∈ Finset.Icc 1 (lowBandL N C), ∀ p ∈ cubicDyadicBlocks N Y,
      ∀ m ≤ lowShellMomentDegree N (lowBandL N C),
      ‖eval N (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2) -
        cubicPrefixMoment (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2) 0‖ ≤ lowEvalEps C N Y

/-- **Low band closed, given an evaluator family.**  The weighted oracle error of the low band is
`≤ 1/N`. -/
theorem LowEvaluatorFamily.oracle_error_le_inv {C : ℕ} (F : LowEvaluatorFamily C)
    (N Y : ℕ) (hN : 2 ^ 36 ≤ N) (hY : 0 < Y)
    (hLH : (lowBandL N C : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ)) :
    ∑ h ∈ Finset.Icc 1 (lowBandL N C), (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖lowShellOracleBlock (F.eval N) N p.1 h (lowBandL N C) p.2
              (cubicBlockLength N p.1) -
            lowShellTaylorBlock N p.1 h (lowBandL N C) p.2 (cubicBlockLength N p.1)‖ ≤
      1 / (N : ℝ) := by
  have hN0 : 0 < N := lt_of_lt_of_le (by norm_num) hN
  have hNr : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN0
  have hYr : (0 : ℝ) < (Y : ℝ) := by exact_mod_cast hY
  have hCc : 0 < 2 * (Y : ℝ) * Real.exp (2 * Real.pi * ((lowBandL N C : ℝ) + 2)) :=
    mul_pos (by positivity) (Real.exp_pos _)
  have hS : 0 < 6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N :=
    mul_pos (by positivity) (cubicScale_pos N hN0)
  have hε0 : 0 ≤ lowEvalEps C N Y := by
    unfold lowEvalEps
    exact div_nonneg zero_le_one (mul_pos (mul_pos hNr hCc) hS).le
  exact lowShell_oracle_error_le_inv_closed (F.eval N) (lowEvalEps C N Y) N Y
    (lowBandL N C) hN hLH hε0 (F.hacc N Y hN hY)
    (oracle_eps_sufficient N hN0 (lowEvalEps C N Y)
      (2 * (Y : ℝ) * Real.exp (2 * Real.pi * ((lowBandL N C : ℝ) + 2)))
      (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) hCc hS
      (by unfold lowEvalEps; exact le_rfl))

/-- The low band's own moment queries at cost `c` per query: `≤ 300000 N^{3/10} (log N)^{C+2} c`. -/
theorem lowBand_eval_cost_le (C N Y : ℕ) (hN : 2 ^ 36 ≤ N) (hYN : Y ≤ N)
    (hL : lowBandL N C ≤ cubicCutoff N) (c : ℝ) (hc : 0 ≤ c) :
    (((lowBandL N C : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)) *
        ((672 * lowBandL N C + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ)) * c
    ≤ 300000 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ (C + 2) * c := by
  have h := lowMid_eval_cost_le C N Y hN hYN hL c hc
  refine le_trans ?_ h
  have hm : 0 ≤ (((cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)) *
      ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ)) * c := by positivity
  rw [add_mul]
  exact le_add_of_nonneg_right hm

/-- **Low-band evaluator cost, polylog per query.**  With an evaluator family of per-query cost
`≤ K0 (log N)^j`, the low band's total evaluator cost is `≤ 300000 K0 N^{3/10} (log N)^{C+2+j}`. -/
theorem LowEvaluatorFamily.low_cost_le {C : ℕ} (F : LowEvaluatorFamily C)
    (N Y : ℕ) (hN : 2 ^ 36 ≤ N) (hYN : Y ≤ N) (hL : lowBandL N C ≤ cubicCutoff N) :
    (((lowBandL N C : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)) *
        ((672 * lowBandL N C + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ)) * F.cost N
    ≤ 300000 * F.K0 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ (C + 2 + F.j) := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  have hℓ : 0 ≤ Real.log (N : ℝ) := Real.log_nonneg (by exact_mod_cast hN1)
  have hP : (0 : ℝ) ≤ (N : ℝ) ^ (3 / 10 : ℝ) := Real.rpow_nonneg (Nat.cast_nonneg _) _
  have h := lowBand_eval_cost_le C N Y hN hYN hL (F.cost N) (F.hcost0 N)
  have hc := F.hcost N hN
  have hnn : 0 ≤ 300000 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ (C + 2) :=
    mul_nonneg (mul_nonneg (by norm_num) hP) (pow_nonneg hℓ _)
  calc _ ≤ 300000 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ (C + 2) * F.cost N := h
    _ ≤ 300000 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ (C + 2) *
          (F.K0 * (Real.log (N : ℝ)) ^ F.j) := mul_le_mul_of_nonneg_left hc hnn
    _ = 300000 * F.K0 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ (C + 2 + F.j) := by
        rw [pow_add]; ring

end ThreeTen
end DirichletDivisor
