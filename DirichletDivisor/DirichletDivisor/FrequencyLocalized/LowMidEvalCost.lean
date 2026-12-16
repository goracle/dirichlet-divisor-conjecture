module

public import DirichletDivisor.FrequencyLocalized.LowMidOracleLedger
public import DirichletDivisor.FrequencyLocalized.LowBandParameter

@[expose] public section

set_option linter.style.whitespace false

/-!
# Low + middle band: evaluator cost is `N^{3/10}` times a polylogarithm

`LowMidOracleLedger.lowMid_moment_queries_le` bounds the number of prefix-moment queries of the two
bands.  With the low cutoff `L = lowBandL N C = ⌈(log N)^C⌉` this is made explicit here:
the number of queries is at most `300000 · N^{3/10} · (log N)^{C+2}`.  Multiplying by any
per-query cost `c` (the evaluator's running time, a hypothesis) gives the total evaluator cost.

So, once an evaluator with polylogarithmic per-query cost `c(N) ≤ K (log N)^j` exists, the low and
middle bands cost `N^{3/10} (log N)^{C+2+j}`.  The evaluator itself is not constructed here.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- **Evaluator cost of the low and middle bands.**  With `L = ⌈(log N)^C⌉ ≤ H`, the total
prefix-moment query count of both bands is `≤ 300000 · N^{3/10} · (log N)^{C+2}`; at per-query
cost `c ≥ 0` the total evaluator cost is that times `c`. -/
theorem lowMid_eval_cost_le (C N Y : ℕ) (hN : 2 ^ 36 ≤ N) (hYN : Y ≤ N)
    (hL : lowBandL N C ≤ cubicCutoff N) (c : ℝ) (hc : 0 ≤ c) :
    (((lowBandL N C : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)) *
        ((672 * lowBandL N C + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ) +
      ((cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)) *
        ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ)) * c
    ≤ 300000 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ (C + 2) * c := by
  have hN1 : 1 ≤ N := le_trans (by norm_num) hN
  have hq := lowMid_moment_queries_le N Y (lowBandL N C) hN hL
  -- log N ≥ 1
  have hlog1 : (1 : ℝ) ≤ Real.log (N : ℝ) := by
    have h36 : Real.log ((2 : ℝ) ^ 36) = 36 * Real.log 2 := by
      rw [Real.log_pow]; norm_num
    have hle : Real.log ((2 : ℝ) ^ 36) ≤ Real.log (N : ℝ) :=
      Real.log_le_log (by positivity) (by exact_mod_cast hN)
    have h2 := Real.log_two_gt_d9
    linarith
  set ℓ := Real.log (N : ℝ) with hℓ
  have hA : 1 ≤ ℓ ^ C := one_le_pow₀ hlog1
  set A := ℓ ^ C with hAdef
  have hLlt : (lowBandL N C : ℝ) < A + 1 := Nat.ceil_lt_add_one (by positivity)
  have hLle : (lowBandL N C : ℝ) ≤ 2 * A := by linarith
  have hlogN : (Nat.log 2 N : ℝ) ≤ 2 * ℓ := natLog_two_le N N hN1 le_rfl
  have hlogY : (Nat.log 2 Y : ℝ) ≤ 2 * ℓ := natLog_two_le N Y hN1 hYN
  have hP : (0 : ℝ) ≤ (N : ℝ) ^ (3 / 10 : ℝ) := Real.rpow_nonneg (Nat.cast_nonneg _) _
  have hAl : 1 ≤ A * ℓ := by nlinarith
  have hd : (((672 * lowBandL N C + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ) +
      ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ)) ≤ 15868 * (A * ℓ) := by
    push_cast
    nlinarith [mul_nonneg (sub_nonneg.2 hA) (sub_nonneg.2 hlog1)]
  have ha : (Nat.log 2 Y : ℝ) + 1 ≤ 3 * ℓ := by linarith
  have hd0 : (0 : ℝ) ≤ ((672 * lowBandL N C + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ) +
      ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ) := by positivity
  have hprod : ((Nat.log 2 Y : ℝ) + 1) *
      (((672 * lowBandL N C + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ) +
        ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ)) ≤ (3 * ℓ) * (15868 * (A * ℓ)) :=
    mul_le_mul ha hd hd0 (by linarith)
  have hX : (0 : ℝ) ≤ A * ℓ * ℓ := by positivity
  have hmain : 6 * (N : ℝ) ^ (3 / 10 : ℝ) * ((Nat.log 2 Y : ℝ) + 1) *
      (((672 * lowBandL N C + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ) +
        ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ)) ≤
      300000 * (N : ℝ) ^ (3 / 10 : ℝ) * ℓ ^ (C + 2) := by
    have e : ℓ ^ (C + 2) = A * ℓ * ℓ := by rw [hAdef]; ring
    rw [e]
    calc 6 * (N : ℝ) ^ (3 / 10 : ℝ) * ((Nat.log 2 Y : ℝ) + 1) *
          (((672 * lowBandL N C + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ) +
            ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ))
        = 6 * (N : ℝ) ^ (3 / 10 : ℝ) * (((Nat.log 2 Y : ℝ) + 1) *
          (((672 * lowBandL N C + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ) +
            ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ))) := by ring
      _ ≤ 6 * (N : ℝ) ^ (3 / 10 : ℝ) * ((3 * ℓ) * (15868 * (A * ℓ))) :=
          mul_le_mul_of_nonneg_left hprod (by positivity)
      _ = 285624 * ((N : ℝ) ^ (3 / 10 : ℝ) * (A * ℓ * ℓ)) := by ring
      _ ≤ 300000 * ((N : ℝ) ^ (3 / 10 : ℝ) * (A * ℓ * ℓ)) := by
          nlinarith [mul_nonneg hP hX]
      _ = 300000 * (N : ℝ) ^ (3 / 10 : ℝ) * (A * ℓ * ℓ) := by ring
  exact mul_le_mul_of_nonneg_right (hq.trans hmain) hc

end ThreeTen
end DirichletDivisor
