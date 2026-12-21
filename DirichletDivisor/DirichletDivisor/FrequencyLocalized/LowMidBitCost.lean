module

public import DirichletDivisor.FrequencyLocalized.LowMidEvalCost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Low + middle band: from the paper's operation count to a polylogarithmic bit cost (R5, assembly)

Hiary's evaluators (quadratic and cubic) perform at most `A ν^κ` arithmetic operations on numbers
of at most `B ν²` bits (`A, B, κ` absolute but undetermined constants).  If each operation costs at
most `c₀ (B ν²)^e` bit operations (schoolbook arithmetic: `e = 2`; certified `exp`/`log` by
truncated series: a fixed `e`), then one query costs `≤ A c₀ B^e ν^{κ+2e}` bit operations.  With
`ν ≤ C_ν (log N)^s` (polylogarithmic, `s` fixed) and the query count of `lowMid_eval_cost_le`, the
total low+middle evaluator bit cost is `N^{3/10}` times a polylogarithm.

This file only does the exponent bookkeeping; the constants are hypotheses (they are the
external, undetermined absolute constants of the papers), and nothing here constructs the
certified arithmetic.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem perQuery_bitcost_le (A c₀ B ν ops perop : ℝ) (κ e : ℕ)
    (hA : 0 ≤ A) (hc₀ : 0 ≤ c₀) (hB : 0 ≤ B) (hν : 0 ≤ ν)
    (hops : ops ≤ A * ν ^ κ) (hperop0 : 0 ≤ perop)
    (hperop : perop ≤ c₀ * (B * ν ^ 2) ^ e) :
    ops * perop ≤ A * c₀ * B ^ e * ν ^ (κ + 2 * e) := by
  have hops0 : 0 ≤ A * ν ^ κ := by positivity
  have h1 : ops * perop ≤ (A * ν ^ κ) * (c₀ * (B * ν ^ 2) ^ e) :=
    mul_le_mul hops hperop hperop0 hops0
  refine le_trans h1 (le_of_eq ?_)
  first
    | ring
    | (rw [mul_pow, ← pow_mul, pow_add]; ring)

/-- **Polylogarithmic bit cost of the low and middle evaluators.** -/
theorem lowMid_bitcost_polylog (C N Y : ℕ) (hN : 2 ^ 36 ≤ N) (hYN : Y ≤ N)
    (hL : lowBandL N C ≤ cubicCutoff N)
    (A c₀ B Cν ν c ops perop : ℝ) (κ e s : ℕ)
    (hA : 0 ≤ A) (hc₀ : 0 ≤ c₀) (hB : 0 ≤ B) (hCν : 0 ≤ Cν) (hν : 0 ≤ ν)
    (hνb : ν ≤ Cν * (Real.log (N : ℝ)) ^ s)
    (hops : ops ≤ A * ν ^ κ) (hperop0 : 0 ≤ perop)
    (hperop : perop ≤ c₀ * (B * ν ^ 2) ^ e)
    (hc0 : 0 ≤ c) (hc : c ≤ ops * perop) :
    (((lowBandL N C : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)) *
        ((672 * lowBandL N C + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ) +
      ((cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)) *
        ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ)) * c
    ≤ 300000 * (N : ℝ) ^ (3 / 10 : ℝ) *
        (Real.log (N : ℝ)) ^ (C + 2 + s * (κ + 2 * e)) *
        (A * c₀ * B ^ e * Cν ^ (κ + 2 * e)) := by
  have h1 := lowMid_eval_cost_le C N Y hN hYN hL c hc0
  have hℓ : 0 ≤ Real.log (N : ℝ) := Real.log_natCast_nonneg N
  have hq := perQuery_bitcost_le A c₀ B ν ops perop κ e hA hc₀ hB hν hops hperop0 hperop
  have hpow : ν ^ (κ + 2 * e) ≤ Cν ^ (κ + 2 * e) * (Real.log (N : ℝ)) ^ (s * (κ + 2 * e)) := by
    have h := pow_le_pow_left₀ hν hνb (κ + 2 * e)
    rw [mul_pow, ← pow_mul] at h
    exact h
  have hK : 0 ≤ A * c₀ * B ^ e := by positivity
  have h2 : c ≤ A * c₀ * B ^ e *
      (Cν ^ (κ + 2 * e) * (Real.log (N : ℝ)) ^ (s * (κ + 2 * e))) :=
    le_trans hc (le_trans hq (mul_le_mul_of_nonneg_left hpow hK))
  have hP : 0 ≤ 300000 * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ)) ^ (C + 2) := by
    have h0 := Real.rpow_nonneg (Nat.cast_nonneg N : (0 : ℝ) ≤ N) (3 / 10 : ℝ)
    exact mul_nonneg (mul_nonneg (by norm_num) h0) (pow_nonneg hℓ _)
  have h3 := mul_le_mul_of_nonneg_left h2 hP
  refine le_trans h1 (le_trans h3 (le_of_eq ?_))
  rw [pow_add (Real.log (N : ℝ)) (C + 2) (s * (κ + 2 * e))]
  ring

end ThreeTen
end DirichletDivisor
