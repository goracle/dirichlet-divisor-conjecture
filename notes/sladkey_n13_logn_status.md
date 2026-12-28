# Sladkey n^(1/3) log n: status and gap list

Scope: Sladkey's evaluator of the first Riesz mean (Hoying/A078567 weighted sum) and the divisor summatory function D(n).

## Formalized, no cited hypotheses (axioms: propext, choice, Quot.sound)
- `Sladkey.WeightedHstep.weightedEvaluateDefault_correct`: for n >= 220^3, `weightedEvaluateDefault n = sum_{m<=n} d(m)(n+1-m)` (`weightedDivisorTarget`).
- `weightedEvaluateDefaultOperationCount_theta_rpow` / `weightedEvaluateDefault_correct_and_theta`: for n >= 13704804^3 the operation count is between `c1 n^(1/3) log n` and `c2 n^(1/3) log n` with explicit constants (upper: determinant bound (DL) and (SL) derived internally from wide root survival, c = 1/3700; lower: `rootLoopFullSum_lower`). So both the upper bound and tightness are done for the evaluator.
- `Sladkey.DivisorSummatoryFromWeighted.divisorSummatory_correct_and_theta`: D(n) = W(n) - W(n-1), two evaluator calls, cost <= 2 * upper constant * n^(1/3) log n. (The old cited-input form `Final.fallback_theta`/`Main.sladkey_total_theta` is superseded by the `SurvHexLoop*` chain.)

## Gaps (what "tight" does and does not mean)
1. Tightness is for this algorithm's operation count (`weightedEvaluateDefaultOperationCount`), not a lower bound for computing D(n).
2. The count is a unit-cost model (one op per node/strip action, terminal and fallback axis step); bit complexity (O(log n)-bit integer ops, a polylog factor) is not formalized.
3. Small n (below 13704804^3 for Theta, 220^3 for correctness) is outside the theorems; only an asymptotic statement is claimed.
4. `weightedEvaluateDefault` is a Lean model of the Python evaluator; the Python itself is not verified against it.
5. `DirichletDivisor.lean` does not yet import `Sladkey.DivisorSummatoryFromWeighted` (left out because that file has other sessions' uncommitted edits).
