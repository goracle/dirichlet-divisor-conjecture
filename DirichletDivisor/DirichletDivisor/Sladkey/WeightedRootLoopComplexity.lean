import DirichletDivisor.Sladkey.WeightedRunCorrectness
import DirichletDivisor.Sladkey.SurvHexLoopFullThetaBounds

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
Total primitive-operation count for the weighted recursive evaluator over
the complete emitted root interval.  The local count is the exact number of
constant-time node/strip actions plus terminal and fallback axis iterations.
-/ 
noncomputable def rootLoopWeightedOperationSum (n : ℕ) : ℝ :=
  ∑ s ∈ Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n)),
    (weightedRunOperationCount n 10 (Nat.sqrt n)
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s) : Node) : ℝ)

/--
The weighted recursive operation count agrees exactly with the established
unweighted root-loop tally.  This is an equality of cost models, not merely
an upper bound.
-/
theorem rootLoopWeightedOperationSum_eq_rootLoopFullSum (n : ℕ) :
    rootLoopWeightedOperationSum n = rootLoopFullSum n := by
  unfold rootLoopWeightedOperationSum rootLoopFullSum
  apply Finset.sum_congr rfl
  intro s hs
  exact congrArg (fun k : ℕ => (k : ℝ))
    (weightedRunOperationCount_eq_runWork n 10 (Nat.sqrt n)
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)))

/--
The weighted recursive evaluator inherits the unconditional
\u03a9(n^(1/3) log n) lower bound already proved for the complete root loop.
-/
theorem rootLoopWeightedOperationSum_lower :
    ∃ c : ℝ, 0 < c ∧ ∃ N0 : ℕ, ∀ n : ℕ, N0 ≤ n →
      c * (n : ℝ) ^ ((1 : ℝ) / 3) * Real.log n ≤
        rootLoopWeightedOperationSum n := by
  obtain ⟨c, hc, N0, hN0⟩ := rootLoopFullSum_lower
  refine ⟨c, hc, N0, ?_⟩
  intro n hn
  simpa only [rootLoopWeightedOperationSum_eq_rootLoopFullSum] using hN0 n hn

/--
Under the same determinant lower-bound hypothesis as the unweighted
root-loop upper theorem, the weighted recursive operation count is
\u0398(t log n), with exactly the same constants.
-/
theorem rootLoopWeightedOperationSum_theta_of_DL
    (n : ℕ) (t c : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 1562500000000 ≤ t)
    (hc : 0 < c)
    (Nn : ℕ) (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn)
    (hNn2 : 400 * Nn ^ 3 ≤ n)
    (hDL : ∀ s ∈ posRoots (rootLoopW n) (rootLoopH n)
        (Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n))),
      ∀ l ∈ fbP n 10 (Nat.sqrt n)
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)),
        c * t < ((nodeF (s, l)).D : ℝ)) :
    ((3 / 10 : ℝ) * Real.sqrt (1 / 1250000 : ℝ) / 96) *
        t * Real.log n ≤ rootLoopWeightedOperationSum n ∧
      rootLoopWeightedOperationSum n ≤
        ((77 / 3 : ℝ) +
          (7 / 6 * (9.6 / (c * Real.sqrt 7)))) * t * Real.log n := by
  rw [rootLoopWeightedOperationSum_eq_rootLoopFullSum]
  exact rootLoopFullSum_theta_of_DL n t c hn htLarge hc Nn hN hNn hNn2 hDL

end Sladkey
end DirichletDivisor
