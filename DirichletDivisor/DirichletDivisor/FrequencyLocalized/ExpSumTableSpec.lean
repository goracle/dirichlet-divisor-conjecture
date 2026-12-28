import DirichletDivisor.FrequencyLocalized.AirySelSizes
import DirichletDivisor.FrequencyLocalized.L53BPolylog

/-!
# Interface of the degree-`S` exponential-sum table (Hiary 0711.5005, (3.20), §4.3–4.4)

After the second phase the Phase 1 lead is a short combination of sums
`M^{-l} Σ_{k ≤ M} k^l e(β₁ k + β₂ k² + … + β_S k^S)`.  The paper precomputes these on a dense grid
(FFT, `K^{4µ}` operations) and answers queries by Taylor expansion at polylog cost.

This file fixes the value `expPolySum`, the specification `ExpSumEval` of an evaluator for it
(accuracy and query cost), and the precomputation budget `ExpSumBudget`.  The final cost of a lead
can then be stated against this interface before the table itself is formalized.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The exponential polynomial sum `M^{-l} Σ_{k=0}^{M} k^l e(Σ_{s=1}^{S} β_s k^s)`. -/
noncomputable def expPolySum (M l S : ℕ) (β : ℕ → ℝ) : ℂ :=
  ((M : ℂ) ^ l)⁻¹ * ∑ k ∈ Finset.range (M + 1),
    ((k : ℂ) ^ l) * Complex.exp (2 * Real.pi * Complex.I *
      (∑ s ∈ Finset.Icc 1 S, ((β s * (k : ℝ) ^ s : ℝ) : ℂ)))

/-- An evaluator for `expPolySum`: for all admissible `(M, l, S, β)` it returns a value within `ε`
of `expPolySum`, using at most `cost` operations, where `cost` depends only on the sizes
`(log M, l, S, log 1/ε)` (not on `M` itself). -/
structure ExpSumEval (adm : ℕ → ℕ → ℕ → (ℕ → ℝ) → Prop) (cost : ℕ → ℕ → ℕ → ℕ → ℕ) where
  eval : ℕ → ℕ → ℕ → (ℕ → ℝ) → ℕ → ℂ
  spec : ∀ M l S β ε, adm M l S β →
    ‖expPolySum M l S β - eval M l S β ε‖ ≤ (1 : ℝ) / 2 ^ ε
  ops : ℕ → ℕ → ℕ → (ℕ → ℝ) → ℕ → ℕ
  ops_le : ∀ M l S β ε, adm M l S β → ops M l S β ε ≤ cost (Nat.log 2 M) l S ε

end ThreeTen
end DirichletDivisor
