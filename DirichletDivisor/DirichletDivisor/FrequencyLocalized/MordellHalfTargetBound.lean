module

public import DirichletDivisor.FrequencyLocalized.MordellHalfRemainderSchedule

@[expose] public section

set_option linter.style.whitespace false

/-!
# Half-line error ≤ ε from three budgets

If each of the three ledger pieces (E samples, table/weight arithmetic, remainder) is at most
`ε/3`-sized, the positive half-line error is at most `ε`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem mordellHalfPositiveConcreteErrorBound_le_target
    (p P Q m N Jr sn sd : ℕ) (uNum : ℤ) (uDen : ℕ) (σ u : ℝ) (K : ℕ)
    (BE cb0 B we0 re0 ε : ℝ)
    (hE : ∀ l ∈ Finset.range K, mordellHalfPositiveEErrorBound p P Q m N sn sd uNum uDen l ≤ BE)
    (hcb0 : 0 ≤ mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd)
    (hns0 : 0 ≤ mordellRapproxWeightFxRatNormSum Jr u K)
    (hBc0 : 0 ≤ mordellCoefRecFiniteNormBound σ N)
    (hwe0 : 0 ≤ mordellRapproxWeightFxRatErrorSum p P Q Jr u K)
    (hcb : mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd ≤ cb0)
    (hns : mordellRapproxWeightFxRatNormSum Jr u K ≤ Jr)
    (hBc : mordellCoefRecFiniteNormBound σ N ≤ B)
    (hwe : mordellRapproxWeightFxRatErrorSum p P Q Jr u K ≤ we0)
    (hre : RerrBd σ u K Jr ≤ re0)
    (h1 : 2 * K * BE ≤ ε / 3)
    (h2 : (Jr : ℝ) * (1 / 2 ^ p + cb0 * Jr + (B + cb0) * we0) ≤ ε / 3)
    (h3 : re0 ≤ ε / 3) :
    mordellHalfPositiveConcreteErrorBound p P Q m N Jr sn sd uNum uDen σ u K ≤ ε := by
  have := mordellHalfPositiveConcreteErrorBound_le_schedule p P Q m N Jr sn sd uNum uDen σ u K
    BE cb0 B we0 re0 hE hcb0 hns0 hBc0 hwe0 hcb hns hBc hwe hre
  linarith

end ThreeTen
end DirichletDivisor
