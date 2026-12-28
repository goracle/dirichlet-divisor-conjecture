module

public import DirichletDivisor.FrequencyLocalized.MordellWeightScheduleP
public import DirichletDivisor.FrequencyLocalized.MordellCoefTableErrorClosed
public import DirichletDivisor.FrequencyLocalized.MordellBoundaryConcreteFixedPoint

@[expose] public section

set_option linter.style.whitespace false

/-!
# The remainder part of the half-line error, at the schedule

`Jr · (2^-p + cb · ns + (Bc + cb) · we) + RerrBd` is bounded by monotone substitution of the scheduled
bounds `cb ≤ cb0` (table), `ns ≤ Jr` (weight norms), `Bc ≤ B`, `we ≤ we0` (weight error sum),
`RerrBd ≤ re0`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem mordellHalfRemainderPart_le
    (p Jr : ℕ) (cb ns Bc we re cb0 B we0 re0 : ℝ) (hcb0 : 0 ≤ cb) (hns0 : 0 ≤ ns) (hBc0 : 0 ≤ Bc)
    (hwe0 : 0 ≤ we) (hcb : cb ≤ cb0) (hns : ns ≤ Jr) (hBc : Bc ≤ B) (hwe : we ≤ we0)
    (hre : re ≤ re0) :
    (Jr : ℝ) * (1 / 2 ^ p + cb * ns + (Bc + cb) * we) + re ≤
      (Jr : ℝ) * (1 / 2 ^ p + cb0 * Jr + (B + cb0) * we0) + re0 := by
  have hJ : (0 : ℝ) ≤ Jr := Nat.cast_nonneg Jr
  have h1 : cb * ns ≤ cb0 * Jr := mul_le_mul hcb hns hns0 (le_trans hcb0 hcb)
  have h2 : (Bc + cb) * we ≤ (B + cb0) * we0 :=
    mul_le_mul (add_le_add hBc hcb) hwe hwe0 (by linarith)
  have := mul_le_mul_of_nonneg_left (add_le_add (add_le_add_left h1 (1 / 2 ^ p)) h2) hJ
  linarith

/-- **Half-line total, abstract assembly.**  If every E sample error is `≤ BE` and the remainder
inputs satisfy the scheduled bounds, the concrete positive half-line error is at most
`2 K BE + Jr (2^-p + cb0 Jr + (B + cb0) we0) + re0`. -/
theorem mordellHalfPositiveConcreteErrorBound_le_schedule
    (p P Q m N Jr sn sd : ℕ) (uNum : ℤ) (uDen : ℕ) (σ u : ℝ) (K : ℕ)
    (BE cb0 B we0 re0 : ℝ)
    (hE : ∀ l ∈ Finset.range K, mordellHalfPositiveEErrorBound p P Q m N sn sd uNum uDen l ≤ BE)
    (hcb0 : 0 ≤ mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd)
    (hns0 : 0 ≤ mordellRapproxWeightFxRatNormSum Jr u K)
    (hBc0 : 0 ≤ mordellCoefRecFiniteNormBound σ N)
    (hwe0 : 0 ≤ mordellRapproxWeightFxRatErrorSum p P Q Jr u K)
    (hcb : mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd ≤ cb0)
    (hns : mordellRapproxWeightFxRatNormSum Jr u K ≤ Jr)
    (hBc : mordellCoefRecFiniteNormBound σ N ≤ B)
    (hwe : mordellRapproxWeightFxRatErrorSum p P Q Jr u K ≤ we0)
    (hre : RerrBd σ u K Jr ≤ re0) :
    mordellHalfPositiveConcreteErrorBound p P Q m N Jr sn sd uNum uDen σ u K ≤
      2 * K * BE + ((Jr : ℝ) * (1 / 2 ^ p + cb0 * Jr + (B + cb0) * we0) + re0) := by
  unfold mordellHalfPositiveConcreteErrorBound
  have hsum : ∑ l ∈ Finset.range K, mordellHalfPositiveEErrorBound p P Q m N sn sd uNum uDen l ≤
      K * BE := by
    calc _ ≤ ∑ l ∈ Finset.range K, BE := Finset.sum_le_sum hE
      _ = K * BE := by simp
  have hrem := mordellHalfRemainderPart_le p Jr _ _ _ _ _ cb0 B we0 re0 hcb0 hns0 hBc0 hwe0 hcb hns
    hBc hwe hre
  linarith

end ThreeTen
end DirichletDivisor
