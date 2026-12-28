module

public import DirichletDivisor.FrequencyLocalized.MordellRemainderFixedPoint
public import DirichletDivisor.FrequencyLocalized.MordellCoefTableErrorClosed
public import DirichletDivisor.FrequencyLocalized.MordellInputScheduleP
public import DirichletDivisor.FrequencyLocalized.MordellESelectorSchedule

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- **cb0.**  With the π-input conditions, `0 < σ ≤ 1`, the concrete coefficient-table budget is
`≤ 2^{-p} · 3 (Jr+1)² (4·5^N + 1) · (1 + Jr (4·5^N + 1))^Jr`. -/
theorem mordellCoefFxConcreteErrorBudget_le_schedule
    (σ : ℝ) (hσ0 : 0 < σ) (hσ1 : σ ≤ 1) (p P N Jr sn sd : ℕ)
    (h1 : 20 * ((P : ℝ) + 1) ≤ 2 ^ P)
    (h2 : 2 ^ (p + 1) * (N : ℝ) * 6 ^ N * (20 * ((P : ℝ) + 1)) ≤ 2 ^ P)
    (h3 : 2 ^ (p + 1) * (N : ℝ) * (1 + 6 * ((sn : ℝ) / sd)) ^ N * ((sn : ℝ) / sd) *
      (20 * ((P : ℝ) + 1)) ≤ 2 ^ P) :
    mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd ≤
      (1 / 2 ^ p) * (3 * ((Jr : ℝ) + 1) ^ 2 * (4 * 5 ^ N + 1)) *
        (1 + Jr * (4 * 5 ^ N + 1)) ^ Jr := by
  unfold mordellCoefFxConcreteErrorBudget
  have hG := mordellGaussCoefInputErrorBound_le_schedule p P N sn sd h1 h3
  have hH := mordellHCoefInputErrorBound_le_schedule p P N h1 h2
  have hG0 : 0 ≤ mordellGaussCoefInputErrorBound p P N sn sd := by
    have hb : 0 ≤ mordellPiApproxBound P := by
      unfold mordellPiApproxBound
      have := mordellPiApproxError_nonneg P
      have := Real.pi_pos
      linarith
    have hgb : 0 ≤ mordellGaussianPiApproxBound P sn sd := by
      unfold mordellGaussianPiApproxBound; positivity
    have := mordellGaussianPiApproxError_nonneg P sn sd
    unfold mordellGaussCoefInputErrorBound; positivity
  have hH0 : 0 ≤ mordellHCoefInputErrorBound p P N := by
    have hb : 0 ≤ mordellPiApproxBound P := by
      unfold mordellPiApproxBound
      have := mordellPiApproxError_nonneg P
      have := Real.pi_pos
      linarith
    have := mordellPiApproxError_nonneg P
    unfold mordellHCoefInputErrorBound; positivity
  have hBh0 : 0 ≤ mordellHCoefFiniteNormBound N := by unfold mordellHCoefFiniteNormBound; positivity
  have hBc0 : 0 ≤ mordellCoefRecFiniteNormBound σ N := by
    unfold mordellCoefRecFiniteNormBound; positivity
  have hp1 : (1 : ℝ) / 2 ^ p ≤ 1 := by
    rw [div_le_one (by positivity)]; exact one_le_pow₀ (by norm_num)
  have hB : (0 : ℝ) ≤ 4 * 5 ^ N := by positivity
  have := mordellCoefFxErrorBudget_schedule_general p _ _ _ _ _ (4 * 5 ^ N) (1 / 2 ^ p)
    hG0 hG0 hH0 hBh0 hBc0 hG hG hH le_rfl hp1
    (mordellHCoefFiniteNormBound_le_five N) (mordellCoefRecFiniteNormBound_le_five σ hσ0 hσ1 N) Jr
  exact this

end ThreeTen
end DirichletDivisor
