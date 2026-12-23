module

public import DirichletDivisor.FrequencyLocalized.MordellKernelParams
public import DirichletDivisor.FrequencyLocalized.MordellCoefRecursive

@[expose] public section

set_option linter.style.whitespace false

/-!
# Recursive-coefficient form of the low-band Mordell kernel evaluator

The analytic remainder Rapprox is a finite Taylor sum whose coefficients were originally
introduced as Cauchy-series coefficients. MordellCoefRecursive replaces those coefficients
by an explicitly defined finite recurrence and proves exact equality with the analytic
coefficients. This file threads that recurrence into the remainder, half-line, and full
Mordell-kernel approximants.

All approximation/error theorems are inherited unchanged: this is an exact implementation-facing
re-expression of the evaluator, not a new analytic estimate.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The finite remainder approximation using the recursive Taylor coefficients. -/
noncomputable def RapproxRecursive (σ u : ℝ) (K Jr : ℕ) : ℂ :=
  (-1 : ℂ) ^ K * ∑ j ∈ Finset.range Jr,
    mordellCoefRec σ j * ((j.factorial : ℂ) / (mordellRate (u + K)) ^ (j + 1))

/-- The recursive-coefficient remainder is exactly the original analytic remainder. -/
theorem RapproxRecursive_eq (σ u : ℝ) (K Jr : ℕ) :
    RapproxRecursive σ u K Jr = Rapprox σ u K Jr := by
  unfold RapproxRecursive Rapprox
  apply congrArg (fun z : ℂ => (-1 : ℂ) ^ K * z)
  apply Finset.sum_congr rfl
  intro j hj
  rw [mordellCoefRec_eq]

/-- The half-line approximation with recursive Taylor coefficients. -/
noncomputable def halfApproxRecursive
    (σ u : ℝ) (K m N Jr : ℕ) : ℂ :=
  2 * ∑ l ∈ Finset.range K,
      (-1 : ℂ) ^ l *
        Eapprox σ (u + (2 * (l : ℝ) + 1) / 2) m N +
    RapproxRecursive σ u K Jr

/-- Exact agreement of the recursive and analytic half-line approximants. -/
theorem halfApproxRecursive_eq
    (σ u : ℝ) (K m N Jr : ℕ) :
    halfApproxRecursive σ u K m N Jr = halfApprox σ u K m N Jr := by
  unfold halfApproxRecursive halfApprox
  rw [RapproxRecursive_eq]

/-- Full Mordell-kernel approximation whose remainder coefficients are generated
by the finite recurrence. -/
noncomputable def mordellKApproxRecursive
    (τ u : ℝ) (K m N Jr : ℕ) : ℂ :=
  (starRingEnd ℂ) (mordellTheta *
    (halfApproxRecursive (2 * τ) u K m N Jr +
      halfApproxRecursive (2 * τ) (-u) K m N Jr))

/-- The recursive-coefficient evaluator is exactly the existing Mordell-kernel
approximant. -/
theorem mordellKApproxRecursive_eq
    (τ u : ℝ) (K m N Jr : ℕ) :
    mordellKApproxRecursive τ u K m N Jr =
      mordellKApprox τ u K m N Jr := by
  simp [mordellKApproxRecursive, mordellKApprox,
    halfApproxRecursive_eq]

/-- Inherited kernel accuracy. The explicit finite recurrence in the remainder
does not alter the analytic error bound of the original Mordell evaluator. -/
theorem mordellKApproxRecursive_error
    (τ u : ℝ) (hτ : 0 < τ) (K m N Jr : ℕ)
    (hu1 : 0 < u + K) (hu2 : 0 < -u + K) :
    ‖mordellKApproxRecursive τ u K m N Jr - mordellK τ u‖ ≤
      mordellKErrBd τ u K m N Jr := by
  rw [mordellKApproxRecursive_eq]
  exact mordellK_approx_err τ u hτ K m N Jr hu1 hu2

/-- Parameterized accuracy still gives error 2^-p after replacing the
Cauchy-defined Taylor coefficients by the finite recurrence. -/
theorem mordellKApproxRecursive_params
    (τ u : ℝ) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hu0 : -(1 / 2) ≤ u) (hu1 : u ≤ 1 / 2) (p L : ℕ)
    (hL : 1 ≤ 2 ^ L * (2 * τ)) :
    ‖mordellKApproxRecursive τ u
        (11 * (p + 7))
        (7 * (p + L + 4 + 11 * (p + 7)) + (6 + 11 * (p + 7)))
        (p + L + 4 + 11 * (p + 7))
        (p + 7) - mordellK τ u‖ ≤ (1 / 2 : ℝ) ^ p := by
  rw [mordellKApproxRecursive_eq]
  exact mordellK_params τ u hτ hτ4 hu0 hu1 p L hL

end ThreeTen
end DirichletDivisor
