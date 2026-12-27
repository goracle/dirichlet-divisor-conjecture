module

public import DirichletDivisor.FrequencyLocalized.QuadOuterTermValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# Call counts of the explicit large-β lead

`lbAiryCalls` counts the Airy-oracle calls (each a bounded evaluator run) of `lbVal`; each sweep
level evaluates `N` Airy moments on one interval, and `lbRayCalls` counts the ray moments.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Airy calls of one sweep. -/
noncomputable def sweepAiryCalls (N : ℕ) (ℓ0 σ y0 e : ℝ) : ℕ := sweepN ℓ0 σ y0 e * N

/-- Airy calls of `lbVal` (six sweeps and the Gaussian piece). -/
noncomputable def lbAiryCalls (N : ℕ) (α s β w g K : ℝ) : ℕ :=
  (if 0 < lbQ1 α s g K then
      sweepAiryCalls N (-(α + s * lbQ1 α s g K)) (-s) (lbQ1 α s g K) 0 +
      sweepAiryCalls N (2 * β * w - (α + s * lbQ1 α s g K)) (-s) (lbQ1 α s g K) 0 else 0) +
  (if lbQ2 α s g K < lbQ3 α s β w g K then
      1 + sweepAiryCalls N (α + s * lbQ2 α s g K) s (lbQ2 α s g K) (lbQ3 α s β w g K) +
      sweepAiryCalls N (2 * β * w - (α + s * lbQ3 α s β w g K)) (-s) (lbQ3 α s β w g K)
        (lbQ2 α s g K) else 0) +
  (if lbQ4 α s β w g K < K then
      sweepAiryCalls N (α + s * lbQ4 α s β w g K) s (lbQ4 α s β w g K) K +
      sweepAiryCalls N (α + s * lbQ4 α s β w g K - 2 * β * w) s (lbQ4 α s β w g K) K else 0)

theorem sweepAiryCalls_le (N : ℕ) (ℓ0 σ y0 e : ℝ) (M : ℕ) (h : sweepN ℓ0 σ y0 e ≤ M) :
    sweepAiryCalls N ℓ0 σ y0 e ≤ M * N := Nat.mul_le_mul_right _ h

end ThreeTen
end DirichletDivisor
