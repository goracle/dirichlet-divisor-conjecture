module

public import DirichletDivisor.FrequencyLocalized.MomentOracle

@[expose] public section

set_option linter.style.whitespace false

/-!
# Real-coefficient cubic moments for exact subblock recombination

The rounded parent cubic keys become real normalized keys after restricting to either
half of a block. This module starts the exact adapter: phase recentering is affine in
the normalized coordinate, and the parent amplitude expands by the binomial theorem.
No approximation or evaluator hypothesis is used here.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- A cubic phase with real coefficients on the normalized coordinate t. -/
noncomputable def realCubicPointPhase (t a b c : ℝ) : ℂ :=
  unitPhase (a * t + b * t ^ 2 + c * t ^ 3)

/-- The m-th normalized cubic moment over a prefix k < s, with real phase keys. -/
noncomputable def realCubicPrefixMoment (K s m : ℕ) (a b c : ℝ) : ℂ :=
  ∑ k ∈ Finset.range s,
    (((k : ℂ) / (K : ℂ)) ^ m) *
      realCubicPointPhase ((k : ℝ) / (K : ℝ)) a b c

/-- Scaling the normalized coordinate scales the cubic keys by the corresponding powers. -/
theorem realCubicPointPhase_scale (a b c α u : ℝ) :
    realCubicPointPhase (α * u) a b c =
      realCubicPointPhase u (a * α) (b * α ^ 2) (c * α ^ 3) := by
  unfold realCubicPointPhase
  congr 1
  ring

/-- Exact phase recentering under the affine substitution t = α + β*u. -/
theorem realCubicPointPhase_affine (a b c α β u : ℝ) :
    realCubicPointPhase (α + β * u) a b c =
      unitPhase (a * α + b * α ^ 2 + c * α ^ 3) *
        realCubicPointPhase u
          (β * (a + 2 * b * α + 3 * c * α ^ 2))
          (β ^ 2 * (b + 3 * c * α))
          (β ^ 3 * c) := by
  unfold realCubicPointPhase
  have harg :
      a * (α + β * u) + b * (α + β * u) ^ 2 + c * (α + β * u) ^ 3 =
        (a * α + b * α ^ 2 + c * α ^ 3) +
          ((β * (a + 2 * b * α + 3 * c * α ^ 2)) * u +
            (β ^ 2 * (b + 3 * c * α)) * u ^ 2 +
            (β ^ 3 * c) * u ^ 3) := by
    ring
  rw [harg, unitPhase_add]

/-- Binomial expansion of the parent normalized weight under t = α + β*u. -/
theorem realCubicWeight_affine (m : ℕ) (α β u : ℝ) :
    (((α + β * u : ℝ) : ℂ) ^ m) =
      ∑ i ∈ Finset.range (m + 1),
        (Nat.choose m i : ℂ) * (α : ℂ) ^ (m - i) *
          (β : ℂ) ^ i * (u : ℂ) ^ i := by
  push_cast
  rw [show (α : ℂ) + (β : ℂ) * (u : ℂ) =
    (β : ℂ) * (u : ℂ) + (α : ℂ) by ring, add_pow]
  apply Finset.sum_congr rfl
  intro i hi
  rw [mul_pow]
  ring

end ThreeTen
end DirichletDivisor
