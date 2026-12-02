import DirichletDivisor.DivisorSum
import DirichletDivisor.Sladkey.WeightedTop

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-!
# The exact A078567 target and its divisor-pair symmetry

The Python evaluator computes
`sum_{x*y ≤ n} (n + 1 - x*y)`, which is A078567(n+1).
This file separates that target from the recursive implementation and
connects it to the divisor function using the already-proved divisor-pair
bijection and symmetry theorem.
-/

/-- The full positive product-pair region under (xy ≤ n). -/
def weightedPairSet (n : ℕ) : Finset (ℕ × ℕ) :=
  (Finset.Icc 1 n ×ˢ Finset.Icc 1 n).filter (fun p => p.1 * p.2 ≤ n)

/-- The ordered half (x ≤ y) of the product-pair region. -/
def weightedUpperPairSet (n : ℕ) : Finset (ℕ × ℕ) :=
  (Finset.Icc 1 n ×ˢ Finset.Icc 1 n).filter
    (fun p => p.1 ≤ p.2 ∧ p.1 * p.2 ≤ n)

/-- The diagonal indices (a^2 ≤ n). -/
def weightedDiagonalSet (n : ℕ) : Finset ℕ :=
  (Finset.Icc 1 n).filter (fun a => a * a ≤ n)

/-- Direct weighted product-pair definition of the shifted A078567 value. -/
def weightedPairTarget (n : ℕ) : ℝ :=
  ∑ p ∈ weightedPairSet n, ((n + 1 : ℝ) - (p.1 : ℝ) * p.2)

/-- Divisor-summatory expression for the same weighted target. -/
def weightedDivisorTarget (n : ℕ) : ℝ :=
  ∑ m ∈ Finset.Icc 1 n, (d m : ℝ) * ((n + 1 : ℝ) - m)

/-- The upper-triangular product-pair contribution. -/
def weightedUpperTarget (n : ℕ) : ℝ :=
  ∑ p ∈ weightedUpperPairSet n, ((n + 1 : ℝ) - (p.1 : ℝ) * p.2)

/-- The diagonal correction in the product-pair symmetry formula. -/
def weightedDiagonalTarget (n : ℕ) : ℝ :=
  ∑ a ∈ weightedDiagonalSet n, ((n + 1 : ℝ) - (a : ℝ) * a)

/--
The divisor-weighted definition is exactly the weighted product-pair sum.
This is the direct finite-sum identity underlying A078567(n+1).
-/
theorem weightedDivisorTarget_eq_pairTarget (n : ℕ) :
    weightedDivisorTarget n = weightedPairTarget n := by
  simpa [weightedDivisorTarget, weightedPairTarget, weightedPairSet] using
    (sum_d_mul_eq_sum_pairs n (fun k : ℕ => (n + 1 : ℝ) - k))

/--
The same target has the standard reflection formula: twice the upper
triangle, with the diagonal counted only once.
-/
theorem weightedDivisorTarget_eq_two_upper_sub_diagonal (n : ℕ) :
    weightedDivisorTarget n =
      2 * weightedUpperTarget n - weightedDiagonalTarget n := by
  simpa [weightedDivisorTarget, weightedUpperTarget, weightedDiagonalTarget,
    weightedUpperPairSet, weightedDiagonalSet] using
    (sum_d_mul_symm n (fun k : ℕ => (n + 1 : ℝ) - k))

/-- Thus the two finite product-pair descriptions agree as well. -/
theorem weightedPairTarget_eq_two_upper_sub_diagonal (n : ℕ) :
    weightedPairTarget n =
      2 * weightedUpperTarget n - weightedDiagonalTarget n := by
  rw [← weightedDivisorTarget_eq_pairTarget]
  exact weightedDivisorTarget_eq_two_upper_sub_diagonal n


/--
Under the exact one-step recursion identity, the default half-region
evaluator is exactly the finite square-root hyperbola sum.  This is the
top-level correctness bridge before reflecting the half-region to the full
product-pair region.
-/
theorem weightedHalfRegion_eq_sqrtHalfRegion_of_stepExact
    (n : ℕ) (hn : 0 < n)
    (hstep : ∀ a2 x2 y2 c2,
      weightedTopStepExact n
        (min (ceilCubeRoot (2 * n)) (Nat.sqrt n)) 10
        a2 x2 y2 c2) :
    weightedHalfRegion n 1 10 =
      ∑ x ∈ Finset.Icc (1 : ℕ) (Nat.sqrt n),
        ∑ y ∈ Finset.Icc (1 : ℕ) (n / x),
          ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) := by
  have hn0 : n ≠ 0 := by omega
  have hceilSpec := ceilCubeRoot_spec (2 * n)
  have hceil : 1 ≤ ceilCubeRoot (2 * n) := by
    by_contra h
    have hz : ceilCubeRoot (2 * n) = 0 := by omega
    simp [hz] at hceilSpec
    omega
  have hsqrt : 1 ≤ Nat.sqrt n := by
    have hpos : 0 < Nat.sqrt n := Nat.sqrt_pos.mpr hn
    omega
  let xMin : ℕ := min (ceilCubeRoot (2 * n)) (Nat.sqrt n)
  have hxMin : 1 ≤ xMin := by
    exact Nat.le_min.mpr ⟨hceil, hsqrt⟩
  have hxMinMax : xMin ≤ Nat.sqrt n := by
    exact Nat.min_le_right _ _
  have hInit :=
    weightedTopInitialLoop_eq_sqrtHalfRegion_of_stepExact
      n xMin 10 hn hxMin hxMinMax (by simpa [xMin] using hstep)
  simpa [weightedHalfRegion, xMin, hn0] using hInit

end Sladkey
end DirichletDivisor
