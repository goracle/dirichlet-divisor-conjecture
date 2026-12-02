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
      WeightedTopSquareRootState n a2 x2 y2 c2 →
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
    exact le_min hceil hsqrt
  have hxMinMax : xMin ≤ Nat.sqrt n := by
    exact Nat.min_le_right _ _
  have hInit :=
    weightedTopInitialLoop_eq_sqrtHalfRegion_of_stateStepExact
      n xMin 10 hn hxMin hxMinMax
      (fun a2 x2 y2 c2 hs => hstep a2 x2 y2 c2 hs)
  simpa [weightedHalfRegion, xMin, hn0] using hInit


/--
The half-region evaluator is exact assuming the one-step identity only on
the square-root states actually visited by the top loop.
-/
theorem weightedHalfRegion_eq_sqrtHalfRegion_of_stateStepExact
    (n : ℕ) (hn : 0 < n)
    (hstep : ∀ a2 x2 y2 c2,
      WeightedTopSquareRootState n a2 x2 y2 c2 →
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
  have hxMin : 1 ≤ xMin := le_min hceil hsqrt
  have hxMinMax : xMin ≤ Nat.sqrt n := Nat.min_le_right _ _
  have hInit :
      weightedS1 n xMin +
          weightedS2 n xMin (Nat.sqrt n) (n / Nat.sqrt n) +
          weightedTopLoop n xMin 10 (n + 1) 1 (Nat.sqrt n)
            (n / Nat.sqrt n) (Nat.sqrt n + n / Nat.sqrt n) =
        ∑ x ∈ Finset.Icc (1 : ℕ) (Nat.sqrt n),
          ∑ y ∈ Finset.Icc (1 : ℕ) (n / x),
            ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) :=
    weightedTopInitialLoop_eq_sqrtHalfRegion_of_stateStepExact
      n xMin 10 hn hxMin hxMinMax (by
        intro a2 x2 y2 c2 hstate
        simpa [xMin] using hstep a2 x2 y2 c2 hstate)
  simpa [weightedHalfRegion, xMin, hn0] using hInit

/-!
## Square-root reflection of the full product-pair region

The half-region used by the algorithm is not the upper-triangular half
(x ≤ y).  It is the set of pairs whose first coordinate is at most
⌊√n⌋.  Its transpose is the corresponding second-coordinate half, and
their intersection is the square box.
-/

/-- Product pairs with first coordinate at most the square-root cutoff. -/
def weightedRootHalfPairs (n : ℕ) : Finset (ℕ × ℕ) :=
  (Finset.Icc 1 (Nat.sqrt n) ×ˢ Finset.Icc 1 n).filter
    (fun p => p.1 * p.2 ≤ n)

/-- The square box contained in both square-root halves. -/
def weightedRootSquarePairs (n : ℕ) : Finset (ℕ × ℕ) :=
  Finset.Icc 1 (Nat.sqrt n) ×ˢ Finset.Icc 1 (Nat.sqrt n)

/-- Weighted sum over the first-coordinate square-root half. -/
def weightedRootHalfPairTarget (n : ℕ) : ℝ :=
  ∑ p ∈ weightedRootHalfPairs n, ((n + 1 : ℝ) - (p.1 : ℝ) * p.2)

/-- The same first-coordinate half, written as the nested hyperbola sum. -/
def weightedRootHalfNestedTarget (n : ℕ) : ℝ :=
  ∑ x ∈ Finset.Icc 1 (Nat.sqrt n),
    ∑ y ∈ Finset.Icc 1 (n / x),
      ((n + 1 : ℝ) - (x : ℝ) * y)

/-- Weighted sum over the square box, which is the overlap of the two halves. -/
def weightedRootSquareTarget (n : ℕ) : ℝ :=
  ∑ x ∈ Finset.Icc 1 (Nat.sqrt n),
    ∑ y ∈ Finset.Icc 1 (Nat.sqrt n),
      ((n + 1 : ℝ) - (x : ℝ) * y)

private theorem weightedPairSet_mem_iff (n : ℕ) (p : ℕ × ℕ) :
    p ∈ weightedPairSet n ↔
      1 ≤ p.1 ∧ p.1 ≤ n ∧ 1 ≤ p.2 ∧ p.2 ≤ n ∧ p.1 * p.2 ≤ n := by
  simp only [weightedPairSet, Finset.mem_filter, Finset.mem_product,
    Finset.mem_Icc]
  tauto

/--
The half-pair set is exactly the product box with x ≤ √n and xy ≤ n.
The ambient upper bound y ≤ n is automatic from x ≥ 1 and xy ≤ n.
-/
theorem weightedRootHalfPairs_eq_productFilter (n : ℕ) :
    weightedRootHalfPairs n =
      (Finset.Icc 1 (Nat.sqrt n) ×ˢ Finset.Icc 1 n).filter
        (fun p => p.1 * p.2 ≤ n) := by
  rfl

private theorem weightedRootHalfPairs_mem_iff (n : ℕ) (p : ℕ × ℕ) :
    p ∈ weightedRootHalfPairs n ↔
      p ∈ weightedPairSet n ∧ p.1 ≤ Nat.sqrt n := by
  rw [weightedRootHalfPairs_eq_productFilter]
  constructor
  · intro hp
    simp only [Finset.mem_filter, Finset.mem_product, Finset.mem_Icc] at hp
    rcases hp with ⟨⟨⟨hx1, hxroot⟩, ⟨hy1, hyn⟩⟩, hprod⟩
    have hxn : p.1 ≤ n := hxroot.trans (Nat.sqrt_le_self n)
    exact ⟨(weightedPairSet_mem_iff n p).2
      ⟨hx1, hxn, hy1, hyn, hprod⟩, hxroot⟩
  · rintro ⟨hpS, hxroot⟩
    rcases (weightedPairSet_mem_iff n p).1 hpS with
      ⟨hx1, -, hy1, hyn, hprod⟩
    simp only [Finset.mem_filter, Finset.mem_product, Finset.mem_Icc]
    exact ⟨⟨⟨hx1, hxroot⟩, ⟨hy1, hyn⟩⟩, hprod⟩

/-- Rewrite the half-pair sum as the nested square-root hyperbola sum. -/
theorem weightedRootHalfPairTarget_eq_nested (n : ℕ) :
    weightedRootHalfPairTarget n = weightedRootHalfNestedTarget n := by
  classical
  unfold weightedRootHalfPairTarget weightedRootHalfNestedTarget
  rw [weightedRootHalfPairs_eq_productFilter]
  rw [Finset.sum_filter, Finset.sum_product]
  apply Finset.sum_congr rfl
  intro x hx
  have hxpos : 0 < x := (Finset.mem_Icc.mp hx).1
  have hY :
      (Finset.Icc 1 n).filter (fun y => x * y ≤ n) =
        Finset.Icc 1 (n / x) := by
    ext y
    simp only [Finset.mem_filter, Finset.mem_Icc]
    constructor
    · rintro ⟨⟨hy1, hyn⟩, hprod⟩
      exact ⟨hy1, (Nat.le_div_iff_mul_le hxpos).2
        (by simpa [Nat.mul_comm] using hprod)⟩
    · rintro ⟨hy1, hydiv⟩
      have hyn : y ≤ n := (hydiv.trans (Nat.div_le_self n x))
      exact ⟨⟨hy1, hyn⟩, by
        simpa [Nat.mul_comm] using
          (Nat.le_div_iff_mul_le hxpos).1 hydiv⟩
  rw [← Finset.sum_filter, hY]

/-- The square-box pair sum is the corresponding nested square sum. -/
theorem weightedRootSquarePairs_sum (n : ℕ) :
    (∑ p ∈ weightedRootSquarePairs n,
      ((n + 1 : ℝ) - (p.1 : ℝ) * p.2)) =
      weightedRootSquareTarget n := by
  unfold weightedRootSquarePairs weightedRootSquareTarget
  rw [Finset.sum_product]

/--
The full product-pair target is twice the first-coordinate square-root
half, minus the square-box overlap.  This is the exact two-dimensional
inclusion-exclusion identity behind the algorithm's final reflection.
-/
theorem weightedPairTarget_eq_two_rootHalf_sub_square (n : ℕ) :
    weightedPairTarget n =
      2 * weightedRootHalfPairTarget n - weightedRootSquareTarget n := by
  classical
  let S := weightedPairSet n
  let A := weightedRootHalfPairs n
  let B := S.filter (fun p => p.2 ≤ Nat.sqrt n)
  let I := A ∩ B
  let D := B \ A
  let f : ℕ × ℕ → ℝ := fun p => ((n + 1 : ℝ) - (p.1 : ℝ) * p.2)
  have hAmem (p : ℕ × ℕ) :
      p ∈ A ↔ p ∈ S ∧ p.1 ≤ Nat.sqrt n := by
    simpa [A, S] using weightedRootHalfPairs_mem_iff n p
  have hBmem (p : ℕ × ℕ) :
      p ∈ B ↔ p ∈ S ∧ p.2 ≤ Nat.sqrt n := by
    simp [B, S]
  have hSmem := weightedPairSet_mem_iff n
  have hCover : S = A ∪ B := by
    ext p
    rw [Finset.mem_union, hAmem p, hBmem p]
    constructor
    · intro hpS
      by_cases hx : p.1 ≤ Nat.sqrt n
      · exact Or.inl ⟨hpS, hx⟩
      · right
        have hx' : Nat.sqrt n + 1 ≤ p.1 := by omega
        have hy : p.2 ≤ Nat.sqrt n := by
          by_contra hy'
          have hy'' : Nat.sqrt n + 1 ≤ p.2 := by omega
          obtain ⟨_, _, _, _, hprod⟩ := (hSmem p).1 hpS
          have hprod' :
              (Nat.sqrt n + 1) * (Nat.sqrt n + 1) ≤ p.1 * p.2 :=
            Nat.mul_le_mul hx' hy''
          have hroot : n < (Nat.sqrt n + 1) * (Nat.sqrt n + 1) := by
            simpa using Nat.lt_succ_sqrt n
          omega
        exact ⟨hpS, hy⟩
    · rintro (⟨hpS, _⟩ | ⟨hpS, _⟩)
      · exact hpS
      · exact hpS
  have hSwap (p : ℕ × ℕ) : p ∈ S ↔ p.swap ∈ S := by
    rw [hSmem p, hSmem p.swap]
    simp only [Prod.fst_swap, Prod.snd_swap]
    constructor
    · rintro ⟨hx1, hxn, hy1, hyn, hprod⟩
      exact ⟨hy1, hyn, hx1, hxn, by simpa [Nat.mul_comm] using hprod⟩
    · rintro ⟨hy1, hyn, hx1, hxn, hprod⟩
      exact ⟨hx1, hxn, hy1, hyn, by simpa [Nat.mul_comm] using hprod⟩
  have hBsum :
      (∑ p ∈ B, f p) = ∑ p ∈ A, f p := by
    change
      (∑ p ∈ S.filter (fun p => p.2 ≤ Nat.sqrt n), f p) =
        ∑ p ∈ A, f p
    refine Finset.sum_nbij' Prod.swap Prod.swap ?_ ?_ ?_ ?_ ?_
    · intro p hp
      rw [Finset.mem_filter] at hp
      rw [hAmem]
      exact ⟨(hSwap p).mp hp.1, by simpa [Prod.swap] using hp.2⟩
    · intro p hp
      rw [hAmem] at hp
      change p.swap ∈ S.filter (fun q => q.2 ≤ Nat.sqrt n)
      simp only [Finset.mem_filter]
      exact ⟨(hSwap p).mp hp.1, by simpa [Prod.swap] using hp.2⟩
    · intro p hp
      exact Prod.swap_swap p
    · intro p hp
      exact Prod.swap_swap p
    · intro p hp
      simp only [f, Prod.fst_swap, Prod.snd_swap]
      ring
  have hInter : I = weightedRootSquarePairs n := by
    ext p
    rw [Finset.mem_inter, hAmem p, hBmem p]
    simp only [weightedRootSquarePairs, Finset.mem_product,
      Finset.mem_Icc]
    constructor
    · rintro ⟨⟨hpS, hx⟩, ⟨_, hy⟩⟩
      rcases (hSmem p).1 hpS with ⟨hx1, -, hy1, -, -⟩
      exact ⟨⟨hx1, hx⟩, ⟨hy1, hy⟩⟩
    · rintro ⟨⟨hx1, hx⟩, ⟨hy1, hy⟩⟩
      have hxn : p.1 ≤ n := hx.trans (Nat.sqrt_le_self n)
      have hyn : p.2 ≤ n := hy.trans (Nat.sqrt_le_self n)
      have hprod : p.1 * p.2 ≤ n :=
        (Nat.mul_le_mul hx hy).trans (Nat.sqrt_le n)
      have hpS : p ∈ S :=
        (hSmem p).2 ⟨hx1, hxn, hy1, hyn, hprod⟩
      exact ⟨⟨hpS, hx⟩, ⟨hpS, hy⟩⟩
  have hDisjA : Disjoint A D := by
    apply Finset.disjoint_left.mpr
    intro p hpA hpD
    have hpD' := Finset.mem_sdiff.mp hpD
    exact hpD'.2 hpA
  have hUnion : A ∪ D = S := by
    ext p
    constructor
    · intro hp
      rcases Finset.mem_union.mp hp with hpA | hpD
      · exact ((hAmem p).1 hpA).1
      · exact ((hBmem p).1 (Finset.mem_sdiff.mp hpD).1).1
    · intro hpS
      have hpAB : p ∈ A ∨ p ∈ B := by
        rw [hCover] at hpS
        exact Finset.mem_union.mp hpS
      rcases hpAB with hpA | hpB
      · exact Finset.mem_union.mpr (Or.inl hpA)
      · by_cases hpA : p ∈ A
        · exact Finset.mem_union.mpr (Or.inl hpA)
        · exact Finset.mem_union.mpr
            (Or.inr (Finset.mem_sdiff.mpr ⟨hpB, hpA⟩))
  have hDisjI : Disjoint I D := by
    apply Finset.disjoint_left.mpr
    intro p hpI hpD
    have hpD' := Finset.mem_sdiff.mp hpD
    exact hpD'.2 (Finset.mem_inter.mp hpI).1
  have hIUnion : I ∪ D = B := by
    ext p
    simp only [I, D, Finset.mem_union, Finset.mem_inter, Finset.mem_sdiff]
    tauto
  have hSumS :
      (∑ p ∈ S, f p) = (∑ p ∈ A, f p) + (∑ p ∈ D, f p) := by
    rw [← hUnion, Finset.sum_union hDisjA]
  have hSumB :
      (∑ p ∈ B, f p) = (∑ p ∈ I, f p) + (∑ p ∈ D, f p) := by
    rw [← hIUnion, Finset.sum_union hDisjI]
  have hSquare :
      (∑ p ∈ I, f p) = weightedRootSquareTarget n := by
    rw [hInter]
    simpa [f] using weightedRootSquarePairs_sum n
  have hD :
      (∑ p ∈ D, f p) =
        (∑ p ∈ A, f p) - (∑ p ∈ I, f p) := by
    linarith [hSumB, hBsum]
  rw [← hSquare]
  change
    (∑ p ∈ S, f p) =
      2 * (∑ p ∈ A, f p) - (∑ p ∈ I, f p)
  rw [hD] at hSumS
  linarith [hSumS]

/-- The square-box target is exactly the diagonal-square closed form. -/
theorem weightedRootSquareTarget_eq_diagonalSquare (n : ℕ) :
    weightedRootSquareTarget n = (weightedDiagonalSquare n : ℝ) := by
  rw [weightedDiagonalSquare_eq_squareBoxSum]
  unfold weightedRootSquareTarget
  simp only [Int.cast_sum, Int.cast_sub, Int.cast_add, Int.cast_mul,
    Int.cast_natCast]
  ring_nf

/--
The default weighted evaluator computes the exact product-pair target,
provided each active top-loop step satisfies its local residual identity.
Together with weightedDivisorTarget_eq_pairTarget, this is the full
correctness statement for the A078567 weighted sum.
-/
theorem weightedEvaluateDefault_eq_pairTarget_of_stepExact
    (n : ℕ) (hn : 0 < n)
    (hstep : ∀ a2 x2 y2 c2,
      WeightedTopSquareRootState n a2 x2 y2 c2 →
      weightedTopStepExact n
        (min (ceilCubeRoot (2 * n)) (Nat.sqrt n)) 10
        a2 x2 y2 c2) :
    (weightedEvaluateDefault n : ℝ) = weightedPairTarget n := by
  have hHalf :=
    weightedHalfRegion_eq_sqrtHalfRegion_of_stepExact n hn hstep
  have hHalfCast :
      (weightedHalfRegion n 1 10 : ℝ) =
        weightedRootHalfNestedTarget n := by
    rw [hHalf]
    unfold weightedRootHalfNestedTarget
    simp only [Int.cast_sum, Int.cast_sub, Int.cast_add, Int.cast_mul,
      Int.cast_natCast]
    ring_nf
  have hHalfPair :
      (weightedHalfRegion n 1 10 : ℝ) =
        weightedRootHalfPairTarget n := by
    rw [hHalfCast, ← weightedRootHalfPairTarget_eq_nested]
  have hEval :
      (weightedEvaluateDefault n : ℝ) =
        2 * (weightedHalfRegion n 1 10 : ℝ) -
          (weightedDiagonalSquare n : ℝ) := by
    simp [weightedEvaluateDefault, weightedEvaluate, hn.ne']
  rw [hEval, hHalfPair, ← weightedRootSquareTarget_eq_diagonalSquare]
  exact (weightedPairTarget_eq_two_rootHalf_sub_square n).symm

/--
The default weighted evaluator agrees exactly with the divisor-weighted
finite sum defining the shifted A078567 value, once the top-loop local
step identities are supplied.
-/
theorem weightedEvaluateDefault_eq_weightedDivisorTarget_of_stepExact
    (n : ℕ) (hn : 0 < n)
    (hstep : ∀ a2 x2 y2 c2,
      WeightedTopSquareRootState n a2 x2 y2 c2 →
      weightedTopStepExact n
        (min (ceilCubeRoot (2 * n)) (Nat.sqrt n)) 10
        a2 x2 y2 c2) :
    (weightedEvaluateDefault n : ℝ) = weightedDivisorTarget n := by
  rw [weightedEvaluateDefault_eq_pairTarget_of_stepExact n hn hstep,
    ← weightedDivisorTarget_eq_pairTarget]

/--
The default weighted evaluator equals the divisor-weighted A078567 finite
sum, assuming only the reachable-state top-step identities.
-/
theorem weightedEvaluateDefault_eq_weightedDivisorTarget_of_stateStepExact
    (n : ℕ) (hn : 0 < n)
    (hstep : ∀ a2 x2 y2 c2,
      WeightedTopSquareRootState n a2 x2 y2 c2 →
      weightedTopStepExact n
        (min (ceilCubeRoot (2 * n)) (Nat.sqrt n)) 10
        a2 x2 y2 c2) :
    (weightedEvaluateDefault n : ℝ) = weightedDivisorTarget n := by
  have hHalf :
      weightedHalfRegion n 1 10 =
        ∑ x ∈ Finset.Icc (1 : ℕ) (Nat.sqrt n),
          ∑ y ∈ Finset.Icc (1 : ℕ) (n / x),
            ((n : ℤ) + 1 - (x : ℤ) * (y : ℤ)) :=
    weightedHalfRegion_eq_sqrtHalfRegion_of_stateStepExact n hn hstep
  have hHalfCast :
      (weightedHalfRegion n 1 10 : ℝ) =
        weightedRootHalfNestedTarget n := by
    rw [hHalf]
    unfold weightedRootHalfNestedTarget
    simp only [Int.cast_sum, Int.cast_sub, Int.cast_add, Int.cast_mul,
      Int.cast_natCast]
    ring_nf
  have hHalfPair :
      (weightedHalfRegion n 1 10 : ℝ) =
        weightedRootHalfPairTarget n := by
    rw [hHalfCast, ← weightedRootHalfPairTarget_eq_nested]
  have hEval :
      (weightedEvaluateDefault n : ℝ) =
        2 * (weightedHalfRegion n 1 10 : ℝ) -
          (weightedDiagonalSquare n : ℝ) := by
    simp [weightedEvaluateDefault, weightedEvaluate, hn.ne']
  rw [hEval, hHalfPair, ← weightedRootSquareTarget_eq_diagonalSquare]
  calc
    2 * weightedRootHalfPairTarget n - weightedRootSquareTarget n =
        weightedPairTarget n :=
          (weightedPairTarget_eq_two_rootHalf_sub_square n).symm
    _ = weightedDivisorTarget n :=
          (weightedDivisorTarget_eq_pairTarget n).symm

end Sladkey
end DirichletDivisor
