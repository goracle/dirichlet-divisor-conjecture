import DirichletDivisor.HigherSplineRiesz

set_option linter.style.whitespace false

namespace DirichletDivisor

/-! ## Cellwise reduction of the spline weight to truncated powers

For ANY finite index set (a Farey cell's lattice-point region, a strip, a polygon, a cut subtree),
the spline-weight sum is `(1/norm) ∑_j c_j ∑_i (T + jh - z_i)_+^s`.  So a cellwise cutoff identity
for the spline weight reduces to the same identity for the `s+1` truncated-power weights
`z ↦ (T + jh - z)_+^s`; the coefficients `c_j` and the normalisation factor out of every cell. -/

theorem sum_splineWeight_decompose {ι : Type*} (S : Finset ι) (s h T : ℕ) (z : ι → ℤ) :
    ∑ i ∈ S, splineWeight s h T (z i)
      = (∑ j ∈ Finset.range (s + 1), higherSplineCoeff s j *
          ∑ i ∈ S, (max ((T : ℚ) - ((z i : ℤ) : ℚ) + (j : ℚ) * (h : ℚ)) 0) ^ s)
        / higherSplineNorm s h := by
  unfold splineWeight higherSpline
  rw [← Finset.sum_div]
  congr 1
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  rw [Finset.mul_sum]

/-- Additivity over a disjoint split of the index set (e.g. low part / first-high cut subtrees). -/
theorem sum_splineWeight_union {ι : Type*} [DecidableEq ι] (S₁ S₂ : Finset ι) (hd : Disjoint S₁ S₂)
    (s h T : ℕ) (z : ι → ℤ) :
    ∑ i ∈ S₁ ∪ S₂, splineWeight s h T (z i)
      = ∑ i ∈ S₁, splineWeight s h T (z i) + ∑ i ∈ S₂, splineWeight s h T (z i) :=
  Finset.sum_union hd

end DirichletDivisor
