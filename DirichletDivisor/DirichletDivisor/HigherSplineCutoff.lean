import DirichletDivisor.HigherSplineMatch

set_option linter.style.whitespace false

namespace DirichletDivisor

/-! ## The head columns of the cut residual

For the spline weight the head columns `x ≤ A` are elementary plus `splineBernS`.
For the local correction alone they still contain `partialRiesz T A`
(`splineQ_signed_expanded`).  See `notes/old_notes/4-15_cellwise_cutoff_transfer.md`. -/

/-- Head columns of the spline weight: elementary terms plus the filtered Bernoulli sum.
No `partialRiesz` term remains. -/
theorem spline_head_columns (n h T A : ℕ) (hh : 0 < h) :
    ∑ x ∈ Finset.Icc 1 A, ∑ y ∈ Finset.Icc 1 ((T + (n + 1) * h) / x),
        higherSpline (n + 1) h ((T : ℚ) - (x : ℚ) * (y : ℚ))
      = ((T : ℚ) ^ 2 / 2 - (n : ℚ) * (3 * (n : ℚ) + 5) * (h : ℚ) ^ 2 / 24)
            * splineHarmonic A
        - (T : ℚ) * (A : ℚ) / 2 + (A : ℚ) * ((A : ℚ) + 1) / 24 + splineBernS n h T A := by
  rw [← partialRiesz_add_splineQ (n + 1) h T A (by omega) hh,
    spline_partial_riesz_identity n h T A hh, splineZeroMode_eq]
  unfold splineHarmonic
  ring

/-- Moving column edges: component `j` has threshold `T + j*h` and its own head cutoff
`Aj j ≥ A`.  The common head is `x ≤ A`; the rest is listed explicitly. -/
theorem spline_head_moving_edge (s h T A : ℕ) (Aj : ℕ → ℕ)
    (hA : ∀ j ∈ Finset.range (s + 1), A ≤ Aj j) :
    (∑ j ∈ Finset.range (s + 1), higherSplineCoeff s j / higherSplineNorm s h *
        ∑ x ∈ Finset.Icc 1 (Aj j), ∑ y ∈ Finset.Icc 1 ((T + j * h) / x),
          (((T + j * h : ℕ) : ℚ) - (x : ℚ) * (y : ℚ)) ^ s)
      = (∑ j ∈ Finset.range (s + 1), higherSplineCoeff s j / higherSplineNorm s h *
          ∑ x ∈ Finset.Icc 1 A, ∑ y ∈ Finset.Icc 1 ((T + j * h) / x),
            (((T + j * h : ℕ) : ℚ) - (x : ℚ) * (y : ℚ)) ^ s)
        + ∑ j ∈ Finset.range (s + 1), higherSplineCoeff s j / higherSplineNorm s h *
          ∑ x ∈ Finset.Ioc A (Aj j), ∑ y ∈ Finset.Icc 1 ((T + j * h) / x),
            (((T + j * h : ℕ) : ℚ) - (x : ℚ) * (y : ℚ)) ^ s := by
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun j hj => ?_)
  have hAj := hA j hj
  rw [← mul_add]
  congr 1
  have hu : Finset.Icc 1 (Aj j) = Finset.Icc 1 A ∪ Finset.Ioc A (Aj j) := by
    ext x
    simp only [Finset.mem_union, Finset.mem_Icc, Finset.mem_Ioc]
    omega
  have hd : Disjoint (Finset.Icc 1 A) (Finset.Ioc A (Aj j)) := by
    rw [Finset.disjoint_left]
    intro x hx1 hx2
    simp only [Finset.mem_Icc, Finset.mem_Ioc] at hx1 hx2
    omega
  rw [hu, Finset.sum_union hd]

end DirichletDivisor
