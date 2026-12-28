import DirichletDivisor.FrequencyLocalized.ExpSumEvalInst

/-!
# WP9(i): periodic reduction of the phase coefficients (Hiary (4.43), "periodicity of the exponential")

`e(β_s k^s)` depends only on `β_s` mod `1` for integer `k`, so every `β` can be replaced by one with
`|β_s| ≤ 1/2` without changing `expPolySum`; this is what makes the evaluator hypothesis
`expAdm` (`|β_s| ≤ 1/2`) satisfiable by the saddle coefficients.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem expPolySum_shift_int (M l S : ℕ) (β : ℕ → ℝ) (n : ℕ → ℤ) :
    expPolySum M l S (fun s => β s + (n s : ℝ)) = expPolySum M l S β := by
  unfold expPolySum
  refine congrArg (fun z => ((M : ℂ) ^ l)⁻¹ * z) (Finset.sum_congr rfl fun k _ => ?_)
  refine congrArg (fun z => (k : ℂ) ^ l * z) ?_
  have hint : ∑ s ∈ Finset.Icc 1 S, ((n s : ℝ) * (k : ℝ) ^ s) = ((∑ s ∈ Finset.Icc 1 S, n s * (k : ℤ) ^ s : ℤ) : ℝ) := by
    push_cast; rfl
  have hsplit : ∑ s ∈ Finset.Icc 1 S, (((β s + (n s : ℝ)) * (k : ℝ) ^ s : ℝ) : ℂ) =
      ∑ s ∈ Finset.Icc 1 S, ((β s * (k : ℝ) ^ s : ℝ) : ℂ) + (((∑ s ∈ Finset.Icc 1 S, n s * (k : ℤ) ^ s : ℤ) : ℝ) : ℂ) := by
    rw [← hint]
    push_cast
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun s _ => by ring
  rw [hsplit, mul_add, Complex.exp_add]
  have : Complex.exp (2 * Real.pi * Complex.I * (((∑ s ∈ Finset.Icc 1 S, n s * (k : ℤ) ^ s : ℤ) : ℝ) : ℂ)) = 1 := by
    rw [show (2 * Real.pi * Complex.I * (((∑ s ∈ Finset.Icc 1 S, n s * (k : ℤ) ^ s : ℤ) : ℝ) : ℂ)) =
      ((∑ s ∈ Finset.Icc 1 S, n s * (k : ℤ) ^ s : ℤ) : ℂ) * (2 * Real.pi * Complex.I) by push_cast; ring]
    exact Complex.exp_int_mul_two_pi_mul_I _
  rw [this, mul_one]

/-- Every coefficient vector is equivalent to one in the box `|β_s| ≤ 1/2`. -/
theorem exists_reduced (M l S : ℕ) (β : ℕ → ℝ) :
    ∃ β' : ℕ → ℝ, (∀ s, |β' s| ≤ 1 / 2) ∧ expPolySum M l S β' = expPolySum M l S β := by
  refine ⟨fun s => β s + ((-round (β s) : ℤ) : ℝ), fun s => ?_, expPolySum_shift_int M l S β _⟩
  have := abs_sub_round (β s)
  push_cast
  rw [show β s + -(round (β s) : ℝ) = β s - round (β s) by ring]
  exact this

end ThreeTen
end DirichletDivisor
