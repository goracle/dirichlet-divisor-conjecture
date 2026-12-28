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

/-- **Weight replacement**: if the amplitude `w k` is within `δ` of a polynomial weight `Q(k)` for
`k ≤ M`, replacing it changes an exponential sum by at most `(M+1) δ`. -/
theorem expSum_weight_replace (M : ℕ) (w : ℕ → ℂ) (Q : Polynomial ℂ) (f : ℕ → ℝ) (δ : ℝ)
    (h : ∀ k ∈ Finset.range (M + 1), ‖w k - Q.eval (k : ℂ)‖ ≤ δ) :
    ‖∑ k ∈ Finset.range (M + 1), w k * Complex.exp (2 * Real.pi * Complex.I * (f k : ℂ)) -
      ∑ k ∈ Finset.range (M + 1), Q.eval (k : ℂ) *
        Complex.exp (2 * Real.pi * Complex.I * (f k : ℂ))‖ ≤ ((M : ℝ) + 1) * δ := by
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  calc ∑ k ∈ Finset.range (M + 1), ‖w k * Complex.exp (2 * Real.pi * Complex.I * (f k : ℂ)) -
          Q.eval (k : ℂ) * Complex.exp (2 * Real.pi * Complex.I * (f k : ℂ))‖
      ≤ ∑ _k ∈ Finset.range (M + 1), δ := by
        refine Finset.sum_le_sum fun k hk => ?_
        rw [← sub_mul, norm_mul]
        have he : ‖Complex.exp (2 * Real.pi * Complex.I * (f k : ℂ))‖ = 1 := by
          rw [show 2 * Real.pi * Complex.I * (f k : ℂ) = ((2 * Real.pi * f k : ℝ) : ℂ) * Complex.I by
            push_cast; ring]
          exact Complex.norm_exp_ofReal_mul_I _
        rw [he, mul_one]; exact h k hk
    _ = ((M : ℝ) + 1) * δ := by simp

/-- **Bulk/tail split** (Hiary §4.3): dropping the terms outside `[a, b)` costs at most
`(a + (M + 1 − b))` times the bound `B` on the dropped terms. -/
theorem sum_bulk_tail (M a b : ℕ) (hab : a ≤ b) (hbM : b ≤ M + 1) (t : ℕ → ℂ) (B : ℝ) (hB0 : 0 ≤ B)
    (hB : ∀ k ∈ Finset.range (M + 1), k ∉ Finset.Ico a b → ‖t k‖ ≤ B) :
    ‖∑ k ∈ Finset.range (M + 1), t k - ∑ k ∈ Finset.Ico a b, t k‖ ≤ ((a + (M + 1 - b) : ℕ) : ℝ) * B := by
  have hsub : Finset.Ico a b ⊆ Finset.range (M + 1) := by
    intro k hk; rw [Finset.mem_Ico] at hk; rw [Finset.mem_range]; omega
  rw [← Finset.sum_sdiff hsub, add_sub_cancel_right]
  refine (norm_sum_le _ _).trans ?_
  calc ∑ k ∈ Finset.range (M + 1) \ Finset.Ico a b, ‖t k‖
      ≤ ∑ _k ∈ Finset.range (M + 1) \ Finset.Ico a b, B :=
        Finset.sum_le_sum fun k hk => by
          rw [Finset.mem_sdiff] at hk; exact hB k hk.1 hk.2
    _ = ((Finset.range (M + 1) \ Finset.Ico a b).card : ℝ) * B := by simp
    _ = ((a + (M + 1 - b) : ℕ) : ℝ) * B := by
        congr 2
        rw [Finset.card_sdiff_of_subset hsub, Finset.card_range, Nat.card_Ico]
        omega

end ThreeTen
end DirichletDivisor
