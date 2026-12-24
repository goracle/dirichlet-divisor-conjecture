module

public import DirichletDivisor.FrequencyLocalized.AiryDispatch

@[expose] public section

set_option linter.style.whitespace false

/-!
# Algebra of `AiryApprox`

Region assembly (Lemma 5.5's `I₁/I₂` and `I₄–I₇`, and the binomial recombination of the amplitude)
needs only three facts about `AiryApprox`: it is monotone in `ε`, it adds over adjacent windows, and
a weighted finite sum of approximable windows is approximable with the weighted error sum.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem airyApprox_mono (c η4 η3 η0 : ℝ) (j : ℕ) (A B ε ε' : ℝ) (hεε : ε ≤ ε')
    (h : AiryApprox c η4 η3 η0 j A B ε) : AiryApprox c η4 η3 η0 j A B ε' := by
  obtain ⟨v, hv⟩ := h
  exact ⟨v, hv.trans hεε⟩

theorem airyApprox_add_adjacent (c η4 η3 η0 : ℝ) (j : ℕ) (A M B ε1 ε2 : ℝ)
    (h1 : AiryApprox c η4 η3 η0 j A M ε1) (h2 : AiryApprox c η4 η3 η0 j M B ε2) :
    AiryApprox c η4 η3 η0 j A B (ε1 + ε2) := by
  obtain ⟨v1, hv1⟩ := h1
  obtain ⟨v2, hv2⟩ := h2
  refine ⟨v1 + v2, ?_⟩
  have hadd := intervalIntegral.integral_add_adjacent_intervals
    (μ := MeasureTheory.volume)
    ((airyPhaseTerm_continuous c η4 η3 η0 j).intervalIntegrable A M)
    ((airyPhaseTerm_continuous c η4 η3 η0 j).intervalIntegrable M B)
  rw [← hadd]
  have e : (∫ y in A..M, airyPhaseTerm c η4 η3 η0 j y) +
        (∫ y in M..B, airyPhaseTerm c η4 η3 η0 j y) - (v1 + v2) =
      ((∫ y in A..M, airyPhaseTerm c η4 η3 η0 j y) - v1) +
        ((∫ y in M..B, airyPhaseTerm c η4 η3 η0 j y) - v2) := by ring
  rw [e]
  exact (norm_add_le _ _).trans (add_le_add hv1 hv2)

theorem airyApprox_three (c η4 η3 η0 : ℝ) (j : ℕ) (A M1 M2 B ε1 ε2 ε3 : ℝ)
    (h1 : AiryApprox c η4 η3 η0 j A M1 ε1) (h2 : AiryApprox c η4 η3 η0 j M1 M2 ε2)
    (h3 : AiryApprox c η4 η3 η0 j M2 B ε3) :
    AiryApprox c η4 η3 η0 j A B (ε1 + ε2 + ε3) :=
  airyApprox_add_adjacent c η4 η3 η0 j A M2 B (ε1 + ε2) ε3
    (airyApprox_add_adjacent c η4 η3 η0 j A M1 M2 ε1 ε2 h1 h2) h3

/-- A weighted finite sum of approximable windows. -/
theorem airyApprox_weighted_sum {ι : Type*} (s : Finset ι) (c η4 η3 η0 : ℝ) (j : ℕ)
    (A B : ι → ℝ) (w : ι → ℂ) (ε : ι → ℝ)
    (h : ∀ i ∈ s, AiryApprox c η4 η3 η0 j (A i) (B i) (ε i)) :
    ∃ v : ℂ, ‖(∑ i ∈ s, w i * ∫ y in (A i)..(B i), airyPhaseTerm c η4 η3 η0 j y) - v‖ ≤
      ∑ i ∈ s, ‖w i‖ * ε i := by
  classical
  refine ⟨∑ i ∈ s, w i * (if hi : i ∈ s then Classical.choose (h i hi) else 0), ?_⟩
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun i hi => ?_))
  rw [← mul_sub, norm_mul]
  refine mul_le_mul_of_nonneg_left ?_ (norm_nonneg _)
  rw [dif_pos hi]
  exact Classical.choose_spec (h i hi)

/-- Uniform version: a common `ε` on every window of the family. -/
theorem airyApprox_weighted_sum_uniform {ι : Type*} (s : Finset ι) (c η4 η3 η0 : ℝ) (j : ℕ)
    (A B : ι → ℝ) (w : ι → ℂ) (ε : ℝ) (hε : 0 ≤ ε)
    (h : ∀ i ∈ s, AiryApprox c η4 η3 η0 j (A i) (B i) ε) :
    ∃ v : ℂ, ‖(∑ i ∈ s, w i * ∫ y in (A i)..(B i), airyPhaseTerm c η4 η3 η0 j y) - v‖ ≤
      (∑ i ∈ s, ‖w i‖) * ε := by
  obtain ⟨v, hv⟩ := airyApprox_weighted_sum s c η4 η3 η0 j A B w (fun _ => ε) h
  refine ⟨v, hv.trans (le_of_eq ?_)⟩
  rw [Finset.sum_mul]

end ThreeTen
end DirichletDivisor
