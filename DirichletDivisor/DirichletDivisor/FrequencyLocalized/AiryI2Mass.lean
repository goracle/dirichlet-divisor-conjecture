module

public import DirichletDivisor.FrequencyLocalized.AiryFamilySum
public import DirichletDivisor.FrequencyLocalized.QuadI2Final

@[expose] public section

set_option linter.style.whitespace false

/-!
# Evaluating `i2AiryP`: the weight mass of the `I₂` reduction

`approx_weighted_sum` is the generic composition step: a weighted finite sum of approximable complex
values is approximable with the weighted error sum.  Applied in layers to `i2AiryMom` and `i2AiryP`
it gives the total weight mass of the `I₂` reduction.

The hypothesis is uniform over every (5.27) integral the reduction can produce — which is what
`airyApprox_bounded_sel` supplies, since that evaluator holds for every `c`, `η3`, `η0` and every
order, needing only `|η4| ≤ H` and the window.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- **Generic composition.** -/
theorem approx_weighted_sum {ι : Type*} (s : Finset ι) (X : ι → ℂ) (w : ι → ℂ) (d : ι → ℝ)
    (h : ∀ i ∈ s, ∃ v : ℂ, ‖X i - v‖ ≤ d i) :
    ∃ v : ℂ, ‖(∑ i ∈ s, w i * X i) - v‖ ≤ ∑ i ∈ s, ‖w i‖ * d i := by
  classical
  refine ⟨∑ i ∈ s, w i * (if hi : i ∈ s then Classical.choose (h i hi) else 0), ?_⟩
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun i hi => ?_))
  rw [← mul_sub, norm_mul]
  refine mul_le_mul_of_nonneg_left ?_ (norm_nonneg _)
  rw [dif_pos hi]
  exact Classical.choose_spec (h i hi)

theorem approx_sum {ι : Type*} (s : Finset ι) (X : ι → ℂ) (d : ι → ℝ)
    (h : ∀ i ∈ s, ∃ v : ℂ, ‖X i - v‖ ≤ d i) :
    ∃ v : ℂ, ‖(∑ i ∈ s, X i) - v‖ ≤ ∑ i ∈ s, d i := by
  obtain ⟨v, hv⟩ := approx_weighted_sum s X (fun _ => 1) d h
  refine ⟨v, ?_⟩
  simpa using hv

theorem approx_add (X Y : ℂ) (dX dY : ℝ) (hX : ∃ v : ℂ, ‖X - v‖ ≤ dX)
    (hY : ∃ v : ℂ, ‖Y - v‖ ≤ dY) : ∃ v : ℂ, ‖(X + Y) - v‖ ≤ dX + dY := by
  obtain ⟨vX, hvX⟩ := hX
  obtain ⟨vY, hvY⟩ := hY
  refine ⟨vX + vY, ?_⟩
  have e : X + Y - (vX + vY) = (X - vX) + (Y - vY) := by ring
  rw [e]
  exact (norm_add_le _ _).trans (add_le_add hvX hvY)

noncomputable def i2MomMassInner (p q : ℝ) (k N : ℕ) (ε : ℝ) : ℝ :=
  ∑ m ∈ Finset.range N, ‖momentCoef k m‖ * ((|q| + |p|) ^ m * ε)

noncomputable def i2MomMassFrac (w p q : ℝ) (k N : ℕ) (ε : ℝ) : ℝ :=
  ∑ m ∈ Finset.range N, ‖momentCoef k m * ((w - ⌊w⌋₊ : ℝ) : ℂ) ^ m‖ * ((|q| + |p|) ^ m * ε)

noncomputable def i2MomMass (w p q : ℝ) (s N : ℕ) (ε : ℝ) : ℝ :=
  (∑ n ∈ Finset.range ⌊w⌋₊, ∑ k ∈ Finset.range (s + 1),
      ‖((s.choose k : ℂ) * (n : ℂ) ^ (s - k))‖ * i2MomMassInner p q k N ε) +
    ∑ k ∈ Finset.range (s + 1),
      ‖(((s.choose k : ℂ) * ((⌊w⌋₊ : ℝ) : ℂ) ^ (s - k)) * (((w - ⌊w⌋₊ : ℝ) : ℂ) ^ (k + 1)))‖ *
        i2MomMassFrac w p q k N ε

noncomputable def i2AiryMass (β w p q : ℝ) (T N : ℕ) (ε : ℝ) : ℝ :=
  ∑ t ∈ Finset.range T, ‖i2CT β t‖ * i2MomMass w p q (2 * t) N ε

/-- One `i2AiryMom`, evaluated. -/
theorem i2AiryMom_approx (c η4 η3 η0 a b : ℝ) (j : ℕ) (w p q : ℝ) (s N : ℕ) (ε : ℝ)
    (hε : 0 ≤ ε)
    (h : ∀ (r : ℝ) (i : ℕ), AiryApprox c η4 (η3 + r * q) (η0 + r * p) (j + i) a b ε) :
    ∃ v : ℂ, ‖i2AiryMom c η4 η3 η0 a b j w p q s N - v‖ ≤ i2MomMass w p q s N ε := by
  have hinner : ∀ (r : ℝ) (k : ℕ), ∃ v : ℂ,
      ‖(∑ m ∈ Finset.range N, momentCoef k m * i2Ay c η4 η3 η0 a b j r p q m) - v‖ ≤
        i2MomMassInner p q k N ε := by
    intro r k
    exact approx_weighted_sum (Finset.range N) (fun m => i2Ay c η4 η3 η0 a b j r p q m)
      (fun m => momentCoef k m) (fun m => (|q| + |p|) ^ m * ε)
      (fun m _ => i2Ay_approx c η4 η3 η0 a b j r p q m ε hε (fun i _ => h r i))
  have hinnerF : ∀ (r : ℝ) (k : ℕ), ∃ v : ℂ,
      ‖(∑ m ∈ Finset.range N, (momentCoef k m * ((w - ⌊w⌋₊ : ℝ) : ℂ) ^ m) *
          i2Ay c η4 η3 η0 a b j r p q m) - v‖ ≤ i2MomMassFrac w p q k N ε := by
    intro r k
    exact approx_weighted_sum (Finset.range N) (fun m => i2Ay c η4 η3 η0 a b j r p q m)
      (fun m => momentCoef k m * ((w - ⌊w⌋₊ : ℝ) : ℂ) ^ m) (fun m => (|q| + |p|) ^ m * ε)
      (fun m _ => i2Ay_approx c η4 η3 η0 a b j r p q m ε hε (fun i _ => h r i))
  have hpart1 : ∃ v : ℂ,
      ‖(∑ n ∈ Finset.range ⌊w⌋₊, ∑ k ∈ Finset.range (s + 1),
            ((s.choose k : ℂ) * (n : ℂ) ^ (s - k)) *
              ∑ m ∈ Finset.range N, momentCoef k m *
                i2Ay c η4 η3 η0 a b j (n : ℝ) p q m) - v‖ ≤
        ∑ n ∈ Finset.range ⌊w⌋₊, ∑ k ∈ Finset.range (s + 1),
          ‖((s.choose k : ℂ) * (n : ℂ) ^ (s - k))‖ * i2MomMassInner p q k N ε := by
    refine approx_sum (Finset.range ⌊w⌋₊) _ _ (fun n _ => ?_)
    exact approx_weighted_sum (Finset.range (s + 1))
      (fun k => ∑ m ∈ Finset.range N, momentCoef k m * i2Ay c η4 η3 η0 a b j (n : ℝ) p q m)
      (fun k => ((s.choose k : ℂ) * (n : ℂ) ^ (s - k)))
      (fun k => i2MomMassInner p q k N ε) (fun k _ => hinner (n : ℝ) k)
  have hpart2 : ∃ v : ℂ,
      ‖(∑ k ∈ Finset.range (s + 1),
            (((s.choose k : ℂ) * ((⌊w⌋₊ : ℝ) : ℂ) ^ (s - k)) *
              (((w - ⌊w⌋₊ : ℝ) : ℂ) ^ (k + 1))) *
              ∑ m ∈ Finset.range N, (momentCoef k m * ((w - ⌊w⌋₊ : ℝ) : ℂ) ^ m) *
                i2Ay c η4 η3 η0 a b j (⌊w⌋₊ : ℝ) p q m) - v‖ ≤
        ∑ k ∈ Finset.range (s + 1),
          ‖(((s.choose k : ℂ) * ((⌊w⌋₊ : ℝ) : ℂ) ^ (s - k)) *
            (((w - ⌊w⌋₊ : ℝ) : ℂ) ^ (k + 1)))‖ * i2MomMassFrac w p q k N ε :=
    approx_weighted_sum (Finset.range (s + 1))
      (fun k => ∑ m ∈ Finset.range N, (momentCoef k m * ((w - ⌊w⌋₊ : ℝ) : ℂ) ^ m) *
        i2Ay c η4 η3 η0 a b j (⌊w⌋₊ : ℝ) p q m)
      (fun k => ((s.choose k : ℂ) * ((⌊w⌋₊ : ℝ) : ℂ) ^ (s - k)) *
        (((w - ⌊w⌋₊ : ℝ) : ℂ) ^ (k + 1)))
      (fun k => i2MomMassFrac w p q k N ε) (fun k _ => hinnerF (⌊w⌋₊ : ℝ) k)
  have := approx_add _ _ _ _ hpart1 hpart2
  unfold i2AiryMom i2MomMass
  exact this

/-- `i2AiryP`, evaluated. -/
theorem i2AiryP_approx (c η4 η3 η0 a b : ℝ) (j : ℕ) (β w p q : ℝ) (T N : ℕ) (ε : ℝ)
    (hε : 0 ≤ ε)
    (h : ∀ (r : ℝ) (i : ℕ), AiryApprox c η4 (η3 + r * q) (η0 + r * p) (j + i) a b ε) :
    ∃ v : ℂ, ‖i2AiryP c η4 η3 η0 a b j β w p q T N - v‖ ≤ i2AiryMass β w p q T N ε := by
  unfold i2AiryP i2AiryMass
  exact approx_weighted_sum (Finset.range T)
    (fun t => i2AiryMom c η4 η3 η0 a b j w p q (2 * t) N) (fun t => i2CT β t)
    (fun t => i2MomMass w p q (2 * t) N ε)
    (fun t _ => i2AiryMom_approx c η4 η3 η0 a b j w p q (2 * t) N ε hε h)

end ThreeTen
end DirichletDivisor
