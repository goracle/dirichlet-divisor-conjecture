module

public import DirichletDivisor.FrequencyLocalized.QuadWindowExact

@[expose] public section

set_option linter.style.whitespace false

/-!
# Splitting the `x`-integral into equal pieces and recentring

`∫_0^{Nh} F(x) e(αx-βx²) dx = ∑_{i<N} E_i ∫_0^h F(ih+x) quadPhase(α-2β ih, β)(x) dx`, with
`E_i = e(α ih - β (ih)²)`.  Each piece has a fresh left endpoint `a_i = a + α₀ i h`, so the per-piece
Chebyshev approximation (centre `a_i`, width `h`) applies.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem weighted_piece_recentre (F : ℝ → ℂ) (α β s t : ℝ) :
    (∫ x in s..(s + t), F x * quadPhase α β (x : ℂ)) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * s - β * s ^ 2 : ℝ) : ℂ)) *
        ∫ x in (0 : ℝ)..t, F (s + x) * quadPhase (α - 2 * β * s) β (x : ℂ) := by
  have h := intervalIntegral.integral_comp_add_left
    (fun x : ℝ => F x * quadPhase α β (x : ℂ)) (a := (0 : ℝ)) (b := t) s
  simp only [add_zero] at h
  rw [← h, ← intervalIntegral.integral_const_mul]
  refine intervalIntegral.integral_congr (fun x _ => ?_)
  show F (s + x) * quadPhase α β ((s + x : ℝ) : ℂ) = _
  rw [quadPhase_shift]
  ring

theorem weighted_split_pieces (F : ℝ → ℂ) (hF : Continuous F) (α β h : ℝ) (N : ℕ) :
    (∫ x in (0 : ℝ)..(N * h), F x * quadPhase α β (x : ℂ)) =
      ∑ i ∈ Finset.range N,
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((α * (i * h) - β * (i * h) ^ 2 : ℝ) : ℂ)) *
          ∫ x in (0 : ℝ)..h, F (i * h + x) * quadPhase (α - 2 * β * (i * h)) β (x : ℂ) := by
  have hc : Continuous fun x : ℝ => F x * quadPhase α β (x : ℂ) :=
    hF.mul ((quadPhase_differentiable α β).continuous.comp Complex.continuous_ofReal)
  have hs := intervalIntegral.sum_integral_adjacent_intervals (a := fun i : ℕ => (i : ℝ) * h)
    (μ := MeasureTheory.volume) (f := fun x : ℝ => F x * quadPhase α β (x : ℂ)) (n := N)
    (fun k _ => hc.intervalIntegrable _ _)
  simp only [Nat.cast_zero, zero_mul] at hs
  rw [← hs]
  refine Finset.sum_congr rfl fun i _ => ?_
  have e : ((i + 1 : ℕ) : ℝ) * h = (i : ℝ) * h + h := by push_cast; ring
  rw [e]
  exact weighted_piece_recentre F α β _ _

end ThreeTen
end DirichletDivisor
