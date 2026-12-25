module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Step

@[expose] public section

set_option linter.style.whitespace false

/-!
# Hiary (4.7): the integrated halving step

For continuous `G` (the quadratic factor, as a function of `x`):
`∫_{-1/4}^{1/4} G x · Q(2m; x, c) =
   2^j ∫_{-1/2}^{1/2} G(y/2) · Q(m; y, 8c) dy − ∫_{1/4}^{3/4} G(y - 1/2) · Q(2m; y, c) dy`.
-/

open Finset MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem cubic_phase1_integral (m j : ℕ) (c : ℝ) (G : ℝ → ℂ) (hG : Continuous G) :
    ∫ x in (-1 / 4 : ℝ)..(1 / 4), G x * cubicQ (2 * m) j c x =
      2 ^ j * (∫ y in (-1 / 2 : ℝ)..(1 / 2), G (y / 2) * cubicQ m j (8 * c) y) -
        ∫ y in (1 / 4 : ℝ)..(3 / 4), G (y - 1 / 2) * cubicQ (2 * m) j c y := by
  have hQ : ∀ n c', Continuous fun x : ℝ => cubicQ n j c' x := fun n c' => cubicQ_continuous n j c'
  have pt : ∀ x : ℝ, G x * cubicQ (2 * m) j c x =
      2 ^ (j + 1) * (G x * cubicQ m j (8 * c) (2 * x)) -
        G x * cubicQ (2 * m) j c (x + 1 / 2) := by
    intro x
    have := cubicQ_even_odd_halving m j c x
    linear_combination (G x) * this
  have c1 : Continuous fun x : ℝ => G x * cubicQ m j (8 * c) (2 * x) :=
    hG.mul ((hQ m (8 * c)).comp (continuous_const.mul continuous_id))
  have c2 : Continuous fun x : ℝ => G x * cubicQ (2 * m) j c (x + 1 / 2) :=
    hG.mul ((hQ _ c).comp (continuous_id.add continuous_const))
  simp_rw [pt]
  have hs := intervalIntegral.integral_sub (a := (-1 / 4 : ℝ)) (b := 1 / 4) (μ := volume)
    (f := fun x : ℝ => 2 ^ (j + 1) * (G x * cubicQ m j (8 * c) (2 * x)))
    (g := fun x : ℝ => G x * cubicQ (2 * m) j c (x + 1 / 2))
    ((continuous_const.mul c1).intervalIntegrable _ _) (c2.intervalIntegrable _ _)
  rw [hs, intervalIntegral.integral_const_mul]
  -- second term: shift
  have s2 : ∫ x in (-1 / 4 : ℝ)..(1 / 4), G x * cubicQ (2 * m) j c (x + 1 / 2) =
      ∫ y in (1 / 4 : ℝ)..(3 / 4), G (y - 1 / 2) * cubicQ (2 * m) j c y := by
    have := intervalIntegral.integral_comp_add_right
      (fun y : ℝ => G (y - 1 / 2) * cubicQ (2 * m) j c y) (a := (-1 / 4 : ℝ)) (b := 1 / 4) (1 / 2)
    simp only [add_sub_cancel_right] at this
    rw [this]
    norm_num
  -- first term: scaling
  have s1 : ∫ x in (-1 / 4 : ℝ)..(1 / 4), G x * cubicQ m j (8 * c) (2 * x) =
      (1 / 2 : ℂ) * ∫ y in (-1 / 2 : ℝ)..(1 / 2), G (y / 2) * cubicQ m j (8 * c) y := by
    have := intervalIntegral.integral_comp_mul_left
      (fun y : ℝ => G (y / 2) * cubicQ m j (8 * c) y) (a := (-1 / 4 : ℝ)) (b := 1 / 4)
      (c := 2) (by norm_num)
    simp only [mul_div_cancel_left₀ _ (two_ne_zero' ℝ)] at this
    rw [this]
    norm_num
  rw [s1, s2, pow_succ]
  ring

end ThreeTen
end DirichletDivisor
