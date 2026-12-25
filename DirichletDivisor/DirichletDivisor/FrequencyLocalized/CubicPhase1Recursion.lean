module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Stop

@[expose] public section

set_option linter.style.whitespace false

/-!
# Hiary (4.7): the S₂ recursion with the S₁, S₃, S₄ pieces

`cubicS G n j c I = ∫_I G x · Q(n, j; x, c)`.  For `G' y = G (y/2)`:
`S₂(G, 2m, c) = 2^j (S₂(G', m, 8c) + S₁(G', m, 8c) + S₃(G', m, 8c)) − S₄(G, 2m, c)`
with `I₁ = [-1/2,-1/4]`, `I₂ = [-1/4,1/4]`, `I₃ = [1/4,1/2]`, `I₄ = [1/4,3/4]`.
-/

open intervalIntegral MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

noncomputable def cubicS (G : ℝ → ℂ) (n j : ℕ) (c : ℝ) (u v : ℝ) : ℂ :=
  ∫ x in u..v, G x * cubicQ n j c x

theorem cubicS_split3 (G : ℝ → ℂ) (hG : Continuous G) (n j : ℕ) (c : ℝ) :
    cubicS G n j c (-1 / 2) (1 / 2) =
      cubicS G n j c (-1 / 2) (-1 / 4) + cubicS G n j c (-1 / 4) (1 / 4) +
        cubicS G n j c (1 / 4) (1 / 2) := by
  have hc : Continuous fun x : ℝ => G x * cubicQ n j c x := hG.mul (cubicQ_continuous n j c)
  unfold cubicS
  rw [integral_add_adjacent_intervals (hc.intervalIntegrable _ _) (hc.intervalIntegrable _ _),
    integral_add_adjacent_intervals (hc.intervalIntegrable _ _) (hc.intervalIntegrable _ _)]

/-- **(4.7).** -/
theorem cubic_phase1_recursion (m j : ℕ) (c : ℝ) (G : ℝ → ℂ) (hG : Continuous G) :
    cubicS G (2 * m) j c (-1 / 4) (1 / 4) =
      2 ^ j * (cubicS (fun y => G (y / 2)) m j (8 * c) (-1 / 4) (1 / 4) +
        cubicS (fun y => G (y / 2)) m j (8 * c) (-1 / 2) (-1 / 4) +
        cubicS (fun y => G (y / 2)) m j (8 * c) (1 / 4) (1 / 2)) -
      cubicS (fun y => G (y - 1 / 2)) (2 * m) j c (1 / 4) (3 / 4) := by
  have h := cubic_phase1_integral m j c G hG
  have hs := cubicS_split3 (fun y => G (y / 2)) (hG.comp (continuous_id.div_const 2)) m j (8 * c)
  have e : cubicS (fun y => G (y / 2)) m j (8 * c) (-1 / 2) (1 / 2) =
      ∫ y in (-1 / 2 : ℝ)..(1 / 2), G (y / 2) * cubicQ m j (8 * c) y := rfl
  unfold cubicS at *
  beta_reduce at hs ⊢
  rw [hs] at h
  linear_combination h

end ThreeTen
end DirichletDivisor
