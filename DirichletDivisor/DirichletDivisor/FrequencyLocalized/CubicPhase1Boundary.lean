module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1Ranges
public import DirichletDivisor.FrequencyLocalized.CubicLemma53

@[expose] public section

set_option linter.style.whitespace false

/-!
# Hiary §4.1, boundary case `N_m < Λ`

The leftover integrals are `∫ e(n x) F(K; a₀ + α x, b₀) dx` with `0 ≤ n ≤ N_m`.  The substitution
`y = α x` (here `α > 0`, slope sign absorbed in `a`) turns them into exactly the integrals
`∫ F(y) e((n/α) y) dy` handled by Lemma 5.3 (`lemma53_near_accuracy` with `l = 0`).
-/

open intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem boundary_change_of_variables (s : ℕ) (a b α t u v : ℝ) (hα : 0 < α) :
    ∫ x in u..v, quadSumF s a b (α * x) * unitPhase (t * x) =
      (1 / α : ℂ) * ∫ y in (α * u)..(α * v), quadSumF s a b y * unitPhase ((t / α) * y) := by
  have := intervalIntegral.integral_comp_mul_left
    (fun y : ℝ => quadSumF s a b y * unitPhase ((t / α) * y)) (a := u) (b := v) (c := α) hα.ne'
  have e : ∀ x : ℝ, (t / α) * (α * x) = t * x := fun x => by field_simp
  simp only [e] at this
  rw [this, Complex.real_smul]
  push_cast
  ring

/-- Boundary case, assembled with Lemma 5.3 (near regime, `l = 0`): the integral against
`e(t x)` of `F(s+1; a, b)(α x)` is a finite explicit evaluator sum to accuracy `η/α⁻¹`. -/
theorem boundary_near_accuracy (s : ℕ) (hs1 : 1 ≤ s) (a b α t u v R : ℝ) (hα : 0 < α)
    (huv : u ≤ v) (hR : ∀ y ∈ Set.Icc (α * u) (α * v), |y| ≤ R) (η : ℝ) (hη : 0 < η) :
    ∃ N K D e : ℕ, 0 < N ∧ 0 < K ∧ s ≤ K ∧
      ‖(∫ x in u..v, quadSumF (s + 1) a b (α * x) * unitPhase (t * x)) -
        (1 / α : ℂ) * ∑ i ∈ Finset.range N, nearEval K s D e 0 1 a b (t / α)
          (α * u + ((i : ℝ) + 1 / 2) * ((α * v - α * u) / N))
          (α * u + (i : ℝ) * ((α * v - α * u) / N)) (α * u + ((i : ℝ) + 1) * ((α * v - α * u) / N))
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
          ⌊(a + 2 * b - (α * u + ((i : ℝ) + 1) * ((α * v - α * u) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
          ⌊(a + 2 * b - (α * u + (i : ℝ) * ((α * v - α * u) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖
        ≤ η := by
  obtain ⟨N, K, D, e, hN, hK, hsK, hb⟩ := lemma53_near_accuracy s 0 hs1 a b (t / α) (α * u) (α * v) R
    (by nlinarith) hR (η * α) (by positivity)
  refine ⟨N, K, D, e, hN, hK, hsK, ?_⟩
  rw [boundary_change_of_variables (s + 1) a b α t u v hα, ← mul_sub, norm_mul]
  simp only [pow_zero, one_mul] at hb
  have hn : ‖(1 / α : ℂ)‖ = 1 / α := by
    rw [norm_div, norm_one, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hα]
  rw [hn]
  calc 1 / α * _ ≤ 1 / α * (η * α) := by gcongr
    _ = η := by field_simp

end ThreeTen
end DirichletDivisor
