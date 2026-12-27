module

public import DirichletDivisor.FrequencyLocalized.QuadWindowValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Lemma 5.5 cut in closed form
`quadCut β θ K = √(K √β |θ| / 4)` meets the budget of `quadOuter_budget_final`.
-/

namespace DirichletDivisor
namespace ThreeTen

noncomputable def quadCut (β θ K : ℝ) : ℝ := Real.sqrt (K * Real.sqrt β * |θ| / 4)

theorem quadCut_budget (β θ K ε : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hε : 0 < ε) (hθ : θ ≠ 0) (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|)) :
    0 < quadCut β θ K ∧ β ≤ quadCut β θ K ^ 2 ∧
      2 * K ^ j * K / quadCut β θ K + 8 * K ^ j * quadCut β θ K / (Real.sqrt β * |θ|) ≤ ε / K ^ 2 := by
  obtain ⟨g, hg, hgβ, hg2, hsum⟩ := quadOuter_budget_balanced β θ K j hβ hK hθ h4
  have hgq : quadCut β θ K = g := by
    unfold quadCut; rw [← hg2, Real.sqrt_sq hg.le]
  rw [hgq]
  refine ⟨hg, hgβ, ?_⟩
  rw [hsum]
  have hmain : 4 * K ^ (j + 3) ≤ ε * g := by
    by_contra h
    push Not at h
    have hnn : 0 ≤ ε * g := by positivity
    have h1 := mul_self_lt_mul_self hnn h
    have e1 : (ε * g) * (ε * g) = ε ^ 2 * (K * Real.sqrt β * |θ| / 4) := by
      rw [← hg2]
      ring
    have e2 : (4 * K ^ (j + 3)) * (4 * K ^ (j + 3)) = 16 * K ^ (2 * j + 6) := by ring
    rw [e1, e2] at h1
    nlinarith
  rw [div_le_div_iff₀ hg (by positivity)]
  have e3 : 4 * K ^ j * K * K ^ 2 = 4 * K ^ (j + 3) := by ring
  rw [e3]
  linarith

end ThreeTen
end DirichletDivisor
