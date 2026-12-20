module

public import DirichletDivisor.FrequencyLocalized.ThetaEvalNoDirect

@[expose] public section

set_option linter.style.whitespace false

/-!
# Series-term cost of the evaluator without the direct-sum fallback

`thetaEvalCostAux'` mirrors `thetaEvalAux'` branch by branch. Every kernel level is charged
`thetaLevelTerms p Lmax` (valid because `thetaScaleOK` gives `kernelLog τ ≤ Lmax` at every
level when `τ₀ = q/K²`, `Lmax = ⌊log₂ K²⌋ + 1`). The only leaf that is not a kernel level is
`τ = 0`, a pure linear-phase sum `∑_{k<n} e(z k)`; its cost is the parameter `zc n` (a closed
geometric form is expected to need `O(1)` terms, but that evaluator is not formalised here).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Series-term cost of `thetaEvalAux'`, with `zc n` the cost of the `τ = 0` leaf. -/
noncomputable def thetaEvalCostAux' (p Lmax : ℕ) (zc : ℕ → ℕ) : ℕ → ℕ → ℝ → ℝ → ℕ
  | 0, _, _, _ => 0
  | f + 1, n, z, τ =>
    if n = 0 then 0
    else if τ ≤ 0 then zc n
    else thetaLevelTerms p Lmax +
      thetaEvalCostAux' p Lmax zc f (thetaDualLen n τ) (thetaNZ z τ).1 (thetaNZ z τ).2.1

/-- Cost bound: `f` kernel levels plus one `τ = 0` leaf. -/
theorem thetaEvalCostAux'_le (p Lmax : ℕ) (zc : ℕ → ℕ) (hzc : Monotone zc) :
    ∀ (f n : ℕ) (z τ : ℝ), 0 ≤ τ → τ ≤ 1 / 4 →
      thetaEvalCostAux' p Lmax zc f n z τ ≤ f * thetaLevelTerms p Lmax + zc n := by
  intro f
  induction f with
  | zero => intro n z τ _ _; simp [thetaEvalCostAux']
  | succ f ih =>
    intro n z τ h0 h1
    unfold thetaEvalCostAux'
    by_cases hn : n = 0
    · simp [hn]
    by_cases ht : τ ≤ 0
    · simp only [hn, ht, if_true, if_false]
      nlinarith [Nat.zero_le (f * thetaLevelTerms p Lmax),
        Nat.zero_le (thetaLevelTerms p Lmax)]
    simp only [hn, ht, if_false]
    obtain ⟨_, hb2, hb3⟩ := thetaNormalize_bounds (z / (2 * τ)) (-1 / (4 * τ))
    have hih := ih (thetaDualLen n τ) (thetaNZ z τ).1 (thetaNZ z τ).2.1 hb2 hb3
    have hm : 2 * thetaDualLen n τ ≤ n := dual_length_le_half n τ h0 h1
    have hz : zc (thetaDualLen n τ) ≤ zc n := hzc (by omega)
    nlinarith [hih, hz]

/-- Cost of `thetaEval'`: the recursion on normalised arguments with full fuel. -/
noncomputable def thetaEvalCost' (p Lmax : ℕ) (zc : ℕ → ℕ) (n : ℕ) (z τ : ℝ) : ℕ :=
  thetaEvalCostAux' p Lmax zc (Nat.log 2 n + 1) n
    (thetaNormalize z τ).1 (thetaNormalize z τ).2.1

/-- **Term count without the `+ n`**: kernel levels (the `thetaEvalTerms` ledger at scale
`Lmax`) plus the `τ = 0` leaf cost. -/
theorem thetaEvalCost'_le (p Lmax : ℕ) (zc : ℕ → ℕ) (hzc : Monotone zc) (n : ℕ) (z τ : ℝ) :
    thetaEvalCost' p Lmax zc n z τ ≤ thetaEvalTerms p Lmax n + zc n := by
  obtain ⟨_, hb2, hb3⟩ := thetaNormalize_bounds z τ
  have := thetaEvalCostAux'_le p Lmax zc hzc (Nat.log 2 n + 1) n
    (thetaNormalize z τ).1 (thetaNormalize z τ).2.1 hb2 hb3
  have e : thetaEvalTerms p Lmax n = (Nat.log 2 n + 1) * thetaLevelTerms p Lmax := rfl
  rw [e]
  exact this

/-- **Polylogarithmic bound.** If `p` and the kernel scale `Lmax` are `≤ A (log₂ N + 1)` and
`n ≤ N`, the evaluator uses at most `4720 (2A+7)² (log₂ N + 1)³ + zc n` series terms. With
`Lmax = ⌊log₂ K²⌋ + 1` this is the scale certified by `thetaEval'_scaleOK`. -/
theorem thetaEvalCost'_polylog (A p Lmax N : ℕ) (zc : ℕ → ℕ) (hzc : Monotone zc)
    (hp : p ≤ A * (Nat.log 2 N + 1)) (hL : Lmax ≤ A * (Nat.log 2 N + 1))
    (n : ℕ) (hn : n ≤ N) (z τ : ℝ) :
    thetaEvalCost' p Lmax zc n z τ ≤
      4720 * (2 * A + 7) ^ 2 * (Nat.log 2 N + 1) ^ 3 + zc n :=
  (thetaEvalCost'_le p Lmax zc hzc n z τ).trans
    (Nat.add_le_add_right (thetaEvalTerms_polylog A p Lmax n N hp hL hn) _)

end ThreeTen
end DirichletDivisor
