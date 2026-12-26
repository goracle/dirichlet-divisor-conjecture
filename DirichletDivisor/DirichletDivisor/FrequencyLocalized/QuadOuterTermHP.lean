module

public import DirichletDivisor.FrequencyLocalized.QuadLargeBetaFinal
public import DirichletDivisor.FrequencyLocalized.QuadOuterTermNeg
public import DirichletDivisor.FrequencyLocalized.QuadAiryDoubleRoot

@[expose] public section

set_option linter.style.whitespace false

/-!
# High-precision Lemma 5.5 (`β > 0`, `θ < 0`, every `α`): no `h4`, no `hcond`

`lemma55_large_beta_neg_hp`: the outer `y`-integral over `[0,K]` is within any `δ > 0` of an
evaluator value, uniformly in `β`, `α` and the window `w ≥ 0`.  This replaces
`lemma55_large_beta_neg_all`, whose first-order far bounds carried a precision floor.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quadOuterTermLin_eq_lbTerm (η α β θ c w : ℝ) (j : ℕ) :
    quadOuterTermLin η α β θ c w j = lbTerm c η j α (-θ) β w := by
  funext y
  unfold quadOuterTermLin lbTerm airyPhaseTerm
  have e1 : 2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + (η : ℂ) * (y : ℂ)) =
      2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3 + ((0 : ℝ) : ℂ) * (y : ℂ) ^ 2 +
        (η : ℂ) * (y : ℂ) + ((0 : ℝ) : ℂ)) := by push_cast; ring
  have e2 : α - θ * y = α + (-θ) * y := by ring
  rw [e1, e2]

theorem airyPhaseTerm_bound_Icc (c η4 η3 η0 K : ℝ) (j : ℕ) (hK : 0 ≤ K) :
    ∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ K ^ j := by
  intro y hy
  rw [airyPhaseTerm_norm]
  rw [Set.uIcc_of_le hK] at hy
  refine pow_le_pow_left₀ (abs_nonneg _) ?_ j
  rw [abs_of_nonneg hy.1]; exact hy.2

/-- **Lemma 5.5, `θ < 0`, every `α`, every `β > 0`, any precision `δ > 0`.** -/
theorem lemma55_large_beta_neg_hp (η α β θ c K w δ : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hw : 0 ≤ w) (hθ : θ < 0) (hδ : 0 < δ) :
    ∃ v : ℂ, ‖(∫ y in (0 : ℝ)..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤ δ := by
  obtain ⟨N, εG, εo, hεG, hεo, H⟩ := lb_large_beta_exists2 c η j α (-θ) β w K (K ^ j) δ
    (by linarith) hβ hw hK (pow_nonneg hK j) hδ
  obtain ⟨V, hV⟩ := H (airyPhaseTerm_bound_Icc c 0 η 0 K j hK)
    (airyPhaseTerm_bound_Icc c 0 (η + (-θ) * w) (0 + (α * w - β * w ^ 2)) K j hK)
    (fun a' b' ha' hb' hle => by
      rw [Set.uIcc_of_le hK] at ha'
      exact airyContract_of_bounded c _ _ _ εG j hεG a' b' ha'.1 hle)
    (fun a' b' ha' hb' hle m _ => by
      rw [Set.uIcc_of_le hK] at ha'
      exact airyContract_of_bounded c _ _ _ εo (j + m) hεo a' b' ha'.1 hle)
    (fun a' b' ha' hb' hle m _ => by
      rw [Set.uIcc_of_le hK] at ha'
      exact airyContract_of_bounded c _ _ _ εo (j + m) hεo a' b' ha'.1 hle)
  refine ⟨V, ?_⟩
  rw [quadOuterTermLin_eq_lbTerm]
  exact hV

end ThreeTen
end DirichletDivisor
