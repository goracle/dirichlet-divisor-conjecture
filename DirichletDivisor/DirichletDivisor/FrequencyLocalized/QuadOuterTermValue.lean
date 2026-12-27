module

public import DirichletDivisor.FrequencyLocalized.QuadLbParams
public import DirichletDivisor.FrequencyLocalized.QuadOuterTermHP
public import DirichletDivisor.FrequencyLocalized.AiryBoundedSelExplicit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma 5.5 (θ < 0, large β): explicit value for any accuracy
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- Packaged form of `lb_value_final`. -/
theorem lb_value_final_pkg (c η : ℝ) (j : ℕ) (α s β w K B δ : ℝ)
    (hs : 0 < s) (hβ : 0 < β) (hw : 0 ≤ w) (hK : 0 ≤ K) (hB0 : 0 ≤ B) (hδ : 0 < δ) :
    ∃ p : ℕ × ℝ × ℝ × ℝ × ℝ × ℝ, 0 < p.2.1 ∧ 0 < p.2.2.1 ∧ 0 < p.2.2.2.1 ∧ 0 < p.2.2.2.2.1 ∧
      0 < p.2.2.2.2.2 ∧
      ∀ (vG : ℂ) (ovf1 ovf2 : ℝ → ℝ → ℕ → ℂ),
      (∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c 0 η 0 j y‖ ≤ B) →
      (∀ y ∈ Set.uIcc 0 K, ‖airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) j y‖ ≤ B) →
      ‖(∫ y in lbQ2 α s p.2.1 K..lbQ3 α s β w p.2.1 K, airyPhaseTerm c (s ^ 2 / (4 * β))
        (η + α * s / (2 * β)) (α ^ 2 / (4 * β)) j y) - vG‖ ≤ p.2.2.2.1 →
      (∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' → ∀ m : ℕ, m < p.1 →
        ‖(∫ y in a'..b', airyPhaseTerm c 0 η 0 (j + m) y) - ovf1 a' b' m‖ ≤ p.2.2.2.2.1) →
      (∀ a' b' : ℝ, a' ∈ Set.uIcc 0 K → b' ∈ Set.uIcc 0 K → a' ≤ b' → ∀ m : ℕ, m < p.1 →
        ‖(∫ y in a'..b', airyPhaseTerm c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) (j + m) y) -
          ovf2 a' b' m‖ ≤ p.2.2.2.2.1) →
      ‖(∫ y in (0 : ℝ)..K, lbTerm c η j α s β w y) -
        lbVal p.1 α s β w p.2.1 K vG ovf1 ovf2 (rmfC β p.2.2.2.2.2)‖ ≤ δ := by
  obtain ⟨N, g, w', εG, εo, ρ0, h1, h2, h3, h4, h5, H⟩ :=
    lb_value_final c η j α s β w K B δ hs hβ hw hK hB0 hδ
  exact ⟨(N, g, w', εG, εo, ρ0), h1, h2, h3, h4, h5, H⟩

/-- Parameters chosen for the data. -/
noncomputable def lbPar (c η : ℝ) (j : ℕ) (α s β w K δ : ℝ) : ℕ × ℝ × ℝ × ℝ × ℝ × ℝ :=
  if h : 0 < s ∧ 0 < β ∧ 0 ≤ w ∧ 0 ≤ K ∧ 0 < δ then
    Classical.choose (lb_value_final_pkg c η j α s β w K (K ^ j) δ h.1 h.2.1 h.2.2.1 h.2.2.2.1
      (pow_nonneg h.2.2.2.1 j) h.2.2.2.2)
  else (0, 0, 0, 0, 0, 0)

/-- The explicit value of the Lemma 5.5 outer integral (`θ < 0`, large β). -/
noncomputable def lb55Val (c η : ℝ) (j : ℕ) (α s β w K δ : ℝ) : ℂ :=
  lbVal (lbPar c η j α s β w K δ).1 α s β w (lbPar c η j α s β w K δ).2.1 K
    (airyEvalSel c (s ^ 2 / (4 * β)) (η + α * s / (2 * β)) (α ^ 2 / (4 * β))
      |s ^ 2 / (4 * β)| K (lbQ2 α s (lbPar c η j α s β w K δ).2.1 K)
      (lbQ3 α s β w (lbPar c η j α s β w K δ).2.1 K) (lbPar c η j α s β w K δ).2.2.2.1 j)
    (fun a' b' m => airyEvalSel c 0 η 0 0 K a' b' (lbPar c η j α s β w K δ).2.2.2.2.1 (j + m))
    (fun a' b' m => airyEvalSel c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) 0 K a' b'
      (lbPar c η j α s β w K δ).2.2.2.2.1 (j + m))
    (rmfC β (lbPar c η j α s β w K δ).2.2.2.2.2)

theorem lb55Val_spec (c η : ℝ) (j : ℕ) (α s β w K δ : ℝ)
    (hs : 0 < s) (hβ : 0 < β) (hw : 0 ≤ w) (hK : 0 ≤ K) (hδ : 0 < δ) :
    ‖(∫ y in (0 : ℝ)..K, lbTerm c η j α s β w y) - lb55Val c η j α s β w K δ‖ ≤ δ := by
  have hex := Classical.choose_spec (lb_value_final_pkg c η j α s β w K (K ^ j) δ hs hβ hw hK
    (pow_nonneg hK j) hδ)
  have hp : lbPar c η j α s β w K δ = Classical.choose (lb_value_final_pkg c η j α s β w K (K ^ j) δ
      hs hβ hw hK (pow_nonneg hK j) hδ) := by
    unfold lbPar; rw [dif_pos ⟨hs, hβ, hw, hK, hδ⟩]
  obtain ⟨hg, hw', hεG, hεo, hρ0, H⟩ := hex
  rw [← hp] at hg hw' hεG hεo hρ0 H
  unfold lb55Val
  set p := lbPar c η j α s β w K δ with hpd
  obtain ⟨o01, o12, o23, o34, o4K, -⟩ := lbQ_props α s β w p.2.1 K (lbQ1 α s p.2.1 K)
    (lbQ2 α s p.2.1 K) (lbQ3 α s β w p.2.1 K) (lbQ4 α s β w p.2.1 K) hs hβ hw hg hK rfl rfl rfl rfl
  have q3K : lbQ3 α s β w p.2.1 K ≤ K := o34.trans o4K
  have q2n : 0 ≤ lbQ2 α s p.2.1 K := o01.trans o12
  refine H _ _ _ (airyPhaseTerm_bound_Icc c 0 η 0 K j hK)
    (airyPhaseTerm_bound_Icc c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) K j hK) ?_ ?_ ?_
  · exact airyEvalSel_spec c _ _ _ _ _ _ _ _ _ hεG le_rfl q2n o23 q3K
  · intro a' b' ha' hb' hle m _
    rw [Set.uIcc_of_le hK] at ha' hb'
    exact airyEvalSel_spec c 0 η 0 0 K a' b' _ (j + m) hεo (by simp) ha'.1 hle hb'.2
  · intro a' b' ha' hb' hle m _
    rw [Set.uIcc_of_le hK] at ha' hb'
    exact airyEvalSel_spec c 0 (η + s * w) (0 + (α * w - β * w ^ 2)) 0 K a' b' _ (j + m) hεo
      (by simp) ha'.1 hle hb'.2

/-- **Lemma 5.5, `θ < 0`, large β: explicit value at any accuracy.** -/
theorem lemma55_large_beta_neg_value (η α β θ c K w δ : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hw : 0 ≤ w) (hθ : θ < 0) (hδ : 0 < δ) :
    ‖(∫ y in (0 : ℝ)..K, quadOuterTermLin η α β θ c w j y) - lb55Val c η j α (-θ) β w K δ‖ ≤ δ := by
  rw [quadOuterTermLin_eq_lbTerm]
  exact lb55Val_spec c η j α (-θ) β w K δ (by linarith) hβ hw hK hδ

end ThreeTen
end DirichletDivisor
