module

public import DirichletDivisor.ThreeTen.Oscillatory

set_option linter.style.whitespace false

@[expose] public section

/-!
# Lemma A data from smoothness alone

`row_assembly` / `row_assembly_model` take, on each outer piece, a chain
`h_0 = (1 − χ)φ`, `q_j = h_j / (2πi F')`, `h_{j+1} = −q_j'` with derivative and continuity
hypotheses.  If `h_0` and `F'` are smooth on an open set `U ⊇ [a, b]` and `F' ≠ 0` on `U`,
the chain can simply be *defined* by `deriv`, and every hypothesis holds:

* `lemA h0 F1 j` (the `h_j`) and `qA h0 F1 j` (the `q_j`);
* `lemmaA_data` : the four facts `row_assembly` needs, on `[a, b]`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex

/-- `h_j`: `h_0 = h0`, `h_{j+1} = −(h_j / (2πi F'))'`. -/
noncomputable def lemA (h0 : ℝ → ℂ) (F1 : ℝ → ℝ) : ℕ → ℝ → ℂ
  | 0 => h0
  | j + 1 => fun x => -deriv (fun y => lemA h0 F1 j y / (2 * Real.pi * I * (F1 y : ℂ))) x

/-- `q_j = h_j / (2πi F')`. -/
noncomputable def qA (h0 : ℝ → ℂ) (F1 : ℝ → ℝ) (j : ℕ) : ℝ → ℂ :=
  fun y => lemA h0 F1 j y / (2 * Real.pi * I * (F1 y : ℂ))

theorem lemA_zero (h0 : ℝ → ℂ) (F1 : ℝ → ℝ) : lemA h0 F1 0 = h0 := rfl

theorem lemA_succ (h0 : ℝ → ℂ) (F1 : ℝ → ℝ) (j : ℕ) (x : ℝ) :
    lemA h0 F1 (j + 1) x = -deriv (qA h0 F1 j) x := rfl

theorem two_pi_I_mul_ne {y : ℝ} (hy : y ≠ 0) : 2 * (Real.pi : ℂ) * I * (y : ℂ) ≠ 0 := by
  have hπ : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
  have hy' : (y : ℂ) ≠ 0 := by exact_mod_cast hy
  exact mul_ne_zero (mul_ne_zero (mul_ne_zero two_ne_zero hπ) Complex.I_ne_zero) hy'

/-- Smoothness propagates along the chain. -/
theorem contDiffOn_lemA {U : Set ℝ} (hU : IsOpen U) {F1 : ℝ → ℝ}
    (hF1s : ContDiffOn ℝ ⊤ F1 U) (hF1ne : ∀ x ∈ U, F1 x ≠ 0) {h0 : ℝ → ℂ}
    (hh0 : ContDiffOn ℝ ⊤ h0 U) (j : ℕ) :
    ContDiffOn ℝ ⊤ (lemA h0 F1 j) U ∧ ContDiffOn ℝ ⊤ (qA h0 F1 j) U := by
  have hden : ContDiffOn ℝ ⊤ (fun y : ℝ => 2 * (Real.pi : ℂ) * I * (F1 y : ℂ)) U := by
    have hc : ContDiffOn ℝ ⊤ (fun y : ℝ => (F1 y : ℂ)) U := by
      first
        | exact Complex.ofRealCLM.contDiff.comp_contDiffOn hF1s
        | exact (Complex.ofRealCLM.contDiff.comp_contDiffOn hF1s :)
    exact contDiffOn_const.mul hc
  have hdne : ∀ x ∈ U, 2 * (Real.pi : ℂ) * I * (F1 x : ℂ) ≠ 0 :=
    fun x hx => two_pi_I_mul_ne (hF1ne x hx)
  have hq : ∀ k : ℕ, ContDiffOn ℝ ⊤ (lemA h0 F1 k) U → ContDiffOn ℝ ⊤ (qA h0 F1 k) U :=
    fun k hk => (hk.mul (hden.inv hdne)).congr fun y _ => by
      simp only [qA, Pi.inv_apply, div_eq_mul_inv]
  induction j with
  | zero =>
    exact ⟨hh0, hq 0 hh0⟩
  | succ j ih =>
    have hd : ContDiffOn ℝ ⊤ (deriv (qA h0 F1 j)) U :=
      ih.2.deriv_of_isOpen (m := ⊤) hU le_top
    have hl : ContDiffOn ℝ ⊤ (lemA h0 F1 (j + 1)) U := by
      show ContDiffOn ℝ ⊤ (fun x => -deriv (qA h0 F1 j) x) U
      exact hd.neg
    exact ⟨hl, hq (j + 1) hl⟩

/-- **Lemma A data from smoothness.**  On `[a, b] ⊆ U` the chain satisfies every hypothesis
of `row_assembly`'s outer pieces. -/
theorem lemmaA_data {U : Set ℝ} (hU : IsOpen U) {F1 : ℝ → ℝ}
    (hF1s : ContDiffOn ℝ ⊤ F1 U) (hF1ne : ∀ x ∈ U, F1 x ≠ 0) {h0 : ℝ → ℂ}
    (hh0 : ContDiffOn ℝ ⊤ h0 U) {a b : ℝ} (hsub : Set.Icc a b ⊆ U) :
    (∀ j : ℕ, ∀ x ∈ Set.Icc a b, HasDerivAt (qA h0 F1 j) (deriv (qA h0 F1 j) x) x)
      ∧ (∀ j : ℕ, ContinuousOn (deriv (qA h0 F1 j)) (Set.Icc a b))
      ∧ (∀ j : ℕ, ∀ x ∈ Set.Icc a b,
          lemA h0 F1 j x = qA h0 F1 j x * (2 * Real.pi * I * (F1 x : ℂ)))
      ∧ (∀ j : ℕ, ∀ x ∈ Set.Icc a b, lemA h0 F1 (j + 1) x = -deriv (qA h0 F1 j) x) := by
  have hcd := contDiffOn_lemA hU hF1s hF1ne hh0
  refine ⟨fun j x hx => ?_, fun j => ?_, fun j x hx => ?_, fun j x _ => lemA_succ h0 F1 j x⟩
  · have hdiff := (hcd j).2.differentiableOn (by simp)
    exact (hdiff.differentiableAt (hU.mem_nhds (hsub hx))).hasDerivAt
  · exact (((hcd j).2.deriv_of_isOpen (m := ⊤) hU le_top).continuousOn).mono hsub
  · show lemA h0 F1 j x
      = lemA h0 F1 j x / (2 * Real.pi * I * (F1 x : ℂ)) * (2 * Real.pi * I * (F1 x : ℂ))
    rw [div_mul_cancel₀ _ (two_pi_I_mul_ne (hF1ne x (hsub hx)))]

end ThreeTen
end DirichletDivisor
