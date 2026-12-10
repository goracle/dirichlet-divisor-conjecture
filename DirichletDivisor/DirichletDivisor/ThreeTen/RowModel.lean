module

public import DirichletDivisor.ThreeTen.RowAssemblyModel
public import DirichletDivisor.ThreeTen.LemmaAData

set_option linter.style.whitespace false

@[expose] public section

/-!
# One stationary row, fully assembled from smoothness

For the phase `F = Fphase c ν = −c/x − νx` (saddle `x₀ = √(c/ν)`), `F'(x) = c/x² − ν` is
positive on `(0, x₀)` and negative on `(x₀, ∞)`.  So for any amplitude `φ` smooth on
`(0, ∞)` and any smooth cutoff `χ` equal to `1` on `[p, r] ∋ x₀` and `0` off `(A, B)`:

* the window is evaluated by the model chirp (`row_assembly_model`);
* the outer pieces `[A, p] ⊂ (0, x₀)` and `[r, B] ⊂ (x₀, ∞)` get their Lemma A chains from
  `lemmaA_data` with the single global chain `lemA ((1 − χ)φ) F'`.

`row_model` is the resulting identity: no Hörmander, no hand-built chains — only
smoothness of `φ, χ`, the cutoff geometry and `p < x₀ < r`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory

/-- `F'(x) = c/x² − ν`. -/
noncomputable def Fphase1 (c ν x : ℝ) : ℝ := c / x ^ 2 - ν

theorem hasDerivAt_Fphase (c ν : ℝ) {x : ℝ} (hx : x ≠ 0) :
    HasDerivAt (Fphase c ν) (Fphase1 c ν x) x := by
  have h1 : HasDerivAt (fun y : ℝ => -c / y) (c / x ^ 2) x := by
    have e1 : (fun y : ℝ => -c / y) = fun y : ℝ => -c * y⁻¹ := by
      funext y
      rw [div_eq_mul_inv]
    rw [e1, show c / x ^ 2 = -c * -(x ^ 2)⁻¹ by ring]
    exact (hasDerivAt_inv hx).const_mul (-c)
  have h2 : HasDerivAt (fun y : ℝ => ν * y) ν x := by
    simpa using (hasDerivAt_id x).const_mul ν
  show HasDerivAt (fun y : ℝ => -c / y - ν * y) (c / x ^ 2 - ν) x
  exact h1.sub h2

theorem contDiffOn_Fphase1 (c ν : ℝ) : ContDiffOn ℝ ⊤ (Fphase1 c ν) (Set.Ioi 0) := by
  show ContDiffOn ℝ ⊤ (fun x : ℝ => c / x ^ 2 - ν) (Set.Ioi 0)
  exact (contDiffOn_const.div (contDiffOn_id.pow 2)
    (fun x hx => pow_ne_zero 2 (Set.mem_Ioi.mp hx).ne')).sub contDiffOn_const

/-- `x² < x₀²` for `0 < x < x₀`. -/
theorem sq_lt_sq_of_lt {x y : ℝ} (hx : 0 < x) (hxy : x < y) : x ^ 2 < y ^ 2 := by
  nlinarith

theorem Fphase1_pos {c ν x : ℝ} (hc : 0 < c) (hν : 0 < ν) (hx : 0 < x)
    (hxs : x < Real.sqrt (c / ν)) : 0 < Fphase1 c ν x := by
  have h2 : x ^ 2 < c / ν := by
    have := sq_lt_sq_of_lt hx hxs
    rwa [Real.sq_sqrt (div_pos hc hν).le] at this
  have h3 : x ^ 2 * ν < c := (lt_div_iff₀ hν).mp h2
  have h4 : ν < c / x ^ 2 := (lt_div_iff₀ (pow_pos hx 2)).mpr (by linarith)
  unfold Fphase1
  linarith

theorem Fphase1_neg {c ν x : ℝ} (hc : 0 < c) (hν : 0 < ν)
    (hxs : Real.sqrt (c / ν) < x) : Fphase1 c ν x < 0 := by
  have hs0 : 0 < Real.sqrt (c / ν) := Real.sqrt_pos.mpr (div_pos hc hν)
  have hx : 0 < x := lt_trans hs0 hxs
  have h2 : c / ν < x ^ 2 := by
    have := sq_lt_sq_of_lt hs0 hxs
    rwa [Real.sq_sqrt (div_pos hc hν).le] at this
  have h3 : c < x ^ 2 * ν := (div_lt_iff₀ hν).mp h2
  have h4 : c / x ^ 2 < ν := (div_lt_iff₀ (pow_pos hx 2)).mpr (by linarith)
  unfold Fphase1
  linarith

/-- **One stationary row.**  Window by the model chirp (`K` terms), outer pieces by Lemma A
of order `J`, chains built from smoothness. -/
theorem row_model (c ν : ℝ) (hc : 0 < c) (hν : 0 < ν) (φ χ : ℝ → ℂ) (A p r B : ℝ)
    (hA0 : 0 < A) (hAp : A ≤ p) (hpr : p ≤ r) (hrB : r ≤ B)
    (hpx : p < Real.sqrt (c / ν)) (hxr : Real.sqrt (c / ν) < r)
    (hφs : ContDiffOn ℝ ⊤ φ (Set.Ioi 0)) (hχs : ContDiff ℝ ⊤ χ)
    (hχ1 : ∀ x ∈ Set.Icc p r, χ x = 1) (hχ0 : ∀ x, x ≤ A ∨ B ≤ x → χ x = 0)
    (K J : ℕ) :
    ‖(∫ x in A..B, φ x * eF (Fphase c ν) x)
        - Complex.exp (2 * Real.pi * I * (-2 * Real.sqrt (c * ν) : ℝ))
          * ((∑ k ∈ Finset.range K,
              stepFactor (Real.sqrt (c * ν)) ^ k
                * chainT (fun j => iteratedDeriv j
                    (windowG (fun x => χ x * φ x) (Real.sqrt (c / ν)))) k 0 0)
              * gammaChirp (Real.sqrt (c * ν)))
        - ∑ j ∈ Finset.range J,
            (qA (fun x => (1 - χ x) * φ x) (Fphase1 c ν) j p * eF (Fphase c ν) p
              - qA (fun x => (1 - χ x) * φ x) (Fphase1 c ν) j A * eF (Fphase c ν) A)
        - ∑ j ∈ Finset.range J,
            (qA (fun x => (1 - χ x) * φ x) (Fphase1 c ν) j B * eF (Fphase c ν) B
              - qA (fun x => (1 - χ x) * φ x) (Fphase1 c ν) j r * eF (Fphase c ν) r)‖
      ≤ (1 / (4 * Real.pi * Real.sqrt (c * ν))) ^ K
          * chainMaj (fun j => iteratedDeriv j
              (windowG (fun x => χ x * φ x) (Real.sqrt (c / ν)))) K 0
        + (∫ x in A..p, ‖lemA (fun x => (1 - χ x) * φ x) (Fphase1 c ν) J x‖)
        + ∫ x in r..B, ‖lemA (fun x => (1 - χ x) * φ x) (Fphase1 c ν) J x‖ := by
  set x0 := Real.sqrt (c / ν) with hx0def
  have hx0 : 0 < x0 := Real.sqrt_pos.mpr (div_pos hc hν)
  have hAB : A ≤ B := hAp.trans (hpr.trans hrB)
  have hpos : Set.Icc A B ⊆ Set.Ioi 0 := fun x hx => lt_of_lt_of_le hA0 hx.1
  -- smoothness of `h₀ = (1 − χ)φ` on `(0, ∞)`
  have hh0 : ContDiffOn ℝ ⊤ (fun x => (1 - χ x) * φ x) (Set.Ioi 0) :=
    (contDiffOn_const.sub hχs.contDiffOn).mul hφs
  -- left piece: `U = (0, x₀)`
  have hUL : IsOpen (Set.Ioo (0 : ℝ) x0) := isOpen_Ioo
  have hsubL : Set.Ioo (0 : ℝ) x0 ⊆ Set.Ioi 0 := fun x hx => hx.1
  have hdataL := lemmaA_data hUL ((contDiffOn_Fphase1 c ν).mono hsubL)
    (fun x hx => (Fphase1_pos hc hν hx.1 hx.2).ne') (hh0.mono hsubL)
    (a := A) (b := p) (fun x hx => ⟨lt_of_lt_of_le hA0 hx.1, lt_of_le_of_lt hx.2 hpx⟩)
  -- right piece: `U = (x₀, ∞)`
  have hUR : IsOpen (Set.Ioi x0) := isOpen_Ioi
  have hsubR : Set.Ioi x0 ⊆ Set.Ioi 0 := fun x hx => lt_trans hx0 hx
  have hdataR := lemmaA_data hUR ((contDiffOn_Fphase1 c ν).mono hsubR)
    (fun x hx => (Fphase1_neg hc hν hx).ne) (hh0.mono hsubR)
    (a := r) (b := B) (fun x hx => lt_of_lt_of_le hxr hx.1)
  obtain ⟨hqL, hqdL, hhqL, hnextL⟩ := hdataL
  obtain ⟨hqR, hqdR, hhqR, hnextR⟩ := hdataR
  exact row_assembly_model c ν hc hν (Fphase1 c ν) φ χ A p r B hA0 hAp hpr hrB
    (fun x hx => hasDerivAt_Fphase c ν (hpos hx).ne')
    ((contDiffOn_Fphase1 c ν).continuousOn.mono hpos)
    (hφs.continuousOn.mono hpos) hφs hχs.continuous hχs hχ1 hχ0 K
    (lemA (fun x => (1 - χ x) * φ x) (Fphase1 c ν)) (qA (fun x => (1 - χ x) * φ x) (Fphase1 c ν))
    (fun j => deriv (qA (fun x => (1 - χ x) * φ x) (Fphase1 c ν) j))
    hqL hqdL hhqL hnextL (fun x _ => rfl)
    (lemA (fun x => (1 - χ x) * φ x) (Fphase1 c ν)) (qA (fun x => (1 - χ x) * φ x) (Fphase1 c ν))
    (fun j => deriv (qA (fun x => (1 - χ x) * φ x) (Fphase1 c ν) j))
    hqR hqdR hhqR hnextR (fun x _ => rfl) J

end ThreeTen
end DirichletDivisor
