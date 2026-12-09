module

public import DirichletDivisor.ThreeTen.RowAssembly
public import DirichletDivisor.ThreeTen.WindowNormalForm

set_option linter.style.whitespace false

@[expose] public section

/-!
# Row assembly with the model window (no Hörmander)

`row_assembly` (`RowAssembly.lean`) takes a window value `Wmain` with error `εW` as a
hypothesis.  `window_normal_form` (`WindowNormalForm.lean`) supplies exactly that for the
phase `Fphase c ν`, provided the windowed amplitude `χφ` is smooth and supported in
`[A, B] ⊂ (0, ∞)`.  This file joins the two:

* `contDiff_cutoff_mul` : `χφ` is globally smooth when `χ` is smooth, vanishes on
  `(−∞, A]` (`A > 0`), and `φ` is smooth on `(0, ∞)` (so `φ` may be singular at `0`, as the
  row amplitudes `t · sinc(2πnh/t)^r` are);
* `row_assembly_model` : the full row identity with the window replaced by the explicit
  `K`-term model-chirp main term and its `(4πλ)^{-K}` majorant.  The only remaining inputs
  are the Lemma A data on the two outer pieces, exactly as in `row_assembly`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory Filter Topology

/-- A cutoff vanishing to the left of `A > 0` makes an amplitude smooth on `(0, ∞)` globally
smooth. -/
theorem contDiff_cutoff_mul {χ φ : ℝ → ℂ} {A : ℝ} (hA : 0 < A) (hχ : ContDiff ℝ ⊤ χ)
    (hφ : ContDiffOn ℝ ⊤ φ (Set.Ioi 0)) (hχ0 : ∀ x, x ≤ A → χ x = 0) :
    ContDiff ℝ ⊤ (fun x => χ x * φ x) := by
  rw [contDiff_iff_contDiffAt]
  intro x
  rcases le_or_gt x 0 with hx | hx
  · have hev : (fun y => χ y * φ y) =ᶠ[𝓝 x] fun _ => (0 : ℂ) := by
      filter_upwards [Iio_mem_nhds (show x < A by linarith)] with y hy
      rw [hχ0 y (le_of_lt hy), zero_mul]
    exact contDiffAt_const.congr_of_eventuallyEq hev
  · exact hχ.contDiffAt.mul (hφ.contDiffAt (Ioi_mem_nhds hx))

/-- **Row assembly with the model window.**  Same Lemma A data as `row_assembly`; the window
is evaluated by `window_normal_form` with `K` model-chirp terms. -/
theorem row_assembly_model (c ν : ℝ) (hc : 0 < c) (hν : 0 < ν) (F1 : ℝ → ℝ)
    (φ χ : ℝ → ℂ) (A p r B : ℝ) (hA0 : 0 < A)
    (hAp : A ≤ p) (hpr : p ≤ r) (hrB : r ≤ B)
    (hF : ∀ x ∈ Set.Icc A B, HasDerivAt (Fphase c ν) (F1 x) x)
    (hF1 : ContinuousOn F1 (Set.Icc A B))
    (hφ : ContinuousOn φ (Set.Icc A B)) (hφs : ContDiffOn ℝ ⊤ φ (Set.Ioi 0))
    (hχ : Continuous χ) (hχs : ContDiff ℝ ⊤ χ)
    (hχ1 : ∀ x ∈ Set.Icc p r, χ x = 1) (hχ0 : ∀ x, x ≤ A ∨ B ≤ x → χ x = 0)
    (K : ℕ)
    (hL qL qdL : ℕ → ℝ → ℂ)
    (hqL : ∀ j : ℕ, ∀ x ∈ Set.Icc A p, HasDerivAt (qL j) (qdL j x) x)
    (hqdL : ∀ j : ℕ, ContinuousOn (qdL j) (Set.Icc A p))
    (hhqL : ∀ j : ℕ, ∀ x ∈ Set.Icc A p, hL j x = qL j x * (2 * Real.pi * I * (F1 x : ℂ)))
    (hnextL : ∀ j : ℕ, ∀ x ∈ Set.Icc A p, hL (j + 1) x = -qdL j x)
    (hL0 : ∀ x ∈ Set.Icc A p, hL 0 x = (1 - χ x) * φ x)
    (hR qR qdR : ℕ → ℝ → ℂ)
    (hqR : ∀ j : ℕ, ∀ x ∈ Set.Icc r B, HasDerivAt (qR j) (qdR j x) x)
    (hqdR : ∀ j : ℕ, ContinuousOn (qdR j) (Set.Icc r B))
    (hhqR : ∀ j : ℕ, ∀ x ∈ Set.Icc r B, hR j x = qR j x * (2 * Real.pi * I * (F1 x : ℂ)))
    (hnextR : ∀ j : ℕ, ∀ x ∈ Set.Icc r B, hR (j + 1) x = -qdR j x)
    (hR0 : ∀ x ∈ Set.Icc r B, hR 0 x = (1 - χ x) * φ x)
    (J : ℕ) :
    ‖(∫ x in A..B, φ x * eF (Fphase c ν) x)
        - Complex.exp (2 * Real.pi * I * (-2 * Real.sqrt (c * ν) : ℝ))
          * ((∑ k ∈ Finset.range K,
              stepFactor (Real.sqrt (c * ν)) ^ k
                * chainT (fun j => iteratedDeriv j
                    (windowG (fun x => χ x * φ x) (Real.sqrt (c / ν)))) k 0 0)
              * gammaChirp (Real.sqrt (c * ν)))
        - ∑ j ∈ Finset.range J,
            (qL j p * eF (Fphase c ν) p - qL j A * eF (Fphase c ν) A)
        - ∑ j ∈ Finset.range J,
            (qR j B * eF (Fphase c ν) B - qR j r * eF (Fphase c ν) r)‖
      ≤ (1 / (4 * Real.pi * Real.sqrt (c * ν))) ^ K
          * chainMaj (fun j => iteratedDeriv j
              (windowG (fun x => χ x * φ x) (Real.sqrt (c / ν)))) K 0
        + (∫ x in A..p, ‖hL J x‖) + ∫ x in r..B, ‖hR J x‖ := by
  have hw : ContDiff ℝ ⊤ (fun x => χ x * φ x) :=
    contDiff_cutoff_mul hA0 hχs hφs (fun x hx => hχ0 x (Or.inl hx))
  have hwzero : ∀ x, x ∉ Set.Icc A B → χ x * φ x = 0 := by
    intro x hx
    have hor : x ≤ A ∨ B ≤ x := by
      rcases le_or_gt x A with h | h
      · exact Or.inl h
      · right
        by_contra hlt
        push Not at hlt
        exact hx ⟨h.le, hlt.le⟩
    rw [hχ0 x hor, zero_mul]
  have hW := window_normal_form c ν A B hc hν hA0 (fun x => χ x * φ x) hw hwzero K
  exact row_assembly (Fphase c ν) F1 φ χ A p r B hAp hpr hrB hF hF1 hφ hχ hχ1 hχ0 _ _ hW
    hL qL qdL hqL hqdL hhqL hnextL hL0 hR qR qdR hqR hqdR hhqR hnextR hR0 J

end ThreeTen
end DirichletDivisor
