module

public import DirichletDivisor.ThreeTen.RowModel

set_option linter.style.whitespace false

@[expose] public section

/-!
# Rows with no saddle in the integration range

If the saddle `x₀ = √(c/ν)` of `Fphase c ν` lies to the right of `[a, b]` (so `F' > 0` there)
or to the left (`F' < 0`), the whole row is a Lemma A integral: `J` integrations by parts give
exact endpoint terms plus the remainder `∫ h_J e(F)`, with the chain `lemA φ F'` built from
smoothness (`lemmaA_data`).  Together with `row_model` (saddle strictly inside) this covers
every row except those whose saddle is near an endpoint (the boundary band).
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory

/-- **Saddle to the right** (`b < x₀`). -/
theorem row_nosaddle_left (c ν : ℝ) (hc : 0 < c) (hν : 0 < ν) (φ : ℝ → ℂ) (a b : ℝ)
    (ha : 0 < a) (hab : a ≤ b) (hbx : b < Real.sqrt (c / ν))
    (hφs : ContDiffOn ℝ ⊤ φ (Set.Ioi 0)) (J : ℕ) :
    ∫ x in a..b, φ x * eF (Fphase c ν) x
      = ∑ j ∈ Finset.range J,
          (qA φ (Fphase1 c ν) j b * eF (Fphase c ν) b
            - qA φ (Fphase1 c ν) j a * eF (Fphase c ν) a)
        + ∫ x in a..b, lemA φ (Fphase1 c ν) J x * eF (Fphase c ν) x := by
  have hpos : Set.Icc a b ⊆ Set.Ioi 0 := fun x hx => lt_of_lt_of_le ha hx.1
  have hsub : Set.Ioo (0 : ℝ) (Real.sqrt (c / ν)) ⊆ Set.Ioi 0 := fun x hx => hx.1
  obtain ⟨hq, hqd, hhq, hnext⟩ := lemmaA_data isOpen_Ioo
    ((contDiffOn_Fphase1 c ν).mono hsub) (fun x hx => (Fphase1_pos hc hν hx.1 hx.2).ne')
    (hφs.mono hsub) (a := a) (b := b)
    (fun x hx => ⟨lt_of_lt_of_le ha hx.1, lt_of_le_of_lt hx.2 hbx⟩)
  exact osc_ibp_iter (Fphase c ν) (Fphase1 c ν) (lemA φ (Fphase1 c ν)) (qA φ (Fphase1 c ν))
    (fun j => deriv (qA φ (Fphase1 c ν) j)) a b hab
    (fun x hx => hasDerivAt_Fphase c ν (hpos hx).ne')
    ((contDiffOn_Fphase1 c ν).continuousOn.mono hpos) hq hqd hhq hnext J

/-- **Saddle to the left** (`x₀ < a`). -/
theorem row_nosaddle_right (c ν : ℝ) (hc : 0 < c) (hν : 0 < ν) (φ : ℝ → ℂ) (a b : ℝ)
    (hab : a ≤ b) (hxa : Real.sqrt (c / ν) < a)
    (hφs : ContDiffOn ℝ ⊤ φ (Set.Ioi 0)) (J : ℕ) :
    ∫ x in a..b, φ x * eF (Fphase c ν) x
      = ∑ j ∈ Finset.range J,
          (qA φ (Fphase1 c ν) j b * eF (Fphase c ν) b
            - qA φ (Fphase1 c ν) j a * eF (Fphase c ν) a)
        + ∫ x in a..b, lemA φ (Fphase1 c ν) J x * eF (Fphase c ν) x := by
  have hx0 : 0 < Real.sqrt (c / ν) := Real.sqrt_pos.mpr (div_pos hc hν)
  have hpos : Set.Icc a b ⊆ Set.Ioi 0 := fun x hx => lt_of_lt_of_le (hx0.trans hxa) hx.1
  have hsub : Set.Ioi (Real.sqrt (c / ν)) ⊆ Set.Ioi 0 := fun x hx => lt_trans hx0 hx
  obtain ⟨hq, hqd, hhq, hnext⟩ := lemmaA_data isOpen_Ioi
    ((contDiffOn_Fphase1 c ν).mono hsub) (fun x hx => (Fphase1_neg hc hν hx).ne)
    (hφs.mono hsub) (a := a) (b := b) (fun x hx => lt_of_lt_of_le hxa hx.1)
  exact osc_ibp_iter (Fphase c ν) (Fphase1 c ν) (lemA φ (Fphase1 c ν)) (qA φ (Fphase1 c ν))
    (fun j => deriv (qA φ (Fphase1 c ν) j)) a b hab
    (fun x hx => hasDerivAt_Fphase c ν (hpos hx).ne')
    ((contDiffOn_Fphase1 c ν).continuousOn.mono hpos) hq hqd hhq hnext J

end ThreeTen
end DirichletDivisor
