module

public import DirichletDivisor.ThreeTen.Oscillatory

set_option linter.style.whitespace false

@[expose] public section

/-!
# Assembling one B-process integral `J = ∫_A^B φ e(F)` (`3-10_stationary_phase_plan.md` §2)

Choose a cutoff `χ` that equals `1` on the saddle window `[p, r]` and vanishes off
`(A, B)`.  Then, exactly,

  `J = ∫_ℝ χ φ e(F)  +  ∫_A^p (1-χ) φ e(F)  +  ∫_r^B (1-χ) φ e(F)`        (`row_split`).

The first piece is the **window integral**.  It is evaluated by Hörmander
(the model chirp, `RowAssemblyModel.lean`, interior saddles) or by certified quadrature
(`Quadrature.lean`, boundary band).  Here it enters only through a value `Wmain` and an
error `εW`.  The two outer pieces have no stationary point, and Lemma A
(`osc_ibp_iter`) turns each into explicit boundary terms plus a remainder.

* `row_assembly` :
  `‖J − Wmain − Σ_{j<J}[q^L_j e(F)]_A^p − Σ_{j<J}[q^R_j e(F)]_r^B‖
     ≤ εW + ∫_A^p ‖h^L_J‖ + ∫_r^B ‖h^R_J‖`.

When `χ` is flat at `p` and `r` (all derivatives of `1 − χ` vanish there), the inner
boundary terms `q_j(p), q_j(r)` are `0`.  Only the true endpoints `A, B` contribute, which
is the `a = 1` / `a = Y` structure of the notes.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex intervalIntegral MeasureTheory

/-- Interval integrability on a sub-interval, from continuity on `[A, B]`. -/
theorem ii_of_continuousOn {g : ℝ → ℂ} {A B : ℝ} (hg : ContinuousOn g (Set.Icc A B))
    (c d : ℝ) (hcd : c ≤ d) (hAc : A ≤ c) (hdB : d ≤ B) :
    IntervalIntegrable g volume c d := by
  apply ContinuousOn.intervalIntegrable
  rw [Set.uIcc_of_le hcd]
  exact hg.mono (Set.Icc_subset_Icc hAc hdB)

/-- **Exact three-piece split** of a row integral. -/
theorem row_split (F : ℝ → ℝ) (φ χ : ℝ → ℂ) (A p r B : ℝ)
    (hAp : A ≤ p) (hpr : p ≤ r) (hrB : r ≤ B)
    (hF : ContinuousOn F (Set.Icc A B)) (hφ : ContinuousOn φ (Set.Icc A B))
    (hχ : Continuous χ)
    (hχ1 : ∀ x ∈ Set.Icc p r, χ x = 1) (hχ0 : ∀ x, x ≤ A ∨ B ≤ x → χ x = 0) :
    ∫ x in A..B, φ x * eF F x
      = (∫ x, χ x * φ x * eF F x)
        + (∫ x in A..p, (1 - χ x) * φ x * eF F x)
        + (∫ x in r..B, (1 - χ x) * φ x * eF F x) := by
  have hAB : A ≤ B := hAp.trans (hpr.trans hrB)
  have he : ContinuousOn (eF F) (Set.Icc A B) := continuousOn_eF F _ hF
  have hW : ContinuousOn (fun x => χ x * φ x * eF F x) (Set.Icc A B) :=
    (hχ.continuousOn.mul hφ).mul he
  have hR : ContinuousOn (fun x => (1 - χ x) * φ x * eF F x) (Set.Icc A B) :=
    ((continuousOn_const.sub hχ.continuousOn).mul hφ).mul he
  -- linearity
  have hsplit : ∫ x in A..B, φ x * eF F x
      = (∫ x in A..B, χ x * φ x * eF F x) + ∫ x in A..B, (1 - χ x) * φ x * eF F x := by
    rw [← intervalIntegral.integral_add (ii_of_continuousOn hW A B hAB le_rfl le_rfl)
      (ii_of_continuousOn hR A B hAB le_rfl le_rfl)]
    congr 1
    funext x
    ring
  -- the window integral over `ℝ`
  have hfull : ∫ x in A..B, χ x * φ x * eF F x = ∫ x, χ x * φ x * eF F x := by
    rw [intervalIntegral.integral_of_le hAB]
    apply setIntegral_eq_integral_of_forall_compl_eq_zero
    intro x hx
    have hout : x ≤ A ∨ B ≤ x := by
      rw [Set.mem_Ioc, not_and_or, not_lt, not_le] at hx
      rcases hx with h | h
      · exact Or.inl h
      · exact Or.inr h.le
    rw [hχ0 x hout]
    ring
  -- the remainder over `[A, B]` lives on `[A, p] ∪ [r, B]`
  have e1 := integral_add_adjacent_intervals (ii_of_continuousOn hR A p hAp le_rfl (hpr.trans hrB))
    (ii_of_continuousOn hR p B (hpr.trans hrB) hAp le_rfl)
  have e2 := integral_add_adjacent_intervals (ii_of_continuousOn hR p r hpr hAp hrB)
    (ii_of_continuousOn hR r B hrB (hAp.trans hpr) le_rfl)
  have e3 : ∫ x in p..r, (1 - χ x) * φ x * eF F x = ∫ _x in p..r, (0 : ℂ) := by
    apply intervalIntegral.integral_congr
    intro x hx
    rw [Set.uIcc_of_le hpr] at hx
    show (1 - χ x) * φ x * eF F x = 0
    rw [hχ1 x hx]
    ring
  rw [intervalIntegral.integral_zero] at e3
  have hrest : ∫ x in A..B, (1 - χ x) * φ x * eF F x
      = (∫ x in A..p, (1 - χ x) * φ x * eF F x) + ∫ x in r..B, (1 - χ x) * φ x * eF F x := by
    rw [← e1, ← e2, e3, zero_add]
  rw [hsplit, hfull, hrest, add_assoc]

/-- `‖∫ h e(F)‖ ≤ ∫ ‖h‖`. -/
theorem norm_integral_eF_le (F : ℝ → ℝ) (h : ℝ → ℂ) (a b : ℝ) (hab : a ≤ b) :
    ‖∫ x in a..b, h x * eF F x‖ ≤ ∫ x in a..b, ‖h x‖ := by
  calc ‖∫ x in a..b, h x * eF F x‖ ≤ ∫ x in a..b, ‖h x * eF F x‖ :=
        intervalIntegral.norm_integral_le_integral_norm hab
    _ = ∫ x in a..b, ‖h x‖ := by
        congr 1
        funext x
        rw [norm_mul, norm_eF, mul_one]

/-- **Row assembly.**  Window value `Wmain` with error `εW`; Lemma A of order `J` on the two
outer pieces (data `hL, qL, qdL` on `[A, p]` and `hR, qR, qdR` on `[r, B]`, with
`h•₀ = (1 − χ) φ`). -/
theorem row_assembly (F F1 : ℝ → ℝ) (φ χ : ℝ → ℂ) (A p r B : ℝ)
    (hAp : A ≤ p) (hpr : p ≤ r) (hrB : r ≤ B)
    (hF : ∀ x ∈ Set.Icc A B, HasDerivAt F (F1 x) x) (hF1 : ContinuousOn F1 (Set.Icc A B))
    (hφ : ContinuousOn φ (Set.Icc A B)) (hχ : Continuous χ)
    (hχ1 : ∀ x ∈ Set.Icc p r, χ x = 1) (hχ0 : ∀ x, x ≤ A ∨ B ≤ x → χ x = 0)
    (Wmain : ℂ) (εW : ℝ) (hW : ‖(∫ x, χ x * φ x * eF F x) - Wmain‖ ≤ εW)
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
    ‖(∫ x in A..B, φ x * eF F x) - Wmain
        - ∑ j ∈ Finset.range J, (qL j p * eF F p - qL j A * eF F A)
        - ∑ j ∈ Finset.range J, (qR j B * eF F B - qR j r * eF F r)‖
      ≤ εW + (∫ x in A..p, ‖hL J x‖) + ∫ x in r..B, ‖hR J x‖ := by
  have hAB : A ≤ B := hAp.trans (hpr.trans hrB)
  have hFc : ContinuousOn F (Set.Icc A B) :=
    fun x hx => (hF x hx).continuousAt.continuousWithinAt
  have subL : Set.Icc A p ⊆ Set.Icc A B := Set.Icc_subset_Icc le_rfl (hpr.trans hrB)
  have subR : Set.Icc r B ⊆ Set.Icc A B := Set.Icc_subset_Icc (hAp.trans hpr) le_rfl
  have hsplit := row_split F φ χ A p r B hAp hpr hrB hFc hφ hχ hχ1 hχ0
  -- left piece by Lemma A
  have hLcongr : ∫ x in A..p, (1 - χ x) * φ x * eF F x = ∫ x in A..p, hL 0 x * eF F x := by
    apply intervalIntegral.integral_congr
    intro x hx
    rw [Set.uIcc_of_le hAp] at hx
    show (1 - χ x) * φ x * eF F x = hL 0 x * eF F x
    rw [hL0 x hx]
  have hLiter := osc_ibp_iter F F1 hL qL qdL A p hAp (fun x hx => hF x (subL hx))
    (hF1.mono subL) hqL hqdL hhqL hnextL J
  -- right piece by Lemma A
  have hRcongr : ∫ x in r..B, (1 - χ x) * φ x * eF F x = ∫ x in r..B, hR 0 x * eF F x := by
    apply intervalIntegral.integral_congr
    intro x hx
    rw [Set.uIcc_of_le hrB] at hx
    show (1 - χ x) * φ x * eF F x = hR 0 x * eF F x
    rw [hR0 x hx]
  have hRiter := osc_ibp_iter F F1 hR qR qdR r B hrB (fun x hx => hF x (subR hx))
    (hF1.mono subR) hqR hqdR hhqR hnextR J
  -- exact identity for the error
  have hid : (∫ x in A..B, φ x * eF F x) - Wmain
        - ∑ j ∈ Finset.range J, (qL j p * eF F p - qL j A * eF F A)
        - ∑ j ∈ Finset.range J, (qR j B * eF F B - qR j r * eF F r)
      = ((∫ x, χ x * φ x * eF F x) - Wmain)
        + (∫ x in A..p, hL J x * eF F x) + ∫ x in r..B, hR J x * eF F x := by
    rw [hsplit, hLcongr, hRcongr, hLiter, hRiter]
    ring
  rw [hid]
  have b1 := norm_integral_eF_le F (hL J) A p hAp
  have b2 := norm_integral_eF_le F (hR J) r B hrB
  calc ‖((∫ x, χ x * φ x * eF F x) - Wmain)
          + (∫ x in A..p, hL J x * eF F x) + ∫ x in r..B, hR J x * eF F x‖
      ≤ ‖((∫ x, χ x * φ x * eF F x) - Wmain) + ∫ x in A..p, hL J x * eF F x‖
        + ‖∫ x in r..B, hR J x * eF F x‖ := norm_add_le _ _
    _ ≤ (‖(∫ x, χ x * φ x * eF F x) - Wmain‖ + ‖∫ x in A..p, hL J x * eF F x‖)
        + ‖∫ x in r..B, hR J x * eF F x‖ := by
        gcongr
        exact norm_add_le _ _
    _ ≤ εW + (∫ x in A..p, ‖hL J x‖) + ∫ x in r..B, ‖hR J x‖ := by linarith

end ThreeTen
end DirichletDivisor
