module

public import DirichletDivisor.FrequencyLocalized.MordellEdgeExplicit
public import DirichletDivisor.FrequencyLocalized.MordellCentralExplicit
public import DirichletDivisor.FrequencyLocalized.ExpTailExplicit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Edge window: closed-form parameters (`ρ = 1/16`, `r = 5/16`, `|β| w ≤ 1/20`)
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Peeled-part parameters: accuracy parameter `δ' = 3δ/8` reuses the central formulas. -/
noncomputable def edgeDeltaP (δ : ℝ) : ℝ := 3 * δ / 8
noncomputable def edgeYp (δ : ℝ) : ℝ := centralY (edgeDeltaP δ)
noncomputable def edgeNp (σ δ : ℝ) : ℕ :=
  ⌈(2 * Real.pi * σ * edgeYp δ + 2 * Real.pi * (1 / 2 + 5 / 16) + Real.pi * Real.sqrt 2) *
    edgeYp δ ^ 2 * 40 / δ⌉₊ + 1

theorem edge_peeled_ok (σ δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (n : ℕ) (hn : centralN (edgeDeltaP δ) ≤ n)
    (q : ℝ) (hq0 : 0 ≤ q) (hq : q ≤ 4 / 5) :
    ((8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * (5 / 16)))) * q ^ n +
        peeledQuadErr σ (5 / 16) (edgeYp δ) (edgeNp σ δ)) / (1 - q) ≤ δ / 2 := by
  have hδ' : 0 < edgeDeltaP δ := by unfold edgeDeltaP; positivity
  obtain ⟨h1, h2⟩ := centralParams_ok σ (1 / 4) (edgeDeltaP δ) (by norm_num [abs_of_pos]) hδ'
  have hg : (Real.sqrt 2 / 2 - 2 * (|(1 / 4 : ℝ)| + 1 / 16)) =
      Real.sqrt 2 / 2 - 2 * (5 / 16) := by rw [abs_of_pos (by norm_num)]; norm_num
  simp only [hg] at h1 h2
  have hdp : edgeDeltaP δ / 15 = δ / 40 := by unfold edgeDeltaP; ring
  rw [hdp] at h1 h2
  have hC0 : 0 < 8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * (5 / 16))) := by
    have := sqrt_two_div_two_gt
    have : 0 < Real.sqrt 2 / 2 - 2 * (5 / 16) := by linarith
    positivity
  have hpow : q ^ n ≤ (4 / 5) ^ centralN (edgeDeltaP δ) :=
    (pow_le_pow_left₀ hq0 hq n).trans (pow_le_pow_of_le_one (by norm_num) (by norm_num) hn)
  have hA : (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * (5 / 16)))) * q ^ n < δ / 40 :=
    (mul_le_mul_of_nonneg_left hpow hC0.le).trans_lt h1
  -- quadrature part
  have hY0 : 0 ≤ edgeYp δ := by
    unfold edgeYp centralY
    have : 0 ≤ centralLam (edgeDeltaP δ) := le_max_left _ _
    positivity
  set K1 : ℝ := 2 * Real.pi * σ * edgeYp δ + 2 * Real.pi * (1 / 2 + 5 / 16) + Real.pi * Real.sqrt 2
    with hK1
  have hK1p : 0 < K1 := by positivity
  have hN : K1 * edgeYp δ ^ 2 * 40 / δ < (edgeNp σ δ : ℝ) := by
    show K1 * edgeYp δ ^ 2 * 40 / δ < ((⌈K1 * edgeYp δ ^ 2 * 40 / δ⌉₊ + 1 : ℕ) : ℝ)
    push_cast
    have := Nat.le_ceil (K1 * edgeYp δ ^ 2 * 40 / δ)
    linarith
  have hNp : (0 : ℝ) < edgeNp σ δ := lt_of_le_of_lt (by positivity) hN
  have hB : K1 * ((0 - -edgeYp δ) ^ 2 / (2 * (edgeNp σ δ : ℝ)) +
      (edgeYp δ - 0) ^ 2 / (2 * (edgeNp σ δ : ℝ))) < δ / 40 := by
    have e : K1 * ((0 - -edgeYp δ) ^ 2 / (2 * (edgeNp σ δ : ℝ)) +
        (edgeYp δ - 0) ^ 2 / (2 * (edgeNp σ δ : ℝ))) = K1 * edgeYp δ ^ 2 / (edgeNp σ δ : ℝ) := by
      field_simp; ring
    rw [e, div_lt_iff₀ hNp]
    rw [div_lt_iff₀ hδ] at hN
    nlinarith
  have hQ : peeledQuadErr σ (5 / 16) (edgeYp δ) (edgeNp σ δ) < δ / 20 := by
    have e : peeledQuadErr σ (5 / 16) (edgeYp δ) (edgeNp σ δ) =
        8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * (5 / 16))) * edgeYp δ) /
          (Real.pi * (Real.sqrt 2 / 2 - 2 * (5 / 16))) +
        K1 * ((0 - -edgeYp δ) ^ 2 / (2 * (edgeNp σ δ : ℝ)) +
          (edgeYp δ - 0) ^ 2 / (2 * (edgeNp σ δ : ℝ))) := rfl
    rw [e]
    have h2' : 8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * (5 / 16))) * edgeYp δ) /
          (Real.pi * (Real.sqrt 2 / 2 - 2 * (5 / 16))) < δ / 40 := h2
    linarith
  rw [div_le_iff₀ (by linarith)]
  nlinarith

noncomputable def edgeL (δ : ℝ) : ℝ := max 0 (Real.log (12 / δ))
noncomputable def edgeY (σ δ : ℝ) : ℝ := max 1 ((edgeL δ + 1) / (Real.pi * σ))
noncomputable def edgeDeg (σ δ : ℝ) : ℕ :=
  ⌈6 * edgeY σ δ + 2 * max 0 (Real.log (12 * edgeY σ δ / δ))⌉₊
noncomputable def edgeNE (σ δ : ℝ) : ℕ :=
  ⌈6 * ((2 * Real.pi * σ * edgeY σ δ + 3 * Real.pi) * Real.exp (Real.pi * edgeY σ δ / 10)) *
    edgeY σ δ ^ 2 / δ⌉₊ + 1

theorem edge_gauss_ok (σ δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) :
    gaussTail σ (edgeY σ δ) ≤ δ / 12 := by
  have hY1 : 1 ≤ edgeY σ δ := le_max_left _ _
  have hY0 : 0 < edgeY σ δ := by linarith
  have hpi := Real.pi_pos
  have hL0 : 0 ≤ edgeL δ := le_max_left _ _
  have hpsY : edgeL δ + 1 ≤ Real.pi * σ * edgeY σ δ := by
    have : (edgeL δ + 1) / (Real.pi * σ) ≤ edgeY σ δ := le_max_right _ _
    rw [div_le_iff₀ (by positivity)] at this; linarith
  refine (gaussTail_le σ _ hσ hY0).trans ?_
  have h1 : Real.exp (-(Real.pi * σ) * edgeY σ δ ^ 2) ≤ Real.exp (-(edgeL δ + 1)) := by
    apply Real.exp_le_exp.2
    have : (Real.pi * σ * edgeY σ δ) * edgeY σ δ ≥ (edgeL δ + 1) * 1 := by
      apply mul_le_mul hpsY hY1 (by norm_num) (by positivity)
    nlinarith
  have hden : 1 ≤ Real.pi * σ * edgeY σ δ := by linarith
  have h2 : Real.exp (-(edgeL δ + 1)) ≤ δ / 12 := by
    have : -(edgeL δ + 1) ≤ Real.log (δ / 12) := by
      have hl : Real.log (δ / 12) = -Real.log (12 / δ) := by
        rw [← Real.log_inv, inv_div]
      have := le_max_right 0 (Real.log (12 / δ))
      rw [hl]; unfold edgeL at *; linarith
    calc _ ≤ Real.exp (Real.log (δ / 12)) := Real.exp_le_exp.2 this
      _ = δ / 12 := Real.exp_log (by positivity)
  calc Real.exp (-(Real.pi * σ) * edgeY σ δ ^ 2) / (Real.pi * σ * edgeY σ δ)
      ≤ Real.exp (-(edgeL δ + 1)) / 1 := by
        exact div_le_div₀ (Real.exp_pos _).le h1 (by norm_num) hden
    _ ≤ δ / 12 := by rw [div_one]; exact h2

theorem edge_E_ok (σ δ β w : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (hw : 0 ≤ w) (hs : |β| * w ≤ 1 / 20)
    (n : ℕ) (hn : edgeDeg σ δ ≤ n) :
    gaussTail σ (edgeY σ δ) + edgeY σ δ * (Real.exp (2 * Real.pi * |β| * w * edgeY σ δ) -
        ∑ m ∈ range n, (2 * Real.pi * |β| * w * edgeY σ δ) ^ m / m.factorial) +
        ((2 * Real.pi * σ * edgeY σ δ + 2 * Real.pi + 2 * Real.pi * |β| * w) *
          Real.exp (2 * Real.pi * |β| * edgeY σ δ * w)) * (edgeY σ δ - 0) ^ 2 / (2 * (edgeNE σ δ : ℝ))
        ≤ δ / 4 := by
  have hpi := Real.pi_pos
  have hY1 : 1 ≤ edgeY σ δ := le_max_left _ _
  have hY0 : 0 < edgeY σ δ := by linarith
  have hg := edge_gauss_ok σ δ hσ hδ
  have ha0 : 0 ≤ 2 * Real.pi * |β| * w * edgeY σ δ := by positivity
  have ha : 2 * Real.pi * |β| * w * edgeY σ δ ≤ Real.pi * edgeY σ δ / 10 := by
    have : 2 * Real.pi * |β| * w * edgeY σ δ = 2 * Real.pi * edgeY σ δ * (|β| * w) := by ring
    rw [this]; nlinarith [mul_pos hpi hY0]
  have hnn : 6 * edgeY σ δ + 2 * max 0 (Real.log (12 * edgeY σ δ / δ)) ≤ n := by
    have := Nat.le_ceil (6 * edgeY σ δ + 2 * max 0 (Real.log (12 * edgeY σ δ / δ)))
    have h2 : (edgeDeg σ δ : ℝ) ≤ n := by exact_mod_cast hn
    unfold edgeDeg at h2; linarith
  have ht := edgeTail_small (edgeY σ δ) δ _ n hY0 hδ ha0 ha hnn
  -- quadrature part
  set Y := edgeY σ δ with hYdef
  set K2 : ℝ := (2 * Real.pi * σ * Y + 3 * Real.pi) * Real.exp (Real.pi * Y / 10) with hK2
  have hc : (2 * Real.pi * σ * Y + 2 * Real.pi + 2 * Real.pi * |β| * w) *
      Real.exp (2 * Real.pi * |β| * Y * w) ≤ K2 := by
    rw [hK2]
    have e1 : 2 * Real.pi * |β| * w ≤ Real.pi / 10 := by nlinarith
    have e2 : 2 * Real.pi * |β| * Y * w ≤ Real.pi * Y / 10 := by
      have : 2 * Real.pi * |β| * Y * w = 2 * Real.pi * Y * (|β| * w) := by ring
      rw [this]; nlinarith [mul_pos hpi hY0]
    refine mul_le_mul (by nlinarith) (Real.exp_le_exp.2 e2) (Real.exp_pos _).le (by positivity)
  have hNE : 6 * K2 * Y ^ 2 / δ < (edgeNE σ δ : ℝ) := by
    show 6 * K2 * Y ^ 2 / δ < ((⌈6 * K2 * Y ^ 2 / δ⌉₊ + 1 : ℕ) : ℝ)
    push_cast
    have := Nat.le_ceil (6 * K2 * Y ^ 2 / δ)
    linarith
  have hNEp : (0 : ℝ) < edgeNE σ δ := lt_of_le_of_lt (by positivity) hNE
  have hQ : ((2 * Real.pi * σ * Y + 2 * Real.pi + 2 * Real.pi * |β| * w) *
      Real.exp (2 * Real.pi * |β| * Y * w)) * (Y - 0) ^ 2 / (2 * (edgeNE σ δ : ℝ)) ≤ δ / 12 := by
    rw [div_le_iff₀ (by positivity)]
    rw [div_lt_iff₀ hδ] at hNE
    have : ((2 * Real.pi * σ * Y + 2 * Real.pi + 2 * Real.pi * |β| * w) *
        Real.exp (2 * Real.pi * |β| * Y * w)) * (Y - 0) ^ 2 ≤ K2 * Y ^ 2 := by
      rw [sub_zero]; exact mul_le_mul_of_nonneg_right hc (by positivity)
    nlinarith
  linarith

/-- Degree of the edge window. -/
noncomputable def edgeN (σ δ : ℝ) : ℕ := max (centralN (edgeDeltaP δ)) (edgeDeg σ δ)

/-- **Edge window, fully explicit** (`|u0 + 1/2| ≤ 1/4`, `u0 ≥ -1/2`, `|β| w ≤ 1/20`). -/
theorem mordellMoment_edge_fixed (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w) (hδ : 0 < δ)
    (hu1 : |u0 + 1 / 2| ≤ 1 / 4) (hu0 : 0 ≤ 2 * u0 + 1)
    (hux : ∀ x : ℝ, 0 ≤ x → x ≤ w → 0 ≤ 2 * (u0 + β * x) + 1) (hs : |β| * w ≤ 1 / 20) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range (edgeN σ δ),
          mordellEdgeCoeff σ u0 β (edgeYp δ) (edgeY σ δ) (edgeNp σ δ) (edgeNE σ δ) k *
            (x : ℂ) ^ k‖ ≤ δ := by
  have hu2 : 2 * u0 + 1 ≤ 2 := by
    have := (abs_le.mp hu1).2; linarith
  have hδ' : 0 < edgeDeltaP δ := by unfold edgeDeltaP; positivity
  have hq0 : 0 ≤ |β| * w / (1 / 16) := by positivity
  have hq : |β| * w / (1 / 16) ≤ 4 / 5 := by rw [div_le_iff₀ (by norm_num)]; linarith
  have hY0 : 0 ≤ edgeYp δ := by
    unfold edgeYp centralY
    have : 0 ≤ centralLam (edgeDeltaP δ) := le_max_left _ _
    positivity
  have hYE : 0 ≤ edgeY σ δ := by have : 1 ≤ edgeY σ δ := le_max_left _ _; linarith
  have hNp : 0 < edgeNp σ δ := by unfold edgeNp; omega
  have hNE : 0 < edgeNE σ δ := by unfold edgeNE; omega
  refine mordellMoment_edge_explicit σ u0 β w (1 / 16) (5 / 16) δ hσ hw (by norm_num)
    (by have := sqrt_two_div_two_gt; linarith) hu0 hu2 hux (by
      have := abs_nonneg (u0 + 1 / 2); linarith) (by linarith) (edgeN σ δ) (edgeYp δ) (edgeY σ δ)
    (edgeNp σ δ) (edgeNE σ δ) hY0 hYE hNp hNE ?_ ?_
  · have := edge_peeled_ok σ δ hσ hδ (edgeN σ δ) (le_max_left _ _) _ hq0 hq
    simpa using this
  · have := edge_E_ok σ δ β w hσ hδ hw hs (edgeN σ δ) (le_max_right _ _)
    exact this

end ThreeTen
end DirichletDivisor
