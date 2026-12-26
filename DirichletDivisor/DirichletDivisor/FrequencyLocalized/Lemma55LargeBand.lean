module

public import DirichletDivisor.FrequencyLocalized.Lemma55LargeSharpNeg
public import DirichletDivisor.FrequencyLocalized.Lemma55SmallBeta

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma 5.5 for `β ≥ L`: both slopes, with the Airy contract discharged

Two things happen here.

First, the two sharp dispatchers are joined.  They end at the same expression apart from the gap
length, `(2βw+2g)/θ` versus `(2βw+2g)/(-θ)`, so stating the bound with `|θ|` makes one theorem out
of the two.

Second — and this is the substantive part — the Airy contract is *discharged* rather than assumed.
`airyApprox_bounded_sel` takes the bounding parameters `H` and `Δ` as free arguments, needing only
`|η₄| ≤ H` and `B ≤ Δ`, so instantiating `H := |η₄|` and `Δ := q` gives the evaluator on *every*
window `0 ≤ p ≤ q` at *any* accuracy `εA > 0`, with no upper bound on `q` at all.  The accuracy is
free because the Taylor degrees are chosen inside `airyApprox_bounded_sel` as functions of `εA`;
what `εA` costs is degrees, and that cost is the ledger's business, not this lemma's.

So `lemma55_large_beta_band_closed` states Lemma 5.5 over the whole range `[0, K]`, for either
slope, with no hypothesis about Airy integrals.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- **The Airy contract, discharged.**  `airyApprox_bounded_sel` with `H := |η₄|` and `Δ := q`:
the `(5.27)` evaluator on every window with `0 ≤ p ≤ q`, at any positive accuracy. -/
theorem airyContract_of_bounded (c η4 η3 η0 εA : ℝ) (j : ℕ) (hεA : 0 < εA) :
    ∀ p q : ℝ, 0 ≤ p → p ≤ q → AiryApprox c η4 η3 η0 j p q εA :=
  fun p q hp hpq =>
    airyApprox_bounded_sel c η4 η3 η0 |η4| q p q εA j hεA le_rfl hp hpq le_rfl

/-- The same, in the shape the window lemmas ask for. -/
theorem airyContract_window (c η4 η3 η0 K εA : ℝ) (j : ℕ) (hεA : 0 < εA) :
    ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c η4 η3 η0 j p q εA :=
  fun p q hp hpq _ => airyContract_of_bounded c η4 η3 η0 εA j hεA p q hp hpq

/-- The common error bound for either slope, with the gap length measured by `|θ|`. -/
noncomputable def lemma55LargeErrAbs (β θ K w g ε εA : ℝ) (j : ℕ) : ℝ :=
  2 * quadFarErr β g K j K +
    K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / |θ|) +
    (2 * (ε / K ^ 2) + 4 * ‖fresnelInf β‖ * εA)

/-- **Lemma 5.5 for `β ≥ L`, either slope.** -/
theorem lemma55_large_beta_band (η : ℝ) (α β θ c K w ε εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hθ : θ ≠ 0) (hw : 0 ≤ w) (hε : 0 < ε) (hεA : 0 ≤ εA)
    (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|))
    (hA1 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j p q εA)
    (hA2 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) j p q εA) :
    ∃ g : ℝ, 0 < g ∧ quadBudgetOK β θ K g j ε ∧ ∃ v : ℂ,
      ‖(∫ y in (0:ℝ)..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
        lemma55LargeErrAbs β θ K w g ε εA j := by
  rcases lt_or_gt_of_ne hθ with hneg | hpos
  · obtain ⟨g, hg, hbud, v, hv⟩ := lemma55_large_beta_sharp_neg η α β θ c K w ε εA j hβ hK hneg hw hε
      hεA h4 hcond hA1 hA2
    refine ⟨g, hg, hbud, v, ?_⟩
    unfold lemma55LargeErrAbs
    rw [abs_of_neg hneg]
    unfold lemma55LargeErrNeg at hv
    exact hv
  · obtain ⟨g, hg, hbud, v, hv⟩ := lemma55_large_beta_sharp η α β θ c K w ε εA j hβ hK hpos hw hε
      hεA h4 hcond hA1 hA2
    refine ⟨g, hg, hbud, v, ?_⟩
    unfold lemma55LargeErrAbs
    rw [abs_of_pos hpos]
    unfold lemma55LargeErr at hv
    exact hv

/-- Once the cut `g` meets its budget, the Lemma 5.5 error is `3ε/K²`, the Airy accuracy term, and
the window term `8 √β w K^j/|θ|` — the only term not controlled by `ε`. -/
theorem lemma55LargeErrAbs_le_of_budget (β θ K w g ε εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hbud : quadBudgetOK β θ K g j ε) :
    lemma55LargeErrAbs β θ K w g ε εA j ≤
      ε / K ^ 2 + K ^ j * (4 / Real.sqrt β) * (2 * β * w / |θ|) +
        (2 * (ε / K ^ 2) + 4 * ‖fresnelInf β‖ * εA) := by
  unfold lemma55LargeErrAbs quadBudgetOK at *
  have h1 : quadFarErr β g K j K = K ^ j * quadOuterSideRate β g * K := by
    unfold quadFarErr quadOuterSideRate; ring
  have h2 : K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / |θ|) =
      K ^ j * (4 / Real.sqrt β) * (2 * β * w / |θ|) + K ^ j * (4 / Real.sqrt β) * (2 * g / |θ|) := by
    rw [← mul_add, ← add_div]
  rw [h1, h2]
  linarith

/-- **Lemma 5.5 for `β ≥ L`, either slope, with no Airy hypothesis.** -/
theorem lemma55_large_beta_band_closed (η : ℝ) (α β θ c K w ε εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hθ : θ ≠ 0) (hw : 0 ≤ w) (hε : 0 < ε) (hεA : 0 < εA)
    (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|)) :
    ∃ g : ℝ, 0 < g ∧ quadBudgetOK β θ K g j ε ∧ ∃ v : ℂ,
      ‖(∫ y in (0:ℝ)..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
        lemma55LargeErrAbs β θ K w g ε εA j :=
  lemma55_large_beta_band η α β θ c K w ε εA j hβ hK hθ hw hε hεA.le h4 hcond
    (airyContract_window c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β)))
      (α ^ 2 / (4 * β)) K εA j hεA)
    (airyContract_window c (θ ^ 2 / (4 * β))
      (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) K εA j hεA)

/-! ## The same for `β ≤ L`

`lemma55_small_beta_abs` asks for the evaluator on every subwindow of `[0, K₁]` at every linear
shift `r` and every index `i`, which is exactly what the bridge supplies — one instance per
`(r, i)`. -/

theorem lemma55_small_beta_abs_closed (c η4 η3 η0 α1 θ β w δ K1 ε : ℝ) (j R m P T N : ℕ)
    (hθ1 : |θ| = 1) (hK : 0 ≤ K1) (hw : 0 ≤ w) (hδ1 : 1 ≤ δ) (hP : 0 < P)
    (hε : 0 < ε) (hPK : K1 / (P : ℝ) ≤ δ)
    (hT : 4 * Real.pi * |β| * w ^ 2 ≤ (T : ℝ) + 1)
    (hN : 4 * Real.pi * (δ + 2 * |β| * w) ≤ (N : ℝ) + 1) :
    ∃ lo hi : ℝ, 0 ≤ lo ∧ lo ≤ hi ∧ hi ≤ K1 ∧
      hi - lo ≤ 2 * (δ + 2 * |β| * w) ∧
      ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K1, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) - v‖ ≤
        i1RegionErr α1 θ β w δ 0 lo j R m P +
          i2RegionErr β w α1 (-θ) K1 (δ + 2 * |β| * w) ε j T N (hi - lo) +
          i1RegionErr α1 θ β w δ hi K1 j R m P :=
  lemma55_small_beta_abs c η4 η3 η0 α1 θ β w δ K1 ε j R m P T N hθ1 hK hw hδ1 hP hε.le hPK hT hN
    (fun a b ha hab _ r i =>
      airyContract_of_bounded c η4 (η3 + r * (-θ)) (η0 + r * α1) ε (j + i) hε a b ha hab)

end ThreeTen
end DirichletDivisor
