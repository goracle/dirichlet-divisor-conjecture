module

public import DirichletDivisor.FrequencyLocalized.Lemma55LargeSharp

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `β ≥ L` range, sharply, for a negative slope

The mirror of `Lemma55LargeSharp`.  For `θ < 0` the pole `α - θy` *increases* across `[0, K]`, from
`α` at `y = 0` to `α - θK` at `y = K`, so every condition reverses: beneath holds on an initial
segment `[0, t]` with `t = (α+g)/θ`, far on a final segment `[s, K]` with `s = ((α-2βw)-g)/θ`, and
the stationary window reduction `quadWindow_neg_approx` needs `α + g ≤ 0` together with
`θK ≤ α - 2βw - g`.

Six branches again, split on `α + g ≤ 0` and on `θK ≤ α - 2βw - g`:

| branch | condition | route |
|---|---|---|
| far | `2βw + g ≤ α` | far throughout |
| beneath | `α + g ≤ θK` | integral small |
| stationary | `α + g ≤ 0`, `θK ≤ α - 2βw - g` | window reduction at `a = 0, d = K` |
| low strip | `α + g ≤ 0`, `α - 2βw - g < θK` | beneath `[0,t]` + uniform `[t,K]` |
| high strip | `0 < α + g`, `θK ≤ α - 2βw - g` | uniform `[0,s]` + far `[s,K]` |
| short | `0 < α + g`, `α - 2βw - g < θK` | uniform throughout |

Every uniform length is again at most the gap length, here `(2βw + 2g)/(-θ)`, and all three bounds
come from the single identity

    ((α - 2βw) - g)/θ - (α + g)/θ = (2βw + 2g)/(-θ)

together with the sign facts `t < 0` (in the `0 < α + g` branches) and `K < s` (in the branches
where the far cut is past `K`).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The common error bound for `θ < 0`: as `lemma55LargeErr`, with the gap length measured by
`-θ = |θ|`. -/
noncomputable def lemma55LargeErrNeg (β θ K w g ε εA : ℝ) (j : ℕ) : ℝ :=
  2 * quadFarErr β g K j K +
    K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / (-θ)) +
    (2 * (ε / K ^ 2) + 4 * ‖fresnelInf β‖ * εA)

/-- **Lemma 5.5 for `β ≥ L`, negative slope, over the whole range, sharply.** -/
theorem lemma55_large_beta_sharp_neg (η : ℝ) (α β θ c K w ε εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hθ : θ < 0) (hw : 0 ≤ w) (hε : 0 < ε) (hεA : 0 ≤ εA)
    (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|))
    (hA1 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j p q εA)
    (hA2 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) j p q εA) :
    ∃ g : ℝ, 0 < g ∧ quadBudgetOK β θ K g j ε ∧ ∃ v : ℂ,
      ‖(∫ y in (0:ℝ)..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
        lemma55LargeErrNeg β θ K w g ε εA j := by
  obtain ⟨g, hg, hbud, hmain⟩ := quadWindow_neg_approx η α β θ c K w ε εA j hβ hK hε hθ h4 hcond
    hεA hA1 hA2
  refine ⟨g, hg, hbud, ?_⟩
  have hβw : 0 ≤ 2 * β * w := mul_nonneg (mul_nonneg (by norm_num) hβ.le) hw
  have hθ0 : θ ≠ 0 := ne_of_lt hθ
  have hnegθ : (0:ℝ) < -θ := by linarith
  have hcomm : θ * K = K * θ := mul_comm θ K
  have hgap0 : (0:ℝ) ≤ (2 * β * w + 2 * g) / (-θ) := div_nonneg (by linarith) hnegθ.le
  have hfarnn : 0 ≤ quadFarErr β g K j K := quadFarErr_nonneg β g K j K hβ hg hK.le hK.le
  have hunn : 0 ≤ K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / (-θ)) :=
    mul_nonneg (mul_nonneg (pow_nonneg hK.le j) (by positivity)) hgap0
  have hepsnn : 0 ≤ 2 * (ε / K ^ 2) := by positivity
  have hAnn : 0 ≤ 4 * ‖fresnelInf β‖ * εA :=
    mul_nonneg (mul_nonneg (by norm_num) (norm_nonneg _)) hεA
  -- the separation of the two cuts is exactly the gap length
  have hdiff : ((α - 2 * β * w) - g) / θ - (α + g) / θ = (2 * β * w + 2 * g) / (-θ) := by
    field_simp
    ring
  have hunifcoef : (0:ℝ) ≤ K ^ j * (4 / Real.sqrt β) :=
    mul_nonneg (pow_nonneg hK.le j) (by positivity)
  unfold lemma55LargeErrNeg
  rcases lt_or_ge α (2 * β * w + g) with hnotfar | hfar
  · rcases lt_or_ge (θ * K) (α + g) with hnotbelow | hbeneath
    · rcases lt_or_ge (α + g) 0 with hag | hag
      · -- the beneath cut is inside: `0 ≤ t`
        have ht0 : (0:ℝ) ≤ (α + g) / θ := by
          have heq : (α + g) / θ = (-(α + g)) / (-θ) := by field_simp
          rw [heq]
          exact div_nonneg (by linarith) hnegθ.le
        have htK : (α + g) / θ ≤ K := by
          first
          | rw [div_le_iff_of_neg hθ]
          | rw [div_le_iff_of_neg' hθ]
          linarith
        rcases lt_or_ge ((α - 2 * β * w) - g) (θ * K) with hsbig | hsK
        · -- low strip: the far cut is past `K`, so beneath on `[0,t]`, uniform on `[t,K]`
          have hKs : K < ((α - 2 * β * w) - g) / θ := by
            first
            | rw [lt_div_iff_of_neg hθ]
            | rw [lt_div_iff_of_neg' hθ]
            linarith
          have hlen : K - (α + g) / θ ≤ (2 * β * w + 2 * g) / (-θ) := by linarith
          have h1 := lemma55_large_beta_low_neg η α β θ c K w g j hβ hK.le hθ hw hg ht0 htK
          refine approx_mono _ _ _ ?_ h1
          have hm1 : quadFarErr β g K j ((α + g) / θ) ≤ quadFarErr β g K j K :=
            quadFarErr_mono_len β g K j _ _ hβ hg hK.le htK
          have hm2 : K ^ j * (4 / Real.sqrt β) * (K - (α + g) / θ) ≤
              K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / (-θ)) :=
            mul_le_mul_of_nonneg_left hlen hunifcoef
          linarith
        · -- stationary: both cuts inside, the window reduction applies at `a = 0`, `d = K`
          have h2 : (0:ℝ) ≤ (α + g) / θ := ht0
          have h3 : (α - g) / θ ≤ K := by
            first
            | rw [div_le_iff_of_neg hθ]
            | rw [div_le_iff_of_neg' hθ]
            linarith
          have h4' : (0:ℝ) ≤ ((α - 2 * β * w) + g) / θ := by
            have heq : ((α - 2 * β * w) + g) / θ = (-((α - 2 * β * w) + g)) / (-θ) := by
              field_simp
            rw [heq]
            exact div_nonneg (by linarith) hnegθ.le
          have h5 : ((α - 2 * β * w) - g) / θ ≤ K := by
            first
            | rw [div_le_iff_of_neg hθ]
            | rw [div_le_iff_of_neg' hθ]
            linarith
          have h1 := hmain 0 K le_rfl h2 h3 h4' h5 le_rfl
          refine approx_mono _ _ _ ?_ h1
          linarith
      · -- `0 < α + g`, so the beneath cut is negative
        have htneg : (α + g) / θ ≤ 0 := by
          have heq : (α + g) / θ = -((α + g) / (-θ)) := by field_simp
          rw [heq]
          have hq : (0:ℝ) ≤ (α + g) / (-θ) := div_nonneg hag hnegθ.le
          linarith
        rcases lt_or_ge ((α - 2 * β * w) - g) (θ * K) with hsbig | hsK
        · -- short: the far cut is past `K` too, so the whole range is inside the transition
          have hKs : K < ((α - 2 * β * w) - g) / θ := by
            first
            | rw [lt_div_iff_of_neg hθ]
            | rw [lt_div_iff_of_neg' hθ]
            linarith
          have hKlen : K ≤ (2 * β * w + 2 * g) / (-θ) := by linarith
          have h1 := quadOuterLin_window_approx η α β θ c w 0 K j hβ le_rfl hK.le
          rw [sub_zero] at h1
          refine approx_mono _ _ _ ?_ h1
          have hm1 : K ^ j * (4 / Real.sqrt β) * K ≤
              K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / (-θ)) :=
            mul_le_mul_of_nonneg_left hKlen hunifcoef
          linarith
        · -- high strip: uniform on `[0,s]`, far on `[s,K]`
          have hs0 : (0:ℝ) ≤ ((α - 2 * β * w) - g) / θ := by
            have heq : ((α - 2 * β * w) - g) / θ = (-((α - 2 * β * w) - g)) / (-θ) := by
              field_simp
            rw [heq]
            exact div_nonneg (by linarith) hnegθ.le
          have hsK' : ((α - 2 * β * w) - g) / θ ≤ K := by
            first
            | rw [div_le_iff_of_neg hθ]
            | rw [div_le_iff_of_neg' hθ]
            linarith
          have hslen : ((α - 2 * β * w) - g) / θ ≤ (2 * β * w + 2 * g) / (-θ) := by linarith
          have h1 := lemma55_large_beta_high_neg η α β θ c K w g εA j hβ hK.le hθ hw hg hs0 hsK'
            hA1 hA2
          refine approx_mono _ _ _ ?_ h1
          have hm1 : (((α - 2 * β * w) - g) / θ) ^ j * (4 / Real.sqrt β) *
              (((α - 2 * β * w) - g) / θ) ≤
                K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / (-θ)) :=
            uniform_term_le_len β K (((α - 2 * β * w) - g) / θ)
              ((2 * β * w + 2 * g) / (-θ)) j hβ hs0 hsK' hslen
          have hm2 : quadFarErr β g K j (K - ((α - 2 * β * w) - g) / θ) ≤
              quadFarErr β g K j K :=
            quadFarErr_mono_len β g K j _ _ hβ hg hK.le (by linarith)
          linarith
    · -- beneath throughout
      have h1 := quadWindow_below_approx η α β θ c K w j hβ hK.le g g 0 K hg hg le_rfl hK.le le_rfl
        (below_cond_of_right α θ g 0 K hθ hK.le (by linarith))
        (below_cond_of_right (α - 2 * β * w) θ g 0 K hθ hK.le (by linarith))
      rw [sub_zero] at h1
      refine approx_mono _ _ _ ?_ h1
      linarith
  · -- far throughout
    have h1 := quadWindow_far_approx η α β θ c K w εA j hβ hK.le g g 0 K hg hg le_rfl hK.le le_rfl
      (far_cond_of_left α θ g 0 K hθ hK.le (by rw [mul_zero]; linarith))
      (far_cond_of_left (α - 2 * β * w) θ g 0 K hθ hK.le (by rw [mul_zero]; linarith))
      hA1 hA2
    rw [sub_zero] at h1
    refine approx_mono _ _ _ ?_ h1
    linarith

end ThreeTen
end DirichletDivisor
