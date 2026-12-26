module

public import DirichletDivisor.FrequencyLocalized.QuadWindowDispatchNeg

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `β ≥ L` range, sharply

`lemma55_large_beta_dispatch` is exhaustive but weak: its uniform term is `K^j(4/√β)·K`, the
uniform bound over the *whole* range, which does not shrink with anything.  That is because it
reaches for `lemma55_large_beta_low` across the entire branch `0 < α + g ≤ θK`, where the uniform
piece `[0, t]` can be nearly all of `[0, K]` — and on most of that branch the piece is in the *far*
regime, whose main term the uniform bound throws away.

The fix is to prefer the stationary evaluator wherever it applies and to use the crude routes only
on the strips where a transition point is within `O((2βw + 2g)/θ)` of an endpoint.  Six branches:

| branch | condition | route | uniform length |
|---|---|---|---|
| far | `θK + g ≤ α - 2βw` | far throughout | — |
| beneath | `α + g ≤ 0` | integral small | — |
| stationary | `2βw + g ≤ α`, `α + g ≤ θK` | window reduction at `a = 0, d = K` | — |
| low strip | `0 < α + g ≤ θK`, `α < 2βw + g` | uniform `[0,t]` + beneath `[t,K]` | `t < (2βw+2g)/θ` |
| high strip | `θK < α + g`, `0 ≤ α - 2βw - g` | far `[0,s]` + uniform `[s,K]` | `K - s < (2βw+2g)/θ` |
| short | `θK < α + g`, `α - 2βw - g < 0` | uniform throughout | `K < (2βw+2g)/θ` |

Every uniform piece is now shorter than `(2βw + 2g)/θ`, which is the same gap length the window
reduction itself pays for, so the common bound no longer contains a term that fails to shrink.

The `g` is the one the window reduction produces: it is obtained once, before the case analysis, and
the same `g` serves the far and beneath routes.  That is why this is stated as `∃ g`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The common error bound: tail rate, one gap-length uniform piece, the reduction's own `2ε/K²`,
and the Airy accuracy. -/
noncomputable def lemma55LargeErr (β θ K w g ε εA : ℝ) (j : ℕ) : ℝ :=
  2 * quadFarErr β g K j K +
    K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / θ) +
    (2 * (ε / K ^ 2) + 4 * ‖fresnelInf β‖ * εA)

/-- Uniform term over `[0, a]`, against a length budget. -/
theorem uniform_term_le_len (β K a len : ℝ) (j : ℕ) (hβ : 0 < β) (ha : 0 ≤ a) (haK : a ≤ K)
    (halen : a ≤ len) :
    a ^ j * (4 / Real.sqrt β) * a ≤ K ^ j * (4 / Real.sqrt β) * len := by
  have hc : (0:ℝ) ≤ 4 / Real.sqrt β := by positivity
  have hpow : a ^ j ≤ K ^ j := pow_le_pow_left₀ ha haK j
  have h1 : a ^ j * (4 / Real.sqrt β) ≤ K ^ j * (4 / Real.sqrt β) :=
    mul_le_mul_of_nonneg_right hpow hc
  exact mul_le_mul h1 halen ha (mul_nonneg (pow_nonneg (le_trans ha haK) j) hc)

/-- **Lemma 5.5 for `β ≥ L`, positive slope, over the whole range, sharply.** -/
theorem lemma55_large_beta_sharp (η : ℝ) (α β θ c K w ε εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hθ : 0 < θ) (hw : 0 ≤ w) (hε : 0 < ε) (hεA : 0 ≤ εA)
    (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|))
    (hA1 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j p q εA)
    (hA2 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) j p q εA) :
    ∃ g : ℝ, 0 < g ∧ quadBudgetOK β θ K g j ε ∧ ∃ v : ℂ,
      ‖(∫ y in (0:ℝ)..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
        lemma55LargeErr β θ K w g ε εA j := by
  obtain ⟨g, hg, hbud, hmain⟩ := quadWindow_pos_approx η α β θ c K w ε εA j hβ hK hε hθ h4 hcond
    hεA hA1 hA2
  refine ⟨g, hg, hbud, ?_⟩
  have hβw : 0 ≤ 2 * β * w := mul_nonneg (mul_nonneg (by norm_num) hβ.le) hw
  have hθ0 : θ ≠ 0 := ne_of_gt hθ
  have hcomm : θ * K = K * θ := mul_comm θ K
  have hgap0 : (0:ℝ) ≤ (2 * β * w + 2 * g) / θ := div_nonneg (by linarith) hθ.le
  have hfarnn : 0 ≤ quadFarErr β g K j K := quadFarErr_nonneg β g K j K hβ hg hK.le hK.le
  have hunn : 0 ≤ K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / θ) :=
    mul_nonneg (mul_nonneg (pow_nonneg hK.le j) (by positivity)) hgap0
  have hepsnn : 0 ≤ 2 * (ε / K ^ 2) := by positivity
  have hAnn : 0 ≤ 4 * ‖fresnelInf β‖ * εA :=
    mul_nonneg (mul_nonneg (by norm_num) (norm_nonneg _)) hεA
  unfold lemma55LargeErr
  rcases lt_or_ge (α - 2 * β * w - g) (θ * K) with hnotfar | hfar
  · rcases lt_or_ge 0 (α + g) with hposag | hbeneath
    · rcases lt_or_ge (α + g) (θ * K) with hlt | hge
      · -- the beneath cut is inside the range
        rcases lt_or_ge α (2 * β * w + g) with hstrip | hstat
        · -- low strip: the transition sits within the gap length of `0`
          have ht0 : (0:ℝ) ≤ (α + g) / θ := div_nonneg (by linarith) hθ.le
          have htK : (α + g) / θ ≤ K := by
            first
            | rw [div_le_iff hθ]
            | rw [div_le_iff₀ hθ]
            linarith
          have htlen : (α + g) / θ ≤ (2 * β * w + 2 * g) / θ := by
            have hnum : α + g ≤ 2 * β * w + 2 * g := by linarith
            first
            | gcongr
            | (rw [div_le_div_iff hθ hθ]; nlinarith)
          have h1 := lemma55_large_beta_low η α β θ c K w g j hβ hK.le hθ hw hg ht0 htK
          refine approx_mono _ _ _ ?_ h1
          have hm1 : ((α + g) / θ) ^ j * (4 / Real.sqrt β) * ((α + g) / θ) ≤
              K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / θ) :=
            uniform_term_le_len β K ((α + g) / θ) ((2 * β * w + 2 * g) / θ) j hβ ht0 htK htlen
          have hm2 : quadFarErr β g K j (K - (α + g) / θ) ≤ quadFarErr β g K j K :=
            quadFarErr_mono_len β g K j _ _ hβ hg hK.le (by linarith)
          linarith
        · -- stationary: the window reduction applies at `a = 0`, `d = K`
          have h2 : (0:ℝ) ≤ (α - g) / θ := div_nonneg (by linarith) hθ.le
          have h3 : (α + g) / θ ≤ K := by
            first
            | rw [div_le_iff hθ]
            | rw [div_le_iff₀ hθ]
            linarith
          have h4' : (0:ℝ) ≤ ((α - 2 * β * w) - g) / θ := div_nonneg (by linarith) hθ.le
          have h5 : ((α - 2 * β * w) + g) / θ ≤ K := by
            first
            | rw [div_le_iff hθ]
            | rw [div_le_iff₀ hθ]
            linarith
          have h1 := hmain 0 K le_rfl h2 h3 h4' h5 le_rfl
          refine approx_mono _ _ _ ?_ h1
          linarith
      · -- the beneath cut is past `K`
        rcases lt_or_ge ((α - 2 * β * w) - g) 0 with hsneg | hsnn
        · -- the transition region covers the range: uniform throughout, and `K` is short
          have hKlen : K ≤ (2 * β * w + 2 * g) / θ := by
            first
            | rw [le_div_iff hθ]
            | rw [le_div_iff₀ hθ]
            linarith
          have h1 := quadOuterLin_window_approx η α β θ c w 0 K j hβ le_rfl hK.le
          rw [sub_zero] at h1
          refine approx_mono _ _ _ ?_ h1
          have hm1 : K ^ j * (4 / Real.sqrt β) * K ≤
              K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / θ) :=
            mul_le_mul_of_nonneg_left hKlen
              (mul_nonneg (pow_nonneg hK.le j) (by positivity))
          linarith
        · -- high strip: the far cut sits within the gap length of `K`
          have hs0 : (0:ℝ) ≤ ((α - 2 * β * w) - g) / θ := div_nonneg hsnn hθ.le
          have hsK : ((α - 2 * β * w) - g) / θ ≤ K := by
            first
            | rw [div_le_iff hθ]
            | rw [div_le_iff₀ hθ]
            linarith
          have hslen : K - ((α - 2 * β * w) - g) / θ ≤ (2 * β * w + 2 * g) / θ := by
            have hKle : K ≤ (α + g) / θ := by
              first
              | rw [le_div_iff hθ]
              | rw [le_div_iff₀ hθ]
              linarith
            have hdiff : (α + g) / θ - ((α - 2 * β * w) - g) / θ =
                (2 * β * w + 2 * g) / θ := by
              field_simp
              ring
            linarith
          have h1 := lemma55_large_beta_high η α β θ c K w g εA j hβ hK.le hθ hw hg hs0 hsK
            hA1 hA2
          refine approx_mono _ _ _ ?_ h1
          have hm1 : quadFarErr β g K j (((α - 2 * β * w) - g) / θ) ≤ quadFarErr β g K j K :=
            quadFarErr_mono_len β g K j _ _ hβ hg hK.le hsK
          have hm2 : K ^ j * (4 / Real.sqrt β) * (K - ((α - 2 * β * w) - g) / θ) ≤
              K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / θ) :=
            mul_le_mul_of_nonneg_left hslen
              (mul_nonneg (pow_nonneg hK.le j) (by positivity))
          linarith
    · -- beneath throughout
      have h1 := quadWindow_below_approx η α β θ c K w j hβ hK.le g g 0 K hg hg le_rfl hK.le le_rfl
        (below_cond_of_left α θ g 0 K hθ hK.le (by rw [mul_zero]; linarith))
        (below_cond_of_left (α - 2 * β * w) θ g 0 K hθ hK.le (by rw [mul_zero]; linarith))
      rw [sub_zero] at h1
      refine approx_mono _ _ _ ?_ h1
      linarith
  · -- far throughout
    have h1 := quadWindow_far_approx η α β θ c K w εA j hβ hK.le g g 0 K hg hg le_rfl hK.le le_rfl
      (far_cond_of_right α θ g 0 K hθ hK.le (by linarith))
      (far_cond_of_right (α - 2 * β * w) θ g 0 K hθ hK.le (by linarith))
      hA1 hA2
    rw [sub_zero] at h1
    refine approx_mono _ _ _ ?_ h1
    linarith

end ThreeTen
end DirichletDivisor
