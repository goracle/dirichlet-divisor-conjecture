module

public import DirichletDivisor.FrequencyLocalized.QuadWindowSplit
public import DirichletDivisor.FrequencyLocalized.AiryI1Mass

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `β ≥ L` dispatcher

Five evaluators now cover `[0, K]`, each under conditions on where the transition points `α/θ` and
`(α - 2βw)/θ` sit.  This file shows the five are *exhaustive* and packages them as one statement.

The case analysis runs on multiplicative comparisons rather than on the cut points themselves,
which keeps it free of division:

* `θK + g ≤ α - 2βw` — both transitions above the range: far throughout;
* `α + g ≤ 0` — both beneath: the integral is small;
* `0 < α + g ≤ θK` — the smaller cut `t = (α+g)/θ` is inside `[0, K]`: uniform on `[0, t]`,
  beneath on `[t, K]`;
* `θK < α + g` and `0 ≤ α - 2βw - g` — the larger cut `s = ((α-2βw)-g)/θ` is inside: far on
  `[0, s]`, uniform on `[s, K]`;
* `θK < α + g` and `α - 2βw - g < 0` — the transition region covers the whole range, which then
  satisfies `θK < 2βw + 2g` and is itself short: uniform throughout.

The common bound is the sum of the three kinds of term rather than a case-dependent expression.
Each branch's own bound is dominated by it — the lengths involved all lie in `[0, K]` — so the
statement a caller sees has no case analysis in it, at the cost of a bounded constant factor.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The far-window error is monotone in the window length. -/
theorem quadFarErr_mono_len (β g K : ℝ) (j : ℕ) (len1 len2 : ℝ) (hβ : 0 < β) (hg : 0 < g)
    (hK : 0 ≤ K) (h : len1 ≤ len2) :
    quadFarErr β g K j len1 ≤ quadFarErr β g K j len2 := by
  unfold quadFarErr
  have h1 : (0:ℝ) ≤ K ^ j := pow_nonneg hK j
  have hgb : (0:ℝ) < g / (2 * β) := div_pos hg (by linarith)
  have h2 : (0:ℝ) ≤ 2 * (1 / (4 * Real.pi * β) ^ 2) / (g / (2 * β)) ^ 3 :=
    div_nonneg (by positivity) (pow_pos hgb 3).le
  have hpg : (0:ℝ) < 2 * Real.pi * g := mul_pos (by positivity) hg
  have h3 : (0:ℝ) ≤ 1 / (2 * Real.pi * g) := div_nonneg zero_le_one hpg.le
  exact add_le_add (mul_le_mul_of_nonneg_left h (mul_nonneg h1 h2))
    (mul_le_mul_of_nonneg_left h (mul_nonneg h1 h3))

/-- The uniform term over `[0, a]` is dominated by the uniform term over `[0, K]`. -/
theorem uniform_term_le (β K a : ℝ) (j : ℕ) (hβ : 0 < β) (ha : 0 ≤ a) (haK : a ≤ K) :
    a ^ j * (4 / Real.sqrt β) * a ≤ K ^ j * (4 / Real.sqrt β) * K := by
  have hc : (0:ℝ) ≤ 4 / Real.sqrt β := by positivity
  have hpow : a ^ j ≤ K ^ j := pow_le_pow_left₀ ha haK j
  have h1 : a ^ j * (4 / Real.sqrt β) ≤ K ^ j * (4 / Real.sqrt β) :=
    mul_le_mul_of_nonneg_right hpow hc
  exact mul_le_mul h1 haK ha (mul_nonneg (pow_nonneg (le_trans ha haK) j) hc)

/-- **Lemma 5.5 for `β ≥ L` over the whole range, with no condition on `α`.**

Every position of the transition points is covered by one of the five window evaluators, and the
bound stated here dominates all five. -/
theorem lemma55_large_beta_dispatch (η : ℝ) (α β θ c K w g εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hθ : 0 < θ) (hw : 0 ≤ w) (hg : 0 < g) (hεA : 0 ≤ εA)
    (hA1 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j p q εA)
    (hA2 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) j p q εA) :
    ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
      2 * quadFarErr β g K j K + K ^ j * (4 / Real.sqrt β) * K +
        4 * ‖fresnelInf β‖ * εA := by
  have hβw : 0 ≤ 2 * β * w := mul_nonneg (mul_nonneg (by norm_num) hβ.le) hw
  have hcomm : θ * K = K * θ := mul_comm θ K
  have hfarnn : 0 ≤ quadFarErr β g K j K := quadFarErr_nonneg β g K j K hβ hg hK hK
  have hunn : 0 ≤ K ^ j * (4 / Real.sqrt β) * K :=
    mul_nonneg (mul_nonneg (pow_nonneg hK j) (by positivity)) hK
  have hεnn : 0 ≤ 4 * ‖fresnelInf β‖ * εA :=
    mul_nonneg (mul_nonneg (by norm_num) (norm_nonneg _)) hεA
  rcases lt_or_ge (α - 2 * β * w - g) (θ * K) with hnotfar | hfar
  · rcases lt_or_ge 0 (α + g) with hpos | hbelow
    · rcases lt_or_ge (θ * K) (α + g) with hhigh | hlow
      · -- the larger cut is past `K`
        rcases lt_or_ge (α - 2 * β * w - g) 0 with hsneg | hsnn
        · -- the whole range sits inside the transition region: uniform throughout
          have h1 := quadOuterLin_window_approx η α β θ c w 0 K j hβ le_rfl hK
          rw [sub_zero] at h1
          refine approx_mono _ _ _ ?_ h1
          linarith
        · -- the larger cut is inside: far on `[0, s]`, uniform on `[s, K]`
          have hs0 : (0:ℝ) ≤ ((α - 2 * β * w) - g) / θ := div_nonneg hsnn hθ.le
          have hsK : ((α - 2 * β * w) - g) / θ ≤ K := by
            first
            | rw [div_le_iff hθ]
            | rw [div_le_iff₀ hθ]
            linarith
          have h1 := lemma55_large_beta_high η α β θ c K w g εA j hβ hK hθ hw hg hs0 hsK hA1 hA2
          refine approx_mono _ _ _ ?_ h1
          have hm1 : quadFarErr β g K j (((α - 2 * β * w) - g) / θ) ≤ quadFarErr β g K j K :=
            quadFarErr_mono_len β g K j _ _ hβ hg hK hsK
          have hm2 : K ^ j * (4 / Real.sqrt β) * (K - ((α - 2 * β * w) - g) / θ) ≤
              K ^ j * (4 / Real.sqrt β) * K :=
            mul_le_mul_of_nonneg_left (by linarith)
              (mul_nonneg (pow_nonneg hK j) (by positivity))
          linarith
      · -- the smaller cut is inside: uniform on `[0, t]`, beneath on `[t, K]`
        have ht0 : (0:ℝ) ≤ (α + g) / θ := div_nonneg (by linarith) hθ.le
        have htK : (α + g) / θ ≤ K := by
          first
          | rw [div_le_iff hθ]
          | rw [div_le_iff₀ hθ]
          linarith
        have h1 := lemma55_large_beta_low η α β θ c K w g j hβ hK hθ hw hg ht0 htK
        refine approx_mono _ _ _ ?_ h1
        have hm1 : ((α + g) / θ) ^ j * (4 / Real.sqrt β) * ((α + g) / θ) ≤
            K ^ j * (4 / Real.sqrt β) * K :=
          uniform_term_le β K ((α + g) / θ) j hβ ht0 htK
        have hm2 : quadFarErr β g K j (K - (α + g) / θ) ≤ quadFarErr β g K j K :=
          quadFarErr_mono_len β g K j _ _ hβ hg hK (by linarith)
        linarith
    · -- both transition points beneath the range
      have h1 := quadWindow_below_approx η α β θ c K w j hβ hK g g 0 K hg hg le_rfl hK le_rfl
        (below_cond_of_left α θ g 0 K hθ hK (by rw [mul_zero]; linarith))
        (below_cond_of_left (α - 2 * β * w) θ g 0 K hθ hK (by rw [mul_zero]; linarith))
      rw [sub_zero] at h1
      refine approx_mono _ _ _ ?_ h1
      linarith
  · -- both transition points above the range
    have h1 := quadWindow_far_approx η α β θ c K w εA j hβ hK g g 0 K hg hg le_rfl hK le_rfl
      (far_cond_of_right α θ g 0 K hθ hK (by linarith))
      (far_cond_of_right (α - 2 * β * w) θ g 0 K hθ hK (by linarith))
      hA1 hA2
    rw [sub_zero] at h1
    refine approx_mono _ _ _ ?_ h1
    linarith

end ThreeTen
end DirichletDivisor
