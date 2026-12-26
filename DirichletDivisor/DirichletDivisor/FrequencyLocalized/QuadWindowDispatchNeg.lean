module

public import DirichletDivisor.FrequencyLocalized.QuadWindowDispatch

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `β ≥ L` dispatcher for a negative slope

Unlike the `β ≤ L` case, this one is *not* a reflection of the positive-slope case.  There the only
thing that mattered was `|α₁ - θy|`, which is invariant under `(α₁, θ) ↦ (-α₁, -θ)`; here the
reduction turns on the *sign* of `α - θy` — whether the inner Fresnel integral is near its half-line
value or near zero — and that sign is exactly what the reflection flips.  So the negative-slope
range needs its own analysis.

What does carry over is everything that is sign-agnostic, which is most of it:
`quadWindow_far_reduce`, `quadWindow_far_approx`, `quadWindow_below_small` and
`quadWindow_below_approx` take pointwise pole conditions and never mention `θ`'s sign, so they
serve both cases unchanged.  What must be mirrored is only:

* the endpoint lemmas — for `θ < 0` the pole `α - θy` *increases* in `y`, so far is decided by the
  left endpoint and beneath by the right, the opposite of `far_cond_of_right` / `below_cond_of_left`;
* the two boundary splits — the pieces come in the opposite order, beneath-then-uniform and
  uniform-then-far.

The common error bound is the same expression as in the positive case, so the two dispatchers have
identical conclusions and differ only in the hypothesis on `θ`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Mirrored endpoint conditions -/

/-- Far throughout `[a, d]` for `θ < 0`, from the *left* endpoint. -/
theorem far_cond_of_left (α θ g a d : ℝ) (hθ : θ < 0) (had : a ≤ d) (h : θ * a + g ≤ α) :
    ∀ y ∈ Set.uIcc a d, g ≤ α - θ * y := by
  intro y hy
  rw [Set.uIcc_of_le had] at hy
  have h1 : a ≤ y := hy.1
  have hkey : 0 ≤ (-θ) * (y - a) := mul_nonneg (by linarith) (by linarith)
  have hexp : (-θ) * (y - a) = θ * a - θ * y := by ring
  linarith

/-- Beneath throughout `[a, d]` for `θ < 0`, from the *right* endpoint. -/
theorem below_cond_of_right (α θ g a d : ℝ) (hθ : θ < 0) (had : a ≤ d) (h : α + g ≤ θ * d) :
    ∀ y ∈ Set.uIcc a d, α - θ * y ≤ -g := by
  intro y hy
  rw [Set.uIcc_of_le had] at hy
  have h2 : y ≤ d := hy.2
  have hkey : 0 ≤ (-θ) * (d - y) := mul_nonneg (by linarith) (by linarith)
  have hexp : (-θ) * (d - y) = θ * y - θ * d := by ring
  linarith

/-! ## The two boundary ranges, mirrored -/

/-- **Transition near `0` for `θ < 0`.**  Beneath on `[0, t]`, uniform on `[t, K]` — the opposite
order to the positive case, since the pole increases with `y`. -/
theorem lemma55_large_beta_low_neg (η : ℝ) (α β θ c K w g : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hθ : θ < 0) (hw : 0 ≤ w) (hg : 0 < g)
    (ht0 : 0 ≤ (α + g) / θ) (htK : (α + g) / θ ≤ K) :
    ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
      (quadFarErr β g K j ((α + g) / θ) + quadFarErr β g K j ((α + g) / θ)) +
        K ^ j * (4 / Real.sqrt β) * (K - (α + g) / θ) := by
  have hβw : 0 ≤ 2 * β * w := mul_nonneg (mul_nonneg (by norm_num) hβ.le) hw
  have hθ0 : θ ≠ 0 := ne_of_lt hθ
  have hθt : θ * ((α + g) / θ) = α + g := by field_simp
  have hbelow : ∃ v : ℂ,
      ‖(∫ y in (0:ℝ)..(α + g) / θ, quadOuterTermLin η α β θ c w j y) - v‖ ≤
        quadFarErr β g K j ((α + g) / θ - 0) + quadFarErr β g K j ((α + g) / θ - 0) :=
    quadWindow_below_approx η α β θ c K w j hβ hK g g 0 ((α + g) / θ) hg hg le_rfl ht0 htK
      (below_cond_of_right α θ g 0 ((α + g) / θ) hθ ht0 (by linarith))
      (below_cond_of_right (α - 2 * β * w) θ g 0 ((α + g) / θ) hθ ht0 (by linarith))
  rw [sub_zero] at hbelow
  have hunif : ∃ v : ℂ,
      ‖(∫ y in (α + g) / θ..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
        K ^ j * (4 / Real.sqrt β) * (K - (α + g) / θ) :=
    quadOuterLin_window_approx η α β θ c w ((α + g) / θ) K j hβ ht0 htK
  have hint1 : IntervalIntegrable (quadOuterTermLin η α β θ c w j) MeasureTheory.volume
      0 ((α + g) / θ) :=
    (quadOuterTerm_continuousLin η α β θ c w j).intervalIntegrable 0 ((α + g) / θ)
  have hint2 : IntervalIntegrable (quadOuterTermLin η α β θ c w j) MeasureTheory.volume
      ((α + g) / θ) K :=
    (quadOuterTerm_continuousLin η α β θ c w j).intervalIntegrable ((α + g) / θ) K
  exact approx_two_adjacent (quadOuterTermLin η α β θ c w j) 0 ((α + g) / θ) K
    _ _ hint1 hint2 hbelow hunif

/-- **Transition near `K` for `θ < 0`.**  Uniform on `[0, s]`, far on `[s, K]`. -/
theorem lemma55_large_beta_high_neg (η : ℝ) (α β θ c K w g εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hθ : θ < 0) (hw : 0 ≤ w) (hg : 0 < g)
    (hs0 : 0 ≤ ((α - 2 * β * w) - g) / θ) (hsK : ((α - 2 * β * w) - g) / θ ≤ K)
    (hA1 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j p q εA)
    (hA2 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) j p q εA) :
    ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
      (((α - 2 * β * w) - g) / θ) ^ j * (4 / Real.sqrt β) * (((α - 2 * β * w) - g) / θ) +
        ((quadFarErr β g K j (K - ((α - 2 * β * w) - g) / θ) +
            quadFarErr β g K j (K - ((α - 2 * β * w) - g) / θ)) + 4 * ‖fresnelInf β‖ * εA) := by
  have hβw : 0 ≤ 2 * β * w := mul_nonneg (mul_nonneg (by norm_num) hβ.le) hw
  have hθ0 : θ ≠ 0 := ne_of_lt hθ
  have hθs : θ * (((α - 2 * β * w) - g) / θ) = (α - 2 * β * w) - g := by field_simp
  have hunif : ∃ v : ℂ,
      ‖(∫ y in (0:ℝ)..((α - 2 * β * w) - g) / θ, quadOuterTermLin η α β θ c w j y) - v‖ ≤
        (((α - 2 * β * w) - g) / θ) ^ j * (4 / Real.sqrt β) *
          (((α - 2 * β * w) - g) / θ - 0) :=
    quadOuterLin_window_approx η α β θ c w 0 (((α - 2 * β * w) - g) / θ) j hβ le_rfl hs0
  rw [sub_zero] at hunif
  have hfar : ∃ v : ℂ,
      ‖(∫ y in ((α - 2 * β * w) - g) / θ..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
        (quadFarErr β g K j (K - ((α - 2 * β * w) - g) / θ) +
          quadFarErr β g K j (K - ((α - 2 * β * w) - g) / θ)) + 4 * ‖fresnelInf β‖ * εA :=
    quadWindow_far_approx η α β θ c K w εA j hβ hK g g (((α - 2 * β * w) - g) / θ) K hg hg
      hs0 hsK le_rfl
      (far_cond_of_left α θ g (((α - 2 * β * w) - g) / θ) K hθ hsK (by linarith))
      (far_cond_of_left (α - 2 * β * w) θ g (((α - 2 * β * w) - g) / θ) K hθ hsK (by linarith))
      hA1 hA2
  have hint1 : IntervalIntegrable (quadOuterTermLin η α β θ c w j) MeasureTheory.volume
      0 (((α - 2 * β * w) - g) / θ) :=
    (quadOuterTerm_continuousLin η α β θ c w j).intervalIntegrable 0
      (((α - 2 * β * w) - g) / θ)
  have hint2 : IntervalIntegrable (quadOuterTermLin η α β θ c w j) MeasureTheory.volume
      (((α - 2 * β * w) - g) / θ) K :=
    (quadOuterTerm_continuousLin η α β θ c w j).intervalIntegrable
      (((α - 2 * β * w) - g) / θ) K
  exact approx_two_adjacent (quadOuterTermLin η α β θ c w j) 0
    (((α - 2 * β * w) - g) / θ) K _ _ hint1 hint2 hunif hfar

/-! ## The dispatcher -/

/-- **Lemma 5.5 for `β ≥ L`, negative slope, over the whole range.**  Same conclusion as
`lemma55_large_beta_dispatch`; only the hypothesis on `θ` differs. -/
theorem lemma55_large_beta_dispatch_neg (η : ℝ) (α β θ c K w g εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hθ : θ < 0) (hw : 0 ≤ w) (hg : 0 < g) (hεA : 0 ≤ εA)
    (hA1 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j p q εA)
    (hA2 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) j p q εA) :
    ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
      2 * quadFarErr β g K j K + K ^ j * (4 / Real.sqrt β) * K +
        4 * ‖fresnelInf β‖ * εA := by
  have hβw : 0 ≤ 2 * β * w := mul_nonneg (mul_nonneg (by norm_num) hβ.le) hw
  have hθ0 : θ ≠ 0 := ne_of_lt hθ
  have hcomm : θ * K = K * θ := mul_comm θ K
  have hfarnn : 0 ≤ quadFarErr β g K j K := quadFarErr_nonneg β g K j K hβ hg hK hK
  have hunn : 0 ≤ K ^ j * (4 / Real.sqrt β) * K :=
    mul_nonneg (mul_nonneg (pow_nonneg hK j) (by positivity)) hK
  have hεnn : 0 ≤ 4 * ‖fresnelInf β‖ * εA :=
    mul_nonneg (mul_nonneg (by norm_num) (norm_nonneg _)) hεA
  rcases lt_or_ge α (2 * β * w + g) with hnotfar | hfar
  · rcases lt_or_ge (θ * K) (α + g) with hnotbelow | hbelow
    · rcases lt_or_ge 0 (α + g) with hposag | hnegag
      · -- the beneath cut is negative, so work from the far cut
        rcases lt_or_ge (α - 2 * β * w - g) (θ * K) with huni | hsK'
        · -- the transition region covers the range: uniform throughout
          have h1 := quadOuterLin_window_approx η α β θ c w 0 K j hβ le_rfl hK
          rw [sub_zero] at h1
          refine approx_mono _ _ _ ?_ h1
          linarith
        · -- the far cut is inside: uniform on `[0, s]`, far on `[s, K]`
          have hs0 : (0:ℝ) ≤ ((α - 2 * β * w) - g) / θ := by
            have h1 : (0:ℝ) ≤ -((α - 2 * β * w) - g) := by linarith
            have h2 : (0:ℝ) < -θ := by linarith
            have heq : ((α - 2 * β * w) - g) / θ = (-((α - 2 * β * w) - g)) / (-θ) := by
              field_simp
            rw [heq]
            exact div_nonneg h1 h2.le
          have hsK : ((α - 2 * β * w) - g) / θ ≤ K := by
            first
            | rw [div_le_iff_of_neg hθ]
            | rw [div_le_iff_of_neg' hθ]
            linarith
          have h1 := lemma55_large_beta_high_neg η α β θ c K w g εA j hβ hK hθ hw hg hs0 hsK
            hA1 hA2
          refine approx_mono _ _ _ ?_ h1
          have hm1 : (((α - 2 * β * w) - g) / θ) ^ j * (4 / Real.sqrt β) *
              (((α - 2 * β * w) - g) / θ) ≤ K ^ j * (4 / Real.sqrt β) * K :=
            uniform_term_le β K (((α - 2 * β * w) - g) / θ) j hβ hs0 hsK
          have hm2 : quadFarErr β g K j (K - ((α - 2 * β * w) - g) / θ) ≤
              quadFarErr β g K j K :=
            quadFarErr_mono_len β g K j _ _ hβ hg hK (by linarith)
          linarith
      · -- the beneath cut is inside: beneath on `[0, t]`, uniform on `[t, K]`
        have ht0 : (0:ℝ) ≤ (α + g) / θ := by
          have h1 : (0:ℝ) ≤ -(α + g) := by linarith
          have h2 : (0:ℝ) < -θ := by linarith
          have heq : (α + g) / θ = (-(α + g)) / (-θ) := by field_simp
          rw [heq]
          exact div_nonneg h1 h2.le
        have htK : (α + g) / θ ≤ K := by
          first
          | rw [div_le_iff_of_neg hθ]
          | rw [div_le_iff_of_neg' hθ]
          linarith
        have h1 := lemma55_large_beta_low_neg η α β θ c K w g j hβ hK hθ hw hg ht0 htK
        refine approx_mono _ _ _ ?_ h1
        have hm1 : quadFarErr β g K j ((α + g) / θ) ≤ quadFarErr β g K j K :=
          quadFarErr_mono_len β g K j _ _ hβ hg hK htK
        have hm2 : K ^ j * (4 / Real.sqrt β) * (K - (α + g) / θ) ≤
            K ^ j * (4 / Real.sqrt β) * K :=
          mul_le_mul_of_nonneg_left (by linarith)
            (mul_nonneg (pow_nonneg hK j) (by positivity))
        linarith
    · -- beneath throughout
      have h1 := quadWindow_below_approx η α β θ c K w j hβ hK g g 0 K hg hg le_rfl hK le_rfl
        (below_cond_of_right α θ g 0 K hθ hK (by linarith))
        (below_cond_of_right (α - 2 * β * w) θ g 0 K hθ hK (by linarith))
      rw [sub_zero] at h1
      refine approx_mono _ _ _ ?_ h1
      linarith
  · -- far throughout
    have h1 := quadWindow_far_approx η α β θ c K w εA j hβ hK g g 0 K hg hg le_rfl hK le_rfl
      (far_cond_of_left α θ g 0 K hθ hK (by rw [mul_zero]; linarith))
      (far_cond_of_left (α - 2 * β * w) θ g 0 K hθ hK (by rw [mul_zero]; linarith))
      hA1 hA2
    rw [sub_zero] at h1
    refine approx_mono _ _ _ ?_ h1
    linarith

end ThreeTen
end DirichletDivisor
