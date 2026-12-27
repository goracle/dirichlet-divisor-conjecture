module

public import DirichletDivisor.FrequencyLocalized.QuadWindowCut
public import DirichletDivisor.FrequencyLocalized.Lemma55LargeSharp
public import DirichletDivisor.FrequencyLocalized.Lemma55LargeSharpNeg

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma 5.5 for `β ≥ L` on the whole range, `θ > 0`, with the value explicit
The value is piecewise (`0` on the small branches, `winVal` on the stationary/far/high branches),
with the cut `g = quadCut β θ K`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The window value `2F·z₁ − X·(2F·z₂)`. -/
noncomputable def winVal (β α w : ℝ) (z1 z2 : ℂ) : ℂ :=
  2 * fresnelInf β * z1 -
    Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ)) *
      (2 * fresnelInf β * z2)

theorem winVal_err (β α w : ℝ) (I A1 A2 V1 V2 : ℂ) (e εA : ℝ)
    (hE : ‖I - winVal β α w A1 A2‖ ≤ e) (h1 : ‖A1 - V1‖ ≤ εA) (h2 : ‖A2 - V2‖ ≤ εA) :
    ‖I - winVal β α w V1 V2‖ ≤ e + 4 * ‖fresnelInf β‖ * εA := by
  set F : ℂ := fresnelInf β with hF
  set X : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((α * w - β * w ^ 2 : ℝ) : ℂ))
    with hXdef
  have hX : ‖X‖ = 1 := by rw [hXdef]; exact phase_norm_one (α * w - β * w ^ 2)
  have hb1 : ‖2 * F * (A1 - V1)‖ ≤ 2 * ‖F‖ * εA := by
    calc ‖2 * F * (A1 - V1)‖ = 2 * ‖F‖ * ‖A1 - V1‖ := by
          rw [norm_mul, norm_mul]; norm_num
      _ ≤ 2 * ‖F‖ * εA := mul_le_mul_of_nonneg_left h1 (by positivity)
  have hb2 : ‖X * (2 * F * (A2 - V2))‖ ≤ 2 * ‖F‖ * εA := by
    calc ‖X * (2 * F * (A2 - V2))‖ = 2 * ‖F‖ * ‖A2 - V2‖ := by
          rw [norm_mul, norm_mul, norm_mul, hX]; norm_num
      _ ≤ 2 * ‖F‖ * εA := mul_le_mul_of_nonneg_left h2 (by positivity)
  unfold winVal at hE ⊢
  rw [← hF, ← hXdef] at hE ⊢
  have hdiff : I - (2 * F * V1 - X * (2 * F * V2)) =
      (I - (2 * F * A1 - X * (2 * F * A2))) +
        (2 * F * (A1 - V1) - X * (2 * F * (A2 - V2))) := by ring
  rw [hdiff]
  have hsum : ‖2 * F * (A1 - V1) - X * (2 * F * (A2 - V2))‖ ≤ 2 * ‖F‖ * εA + 2 * ‖F‖ * εA :=
    le_trans (norm_sub_le _ _) (add_le_add hb1 hb2)
  have htri := norm_add_le (I - (2 * F * A1 - X * (2 * F * A2)))
    (2 * F * (A1 - V1) - X * (2 * F * (A2 - V2)))
  linarith

/-- The far window `[a,d]`, value explicit. -/
theorem quadWindow_far_value (η α β θ c K w εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (g1 g2 a d : ℝ) (hg1 : 0 < g1) (hg2 : 0 < g2) (ha : 0 ≤ a) (had : a ≤ d) (hdK : d ≤ K)
    (hfar1 : ∀ y ∈ Set.uIcc a d, g1 ≤ α - θ * y)
    (hfar2 : ∀ y ∈ Set.uIcc a d, g2 ≤ (α - 2 * β * w) - θ * y) (V1 V2 : ℝ → ℝ → ℂ)
    (hA1 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → ‖(∫ y in p..q,
      airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y) - V1 p q‖ ≤ εA)
    (hA2 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → ‖(∫ y in p..q,
      airyPhaseTerm c (θ ^ 2 / (4 * β)) (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
        ((α - 2 * β * w) ^ 2 / (4 * β)) j y) - V2 p q‖ ≤ εA) :
    ‖(∫ y in a..d, quadOuterTermLin η α β θ c w j y) - winVal β α w (V1 a d) (V2 a d)‖ ≤
      (quadFarErr β g1 K j (d - a) + quadFarErr β g2 K j (d - a)) + 4 * ‖fresnelInf β‖ * εA :=
  winVal_err β α w _ _ _ _ _ _ εA
    (quadWindow_far_reduce η α β θ c K w j hβ hK g1 g2 a d hg1 hg2 ha had hdK hfar1 hfar2)
    (hA1 a d ha had hdK) (hA2 a d ha had hdK)

theorem norm_integral_adj_le (f : ℝ → ℂ) (hf : Continuous f) (a m b : ℝ) :
    ‖∫ y in a..b, f y‖ ≤ ‖∫ y in a..m, f y‖ + ‖∫ y in m..b, f y‖ := by
  rw [← intervalIntegral.integral_add_adjacent_intervals (hf.intervalIntegrable a m)
    (hf.intervalIntegrable m b)]
  exact norm_add_le _ _

/-- The explicit value of the `β ≥ L` evaluation (`θ > 0`), piecewise over the six branches. -/
noncomputable def lemma55LargeVal (α β θ w K g : ℝ) (V1 V2 : ℝ → ℝ → ℂ) : ℂ :=
  if α - 2 * β * w - g < θ * K then
    (if 0 < α + g then
      (if α + g < θ * K then
        (if α < 2 * β * w + g then 0
          else winVal β α w (V1 0 ((α - g) / θ)) (V2 0 (((α - 2 * β * w) - g) / θ)))
      else
        (if (α - 2 * β * w) - g < 0 then 0
          else winVal β α w (V1 0 (((α - 2 * β * w) - g) / θ)) (V2 0 (((α - 2 * β * w) - g) / θ))))
    else 0)
  else winVal β α w (V1 0 K) (V2 0 K)


/-- **Lemma 5.5, `β ≥ L`, `θ > 0`, whole range, value explicit.** -/
theorem lemma55_large_value_pos (η α β θ c K w ε εA g : ℝ) (hgdef : g = quadCut β θ K) (j : ℕ)
    (hβ : 0 < β) (hK : 0 < K) (hθ : 0 < θ) (hw : 0 ≤ w) (hε : 0 < ε) (hεA : 0 ≤ εA)
    (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|)) (V1 V2 : ℝ → ℝ → ℂ)
    (hA1 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → ‖(∫ y in p..q,
      airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y) - V1 p q‖ ≤ εA)
    (hA2 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → ‖(∫ y in p..q,
      airyPhaseTerm c (θ ^ 2 / (4 * β)) (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
        ((α - 2 * β * w) ^ 2 / (4 * β)) j y) - V2 p q‖ ≤ εA) :
    ‖(∫ y in (0 : ℝ)..K, quadOuterTermLin η α β θ c w j y) -
        lemma55LargeVal α β θ w K g V1 V2‖ ≤ lemma55LargeErr β θ K w g ε εA j := by
  obtain ⟨hg, hbud, hmain⟩ := quadWindow_pos_cut η α β θ c K w ε εA g hgdef j hβ hK hε hθ h4 hcond
    hεA V1 V2 hA1 hA2
  have hcont := quadOuterTerm_continuousLin η α β θ c w j
  have hβw : 0 ≤ 2 * β * w := mul_nonneg (mul_nonneg (by norm_num) hβ.le) hw
  have hθ0 : θ ≠ 0 := ne_of_gt hθ
  have hgap0 : (0:ℝ) ≤ (2 * β * w + 2 * g) / θ := div_nonneg (by linarith) hθ.le
  have hfarnn : 0 ≤ quadFarErr β g K j K := quadFarErr_nonneg β g K j K hβ hg hK.le hK.le
  have hunn : 0 ≤ K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / θ) :=
    mul_nonneg (mul_nonneg (pow_nonneg hK.le j) (by positivity)) hgap0
  have hepsnn : 0 ≤ 2 * (ε / K ^ 2) := by positivity
  have hAnn : 0 ≤ 4 * ‖fresnelInf β‖ * εA :=
    mul_nonneg (mul_nonneg (by norm_num) (norm_nonneg _)) hεA
  unfold lemma55LargeErr
  unfold lemma55LargeVal
  by_cases hnotfar : α - 2 * β * w - g < θ * K
  · rw [if_pos hnotfar]
    by_cases hposag : 0 < α + g
    · rw [if_pos hposag]
      by_cases hlt : α + g < θ * K
      · rw [if_pos hlt]
        by_cases hstrip : α < 2 * β * w + g
        · rw [if_pos hstrip]
          have ht0 : (0:ℝ) ≤ (α + g) / θ := div_nonneg (by linarith) hθ.le
          have htK : (α + g) / θ ≤ K := by
            rw [div_le_iff₀ hθ]; linarith
          have htlen : (α + g) / θ ≤ (2 * β * w + 2 * g) / θ := by
            have hnum : α + g ≤ 2 * β * w + 2 * g := by linarith
            gcongr
          have hb1 := quadOuterLin_window_le η α β θ c w 0 ((α + g) / θ) j hβ le_rfl ht0
          have hb2 := quadWindow_below_small η α β θ c K w j hβ hK.le g g ((α + g) / θ) K hg hg ht0
            htK le_rfl
            (below_cond_of_left α θ g ((α + g) / θ) K hθ htK (by
              have : θ * ((α + g) / θ) = α + g := by field_simp
              linarith))
            (below_cond_of_left (α - 2 * β * w) θ g ((α + g) / θ) K hθ htK (by
              have : θ * ((α + g) / θ) = α + g := by field_simp
              linarith))
          have hadj := norm_integral_adj_le _ hcont 0 ((α + g) / θ) K
          have hm1 : ((α + g) / θ) ^ j * (4 / Real.sqrt β) * ((α + g) / θ) ≤
              K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / θ) :=
            uniform_term_le_len β K ((α + g) / θ) ((2 * β * w + 2 * g) / θ) j hβ ht0 htK htlen
          have hm2 : quadFarErr β g K j (K - (α + g) / θ) ≤ quadFarErr β g K j K :=
            quadFarErr_mono_len β g K j _ _ hβ hg hK.le (by linarith)
          rw [sub_zero]
          simp only [sub_zero] at hb1
          linarith
        · rw [if_neg hstrip]
          have h2 : (0:ℝ) ≤ (α - g) / θ := div_nonneg (by linarith) hθ.le
          have h3 : (α + g) / θ ≤ K := by
            rw [div_le_iff₀ hθ]; linarith
          have h4' : (0:ℝ) ≤ ((α - 2 * β * w) - g) / θ := div_nonneg (by linarith) hθ.le
          have h5 : ((α - 2 * β * w) + g) / θ ≤ K := by
            rw [div_le_iff₀ hθ]; linarith
          have h1 := hmain 0 K le_rfl h2 h3 h4' h5 le_rfl
          unfold winVal at h1 ⊢
          linarith
      · rw [if_neg hlt]
        by_cases hsneg : (α - 2 * β * w) - g < 0
        · rw [if_pos hsneg]
          have hKlen : K ≤ (2 * β * w + 2 * g) / θ := by
            rw [le_div_iff₀ hθ]; linarith
          have h1 := quadOuterLin_window_le η α β θ c w 0 K j hβ le_rfl hK.le
          have hm1 : K ^ j * (4 / Real.sqrt β) * K ≤
              K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / θ) :=
            mul_le_mul_of_nonneg_left hKlen
              (mul_nonneg (pow_nonneg hK.le j) (by positivity))
          rw [sub_zero]
          simp only [sub_zero] at h1
          linarith
        · rw [if_neg hsneg]
          have hsnn : 0 ≤ (α - 2 * β * w) - g := not_lt.1 hsneg
          have hs0 : (0:ℝ) ≤ ((α - 2 * β * w) - g) / θ := div_nonneg hsnn hθ.le
          have hsK : ((α - 2 * β * w) - g) / θ ≤ K := by
            rw [div_le_iff₀ hθ]; linarith
          have hslen : K - ((α - 2 * β * w) - g) / θ ≤ (2 * β * w + 2 * g) / θ := by
            have hKle : K ≤ (α + g) / θ := by
              rw [le_div_iff₀ hθ]; linarith
            have hdiff : (α + g) / θ - ((α - 2 * β * w) - g) / θ =
                (2 * β * w + 2 * g) / θ := by
              field_simp
              ring
            linarith
          have hfarv := quadWindow_far_value η α β θ c K w εA j hβ hK.le g g 0
            (((α - 2 * β * w) - g) / θ) hg hg le_rfl hs0 hsK
            (far_cond_of_right α θ g 0 (((α - 2 * β * w) - g) / θ) hθ hs0 (by
              have : θ * (((α - 2 * β * w) - g) / θ) = (α - 2 * β * w) - g := by field_simp
              linarith))
            (far_cond_of_right (α - 2 * β * w) θ g 0 (((α - 2 * β * w) - g) / θ) hθ hs0 (by
              have : θ * (((α - 2 * β * w) - g) / θ) = (α - 2 * β * w) - g := by field_simp
              linarith)) V1 V2 hA1 hA2
          have hu := quadOuterLin_window_le η α β θ c w (((α - 2 * β * w) - g) / θ) K j hβ hs0 hsK
          have hadj : ‖(∫ y in (0:ℝ)..K, quadOuterTermLin η α β θ c w j y) -
              winVal β α w (V1 0 (((α - 2 * β * w) - g) / θ)) (V2 0 (((α - 2 * β * w) - g) / θ))‖ ≤
              ‖(∫ y in (0:ℝ)..(((α - 2 * β * w) - g) / θ), quadOuterTermLin η α β θ c w j y) -
                winVal β α w (V1 0 (((α - 2 * β * w) - g) / θ))
                  (V2 0 (((α - 2 * β * w) - g) / θ))‖ +
              ‖∫ y in (((α - 2 * β * w) - g) / θ)..K, quadOuterTermLin η α β θ c w j y‖ := by
            rw [← intervalIntegral.integral_add_adjacent_intervals
              (hcont.intervalIntegrable 0 (((α - 2 * β * w) - g) / θ))
              (hcont.intervalIntegrable (((α - 2 * β * w) - g) / θ) K)]
            have e : ∀ A B W : ℂ, A + B - W = (A - W) + B := by intros; ring
            rw [e]
            exact norm_add_le _ _
          have hm1 : quadFarErr β g K j (((α - 2 * β * w) - g) / θ - 0) ≤ quadFarErr β g K j K :=
            quadFarErr_mono_len β g K j _ _ hβ hg hK.le (by linarith)
          have hm2 : K ^ j * (4 / Real.sqrt β) * (K - ((α - 2 * β * w) - g) / θ) ≤
              K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / θ) :=
            mul_le_mul_of_nonneg_left hslen
              (mul_nonneg (pow_nonneg hK.le j) (by positivity))
          simp only [sub_zero] at hfarv hm1 ⊢
          linarith
    · rw [if_neg hposag]
      have hbl : α + g ≤ 0 := not_lt.1 hposag
      have h1 := quadWindow_below_small η α β θ c K w j hβ hK.le g g 0 K hg hg le_rfl hK.le le_rfl
        (below_cond_of_left α θ g 0 K hθ hK.le (by rw [mul_zero]; linarith))
        (below_cond_of_left (α - 2 * β * w) θ g 0 K hθ hK.le (by rw [mul_zero]; linarith))
      rw [sub_zero] at h1 ⊢
      linarith
  · rw [if_neg hnotfar]
    have hfar : θ * K ≤ α - 2 * β * w - g := not_lt.1 hnotfar
    have h1 := quadWindow_far_value η α β θ c K w εA j hβ hK.le g g 0 K hg hg le_rfl hK.le le_rfl
      (far_cond_of_right α θ g 0 K hθ hK.le (by linarith))
      (far_cond_of_right (α - 2 * β * w) θ g 0 K hθ hK.le (by linarith)) V1 V2 hA1 hA2
    rw [sub_zero] at h1
    linarith


/-- The explicit value for `θ < 0`. -/
noncomputable def lemma55LargeValNeg (α β θ w K g : ℝ) (V1 V2 : ℝ → ℝ → ℂ) : ℂ :=
  if α < 2 * β * w + g then
    (if θ * K < α + g then
      (if α + g < 0 then
        (if (α - 2 * β * w) - g < θ * K then 0
          else winVal β α w (V1 ((α - g) / θ) K) (V2 (((α - 2 * β * w) - g) / θ) K))
      else
        (if (α - 2 * β * w) - g < θ * K then 0
          else winVal β α w (V1 (((α - 2 * β * w) - g) / θ) K) (V2 (((α - 2 * β * w) - g) / θ) K)))
    else 0)
  else winVal β α w (V1 0 K) (V2 0 K)

/-- **Lemma 5.5, `β ≥ L`, `θ < 0`, whole range, value explicit.** -/
theorem lemma55_large_value_neg (η α β θ c K w ε εA g : ℝ) (hgdef : g = quadCut β θ K) (j : ℕ)
    (hβ : 0 < β) (hK : 0 < K) (hθ : θ < 0) (hw : 0 ≤ w) (hε : 0 < ε) (hεA : 0 ≤ εA)
    (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|)) (V1 V2 : ℝ → ℝ → ℂ)
    (hA1 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → ‖(∫ y in p..q,
      airyPhaseTerm c (θ ^ 2 / (4 * β)) ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j y) - V1 p q‖ ≤ εA)
    (hA2 : ∀ p q : ℝ, 0 ≤ p → p ≤ q → q ≤ K → ‖(∫ y in p..q,
      airyPhaseTerm c (θ ^ 2 / (4 * β)) (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
        ((α - 2 * β * w) ^ 2 / (4 * β)) j y) - V2 p q‖ ≤ εA) :
    ‖(∫ y in (0 : ℝ)..K, quadOuterTermLin η α β θ c w j y) -
        lemma55LargeValNeg α β θ w K g V1 V2‖ ≤ lemma55LargeErrNeg β θ K w g ε εA j := by
  obtain ⟨hg, hbud, hmain⟩ := quadWindow_neg_cut η α β θ c K w ε εA g hgdef j hβ hK hε hθ h4 hcond
    hεA V1 V2 hA1 hA2
  have hcont := quadOuterTerm_continuousLin η α β θ c w j
  have hβw : 0 ≤ 2 * β * w := mul_nonneg (mul_nonneg (by norm_num) hβ.le) hw
  have hθ0 : θ ≠ 0 := ne_of_lt hθ
  have hnegθ : (0:ℝ) < -θ := by linarith
  have hgap0 : (0:ℝ) ≤ (2 * β * w + 2 * g) / (-θ) := div_nonneg (by linarith) hnegθ.le
  have hfarnn : 0 ≤ quadFarErr β g K j K := quadFarErr_nonneg β g K j K hβ hg hK.le hK.le
  have hunn : 0 ≤ K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / (-θ)) :=
    mul_nonneg (mul_nonneg (pow_nonneg hK.le j) (by positivity)) hgap0
  have hepsnn : 0 ≤ 2 * (ε / K ^ 2) := by positivity
  have hAnn : 0 ≤ 4 * ‖fresnelInf β‖ * εA :=
    mul_nonneg (mul_nonneg (by norm_num) (norm_nonneg _)) hεA
  have hdiff : ((α - 2 * β * w) - g) / θ - (α + g) / θ = (2 * β * w + 2 * g) / (-θ) := by
    field_simp
    ring
  have hunifcoef : (0:ℝ) ≤ K ^ j * (4 / Real.sqrt β) :=
    mul_nonneg (pow_nonneg hK.le j) (by positivity)
  unfold lemma55LargeErrNeg lemma55LargeValNeg
  by_cases hnotfar : α < 2 * β * w + g
  · rw [if_pos hnotfar]
    by_cases hnotbelow : θ * K < α + g
    · rw [if_pos hnotbelow]
      by_cases hag : α + g < 0
      · rw [if_pos hag]
        have ht0 : (0:ℝ) ≤ (α + g) / θ := by
          have heq : (α + g) / θ = (-(α + g)) / (-θ) := by field_simp
          rw [heq]
          exact div_nonneg (by linarith) hnegθ.le
        have htK : (α + g) / θ ≤ K := by
          rw [div_le_iff_of_neg hθ]; linarith
        by_cases hsbig : (α - 2 * β * w) - g < θ * K
        · rw [if_pos hsbig]
          have hKs : K < ((α - 2 * β * w) - g) / θ := by
            rw [lt_div_iff_of_neg hθ]; linarith
          have hlen : K - (α + g) / θ ≤ (2 * β * w + 2 * g) / (-θ) := by linarith
          have hθt : θ * ((α + g) / θ) = α + g := by field_simp
          have hb1 := quadWindow_below_small η α β θ c K w j hβ hK.le g g 0 ((α + g) / θ) hg hg
            le_rfl ht0 htK
            (below_cond_of_right α θ g 0 ((α + g) / θ) hθ ht0 (by linarith))
            (below_cond_of_right (α - 2 * β * w) θ g 0 ((α + g) / θ) hθ ht0 (by linarith))
          have hb2 := quadOuterLin_window_le η α β θ c w ((α + g) / θ) K j hβ ht0 htK
          have hadj := norm_integral_adj_le _ hcont 0 ((α + g) / θ) K
          have hm1 : quadFarErr β g K j ((α + g) / θ - 0) ≤ quadFarErr β g K j K :=
            quadFarErr_mono_len β g K j _ _ hβ hg hK.le (by linarith)
          have hm2 : K ^ j * (4 / Real.sqrt β) * (K - (α + g) / θ) ≤
              K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / (-θ)) :=
            mul_le_mul_of_nonneg_left hlen hunifcoef
          simp only [sub_zero] at hb1 hm1 ⊢
          linarith
        · rw [if_neg hsbig]
          have h2 : (0:ℝ) ≤ (α + g) / θ := ht0
          have h3 : (α - g) / θ ≤ K := by
            rw [div_le_iff_of_neg hθ]; linarith
          have h4' : (0:ℝ) ≤ ((α - 2 * β * w) + g) / θ := by
            have heq : ((α - 2 * β * w) + g) / θ = (-((α - 2 * β * w) + g)) / (-θ) := by
              field_simp
            rw [heq]
            exact div_nonneg (by linarith) hnegθ.le
          have h5 : ((α - 2 * β * w) - g) / θ ≤ K := by
            rw [div_le_iff_of_neg hθ]; linarith
          have h1 := hmain 0 K le_rfl h2 h3 h4' h5 le_rfl
          unfold winVal at h1 ⊢
          linarith
      · rw [if_neg hag]
        have hag' : 0 ≤ α + g := not_lt.1 hag
        by_cases hsbig : (α - 2 * β * w) - g < θ * K
        · rw [if_pos hsbig]
          have hKs : K < ((α - 2 * β * w) - g) / θ := by
            rw [lt_div_iff_of_neg hθ]; linarith
          have hKlen : K ≤ (2 * β * w + 2 * g) / (-θ) := by
            have htneg : (α + g) / θ ≤ 0 := by
              have heq : (α + g) / θ = -((α + g) / (-θ)) := by field_simp
              rw [heq]
              have hq : (0:ℝ) ≤ (α + g) / (-θ) := div_nonneg hag' hnegθ.le
              linarith
            linarith
          have h1 := quadOuterLin_window_le η α β θ c w 0 K j hβ le_rfl hK.le
          have hm1 : K ^ j * (4 / Real.sqrt β) * K ≤
              K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / (-θ)) :=
            mul_le_mul_of_nonneg_left hKlen hunifcoef
          rw [sub_zero]
          simp only [sub_zero] at h1
          linarith
        · rw [if_neg hsbig]
          have hs0 : (0:ℝ) ≤ ((α - 2 * β * w) - g) / θ := by
            have heq : ((α - 2 * β * w) - g) / θ = (-((α - 2 * β * w) - g)) / (-θ) := by
              field_simp
            rw [heq]
            exact div_nonneg (by linarith) hnegθ.le
          have hsK' : ((α - 2 * β * w) - g) / θ ≤ K := by
            rw [div_le_iff_of_neg hθ]; linarith
          have htneg : (α + g) / θ ≤ 0 := by
            have heq : (α + g) / θ = -((α + g) / (-θ)) := by field_simp
            rw [heq]
            have hq : (0:ℝ) ≤ (α + g) / (-θ) := div_nonneg hag' hnegθ.le
            linarith
          have hslen : ((α - 2 * β * w) - g) / θ ≤ (2 * β * w + 2 * g) / (-θ) := by linarith
          have hfv := quadWindow_far_value η α β θ c K w εA j hβ hK.le g g
            (((α - 2 * β * w) - g) / θ) K hg hg hs0 hsK' le_rfl
            (far_cond_of_left α θ g (((α - 2 * β * w) - g) / θ) K hθ hsK' (by
              have : θ * (((α - 2 * β * w) - g) / θ) = (α - 2 * β * w) - g := by field_simp
              linarith))
            (far_cond_of_left (α - 2 * β * w) θ g (((α - 2 * β * w) - g) / θ) K hθ hsK' (by
              have : θ * (((α - 2 * β * w) - g) / θ) = (α - 2 * β * w) - g := by field_simp
              linarith)) V1 V2 hA1 hA2
          have hu := quadOuterLin_window_le η α β θ c w 0 (((α - 2 * β * w) - g) / θ) j hβ le_rfl hs0
          have hadj : ‖(∫ y in (0:ℝ)..K, quadOuterTermLin η α β θ c w j y) -
              winVal β α w (V1 (((α - 2 * β * w) - g) / θ) K)
                (V2 (((α - 2 * β * w) - g) / θ) K)‖ ≤
              ‖∫ y in (0:ℝ)..(((α - 2 * β * w) - g) / θ), quadOuterTermLin η α β θ c w j y‖ +
              ‖(∫ y in (((α - 2 * β * w) - g) / θ)..K, quadOuterTermLin η α β θ c w j y) -
                winVal β α w (V1 (((α - 2 * β * w) - g) / θ) K)
                  (V2 (((α - 2 * β * w) - g) / θ) K)‖ := by
            rw [← intervalIntegral.integral_add_adjacent_intervals
              (hcont.intervalIntegrable 0 (((α - 2 * β * w) - g) / θ))
              (hcont.intervalIntegrable (((α - 2 * β * w) - g) / θ) K)]
            have e : ∀ A B W : ℂ, A + B - W = A + (B - W) := by intros; ring
            rw [e]
            exact norm_add_le _ _
          have hm1 : (((α - 2 * β * w) - g) / θ) ^ j * (4 / Real.sqrt β) *
              (((α - 2 * β * w) - g) / θ) ≤
                K ^ j * (4 / Real.sqrt β) * ((2 * β * w + 2 * g) / (-θ)) :=
            uniform_term_le_len β K (((α - 2 * β * w) - g) / θ)
              ((2 * β * w + 2 * g) / (-θ)) j hβ hs0 hsK' hslen
          have hm2 : quadFarErr β g K j (K - ((α - 2 * β * w) - g) / θ) ≤
              quadFarErr β g K j K :=
            quadFarErr_mono_len β g K j _ _ hβ hg hK.le (by linarith)
          simp only [sub_zero] at hu
          linarith
    · rw [if_neg hnotbelow]
      have hbel : α + g ≤ θ * K := not_lt.1 hnotbelow
      have h1 := quadWindow_below_small η α β θ c K w j hβ hK.le g g 0 K hg hg le_rfl hK.le le_rfl
        (below_cond_of_right α θ g 0 K hθ hK.le (by linarith))
        (below_cond_of_right (α - 2 * β * w) θ g 0 K hθ hK.le (by linarith))
      rw [sub_zero] at h1 ⊢
      linarith
  · rw [if_neg hnotfar]
    have hfar : 2 * β * w + g ≤ α := not_lt.1 hnotfar
    have h1 := quadWindow_far_value η α β θ c K w εA j hβ hK.le g g 0 K hg hg le_rfl hK.le le_rfl
      (far_cond_of_left α θ g 0 K hθ hK.le (by rw [mul_zero]; linarith))
      (far_cond_of_left (α - 2 * β * w) θ g 0 K hθ hK.le (by rw [mul_zero]; linarith)) V1 V2 hA1 hA2
    rw [sub_zero] at h1
    linarith

end ThreeTen
end DirichletDivisor
