module

public import DirichletDivisor.FrequencyLocalized.Lemma55SmallBeta
public import DirichletDivisor.FrequencyLocalized.QuadI1RegionValue
public import DirichletDivisor.FrequencyLocalized.AiryI2Value

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma 5.5 for `β ≤ L`, explicit value
Given the split `lo ≤ hi`: far windows by `quad_I1_region_value`, the near window by
`quad_I2_region_value`; a collapsed window contributes value `0` and error `0`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem win_or_zero (f : ℝ → ℂ) (a b : ℝ) (hab : a ≤ b) (V : ℂ) (e : ℝ)
    (h : a < b → ‖(∫ y in a..b, f y) - V‖ ≤ e) :
    ‖(∫ y in a..b, f y) - (if a < b then V else 0)‖ ≤ (if a < b then e else 0) := by
  by_cases hlt : a < b
  · rw [if_pos hlt, if_pos hlt]; exact h hlt
  · have : a = b := le_antisymm hab (not_lt.1 hlt)
    subst this
    simp [hlt]

/-- Explicit value of the `I₁` partition of `[A, B]`. -/
noncomputable def i1RegionVal (c η4 η3 η0 α1 θ β w : ℝ) (j R m P : ℕ) (A B εA : ℝ) : ℂ :=
  ∑ k ∈ Finset.range P, quadI1WinVal c η4 η3 η0 α1 θ β w (uniformCentre A B P k)
    (uniformNode A B P k) (uniformNode A B P (k + 1)) j R m εA

/-- Its error ledger (Taylor truncation plus Airy substitution). -/
noncomputable def i1RegionErrV (α1 θ β w δ : ℝ) (j R m P : ℕ) (A B εA : ℝ) : ℝ :=
  ∑ k ∈ Finset.range P,
    (i1WindowErr α1 θ β w δ (((B - A) / (P : ℝ)) / 2) (max |A| |B|)
        (uniformCentre A B P k) j R m ((B - A) / (P : ℝ)) +
      quadI1WinValErr β α1 θ w (uniformCentre A B P k) j R m εA)

/-- Ledger of the near window. -/
noncomputable def i2NearErrV (β w α1 θ K1 ρ εA : ℝ) (j T N : ℕ) (len : ℝ) : ℝ :=
  (K1 ^ j * i2XErr β w ρ T N) * len + i2AiryMass β w α1 (-θ) T N εA

/-- **The explicit `β ≤ L` value, given a split.** -/
noncomputable def smallBetaVal (c η4 η3 η0 α1 θ β w δ K1 εA lo hi : ℝ) (j R m P T N : ℕ) : ℂ :=
  (if 0 < lo then i1RegionVal c η4 η3 η0 α1 θ β w j R m P 0 lo εA else 0) +
  (if lo < hi then i2AiryPV c η4 η3 η0 lo hi j β w α1 (-θ) T N εA else 0) +
  (if hi < K1 then i1RegionVal c η4 η3 η0 α1 θ β w j R m P hi K1 εA else 0)

noncomputable def smallBetaErr (α1 θ β w δ K1 εA lo hi : ℝ) (j R m P T N : ℕ) : ℝ :=
  (if 0 < lo then i1RegionErrV α1 θ β w δ j R m P 0 lo εA else 0) +
  (if lo < hi then i2NearErrV β w α1 θ K1 (δ + 2 * |β| * w) εA j T N (hi - lo) else 0) +
  (if hi < K1 then i1RegionErrV α1 θ β w δ j R m P hi K1 εA else 0)

theorem lemma55_small_beta_value (c η4 η3 η0 α1 θ β w δ K1 εA lo hi : ℝ) (j R m P T N : ℕ)
    (hθ1 : |θ| = 1) (hK : 0 ≤ K1) (hw : 0 ≤ w) (hδ1 : 1 ≤ δ) (hP : 0 < P)
    (hεA : 0 < εA) (hPK : K1 / (P : ℝ) ≤ δ)
    (hT : 4 * Real.pi * |β| * w ^ 2 ≤ (T : ℝ) + 1)
    (hN : 4 * Real.pi * (δ + 2 * |β| * w) ≤ (N : ℝ) + 1)
    (hlo0 : 0 ≤ lo) (hlohi : lo ≤ hi) (hhiK : hi ≤ K1)
    (hL : 0 < lo → ∀ y ∈ Set.Icc (0 : ℝ) lo, δ + 2 * |β| * w ≤ |α1 - θ * y|)
    (hRt : hi < K1 → ∀ y ∈ Set.Icc hi K1, δ + 2 * |β| * w ≤ |α1 - θ * y|)
    (hM : lo < hi → ∀ y ∈ Set.Icc lo hi, |α1 - θ * y| ≤ δ + 2 * |β| * w) :
    ‖(∫ y in (0:ℝ)..K1, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
        smallBetaVal c η4 η3 η0 α1 θ β w δ K1 εA lo hi j R m P T N‖ ≤
      smallBetaErr α1 θ β w δ K1 εA lo hi j R m P T N := by
  have hδ0 : (0:ℝ) ≤ δ := by linarith
  have hPpos : (0:ℝ) < (P : ℝ) := by exact_mod_cast hP
  have hKP : K1 ≤ δ * (P : ℝ) := (div_le_iff₀ hPpos).mp hPK
  have hleft := win_or_zero _ 0 lo hlo0
    (i1RegionVal c η4 η3 η0 α1 θ β w j R m P 0 lo εA) (i1RegionErrV α1 θ β w δ j R m P 0 lo εA)
    (fun hpos => by
      have hh : (lo - 0) / (P : ℝ) ≤ δ := by
        rw [div_le_iff₀ hPpos]; linarith
      exact quad_I1_region_value c η4 η3 η0 α1 θ β w δ 0 lo j R m P hθ1 hlo0 hw hδ1 hP (hL hpos)
        hh εA hεA)
  have hright := win_or_zero _ hi K1 hhiK
    (i1RegionVal c η4 η3 η0 α1 θ β w j R m P hi K1 εA) (i1RegionErrV α1 θ β w δ j R m P hi K1 εA)
    (fun hpos => by
      have hh : (K1 - hi) / (P : ℝ) ≤ δ := by
        rw [div_le_iff₀ hPpos]; linarith
      exact quad_I1_region_value c η4 η3 η0 α1 θ β w δ hi K1 j R m P hθ1 hhiK hw hδ1 hP (hRt hpos)
        hh εA hεA)
  have hmid := win_or_zero _ lo hi hlohi
    (i2AiryPV c η4 η3 η0 lo hi j β w α1 (-θ) T N εA)
    (i2NearErrV β w α1 θ K1 (δ + 2 * |β| * w) εA j T N (hi - lo))
    (fun hlt => by
      have hY : ∀ y ∈ Set.Icc lo hi, |y| ≤ K1 := by
        intro y hy
        rw [abs_of_nonneg (by linarith [hy.1])]
        linarith [hy.2]
      have hρ : ∀ y ∈ Set.Icc lo hi, |α1 + (-θ) * y| ≤ δ + 2 * |β| * w := by
        intro y hy
        rw [show α1 + (-θ) * y = α1 - θ * y from by ring]
        exact hM hlt y hy
      have h := quad_I2_region_value c η4 η3 η0 β w α1 (-θ) lo hi K1 (δ + 2 * |β| * w) εA j T N
        hlo0 hlohi hw hY hρ hT hN hεA
      have hcongr : (∫ y in lo..hi, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 + (-θ) * y) β (x : ℂ)) =
          (∫ y in lo..hi, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) := by
        refine intervalIntegral.integral_congr (fun y _ => ?_)
        rw [show α1 + (-θ) * y = α1 - θ * y from by ring]
      rw [hcongr] at h
      exact h)
  have i1 := quad_I1_hi1 c η4 η3 η0 α1 θ β w 0 lo j
  have i2 := quad_I1_hi1 c η4 η3 η0 α1 θ β w lo hi j
  have i3 := quad_I1_hi1 c η4 η3 η0 α1 θ β w hi K1 j
  rw [← intervalIntegral.integral_add_adjacent_intervals (i1.trans i2) i3,
    ← intervalIntegral.integral_add_adjacent_intervals i1 i2]
  unfold smallBetaVal smallBetaErr
  have e : ∀ A B C A' B' C' : ℂ, (A + B + C) - (A' + B' + C') = (A - A') + (B - B') + (C - C') := by
    intros; ring
  rw [e]
  exact ((norm_add_le _ _).trans (add_le_add ((norm_add_le _ _).trans (add_le_add hleft hmid)) le_rfl)).trans
    (by linarith [hright])

end ThreeTen
end DirichletDivisor
