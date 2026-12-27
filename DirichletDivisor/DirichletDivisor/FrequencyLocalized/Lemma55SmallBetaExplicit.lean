module

public import DirichletDivisor.FrequencyLocalized.YSplitClosed
public import DirichletDivisor.FrequencyLocalized.Lemma55SmallBetaValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# The explicit `y`-split and the explicit `β ≤ L` value
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- Left split point (positive slope formulas; the negative slope reflects `(α₁, θ)`). -/
noncomputable def splitLo (K1 α1 θ D : ℝ) : ℝ := max 0 (min K1 ((α1 - D) / θ))

noncomputable def splitHi (K1 α1 θ D : ℝ) : ℝ :=
  max (splitLo K1 α1 θ D) (min K1 ((α1 + D) / θ))

theorem ysplit_explicit (K1 α1 θ D : ℝ) (hK : 0 ≤ K1) (hθ : 0 < θ) (hD : 0 ≤ D) :
    ∃ lo hi : ℝ, lo = splitLo K1 α1 θ D ∧ hi = splitHi K1 α1 θ D ∧ 0 ≤ lo ∧ lo ≤ hi ∧ hi ≤ K1 ∧ hi - lo ≤ 2 * D / θ ∧
      (0 < lo → ∀ y ∈ Set.Icc (0 : ℝ) lo, D ≤ |α1 - θ * y|) ∧
      (hi < K1 → ∀ y ∈ Set.Icc hi K1, D ≤ |α1 - θ * y|) ∧
      (lo < hi → ∀ y ∈ Set.Icc lo hi, |α1 - θ * y| ≤ D) := by
  set u : ℝ := (α1 - D) / θ with hu
  set v : ℝ := (α1 + D) / θ with hv
  have hθu : θ * u = α1 - D := by rw [hu]; field_simp
  have hθv : θ * v = α1 + D := by rw [hv]; field_simp
  have huv' : v - u = 2 * D / θ := by rw [hu, hv]; field_simp; ring
  have huv : u ≤ v := by
    have h2 : 0 ≤ 2 * D / θ := by positivity
    linarith
  set lo : ℝ := max 0 (min K1 u) with hlo
  set hi : ℝ := max lo (min K1 v) with hhi
  have hlo0 : 0 ≤ lo := le_max_left _ _
  have hlohi : lo ≤ hi := le_max_left _ _
  have hhiK : hi ≤ K1 := max_le (max_le hK (min_le_left _ _)) (min_le_left _ _)
  refine ⟨lo, hi, rfl, rfl, hlo0, hlohi, hhiK, ?_, ?_, ?_, ?_⟩
  · have := ysplit_len_aux K1 u v huv
    rw [hlo, hhi]
    linarith
  · -- left window
    intro hpos y hy
    have hminpos : 0 < min K1 u := by
      rcases lt_or_ge 0 (min K1 u) with h | h
      · exact h
      · rw [hlo, max_eq_left h] at hpos
        exact absurd hpos (lt_irrefl 0)
    have hloeq : lo = min K1 u := by rw [hlo, max_eq_right hminpos.le]
    have hlou : lo ≤ u := by rw [hloeq]; exact min_le_right _ _
    have hyl : y ≤ lo := hy.2
    have hθy : θ * y ≤ α1 - D := by
      have h1 : θ * y ≤ θ * lo := mul_le_mul_of_nonneg_left hyl hθ.le
      have h2 : θ * lo ≤ θ * u := mul_le_mul_of_nonneg_left hlou hθ.le
      linarith [hθu]
    rw [abs_of_nonneg (by linarith)]
    linarith
  · -- right window
    intro hposK y hy
    have hyhi : hi ≤ y := hy.1
    have hgoal : α1 + D ≤ θ * y := by
      rcases lt_or_ge lo (min K1 v) with hc | hc
      · have hhieq : hi = min K1 v := by rw [hhi, max_eq_right hc.le]
        rcases lt_or_ge v K1 with hvk | hvk
        · have hhiv : hi = v := by rw [hhieq, min_eq_right hvk.le]
          have h1 : θ * hi ≤ θ * y := mul_le_mul_of_nonneg_left hyhi hθ.le
          rw [hhiv] at h1
          linarith [hθv]
        · exfalso
          have hmin : min K1 v = K1 := min_eq_left hvk
          rw [hhieq, hmin] at hposK
          exact absurd hposK (lt_irrefl K1)
      · have hhieq : hi = lo := by rw [hhi, max_eq_left hc]
        rcases min_le_iff.mp hc with hv' | hu'
        · exfalso
          rw [hhieq] at hposK
          linarith
        · rcases lt_or_ge 0 (min K1 u) with hmu | hmu
          · have hloeq : lo = min K1 u := by rw [hlo, max_eq_right hmu.le]
            have hlou : lo ≤ u := by rw [hloeq]; exact min_le_right _ _
            have hlv : lo = v := le_antisymm (le_trans hlou huv) hu'
            have h1 : θ * lo ≤ θ * y := by
              refine mul_le_mul_of_nonneg_left ?_ hθ.le
              rw [← hhieq]; exact hyhi
            rw [hlv] at h1
            linarith [hθv]
          · have hloz : lo = 0 := by rw [hlo, max_eq_left hmu]
            have hv0 : v ≤ 0 := by rw [hloz] at hu'; exact hu'
            have hy0 : 0 ≤ y := by
              have h2 := hyhi
              rw [hhieq, hloz] at h2
              exact h2
            have h1 : θ * v ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hθ.le hv0
            have h2 : 0 ≤ θ * y := mul_nonneg hθ.le hy0
            linarith [hθv]
    rw [abs_of_nonpos (by linarith)]
    linarith
  · -- middle window
    intro hlt y hy
    have hhieq : hi = min K1 v := by
      rcases lt_or_ge lo (min K1 v) with h | h
      · rw [hhi, max_eq_right h.le]
      · exfalso
        rw [hhi, max_eq_left h] at hlt
        exact absurd hlt (lt_irrefl lo)
    have hhiv : hi ≤ v := by rw [hhieq]; exact min_le_right _ _
    have hdown : θ * y ≤ α1 + D := by
      have h1 : θ * y ≤ θ * hi := mul_le_mul_of_nonneg_left hy.2 hθ.le
      have h2 : θ * hi ≤ θ * v := mul_le_mul_of_nonneg_left hhiv hθ.le
      linarith [hθv]
    have hlow : α1 - D ≤ θ * y := by
      rcases lt_or_ge 0 (min K1 u) with h | h
      · have hloeq : lo = min K1 u := by rw [hlo, max_eq_right h.le]
        rcases lt_or_ge u K1 with h' | h'
        · have hlou : lo = u := by rw [hloeq, min_eq_right h'.le]
          have h1 : θ * lo ≤ θ * y := mul_le_mul_of_nonneg_left hy.1 hθ.le
          rw [hlou] at h1
          linarith [hθu]
        · exfalso
          have hmin : min K1 u = K1 := min_eq_left h'
          have hle : hi ≤ lo := by rw [hloeq, hmin]; exact hhiK
          linarith
      · have hloz : lo = 0 := by rw [hlo, max_eq_left h]
        have huneg : u ≤ 0 ∨ K1 ≤ 0 := by
          rcases min_le_iff.mp h with h' | h'
          · exact Or.inr h'
          · exact Or.inl h'
        have hK1pos : 0 < K1 := by
          by_contra hcon
          push Not at hcon
          have hle : hi ≤ 0 := le_trans hhiK hcon
          rw [hloz] at hlt
          linarith
        have hu0 : u ≤ 0 := by
          rcases huneg with h' | h'
          · exact h'
          · linarith
        have hy0 : 0 ≤ y := by
          have := hy.1
          rw [hloz] at this
          exact this
        have h1 : θ * u ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hθ.le hu0
        have h2 : 0 ≤ θ * y := mul_nonneg hθ.le hy0
        linarith [hθu]
    rw [abs_le]
    constructor <;> linarith

theorem ysplit_explicit_neg (K1 α1 θ D : ℝ) (hK : 0 ≤ K1) (hθ : θ < 0) (hD : 0 ≤ D) :
    ∃ lo hi : ℝ, lo = splitLo K1 (-α1) (-θ) D ∧ hi = splitHi K1 (-α1) (-θ) D ∧ 0 ≤ lo ∧
      lo ≤ hi ∧ hi ≤ K1 ∧ hi - lo ≤ 2 * D / (-θ) ∧
      (0 < lo → ∀ y ∈ Set.Icc (0 : ℝ) lo, D ≤ |α1 - θ * y|) ∧
      (hi < K1 → ∀ y ∈ Set.Icc hi K1, D ≤ |α1 - θ * y|) ∧
      (lo < hi → ∀ y ∈ Set.Icc lo hi, |α1 - θ * y| ≤ D) := by
  have hθ' : 0 < -θ := by linarith
  obtain ⟨lo, hi, h1, h2, hlo0, hlohi, hhiK, hlen, hL, hR, hM⟩ :=
    ysplit_explicit K1 (-α1) (-θ) D hK hθ' hD
  have habs : ∀ y : ℝ, |(-α1) - (-θ) * y| = |α1 - θ * y| := by
    intro y
    rw [show (-α1) - (-θ) * y = -(α1 - θ * y) from by ring, abs_neg]
  refine ⟨lo, hi, h1, h2, hlo0, hlohi, hhiK, hlen, ?_, ?_, ?_⟩
  · intro hpos y hy
    rw [← habs y]
    exact hL hpos y hy
  · intro hlt y hy
    rw [← habs y]
    exact hR hlt y hy
  · intro hlt y hy
    rw [← habs y]
    exact hM hlt y hy

/-- The explicit split for either slope. -/
noncomputable def sLo (K1 α1 θ D : ℝ) : ℝ :=
  if 0 < θ then splitLo K1 α1 θ D else splitLo K1 (-α1) (-θ) D
noncomputable def sHi (K1 α1 θ D : ℝ) : ℝ :=
  if 0 < θ then splitHi K1 α1 θ D else splitHi K1 (-α1) (-θ) D

/-- **Lemma 5.5, `β ≤ L`, fully explicit** (value `smallBetaVal` at the explicit split). -/
theorem lemma55_small_beta_explicit (c η4 η3 η0 α1 θ β w δ K1 εA : ℝ) (j R m P T N : ℕ)
    (hθ1 : |θ| = 1) (hK : 0 ≤ K1) (hw : 0 ≤ w) (hδ1 : 1 ≤ δ) (hP : 0 < P)
    (hεA : 0 < εA) (hPK : K1 / (P : ℝ) ≤ δ)
    (hT : 4 * Real.pi * |β| * w ^ 2 ≤ (T : ℝ) + 1)
    (hN : 4 * Real.pi * (δ + 2 * |β| * w) ≤ (N : ℝ) + 1) :
    ‖(∫ y in (0:ℝ)..K1, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
        smallBetaVal c η4 η3 η0 α1 θ β w δ K1 εA (sLo K1 α1 θ (δ + 2 * |β| * w))
          (sHi K1 α1 θ (δ + 2 * |β| * w)) j R m P T N‖ ≤
      smallBetaErr α1 θ β w δ K1 εA (sLo K1 α1 θ (δ + 2 * |β| * w))
        (sHi K1 α1 θ (δ + 2 * |β| * w)) j R m P T N := by
  have hne : θ ≠ 0 := by
    intro h; rw [h, abs_zero] at hθ1; norm_num at hθ1
  have hδ0 : (0:ℝ) ≤ δ := by linarith
  have hD0 : (0:ℝ) ≤ δ + 2 * |β| * w := by
    have : (0:ℝ) ≤ 2 * |β| * w := mul_nonneg (by positivity) hw
    linarith
  rcases lt_or_gt_of_ne hne with hneg | hpos
  · obtain ⟨lo, hi, h1, h2, hlo0, hlohi, hhiK, _, hL, hR, hM⟩ :=
      ysplit_explicit_neg K1 α1 θ (δ + 2 * |β| * w) hK hneg hD0
    have e1 : sLo K1 α1 θ (δ + 2 * |β| * w) = lo := by
      rw [sLo, if_neg (not_lt.2 hneg.le), h1]
    have e2 : sHi K1 α1 θ (δ + 2 * |β| * w) = hi := by
      rw [sHi, if_neg (not_lt.2 hneg.le), h2]
    rw [e1, e2]
    exact lemma55_small_beta_value c η4 η3 η0 α1 θ β w δ K1 εA lo hi j R m P T N hθ1 hK hw hδ1 hP
      hεA hPK hT hN hlo0 hlohi hhiK hL hR hM
  · obtain ⟨lo, hi, h1, h2, hlo0, hlohi, hhiK, _, hL, hR, hM⟩ :=
      ysplit_explicit K1 α1 θ (δ + 2 * |β| * w) hK hpos hD0
    have e1 : sLo K1 α1 θ (δ + 2 * |β| * w) = lo := by
      rw [sLo, if_pos hpos, h1]
    have e2 : sHi K1 α1 θ (δ + 2 * |β| * w) = hi := by
      rw [sHi, if_pos hpos, h2]
    rw [e1, e2]
    exact lemma55_small_beta_value c η4 η3 η0 α1 θ β w δ K1 εA lo hi j R m P T N hθ1 hK hw hδ1 hP
      hεA hPK hT hN hlo0 hlohi hhiK hL hR hM

end ThreeTen
end DirichletDivisor
