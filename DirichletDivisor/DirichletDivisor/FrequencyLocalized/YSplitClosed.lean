module

public import DirichletDivisor.FrequencyLocalized.CubicYSplit

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `y`-split with closed-interval bounds

`ysplit_exists` states the `I₁` bound for `y < lo` or `hi < y`.  The region evaluators need it on the
*closed* windows `[0, lo]`, `[hi, K₁]` and `[lo, hi]`.  The non-strict bounds do hold there, but only
when the window is non-degenerate: for `α₁ < D` the left window collapses to `{0}` and the bound
fails at that point (and likewise on the right for `K₁ ≤ (α₁+D)/θ`, and in the middle for
`α₁ < -D`).  Each degenerate case is a single point, where the integral vanishes, so the conditional
form is what the three-piece assembly needs.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem ysplit_closed (K1 α1 θ D : ℝ) (hK : 0 ≤ K1) (hθ : 0 < θ) (hD : 0 ≤ D) :
    ∃ lo hi : ℝ, 0 ≤ lo ∧ lo ≤ hi ∧ hi ≤ K1 ∧ hi - lo ≤ 2 * D / θ ∧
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
  refine ⟨lo, hi, hlo0, hlohi, hhiK, ?_, ?_, ?_, ?_⟩
  · have := ysplit_len_aux K1 u v huv
    rw [hlo, hhi]
    linarith
  · -- left window
    intro hpos y hy
    have hminpos : 0 < min K1 u := by
      rcases le_or_lt (min K1 u) 0 with h | h
      · rw [hlo, max_eq_left h] at hpos
        exact absurd hpos (lt_irrefl 0)
      · exact h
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
    have hhieq : hi = min K1 v := by
      rcases le_or_lt (min K1 v) lo with h | h
      · exfalso
        rw [hhi, max_eq_left h] at hposK
        have : lo ≤ min K1 v := by
          rw [hlo]
          refine max_le ?_ ?_
          · exact le_min hK (by linarith [hθv, hθu, huv])
          · exact min_le_min (le_refl K1) huv
        linarith
      · rw [hhi, max_eq_right h.le]
    have hhiv : hi ≤ v := by rw [hhieq]; exact min_le_right _ _
    have hhiK1 : min K1 v < K1 := by rw [← hhieq]; exact hposK
    have hvK : v < K1 ∨ K1 < K1 := by
      rcases min_lt_iff.mp hhiK1 with h | h
      · exact Or.inr h
      · exact Or.inl h
    have hvlt : v < K1 := by
      rcases hvK with h | h
      · exact h
      · exact absurd h (lt_irrefl K1)
    have hhieqv : hi = v := by
      rw [hhieq]
      exact min_eq_right hvlt.le
    have hyh : hi ≤ y := hy.1
    have hθy : α1 + D ≤ θ * y := by
      have h1 : θ * hi ≤ θ * y := mul_le_mul_of_nonneg_left hyh hθ.le
      rw [hhieqv] at h1
      linarith [hθv]
    rw [abs_of_nonpos (by linarith)]
    linarith
  · -- middle window
    intro hlt y hy
    have hhieq : hi = min K1 v := by
      rcases le_or_lt (min K1 v) lo with h | h
      · exfalso
        rw [hhi, max_eq_left h] at hlt
        exact absurd hlt (lt_irrefl lo)
      · rw [hhi, max_eq_right h.le]
    have hhiv : hi ≤ v := by rw [hhieq]; exact min_le_right _ _
    have hup : α1 - D ≤ θ * y := by
      have h1 : θ * y ≤ θ * hi := mul_le_mul_of_nonneg_left hy.2 hθ.le
      have h2 : θ * hi ≤ θ * v := mul_le_mul_of_nonneg_left hhiv hθ.le
      linarith [hθv]
    have hdown : θ * y ≤ α1 + D := by
      have h1 : θ * y ≤ θ * hi := mul_le_mul_of_nonneg_left hy.2 hθ.le
      have h2 : θ * hi ≤ θ * v := mul_le_mul_of_nonneg_left hhiv hθ.le
      linarith [hθv]
    have hlow : α1 - D ≤ θ * y := by
      rcases le_or_lt (min K1 u) 0 with h | h
      · have hloz : lo = 0 := by rw [hlo, max_eq_left h]
        have hu0 : u ≤ 0 ∨ K1 ≤ 0 := by
          rcases min_le_iff.mp h with h' | h'
          · exact Or.inr h'
          · exact Or.inl h'
        have hK1pos : 0 < K1 := by
          rcases hu0 with _ | hK0
          · by_contra hcon
            push Not at hcon
            have : hi ≤ 0 := le_trans hhiK hcon
            rw [hloz] at hlt
            linarith
          · by_contra hcon
            push Not at hcon
            have : hi ≤ 0 := le_trans hhiK hcon
            rw [hloz] at hlt
            linarith
        have huneg : u ≤ 0 := by
          rcases hu0 with h' | h'
          · exact h'
          · linarith
        have hy0 : 0 ≤ y := by rw [← hloz]; exact hy.1
        have : θ * u ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hθ.le huneg
        have hα : α1 - D ≤ 0 := by linarith [hθu]
        have : 0 ≤ θ * y := mul_nonneg hθ.le hy0
        linarith
      · have hloeq : lo = min K1 u := by rw [hlo, max_eq_right h.le]
        have hlou : lo ≤ u ∨ lo = K1 := by
          rw [hloeq]
          rcases le_or_lt K1 u with h' | h'
          · exact Or.inr (min_eq_left h')
          · exact Or.inl (min_le_right _ _)
        rcases hlou with h' | h'
        · have h1 : θ * lo ≤ θ * u := mul_le_mul_of_nonneg_left h' hθ.le
          have h2 : θ * lo ≤ θ * y := mul_le_mul_of_nonneg_left hy.1 hθ.le
          have h3 : lo ≤ u := h'
          have h4 : θ * u = α1 - D := hθu
          nlinarith [mul_le_mul_of_nonneg_left hy.1 hθ.le]
        · exfalso
          have : hi ≤ lo := by rw [h']; exact hhiK
          linarith
    rw [abs_le]
    constructor <;> linarith

end ThreeTen
end DirichletDivisor
