module

public import DirichletDivisor.FrequencyLocalized.CubicLedgerPolylog

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `y`-split of Lemma 5.5 (case `β ≤ L`)

For `θ > 0`, the set `I₂ = {y ∈ [0,K₁] : |α₁ − θ y| < D}` (with `D = 2(s+1)L`) is an interval
`(lo, hi)` of length at most `2D/θ`; on the remaining two pieces `[0, lo]` and `[hi, K₁]` one has
`|α₁ − θ y| ≥ D` (the direct x-integration regime `I₁`).  The integral over `[0,K₁]` splits
accordingly.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory

theorem ysplit_left_aux (K1 u y : ℝ) (h0 : 0 ≤ y) (h : y < max 0 (min K1 u)) : y < u := by
  rcases lt_max_iff.1 h with h | h
  · exact absurd h (not_lt.2 h0)
  · exact (lt_min_iff.1 h).2

theorem ysplit_right_aux (K1 v y lo : ℝ) (hy : y ≤ K1) (h : max lo (min K1 v) < y) : v < y := by
  have h2 := (max_lt_iff.1 h).2
  rcases min_lt_iff.1 h2 with h3 | h3
  · exact absurd h3 (not_lt.2 hy)
  · exact h3

theorem ysplit_len_aux (K1 u v : ℝ) (huv : u ≤ v) :
    max (max 0 (min K1 u)) (min K1 v) - max 0 (min K1 u) ≤ v - u := by
  simp only [max_def, min_def]
  split_ifs <;> linarith

/-- **`y`-split of Lemma 5.5, `β ≤ L`.** -/
theorem ysplit_exists (K1 α1 θ D : ℝ) (hK : 0 ≤ K1) (hθ : 0 < θ) (hD : 0 ≤ D) :
    ∃ lo hi : ℝ, 0 ≤ lo ∧ lo ≤ hi ∧ hi ≤ K1 ∧ hi - lo ≤ 2 * D / θ ∧
      ∀ y ∈ Set.Icc (0 : ℝ) K1, (y < lo ∨ hi < y) → D ≤ |α1 - θ * y| := by
  set u : ℝ := (α1 - D) / θ with hu
  set v : ℝ := (α1 + D) / θ with hv
  have huv' : v - u = 2 * D / θ := by rw [hu, hv]; field_simp; ring
  have huv : u ≤ v := by
    have : 0 ≤ 2 * D / θ := by positivity
    linarith
  refine ⟨max 0 (min K1 u), max (max 0 (min K1 u)) (min K1 v), le_max_left _ _,
    le_max_left _ _, max_le (max_le hK (min_le_left _ _)) (min_le_left _ _), ?_, ?_⟩
  · have := ysplit_len_aux K1 u v huv
    linarith
  · intro y hy hcase
    rcases hcase with h | h
    · have h1 := ysplit_left_aux K1 u y hy.1 h
      have h2 : y * θ < α1 - D := by
        rw [hu, lt_div_iff₀ hθ] at h1
        exact h1
      rw [abs_of_nonneg (by nlinarith)]
      nlinarith
    · have h1 := ysplit_right_aux K1 v y _ hy.2 h
      have h2 : α1 + D < y * θ := by
        rw [hv, div_lt_iff₀ hθ] at h1
        exact h1
      rw [abs_of_nonpos (by nlinarith)]
      nlinarith

theorem ii_sub {f : ℝ → ℂ} {K1 a b : ℝ} (hf : IntervalIntegrable f volume 0 K1)
    (ha : 0 ≤ a) (hab : a ≤ b) (hb : b ≤ K1) : IntervalIntegrable f volume a b := by
  refine hf.mono_set ?_
  rw [Set.uIcc_of_le hab, Set.uIcc_of_le (ha.trans (hab.trans hb))]
  exact Set.Icc_subset_Icc ha hb

/-- The integral over `[0,K₁]` splits as `[0,lo] + [lo,hi] + [hi,K₁]`. -/
theorem ysplit_integral {f : ℝ → ℂ} {K1 lo hi : ℝ} (hf : IntervalIntegrable f volume 0 K1)
    (h0 : 0 ≤ lo) (hlh : lo ≤ hi) (hK : hi ≤ K1) :
    ∫ y in (0 : ℝ)..K1, f y =
      (∫ y in (0 : ℝ)..lo, f y) + (∫ y in lo..hi, f y) + ∫ y in hi..K1, f y := by
  have i1 : IntervalIntegrable f volume 0 lo := ii_sub hf le_rfl h0 (hlh.trans hK)
  have i2 : IntervalIntegrable f volume lo hi := ii_sub hf h0 hlh hK
  have i3 : IntervalIntegrable f volume hi K1 := ii_sub hf (h0.trans hlh) hK le_rfl
  have e1 := intervalIntegral.integral_add_adjacent_intervals i1 i2
  have e2 := intervalIntegral.integral_add_adjacent_intervals (i1.trans i2) i3
  rw [← e2, ← e1]

end ThreeTen
end DirichletDivisor
