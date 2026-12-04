import DirichletDivisor.Sladkey.DLSpineWide
import DirichletDivisor.Sladkey.TreeSpan3RootWide

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- Root-start left-spine HKA in the t/4000 window. The first few
small-root nodes use the explicit finite prefix; afterwards the product-50
entry unlocks the wide late-entry estimate. -/
set_option maxHeartbeats 800000 in
theorem dl_left_root_spine_hKA_survival_wide
    (n : ℕ) (hn_pos : 0 < n) (s : ℕ) (hs : 1 ≤ s)
    (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (t c : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 4000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hpow : (4000 : ℝ) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by norm_num) ht4000 3
  have hn500 : (500 : ℝ) ^ 4 ≤ (n : ℝ) := by
    rw [ht3]
    nlinarith [hpow]
  by_cases hs7 : 7 ≤ s
  · have hA : 7 ≤ s := hs7
    have hB : 8 ≤ s + 1 := by omega
    have hprod : 7 * 8 ≤ s * (s + 1) :=
      Nat.mul_le_mul hA hB
    have hmoNat : 50 ≤ s * (s + 1) := by omega
    have hmoR : (50 : ℝ) ≤ (s : ℝ) * ((s : ℝ) + 1) := by
      exact_mod_cast hmoNat
    have hmo0 :
        50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ) := by
      rw [hroot0]
      simp only [rootS, Farey.p, Farey.q]
      push_cast
      nlinarith [hmoR]
    exact dl_left_spine_hKA_of_endpoint_survival_wide
      n hn_pos N S t c ht ht3 hc0 hc_small
      hpqEnd hmEnd hDEnd hmo0
  · have hs6 : s ≤ 6 := by omega
    have hPrefix :=
      dl_left_root_prefix_hKA_four_fifths n s hs hs6 N S hroot0 hn500
    by_cases hm3 : 3 ≤ m
    · have hp3 : (N 3).F.p = s + 1 := by
        rw [dl_left_spine_p_constant n N S 3 hm3, hroot0]
        simp [rootS, Farey.p]
      have hq3 : (N 3).F.q = 16 * s + 12 := by
        rw [dl_left_spine_q_formula n N S 3 hm3, hroot0]
        simp [rootS, Farey.q, Farey.K, Farey.p]
        ring
      have hA0 : 2 ≤ s + 1 := by omega
      have hB0 : 28 ≤ 16 * s + 12 := by omega
      have hprod : 2 * 28 ≤ (s + 1) * (16 * s + 12) :=
        Nat.mul_le_mul hA0 hB0
      have hmoNat : 50 ≤ (s + 1) * (16 * s + 12) := by omega
      have hmoK :
          50 ≤ ((N 3).F.p : ℝ) * ((N 3).F.q : ℝ) := by
        rw [hp3, hq3]
        exact_mod_cast hmoNat
      have hLate :=
        dl_left_spine_hKA_from_late_entry_survival_wide
          (n := n) (hn_pos := hn_pos) (N := N) (S := S)
          (k := 3) (hk := hm3) (hmoK := hmoK)
          (t := t) (c := c) (ht := ht) (ht3 := ht3)
          (hc0 := hc0) (hc_small := hc_small)
          (hpqEnd := hpqEnd) (hmEnd := hmEnd) (hDEnd := hDEnd)
      refine ⟨?_, ?_⟩
      · intro j hj
        by_cases hj2 : j ≤ 2
        · have hsmall := hPrefix.1 j hj hj2
          have hY : 0 ≤ Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by positivity
          nlinarith [hsmall, hY]
        · have hj3 : 3 ≤ j := by omega
          exact hLate.1 j hj3 hj
      · intro j hj
        by_cases hj2 : j ≤ 2
        · exact hPrefix.2 j hj hj2
        · have hj3 : 3 ≤ j := by omega
          exact hLate.2 j hj3 hj
    · have hm2 : m ≤ 2 := by omega
      refine ⟨?_, ?_⟩
      · intro j hj
        have hsmall := hPrefix.1 j hj (by omega)
        have hY : 0 ≤ Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by positivity
        nlinarith [hsmall, hY]
      · intro j hj
        exact hPrefix.2 j hj (by omega)

/-- Root-start right-spine counterpart in the t/4000 window. -/
set_option maxHeartbeats 800000 in
theorem dl_right_root_spine_hKA_survival_wide
    (n : ℕ) (hn_pos : 0 < n) (s : ℕ) (hs : 1 ≤ s)
    (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (t c : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 4000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hpow : (4000 : ℝ) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by norm_num) ht4000 3
  have hn500 : (500 : ℝ) ^ 4 ≤ (n : ℝ) := by
    rw [ht3]
    nlinarith [hpow]
  by_cases hs7 : 7 ≤ s
  · have hA : 7 ≤ s := hs7
    have hB : 8 ≤ s + 1 := by omega
    have hprod : 7 * 8 ≤ s * (s + 1) :=
      Nat.mul_le_mul hA hB
    have hmoNat : 50 ≤ s * (s + 1) := by omega
    have hmoR : (50 : ℝ) ≤ (s : ℝ) * ((s : ℝ) + 1) := by
      exact_mod_cast hmoNat
    have hmo0 :
        50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ) := by
      rw [hroot0]
      simp only [rootS, Farey.q, Farey.p]
      push_cast
      nlinarith [hmoR]
    exact dl_right_spine_hKA_of_endpoint_survival_wide
      n hn_pos N S t c ht ht3 hc0 hc_small
      hqpEnd hmEnd hDEnd hmo0
  · have hs6 : s ≤ 6 := by omega
    have hPrefix :=
      dl_right_root_prefix_hKA_four_fifths n s hs hs6 N S hroot0 hn500
    by_cases hm6 : 6 ≤ m
    · have hq6 : (N 6).F.q = s := by
        rw [dl_right_spine_q_constant n N S 6 hm6, hroot0]
        simp [rootS, Farey.q]
      have hp6 : (N 6).F.p = 49 * s + 7 := by
        rw [dl_right_spine_p_formula n N S 6 hm6, hroot0]
        simp [rootS, Farey.p, Farey.K, Farey.q]
        ring
      have hB0 : 56 ≤ 49 * s + 7 := by omega
      have hprod : 1 * 56 ≤ s * (49 * s + 7) :=
        Nat.mul_le_mul hs hB0
      have hmoNat : 50 ≤ s * (49 * s + 7) := by omega
      have hmoK :
          50 ≤ ((N 6).F.q : ℝ) * ((N 6).F.p : ℝ) := by
        rw [hq6, hp6]
        exact_mod_cast hmoNat
      have hLate :=
        dl_right_spine_hKA_from_late_entry_survival_wide
          (n := n) (hn_pos := hn_pos) (N := N) (S := S)
          (k := 6) (hk := hm6) (hmoK := hmoK)
          (t := t) (c := c) (ht := ht) (ht3 := ht3)
          (hc0 := hc0) (hc_small := hc_small)
          (hqpEnd := hqpEnd) (hmEnd := hmEnd) (hDEnd := hDEnd)
      refine ⟨?_, ?_⟩
      · intro j hj
        by_cases hj5 : j ≤ 5
        · have hsmall := hPrefix.1 j hj hj5
          have hY : 0 ≤ Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by positivity
          nlinarith [hsmall, hY]
        · have hj6 : 6 ≤ j := by omega
          exact hLate.1 j hj6 hj
      · intro j hj
        by_cases hj5 : j ≤ 5
        · exact hPrefix.2 j hj hj5
        · have hj6 : 6 ≤ j := by omega
          exact hLate.2 j hj6 hj
    · have hm5 : m ≤ 5 := by omega
      refine ⟨?_, ?_⟩
      · intro j hj
        have hsmall := hPrefix.1 j hj (by omega)
        have hY : 0 ≤ Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by positivity
        nlinarith [hsmall, hY]
      · intro j hj
        exact hPrefix.2 j hj (by omega)

end Sladkey
end DirichletDivisor
