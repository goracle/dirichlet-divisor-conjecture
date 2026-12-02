import DirichletDivisor.Sladkey.DLSpine

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-!
Root-start HKA at the wider top-loop scale s+1 ≤ t/10. The small-index
exception is handled by the direct-prefix theorem using t ≥ 20000.
-/

theorem dl_left_root_spine_hKA_of_endpoint_all_wide
    (n : ℕ) (hn_pos : 0 < n) (s : ℕ) (hs : 1 ≤ s)
    (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (ht20000 : 20000 ≤ t)
    (hc0 : 0 ≤ c)
    (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  by_cases hs7 : 7 ≤ s
  · exact dl_left_root_spine_hKA_of_endpoint
      n hn_pos s N S hroot0 hs7 t c ht ht3 hc0 hc_small
      hpqEnd hmEnd hDEnd
  · have hs6 : s ≤ 6 := by omega
    have ht20000' : 20000 ≤ t := ht20000
    have hPrefix :=
      dl_left_root_prefix_hKA n s hs hs6 N S hroot0 t ht3 ht20000
    by_cases hm3 : 3 ≤ m
    · have hp3 : (N 3).F.p = s + 1 := by
        rw [dl_left_spine_p_constant n N S 3 hm3, hroot0]
        simp [rootS, Farey.p]
      have hq3 : (N 3).F.q = 16 * s + 12 := by
        rw [dl_left_spine_q_formula n N S 3 hm3, hroot0]
        simp [rootS, Farey.q, Farey.K, Farey.p]
        ring
      have hA : 2 ≤ s + 1 := by omega
      have hB : 28 ≤ 16 * s + 12 := by omega
      have hprod : 2 * 28 ≤ (s + 1) * (16 * s + 12) :=
        Nat.mul_le_mul hA hB
      have hmoNat :
          50 ≤ (s + 1) * (16 * s + 12) := by omega
      have hmoK :
          50 ≤ ((N 3).F.p : ℝ) * ((N 3).F.q : ℝ) := by
        rw [hp3, hq3]
        exact_mod_cast hmoNat
      have hLate :=
        dl_left_spine_hKA_from_late_entry
          (n := n) (hn_pos := hn_pos) (N := N) (S := S)
          (k := 3) (hk := hm3) (hmoK := hmoK)
          (t := t) (c := c) (ht := ht) (ht3 := ht3)
          (hc0 := hc0) (hc_small := hc_small)
          (hpqEnd := hpqEnd) (hmEnd := hmEnd) (hDEnd := hDEnd)
      refine ⟨?_, ?_⟩
      · intro j hj
        by_cases hj2 : j ≤ 2
        · exact hPrefix.1 j hj hj2
        · exact hLate.1 j hj
      · intro j hj
        by_cases hj2 : j ≤ 2
        · exact hPrefix.2 j hj hj2
        · exact hLate.2 j hj
    · have hm2 : m ≤ 2 := by omega
      refine ⟨?_, ?_⟩
      · intro j hj
        exact hPrefix.1 j hj (by omega)
      · intro j hj
        exact hPrefix.2 j hj (by omega)


set_option maxHeartbeats 800000 in
/--
Right-spine HKA for every root index `s ≥ 1`.
For `s ≥ 7` the root itself has product at least `50`; for smaller roots
we use the index-`6` entry and the direct prefix estimate.
-/


theorem dl_right_root_spine_hKA_of_endpoint_all_wide
    (n : ℕ) (hn_pos : 0 < n) (s : ℕ) (hs : 1 ≤ s)
    (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (ht20000 : 20000 ≤ t)
    (hc0 : 0 ≤ c)
    (hc_small : c ≤ (1 / 10000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  by_cases hs7 : 7 ≤ s
  · have hA : 7 ≤ s := hs7
    have hB : 8 ≤ s + 1 := by omega
    have hprod : 7 * 8 ≤ s * (s + 1) :=
      Nat.mul_le_mul hA hB
    have hmoNat : 50 ≤ s * (s + 1) := by omega
    have hmo0 :
        50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ) := by
      rw [hroot0]
      simp only [rootS, Farey.q, Farey.p]
      have hmoR : (50 : ℝ) ≤ (s : ℝ) * ((s : ℝ) + 1) := by
        exact_mod_cast hmoNat
      push_cast
      nlinarith [hmoR]
    exact dl_right_spine_hKA_of_endpoint
      n hn_pos N S t c ht ht3 hc0 hc_small
      hqpEnd hmEnd hDEnd hmo0
  · have hs6 : s ≤ 6 := by omega
    have ht20000' : 20000 ≤ t := ht20000
    have hPrefix :=
      dl_right_root_prefix_hKA n s hs hs6 N S hroot0 t ht3 ht20000
    by_cases hm6 : 6 ≤ m
    · have hq6 : (N 6).F.q = s := by
        rw [dl_right_spine_q_constant n N S 6 hm6, hroot0]
        simp [rootS, Farey.q]
      have hp6 : (N 6).F.p = 49 * s + 7 := by
        rw [dl_right_spine_p_formula n N S 6 hm6, hroot0]
        simp [rootS, Farey.p, Farey.K, Farey.q]
        ring
      have hB : 56 ≤ 49 * s + 7 := by omega
      have hprod : 1 * 56 ≤ s * (49 * s + 7) :=
        Nat.mul_le_mul hs hB
      have hmoNat : 50 ≤ s * (49 * s + 7) := by omega
      have hmoK :
          50 ≤ ((N 6).F.q : ℝ) * ((N 6).F.p : ℝ) := by
        rw [hq6, hp6]
        exact_mod_cast hmoNat
      have hLate :=
        dl_right_spine_hKA_from_late_entry
          (n := n) (hn_pos := hn_pos) (N := N) (S := S)
          (k := 6) (hk := hm6) (hmoK := hmoK)
          (t := t) (c := c) (ht := ht) (ht3 := ht3)
          (hc0 := hc0) (hc_small := hc_small)
          (hqpEnd := hqpEnd) (hmEnd := hmEnd) (hDEnd := hDEnd)
      refine ⟨?_, ?_⟩
      · intro j hj
        by_cases hj5 : j ≤ 5
        · exact hPrefix.1 j hj hj5
        · exact hLate.1 j hj
      · intro j hj
        by_cases hj5 : j ≤ 5
        · exact hPrefix.2 j hj hj5
        · exact hLate.2 j hj
    · have hm5 : m ≤ 5 := by omega
      refine ⟨?_, ?_⟩
      · intro j hj
        exact hPrefix.1 j hj (by omega)
      · intro j hj
        exact hPrefix.2 j hj (by omega)


end Sladkey
end DirichletDivisor
