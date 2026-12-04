import DirichletDivisor.Sladkey.DLSpine

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- The Farey denominator at a root is uniformly bounded below. -/
theorem dl_rootS_D_ge_six (s : ℕ) (hs : 1 ≤ s) : 6 ≤ (rootS s).D := by
  have hpR : (((rootS s).p : ℕ) : ℝ) = (s : ℝ) + 1 := by
    simp only [rootS, Farey.p]; push_cast; ring
  have hqR : (((rootS s).q : ℕ) : ℝ) = (s : ℝ) := by
    simp only [rootS, Farey.q]; push_cast; ring
  have hKR : (((rootS s).K : ℕ) : ℝ) = 2 * (s : ℝ) + 1 := by
    simp only [rootS, Farey.K]; push_cast; ring
  have hp : (rootS s).p = s + 1 := by exact_mod_cast hpR
  have hq : (rootS s).q = s := by exact_mod_cast hqR
  have hK : (rootS s).K = 2 * s + 1 := by exact_mod_cast hKR
  rw [Farey.D_eq, hp, hq, hK]
  omega

/-- Fourth-root estimate at the scale needed by the short wide-root prefixes. -/
theorem dl_fourth_root_ge_500 (x n : ℝ)
    (hx : 1 ≤ x) (hn : (500 : ℝ) ^ 4 ≤ n) :
    500 ≤ Real.sqrt (Real.sqrt (x * n)) := by
  have hnpos : 0 < n := by nlinarith
  have hxnpos : 0 < x * n :=
    mul_pos (by linarith) hnpos
  have hxnlo : (500 : ℝ) ^ 4 ≤ x * n := by
    calc
      (500 : ℝ) ^ 4 ≤ n := hn
      _ = 1 * n := by ring
      _ ≤ x * n :=
        mul_le_mul_of_nonneg_right hx (le_of_lt hnpos)
  let y := Real.sqrt (Real.sqrt (x * n))
  have hy2 : y ^ 2 = Real.sqrt (x * n) := by
    dsimp [y]
    exact Real.sq_sqrt (Real.sqrt_nonneg _)
  have hy4 : y ^ 4 = x * n := by
    calc
      y ^ 4 = (y ^ 2) ^ 2 := by ring
      _ = (Real.sqrt (x * n)) ^ 2 := by rw [hy2]
      _ = x * n := Real.sq_sqrt (le_of_lt hxnpos)
  by_contra h
  have hylt : y < 500 := lt_of_not_ge h
  have hpow := pow_lt_pow_left₀ hylt
    (Real.sqrt_nonneg _) (by norm_num : (4 : ℕ) ≠ 0)
  rw [hy4] at hpow
  linarith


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



set_option maxHeartbeats 800000 in
/--
The short left prefix of a small-index wide root satisfies the sharp 4/5 depth
estimate at the lower bound forced by the small endpoint denominator.
-/
theorem dl_left_root_prefix_hKA_four_fifths
    (n s : ℕ) (hs : 1 ≤ s) (hs6 : s ≤ 6)
    (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (hn500 : (500 : ℝ) ^ 4 ≤ (n : ℝ)) :
    (∀ j : ℕ, j ≤ m → j ≤ 2 →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → j ≤ 2 →
      3 + (j : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
            ((N j).F.p : ℝ))) := by
  have hp0 : (N 0).F.p = s + 1 := by
    rw [hroot0]
    simp [rootS, Farey.p]
  have hK0 : (N 0).F.K = 2 * s + 1 := by
    rw [hroot0]
    simp [rootS, Farey.K]
    omega
  have hKformula : ∀ j, j ≤ m →
      (N j).F.K = (N 0).F.K + 2 * j * (N 0).F.p := by
    intro j
    induction j with
    | zero =>
        intro hj
        simp
    | succ j ih =>
        intro hj
        have hF := dl_left_spine_F_step n N S j (by omega)
        calc
          (N (j + 1)).F.K =
              (N j).F.K + 2 * (N j).F.p := by
            rw [hF, Farey.leftChild_K]
          _ = (N 0).F.K + 2 * (j + 1) * (N 0).F.p := by
            rw [ih (by omega),
              dl_left_spine_p_constant n N S j (by omega)]
            ring
  have hKbounds : ∀ j, j ≤ m → j ≤ 2 →
      (N j).F.K ≤ 41 := by
    intro j hj hj2
    have hKj :
        (N j).F.K = 2 * s + 1 + 2 * j * (s + 1) := by
      rw [hKformula j hj, hK0, hp0]
    have hsK : 2 * s + 1 ≤ 13 := by omega
    have hsP : s + 1 ≤ 7 := by omega
    have hmul : j * (s + 1) ≤ 2 * 7 :=
      Nat.mul_le_mul hj2 hsP
    have hterm : 2 * j * (s + 1) ≤ 28 := by
      calc
        2 * j * (s + 1) = 2 * (j * (s + 1)) := by ring
        _ ≤ 2 * (2 * 7) := Nat.mul_le_mul_left 2 hmul
        _ = 28 := by norm_num
    rw [hKj]
    exact (Nat.add_le_add hsK hterm).trans (by norm_num)
  have hK :
      ∀ j : ℕ, j ≤ m → j ≤ 2 →
        ((N j).F.K : ℝ) ≤
          39 / 250 *
            Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by
    intro j hj hj2
    have hpPos : 0 < (N j).F.p := S.hp j hj
    have hpR : (1 : ℝ) ≤ ((N j).F.p : ℝ) := by
      exact_mod_cast (Nat.succ_le_of_lt hpPos)
    have hy := dl_fourth_root_ge_500
      ((N j).F.p : ℝ) (n : ℝ) hpR hn500
    have hKsmall : ((N j).F.K : ℝ) ≤ 41 := by
      exact_mod_cast hKbounds j hj hj2
    have hLarge :
        (78 : ℝ) ≤
          39 / 250 *
            Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by
      calc
        78 = (39 / 250 : ℝ) * 500 := by norm_num
        _ ≤ 39 / 250 *
            Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) :=
          mul_le_mul_of_nonneg_left hy (by norm_num)
    exact (le_trans hKsmall (by norm_num : (41 : ℝ) ≤ 78)).trans hLarge
  have hA :
      ∀ j : ℕ, j ≤ m → j ≤ 2 →
        3 + (j : ℝ) <
          (4 / 5 : ℝ) *
            (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
              ((N j).F.p : ℝ)) := by
    intro j hj hj2
    have hpPos : 0 < (N j).F.p := S.hp j hj
    have hpR : 0 < ((N j).F.p : ℝ) := by exact_mod_cast hpPos
    have hpNat : (N j).F.p ≤ 7 := by
      rw [dl_left_spine_p_constant n N S j hj, hp0]
      omega
    have hpUpper : ((N j).F.p : ℝ) ≤ 7 := by exact_mod_cast hpNat
    have hjR : (j : ℝ) ≤ 2 := by exact_mod_cast hj2
    have hjUpper : 3 + (j : ℝ) ≤ 5 := by linarith
    have hprod :
        (3 + (j : ℝ)) * ((N j).F.p : ℝ) ≤ 35 := by
      calc
        (3 + (j : ℝ)) * ((N j).F.p : ℝ) ≤
            5 * ((N j).F.p : ℝ) :=
          mul_le_mul_of_nonneg_right hjUpper (by positivity)
        _ ≤ 5 * 7 := by nlinarith
        _ = 35 := by norm_num
    have hy := dl_fourth_root_ge_500
      ((N j).F.p : ℝ) (n : ℝ)
      (by exact_mod_cast (Nat.succ_le_of_lt hpPos)) hn500
    have hLarge :
        (400 : ℝ) ≤
          (4 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by
      calc
        400 = (4 / 5 : ℝ) * 500 := by norm_num
        _ ≤ (4 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) :=
          mul_le_mul_of_nonneg_left hy (by norm_num)
    rw [← mul_div_assoc, lt_div_iff₀ hpR]
    nlinarith [hprod, hLarge]
  exact ⟨hK, hA⟩

set_option maxHeartbeats 800000 in
/-- The short right prefix of a small-index wide root has sharp 4/5 depth. -/
theorem dl_right_root_prefix_hKA_four_fifths
    (n s : ℕ) (hs : 1 ≤ s) (hs6 : s ≤ 6)
    (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (hn500 : (500 : ℝ) ^ 4 ≤ (n : ℝ)) :
    (∀ j : ℕ, j ≤ m → j ≤ 5 →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → j ≤ 5 →
      3 + (j : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
            ((N j).F.q : ℝ))) := by
  have hq0 : (N 0).F.q = s := by
    rw [hroot0]
    simp [rootS, Farey.q]
  have hK0 : (N 0).F.K = 2 * s + 1 := by
    rw [hroot0]
    simp [rootS, Farey.K]
    omega
  have hKformula : ∀ j, j ≤ m →
      (N j).F.K = (N 0).F.K + 2 * j * (N 0).F.q := by
    intro j
    induction j with
    | zero =>
        intro hj
        simp
    | succ j ih =>
        intro hj
        have hF := dl_right_spine_F_step n N S j (by omega)
        calc
          (N (j + 1)).F.K =
              (N j).F.K + 2 * (N j).F.q := by
            rw [hF, Farey.rightChild_K]
          _ = (N 0).F.K + 2 * (j + 1) * (N 0).F.q := by
            rw [ih (by omega),
              dl_right_spine_q_constant n N S j (by omega)]
            ring
  have hKbounds : ∀ j, j ≤ m → j ≤ 5 →
      (N j).F.K ≤ 73 := by
    intro j hj hj5
    have hKj :
        (N j).F.K = 2 * s + 1 + 2 * j * s := by
      rw [hKformula j hj, hK0, hq0]
    have hsK : 2 * s + 1 ≤ 13 := by omega
    have hmul : j * s ≤ 5 * 6 :=
      Nat.mul_le_mul hj5 hs6
    have hterm : 2 * j * s ≤ 60 := by
      calc
        2 * j * s = 2 * (j * s) := by ring
        _ ≤ 2 * (5 * 6) := Nat.mul_le_mul_left 2 hmul
        _ = 60 := by norm_num
    rw [hKj]
    exact (Nat.add_le_add hsK hterm).trans (by norm_num)
  have hK :
      ∀ j : ℕ, j ≤ m → j ≤ 5 →
        ((N j).F.K : ℝ) ≤
          39 / 250 *
            Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by
    intro j hj hj5
    have hqPos : 0 < (N j).F.q := S.hq j hj
    have hqR : (1 : ℝ) ≤ ((N j).F.q : ℝ) := by
      exact_mod_cast (Nat.succ_le_of_lt hqPos)
    have hy := dl_fourth_root_ge_500
      ((N j).F.q : ℝ) (n : ℝ) hqR hn500
    have hKsmall : ((N j).F.K : ℝ) ≤ 73 := by
      exact_mod_cast hKbounds j hj hj5
    have hLarge :
        (78 : ℝ) ≤
          39 / 250 *
            Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by
      calc
        78 = (39 / 250 : ℝ) * 500 := by norm_num
        _ ≤ 39 / 250 *
            Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) :=
          mul_le_mul_of_nonneg_left hy (by norm_num)
    exact (le_trans hKsmall (by norm_num : (73 : ℝ) ≤ 78)).trans hLarge
  have hA :
      ∀ j : ℕ, j ≤ m → j ≤ 5 →
        3 + (j : ℝ) <
          (4 / 5 : ℝ) *
            (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
              ((N j).F.q : ℝ)) := by
    intro j hj hj5
    have hqPos : 0 < (N j).F.q := S.hq j hj
    have hqR : 0 < ((N j).F.q : ℝ) := by exact_mod_cast hqPos
    have hqNat : (N j).F.q ≤ 6 := by
      rw [dl_right_spine_q_constant n N S j hj, hq0]
      exact hs6
    have hqUpper : ((N j).F.q : ℝ) ≤ 6 := by exact_mod_cast hqNat
    have hjR : (j : ℝ) ≤ 5 := by exact_mod_cast hj5
    have hjUpper : 3 + (j : ℝ) ≤ 8 := by linarith
    have hprod :
        (3 + (j : ℝ)) * ((N j).F.q : ℝ) ≤ 48 := by
      calc
        (3 + (j : ℝ)) * ((N j).F.q : ℝ) ≤
            8 * ((N j).F.q : ℝ) :=
          mul_le_mul_of_nonneg_right hjUpper (by positivity)
        _ ≤ 8 * 6 := by nlinarith
        _ = 48 := by norm_num
    have hy := dl_fourth_root_ge_500
      ((N j).F.q : ℝ) (n : ℝ)
      (by exact_mod_cast (Nat.succ_le_of_lt hqPos)) hn500
    have hLarge :
        (400 : ℝ) ≤
          (4 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by
      calc
        400 = (4 / 5 : ℝ) * 500 := by norm_num
        _ ≤ (4 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) :=
          mul_le_mul_of_nonneg_left hy (by norm_num)
    rw [← mul_div_assoc, lt_div_iff₀ hqR]
    nlinarith [hprod, hLarge]
  exact ⟨hK, hA⟩

theorem dl_left_root_spine_hKA_of_endpoint_all_wide_four_fifths
    (n : ℕ) (hn_pos : 0 < n) (s : ℕ) (hs : 1 ≤ s)
    (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hDroot : 6 ≤ (rootS s).D := dl_rootS_D_ge_six s hs
  have hD0 : 6 ≤ (N 0).F.D := by rw [hroot0]; exact hDroot
  have hDchain := dl_chain_mono (fun j => (N j).F) m false
    (fun j hj => by
      rw [dl_left_spine_F_step n N S j hj]
      rfl) 0 m (by omega) le_rfl
  have hDend : 6 ≤ (N m).F.D := hD0.trans hDchain.2
  have hDendR : (6 : ℝ) ≤ ((N m).F.D : ℝ) := by exact_mod_cast hDend
  have hc9 : 9 * c ≤ (9 / 10000 : ℝ) := by nlinarith [hc_small]
  have hct : 9 * c * t ≤ (9 / 10000 : ℝ) * t :=
    mul_le_mul_of_nonneg_right hc9 (le_of_lt ht)
  have hbase : (6 : ℝ) ≤ (9 / 10000 : ℝ) * t :=
    le_trans hDendR (le_trans hDEnd hct)
  have ht6000 : (6000 : ℝ) ≤ t := by nlinarith [hbase]
  have hpow : (6000 : ℝ) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by norm_num) ht6000 3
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
    exact dl_left_spine_hKA_of_endpoint_four_fifths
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
      have hA : 2 ≤ s + 1 := by omega
      have hB : 28 ≤ 16 * s + 12 := by omega
      have hprod : 2 * 28 ≤ (s + 1) * (16 * s + 12) :=
        Nat.mul_le_mul hA hB
      have hmoNat : 50 ≤ (s + 1) * (16 * s + 12) := by omega
      have hmoK :
          50 ≤ ((N 3).F.p : ℝ) * ((N 3).F.q : ℝ) := by
        rw [hp3, hq3]
        exact_mod_cast hmoNat
      have hLate :=
        dl_left_spine_hKA_from_late_entry_four_fifths
          (n := n) (hn_pos := hn_pos) (N := N) (S := S)
          (k := 3) (hk := hm3) (hmoK := hmoK)
          (t := t) (c := c) (ht := ht) (ht3 := ht3)
          (hc0 := hc0) (hc_small := hc_small)
          (hpqEnd := hpqEnd) (hmEnd := hmEnd) (hDEnd := hDEnd)
      refine ⟨?_, ?_⟩
      · intro j hj
        by_cases hj2 : j ≤ 2
        · exact hPrefix.1 j hj hj2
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
        exact hPrefix.1 j hj (by omega)
      · intro j hj
        exact hPrefix.2 j hj (by omega)


set_option maxHeartbeats 800000 in
/-- Right root-start counterpart with the sharp 4/5 depth constant. -/
theorem dl_right_root_spine_hKA_of_endpoint_all_wide_four_fifths
    (n : ℕ) (hn_pos : 0 < n) (s : ℕ) (hs : 1 ≤ s)
    (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hDroot : 6 ≤ (rootS s).D := dl_rootS_D_ge_six s hs
  have hD0 : 6 ≤ (N 0).F.D := by rw [hroot0]; exact hDroot
  have hDchain := dl_chain_mono (fun j => (N j).F) m true
    (fun j hj => by
      rw [dl_right_spine_F_step n N S j hj]
      rfl) 0 m (by omega) le_rfl
  have hDend : 6 ≤ (N m).F.D := hD0.trans hDchain.2
  have hDendR : (6 : ℝ) ≤ ((N m).F.D : ℝ) := by exact_mod_cast hDend
  have hc9 : 9 * c ≤ (9 / 10000 : ℝ) := by nlinarith [hc_small]
  have hct : 9 * c * t ≤ (9 / 10000 : ℝ) * t :=
    mul_le_mul_of_nonneg_right hc9 (le_of_lt ht)
  have hbase : (6 : ℝ) ≤ (9 / 10000 : ℝ) * t :=
    le_trans hDendR (le_trans hDEnd hct)
  have ht6000 : (6000 : ℝ) ≤ t := by nlinarith [hbase]
  have hpow : (6000 : ℝ) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by norm_num) ht6000 3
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
    exact dl_right_spine_hKA_of_endpoint_four_fifths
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
      have hB : 56 ≤ 49 * s + 7 := by omega
      have hprod : 1 * 56 ≤ s * (49 * s + 7) :=
        Nat.mul_le_mul hs hB
      have hmoNat : 50 ≤ s * (49 * s + 7) := by omega
      have hmoK :
          50 ≤ ((N 6).F.q : ℝ) * ((N 6).F.p : ℝ) := by
        rw [hq6, hp6]
        exact_mod_cast hmoNat
      have hLate :=
        dl_right_spine_hKA_from_late_entry_four_fifths
          (n := n) (hn_pos := hn_pos) (N := N) (S := S)
          (k := 6) (hk := hm6) (hmoK := hmoK)
          (t := t) (c := c) (ht := ht) (ht3 := ht3)
          (hc0 := hc0) (hc_small := hc_small)
          (hqpEnd := hqpEnd) (hmEnd := hmEnd) (hDEnd := hDEnd)
      refine ⟨?_, ?_⟩
      · intro j hj
        by_cases hj5 : j ≤ 5
        · exact hPrefix.1 j hj hj5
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
        exact hPrefix.1 j hj (by omega)
      · intro j hj
        exact hPrefix.2 j hj (by omega)


/-! Rebase the wide endpoint estimates after the first product-50 entry. -/

/-- Wide-window left-spine HKA from an interior entry whose short/long
Farey product has reached 50. -/
theorem dl_left_spine_hKA_from_late_entry_survival_wide
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (k : ℕ) (hk : k ≤ m)
    (hmoK : 50 ≤ ((N k).F.p : ℝ) * ((N k).F.q : ℝ))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 3500 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, k ≤ j → j ≤ m →
      ((N j).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, k ≤ j → j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  let Ns : ℕ → Node := fun j => N (k + j)
  have hlast : k + (m - k) = m := by omega
  have S' : IsLeftSpine n Ns (m - k) := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro j hj
      obtain ⟨u, v, hv, hN⟩ := S.step (k + j) (by omega)
      refine ⟨u, v, hv, ?_⟩
      simpa [Ns, Nat.add_assoc] using hN
    · intro j hj
      exact S.inv (k + j) (by omega)
    · intro j hj
      exact S.hpos (k + j) (by omega)
    · intro j hj
      exact S.hp (k + j) (by omega)
  have hmoK' : 50 ≤ ((Ns 0).F.p : ℝ) * ((Ns 0).F.q : ℝ) := by
    simpa [Ns] using hmoK
  have hpqEnd' : (Ns (m - k)).F.p ≤ (Ns (m - k)).F.q := by
    simpa [Ns, hlast] using hpqEnd
  have hmEnd' : ((Ns (m - k)).F.m : ℝ) ≤ c * t := by
    simpa [Ns, hlast] using hmEnd
  have hDEnd' : ((Ns (m - k)).F.D : ℝ) ≤ 9 * c * t := by
    simpa [Ns, hlast] using hDEnd
  have hKA := dl_left_spine_hKA_of_endpoint_survival_wide
    n hn_pos Ns S' t c ht ht3 hc0 hc_small hpqEnd' hmEnd' hDEnd' hmoK'
  have hmEq : (N m).F.m = (N m).F.p := by
    unfold Farey.m
    exact min_eq_left hpqEnd
  have hct : c * t ≤ t / 3500 := by nlinarith [hc_small, ht]
  refine ⟨?_, ?_⟩
  · intro j hjk hj
    have hrel : k + (j - k) = j := by omega
    have hsub : j - k ≤ m - k := by omega
    have h := hKA.1 (j - k) hsub
    simpa [Ns, hrel] using h
  · intro j hjk hj
    have hrel : k + (j - k) = j := by omega
    have hsub : j - k ≤ m - k := by omega
    have hKlocal := hKA.1 (j - k) hsub
    have hKj :
        ((N j).F.K : ℝ) ≤
          23 / 100 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by
      simpa [Ns, hrel] using hKlocal
    have hpR : 0 < ((N j).F.p : ℝ) := by exact_mod_cast S.hp j hj
    have hpEq : (N j).F.p = (N m).F.p := by
      calc
        (N j).F.p = (N 0).F.p := dl_left_spine_p_constant n N S j hj
        _ = (N m).F.p := (dl_left_spine_p_constant n N S m le_rfl).symm
    have hptj : ((N j).F.p : ℝ) ≤ t / 3500 := by
      calc
        ((N j).F.p : ℝ) = ((N m).F.p : ℝ) := by exact_mod_cast hpEq
        _ = ((N m).F.m : ℝ) := by exact_mod_cast hmEq.symm
        _ ≤ c * t := hmEnd
        _ ≤ t / 3500 := hct
    have hjj : 2 * ((N j).F.p : ℝ) * j ≤ (N j).F.K := by
      exact_mod_cast left_two_p_j_le n N S j hj
    have hA := hA_core_survival_wide
      ((N j).F.p : ℝ) ((N j).F.K : ℝ) (j : ℝ) t (n : ℝ)
      hpR ht ht3 hptj hjj hKj
    rwa [mul_div_assoc] at hA

/-- Wide-window right-spine HKA from an interior product-50 entry. -/
theorem dl_right_spine_hKA_from_late_entry_survival_wide
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (k : ℕ) (hk : k ≤ m)
    (hmoK : 50 ≤ ((N k).F.q : ℝ) * ((N k).F.p : ℝ))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 3500 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, k ≤ j → j ≤ m →
      ((N j).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, k ≤ j → j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  let Ns : ℕ → Node := fun j => N (k + j)
  have hlast : k + (m - k) = m := by omega
  have S' : IsRightSpine n Ns (m - k) := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro j hj
      obtain ⟨u, v, hu, hN⟩ := S.step (k + j) (by omega)
      refine ⟨u, v, hu, ?_⟩
      simpa [Ns, Nat.add_assoc] using hN
    · intro j hj
      exact S.inv (k + j) (by omega)
    · intro j hj
      exact S.hpos (k + j) (by omega)
    · intro j hj
      exact S.hq (k + j) (by omega)
  have hmoK' : 50 ≤ ((Ns 0).F.q : ℝ) * ((Ns 0).F.p : ℝ) := by
    simpa [Ns] using hmoK
  have hqpEnd' : (Ns (m - k)).F.q ≤ (Ns (m - k)).F.p := by
    simpa [Ns, hlast] using hqpEnd
  have hmEnd' : ((Ns (m - k)).F.m : ℝ) ≤ c * t := by
    simpa [Ns, hlast] using hmEnd
  have hDEnd' : ((Ns (m - k)).F.D : ℝ) ≤ 9 * c * t := by
    simpa [Ns, hlast] using hDEnd
  have hKA := dl_right_spine_hKA_of_endpoint_survival_wide
    n hn_pos Ns S' t c ht ht3 hc0 hc_small hqpEnd' hmEnd' hDEnd' hmoK'
  have hmEq : (N m).F.m = (N m).F.q := by
    unfold Farey.m
    exact min_eq_right hqpEnd
  have hct : c * t ≤ t / 3500 := by nlinarith [hc_small, ht]
  refine ⟨?_, ?_⟩
  · intro j hjk hj
    have hrel : k + (j - k) = j := by omega
    have hsub : j - k ≤ m - k := by omega
    have h := hKA.1 (j - k) hsub
    simpa [Ns, hrel] using h
  · intro j hjk hj
    have hrel : k + (j - k) = j := by omega
    have hsub : j - k ≤ m - k := by omega
    have hKlocal := hKA.1 (j - k) hsub
    have hKj :
        ((N j).F.K : ℝ) ≤
          23 / 100 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by
      simpa [Ns, hrel] using hKlocal
    have hqR : 0 < ((N j).F.q : ℝ) := by exact_mod_cast S.hq j hj
    have hqEq : (N j).F.q = (N m).F.q := by
      calc
        (N j).F.q = (N 0).F.q := dl_right_spine_q_constant n N S j hj
        _ = (N m).F.q := (dl_right_spine_q_constant n N S m le_rfl).symm
    have hqtj : ((N j).F.q : ℝ) ≤ t / 3500 := by
      calc
        ((N j).F.q : ℝ) = ((N m).F.q : ℝ) := by exact_mod_cast hqEq
        _ = ((N m).F.m : ℝ) := by exact_mod_cast hmEq.symm
        _ ≤ c * t := hmEnd
        _ ≤ t / 3500 := hct
    have hjj : 2 * ((N j).F.q : ℝ) * j ≤ (N j).F.K := by
      exact_mod_cast right_two_q_j_le n N S j hj
    have hA := hA_core_survival_wide
      ((N j).F.q : ℝ) ((N j).F.K : ℝ) (j : ℝ) t (n : ℝ)
      hqR ht ht3 hqtj hjj hKj
    rwa [mul_div_assoc] at hA


end Sladkey
end DirichletDivisor
