import DirichletDivisor.Sladkey.DLSpineRootSurvivalWide
import DirichletDivisor.Sladkey.SurvSpineHKA

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

private theorem cube_le_25_144_of_le_t4000
    (n : ℕ) (x t : ℝ)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hx0 : 0 ≤ x) (hxt : x ≤ t / 4000) :
    x ^ 3 ≤ (25 / 144 : ℝ) * (n : ℝ) := by
  have hpow := pow_le_pow_left₀ hx0 hxt 3
  have hscale : (1 / (4000 : ℝ) ^ 3) ≤ (25 / 144 : ℝ) := by norm_num
  calc
    x ^ 3 ≤ (t / 4000) ^ 3 := hpow
    _ = (1 / (4000 : ℝ) ^ 3) * t ^ 3 := by ring
    _ ≤ (25 / 144 : ℝ) * t ^ 3 :=
      mul_le_mul_of_nonneg_right hscale (by positivity)
    _ = (25 / 144 : ℝ) * (n : ℝ) := by rw [← ht3]



private theorem cube_le_25_144_of_le_t2000
    (n : ℕ) (x t : ℝ)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hx0 : 0 ≤ x) (hxt : x ≤ t / 2000) :
    x ^ 3 ≤ (25 / 144 : ℝ) * (n : ℝ) := by
  have hpow := pow_le_pow_left₀ hx0 hxt 3
  have hscale : (1 / (2000 : ℝ) ^ 3) ≤ (25 / 144 : ℝ) := by norm_num
  calc
    x ^ 3 ≤ (t / 2000) ^ 3 := hpow
    _ = (1 / (2000 : ℝ) ^ 3) * t ^ 3 := by ring
    _ ≤ (25 / 144 : ℝ) * t ^ 3 :=
      mul_le_mul_of_nonneg_right hscale (by positivity)
    _ = (25 / 144 : ℝ) * (n : ℝ) := by rw [← ht3]


/-- Root-start left HKA estimates through a cubic crossing. The small roots
use a fixed three-step prefix; after the product-50 entry, the cross-survival
estimate supplies the full wide chain bounds. -/
theorem dl_left_root_spine_hKA_cross_survival_wide
    (n : ℕ) (hn_pos : 0 < n) (s : ℕ) (hs : 1 ≤ s)
    (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (t : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hp0t : ((N 0).F.p : ℝ) ≤ t / 4000)
    (hDpar : ∀ j, j < m → 25 * (N j).F.D ^ 3 < 4 * n) :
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
  · have hmoNat : 50 ≤ s * (s + 1) := by
      have h1 : 7 * 8 ≤ s * (s + 1) :=
        Nat.mul_le_mul (by omega) (by omega)
      omega
    have hmo0 :
        50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ) := by
      rw [hroot0]
      simp only [rootS, Farey.p, Farey.q]
      push_cast
      have hmoR : (50 : ℝ) ≤ (s : ℝ) * ((s : ℝ) + 1) := by
        exact_mod_cast hmoNat
      nlinarith [hmoR]
    have hq0 : ((N 0).F.q : ℝ) ^ 3 ≤
        (25 / 144 : ℝ) * (n : ℝ) := by
      have hqle : ((N 0).F.q : ℝ) ≤ t / 4000 := by
        have hF : (N 0).F.q ≤ (N 0).F.p := by
          rw [hroot0]
          simp only [rootS, Farey.p, Farey.q]
          omega
        have hF' : ((N 0).F.q : ℝ) ≤ ((N 0).F.p : ℝ) := by
          exact_mod_cast hF
        exact hF'.trans hp0t
      exact cube_le_25_144_of_le_t4000 n
        ((N 0).F.q : ℝ) t ht ht3 (by positivity) hqle
    exact left_hKA_entry_cross_survival_wide n hn_pos N S t ht ht3
      hp0t hmo0 hq0 hDpar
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
      have hmoNat : 50 ≤ (s + 1) * (16 * s + 12) := by
        have h1 : 2 ≤ s + 1 := by omega
        have h2 : 28 ≤ 16 * s + 12 := by omega
        have hprod := Nat.mul_le_mul h1 h2
        omega
      have hmo3 : 50 ≤ ((N 3).F.p : ℝ) * ((N 3).F.q : ℝ) := by
        rw [hp3, hq3]
        exact_mod_cast hmoNat
      have hq3Cube : ((N 3).F.q : ℝ) ^ 3 ≤
          (25 / 144 : ℝ) * (n : ℝ) := by
        have hq3Nat : 16 * s + 12 ≤ 108 := by omega
        have hq3R : ((N 3).F.q : ℝ) ≤ 108 := by
          rw [hq3]
          exact_mod_cast hq3Nat
        have hpow3 : ((N 3).F.q : ℝ) ^ 3 ≤ (108 : ℝ) ^ 3 :=
          pow_le_pow_left₀ (by positivity) hq3R 3
        have hsmall : (108 : ℝ) ^ 3 ≤
            (25 / 144 : ℝ) * (500 : ℝ) ^ 4 := by norm_num
        have hn500' : (500 : ℝ) ^ 4 ≤ (n : ℝ) := hn500
        exact hpow3.trans (hsmall.trans
          (mul_le_mul_of_nonneg_left hn500' (by norm_num)))
      have hp3t : ((N 3).F.p : ℝ) ≤ t / 4000 := by
        have hpc : (N 3).F.p = (N 0).F.p :=
          dl_left_spine_p_constant n N S 3 hm3
        rw [hpc]
        exact hp0t
      let Ns : ℕ → Node := fun j => N (3 + j)
      have hlast : 3 + (m - 3) = m := by omega
      have S' : IsLeftSpine n Ns (m - 3) := by
        refine ⟨?_, ?_, ?_, ?_⟩
        · intro j hj
          obtain ⟨u, v, hv, hN⟩ := S.step (3 + j) (by omega)
          refine ⟨u, v, hv, ?_⟩
          simpa [Ns, Nat.add_assoc] using hN
        · intro j hj
          exact S.inv (3 + j) (by omega)
        · intro j hj
          exact S.hpos (3 + j) (by omega)
        · intro j hj
          exact S.hp (3 + j) (by omega)
      have hDpar' : ∀ j, j < m - 3 →
          25 * (Ns j).F.D ^ 3 < 4 * n := by
        intro j hj
        simpa [Ns] using hDpar (3 + j) (by omega)
      have hLate := left_hKA_entry_cross_survival_wide
        n hn_pos Ns S' t ht ht3 hp3t hmo3 hq3Cube hDpar'
      have hKall : ∀ j : ℕ, j ≤ m →
          ((N j).F.K : ℝ) ≤
            23 / 100 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by
        intro j hj
        by_cases hj2 : j ≤ 2
        · have hsmall := hPrefix.1 j hj hj2
          have hY : 0 ≤ Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by positivity
          nlinarith [hsmall, hY]
        · have hj3 : 3 ≤ j := by omega
          have hrel : 3 + (j - 3) = j := by omega
          simpa [Ns, hrel] using hLate.1 (j - 3) (by omega)
      refine ⟨hKall, ?_⟩
      intro j hj
      have hpNat := S.hp j hj
      have hpR : (0 : ℝ) < ((N j).F.p : ℝ) := by exact_mod_cast hpNat
      have hpEq : (N j).F.p = (N 0).F.p :=
        dl_left_spine_p_constant n N S j hj
      have hpScale : ((N j).F.p : ℝ) ≤ t / 4000 := by
        have hpEqR : ((N j).F.p : ℝ) = ((N 0).F.p : ℝ) := by exact_mod_cast hpEq
        rw [hpEqR]
        exact hp0t
      have hjj : 2 * ((N j).F.p : ℝ) * (j : ℝ) ≤ (N j).F.K := by
        exact_mod_cast left_two_p_j_le n N S j hj
      have hA := hA_core_survival_wide
        ((N j).F.p : ℝ) ((N j).F.K : ℝ) (j : ℝ) t (n : ℝ)
        hpR ht ht3 hpScale hjj (hKall j hj)
      rwa [mul_div_assoc] at hA
    · have hm2 : m ≤ 2 := by omega
      refine ⟨?_, ?_⟩
      · intro j hj
        have hsmall := hPrefix.1 j hj (by omega)
        have hY : 0 ≤ Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by positivity
        nlinarith [hsmall, hY]
      · intro j hj
        exact hPrefix.2 j hj (by omega)

/-- Root-start right HKA estimates through a cubic crossing. -/
theorem dl_right_root_spine_hKA_cross_survival_wide
    (n : ℕ) (hn_pos : 0 < n) (s : ℕ) (hs : 1 ≤ s)
    (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (t : ℝ) (ht : 0 < t) (ht4000 : 4000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hq0t : ((N 0).F.q : ℝ) ≤ t / 4000)
    (hDpar : ∀ j, j < m → 25 * (N j).F.D ^ 3 < 4 * n) :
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
  · have hmoNat : 50 ≤ s * (s + 1) := by
      have h1 : 7 * 8 ≤ s * (s + 1) :=
        Nat.mul_le_mul (by omega) (by omega)
      omega
    have hmo0 :
        50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ) := by
      rw [hroot0]
      simp only [rootS, Farey.q, Farey.p]
      push_cast
      have hmoR : (50 : ℝ) ≤ (s : ℝ) * ((s : ℝ) + 1) := by
        exact_mod_cast hmoNat
      nlinarith [hmoR]
    have hp0 : ((N 0).F.p : ℝ) ^ 3 ≤
        (25 / 144 : ℝ) * (n : ℝ) := by
      have hpq : (N 0).F.p = (N 0).F.q + 1 := by
        rw [hroot0]
        simp only [rootS, Farey.p, Farey.q]
        omega
      have hpqR : ((N 0).F.p : ℝ) = ((N 0).F.q : ℝ) + 1 := by
        exact_mod_cast hpq
      have h1 : (1 : ℝ) ≤ t / 4000 := by linarith [ht4000]
      have hple : ((N 0).F.p : ℝ) ≤ t / 2000 := by
        rw [hpqR]
        linarith
      exact cube_le_25_144_of_le_t2000 n
        ((N 0).F.p : ℝ) t ht ht3 (by positivity) hple
    exact right_hKA_entry_cross_survival_wide n hn_pos N S t ht ht3
      hq0t hmo0 hp0 hDpar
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
      have hmoNat : 50 ≤ s * (49 * s + 7) := by
        have h1 : 1 ≤ s := hs
        have h2 : 56 ≤ 49 * s + 7 := by omega
        have hprod := Nat.mul_le_mul h1 h2
        omega
      have hmo6 : 50 ≤ ((N 6).F.q : ℝ) * ((N 6).F.p : ℝ) := by
        rw [hq6, hp6]
        exact_mod_cast hmoNat
      have hp6Cube : ((N 6).F.p : ℝ) ^ 3 ≤
          (25 / 144 : ℝ) * (n : ℝ) := by
        have hp6Nat : 49 * s + 7 ≤ 301 := by omega
        have hp6R : ((N 6).F.p : ℝ) ≤ 301 := by
          rw [hp6]
          exact_mod_cast hp6Nat
        have hpow6 : ((N 6).F.p : ℝ) ^ 3 ≤ (301 : ℝ) ^ 3 :=
          pow_le_pow_left₀ (by positivity) hp6R 3
        have hsmall : (301 : ℝ) ^ 3 ≤
            (25 / 144 : ℝ) * (500 : ℝ) ^ 4 := by norm_num
        exact hpow6.trans (hsmall.trans
          (mul_le_mul_of_nonneg_left hn500 (by norm_num)))
      have hq6t : ((N 6).F.q : ℝ) ≤ t / 4000 := by
        have hqc : (N 6).F.q = (N 0).F.q :=
          dl_right_spine_q_constant n N S 6 hm6
        rw [hqc]
        exact hq0t
      let Ns : ℕ → Node := fun j => N (6 + j)
      have hlast : 6 + (m - 6) = m := by omega
      have S' : IsRightSpine n Ns (m - 6) := by
        refine ⟨?_, ?_, ?_, ?_⟩
        · intro j hj
          obtain ⟨u, v, hu, hN⟩ := S.step (6 + j) (by omega)
          refine ⟨u, v, hu, ?_⟩
          simpa [Ns, Nat.add_assoc] using hN
        · intro j hj
          exact S.inv (6 + j) (by omega)
        · intro j hj
          exact S.hpos (6 + j) (by omega)
        · intro j hj
          exact S.hq (6 + j) (by omega)
      have hDpar' : ∀ j, j < m - 6 →
          25 * (Ns j).F.D ^ 3 < 4 * n := by
        intro j hj
        simpa [Ns] using hDpar (6 + j) (by omega)
      have hLate := right_hKA_entry_cross_survival_wide
        n hn_pos Ns S' t ht ht3 hq6t hmo6 hp6Cube hDpar'
      have hKall : ∀ j : ℕ, j ≤ m →
          ((N j).F.K : ℝ) ≤
            23 / 100 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by
        intro j hj
        by_cases hj5 : j ≤ 5
        · have hsmall := hPrefix.1 j hj hj5
          have hY : 0 ≤ Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by positivity
          nlinarith [hsmall, hY]
        · have hj6 : 6 ≤ j := by omega
          have hrel : 6 + (j - 6) = j := by omega
          simpa [Ns, hrel] using hLate.1 (j - 6) (by omega)
      refine ⟨hKall, ?_⟩
      intro j hj
      have hqNat := S.hq j hj
      have hqR : (0 : ℝ) < ((N j).F.q : ℝ) := by exact_mod_cast hqNat
      have hqEq : (N j).F.q = (N 0).F.q :=
        dl_right_spine_q_constant n N S j hj
      have hqScale : ((N j).F.q : ℝ) ≤ t / 4000 := by
        have hqEqR : ((N j).F.q : ℝ) = ((N 0).F.q : ℝ) := by exact_mod_cast hqEq
        rw [hqEqR]
        exact hq0t
      have hjj : 2 * ((N j).F.q : ℝ) * (j : ℝ) ≤ (N j).F.K := by
        exact_mod_cast right_two_q_j_le n N S j hj
      have hA := hA_core_survival_wide
        ((N j).F.q : ℝ) ((N j).F.K : ℝ) (j : ℝ) t (n : ℝ)
        hqR ht ht3 hqScale hjj (hKall j hj)
      rwa [mul_div_assoc] at hA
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
