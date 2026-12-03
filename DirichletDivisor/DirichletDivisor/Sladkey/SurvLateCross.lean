import DirichletDivisor.Sladkey.SurvSpineHKA
import DirichletDivisor.Sladkey.DLSpine

set_option linter.style.whitespace false

/-!
# Sladkey: `hK`, `hA` at the crossing for late entry and for small roots

`dl_*_spine_hKA_from_late_entry` and `dl_*_root_spine_hKA_of_endpoint_all` obtain the long-side
cube bound `ℓ_j³ ≤ (4/25) n` from smallness of the endpoint (`D ≤ 9ct`).  Here that bound is a
hypothesis (`hq3` / `hp3`; at the crossing it follows from the curvature at the parents, as in
`left_hKA_entry_cross`), and the entry index `k` (where `m·ℓ ≥ 50` first holds) is arbitrary.

* `left_hKA_late_cross`, `right_hKA_late_cross`;
* `left_root_hKA_cross`, `right_root_hKA_cross`: root heads, all `s ≥ 1` (prefix + entry `k = 3`
  resp. `k = 6`, or `k = 0` for `s ≥ 7`).
-/

namespace DirichletDivisor
namespace Sladkey

theorem left_hKA_late_cross (n : ℕ) (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (k : ℕ) (hk : k ≤ m) (hmoK : 50 ≤ ((N k).F.p : ℝ) * ((N k).F.q : ℝ))
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hpt0 : ((N 0).F.p : ℝ) ≤ t / 10000)
    (hq3 : ∀ j, j ≤ m → ((N j).F.q : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) / ((N j).F.p : ℝ))) := by
  let Ns : ℕ → Node := fun j => N (k + j)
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
  have hpc : ∀ j, j ≤ m → (N j).F.p = (N 0).F.p := fun j hj =>
    (left_K_ge n N S j hj).1
  have hKs : ∀ j : ℕ, j ≤ m - k →
      ((Ns j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((Ns j).F.p : ℝ) * n)) := by
    have := (left_hKA n Ns S' t ht ht3
      (fun j hj => by
        show ((N (k + j)).F.p : ℝ) ≤ t / 10000
        rw [hpc (k + j) (by omega)]; exact hpt0)
      (fun j hj => by
        show 50 ≤ ((N (k + j)).F.p : ℝ) * ((N (k + j)).F.q : ℝ)
        have h1 : (N (k + j)).F.p = (N k).F.p := by
          rw [hpc (k + j) (by omega), hpc k hk]
        have h2 : (N k).F.q ≤ (N (k + j)).F.q := by
          have hq : ∀ i, k ≤ i → i ≤ m → (N k).F.q ≤ (N i).F.q := by
            intro i hki him
            induction i, hki using Nat.le_induction with
            | base => exact le_rfl
            | succ i hki ih =>
              have ih' := ih (by omega)
              obtain ⟨u, v, hv, hN⟩ := S.step i (by omega)
              have hF : (N (i + 1)).F = (N i).F.leftChild := by
                rw [hN]; simp only [Node.child1, postStrip_F]
              rw [hF, Farey.leftChild_q]
              exact ih'.trans (N i).F.q_lt_D.le
          exact hq (k + j) (by omega) (by omega)
        rw [h1]
        have h2' : ((N k).F.q : ℝ) ≤ ((N (k + j)).F.q : ℝ) := by exact_mod_cast h2
        have hp0' : (0 : ℝ) ≤ ((N k).F.p : ℝ) := Nat.cast_nonneg _
        nlinarith [mul_le_mul_of_nonneg_left h2' hp0'])
      (fun j hj => by
        have h := hq3 (k + j) (by omega)
        have hnR : (0 : ℝ) < (n : ℝ) := by rw [ht3]; positivity
        change ((N (k + j)).F.q : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ)
        nlinarith [h, hnR])).1
    exact this
  have hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by
    intro j hj
    by_cases hkj : k ≤ j
    · have hrel : k + (j - k) = j := by omega
      have h := hKs (j - k) (by omega)
      simpa [Ns, hrel] using h
    · have hjk : j ≤ k := by omega
      have hmono := dl_left_spine_K_mono n N S j k hjk hk
      have hpEq : (N j).F.p = (N k).F.p := by rw [hpc j hj, hpc k hk]
      have hAtK0 := hKs 0 (by omega)
      have hAtK : ((N k).F.K : ℝ) ≤
          39 / 250 * Real.sqrt (Real.sqrt (((N k).F.p : ℝ) * n)) := by
        simpa [Ns] using hAtK0
      rw [← hpEq] at hAtK
      have hmonoR : ((N j).F.K : ℝ) ≤ ((N k).F.K : ℝ) := by exact_mod_cast hmono
      exact hmonoR.trans hAtK
  refine ⟨hK, fun j hj => ?_⟩
  have hpR : (0 : ℝ) < (N j).F.p := by exact_mod_cast S.hp j hj
  have hjj : 2 * ((N j).F.p : ℝ) * j ≤ (N j).F.K := by
    exact_mod_cast left_two_p_j_le n N S j hj
  have hptj : ((N j).F.p : ℝ) ≤ t / 10000 := by rw [hpc j hj]; exact hpt0
  have h := hA_core _ _ (j : ℝ) t _ hpR ht ht3 hptj hjj (hK j hj)
  rwa [mul_div_assoc] at h

theorem right_hKA_late_cross (n : ℕ) (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (k : ℕ) (hk : k ≤ m) (hmoK : 50 ≤ ((N k).F.q : ℝ) * ((N k).F.p : ℝ))
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hqt0 : ((N 0).F.q : ℝ) ≤ t / 10000)
    (hp3 : ∀ j, j ≤ m → ((N j).F.p : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) / ((N j).F.q : ℝ))) := by
  let Ns : ℕ → Node := fun j => N (k + j)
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
  have hqc : ∀ j, j ≤ m → (N j).F.q = (N 0).F.q := fun j hj =>
    (right_K_ge n N S j hj).1
  have hpm : ∀ i, k ≤ i → i ≤ m → (N k).F.p ≤ (N i).F.p := by
    intro i hki him
    induction i, hki using Nat.le_induction with
    | base => exact le_rfl
    | succ i hki ih =>
      have ih' := ih (by omega)
      obtain ⟨u, v, hu, hN⟩ := S.step i (by omega)
      have hF : (N (i + 1)).F = (N i).F.rightChild := by
        rw [hN]; simp only [Node.child2, postStrip_F]
      rw [hF, Farey.rightChild_p]
      exact ih'.trans (N i).F.p_lt_D.le
  have hKs : ∀ j : ℕ, j ≤ m - k →
      ((Ns j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((Ns j).F.q : ℝ) * n)) := by
    have := (right_hKA n Ns S' t ht ht3
      (fun j hj => by
        show ((N (k + j)).F.q : ℝ) ≤ t / 10000
        rw [hqc (k + j) (by omega)]; exact hqt0)
      (fun j hj => by
        show 50 ≤ ((N (k + j)).F.q : ℝ) * ((N (k + j)).F.p : ℝ)
        have h1 : (N (k + j)).F.q = (N k).F.q := by
          rw [hqc (k + j) (by omega), hqc k hk]
        have h2 := hpm (k + j) (by omega) (by omega)
        rw [h1]
        have h2' : ((N k).F.p : ℝ) ≤ ((N (k + j)).F.p : ℝ) := by exact_mod_cast h2
        have hq0' : (0 : ℝ) ≤ ((N k).F.q : ℝ) := Nat.cast_nonneg _
        nlinarith [mul_le_mul_of_nonneg_left h2' hq0'])
      (fun j hj => by
        have h := hp3 (k + j) (by omega)
        have hnR : (0 : ℝ) < (n : ℝ) := by rw [ht3]; positivity
        change ((N (k + j)).F.p : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ)
        nlinarith [h, hnR])).1
    exact this
  have hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by
    intro j hj
    by_cases hkj : k ≤ j
    · have hrel : k + (j - k) = j := by omega
      have h := hKs (j - k) (by omega)
      simpa [Ns, hrel] using h
    · have hjk : j ≤ k := by omega
      have hmono := dl_right_spine_K_mono n N S j k hjk hk
      have hqEq : (N j).F.q = (N k).F.q := by rw [hqc j hj, hqc k hk]
      have hAtK0 := hKs 0 (by omega)
      have hAtK : ((N k).F.K : ℝ) ≤
          39 / 250 * Real.sqrt (Real.sqrt (((N k).F.q : ℝ) * n)) := by
        simpa [Ns] using hAtK0
      rw [← hqEq] at hAtK
      have hmonoR : ((N j).F.K : ℝ) ≤ ((N k).F.K : ℝ) := by exact_mod_cast hmono
      exact hmonoR.trans hAtK
  refine ⟨hK, fun j hj => ?_⟩
  have hqR : (0 : ℝ) < (N j).F.q := by exact_mod_cast S.hq j hj
  have hjj : 2 * ((N j).F.q : ℝ) * j ≤ (N j).F.K := by
    exact_mod_cast right_two_q_j_le n N S j hj
  have hqtj : ((N j).F.q : ℝ) ≤ t / 10000 := by rw [hqc j hj]; exact hqt0
  have h := hA_core _ _ (j : ℝ) t _ hqR ht ht3 hqtj hjj (hK j hj)
  rwa [mul_div_assoc] at h

theorem left_root_hKA_cross (n : ℕ) (s : ℕ) (hs : 1 ≤ s) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m) (hroot0 : (N 0).F = rootS s)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hst : (s : ℝ) + 1 ≤ t / 10000)
    (hq3 : ∀ j, j ≤ m → ((N j).F.q : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) / ((N j).F.p : ℝ))) := by
  have hp0 : (N 0).F.p = s + 1 := by
    rw [hroot0]; simp [rootS, Farey.p]
  have hq0 : (N 0).F.q = s := by
    rw [hroot0]; simp [rootS, Farey.q]
  have hpt0 : ((N 0).F.p : ℝ) ≤ t / 10000 := by
    rw [hp0]; push_cast; exact hst
  by_cases hs7 : 7 ≤ s
  · refine left_hKA_late_cross n N S 0 (by omega) ?_ t ht ht3 hpt0 hq3
    rw [hp0, hq0]
    have hmoR : (56 : ℝ) ≤ ((s : ℝ) + 1) * s := by
      have : 8 * 7 ≤ (s + 1) * s := Nat.mul_le_mul (by omega) (by omega)
      exact_mod_cast (by omega : 56 ≤ (s + 1) * s)
    push_cast
    linarith
  · have hs6 : s ≤ 6 := by omega
    have hsR : (2 : ℝ) ≤ (s : ℝ) + 1 := by
      exact_mod_cast (show 2 ≤ s + 1 by omega)
    have ht20000 : 20000 ≤ t := by nlinarith [hst, hsR]
    have hPrefix := dl_left_root_prefix_hKA n s hs hs6 N S hroot0 t ht3 ht20000
    by_cases hm3 : 3 ≤ m
    · have hp3 : (N 3).F.p = s + 1 := by
        rw [dl_left_spine_p_constant n N S 3 hm3, hroot0]
        simp [rootS, Farey.p]
      have hq3' : (N 3).F.q = 16 * s + 12 := by
        rw [dl_left_spine_q_formula n N S 3 hm3, hroot0]
        simp [rootS, Farey.q, Farey.K, Farey.p]
        ring
      have hprod : 2 * 28 ≤ (s + 1) * (16 * s + 12) :=
        Nat.mul_le_mul (by omega) (by omega)
      have hmoK : 50 ≤ ((N 3).F.p : ℝ) * ((N 3).F.q : ℝ) := by
        rw [hp3, hq3']
        exact_mod_cast (by omega : 50 ≤ (s + 1) * (16 * s + 12))
      have hLate := left_hKA_late_cross n N S 3 hm3 hmoK t ht ht3 hpt0 hq3
      refine ⟨fun j hj => ?_, fun j hj => ?_⟩
      · by_cases hj2 : j ≤ 2
        · exact hPrefix.1 j hj hj2
        · exact hLate.1 j hj
      · by_cases hj2 : j ≤ 2
        · exact hPrefix.2 j hj hj2
        · exact hLate.2 j hj
    · have hm2 : m ≤ 2 := by omega
      exact ⟨fun j hj => hPrefix.1 j hj (by omega), fun j hj => hPrefix.2 j hj (by omega)⟩

theorem right_root_hKA_cross (n : ℕ) (s : ℕ) (hs : 1 ≤ s) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m) (hroot0 : (N 0).F = rootS s)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hst : (s : ℝ) + 1 ≤ t / 10000)
    (hp3 : ∀ j, j ≤ m → ((N j).F.p : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) / ((N j).F.q : ℝ))) := by
  have hq0 : (N 0).F.q = s := by
    rw [hroot0]; simp [rootS, Farey.q]
  have hp0 : (N 0).F.p = s + 1 := by
    rw [hroot0]; simp [rootS, Farey.p]
  have hqt0 : ((N 0).F.q : ℝ) ≤ t / 10000 := by
    rw [hq0]; linarith
  by_cases hs7 : 7 ≤ s
  · refine right_hKA_late_cross n N S 0 (by omega) ?_ t ht ht3 hqt0 hp3
    rw [hp0, hq0]
    have hmoR : (56 : ℝ) ≤ (s : ℝ) * ((s : ℝ) + 1) := by
      have : 7 * 8 ≤ s * (s + 1) := Nat.mul_le_mul (by omega) (by omega)
      exact_mod_cast (by omega : 56 ≤ s * (s + 1))
    push_cast
    linarith
  · have hs6 : s ≤ 6 := by omega
    have hsR : (2 : ℝ) ≤ (s : ℝ) + 1 := by
      exact_mod_cast (show 2 ≤ s + 1 by omega)
    have ht20000 : 20000 ≤ t := by nlinarith [hst, hsR]
    have hPrefix := dl_right_root_prefix_hKA n s hs hs6 N S hroot0 t ht3 ht20000
    by_cases hm6 : 6 ≤ m
    · have hq6 : (N 6).F.q = s := by
        rw [dl_right_spine_q_constant n N S 6 hm6, hroot0]
        simp [rootS, Farey.q]
      have hp6 : (N 6).F.p = 49 * s + 7 := by
        rw [dl_right_spine_p_formula n N S 6 hm6, hroot0]
        simp [rootS, Farey.p, Farey.K, Farey.q]
        ring
      have hprod : 1 * 56 ≤ s * (49 * s + 7) := Nat.mul_le_mul hs (by omega)
      have hmoK : 50 ≤ ((N 6).F.q : ℝ) * ((N 6).F.p : ℝ) := by
        rw [hq6, hp6]
        exact_mod_cast (by omega : 50 ≤ s * (49 * s + 7))
      have hLate := right_hKA_late_cross n N S 6 hm6 hmoK t ht ht3 hqt0 hp3
      refine ⟨fun j hj => ?_, fun j hj => ?_⟩
      · by_cases hj5 : j ≤ 5
        · exact hPrefix.1 j hj hj5
        · exact hLate.1 j hj
      · by_cases hj5 : j ≤ 5
        · exact hPrefix.2 j hj hj5
        · exact hLate.2 j hj
    · have hm5 : m ≤ 5 := by omega
      exact ⟨fun j hj => hPrefix.1 j hj (by omega), fun j hj => hPrefix.2 j hj (by omega)⟩

end Sladkey
end DirichletDivisor
