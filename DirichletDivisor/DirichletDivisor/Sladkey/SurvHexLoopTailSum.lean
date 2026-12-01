import DirichletDivisor.Sladkey.SurvHexLoopTail

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
The actual emitted root range has length at most t. The loop's next candidate
has square-root floor at most xmin, while every emitted candidate has it
strictly above xmin. The cutoff xmin is at least t.
-/
theorem rootLoopLastRoot_le_t
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (hn16 : 16 ≤ n) :
    (rootLoopLastRoot n (rootLoopXMin n) : ℝ) ≤ t := by
  let R : ℕ := rootLoopLastRoot n (rootLoopXMin n)
  by_cases hRzero : R = 0
  · simp [R, hRzero]
    exact ht.le
  · have hRpos : 1 ≤ R := by omega
    have hn9 : 9 ≤ n := by omega
    have hpass := rootLoop_candidate_emitted n (rootLoopXMin n) R hn9 hRpos
      (by simp [R])
    have hxminEq : rootLoopXMin n = ceilCubeRoot (2 * n) :=
      rootLoopXMin_eq_ceilCubeRoot n hn16
    have hceilSpec : (2 * (n : ℝ)) ≤
        (ceilCubeRoot (2 * n) : ℝ) ^ 3 := by
      exact_mod_cast ceilCubeRoot_spec (2 * n)
    have hxminLower : t ≤ (rootLoopXMin n : ℝ) := by
      rw [hxminEq]
      by_contra h
      have hlt : (ceilCubeRoot (2 * n) : ℝ) < t := by linarith
      have hpow :
          (ceilCubeRoot (2 * n) : ℝ) ^ 3 < t ^ 3 :=
        pow_lt_pow_left₀ hlt (by positivity) (by norm_num : (3 : ℕ) ≠ 0)
      nlinarith [hceilSpec, hn]
    have hroot : rootLoopXMin n + 1 ≤ Nat.sqrt (n / (R + 1)) := by
      omega
    have hrootSq :
        (rootLoopXMin n + 1) ^ 2 ≤ n / (R + 1) := by
      simpa [pow_two] using (Nat.le_sqrt).1 hroot
    have hmulAux :
        (rootLoopXMin n + 1) ^ 2 * (R + 1) ≤ n :=
      (Nat.le_div_iff_mul_le (by omega : 0 < R + 1)).1 hrootSq
    have hmul :
        (R + 1) * (rootLoopXMin n + 1) ^ 2 ≤ n := by
      simpa [Nat.mul_comm] using hmulAux
    have hmulR :
        ((R : ℝ) + 1) * ((rootLoopXMin n : ℝ) + 1) ^ 2 ≤ (n : ℝ) := by
      exact_mod_cast hmul
    have hxsq :
        t ^ 2 ≤ ((rootLoopXMin n : ℝ) + 1) ^ 2 := by
      nlinarith [hxminLower]
    have hRmul : ((R : ℝ) + 1) * t ^ 2 ≤ (n : ℝ) := by
      calc
        ((R : ℝ) + 1) * t ^ 2 ≤
            ((R : ℝ) + 1) * ((rootLoopXMin n : ℝ) + 1) ^ 2 :=
          mul_le_mul_of_nonneg_left hxsq (by positivity)
        _ ≤ (n : ℝ) := hmulR
    have hRplus : (R : ℝ) + 1 ≤ t := by
      have hRmul' : ((R : ℝ) + 1) * t ^ 2 ≤ t * t ^ 2 := by
        calc
          ((R : ℝ) + 1) * t ^ 2 ≤ (n : ℝ) := hRmul
          _ = t ^ 3 := hn
          _ = t * t ^ 2 := by ring
      exact le_of_mul_le_mul_right hRmul' (sq_pos_of_pos ht)
    have hRbound : (R : ℝ) ≤ t := by linarith
    simpa [R] using hRbound

/-- The emitted tail after the split s+1 = t/11. -/
noncomputable def rootLoopTailRoots11 (n : ℕ) (t : ℝ) : Finset ℕ :=
  (Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n))).filter
    (fun s => t / 11 < (s : ℝ) + 1)

/--
The sum of all tail-root work is at most 11t. Each emitted tail root has
one-step work at most 11; there are at most t emitted roots in total.
-/
theorem rootLoop_tail11_sum_le_11t
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (ht132 : 132 ≤ t)
    (hn16 : 16 ≤ n) :
    (∑ s ∈ rootLoopTailRoots11 n t,
      ((run n 10 (Nat.sqrt n)
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ)) ≤ 11 * t := by
  let R : ℕ := rootLoopLastRoot n (rootLoopXMin n)
  let S : Finset ℕ := rootLoopTailRoots11 n t
  have hRbound : (R : ℝ) ≤ t := by
    simpa [R] using rootLoopLastRoot_le_t n t hn ht hn16
  have hsub : S ⊆ Finset.Icc 1 R := by
    intro s hs
    have hmem : s ∈ Finset.Icc 1 R ∧ t / 11 < (s : ℝ) + 1 := by
      simpa [S, R, rootLoopTailRoots11] using hs
    exact hmem.1
  have hcard : S.card ≤ R := by
    calc
      S.card ≤ (Finset.Icc 1 R).card := Finset.card_le_card hsub
      _ = R := by simp
  have hpt :
      ∀ s ∈ S,
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ) ≤ 11 := by
    intro s hs
    have hmem : s ∈ Finset.Icc 1 R ∧ t / 11 < (s : ℝ) + 1 := by
      simpa [S, R, rootLoopTailRoots11] using hs
    have hsIcc := Finset.mem_Icc.mp hmem.1
    exact_mod_cast rootLoop_tail11_work_le_11 n s t hn ht ht132
      hsIcc.1 (by simpa [R] using hsIcc.2) hmem.2
  calc
    (∑ s ∈ S,
      ((run n 10 (Nat.sqrt n)
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ))
        ≤ ∑ s ∈ S, (11 : ℝ) := Finset.sum_le_sum hpt
    _ = 11 * (S.card : ℝ) := by simp [mul_comm]
    _ ≤ 11 * (R : ℝ) := by
      apply mul_le_mul_of_nonneg_left (by exact_mod_cast hcard)
      norm_num
    _ ≤ 11 * t := mul_le_mul_of_nonneg_left hRbound (by norm_num)

end Sladkey
end DirichletDivisor
