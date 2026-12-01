import DirichletDivisor.Sladkey.SurvHexLoopTailSum

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
For the slightly earlier split at s+1 = t/11, the tail still has tiny
root span. If s+1 > t/11 and t ≥ 132, then s > t/12, so
(W+H)^2 ≤ 1728/4 = 432 < 21^2. Hence W+H ≤ 20.
-/
theorem rootLoop_span_le_20_of_emitted_tail11
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (ht132 : 132 ≤ t)
    (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n))
    (hsTail : t / 11 < (s : ℝ) + 1) :
    rootLoopW n s + rootLoopH n s ≤ 20 := by
  have hn0 : 0 < n := by
    have hnR : (0 : ℝ) < n := by rw [hn]; positivity
    exact_mod_cast hnR
  have hn16 : 16 ≤ n := by
    have hlarge : (132 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht132 3
    have hnR : (16 : ℝ) ≤ (n : ℝ) := by rw [hn]; nlinarith [hlarge]
    exact_mod_cast hnR
  have hWH := rootLoopWH_of_emitted n s hn16 hs hsR
  have hA := root_A_bound n s (rootLoopW n s) (rootLoopH n s) hs hn0 hWH
  have hsLower : t / 12 < (s : ℝ) := by
    have h1 : t / 12 ≤ t / 11 - 1 := by nlinarith [ht132]
    have h2 : t / 11 - 1 < (s : ℝ) := by linarith
    exact h1.trans_lt h2
  have hpow : (t / 12) ^ 3 ≤ (s : ℝ) ^ 3 :=
    pow_le_pow_left₀ (by positivity) hsLower.le 3
  have hprod : ((rootLoopW n s : ℝ) + rootLoopH n s) ^ 2 * (t / 12) ^ 3
      ≤ t ^ 3 / 4 := by
    calc
      ((rootLoopW n s : ℝ) + rootLoopH n s) ^ 2 * (t / 12) ^ 3
          ≤ ((rootLoopW n s : ℝ) + rootLoopH n s) ^ 2 * (s : ℝ) ^ 3 :=
            mul_le_mul_of_nonneg_left hpow (sq_nonneg _)
      _ ≤ (n : ℝ) / 4 := hA
      _ = t ^ 3 / 4 := by rw [hn]
  have hden : (0 : ℝ) < (t / 12) ^ 3 := by positivity
  have hA2 : ((rootLoopW n s : ℝ) + rootLoopH n s) ^ 2 ≤ 1728 / 4 := by
    have hdiv := (le_div_iff₀ hden).2 hprod
    have hratio : (t : ℝ) ^ 3 / 4 / ((t / 12) ^ 3) = 1728 / 4 := by
      field_simp
      <;> ring
    rw [hratio] at hdiv
    exact hdiv
  have hA2lt :
      ((rootLoopW n s : ℝ) + rootLoopH n s) ^ 2 < (21 : ℝ) ^ 2 := by
    norm_num at hA2 ⊢
    linarith
  have hA21 : ((rootLoopW n s : ℝ) + rootLoopH n s) < 21 := by
    by_contra h
    have h21 : (21 : ℝ) ≤ (rootLoopW n s : ℝ) + rootLoopH n s := by linarith
    have hsq : (21 : ℝ) ^ 2 ≤
        ((rootLoopW n s : ℝ) + rootLoopH n s) ^ 2 := by nlinarith
    nlinarith [hA2lt, hsq]
  have hA20 : ((rootLoopW n s : ℝ) + rootLoopH n s) ≤ 20 := by linarith
  exact_mod_cast hA20

/--
If initial width plus height is at most 20, the post-strip dimensions
cannot both exceed 10. Thus the step is an empty or terminal leaf of
work at most 11.
-/
theorem run_work_le_11_of_span_le_20
    (n C F s w h c1 c2 : ℕ) (hC : C = 10) (hF : 1 ≤ F)
    (hspan : w + h ≤ 20) :
    (run n C F (mkRoot s w h c1 c2)).work ≤ 11 := by
  let N : Node := mkRoot s w h c1 c2
  have hleaf : ∃ k cost, step n C N = .leaf k cost ∧ k.isFallback = false := by
    rcases hs : step n C N with ⟨k, cost⟩ | ⟨cost, L, R⟩
    · refine ⟨k, cost, hs, ?_⟩
      rcases k with _ | _ | r
      · simp [LeafKind.isFallback]
      · simp [LeafKind.isFallback]
      · exfalso
        obtain ⟨_, hw, hh⟩ := step_fallback n C N r cost hs
        rw [hC] at hw hh
        have hwp := postStrip_w_le n N
        have hhp := postStrip_h_le n N
        dsimp [N] at hwp hhp
        omega
    · exfalso
      obtain ⟨hw, hh⟩ := step_branch_postStrip_dims_gt n C N L R cost hs
      rw [hC] at hw hh
      have hwp := postStrip_w_le n N
      have hhp := postStrip_h_le n N
      dsimp [N] at hwp hhp
      omega
  obtain ⟨k, cost, hstep, hk⟩ := hleaf
  have hcost := step_leaf_work n C (by omega) N k cost hstep hk
  have hcost11 : cost ≤ 11 := by
    rw [hC] at hcost
    omega
  have hFsplit : F = (F - 1) + 1 := by omega
  have hrun : (run n C F N).work = cost := by
    rw [hFsplit, run_succ_leaf n C (F - 1) N k cost hstep]
    simp [hk]
  dsimp [N]
  rw [hrun]
  exact hcost11

/-- Every emitted root strictly beyond the t/11 split has one-step work at most 11. -/
theorem rootLoop_tail11_work_le_11
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (ht132 : 132 ≤ t)
    (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n))
    (hsTail : t / 11 < (s : ℝ) + 1) :
    (run n 10 (Nat.sqrt n)
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))).work ≤ 11 := by
  apply run_work_le_11_of_span_le_20 n 10 (Nat.sqrt n) s
    (rootLoopW n s) (rootLoopH n s) (rootLoopC1 n s) (rootLoopC2 n s)
    rfl (by
      have hn0 : 0 < n := by
        have hnR : (0 : ℝ) < n := by rw [hn]; positivity
        exact_mod_cast hnR
      have hsqrtpos : 0 < Nat.sqrt n := Nat.sqrt_pos.2 hn0
      omega)
    (by
      have h20 := rootLoop_span_le_20_of_emitted_tail11 n s t hn ht ht132 hs hsR hsTail
      omega)

/-- The emitted tail after the s+1=t/11 split. -/
def rootLoopTailRoots11 (n : ℕ) (t : ℝ) : Finset ℕ :=
  (Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n))).filter
    (fun s => t / 11 < (s : ℝ) + 1)

/-- Total work in the emitted t/11 tail is at most 11t. -/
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
    exact (Finset.mem_filter.mp (by simpa [S, rootLoopTailRoots11, R] using hs)).1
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
    have hmem := Finset.mem_filter.mp (by simpa [S] using hs)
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
