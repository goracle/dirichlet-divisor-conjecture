import DirichletDivisor.Sladkey.SurvHexLoopRootSpan
import DirichletDivisor.Sladkey.Total

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- Stripping can only decrease the width. -/
theorem postStrip_w_le (n : ℕ) (N : Node) :
    (postStrip n N).w ≤ N.w := by
  unfold postStrip strip2 strip1
  dsimp only
  split_ifs <;> omega

/-- Stripping can only decrease the height. -/
theorem postStrip_h_le (n : ℕ) (N : Node) :
    (postStrip n N).h ≤ N.h := by
  unfold postStrip strip2 strip1
  dsimp only
  split_ifs <;> omega

/-- A branch can occur only when both post-strip dimensions exceed the threshold. -/
theorem step_branch_postStrip_dims_gt
    (n C : ℕ) (N L R : Node) (w : ℕ)
    (h : step n C N = .branch w L R) :
    C < (postStrip n N).w ∧ C < (postStrip n N).h := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  omega

/--
If the initial width plus height is at most 18, the actual recursion step
cannot branch or fall back when C=10. It must be an empty or terminal leaf,
whose charged work is at most 11.
-/
theorem run_work_le_11_of_span_le_18
    (n C F s w h c1 c2 : ℕ) (hC : C = 10) (hF : 1 ≤ F)
    (hspan : w + h ≤ 18) :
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
  have hrun : (run n C F N).work = cost := by
    have hFsplit : F = (F - 1) + 1 := by omega
    rw [hFsplit, run_succ_leaf n C (F - 1) N k cost hstep]
    simp [hk]
  dsimp [N]
  rw [hrun]
  exact hcost11

/--
For a root in the tail s+1 > t/10, the exact span identity forces
W+H ≤ 18 once t ≥ 110. This is the integer form of
(W+H)^2 s^3 ≤ n/4 and s > t/11.
-/
theorem rootLoop_span_le_18_of_emitted_tail
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (ht110 : 110 ≤ t)
    (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n))
    (hsTail : t / 10 < (s : ℝ) + 1) :
    rootLoopW n s + rootLoopH n s ≤ 18 := by
  have hn0 : 0 < n := by
    have hnR : (0 : ℝ) < n := by rw [hn]; positivity
    exact_mod_cast hnR
  have hn16 : 16 ≤ n := by
    have hlarge : (110 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht110 3
    have hnR : (16 : ℝ) ≤ (n : ℝ) := by rw [hn]; nlinarith [hlarge]
    exact_mod_cast hnR
  have hWH := rootLoopWH_of_emitted n s hn16 hs hsR
  have hA := root_A_bound n s (rootLoopW n s) (rootLoopH n s) hs hn0 hWH
  have hsLower : t / 11 < (s : ℝ) := by
    have h1 : t / 11 ≤ t / 10 - 1 := by nlinarith [ht110]
    have h2 : t / 10 - 1 < (s : ℝ) := by linarith
    exact h1.trans_lt h2
  have hpow : (t / 11) ^ 3 ≤ (s : ℝ) ^ 3 :=
    pow_le_pow_left₀ (by positivity) hsLower.le 3
  have hprod : ((rootLoopW n s : ℝ) + rootLoopH n s) ^ 2 * (t / 11) ^ 3
      ≤ t ^ 3 / 4 := by
    calc
      ((rootLoopW n s : ℝ) + rootLoopH n s) ^ 2 * (t / 11) ^ 3
          ≤ ((rootLoopW n s : ℝ) + rootLoopH n s) ^ 2 * (s : ℝ) ^ 3 :=
            mul_le_mul_of_nonneg_left hpow (sq_nonneg _)
      _ ≤ (n : ℝ) / 4 := hA
      _ = t ^ 3 / 4 := by rw [hn]
  have hden : (0 : ℝ) < (t / 11) ^ 3 := by positivity
  have hA2 : ((rootLoopW n s : ℝ) + rootLoopH n s) ^ 2 ≤ 1331 / 4 := by
    have hdiv := (le_div_iff₀ hden).2 hprod
    have hratio : (t : ℝ) ^ 3 / 4 / ((t / 11) ^ 3) = 1331 / 4 := by
      field_simp
      <;> ring
    rw [hratio] at hdiv
    exact hdiv
  have hA2lt :
      ((rootLoopW n s : ℝ) + rootLoopH n s) ^ 2 < (19 : ℝ) ^ 2 := by
    norm_num at hA2 ⊢
    linarith
  have hA19 : ((rootLoopW n s : ℝ) + rootLoopH n s) < 19 := by
    by_contra h
    have h19 : (19 : ℝ) ≤ (rootLoopW n s : ℝ) + rootLoopH n s := by linarith
    have hsq : (19 : ℝ) ^ 2 ≤
        ((rootLoopW n s : ℝ) + rootLoopH n s) ^ 2 := by nlinarith
    nlinarith [hA2lt, hsq]
  have hA18 : ((rootLoopW n s : ℝ) + rootLoopH n s) ≤ 18 := by linarith
  exact_mod_cast hA18

/-- Actual total work of any emitted tail root is at most 11. -/
theorem rootLoop_tail_work_le_11
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (ht110 : 110 ≤ t)
    (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n))
    (hsTail : t / 10 < (s : ℝ) + 1) :
    (run n 10 (Nat.sqrt n)
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))).work ≤ 11 := by
  apply run_work_le_11_of_span_le_18 n 10 (Nat.sqrt n) s
    (rootLoopW n s) (rootLoopH n s) (rootLoopC1 n s) (rootLoopC2 n s)
    rfl (by
      have hn0 : 0 < n := by
        have hnR : (0 : ℝ) < n := by rw [hn]; positivity
        exact_mod_cast hnR
      have hsqrtpos : 0 < Nat.sqrt n := Nat.sqrt_pos.2 hn0
      omega)
    (rootLoop_span_le_18_of_emitted_tail n s t hn ht ht110 hs hsR hsTail)

end Sladkey
end DirichletDivisor
