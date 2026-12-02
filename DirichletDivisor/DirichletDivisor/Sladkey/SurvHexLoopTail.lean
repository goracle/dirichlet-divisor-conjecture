import DirichletDivisor.Sladkey.SurvHexLoopRootSpan
import DirichletDivisor.Sladkey.Total

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey


private lemma strip1_w_le (n : ℕ) (N : Node) : (strip1 n N).w ≤ N.w := by
  unfold strip1
  split_ifs <;> simp <;> omega

private lemma strip1_h_le (n : ℕ) (N : Node) : (strip1 n N).h ≤ N.h := by
  unfold strip1
  split_ifs <;> simp <;> omega

private lemma strip2_w_le (n : ℕ) (N : Node) : (strip2 n N).w ≤ N.w := by
  unfold strip2
  split_ifs <;> simp <;> omega

private lemma strip2_h_le (n : ℕ) (N : Node) : (strip2 n N).h ≤ N.h := by
  unfold strip2
  split_ifs <;> simp <;> omega


private theorem loopTail_postStrip_w_le (n : ℕ) (N : Node) :
    (postStrip n N).w ≤ N.w := by
  dsimp [postStrip]
  exact Nat.le_trans (strip2_w_le n (strip1 n N)) (strip1_w_le n N)

private theorem loopTail_postStrip_h_le (n : ℕ) (N : Node) :
    (postStrip n N).h ≤ N.h := by
  dsimp [postStrip]
  exact Nat.le_trans (strip2_h_le n (strip1 n N)) (strip1_h_le n N) 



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

/-- Any root of initial span at most 20 cannot fallback or branch at C=10. -/
theorem run_work_le_11_of_span_le_20
    (n C F s w h c1 c2 : ℕ) (hC : C = 10) (hF : 1 ≤ F)
    (hspan : w + h ≤ 20) :
    (run n C F (mkRoot s w h c1 c2)).work ≤ 11 := by
  let N : Node := mkRoot s w h c1 c2
  have hwp : (postStrip n N).w ≤ w := by
    simpa [N, mkRoot] using loopTail_postStrip_w_le n N
  have hhp : (postStrip n N).h ≤ h := by
    simpa [N, mkRoot] using loopTail_postStrip_h_le n N
  have hnoFallback :
      ∀ k cost, step n C N = .leaf k cost → k.isFallback = false := by
    intro k cost hstep
    cases k with
    | empty => rfl
    | terminal => rfl
    | fallback r =>
      obtain ⟨_, hw, hh⟩ := step_fallback n C N r cost hstep
      rw [hC] at hw hh
      have hwN : 11 ≤ w := by omega
      have hhN : 11 ≤ h := by omega
      omega
  have hnoBranch :
      ∀ cost L R, step n C N = .branch cost L R → False := by
    intro cost L R hstep
    obtain ⟨hw, hh⟩ := step_branch_postStrip_dims_gt n C N L R cost hstep
    rw [hC] at hw hh
    have hwN : 11 ≤ w := by omega
    have hhN : 11 ≤ h := by omega
    omega
  rcases hstep : step n C N with ⟨k, cost⟩ | ⟨cost, L, R⟩
  · have hk : k.isFallback = false := hnoFallback k cost hstep
    have hcost := step_leaf_work n C (by omega) N k cost hstep hk
    have hcost11 : cost ≤ 11 := by
      rw [hC] at hcost
      omega
    have hFsplit : F = (F - 1) + 1 := by omega
    have hrun : (run n C F N).work = cost := by
      rw [hFsplit, run_succ_leaf n C (F - 1) N k cost hstep]
    rw [hrun]
    exact hcost11
  · exact (hnoBranch cost L R hstep).elim

/--
If s+1 > t/11 and t ≥ 132, then s > t/12. The exact emitted-root
span identity and RootSpan.root_A_bound yield (W+H)^2 ≤ 432 < 21^2,
so the natural-number span is at most 20.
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
  have hprod :
      ((rootLoopW n s : ℝ) + rootLoopH n s) ^ 2 * (t / 12) ^ 3
        ≤ t ^ 3 / 4 := by
    calc
      ((rootLoopW n s : ℝ) + rootLoopH n s) ^ 2 * (t / 12) ^ 3
          ≤ ((rootLoopW n s : ℝ) + rootLoopH n s) ^ 2 * (s : ℝ) ^ 3 :=
            mul_le_mul_of_nonneg_left hpow (sq_nonneg _)
      _ ≤ (n : ℝ) / 4 := hA
      _ = t ^ 3 / 4 := by rw [hn]
  have hden : (0 : ℝ) < (t / 12) ^ 3 := by positivity
  have hA2 :
      ((rootLoopW n s : ℝ) + rootLoopH n s) ^ 2 ≤ 432 := by
    have hdiv := (le_div_iff₀ hden).2 hprod
    have hratio : (t : ℝ) ^ 3 / 4 / ((t / 12) ^ 3) = 432 := by
      field_simp
      <;> ring
    rw [hratio] at hdiv
    norm_num at hdiv
    exact hdiv
  let A : ℝ := (rootLoopW n s : ℝ) + rootLoopH n s
  have hA2' : A ^ 2 ≤ 432 := by simpa [A] using hA2
  have hApos : 0 ≤ A := by dsimp [A]; positivity
  have hA21 : A < 21 := by
    by_contra h
    have h21 : 21 ≤ A := by linarith
    have hmul : 0 ≤ (A - 21) * (A + 21) :=
      mul_nonneg (by linarith) (by linarith)
    nlinarith [hA2', hmul]
  have hA21Real :
      ((rootLoopW n s + rootLoopH n s : ℕ) : ℝ) < 21 := by
    simpa [A, Nat.cast_add] using hA21
  have hA21Nat :
      rootLoopW n s + rootLoopH n s < 21 := by
    exact_mod_cast hA21Real
  omega

/-- Every emitted root strictly beyond the s+1=t/11 split costs at most 11. -/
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
    (rootLoop_span_le_20_of_emitted_tail11 n s t hn ht ht132 hs hsR hsTail)


namespace DirichletDivisor
namespace Sladkey

/--
A node of total span at most twenty cannot be a fallback or a branch
when the recursion threshold is ten. This is the control-flow part of
the short-tail root argument; it does not require positivity of either
dimension or any hyperbola estimates.
-/
theorem step_not_fallback_or_branch_of_span_le_20
    (n C : ℕ) (N : Node) (hC : C = 10)
    (hspan : N.w + N.h ≤ 20) :
    (∀ r cost, step n C N = .leaf (.fallback r) cost → False) ∧
      (∀ cost L R, step n C N = .branch cost L R → False) := by
  constructor
  · intro r cost hstep
    obtain ⟨_, hw, hh⟩ := step_fallback n C N r cost hstep
    rw [hC] at hw hh
    have hwp := loopTail_postStrip_w_le n N
    have hhp := loopTail_postStrip_h_le n N
    have hwN : 11 ≤ N.w := by omega
    have hhN : 11 ≤ N.h := by omega
    omega
  · intro cost L R hstep
    obtain ⟨hw, hh⟩ :=
      step_branch_postStrip_dims_gt n C N L R cost hstep
    rw [hC] at hw hh
    have hwp := loopTail_postStrip_w_le n N
    have hhp := loopTail_postStrip_h_le n N
    have hwN : 11 ≤ N.w := by omega
    have hhN : 11 ≤ N.h := by omega
    omega

/--
At threshold ten, total span at most twenty forces a node to be an empty
or terminal leaf. The lemma is deliberately stated at the step level,
so later correctness certificates can consume the exact constructor
without passing through a work-count estimate.
-/
theorem step_empty_or_terminal_of_span_le_20
    (n C : ℕ) (N : Node) (hC : C = 10)
    (hspan : N.w + N.h ≤ 20) :
    (∃ cost, step n C N = .leaf .empty cost) ∨
      (∃ cost, step n C N = .leaf .terminal cost) := by
  have hNo := step_not_fallback_or_branch_of_span_le_20 n C N hC hspan
  rcases hstep : step n C N with ⟨kind, cost⟩ | ⟨cost, L, R⟩
  · cases kind with
    | empty =>
        exact Or.inl ⟨cost, hstep⟩
    | terminal =>
        exact Or.inr ⟨cost, hstep⟩
    | fallback r =>
        exact (hNo.1 r cost hstep).elim
  · exact (hNo.2 cost L R hstep).elim


end Sladkey
end DirichletDivisor
