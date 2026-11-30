import DirichletDivisor.Sladkey.SpineEps

set_option linter.style.whitespace false

/-!
# Sladkey: spine entry data `e₀`, `g₀` for a non-root entry  (`h1_removed` Lemma 3)

A left spine whose entry `N₀` has a (non-root) parent `P₀` must have `P₀` a right child of some `P`
(a left child would continue the same spine).  Then

* `ε₁(N₀) = ε₁(postStrip P₀) ≤ ε₁(P₀) + 1 ≤ 6 ≤ 13/2`   (`ε₁(P₀) ≤ 5` from `step_branch_R_eps1_le_five`),
* `g(N₀) > −3`                                          (`g(P₀) > −2`, `g_left_gt`).

The right spine is the mirror (`ε₂`, `g_w`).  The step lemmas below add `v₆ ≤ h` / `u₇ ≤ w`
(the `hv`, `hu` of `g_left_gt`, `gw_right_gt`) to the shape lemmas of `Prop6Left`, `Prop6RightH`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem stepCore_branch_L_le (n C : ℕ) (N2 L R : Node) (w : ℕ)
    (h : stepCore n C N2 = .branch w L R) :
    ∃ v4 : ℕ, (v4 : ℤ) = N2.Vfloor n (u4of n N2) ∧
      u4of n N2 + N2.c1 = N2.u4Raw n ∧
      L = N2.child1 (u4of n N2) (u4of n N2 + v4) ∧
      u4of n N2 + v4 ≤ N2.h := by
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  cases h
  refine ⟨(N2.Vfloor n (u4of n N2)).toNat, ?_, ?_, rfl, ?_⟩
  · unfold u4of
    rw [Int.toNat_of_nonneg (by omega)]
  · unfold u4of
    omega
  · unfold u4of
    omega

theorem step_branch_L_le (n C : ℕ) (P L R : Node) (w : ℕ)
    (h : step n C P = .branch w L R) :
    ∃ v4 : ℕ, (v4 : ℤ) = (postStrip n P).Vfloor n (u4of n (postStrip n P)) ∧
      u4of n (postStrip n P) + (postStrip n P).c1 = (postStrip n P).u4Raw n ∧
      L = (postStrip n P).child1 (u4of n (postStrip n P)) (u4of n (postStrip n P) + v4) ∧
      u4of n (postStrip n P) + v4 ≤ (postStrip n P).h := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  exact stepCore_branch_L_le n C _ L R w h

theorem stepCore_branch_R_le (n C : ℕ) (N2 L R : Node) (w : ℕ)
    (h : stepCore n C N2 = .branch w L R) :
    ∃ v5 : ℕ, (v5 : ℤ) = N2.Vfloor n (u4of n N2 + 1) ∧
      u4of n N2 + N2.c1 = N2.u4Raw n ∧
      R = N2.child2 (u4of n N2 + 1 + v5) v5 ∧
      u4of n N2 + 1 + v5 ≤ N2.w := by
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  cases h
  refine ⟨(N2.Vfloor n (u4of n N2 + 1)).toNat, ?_, ?_, rfl, ?_⟩
  · unfold u4of
    rw [Int.toNat_of_nonneg (by omega)]
  · unfold u4of
    omega
  · unfold u4of
    omega

theorem step_branch_R_le (n C : ℕ) (P L R : Node) (w : ℕ)
    (h : step n C P = .branch w L R) :
    ∃ v5 : ℕ, (v5 : ℤ) = (postStrip n P).Vfloor n (u4of n (postStrip n P) + 1) ∧
      u4of n (postStrip n P) + (postStrip n P).c1 = (postStrip n P).u4Raw n ∧
      R = (postStrip n P).child2 (u4of n (postStrip n P) + 1 + v5) v5 ∧
      u4of n (postStrip n P) + 1 + v5 ≤ (postStrip n P).w := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  exact stepCore_branch_R_le n C _ L R w h

/-- **Left spine entry through a right child.** `P₀` is the right child of `P`, `N₀` the left child
of `P₀`: `ε₁(N₀) ≤ 13/2` and `g(N₀) > −3`. -/
theorem left_spine_entry (n C : ℕ) (hn : 0 < n) (P L P0 N0 R0 : Node) (w1 w2 : ℕ)
    (hP : step n C P = .branch w1 L P0) (hPI : OffInv n P) (hpP : 0 < P.F.p)
    (hkP : (P.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ)))
    (hs : step n C P0 = .branch w2 N0 R0) (hh : 1 ≤ P0.h) :
    eps1 n N0 ≤ 13 / 2 ∧ -3 < gOf n N0 := by
  have hI0 : OffInv n P0 := (step_branch_inv n C P L P0 w1 hP hPI hpP).2
  have hFR : P0.F = P.F.rightChild := (step_branch_F n C P L P0 w1 hP).2
  have hp0 : 0 < P0.F.p := by
    rw [hFR, Farey.rightChild_p]
    exact lt_of_lt_of_le hpP P.F.p_lt_D.le
  have hp2 : 0 < (postStrip n P0).F.p := by rw [postStrip_F]; exact hp0
  have hg0 : -2 < gOf n P0 := step_branch_g_right n C hn P L P0 w1 hP hPI hpP
  have he0 : eps1 n P0 ≤ 5 := step_branch_R_eps1_le_five n C hn P L P0 w1 hP hPI hpP hkP
  obtain ⟨v4, hv, hu, hL, hle⟩ := step_branch_L_le n C P0 N0 R0 w2 hs
  rw [hL]
  refine ⟨?_, ?_⟩
  · rw [eps1_left]
    have := (postStrip_eps1 n P0).2
    linarith
  · exact g_left_gt n (postStrip n P0) _ _ hle hp2 (postStrip_inv n P0 hI0)
      (by rw [gOf_postStrip n P0 hh]; exact hg0)

/-- **Right spine entry through a left child.** `P₀` is the left child of `P`, `N₀` the right child
of `P₀`: `ε₂(N₀) ≤ 13/2` and `g_w(N₀) > −3`. -/
theorem right_spine_entry (n C : ℕ) (hn : 0 < n) (P P0 R N0 L0 : Node) (w1 w2 : ℕ)
    (hP : step n C P = .branch w1 P0 R) (hPI : OffInv n P) (hpP : 0 < P.F.p)
    (hkP : (P.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ)))
    (hs : step n C P0 = .branch w2 L0 N0) (hh : 1 ≤ P0.w) :
    eps2 n N0 ≤ 13 / 2 ∧ -3 < gwOf n N0 := by
  have hI0 : OffInv n P0 := (step_branch_inv n C P P0 R w1 hP hPI hpP).1
  have hFL : P0.F = P.F.leftChild := (step_branch_F n C P P0 R w1 hP).1
  have hq0 : 0 < P0.F.q := by
    rw [hFL, Farey.leftChild_q]
    exact lt_of_lt_of_le hpP P.F.p_lt_D.le
  have hq2 : 0 < (postStrip n P0).F.q := by rw [postStrip_F]; exact hq0
  have hg0 : -1 < gwOf n P0 := (step_branch_gw_left n C P P0 R w1 hP hpP).1
  have he0 : eps2 n P0 ≤ 5 := step_branch_L_eps2_le_five n C hn P P0 R w1 hP hPI hpP hkP
  obtain ⟨v5, hv, hu, hR, hle⟩ := step_branch_R_le n C P0 L0 N0 w2 hs
  rw [hR]
  refine ⟨?_, ?_⟩
  · rw [eps2_right]
    have := (postStrip_eps2 n P0).2
    linarith
  · exact gw_right_gt n (postStrip n P0) _ _ hle hq2 (postStrip_inv n P0 hI0)
      (by rw [gwOf_postStrip n P0 hh]; linarith)

end Sladkey
end DirichletDivisor
