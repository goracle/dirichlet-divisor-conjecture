import DirichletDivisor.Sladkey.Prop6RightH

set_option linter.style.whitespace false

/-!
# Sladkey: the size lemma, left spine width  (`h1_removed` Prop. 6, left, width)

At a left child `L` of a branch, `g_w(L) ∈ (−1, 0]` (`gw_left_child_range`), hence
`w(postStrip L) = m_w + 1 − ε₁ + g_w > Λ − B` when `ε₁,post ≤ B`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- Shape of the left child produced by `stepCore`. -/
theorem stepCore_branch_L (n C : ℕ) (N2 L R : Node) (w : ℕ)
    (h : stepCore n C N2 = .branch w L R) :
    ∃ v4 : ℕ, (v4 : ℤ) = N2.Vfloor n (u4of n N2) ∧
      u4of n N2 + N2.c1 = N2.u4Raw n ∧
      L = N2.child1 (u4of n N2) (u4of n N2 + v4) := by
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  cases h
  refine ⟨(N2.Vfloor n (u4of n N2)).toNat, ?_, ?_, rfl⟩
  · unfold u4of
    rw [Int.toNat_of_nonneg (by omega)]
  · unfold u4of
    omega

theorem step_branch_L (n C : ℕ) (P L R : Node) (w : ℕ)
    (h : step n C P = .branch w L R) :
    ∃ v4 : ℕ, (v4 : ℤ) = (postStrip n P).Vfloor n (u4of n (postStrip n P)) ∧
      u4of n (postStrip n P) + (postStrip n P).c1 = (postStrip n P).u4Raw n ∧
      L = (postStrip n P).child1 (u4of n (postStrip n P)) (u4of n (postStrip n P) + v4) := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  exact stepCore_branch_L n C _ L R w h

/-- `g_w` of the left child of a branch lies in `(−1, 0]`. -/
theorem step_branch_gw_left (n C : ℕ) (P L R : Node) (w : ℕ)
    (h : step n C P = .branch w L R) (hp : 0 < P.F.p) :
    -1 < gwOf n L ∧ gwOf n L ≤ 0 := by
  obtain ⟨v4, hv, hu, hL⟩ := step_branch_L n C P L R w h
  have hp2 : 0 < (postStrip n P).F.p := by rw [postStrip_F]; exact hp
  rw [hL]
  exact gw_left_child_range n _ hp2 _ _ hu

/-- **Width bound on the left child of a branch.** -/
theorem left_width_succ (n C : ℕ) (hn : 0 < n) (P L R : Node) (w : ℕ)
    (hs : step n C P = .branch w L R) (hp : 0 < P.F.p) (B : ℝ)
    (hΛ : 1 < LamOf n (L.F.p : ℝ) (L.F.q : ℝ) (L.F.D : ℝ))
    (hB : eps1 n (postStrip n L) ≤ B) :
    LamOf n (L.F.p : ℝ) (L.F.q : ℝ) (L.F.D : ℝ) - B < ((postStrip n L).w : ℝ) := by
  obtain ⟨hFL, hFR⟩ := step_branch_F n C P L R w hs
  have hLp : L.F.p = P.F.p := by rw [hFL, Farey.leftChild_p]
  have hLp0 : 0 < L.F.p := by rw [hLp]; exact hp
  have hLq0 : 0 < L.F.q := by
    rw [hFL, Farey.leftChild_q]; exact lt_of_lt_of_le hp P.F.p_lt_D.le
  have hLw : 1 ≤ L.w := (step_branch_pos n C P L R w hs).1
  have hgw := step_branch_gw_left n C P L R w hs hp
  have hpR : (0 : ℝ) < L.F.p := by exact_mod_cast hLp0
  have hqR : (0 : ℝ) < L.F.q := by exact_mod_cast hLq0
  have hKR : (0 : ℝ) < L.F.K := by exact_mod_cast L.F.K_pos
  have hK2 : (L.F.K : ℝ) ^ 2 = 4 * (L.F.p : ℝ) * (L.F.q : ℝ) + 1 := by
    exact_mod_cast L.F.K_sq
  have hqD : ((L.F.q : ℕ) : ℝ) < (L.F.D : ℝ) := by exact_mod_cast F_q_lt_D _ hLp0
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hM : (postStrip n L).F = L.F := postStrip_F n _
  have hsh := short_side_pq _ _ _ _ _ hpR hqR hKR hK2 hqD hnR
  have hmw : mwOf n (postStrip n L) = Real.sqrt ((n : ℝ) / L.F.q) /
      ((L.F.K : ℝ) + Real.sqrt ((L.F.K : ℝ) ^ 2 - 1)) := by
    unfold mwOf; rw [hM]
  have hid := w_identity n (postStrip n L) (by rw [hM]; exact hLp0) (by rw [hM]; exact hLq0)
  rw [gwOf_postStrip n _ hLw] at hid
  unfold LamOf at hΛ ⊢
  rw [← hmw] at hsh
  linarith [hid, hsh, hgw.1, hB]

end Sladkey
end DirichletDivisor
