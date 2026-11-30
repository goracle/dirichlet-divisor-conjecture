import DirichletDivisor.Sladkey.Prop6Right
import DirichletDivisor.Sladkey.Span

set_option linter.style.whitespace false

/-!
# Sladkey: the size lemma, right spine height  (`h1_removed` Prop. 6, right, height)

At a right child `R` of a branch, `g(R) > −2` (`g_right_child_gt`), hence
`h(postStrip R) = m_h + 1 − ε₂ + g > Λ − 1 − B` when `ε₂,post ≤ B`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- Shape of the right child produced by `stepCore`. -/
theorem stepCore_branch_R (n C : ℕ) (N2 L R : Node) (w : ℕ)
    (h : stepCore n C N2 = .branch w L R) :
    ∃ v5 : ℕ, (v5 : ℤ) = N2.Vfloor n (u4of n N2 + 1) ∧
      u4of n N2 + N2.c1 = N2.u4Raw n ∧
      R = N2.child2 (u4of n N2 + 1 + v5) v5 := by
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  cases h
  refine ⟨(N2.Vfloor n (u4of n N2 + 1)).toNat, ?_, ?_, rfl⟩
  · unfold u4of
    rw [Int.toNat_of_nonneg (by omega)]
  · unfold u4of
    omega

theorem step_branch_R (n C : ℕ) (P L R : Node) (w : ℕ)
    (h : step n C P = .branch w L R) :
    ∃ v5 : ℕ, (v5 : ℤ) = (postStrip n P).Vfloor n (u4of n (postStrip n P) + 1) ∧
      u4of n (postStrip n P) + (postStrip n P).c1 = (postStrip n P).u4Raw n ∧
      R = (postStrip n P).child2 (u4of n (postStrip n P) + 1 + v5) v5 := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  exact stepCore_branch_R n C _ L R w h

/-- `g` of the right child of a branch exceeds `−2`. -/
theorem step_branch_g_right (n C : ℕ) (hn : 0 < n) (P L R : Node) (w : ℕ)
    (h : step n C P = .branch w L R) (hI : OffInv n P) (hp : 0 < P.F.p) :
    -2 < gOf n R := by
  obtain ⟨v5, hv, hu, hR⟩ := step_branch_R n C P L R w h
  have hp2 : 0 < (postStrip n P).F.p := by rw [postStrip_F]; exact hp
  rw [hR]
  exact g_right_child_gt n _ (postStrip_inv n P hI) hp2 hn _ v5 hu hv

/-- **Height bound on the right child of a branch.** -/
theorem right_height_succ (n C : ℕ) (hn : 0 < n) (P L R : Node) (w : ℕ)
    (hs : step n C P = .branch w L R) (hI : OffInv n P) (hp : 0 < P.F.p) (hq : 0 < P.F.q)
    (B : ℝ)
    (hΛ : 1 < LamOf n (R.F.q : ℝ) (R.F.p : ℝ) (R.F.D : ℝ))
    (hB : eps2 n (postStrip n R) ≤ B) :
    LamOf n (R.F.q : ℝ) (R.F.p : ℝ) (R.F.D : ℝ) - 1 - B < ((postStrip n R).h : ℝ) := by
  obtain ⟨hFL, hFR⟩ := step_branch_F n C P L R w hs
  have hRq : R.F.q = P.F.q := by rw [hFR, Farey.rightChild_q]
  have hRp : 0 < R.F.p := by rw [hFR, Farey.rightChild_p]; exact lt_of_lt_of_le hp P.F.p_lt_D.le
  have hRq0 : 0 < R.F.q := by rw [hRq]; exact hq
  have hRh : 1 ≤ R.h := (step_branch_pos n C P L R w hs).2.2.2
  have hg := step_branch_g_right n C hn P L R w hs hI hp
  have hpR : (0 : ℝ) < R.F.p := by exact_mod_cast hRp
  have hqR : (0 : ℝ) < R.F.q := by exact_mod_cast hRq0
  have hKR : (0 : ℝ) < R.F.K := by exact_mod_cast R.F.K_pos
  have hK2 : (R.F.K : ℝ) ^ 2 = 4 * (R.F.q : ℝ) * (R.F.p : ℝ) + 1 := by
    have h : (R.F.K : ℝ) ^ 2 = 4 * (R.F.p : ℝ) * (R.F.q : ℝ) + 1 := by
      exact_mod_cast R.F.K_sq
    linarith
  have hpD : ((R.F.p : ℕ) : ℝ) < (R.F.D : ℝ) := by exact_mod_cast F_p_lt_D _
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hM : (postStrip n R).F = R.F := postStrip_F n _
  have hsh := short_side_pq _ _ _ _ _ hqR hpR hKR hK2 hpD hnR
  have hmh : mhOf n (postStrip n R) = Real.sqrt ((n : ℝ) / R.F.p) /
      ((R.F.K : ℝ) + Real.sqrt ((R.F.K : ℝ) ^ 2 - 1)) := by
    unfold mhOf; rw [hM]
  have hid := h_identity n (postStrip n R) (by rw [hM]; exact hRp) (by rw [hM]; exact hRq0)
  rw [gOf_postStrip n _ hRh] at hid
  unfold LamOf at hΛ ⊢
  rw [← hmh] at hsh
  linarith [hid, hsh, hg, hB]

end Sladkey
end DirichletDivisor
