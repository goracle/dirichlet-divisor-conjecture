import DirichletDivisor.Sladkey.Prop6Big

set_option linter.style.whitespace false

/-!
# Sladkey: both sides of Prop. 6 at a spine node, `min (w, h) > 31`

Adds the long-side bounds (left width `> Λ − 6`, right height `> Λ − 7`, taking the post-strip
`ε ≤ 6` bound from `left_eps1_post_le` / `right_eps2_post_le` as a hypothesis) and packages
`min(w, h) > 31` for the post-strip node `N_{i+1}` of each spine.
-/

namespace DirichletDivisor
namespace Sladkey

/-- `Λ > 40` at the left child `N_{i+1}` of a branch `N_i`. -/
theorem lam_left_child_gt (n C : ℕ) (hn : 0 < n) (P L R : Node) (w : ℕ)
    (hs : step n C P = .branch w L R)
    (hk : (P.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ)))
    (hp1 : 1 ≤ P.F.p) (h400 : 400 * P.F.p ≤ P.F.q)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hmt : (P.F.p : ℝ) ≤ 1 / 10000 * t)
    (hmo : 50 ≤ (L.F.p : ℝ) * (L.F.q : ℝ)) (hpq : L.F.p ≤ L.F.q) :
    40 < LamOf n (L.F.p : ℝ) (L.F.q : ℝ) (L.F.D : ℝ) := by
  have hFN : L.F = P.F.leftChild := (step_branch_F n C P _ R w hs).1
  have hpp : L.F.p = P.F.p := by rw [hFN, Farey.leftChild_p]
  have hk' : (L.F.D : ℝ) ≤ (12 / 25 : ℝ) * Real.sqrt ((n : ℝ) / (L.F.D : ℝ)) := by
    rw [hFN]; exact left_child_hk _ n hn hp1 h400 hk
  have hp0 : 0 < L.F.p := by rw [hpp]; omega
  have hq0 : 0 < L.F.q := lt_of_lt_of_le hp0 hpq
  have hD0 : 0 < L.F.D := lt_of_lt_of_le hp0 L.F.p_lt_D.le
  exact lam_gt_forty n (L.F.p : ℝ) (L.F.q : ℝ) (L.F.D : ℝ) t
    (by exact_mod_cast hp0) (by exact_mod_cast hq0) (by exact_mod_cast hD0) ht ht3
    (by rw [hpp]; exact hmt) hmo hk'

/-- `Λ > 40` at the right child `N_{i+1}` of a branch `N_i`. -/
theorem lam_right_child_gt (n C : ℕ) (hn : 0 < n) (P L R : Node) (w : ℕ)
    (hs : step n C P = .branch w L R)
    (hk : (P.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ)))
    (hq1 : 1 ≤ P.F.q) (h400 : 400 * P.F.q ≤ P.F.p)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hmt : (P.F.q : ℝ) ≤ 1 / 10000 * t)
    (hmo : 50 ≤ (R.F.q : ℝ) * (R.F.p : ℝ)) (hqp : R.F.q ≤ R.F.p) :
    40 < LamOf n (R.F.q : ℝ) (R.F.p : ℝ) (R.F.D : ℝ) := by
  have hFN : R.F = P.F.rightChild := (step_branch_F n C P L _ w hs).2
  have hqq : R.F.q = P.F.q := by rw [hFN, Farey.rightChild_q]
  have hk' : (R.F.D : ℝ) ≤ (12 / 25 : ℝ) * Real.sqrt ((n : ℝ) / (R.F.D : ℝ)) := by
    rw [hFN]; exact right_child_hk _ n hn hq1 h400 hk
  have hq0 : 0 < R.F.q := by rw [hqq]; omega
  have hp0 : 0 < R.F.p := lt_of_lt_of_le hq0 hqp
  have hD0 : 0 < R.F.D := lt_of_lt_of_le hp0 R.F.p_lt_D.le
  exact lam_gt_forty n (R.F.q : ℝ) (R.F.p : ℝ) (R.F.D : ℝ) t
    (by exact_mod_cast hq0) (by exact_mod_cast hp0) (by exact_mod_cast hD0) ht ht3
    (by rw [hqq]; exact hmt) hmo hk'

/-- **Left spine, width**: `34 < w` (given post-strip `ε₁ ≤ 6`). -/
theorem left_width_big (n C : ℕ) (hn : 0 < n) (P L R : Node) (w : ℕ)
    (hs : step n C P = .branch w L R) (hp : 0 < P.F.p)
    (hk : (P.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ)))
    (hp1 : 1 ≤ P.F.p) (h400 : 400 * P.F.p ≤ P.F.q)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hmt : (P.F.p : ℝ) ≤ 1 / 10000 * t)
    (hmo : 50 ≤ (L.F.p : ℝ) * (L.F.q : ℝ)) (hpq : L.F.p ≤ L.F.q)
    (hB : eps1 n (postStrip n L) ≤ 6) :
    34 < ((postStrip n L).w : ℝ) := by
  have hlam := lam_left_child_gt n C hn P L R w hs hk hp1 h400 t ht ht3 hmt hmo hpq
  have := left_width_succ n C hn P L R w hs hp 6 (by linarith) hB
  linarith

/-- **Right spine, height**: `33 < h` (given post-strip `ε₂ ≤ 6`). -/
theorem right_height_big (n C : ℕ) (hn : 0 < n) (P L R : Node) (w : ℕ)
    (hs : step n C P = .branch w L R) (hI : OffInv n P) (hp : 0 < P.F.p) (hq : 0 < P.F.q)
    (hk : (P.F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ)))
    (hq1 : 1 ≤ P.F.q) (h400 : 400 * P.F.q ≤ P.F.p)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hmt : (P.F.q : ℝ) ≤ 1 / 10000 * t)
    (hmo : 50 ≤ (R.F.q : ℝ) * (R.F.p : ℝ)) (hqp : R.F.q ≤ R.F.p)
    (hB : eps2 n (postStrip n R) ≤ 6) :
    33 < ((postStrip n R).h : ℝ) := by
  have hlam := lam_right_child_gt n C hn P L R w hs hk hq1 h400 t ht ht3 hmt hmo hqp
  have := right_height_succ n C hn P L R w hs hI hp hq 6 (by linarith) hB
  linarith

end Sladkey
end DirichletDivisor
