import DirichletDivisor.Sladkey.SurvRightEntry
import DirichletDivisor.Sladkey.SurvLeftEntry
import DirichletDivisor.Sladkey.SurvJ
import DirichletDivisor.Sladkey.SurvLam
import DirichletDivisor.Sladkey.SpineEntryRoot
import DirichletDivisor.Sladkey.RootEntry
import DirichletDivisor.Sladkey.TreeSpan3RootWide

set_option linter.style.whitespace false

/-!
# Sladkey: a small root is a branch

A root `N₀ = mkRoot s w h c₁ c₂` has no parent, so `right_height_succ` is not available; its
proof only uses `g(R) > −2` at the node itself, which is `node_height_of_g` below (for the root
`g > −2` is `root_g_gt`).  The root is a node with `q = s < s + 1 = p`, treated like a right child:
all inputs of `branch_of_inputs_right` are taken at index `j = 0`, so no spine is needed
(`ε₁, ε₂ ≤ 2` at the root, `g, g_w > −2`).

* `node_height_of_g` : `Λ − 1 − B < h(postStrip N)` from `g(N) > −2`, `ε₂(postStrip N) ≤ B`;
* `root_branch`      : a root with `m ≤ c t`, `D ≤ 9 c t` is a branch.
-/

namespace DirichletDivisor
namespace Sladkey

theorem node_height_of_g (n : ℕ) (hn : 0 < n) (R : Node) (hRp : 0 < R.F.p) (hRq0 : 0 < R.F.q)
    (hRh : 1 ≤ R.h) (hg : -2 < gOf n R) (B : ℝ)
    (hΛ : 1 < LamOf n (R.F.q : ℝ) (R.F.p : ℝ) (R.F.D : ℝ))
    (hB : eps2 n (postStrip n R) ≤ B) :
    LamOf n (R.F.q : ℝ) (R.F.p : ℝ) (R.F.D : ℝ) - 1 - B < ((postStrip n R).h : ℝ) := by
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

theorem root_branch (n C : ℕ) (hC : C = 10) (hn : 0 < n) (N0 : Node) (hR : RootData n N0)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 10000)
    (hmEnd : (N0.F.m : ℝ) ≤ c * t) (hDEnd : (N0.F.D : ℝ) ≤ 9 * c * t) :
    ∃ (w : ℕ) (L R : Node), step n C N0 = .branch w L R := by
  obtain ⟨hI, hp, hq, -⟩ := rootData_basic n N0 hR
  obtain ⟨-, -, -, hw1, hh1⟩ := rootData_spine_start n N0 hR
  obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, t', hs1, ht6, ht3', hst', hX2, hX2pos, hY2, hY5,
    hC1, hC2, hW, hH', hwr, hhr, hsn, hN⟩ := hR
  have hp_eq : N0.F.p = s + 1 := by rw [hN, mkRoot_p]
  have hq_eq : N0.F.q = s := by rw [hN, mkRoot_q]
  have hqp : N0.F.q < N0.F.p := by rw [hp_eq, hq_eq]; omega
  have hF : (postStrip n N0).F = N0.F := postStrip_F n _
  have hp' : 0 < (postStrip n N0).F.p := by rw [hF]; exact hp
  have hq' : 0 < (postStrip n N0).F.q := by rw [hF]; exact hq
  have hqp' : (postStrip n N0).F.q < (postStrip n N0).F.p := by rw [hF]; exact hqp
  have hI' : OffInv n (postStrip n N0) := postStrip_inv n _ hI
  -- `Λ > 40`
  have hp1 : 1 ≤ N0.F.p := hp
  have hq1 : 1 ≤ N0.F.q := hq
  have hD0 : 0 < N0.F.D := lt_of_lt_of_le hp N0.F.p_lt_D.le
  have hmeq : N0.F.m = N0.F.q := by
    unfold Farey.m
    exact Nat.min_eq_right hqp.le
  have hmq : (N0.F.q : ℝ) ≤ c * t := by
    rw [hmeq] at hmEnd
    exact hmEnd
  have hΛ : 40 < LamOf n ((N0.F.q : ℕ) : ℝ) ((N0.F.p : ℕ) : ℝ) ((N0.F.D : ℕ) : ℝ) :=
    lam_gt_forty_small n _ _ _ t c (by exact_mod_cast hq1) (by exact_mod_cast hp1)
      (by exact_mod_cast hD0) ht ht3 hc hmq hDEnd
  have hΛ' : 40 < LamOf n (((postStrip n N0).F.q : ℕ) : ℝ) (((postStrip n N0).F.p : ℕ) : ℝ)
      (((postStrip n N0).F.D : ℕ) : ℝ) := by
    rw [hF]; exact hΛ
  -- `ε` bounds
  have he1r : eps1 n N0 ≤ 2 := by
    rw [hN]
    exact root_eps1_le n s wr h c1 c2 Y5 t' hs1 (by linarith) ht3' hst' hY5 hC1
  have he2r : eps2 n N0 ≤ 2 := by
    rw [hN]
    exact root_eps2_le n s wr h c1 c2 X2 Y2 t' hs1 (by linarith) ht3' (by linarith) hX2 hX2pos
      hY2 hC2
  have he1 : eps1 n (postStrip n N0) ≤ 15 / 2 := by
    have := (postStrip_eps1 n N0).2
    linarith
  have he2 : eps2 n (postStrip n N0) ≤ 15 / 2 := by
    have := (postStrip_eps2 n N0).2
    linarith
  -- `g`, `g_w`
  have hg0 : -2 < gOf n N0 := by
    rw [hN]
    exact root_g_gt n s wr h c1 c2 Y5 X2 Y2 hs1 hY5 hH' hC2
  have hgw0 : -2 < gwOf n N0 := by
    rw [hN]
    exact root_gw_gt n s wr h c1 c2 Y5 X2 Y2 hs1 hX2 hX2pos hY2 hC1 hW
  have hg : -2 < gOf n (postStrip n N0) := by
    rw [gOf_postStrip n _ hh1]
    exact hg0
  have hgw : -2 - ((0 : ℕ) : ℝ) < gwOf n (postStrip n N0) := by
    rw [gwOf_postStrip n _ hw1]
    push_cast
    linarith
  -- non-terminality: width from `right_width` on the one-node spine, height from the node itself
  have S : IsRightSpine n (fun _ => N0) 0 :=
    ⟨fun j hj => absurd hj (Nat.not_lt_zero _), fun j hj => hI, fun j hj => hw1,
      fun j hj => hq⟩
  have hgm3 : -3 < gwOf n N0 := by linarith
  have hΛ1 : 1 < LamOf n ((N0.F.q : ℕ) : ℝ) ((N0.F.p : ℕ) : ℝ) ((N0.F.D : ℕ) : ℝ) := by
    linarith
  have hwid : LamOf n ((N0.F.q : ℕ) : ℝ) ((N0.F.p : ℕ) : ℝ) ((N0.F.D : ℕ) : ℝ) - 3 - 15 / 2 <
      ((postStrip n N0).w : ℝ) :=
    right_width n hn (fun _ => N0) S hgm3 (15 / 2) 0 le_rfl hqp.le hΛ1 he1
  have hhei := node_height_of_g n hn N0 hp hq hh1 hg0 (15 / 2) (by linarith) he2
  have hw' : (29 : ℝ) < ((postStrip n N0).w : ℝ) := by linarith
  have hh' : (29 : ℝ) < ((postStrip n N0).h : ℝ) := by linarith
  have hw'' : 29 < (postStrip n N0).w := by exact_mod_cast hw'
  have hh'' : 29 < (postStrip n N0).h := by exact_mod_cast hh'
  have hwC : C < (postStrip n N0).w := by omega
  have hhC : C < (postStrip n N0).h := by omega
  -- the witness at `j = 0`
  obtain ⟨mw, h1, h2, h3⟩ := right_jwit n hn (postStrip n N0).F hq' hqp'.le hΛ' 0 (by simp)
  exact branch_of_inputs_right n C N0 t c hI' hp' hq' hqp' ht ht3 hc hDEnd he1 he2 hwC hhC hg
    ((0 : ℕ) : ℝ) mw h1 h2 h3 hgw

/-- A root satisfying the wide root-start bounds is still a branch whenever
its endpoint Farey coordinates are small. The epsilon estimates use only
the exact arithmetic root-size inequality. -/
theorem root_branch_wide
    (n C : ℕ) (hC : C = 10) (hn : 0 < n) (N0 : Node)
    (hR : RootDataWide n N0)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc : c ≤ 1 / 10000)
    (hmEnd : (N0.F.m : ℝ) ≤ c * t)
    (hDEnd : (N0.F.D : ℝ) ≤ 9 * c * t) :
    ∃ (w : ℕ) (L R : Node), step n C N0 = .branch w L R := by
  obtain ⟨hI, hp, hq, -⟩ := rootDataWide_basic n N0 hR
  obtain ⟨-, -, -, hw1, hh1⟩ := rootDataWide_spine_start n N0 hR
  obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, t', hs1, htLarge, ht3',
    hst', hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH', hwr, hhr,
    hsn, hN⟩ := hR
  have hp_eq : N0.F.p = s + 1 := by rw [hN, mkRoot_p]
  have hq_eq : N0.F.q = s := by rw [hN, mkRoot_q]
  have hqp : N0.F.q < N0.F.p := by rw [hp_eq, hq_eq]; omega
  have hF : (postStrip n N0).F = N0.F := postStrip_F n _
  have hp' : 0 < (postStrip n N0).F.p := by rw [hF]; exact hp
  have hq' : 0 < (postStrip n N0).F.q := by rw [hF]; exact hq
  have hqp' : (postStrip n N0).F.q < (postStrip n N0).F.p := by rw [hF]; exact hqp
  have hI' : OffInv n (postStrip n N0) := postStrip_inv n _ hI
  have hp1 : 1 ≤ N0.F.p := hp
  have hq1 : 1 ≤ N0.F.q := hq
  have hD0 : 0 < N0.F.D := lt_of_lt_of_le hp N0.F.p_lt_D.le
  have hmeq : N0.F.m = N0.F.q := by
    unfold Farey.m
    exact Nat.min_eq_right hqp.le
  have hmq : (N0.F.q : ℝ) ≤ c * t := by
    rw [hmeq] at hmEnd
    exact hmEnd
  have hΛ : 40 < LamOf n ((N0.F.q : ℕ) : ℝ)
      ((N0.F.p : ℕ) : ℝ) ((N0.F.D : ℕ) : ℝ) :=
    lam_gt_forty_small n _ _ _ t c (by exact_mod_cast hq1)
      (by exact_mod_cast hp1) (by exact_mod_cast hD0)
      ht ht3 hc hmq hDEnd
  have hΛ' : 40 < LamOf n (((postStrip n N0).F.q : ℕ) : ℝ)
      (((postStrip n N0).F.p : ℕ) : ℝ)
      (((postStrip n N0).F.D : ℕ) : ℝ) := by
    rw [hF]
    exact hΛ
  have he1r : eps1 n N0 ≤ 2 := by
    rw [hN]
    exact root_eps1_le_of_rootSizeRootBox n s wr h c1 c2 Y5 hs1 hsn hY5 hC1
  have he2r : eps2 n N0 ≤ 2 := by
    rw [hN]
    exact root_eps2_le_of_rootSizeRootBox n s wr h c1 c2 X2 Y2
      hs1 hsn hX2 hX2pos hY2 hC2
  have he1 : eps1 n (postStrip n N0) ≤ 15 / 2 := by
    have := (postStrip_eps1 n N0).2
    linarith
  have he2 : eps2 n (postStrip n N0) ≤ 15 / 2 := by
    have := (postStrip_eps2 n N0).2
    linarith
  have hg0 : -2 < gOf n N0 := by
    rw [hN]
    exact root_g_gt n s wr h c1 c2 Y5 X2 Y2 hs1 hY5 hH' hC2
  have hgw0 : -2 < gwOf n N0 := by
    rw [hN]
    exact root_gw_gt n s wr h c1 c2 Y5 X2 Y2 hs1 hX2 hX2pos hY2 hC1 hW
  have hg : -2 < gOf n (postStrip n N0) := by
    rw [gOf_postStrip n _ hh1]
    exact hg0
  have hgw : -2 - ((0 : ℕ) : ℝ) < gwOf n (postStrip n N0) := by
    rw [gwOf_postStrip n _ hw1]
    push_cast
    linarith
  have S : IsRightSpine n (fun _ => N0) 0 :=
    ⟨fun j hj => absurd hj (Nat.not_lt_zero _), fun j hj => hI,
      fun j hj => hw1, fun j hj => hq⟩
  have hgm3 : -3 < gwOf n N0 := by linarith
  have hΛ1 : 1 < LamOf n ((N0.F.q : ℕ) : ℝ)
      ((N0.F.p : ℕ) : ℝ) ((N0.F.D : ℕ) : ℝ) := by
    linarith
  have hwid :
      LamOf n ((N0.F.q : ℕ) : ℝ) ((N0.F.p : ℕ) : ℝ)
        ((N0.F.D : ℕ) : ℝ) - 3 - 15 / 2 <
        ((postStrip n N0).w : ℝ) :=
    right_width n hn (fun _ => N0) S hgm3 (15 / 2) 0
      le_rfl hqp.le hΛ1 he1
  have hhei := node_height_of_g n hn N0 hp hq hh1
      hg0 (15 / 2) (by linarith) he2
  have hw' : (29 : ℝ) < ((postStrip n N0).w : ℝ) := by linarith
  have hh' : (29 : ℝ) < ((postStrip n N0).h : ℝ) := by linarith
  have hw'' : 29 < (postStrip n N0).w := by exact_mod_cast hw'
  have hh'' : 29 < (postStrip n N0).h := by exact_mod_cast hh'
  have hwC : C < (postStrip n N0).w := by omega
  have hhC : C < (postStrip n N0).h := by omega
  obtain ⟨mw, h1, h2, h3⟩ :=
    right_jwit n hn (postStrip n N0).F hq' hqp'.le hΛ' 0 (by simp)
  exact branch_of_inputs_right n C N0 t c hI' hp' hq' hqp'
    ht ht3 hc hDEnd he1 he2 hwC hhC hg
    ((0 : ℕ) : ℝ) mw h1 h2 h3 hgw

end Sladkey
end DirichletDivisor
