import DirichletDivisor.Sladkey.RightLineageGw
import DirichletDivisor.Sladkey.LineageDynRoot
import DirichletDivisor.Sladkey.RootStart

set_option linter.style.whitespace false

/-!
# Sladkey: `g_w ≤ 0` along a right lineage that starts at a root
(right_chain_strips Theorem 10, root start; Prop. 8 supplies the start data)

`N 0 = mkRoot s wr h c₁ c₂` and `N 0, N 1, …, N M` is the run of right children, all of whose
nodes `N j` (`1 ≤ j ≤ M`) survive (`11 ≤ h`).  The abstract dynamics `lineage_gw_le_root`
(`LineageDynRoot`) is instantiated exactly as `leftStart_lineage_gw_le` instantiates
`lineage_gw_le`; the start data come from `rootStart_data` (`X ≥ 5` from `n = t³`,
`s ≤ t/10⁴`, `t ≥ 6`), and the extra input `Rf ≥ 0.66 X` on `ε ≤ 0.1815` is `Rf_ge_066`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- `r_q(ε)/(2q) ≥ 0.66 X`  for `0 ≤ ε ≤ 0.1815`, `qn ≥ 10⁶`. -/
theorem Rf_ge_066 (n q : ℕ) (hq : 0 < q) (hqn : 1000000 ≤ q * n) (e : ℝ) (he : 0 ≤ e)
    (he1 : e ≤ 363 / 2000) :
    66 / 100 * Xof n q ≤ Rq (4 * Real.sqrt ((q : ℝ) * n)) e / (2 * (q : ℝ)) := by
  have hqR : (0 : ℝ) < q := by exact_mod_cast hq
  have hqnR : (1000000 : ℝ) ≤ (q : ℝ) * n := by exact_mod_cast hqn
  have hs1000 : (1000 : ℝ) ≤ Real.sqrt ((q : ℝ) * n) := by
    calc (1000 : ℝ) = Real.sqrt (1000 ^ 2) := (Real.sqrt_sq (by norm_num)).symm
      _ ≤ Real.sqrt ((q : ℝ) * n) := Real.sqrt_le_sqrt (by nlinarith)
  have hQ : (4000 : ℝ) ≤ 4 * Real.sqrt ((q : ℝ) * n) := by linarith
  have hR := Rq_ge_066 (4 * Real.sqrt ((q : ℝ) * n)) e hQ he he1
  have h4 : Real.sqrt (4 : ℝ) = 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num]
    exact Real.sqrt_sq (by norm_num)
  have hsq : Real.sqrt (4 * Real.sqrt ((q : ℝ) * n)) =
      2 * Real.sqrt (Real.sqrt ((q : ℝ) * n)) := by
    rw [Real.sqrt_mul (show (0 : ℝ) ≤ 4 by norm_num), h4]
  rw [hsq] at hR
  have hXy : Xof n q * q = Real.sqrt (Real.sqrt ((q : ℝ) * n)) := by
    unfold Xof
    exact div_mul_cancel₀ _ hqR.ne'
  rw [le_div_iff₀ (mul_pos (by norm_num) hqR)]
  nlinarith [hR, hXy]

theorem rootStart_lineage_gw_le_wide (n C : ℕ) (hn6 : 1000000 ≤ n)
    (s wr h c1 c2 Y5 X2 Y2 : ℕ) (t : ℝ) (hs1 : 1 ≤ s) (ht : 6 ≤ t)
    (ht1000 : 1000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3) (hst : (s : ℝ) ≤ t / 10)
    (hX2 : X2 = Nat.sqrt (n / s)) (hX2pos : 0 < X2) (hY2 : Y2 = n / X2)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5)
    (hC2 : c2 = s * X2 + Y2)
    (hW : (wr : ℤ) = ((s : ℤ) + 1) * (X2 : ℤ) + (Y2 : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ)))
    (hwr : 1 ≤ wr)
    (N L : ℕ → Node) (w : ℕ → ℕ) (M : ℕ) (h0 : N 0 = mkRoot s wr h c1 c2)
    (hs : ∀ j, j < M → step n C (N j) = .branch (w j) (L j) (N (j + 1)))
    (hbox : ∀ j, j < M → BoxAt n (postStrip n (N j)))
    (hh : ∀ j, 1 ≤ j → j ≤ M → 11 ≤ (N j).h) :
    ∀ j, j ≤ M → gwOf n (N j) ≤ 0 := by
  have hn0 : 0 < n := by omega
  have hqM : (((mkRoot s wr h c1 c2).F.q : ℕ) : ℝ) = (s : ℝ) := by
    simp only [mkRoot, rootS, Farey.q]; push_cast; ring
  have hqN : (mkRoot s wr h c1 c2).F.q = s := by exact_mod_cast hqM
  have hpM : (((mkRoot s wr h c1 c2).F.p : ℕ) : ℝ) = (s : ℝ) + 1 := by
    simp only [mkRoot, rootS, Farey.p]; push_cast; ring
  have hpN : (mkRoot s wr h c1 c2).F.p = s + 1 := by exact_mod_cast hpM
  have hq0 : 0 < (N 0).F.q := by rw [h0, hqN]; omega
  have hp0 : 0 < (N 0).F.p := by rw [h0, hpN]; omega
  have hw0 : 1 ≤ (N 0).w := by rw [h0]; exact hwr
  have hI0 : OffInv n (N 0) := by
    rw [h0]
    exact offInv_mkRoot n s wr h c1 c2 X2 Y2 (Nat.sqrt (n / (s + 1)) + 1) Y5 hs1
      (Nat.succ_pos _) hY5 hC1 hX2pos hY2 hC2
  obtain ⟨δ, hδ0, hδ1, he0nn, hX5r, hgwr, he0hir, hμ0r⟩ :=
    rootStart_data_wide n s wr h c1 c2 Y5 X2 Y2 t hs1 ht ht1000 ht3 hst hX2 hX2pos hY2 hC1 hC2 hW
  rw [← h0] at he0nn hX5r hgwr he0hir hμ0r
  have hS := isRightSpine_of_chain n C M N L w hI0 hp0 hq0 hw0 hs
  have hpAll : ∀ j, j ≤ M → 0 < (N j).F.p := by
    intro j
    induction j with
    | zero => intro _; exact hp0
    | succ j ih =>
      intro hj
      have ih' := ih (by omega)
      have hF := (step_branch_F n C (N j) _ _ _ (hs j (by omega))).2
      rw [hF, Farey.rightChild_p]
      exact lt_of_lt_of_le ih' (N j).F.p_lt_D.le
  have hqj : ∀ j, j ≤ M → (N j).F.q = (N 0).F.q :=
    fun j hj => (right_chain_qK n C N L w M hs j hj).1
  have hKj : ∀ j, j ≤ M → (N 0).F.K + 2 * (N 0).F.q * j = (N j).F.K :=
    fun j hj => (right_chain_qK n C N L w M hs j hj).2
  have hq0R : (0 : ℝ) < ((N 0).F.q : ℝ) := by exact_mod_cast hq0
  have hq2 : (0 : ℝ) < 2 * ((N 0).F.q : ℝ) := mul_pos (by norm_num) hq0R
  have hq0ne : ((N 0).F.q : ℝ) ≠ 0 := hq0R.ne'
  have hqn : 1000000 ≤ (N 0).F.q * n := by nlinarith [hn6, hq0]
  have hZ : (0 : ℝ) < ((N 0).F.q : ℝ) * n := mul_pos hq0R (by exact_mod_cast hn0)
  -- abstractions
  obtain ⟨X, hXdef⟩ : ∃ X : ℝ, X = Xof n (N 0).F.q := ⟨_, rfl⟩
  rw [← hXdef] at hX5r he0hir hμ0r
  have hXy : X * ((N 0).F.q : ℝ) = Real.sqrt (Real.sqrt (((N 0).F.q : ℝ) * n)) := by
    rw [hXdef]; unfold Xof; exact div_mul_cancel₀ _ hq0R.ne'
  obtain ⟨Rf, hRfdef⟩ : ∃ Rf : ℝ → ℝ, ∀ e, Rf e =
      Rq (4 * Real.sqrt (((N 0).F.q : ℝ) * n)) e / (2 * ((N 0).F.q : ℝ)) :=
    ⟨_, fun _ => rfl⟩
  obtain ⟨k, hkdef⟩ : ∃ k : ℕ → ℝ, ∀ j : ℕ,
      k j = ((N 0).F.K : ℝ) / (2 * ((N 0).F.q : ℝ)) + j := ⟨_, fun _ => rfl⟩
  obtain ⟨s0, hs0def⟩ : ∃ s0 : ℝ, s0 = Real.sqrt (eps2 n (N 0)) := ⟨_, rfl⟩
  have hs0sq : s0 ^ 2 = eps2 n (N 0) := by rw [hs0def]; exact Real.sq_sqrt he0nn
  rw [← hs0def] at hμ0r
  have hKcast : ∀ j, j ≤ M → ((N j).F.K : ℝ) / (2 * ((N 0).F.q : ℝ)) =
      ((N 0).F.K : ℝ) / (2 * ((N 0).F.q : ℝ)) + j := by
    intro j hj
    have h1 := hKj j hj
    have h2 : ((N 0).F.K : ℝ) + 2 * ((N 0).F.q : ℝ) * (j : ℝ) = ((N j).F.K : ℝ) := by
      exact_mod_cast h1
    rw [← h2, add_div]
    congr 1
    field_simp
  -- one-step data along the lineage
  have hεpost : ∀ j, j < M →
      eps2 n (N (j + 1)) = eps2 n (N j) + (if FireRow n (N j) then 1 else 0) := by
    intro j hj
    obtain ⟨u, v, hu', hN⟩ := hS.step j hj
    rw [hN, eps2_right, eps2_post_exact]
  have hgstep : ∀ j, j < M → gwOf n (N (j + 1)) = gwOf n (N j) + eps2 n (N (j + 1)) - 1 := by
    intro j hj
    obtain ⟨u, v, hu', hN⟩ := hS.step j hj
    have hqP : 0 < (postStrip n (N j)).F.q := by rw [postStrip_F]; exact hS.hq j hj.le
    have e1 : eps2 n (N (j + 1)) = eps2 n (postStrip n (N j)) := by rw [hN, eps2_right]
    rw [e1, hN, gw_right n _ u v hu' hqP, gwOf_postStrip n _ (hS.hpos j hj.le)]
  have hμpost : ∀ j, j < M → muW n (N (j + 1)) = muW n (postStrip n (N j)) - 1 := by
    intro j hj
    obtain ⟨u, v, hu', hN⟩ := hS.step j hj
    have hqP : 0 < (postStrip n (N j)).F.q := by rw [postStrip_F]; exact hS.hq j hj.le
    rw [hN, muW_child2 n _ u v hu' hqP]
  -- inputs of `lineage_gw_le`
  have hfire : ∀ j, j < M → gwOf n (N j) ≤ 0 → (FireRow n (N j) ↔ muW n (N j) ≤ 0) :=
    fun j hj hg => fireRow_iff_muW_le n (N j) (hS.hq j hj.le) (hS.inv j hj.le) hg
  have hεf : ∀ j, j < M → FireRow n (N j) → eps2 n (N (j + 1)) = eps2 n (N j) + 1 := by
    intro j hj hf
    rw [hεpost j hj, if_pos hf]
  have hεn : ∀ j, j < M → ¬ FireRow n (N j) → eps2 n (N (j + 1)) = eps2 n (N j) := by
    intro j hj hf
    rw [hεpost j hj, if_neg hf, add_zero]
  have hμf : ∀ j, j < M → FireRow n (N j) →
      muW n (N (j + 1)) = muW n (N j) + (Rf (eps2 n (N j)) - k j) - 1 := by
    intro j hj hf
    have hqjR : ((N j).F.q : ℝ) = ((N 0).F.q : ℝ) := by exact_mod_cast hqj j hj.le
    rw [hμpost j hj, muW_postStrip_fire n (N j) (hS.hq j hj.le) (hS.hpos j hj.le) hf,
      hqjR, hRfdef, hkdef, ← hKcast j hj.le]
    ring
  have hμn : ∀ j, j < M → ¬ FireRow n (N j) → muW n (N (j + 1)) = muW n (N j) - 1 := by
    intro j hj hf
    rw [hμpost j hj, muW_postStrip_nofire n (N j) (hS.hq j hj.le) (hS.hpos j hj.le) hf]
  have hk : ∀ j : ℕ, k j = k 0 + j := by
    intro j
    rw [hkdef j, hkdef 0]
    simp
  have hk0 : 0 ≤ k 0 := by rw [hkdef 0]; positivity
  have hRf1 : ∀ e, 0 ≤ e → e ≤ 1 → 41 / 100 * X ≤ Rf e := by
    intro e he he1
    rw [hRfdef, hXdef]
    exact Rf_ge_041 n (N 0).F.q hq0 hqn e he he1
  have hRf2 : ∀ e, 0 ≤ e → e ≤ 363 / 2000 → 66 / 100 * X ≤ Rf e := by
    intro e he he1
    rw [hRfdef, hXdef]
    exact Rf_ge_066 n (N 0).F.q hq0 hqn e he he1
  have hsurv : ∀ j : ℕ, 1 ≤ j → j ≤ M → k j ≤ 1613 / 10000 * X := by
    intro j hj1 hjM
    obtain ⟨j', rfl⟩ : ∃ j', j = j' + 1 := ⟨j - 1, by omega⟩
    have hqj' := hqj j' (by omega)
    have hqn' : 1000000 ≤ (N j').F.q * n := by rw [hqj']; exact hqn
    have key := right_child_K_small n C hn0 (N j') (L j') (N (j' + 1)) (w j')
      (hs j' (by omega)) (hpAll j' (by omega)) (hS.inv j' (by omega)) (hbox j' (by omega)) 10
      (by have := hh (j' + 1) hj1 hjM; omega) le_rfl hqn'
    rw [hqj'] at key
    push_cast at key
    have hKbound : ((N (j' + 1)).F.K : ℝ) ≤
        3226 / 10000 * Real.sqrt (Real.sqrt (((N 0).F.q : ℝ) * n)) := by
      refine K_le_of_pow4 _ _ (((N 0).F.q : ℝ) * n) (Real.sqrt_nonneg _)
        (sqrt_sqrt_pow4 _ hZ.le) hZ ?_
      linarith
    rw [hkdef, ← hKcast (j' + 1) hjM, div_le_iff₀ hq2]
    nlinarith [hXy, hKbound]
  have key := lineage_gw_le_root X δ (eps2 n (N 0)) s0 (muW n (N 0)) M
    (fun j => gwOf n (N j)) (fun j => muW n (N j)) (fun j => eps2 n (N j)) k
    (fun j => FireRow n (N j)) Rf hX5r (by rw [hs0def]; exact Real.sqrt_nonneg _)
    hs0sq.symm hδ0 hδ1 he0hir hgwr rfl rfl hμ0r hRf1 hRf2 hk hk0 hsurv
    hfire hεf hεn hgstep hμf hμn
  intro j hj
  exact key j hj

end Sladkey
end DirichletDivisor

/-- The original narrow-range statement, as a corollary of the wide one. -/
theorem rootStart_lineage_gw_le (n C : ℕ) (hn6 : 1000000 ≤ n)
    (s wr h c1 c2 Y5 X2 Y2 : ℕ) (t : ℝ) (hs1 : 1 ≤ s) (ht : 6 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3) (hst : (s : ℝ) ≤ t / 10000)
    (hX2 : X2 = Nat.sqrt (n / s)) (hX2pos : 0 < X2) (hY2 : Y2 = n / X2)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5)
    (hC2 : c2 = s * X2 + Y2)
    (hW : (wr : ℤ) = ((s : ℤ) + 1) * (X2 : ℤ) + (Y2 : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ)))
    (hwr : 1 ≤ wr)
    (N L : ℕ → Node) (w : ℕ → ℕ) (M : ℕ) (h0 : N 0 = mkRoot s wr h c1 c2)
    (hs : ∀ j, j < M → step n C (N j) = .branch (w j) (L j) (N (j + 1)))
    (hbox : ∀ j, j < M → BoxAt n (postStrip n (N j)))
    (hh : ∀ j, 1 ≤ j → j ≤ M → 11 ≤ (N j).h) :
    ∀ j, j ≤ M → gwOf n (N j) ≤ 0 := by
  have hs1R : (1 : ℝ) ≤ s := by exact_mod_cast hs1
  exact rootStart_lineage_gw_le_wide n C hn6 s wr h c1 c2 Y5 X2 Y2 t hs1 ht (by linarith) ht3
    (by linarith) hX2 hX2pos hY2 hY5 hC1 hC2 hW hwr N L w M h0 hs hbox hh

end Sladkey
end DirichletDivisor
