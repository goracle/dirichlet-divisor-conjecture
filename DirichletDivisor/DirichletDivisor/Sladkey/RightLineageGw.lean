import DirichletDivisor.Sladkey.LeftStart
import DirichletDivisor.Sladkey.SpineBridge
import DirichletDivisor.Sladkey.RowSlackNum

set_option linter.style.whitespace false

/-!
# Sladkey: `g_w ≤ 0` along a right lineage that starts at a left child
(right_chain_strips Theorem 10, left start; Theorem 11 width, `X ≥ 5` range)

`N 0` is the left child `L0` of a branch `P` with parent `κ ≤ 1/25` (`25 D ≤ √(n/D)`), and
`N 0, N 1, …, N M` is the run of right children,
`step n C (N j) = .branch (w j) (L j) (N (j+1))`, all of whose nodes `N j` (`1 ≤ j ≤ M`) survive
(`11 ≤ h`).

The abstract dynamics `lineage_gw_le` (`LineageDyn`) is instantiated with

* `g j = gwOf (N j)`, `μ j = muW (N j)`, `ε j = eps2 (N j)`, `f j = FireRow (N j)`,
* `k j = K₀/(2 q₀) + j  (= K_j/(2 q₀))`, `Rf e = r_q(e)/(2 q₀)`, `X = Xof n q₀`,

and its inputs are supplied by

* `leftStart_data`  : `g₀ ∈ (−1,0]`, `e₀ ≤ 11/10`, `X ≥ 5`, `μ₀ ≥ g₀ + X√e₀ − e₀`, `hGA`;
* `Rf_ge_041`       : `Rf e ≥ 0.41 X` for `0 ≤ e ≤ 1`  (`Rq_ge_041`, `qn ≥ 10⁶`);
* `right_child_K_small` + `K_le_of_pow4` : `K_j ≤ 0.3226 (q n)^{1/4}`, i.e. `k_j ≤ 0.1613 X`;
* `eps2_post_exact`, `gw_right`, `muW_child2`, `muW_postStrip_*`, `fireRow_iff_muW_le` : the
  one-step recursions and Remark 4.
-/

namespace DirichletDivisor
namespace Sladkey

theorem sqrt_sqrt_pow4 (x : ℝ) (hx : 0 ≤ x) : Real.sqrt (Real.sqrt x) ^ 4 = x := by
  have h1 : Real.sqrt (Real.sqrt x) ^ 2 = Real.sqrt x := Real.sq_sqrt (Real.sqrt_nonneg x)
  have h2 : Real.sqrt x ^ 2 = x := Real.sq_sqrt hx
  calc Real.sqrt (Real.sqrt x) ^ 4 = (Real.sqrt (Real.sqrt x) ^ 2) ^ 2 := by ring
    _ = x := by rw [h1, h2]

/-- `390 K⁴ ≤ 4 Z`, `y⁴ = Z` ⇒ `K ≤ 0.3226 y`  (`(0.3226)⁴ > 4/390`). -/
theorem K_le_of_pow4 (K y Z : ℝ) (hy : 0 ≤ y) (hy4 : y ^ 4 = Z) (hZ : 0 < Z)
    (h : 390 * K ^ 4 ≤ 4 * Z) : K ≤ 3226 / 10000 * y := by
  by_contra hc
  push_neg at hc
  have h1 : (3226 / 10000 * y) ^ 4 < K ^ 4 :=
    pow_lt_pow_left₀ hc (mul_nonneg (by norm_num) hy) (by norm_num)
  have h2 : (3226 / 10000 * y) ^ 4 = ((3226 : ℝ) / 10000) ^ 4 * Z := by rw [mul_pow, hy4]
  rw [h2] at h1
  have hc4 : (4 : ℝ) / 390 < ((3226 : ℝ) / 10000) ^ 4 := by norm_num
  have h3 := mul_lt_mul_of_pos_right hc4 hZ
  nlinarith [h1, h3, h]

/-- `r_q(ε)/(2q) ≥ 0.41 X`  for `0 ≤ ε ≤ 1`, `qn ≥ 10⁶`. -/
theorem Rf_ge_041 (n q : ℕ) (hq : 0 < q) (hqn : 1000000 ≤ q * n) (e : ℝ) (he : 0 ≤ e)
    (he1 : e ≤ 1) :
    41 / 100 * Xof n q ≤ Rq (4 * Real.sqrt ((q : ℝ) * n)) e / (2 * (q : ℝ)) := by
  have hqR : (0 : ℝ) < q := by exact_mod_cast hq
  have hqnR : (1000000 : ℝ) ≤ (q : ℝ) * n := by exact_mod_cast hqn
  have hs1000 : (1000 : ℝ) ≤ Real.sqrt ((q : ℝ) * n) := by
    calc (1000 : ℝ) = Real.sqrt (1000 ^ 2) := (Real.sqrt_sq (by norm_num)).symm
      _ ≤ Real.sqrt ((q : ℝ) * n) := Real.sqrt_le_sqrt (by nlinarith)
  have hQ : (4000 : ℝ) ≤ 4 * Real.sqrt ((q : ℝ) * n) := by linarith
  have hR := Rq_ge_041 (4 * Real.sqrt ((q : ℝ) * n)) e hQ he he1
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

theorem leftStart_lineage_gw_le_and_K_bound
    (n C : ℕ) (hn6 : 1000000 ≤ n) (P L0 R0 : Node) (w0 : ℕ)
    (hP : step n C P = .branch w0 L0 R0) (hI : OffInv n P) (hp : 0 < P.F.p)
    (hκ : 25 * (P.F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (P.F.D : ℝ)))
    (N L : ℕ → Node) (w : ℕ → ℕ) (M : ℕ) (h0 : N 0 = L0)
    (hs : ∀ j, j < M → step n C (N j) = .branch (w j) (L j) (N (j + 1)))
    (hbox : ∀ j, j < M → BoxAt n (postStrip n (N j)))
    (hh : ∀ j, 1 ≤ j → j ≤ M → 11 ≤ (N j).h) :
    (∀ j, j ≤ M → gwOf n (N j) ≤ 0) ∧
    (∀ j, j ≤ M →
      ((N j).F.K : ℝ) ≤ (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((N 0).F.q : ℝ) * n))) ∧
    (∀ j, j ≤ M → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N 0).F.q : ℝ) * n)) /
          ((N 0).F.q : ℝ))) := by
  have hn0 : 0 < n := by omega
  -- the entry: `N 0` is the left child of the post-strip node of `P`
  obtain ⟨v4, hv4, hu4, hL, -⟩ := step_branch_L_le n C P L0 R0 w0 hP
  have hu := step_branch_c1_lt n C P L0 R0 w0 hP
  have hpN : 0 < (postStrip n P).F.p := by rw [postStrip_F]; exact hp
  have hIN := postStrip_inv n P hI
  have hDeq : (postStrip n P).F.D = P.F.D := by rw [postStrip_F]
  have hκ' : 25 * ((postStrip n P).F.D : ℝ) ≤
      Real.sqrt ((n : ℝ) / ((postStrip n P).F.D : ℝ)) := by rw [hDeq]; exact hκ
  obtain ⟨hg0r, he0r, hX5r, hμ0r, hGAr⟩ :=
    leftStart_data n hn0 (postStrip n P) hIN hpN hu (u4of n (postStrip n P)) v4 hu4 hv4 hκ'
  have hN0 : N 0 = (postStrip n P).child1 (u4of n (postStrip n P))
      (u4of n (postStrip n P) + v4) := h0.trans hL
  rw [← hN0] at hg0r he0r hX5r hμ0r hGAr
  have hD : 0 < (postStrip n P).F.D := lt_of_lt_of_le hpN (postStrip n P).F.p_lt_D.le
  have hq0 : 0 < (N 0).F.q := by
    rw [hN0]; simp only [Node.child1, Farey.leftChild_q]; exact hD
  have hp0 : 0 < (N 0).F.p := by
    rw [hN0]; simp only [Node.child1, Farey.leftChild_p]; exact hpN
  have hI0 : OffInv n (N 0) := by
    rw [h0]; exact (step_branch_inv n C P L0 R0 w0 hP hI hp).1
  have hw0 : 1 ≤ (N 0).w := by
    rw [hN0]
    show 1 ≤ u4of n (postStrip n P)
    omega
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
  rw [← hXdef] at hX5r hμ0r hGAr
  have hXy : X * ((N 0).F.q : ℝ) = Real.sqrt (Real.sqrt (((N 0).F.q : ℝ) * n)) := by
    rw [hXdef]; unfold Xof; exact div_mul_cancel₀ _ hq0R.ne'
  obtain ⟨Rf, hRfdef⟩ : ∃ Rf : ℝ → ℝ, ∀ e, Rf e =
      Rq (4 * Real.sqrt (((N 0).F.q : ℝ) * n)) e / (2 * ((N 0).F.q : ℝ)) :=
    ⟨_, fun _ => rfl⟩
  obtain ⟨k, hkdef⟩ : ∃ k : ℕ → ℝ, ∀ j : ℕ,
      k j = ((N 0).F.K : ℝ) / (2 * ((N 0).F.q : ℝ)) + j := ⟨_, fun _ => rfl⟩
  obtain ⟨s0, hs0def⟩ : ∃ s0 : ℝ, s0 = Real.sqrt (eps2 n (N 0)) := ⟨_, rfl⟩
  have hs0sq : s0 ^ 2 = eps2 n (N 0) := by rw [hs0def]; exact Real.sq_sqrt he0r.1.le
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
  have hRf : ∀ e, 0 ≤ e → e ≤ 1 → 41 / 100 * X ≤ Rf e := by
    intro e he he1
    rw [hRfdef, hXdef]
    exact Rf_ge_041 n (N 0).F.q hq0 hqn e he he1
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
  have hg0 : gwOf n (N 0) ≤ 0 := hg0r.2
  have hg0' : -1 < gwOf n (N 0) := hg0r.1
  have hμ0 : gwOf n (N 0) + X * s0 - s0 ^ 2 ≤ muW n (N 0) := by
    rw [hs0sq]; exact hμ0r
  have key := lineage_gw_le X (eps2 n (N 0)) s0 (gwOf n (N 0)) (muW n (N 0)) M
    (fun j => gwOf n (N j)) (fun j => muW n (N j)) (fun j => eps2 n (N j)) k
    (fun j => FireRow n (N j)) Rf hX5r (by rw [hs0def]; exact Real.sqrt_nonneg _)
    hs0sq.symm he0r.2 rfl rfl rfl hg0 hg0' hμ0 (fun _ j hj => hGAr j hj) hRf hk hk0 hsurv
    hfire hεf hεn hgstep hμf hμn
  refine ⟨?_, ⟨?_, ?_⟩⟩
  · intro j hj
    exact key j hj
  · intro j hj
    by_cases hj0 : j = 0
    · subst j
      have hq0D : (N 0).F.q = (postStrip n P).F.D := by
        rw [hN0]
        simp [Node.child1, Farey.leftChild_q]
      have hK0nat : (N 0).F.K ≤ 2 * (N 0).F.q := by
        rw [hN0]
        let F := (postStrip n P).F
        change F.leftChild.K ≤ 2 * F.leftChild.q
        rw [F.leftChild_K, F.leftChild_q, F.D_eq]
        omega
      rw [hq0D] at hK0nat
      have hK0 := entry_K_le_of_parent_kappa n
        (postStrip n P).F.D (N 0).F.K hD hK0nat hκ'
      simpa [hq0D] using hK0
    · have hj1 : 1 ≤ j := by omega
      have hsurvj := hsurv j hj1 hj
      have hratio : ((N j).F.K : ℝ) /
          (2 * ((N 0).F.q : ℝ)) ≤ (1613 / 10000 : ℝ) * X := by
        calc
          ((N j).F.K : ℝ) / (2 * ((N 0).F.q : ℝ)) =
              k j := by rw [hKcast j hj, hkdef j]
          _ ≤ (1613 / 10000 : ℝ) * X := hsurvj
      have hmul := (div_le_iff₀ hq2).mp hratio
      nlinarith [hXy, hmul]
  · intro j hj
    by_cases hj0 : j = 0
    · subst j
      have hX5 : 5 ≤ X := by exact_mod_cast hX5r
      have hdepth : (3 : ℝ) < (4 / 5 : ℝ) * X := by
        nlinarith
      simpa [hXdef, Xof] using hdepth
    · have hj1 : 1 ≤ j := by omega
      have hsurvj := hsurv j hj1 hj
      have hX5 : 5 ≤ X := by exact_mod_cast hX5r
      have hjbound : (j : ℝ) ≤ (1613 / 10000 : ℝ) * X := by
        rw [hk j] at hsurvj
        linarith [hk0]
      have hdepth := survival_depth_margin_wide X (j : ℝ) hX5 hjbound
      simpa [hXdef, Xof] using hdepth

/-- Backwards-compatible scalar projection of the strengthened left-start theorem. -/
theorem leftStart_lineage_gw_le
    (n C : ℕ) (hn6 : 1000000 ≤ n) (P L0 R0 : Node) (w0 : ℕ)
    (hP : step n C P = .branch w0 L0 R0) (hI : OffInv n P) (hp : 0 < P.F.p)
    (hκ : 25 * (P.F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (P.F.D : ℝ)))
    (N L : ℕ → Node) (w : ℕ → ℕ) (M : ℕ) (h0 : N 0 = L0)
    (hs : ∀ j, j < M → step n C (N j) = .branch (w j) (L j) (N (j + 1)))
    (hbox : ∀ j, j < M → BoxAt n (postStrip n (N j)))
    (hh : ∀ j, 1 ≤ j → j ≤ M → 11 ≤ (N j).h) :
    ∀ j, j ≤ M → gwOf n (N j) ≤ 0 := by
  exact (leftStart_lineage_gw_le_and_K_bound n C hn6 P L0 R0 w0 hP hI hp hκ
    N L w M h0 hs hbox hh).1

end Sladkey
end DirichletDivisor
