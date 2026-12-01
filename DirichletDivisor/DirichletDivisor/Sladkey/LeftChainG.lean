import DirichletDivisor.Sladkey.RightLineageGwRoot
import DirichletDivisor.Sladkey.RightChildStart
import DirichletDivisor.Sladkey.LeftChainSurvive
import DirichletDivisor.Sladkey.LineageDynLeft
import DirichletDivisor.Sladkey.ColSlack

set_option linter.style.whitespace false

/-!
# Sladkey: `g ≤ 0` along a left lineage that starts at a right child
(left_chain_strips Theorem 10 / span_law Thm 3(c), height half, `X ≥ 5` range)

`N 0` is the right child `R0` of a branch `P` with parent `κ ≤ 1/25` (`25 D ≤ √(n/D)`), and
`N 0, N 1, …, N M` is the run of left children,
`step n C (N j) = .branch (w j) (N (j+1)) (R j)`, all of whose nodes `N j` (`1 ≤ j ≤ M`) survive
(`11 ≤ w`).

The abstract dynamics `lineage_g_le` (`LineageDynLeft`) is instantiated with

* `g j = gOf (N j)`, `μ j = muH (N j)`, `ε j = eps1 (N j)`, `f j = FireCol (N j)`,
* `k j = K₀/(2 p₀) + j  (= K_j/(2 p₀))`, `Rf e = r_p(e)/(2 p₀)`, `X = Xof n p₀`,

with inputs from `rightStart_data`, `Rf_ge_041`, `Rf_ge_066`, `left_child_K_small` +
`K_le_of_pow4`, and `g_left`, `eps1_post_exact`, `muH_child1`, `muH_postStrip_*`,
`fireCol_iff_muH_le`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem postStrip_h_le (n : ℕ) (N : Node) : (postStrip n N).h ≤ N.h := by
  have h1 : (strip1 n N).h ≤ N.h := by
    unfold strip1
    split_ifs <;> first | exact le_rfl | simp
  have h2 : (strip2 n (strip1 n N)).h = (strip1 n N).h := by
    unfold strip2
    split_ifs <;> rfl
  unfold postStrip
  rw [h2]
  exact h1

theorem rightStart_lineage_g_le_and_K_bound
    (n C : ℕ) (hn6 : 1000000 ≤ n) (P L0 R0 : Node) (w0 : ℕ)
    (hP : step n C P = .branch w0 L0 R0) (hI : OffInv n P) (hp : 0 < P.F.p)
    (hκ : 25 * (P.F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (P.F.D : ℝ)))
    (N R : ℕ → Node) (w : ℕ → ℕ) (M : ℕ) (h0 : N 0 = R0)
    (hs : ∀ j, j < M → step n C (N j) = .branch (w j) (N (j + 1)) (R j))
    (hh : ∀ j, 1 ≤ j → j ≤ M → 11 ≤ (N j).w) :
    (∀ j, j ≤ M → gOf n (N j) ≤ 0) ∧
    (∀ j, j ≤ M →
      ((N j).F.K : ℝ) ≤ (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((N 0).F.p : ℝ) * n))) ∧
    (∀ j, j ≤ M → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N 0).F.p : ℝ) * n)) /
          ((N 0).F.p : ℝ))) := by
  have hn0 : 0 < n := by omega
  -- the entry: `N 0` is the right child of the post-strip node of `P`
  obtain ⟨v5, hv5, hu4, hR, -⟩ := step_branch_R_le n C P L0 R0 w0 hP
  have hu := step_branch_c1_lt n C P L0 R0 w0 hP
  have hpN : 0 < (postStrip n P).F.p := by rw [postStrip_F]; exact hp
  have hIN := postStrip_inv n P hI
  have hDeq : (postStrip n P).F.D = P.F.D := by rw [postStrip_F]
  have hκ' : 25 * ((postStrip n P).F.D : ℝ) ≤
      Real.sqrt ((n : ℝ) / ((postStrip n P).F.D : ℝ)) := by rw [hDeq]; exact hκ
  obtain ⟨θ, hθ0, hθ1, hg0r, hεr, he0pos, hX5r, hμ0r⟩ :=
    rightStart_data n hn0 (postStrip n P) hIN hpN hu (u4of n (postStrip n P)) v5 hu4 hv5 hκ'
  have hN0 : N 0 = (postStrip n P).child2 (u4of n (postStrip n P) + 1 + v5) v5 := h0.trans hR
  rw [← hN0] at hg0r hεr he0pos hX5r hμ0r
  have hD : 0 < (postStrip n P).F.D := lt_of_lt_of_le hpN (postStrip n P).F.p_lt_D.le
  have hp0 : 0 < (N 0).F.p := by
    rw [hN0]; simp only [Node.child2, Farey.rightChild_p]; exact hD
  have hI0 : OffInv n (N 0) := by
    rw [h0]; exact (step_branch_inv n C P L0 R0 w0 hP hI hp).2
  have hqn : 1000000 ≤ (N 0).F.p * n := by nlinarith [hn6, hp0]
  have hpj : ∀ j, j ≤ M → (N j).F.p = (N 0).F.p :=
    fun j hj => (left_chain_qK n C N R w M hs j hj).1
  have hKj : ∀ j, j ≤ M → (N 0).F.K + 2 * (N 0).F.p * j = (N j).F.K :=
    fun j hj => (left_chain_qK n C N R w M hs j hj).2
  have hpAll : ∀ j, j ≤ M → 0 < (N j).F.p := by
    intro j hj; rw [hpj j hj]; exact hp0
  have hIall : ∀ j, j ≤ M → OffInv n (N j) :=
    offInv_chain_left n C N R w M hs (fun j hj => hpAll j hj.le) hI0
  have hhpos : ∀ j, j < M → 1 ≤ (N j).h := by
    intro j hj
    obtain ⟨u, v, hL, hv⟩ := step_branch_L_lt n C (N j) _ _ _ (hs j hj)
    have := postStrip_h_le n (N j)
    omega
  have hstep : ∀ j, j < M →
      ∃ u v, v ≤ (postStrip n (N j)).h ∧ N (j + 1) = (postStrip n (N j)).child1 u v := by
    intro j hj
    obtain ⟨v4, -, -, hL, hle⟩ := step_branch_L_le n C (N j) (N (j + 1)) (R j) (w j) (hs j hj)
    exact ⟨_, _, hle, hL⟩
  have hp0R : (0 : ℝ) < ((N 0).F.p : ℝ) := by exact_mod_cast hp0
  have hp2 : (0 : ℝ) < 2 * ((N 0).F.p : ℝ) := mul_pos (by norm_num) hp0R
  have hZ : (0 : ℝ) < ((N 0).F.p : ℝ) * n := mul_pos hp0R (by exact_mod_cast hn0)
  -- abstractions
  obtain ⟨X, hXdef⟩ : ∃ X : ℝ, X = Xof n (N 0).F.p := ⟨_, rfl⟩
  rw [← hXdef] at hεr hX5r hμ0r
  have hXy : X * ((N 0).F.p : ℝ) = Real.sqrt (Real.sqrt (((N 0).F.p : ℝ) * n)) := by
    rw [hXdef]; unfold Xof; exact div_mul_cancel₀ _ hp0R.ne'
  obtain ⟨Rf, hRfdef⟩ : ∃ Rf : ℝ → ℝ, ∀ e, Rf e =
      Rq (4 * Real.sqrt (((N 0).F.p : ℝ) * n)) e / (2 * ((N 0).F.p : ℝ)) :=
    ⟨_, fun _ => rfl⟩
  obtain ⟨k, hkdef⟩ : ∃ k : ℕ → ℝ, ∀ j : ℕ,
      k j = ((N 0).F.K : ℝ) / (2 * ((N 0).F.p : ℝ)) + j := ⟨_, fun _ => rfl⟩
  obtain ⟨s0, hs0def⟩ : ∃ s0 : ℝ, s0 = Real.sqrt (eps1 n (N 0)) := ⟨_, rfl⟩
  have hs0sq : s0 ^ 2 = eps1 n (N 0) := by rw [hs0def]; exact Real.sq_sqrt he0pos.le
  rw [← hs0def] at hμ0r
  have hKcast : ∀ j, j ≤ M → ((N j).F.K : ℝ) / (2 * ((N 0).F.p : ℝ)) =
      ((N 0).F.K : ℝ) / (2 * ((N 0).F.p : ℝ)) + j := by
    intro j hj
    have h1 := hKj j hj
    have h2 : ((N 0).F.K : ℝ) + 2 * ((N 0).F.p : ℝ) * (j : ℝ) = ((N j).F.K : ℝ) := by
      exact_mod_cast h1
    rw [← h2, add_div]
    congr 1
    field_simp
  -- one-step data along the lineage
  have hεpost : ∀ j, j < M →
      eps1 n (N (j + 1)) = eps1 n (N j) + (if FireCol n (N j) then 1 else 0) := by
    intro j hj
    obtain ⟨u, v, hv, hN⟩ := hstep j hj
    rw [hN, eps1_left, eps1_post_exact]
  have hgstep : ∀ j, j < M → gOf n (N (j + 1)) = gOf n (N j) + eps1 n (N (j + 1)) - 1 := by
    intro j hj
    obtain ⟨u, v, hv, hN⟩ := hstep j hj
    have hpP : 0 < (postStrip n (N j)).F.p := by rw [postStrip_F]; exact hpAll j hj.le
    have e1 : eps1 n (N (j + 1)) = eps1 n (postStrip n (N j)) := by rw [hN, eps1_left]
    rw [e1, hN, g_left n _ u v hv hpP, gOf_postStrip n _ (hhpos j hj)]
  have hμpost : ∀ j, j < M → muH n (N (j + 1)) = muH n (postStrip n (N j)) - 1 := by
    intro j hj
    obtain ⟨u, v, hv, hN⟩ := hstep j hj
    have hpP : 0 < (postStrip n (N j)).F.p := by rw [postStrip_F]; exact hpAll j hj.le
    rw [hN, muH_child1 n _ u v hv hpP]
  -- inputs of `lineage_g_le`
  have hfire : ∀ j, j < M → gOf n (N j) ≤ 0 → (FireCol n (N j) ↔ muH n (N j) ≤ 0) :=
    fun j hj hg => fireCol_iff_muH_le n (N j) (hpAll j hj.le) (hIall j hj.le) (hhpos j hj) hg
  have hεf : ∀ j, j < M → FireCol n (N j) → eps1 n (N (j + 1)) = eps1 n (N j) + 1 := by
    intro j hj hf
    rw [hεpost j hj, if_pos hf]
  have hεn : ∀ j, j < M → ¬ FireCol n (N j) → eps1 n (N (j + 1)) = eps1 n (N j) := by
    intro j hj hf
    rw [hεpost j hj, if_neg hf, add_zero]
  have hμf : ∀ j, j < M → FireCol n (N j) →
      muH n (N (j + 1)) = muH n (N j) + (Rf (eps1 n (N j)) - k j) - 1 := by
    intro j hj hf
    have hpjR : ((N j).F.p : ℝ) = ((N 0).F.p : ℝ) := by exact_mod_cast hpj j hj.le
    rw [hμpost j hj, muH_postStrip_fire n (N j) (hpAll j hj.le) (hhpos j hj) hf,
      hpjR, hRfdef, hkdef, ← hKcast j hj.le]
    ring
  have hμn : ∀ j, j < M → ¬ FireCol n (N j) → muH n (N (j + 1)) = muH n (N j) - 1 := by
    intro j hj hf
    rw [hμpost j hj, muH_postStrip_nofire n (N j) (hpAll j hj.le) (hhpos j hj) hf]
  have hk : ∀ j : ℕ, k j = k 0 + j := by
    intro j
    rw [hkdef j, hkdef 0]
    simp
  have hk0 : 0 ≤ k 0 := by rw [hkdef 0]; positivity
  have hRf1 : ∀ e, 0 ≤ e → e ≤ 1 → 41 / 100 * X ≤ Rf e := by
    intro e he he1
    rw [hRfdef, hXdef]
    exact Rf_ge_041 n (N 0).F.p hp0 hqn e he he1
  have hRf2 : ∀ e, 0 ≤ e → e ≤ 4 / 25 → 66 / 100 * X ≤ Rf e := by
    intro e he he1
    rw [hRfdef, hXdef]
    exact Rf_ge_066 n (N 0).F.p hp0 hqn e he (by linarith)
  have hsurv : ∀ j : ℕ, 1 ≤ j → j ≤ M → k j ≤ 1613 / 10000 * X := by
    intro j hj1 hjM
    obtain ⟨j', rfl⟩ : ∃ j', j = j' + 1 := ⟨j - 1, by omega⟩
    have hpj' := hpj j' (by omega)
    have hqn' : 1000000 ≤ (N j').F.p * n := by rw [hpj']; exact hqn
    have key := left_child_K_small n C hn0 (N j') (N (j' + 1)) (R j') (w j')
      (hs j' (by omega)) (hpAll j' (by omega)) (hIall j' (by omega)) 10
      (by have := hh (j' + 1) hj1 hjM; omega) le_rfl hqn'
    rw [hpj'] at key
    push_cast at key
    have hKbound : ((N (j' + 1)).F.K : ℝ) ≤
        3226 / 10000 * Real.sqrt (Real.sqrt (((N 0).F.p : ℝ) * n)) := by
      refine K_le_of_pow4 _ _ (((N 0).F.p : ℝ) * n) (Real.sqrt_nonneg _)
        (sqrt_sqrt_pow4 _ hZ.le) hZ ?_
      linarith
    rw [hkdef, ← hKcast (j' + 1) hjM, div_le_iff₀ hp2]
    nlinarith [hXy, hKbound]
  have hg0 : gOf n (N 0) = eps1 n (N 0) - 1 - θ := hg0r
  have hμ0 : X * s0 - 2 ≤ muH n (N 0) := hμ0r
  have key := lineage_g_le X θ (eps1 n (N 0)) s0 (muH n (N 0)) M
    (fun j => gOf n (N j)) (fun j => muH n (N j)) (fun j => eps1 n (N j)) k
    (fun j => FireCol n (N j)) Rf hX5r hθ0 hθ1 (by rw [hs0def]; exact Real.sqrt_nonneg _)
    hs0sq.symm hεr hg0 rfl rfl hμ0 hRf1 hRf2 hk hk0 hsurv
    hfire hεf hεn hgstep hμf hμn
  refine ⟨?_, ⟨?_, ?_⟩⟩
  · intro j hj
    exact key j hj
  · intro j hj
    by_cases hj0 : j = 0
    · subst j
      have hp0D : (N 0).F.p = (postStrip n P).F.D := by
        rw [hN0]
        simp [Node.child2, Farey.rightChild_p]
      have hK0nat : (N 0).F.K ≤ 2 * (N 0).F.p := by
        rw [hN0]
        let F := (postStrip n P).F
        change F.rightChild.K ≤ 2 * F.rightChild.p
        rw [F.rightChild_K, F.rightChild_p, F.D_eq]
        omega
      rw [hp0D] at hK0nat
      have hK0 := entry_K_le_of_parent_kappa n
        (postStrip n P).F.D (N 0).F.K hD hK0nat hκ'
      simpa [hp0D] using hK0
    · have hj1 : 1 ≤ j := by omega
      have hsurvj := hsurv j hj1 hj
      have hratio : ((N j).F.K : ℝ) /
          (2 * ((N 0).F.p : ℝ)) ≤ (1613 / 10000 : ℝ) * X := by
        calc
          ((N j).F.K : ℝ) / (2 * ((N 0).F.p : ℝ)) =
              k j := by rw [hKcast j hj, hkdef j]
          _ ≤ (1613 / 10000 : ℝ) * X := hsurvj
      have hmul := (div_le_iff₀ hp2).mp hratio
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

/-- Backwards-compatible scalar projection of the strengthened lineage theorem. -/
theorem rightStart_lineage_g_le
    (n C : ℕ) (hn6 : 1000000 ≤ n) (P L0 R0 : Node) (w0 : ℕ)
    (hP : step n C P = .branch w0 L0 R0) (hI : OffInv n P) (hp : 0 < P.F.p)
    (hκ : 25 * (P.F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (P.F.D : ℝ)))
    (N R : ℕ → Node) (w : ℕ → ℕ) (M : ℕ) (h0 : N 0 = R0)
    (hs : ∀ j, j < M → step n C (N j) = .branch (w j) (N (j + 1)) (R j))
    (hh : ∀ j, 1 ≤ j → j ≤ M → 11 ≤ (N j).w) :
    ∀ j, j ≤ M → gOf n (N j) ≤ 0 := by
  exact (rightStart_lineage_g_le_and_K_bound n C hn6 P L0 R0 w0 hP hI hp hκ
    N R w M h0 hs hh).1

end Sladkey
end DirichletDivisor
