import DirichletDivisor.Sladkey.SurvLeftWire
import DirichletDivisor.Sladkey.SurvCrossDims
import DirichletDivisor.Sladkey.SurvEndpoint
import DirichletDivisor.Sladkey.SurvSpineHKA

set_option linter.style.whitespace false

/-!
# Sladkey: the endpoint of a left chain at the crossing is a fallback

Analogue of `left_branch_of_chain` where the smallness `D ≤ 9ct` of the endpoint is replaced by the
crossing data of `left_spine_cross`:

* curvature `25 D(A j)³ < 4n` for `j ≤ m` (it holds up to the parent `A m`), and
* `4n ≤ 25 D(A (m+1))³`, `390625 D(A (m+1))³ < 87808 n` at the endpoint `M = A (m+1)`.

The conclusion is that `M` is a fallback leaf of work `1 + min w h` (post-strip), with
`Λ − 21/2 < w, h` where `Λ = LamOf n p q D` at `M`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem left_fallback_of_chain (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (A Rr : ℕ → Node) (w : ℕ → ℕ) (m : ℕ)
    (hhead : LeftHead n C (A 0))
    (hst : ∀ j, j < m + 1 → step n C (A j) = .branch (w j) (A (j + 1)) (Rr j))
    (hh : ∀ j, 1 ≤ j → j < m + 1 → 11 ≤ (A j).w)
    (e0 : eps1 n (A 1) ≤ 13 / 2) (g0 : -3 < gOf n (A 1))
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hpt0 : ((A 1).F.p : ℝ) ≤ t / 10000)
    (hmo0 : 50 ≤ ((A 1).F.p : ℝ) * ((A 1).F.q : ℝ))
    (hcurv : ∀ j, j ≤ m → 25 * (A j).F.D ^ 3 < 4 * n)
    (hbig : 4 * n ≤ 25 * (A (m + 1)).F.D ^ 3)
    (hcross : 390625 * (A (m + 1)).F.D ^ 3 < 87808 * n)
    (h1000 : 1000 * (A (m + 1)).F.p ≤ (A (m + 1)).F.D) (h400 : 400 ≤ (A (m + 1)).F.D) :
    ∃ r : FallbackReason,
      step n C (A (m + 1)) = .leaf (.fallback r)
        (1 + min (postStrip n (A (m + 1))).w (postStrip n (A (m + 1))).h) ∧
      LamOf n (((A (m + 1)).F.p : ℕ) : ℝ) (((A (m + 1)).F.q : ℕ) : ℝ) (((A (m + 1)).F.D : ℕ) : ℝ)
          - 21 / 2 < ((postStrip n (A (m + 1))).w : ℝ) ∧
      LamOf n (((A (m + 1)).F.p : ℕ) : ℝ) (((A (m + 1)).F.q : ℕ) : ℝ) (((A (m + 1)).F.D : ℕ) : ℝ)
          - 21 / 2 < ((postStrip n (A (m + 1))).h : ℝ) := by
  have hn : 0 < n := by omega
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  obtain ⟨hI0, hp0, hh0⟩ := leftHead_spine_start n C (A 0) hhead
  have Sf : IsLeftSpine n A (m + 1) := isLeftSpine_of_chain n C (m + 1) A Rr w hI0 hp0 hh0 hst
  have hs0 := hst 0 (by omega)
  have hF0 := (step_branch_F n C (A 0) (A 1) (Rr 0) (w 0) hs0).1
  have hI1 : OffInv n (A 1) := (step_branch_inv n C (A 0) (A 1) (Rr 0) (w 0) hs0 hI0 hp0).1
  have hp1 : 0 < (A 1).F.p := by rw [hF0, Farey.leftChild_p]; exact hp0
  have hh1 : 1 ≤ (A 1).h := by
    have := step_branch_pos n C (A 0) (A 1) (Rr 0) (w 0) hs0
    omega
  have S : IsLeftSpine n (fun j => A (j + 1)) m :=
    isLeftSpine_of_chain n C m (fun j => A (j + 1)) (fun j => Rr (j + 1)) (fun j => w (j + 1))
      hI1 hp1 hh1 (fun j hj => hst (j + 1) (by omega))
  -- `hK`, `hA` from the curvature at the parents
  have hq0 : (((fun j => A (j + 1)) 0).F.q : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ) := by
    show ((A 1).F.q : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ)
    rw [hF0, Farey.leftChild_q]
    exact cube_le_of_le_D n _ _ le_rfl (hcurv 0 (by omega))
  obtain ⟨hK, hA⟩ := left_hKA_entry_cross n hn (fun j => A (j + 1)) S t ht ht3 hpt0 hmo0 hq0
    (fun j hj => hcurv (j + 1) (by omega))
  have hDm := hcurv m le_rfl
  have hkP : ((A m).F.D : ℝ) ≤ (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((A m).F.D : ℝ)) := by
    have hpm : 0 < (A m).F.p := Sf.hp m (by omega)
    have hDpos : (0 : ℝ) < ((A m).F.D : ℝ) := by
      have := (A m).F.p_lt_D
      exact_mod_cast (by omega : 0 < (A m).F.D)
    refine hk_of_cube _ _ _ hDpos hnR (by norm_num) ?_
    have h3 : (25 : ℝ) * ((A m).F.D : ℝ) ^ 3 < 4 * (n : ℝ) := by exact_mod_cast hDm
    have e : ((2 : ℝ) / 5) ^ 2 = 4 / 25 := by norm_num
    rw [e]
    linarith
  have hsP := hst m (by omega)
  have hpP : 0 < (A m).F.p := Sf.hp m (by omega)
  have hpq : (A (m + 1)).F.p < (A (m + 1)).F.q := by
    have hF := (step_branch_F n C (A m) (A (m + 1)) (Rr m) (w m) hsP).1
    rw [hF, Farey.leftChild_p, Farey.leftChild_q]
    exact (A m).F.p_lt_D
  have hg_A : ∀ j, 1 ≤ j → j ≤ m → gOf n (A j) ≤ 0 :=
    leftHead_g n C hn6 (A 0) hhead A Rr w m rfl (fun j hj => hst j (by omega))
      (fun j h1 hj => hh j h1 (by omega))
  have hup_A : ∀ j, j < m → FireCol n (A (j + 1)) → UpperOK n (strip1 n (A (j + 1))) := by
    intro j hj _
    refine upperOK_of_g_le n _ (by rw [strip1_F]; exact Sf.hp (j + 1) (by omega)) ?_ ?_
    · rw [gOf_strip1 n _ (Sf.hpos (j + 1) (by omega))]
      exact hg_A (j + 1) (by omega) (by omega)
    · rw [eps1_strip1]
      exact (eps_pos_of_off n _ (Sf.inv (j + 1) (by omega))).1
  have hE1 : eps1 n (A (m + 1)) ≤ eps1 n (A 1) + 1 :=
    left_eps1_endpoint_le n hn (fun j => A (j + 1)) S e0 g0 hup_A hK hA
  have hp : 0 < (A (m + 1)).F.p := Sf.hp (m + 1) le_rfl
  have hq : 0 < (A (m + 1)).F.q := lt_trans hp hpq
  have hD0 : 0 < (A (m + 1)).F.D := lt_of_lt_of_le hp (A (m + 1)).F.p_lt_D.le
  -- `Λ ≥ 40` at the endpoint
  have hpconst : (A (m + 1)).F.p = (A 1).F.p := (left_K_ge n (fun j => A (j + 1)) S m le_rfl).1
  have hqmono : (A 1).F.q ≤ (A (m + 1)).F.q := left_q_ge n (fun j => A (j + 1)) S m le_rfl
  have hmp : ((A (m + 1)).F.p : ℝ) ≤ 1 / 10000 * t := by
    rw [hpconst]; linarith
  have hmo : 50 ≤ ((A (m + 1)).F.p : ℝ) * ((A (m + 1)).F.q : ℝ) := by
    rw [hpconst]
    have hq' : ((A 1).F.q : ℝ) ≤ ((A (m + 1)).F.q : ℝ) := by exact_mod_cast hqmono
    have hp0' : (0 : ℝ) ≤ ((A 1).F.p : ℝ) := Nat.cast_nonneg _
    nlinarith [mul_le_mul_of_nonneg_left hq' hp0']
  have hDt : ((A (m + 1)).F.D : ℝ) ≤ 62 / 100 * t := D_le_of_cross n _ t ht ht3 hcross
  have hΛ : 40 ≤ LamOf n (((A (m + 1)).F.p : ℕ) : ℝ) (((A (m + 1)).F.q : ℕ) : ℝ)
      (((A (m + 1)).F.D : ℕ) : ℝ) :=
    lam_ge_forty_cross n _ _ _ t (by exact_mod_cast hp) (by exact_mod_cast hq)
      (by exact_mod_cast hD0) ht ht3 hmo hDt hmp
  -- coarse survival of the endpoint: `11 ≤ M.w`
  have hB : eps1 n (postStrip n (A (m + 1))) ≤ 17 / 2 := by
    have := (postStrip_eps1 n (A (m + 1))).2
    linarith
  have hwM := left_width_succ n C hn (A m) (A (m + 1)) (Rr m) (w m) hsP hpP (17 / 2)
    (by linarith) hB
  have hw11M : 11 ≤ (A (m + 1)).w := by
    have h1 := postStrip_w_le n (A (m + 1))
    have h2 : (31 : ℝ) < ((postStrip n (A (m + 1))).w : ℝ) := by linarith
    have h3 : 31 < (postStrip n (A (m + 1))).w := by exact_mod_cast h2
    omega
  have hg_B : ∀ j, 1 ≤ j → j ≤ m + 1 → gOf n (A j) ≤ 0 := by
    refine leftHead_g n C hn6 (A 0) hhead A Rr w (m + 1) rfl (fun j hj => hst j hj) ?_
    intro j h1 h2
    by_cases hj : j < m + 1
    · exact hh j h1 hj
    · have hj' : j = m + 1 := by omega
      rw [hj']
      exact hw11M
  have hup : ∀ j, j ≤ m → FireCol n (A (j + 1)) → UpperOK n (strip1 n (A (j + 1))) := by
    intro j hj _
    refine upperOK_of_g_le n _ (by rw [strip1_F]; exact Sf.hp (j + 1) (by omega)) ?_ ?_
    · rw [gOf_strip1 n _ (Sf.hpos (j + 1) (by omega))]
      exact hg_B (j + 1) (by omega) (by omega)
    · rw [eps1_strip1]
      exact (eps_pos_of_off n _ (Sf.inv (j + 1) (by omega))).1
  have hgw := (step_branch_gw_left n C (A m) (A (m + 1)) (Rr m) (w m) hsP hpP).1
  have hgw' : -1 < gwOf n (postStrip n (A (m + 1))) := by
    rw [gwOf_postStrip n _ (by omega)]
    exact hgw
  have h5 := step_branch_L_eps2_le_five n C hn (A m) (A (m + 1)) (Rr m) (w m) hsP
    (Sf.inv m (by omega)) hpP hkP
  have h6 := eps2_post_le_succ n (A (m + 1))
  have he2 : eps2 n (postStrip n (A (m + 1))) ≤ 15 / 2 := by linarith
  obtain ⟨⟨hwC, hhC⟩, hwΛ, hhΛ⟩ := left_node_dims_of_lam n C hn (by omega) (fun j => A (j + 1)) S
    (A m) (Rr m) (w m) hsP hpP e0 g0 hup hK hA hpq hΛ he2
  have hbigR : (n : ℝ) ≤ 25 / 4 * ((A (m + 1)).F.D : ℝ) ^ 3 := by
    have h3 : (4 : ℝ) * (n : ℝ) ≤ 25 * ((A (m + 1)).F.D : ℝ) ^ 3 := by exact_mod_cast hbig
    linarith
  obtain ⟨r, hr⟩ := left_child_fallback n C (A m) (A (m + 1)) (Rr m) (w m) hsP hpP hn
    h1000 h400 hbigR hwC hhC
  exact ⟨r, hr, hwΛ, hhΛ⟩

end Sladkey
end DirichletDivisor
