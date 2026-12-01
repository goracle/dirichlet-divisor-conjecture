import DirichletDivisor.Sladkey.SurvDims
import DirichletDivisor.Sladkey.SurvAssemble
import DirichletDivisor.Sladkey.Prop6
import DirichletDivisor.Sladkey.Prop6Right

set_option linter.style.whitespace false

/-!
# Sladkey: path induction, part 1

* `pathNode_snoc`      : a path node of `l ++ [x]` is a child of the path node of `l`;
* `path_ctx`           : along the path from a root, at every small node `M` (`small` closed under
  taking parents): `OffInv`, `p, q > 0`, both chain contexts `LCtx 0`, `RCtx 0`, and the extended
  context `LCtx 1` (resp. `RCtx 1`) when the last step went left (resp. right).  The only input is
  that every small path node is a branch (so the chain survival bounds `11 ≤ w`, `11 ≤ h` of the
  earlier nodes are available); this is the `Surv` obligation, proved by the same induction later;
* `left_node_dims`, `right_node_dims` : non-terminality (`C < w`, `C < h`, `C ≤ 29`) at any node
  `N m` of a spine, for any parent `P` with `step P = branch _ (N m) _` (so `m = 0` is covered).
-/

namespace DirichletDivisor
namespace Sladkey

theorem pathNode_snoc (n C : ℕ) : ∀ (l : List Bool) (x : Bool) (N M : Node),
    pathNode n C N (l ++ [x]) = some M →
    ∃ (P L R : Node) (w : ℕ), pathNode n C N l = some P ∧ step n C P = .branch w L R ∧
      M = cond x R L := by
  intro l
  induction l with
  | nil =>
    intro x N M h
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · rw [List.nil_append, pathNode_cons_leaf n C N x [] k w hs] at h
      cases h
    · refine ⟨N, L, R, w, pathNode_nil n C N, hs, ?_⟩
      rw [List.nil_append, pathNode_cons_branch n C N L R x [] w hs, pathNode_nil] at h
      exact (Option.some.inj h).symm
  | cons y l ih =>
    intro x N M h
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · rw [List.cons_append, pathNode_cons_leaf n C N y _ k w hs] at h
      cases h
    · rw [List.cons_append, pathNode_cons_branch n C N L R y _ w hs] at h
      obtain ⟨P, L', R', w', hP, hs', hM⟩ := ih x (cond y R L) M h
      exact ⟨P, L', R', w', by rw [pathNode_cons_branch n C N L R y l w hs]; exact hP, hs', hM⟩

theorem path_ctx (n C : ℕ) (hC : C = 10) (N0 : Node) (hR : RootData n N0) (small : Node → Prop)
    (hclos : ∀ (P : Node) (w : ℕ) (L R : Node) (x : Bool),
      step n C P = .branch w L R → small (cond x R L) → small P)
    (hbr : ∀ (l : List Bool) (P : Node), pathNode n C N0 l = some P → small P →
      ∃ (w : ℕ) (L R : Node), step n C P = .branch w L R) :
    ∀ (l : List Bool) (M : Node), pathNode n C N0 l = some M → small M →
      OffInv n M ∧ 0 < M.F.p ∧ 0 < M.F.q ∧ LCtx n C 0 M ∧ RCtx n C 0 M ∧
      (∀ l', l = l' ++ [false] → LCtx n C 1 M) ∧ (∀ l', l = l' ++ [true] → RCtx n C 1 M) := by
  intro l
  induction l using List.reverseRecOn with
  | nil =>
    intro M hM _
    rw [pathNode_nil] at hM
    cases hM
    obtain ⟨hI, hp, hq, -⟩ := rootData_basic n N0 hR
    refine ⟨hI, hp, hq, lctx_head n C N0 (Or.inl hR), rctx_head n C N0 (Or.inl hR), ?_, ?_⟩
    · intro l' h
      simp at h
    · intro l' h
      simp at h
  | append_singleton l' x ih =>
    intro M hM hsm
    obtain ⟨P, L, R, w, hP, hs, hMeq⟩ := pathNode_snoc n C l' x N0 M hM
    have hsP : small P := hclos P w L R x hs (hMeq ▸ hsm)
    obtain ⟨hI, hp, hq, hL0, hR0, -, -⟩ := ih P hP hsP
    have hd := step_branch_dims n C P L R w hs
    rw [hC] at hd
    have hw11 : 11 ≤ P.w := by have := postStrip_w_le n P; omega
    have hh11 : 11 ≤ P.h := by have := postStrip_h_le n P; omega
    obtain ⟨hIL, hIR⟩ := step_branch_inv n C P L R w hs hI hp
    obtain ⟨⟨hpL, hqL⟩, ⟨hpR, hqR⟩⟩ := step_branch_pq n C P L R w hs hp hq
    have hLC1 := lctx_extend n C P L R w hs hw11 hL0
    have hRC1 := rctx_extend n C P L R w hs hh11 hR0
    cases x
    · have hML : M = L := hMeq
      subst hML
      refine ⟨hIL, hpL, hqL, lctx_mono n C M hLC1,
        rctx_head n C M (Or.inr ⟨P, R, w, hs, hI, hp⟩), fun l'' _ => hLC1, fun l'' h => ?_⟩
      have h2 := (List.append_inj' h rfl).2
      simp at h2
    · have hMR : M = R := hMeq
      subst hMR
      refine ⟨hIR, hpR, hqR, lctx_head n C M (Or.inr ⟨P, L, w, hs, hI, hp⟩),
        rctx_mono n C M hRC1, fun l'' h => ?_, fun l'' _ => hRC1⟩
      have h2 := (List.append_inj' h rfl).2
      simp at h2

theorem left_node_dims (n C : ℕ) (hn : 0 < n) (hC : C ≤ 29) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m) (P R : Node) (w : ℕ) (hs : step n C P = .branch w (N m) R)
    (hpP : 0 < P.F.p)
    (e0 : eps1 n (N 0) ≤ 13 / 2) (g0 : -3 < gOf n (N 0))
    (hup : ∀ j, j ≤ m → FireCol n (N j) → UpperOK n (strip1 n (N j)))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) / ((N j).F.p : ℝ)))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 10000)
    (hpq : (N m).F.p < (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t) (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t)
    (he2 : eps2 n (postStrip n (N m)) ≤ 15 / 2) :
    C < (postStrip n (N m)).w ∧ C < (postStrip n (N m)).h := by
  have hp : 0 < (N m).F.p := S.hp m le_rfl
  have hq : 0 < (N m).F.q := lt_trans hp hpq
  have hD0 : 0 < (N m).F.D := lt_of_lt_of_le hp (N m).F.p_lt_D.le
  have hmeq : (N m).F.m = (N m).F.p := by
    unfold Farey.m
    exact Nat.min_eq_left hpq.le
  have hmp : ((N m).F.p : ℝ) ≤ c * t := by
    rw [hmeq] at hmEnd
    exact hmEnd
  have hΛ : 40 < LamOf n (((N m).F.p : ℕ) : ℝ) (((N m).F.q : ℕ) : ℝ) (((N m).F.D : ℕ) : ℝ) :=
    lam_gt_forty_small n _ _ _ t c (by exact_mod_cast hp) (by exact_mod_cast hq)
      (by exact_mod_cast hD0) ht ht3 hc hmp hDEnd
  obtain ⟨hε, -⟩ := left_node_inputs n hn N S e0 g0 hup hK hA m le_rfl
  have hB : eps1 n (postStrip n (N m)) ≤ 15 / 2 := by linarith
  have hw := left_width_succ n C hn P (N m) R w hs hpP (15 / 2) (by linarith) hB
  have hh := left_height n hn N S g0 (15 / 2) m le_rfl hpq.le (by linarith) he2
  have hw' : (29 : ℝ) < ((postStrip n (N m)).w : ℝ) := by linarith
  have hh' : (29 : ℝ) < ((postStrip n (N m)).h : ℝ) := by linarith
  have hw'' : 29 < (postStrip n (N m)).w := by exact_mod_cast hw'
  have hh'' : 29 < (postStrip n (N m)).h := by exact_mod_cast hh'
  exact ⟨by omega, by omega⟩

theorem right_node_dims (n C : ℕ) (hn : 0 < n) (hC : C ≤ 29) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m) (P L : Node) (w : ℕ) (hs : step n C P = .branch w L (N m))
    (hI : OffInv n P) (hpP : 0 < P.F.p) (hqP : 0 < P.F.q)
    (e0 : eps2 n (N 0) ≤ 13 / 2) (g0 : -3 < gwOf n (N 0))
    (hup : ∀ j, j ≤ m → FireRow n (N j) → UpperOKRow n (N j))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) / ((N j).F.q : ℝ)))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 10000)
    (hqp : (N m).F.q < (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t) (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t)
    (he1 : eps1 n (postStrip n (N m)) ≤ 15 / 2) :
    C < (postStrip n (N m)).w ∧ C < (postStrip n (N m)).h := by
  have hq : 0 < (N m).F.q := S.hq m le_rfl
  have hp : 0 < (N m).F.p := lt_trans hq hqp
  have hD0 : 0 < (N m).F.D := lt_of_lt_of_le hp (N m).F.p_lt_D.le
  have hmeq : (N m).F.m = (N m).F.q := by
    unfold Farey.m
    exact Nat.min_eq_right hqp.le
  have hmq : ((N m).F.q : ℝ) ≤ c * t := by
    rw [hmeq] at hmEnd
    exact hmEnd
  have hΛ : 40 < LamOf n (((N m).F.q : ℕ) : ℝ) (((N m).F.p : ℕ) : ℝ) (((N m).F.D : ℕ) : ℝ) :=
    lam_gt_forty_small n _ _ _ t c (by exact_mod_cast hq) (by exact_mod_cast hp)
      (by exact_mod_cast hD0) ht ht3 hc hmq hDEnd
  obtain ⟨hε, -⟩ := right_node_inputs n hn N S e0 g0 hup hK hA m le_rfl
  have hB : eps2 n (postStrip n (N m)) ≤ 15 / 2 := by linarith
  have hh := right_height_succ n C hn P L (N m) w hs hI hpP hqP (15 / 2) (by linarith) hB
  have hw := right_width n hn N S g0 (15 / 2) m le_rfl hqp.le (by linarith) he1
  have hw' : (29 : ℝ) < ((postStrip n (N m)).w : ℝ) := by linarith
  have hh' : (29 : ℝ) < ((postStrip n (N m)).h : ℝ) := by linarith
  have hw'' : 29 < (postStrip n (N m)).w := by exact_mod_cast hw'
  have hh'' : 29 < (postStrip n (N m)).h := by exact_mod_cast hh'
  exact ⟨by omega, by omega⟩

end Sladkey
end DirichletDivisor
