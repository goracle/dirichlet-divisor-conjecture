import DirichletDivisor.Sladkey.DL
import DirichletDivisor.Sladkey.SpineBridge

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- Along repeated children in one direction, both `m` and `D` are nondecreasing. -/
theorem dl_chain_mono
    (G : ℕ → Farey) (m : ℕ) (side : Bool)
    (hstep : ∀ j, j < m → G (j + 1) = (G j).child side) :
    ∀ j k, j ≤ k → k ≤ m →
      (G j).m ≤ (G k).m ∧ (G j).D ≤ (G k).D := by
  intro j k
  induction k with
  | zero =>
      intro hj hk
      have hj0 : j = 0 := by omega
      subst j
      exact ⟨le_rfl, le_rfl⟩
  | succ k ih =>
      intro hj hk
      by_cases hjk : j ≤ k
      · have hprev := ih hjk (by omega)
        have hnext :
            (G k).m ≤ (G (k + 1)).m ∧
            (G k).D ≤ (G (k + 1)).D := by
          rw [hstep k (by omega)]
          exact dl_farey_child_mono (G k) side
        exact ⟨hprev.1.trans hnext.1, hprev.2.trans hnext.2⟩
      · have hjEq : j = k + 1 := by omega
        subst j
        exact ⟨le_rfl, le_rfl⟩

/--
Small `(m,D)` at the endpoint of a one-direction Farey chain
propagates to every preceding node, including the curvature bound.
-/
theorem dl_chain_small_curvature
    (n : ℕ) (t c : ℝ) (G : ℕ → Farey) (m : ℕ) (side : Bool)
    (hstep : ∀ j, j < m → G (j + 1) = (G j).child side)
    (hDpos : ∀ j, j ≤ m → 0 < (G j).D)
    (ht : 0 < t) (hn : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hmEnd : ((G m).m : ℝ) ≤ c * t)
    (hDEnd : ((G m).D : ℝ) ≤ 9 * c * t) :
    ∀ j, j ≤ m →
      ((G j).m : ℝ) ≤ c * t ∧
      ((G j).D : ℝ) ≤ 9 * c * t ∧
      ((G j).D : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((G j).D : ℝ)) := by
  intro j hj
  have hmono := dl_chain_mono G m side hstep j m hj le_rfl
  have hmcast : ((G j).m : ℝ) ≤ ((G m).m : ℝ) := by
    exact_mod_cast hmono.1
  have hDcast : ((G j).D : ℝ) ≤ ((G m).D : ℝ) := by
    exact_mod_cast hmono.2
  have hmj : ((G j).m : ℝ) ≤ c * t := hmcast.trans hmEnd
  have hDj : ((G j).D : ℝ) ≤ 9 * c * t := hDcast.trans hDEnd
  have hcurv := small_D_curvature n t c (G j).D
    ht hn hc0 hc_small (hDpos j hj) hDj
  exact ⟨hmj, hDj, hcurv⟩

/-- Farey data of consecutive nodes on a left spine follow left children. -/
theorem dl_left_spine_F_step
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m) :
    ∀ j, j < m →
      (N (j + 1)).F = (N j).F.leftChild := by
  intro j hj
  obtain ⟨u, v, hv, hN⟩ := S.step j hj
  rw [hN]
  simp [Node.child1, postStrip_F]

/-- Farey data of consecutive nodes on a right spine follow right children. -/
theorem dl_right_spine_F_step
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m) :
    ∀ j, j < m →
      (N (j + 1)).F = (N j).F.rightChild := by
  intro j hj
  obtain ⟨u, v, hu, hN⟩ := S.step j hj
  rw [hN]
  simp [Node.child2, postStrip_F]

/-- Small `(m,D)` at the end of a left spine gives curvature at every spine node. -/
theorem dl_left_spine_curvature_of_endpoint
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (t c : ℝ) (ht : 0 < t) (hn : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    ∀ j, j ≤ m →
      ((N j).F.m : ℝ) ≤ c * t ∧
      ((N j).F.D : ℝ) ≤ 9 * c * t ∧
      ((N j).F.D : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((N j).F.D : ℝ)) := by
  have hstep :
      ∀ j, j < m →
        (N (j + 1)).F = (N j).F.child false := by
    intro j hj
    rw [dl_left_spine_F_step n N S j hj]
    rfl
  have hDpos : ∀ j, j ≤ m → 0 < (N j).F.D := by
    intro j hj
    exact lt_of_lt_of_le (S.hp j hj) ((N j).F.p_lt_D.le)
  exact dl_chain_small_curvature n t c
    (fun j => (N j).F) m false hstep hDpos
    ht hn hc0 hc_small hmEnd hDEnd

/-- Small `(m,D)` at the end of a right spine gives curvature at every spine node. -/
theorem dl_right_spine_curvature_of_endpoint
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (t c : ℝ) (ht : 0 < t) (hn : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    ∀ j, j ≤ m →
      ((N j).F.m : ℝ) ≤ c * t ∧
      ((N j).F.D : ℝ) ≤ 9 * c * t ∧
      ((N j).F.D : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((N j).F.D : ℝ)) := by
  have hstep :
      ∀ j, j < m →
        (N (j + 1)).F = (N j).F.child true := by
    intro j hj
    rw [dl_right_spine_F_step n N S j hj]
    rfl
  have hDpos : ∀ j, j ≤ m → 0 < (N j).F.D := by
    intro j hj
    exact lt_of_lt_of_le (S.hq j hj) ((N j).F.q_lt_D.le)
  exact dl_chain_small_curvature n t c
    (fun j => (N j).F) m true hstep hDpos
    ht hn hc0 hc_small hmEnd hDEnd

/--
Left-spine H1R entry estimates, with curvature supplied by the endpoint
small-`D` bound. The endpoint orientation identifies `m` with `p`.
-/
theorem dl_left_spine_hKA_of_endpoint
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t)
    (hmo0 : 50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hpconst : ∀ j, j ≤ m → (N j).F.p = (N 0).F.p := by
    intro j
    induction j with
    | zero =>
        intro hj
        rfl
    | succ j ih =>
        intro hj
        have hF := dl_left_spine_F_step n N S j (by omega)
        rw [hF, Farey.leftChild_p]
        exact ih (by omega)
  have hmEq : (N m).F.m = (N m).F.p := by
    unfold Farey.m
    exact min_eq_left hpqEnd
  have hct : c * t ≤ t / 10000 := by
    nlinarith [hc_small, ht]
  have hpt0 : ((N 0).F.p : ℝ) ≤ t / 10000 := by
    calc
      ((N 0).F.p : ℝ) = ((N m).F.p : ℝ) := by
        exact_mod_cast (hpconst m le_rfl).symm
      _ = ((N m).F.m : ℝ) := by
        exact_mod_cast hmEq.symm
      _ ≤ c * t := hmEnd
      _ ≤ t / 10000 := hct
  have hcurv := dl_left_spine_curvature_of_endpoint
    n N S t c ht ht3 hc0 hc_small hmEnd hDEnd
  exact left_hKA_entry n hn_pos N S t ht ht3 hpt0 hmo0
    (fun j hj => (hcurv j hj).2.2)

/--
Right-spine H1R entry estimates, with curvature supplied by the endpoint
small-`D` bound. The endpoint orientation identifies `m` with `q`.
-/
theorem dl_right_spine_hKA_of_endpoint
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t)
    (hmo0 : 50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hqconst : ∀ j, j ≤ m → (N j).F.q = (N 0).F.q := by
    intro j
    induction j with
    | zero =>
        intro hj
        rfl
    | succ j ih =>
        intro hj
        have hF := dl_right_spine_F_step n N S j (by omega)
        rw [hF, Farey.rightChild_q]
        exact ih (by omega)
  have hmEq : (N m).F.m = (N m).F.q := by
    unfold Farey.m
    exact min_eq_right hqpEnd
  have hct : c * t ≤ t / 10000 := by
    nlinarith [hc_small, ht]
  have hqt0 : ((N 0).F.q : ℝ) ≤ t / 10000 := by
    calc
      ((N 0).F.q : ℝ) = ((N m).F.q : ℝ) := by
        exact_mod_cast (hqconst m le_rfl).symm
      _ = ((N m).F.m : ℝ) := by
        exact_mod_cast hmEq.symm
      _ ≤ c * t := hmEnd
      _ ≤ t / 10000 := hct
  have hcurv := dl_right_spine_curvature_of_endpoint
    n N S t c ht ht3 hc0 hc_small hmEnd hDEnd
  exact right_hKA_entry n hn_pos N S t ht ht3 hqt0 hmo0
    (fun j hj => (hcurv j hj).2.2)
    


/--
A left-spine entry two generations below an ancestor has
entry product at least 50. The path is right, then left.
-/
theorem dl_left_two_child_product (F : Farey)
    (hD : 6 ≤ F.D) (hq : 1 ≤ F.q) :
    50 ≤
      (F.rightChild.leftChild.p *
        F.rightChild.leftChild.q) := by
  have hDstep :
      F.rightChild.D = F.D + F.K + 3 * F.q := by
    rw [F.rightChild_D, F.D_eq]
    omega
  have hK := F.K_pos
  have hDnext : 10 ≤ F.rightChild.D := by
    rw [hDstep]
    omega
  have hpEq :
      F.rightChild.leftChild.p = F.D :=
    (Farey.leftChild_p F.rightChild).trans
      (Farey.rightChild_p F)
  have hqEq :
      F.rightChild.leftChild.q = F.rightChild.D :=
    Farey.leftChild_q F.rightChild
  rw [hpEq, hqEq]
  calc
    50 ≤ 6 * 10 := by norm_num
    _ ≤ F.D * 10 :=
      Nat.mul_le_mul_right 10 hD
    _ ≤ F.D * F.rightChild.D :=
      Nat.mul_le_mul_left F.D hDnext

/--
A right-spine entry two generations below an ancestor has
entry product at least 50. The path is left, then right.
-/
theorem dl_right_two_child_product (F : Farey)
    (hD : 6 ≤ F.D) (hp : 1 ≤ F.p) :
    50 ≤
      (F.leftChild.rightChild.p *
        F.leftChild.rightChild.q) := by
  have hDstep :
      F.leftChild.D = F.D + F.K + 3 * F.p := by
    rw [F.leftChild_D, F.D_eq]
    omega
  have hK := F.K_pos
  have hDnext : 10 ≤ F.leftChild.D := by
    rw [hDstep]
    omega
  have hpEq :
      F.leftChild.rightChild.p = F.leftChild.D :=
    Farey.rightChild_p F.leftChild
  have hqEq :
      F.leftChild.rightChild.q = F.D := by
    rw [Farey.rightChild_q, Farey.leftChild_q]
  rw [hpEq, hqEq]
  calc
    50 ≤ 6 * 10 := by norm_num
    _ ≤ F.D * 10 :=
      Nat.mul_le_mul_right 10 hD
    _ ≤ F.D * F.leftChild.D :=
      Nat.mul_le_mul_left F.D hDnext
    _ = F.leftChild.D * F.D :=
      Nat.mul_comm _ _      

/--
Left-spine HKA from endpoint bounds and a non-root entry:
the two-generation entry product supplies `hmo0`.
-/
theorem dl_left_spine_hKA_of_two_generation_entry
    (n : ℕ) (hn_pos : 0 < n) (C : ℕ)
    (w1 w2 : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (hP : step n C P = .branch w1 L P0)
    (hP0 : step n C P0 = .branch w2 (N 0) R0)
    (hD : 6 ≤ P.F.D) (hq : 1 ≤ P.F.q)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c)
    (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hP0F :
      P0.F = P.F.rightChild :=
    (step_branch_F n C P L P0 w1 hP).2
  have hN0F :
      (N 0).F = P0.F.leftChild :=
    (step_branch_F n C P0 (N 0) R0 w2 hP0).1
  have hmoNat :=
    dl_left_two_child_product P.F hD hq
  have hmo0 :
      50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ) := by
    rw [hN0F, hP0F]
    exact_mod_cast hmoNat
  exact dl_left_spine_hKA_of_endpoint
    n hn_pos N S t c ht ht3 hc0 hc_small
    hpqEnd hmEnd hDEnd hmo0

/--
Right-spine HKA from endpoint bounds and a non-root entry:
the two-generation entry product supplies `hmo0`.
-/
theorem dl_right_spine_hKA_of_two_generation_entry
    (n : ℕ) (hn_pos : 0 < n) (C : ℕ) (P L P0 R0 : Node)   
    (w1 w2 : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (hP : step n C P = .branch w1 P0 R)
    (hP0 : step n C P0 = .branch w2 L0 (N 0))
    (hD : 6 ≤ P.F.D) (hp : 1 ≤ P.F.p)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c)
    (hc_small : c ≤ (1 / 10000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hP0F :
      P0.F = P.F.leftChild :=
    (step_branch_F n C P P0 R w1 hP).1
  have hN0F :
      (N 0).F = P0.F.rightChild :=
    (step_branch_F n C P0 L0 (N 0) w2 hP0).2
  have hmoNat :=
    dl_right_two_child_product P.F hD hp
  have hmo0 :
      50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ) := by
    rw [hN0F, hP0F]
    have hmoNat' := hmoNat
    rw [mul_comm] at hmoNat'
    exact_mod_cast hmoNat'
  exact dl_right_spine_hKA_of_endpoint
    n hn_pos N S t c ht ht3 hc0 hc_small
    hqpEnd hmEnd hDEnd hmo0
    

/--
Every node in a root tree with root index s ≥ 1 has
D ≥ 6 and both Farey products positive.
-/
theorem dl_nodeF_root_bounds
    (s : ℕ) (l : List Bool) (hs : 1 ≤ s) :
    6 ≤ (nodeF (s, l)).D ∧
    0 < (nodeF (s, l)).p ∧
    0 < (nodeF (s, l)).q := by
  have hwalk := dl_farey_walk_mono (rootS s) l
  have hDroot : 6 ≤ (rootS s).D := by
    simp [rootS, Farey.D]
    omega
  have hDwalk :
      (rootS s).D ≤ (nodeF (s, l)).D := by
    simpa [nodeF] using hwalk.2
  rcases nodeF_inv (s, l) with
    ⟨ha1, -, ha2, -, hb1, hb2⟩
  have hb1pos : 0 < (nodeF (s, l)).b1 := by
    omega
  have hb2pos : 0 < (nodeF (s, l)).b2 := by
    omega
  have ha1pos : 0 < (nodeF (s, l)).a1 := by
    have hprod : 0 < s * (nodeF (s, l)).b1 :=
      Nat.mul_pos (by omega) hb1pos
    exact lt_of_lt_of_le hprod ha1
  have ha2pos : 0 < (nodeF (s, l)).a2 := by
    have hprod : 0 < s * (nodeF (s, l)).b2 :=
      Nat.mul_pos (by omega) hb2pos
    exact lt_of_lt_of_le hprod ha2
  have hp : 0 < (nodeF (s, l)).p := by
    simpa [Farey.p] using Nat.mul_pos ha1pos hb1pos
  have hq : 0 < (nodeF (s, l)).q := by
    simpa [Farey.q] using Nat.mul_pos ha2pos hb2pos
  exact ⟨hDroot.trans hDwalk, hp, hq⟩


/--
Transfer the root-tree bounds to an actual recursion node,
using its path from the root.
-/
theorem dl_pathNode_root_bounds
    (n C : ℕ) (root : ℕ → Node)
    (hroot : ∀ s, (root s).F = rootS s)
    (s : ℕ) (l : List Bool) (P : Node)
    (hs : 1 ≤ s)
    (hpath : pathNode n C (root s) l = some P) :
    6 ≤ P.F.D ∧
    0 < P.F.p ∧
    0 < P.F.q := by
  have hF : P.F = nodeF (s, l) :=
    pathNode_nodeF n C root hroot (s, l) P hpath
  rw [hF]
  exact dl_nodeF_root_bounds s l hs
  

set_option maxHeartbeats 800000 in
/--
Left-spine HKA with the ancestor bounds obtained from the
actual root-to-ancestor path.
-/
theorem dl_left_spine_hKA_from_root_path
    (n : ℕ) (hn_pos : 0 < n) (C : ℕ)
    (root : ℕ → Node)
    (hroot : ∀ s, (root s).F = rootS s)
    (s : ℕ) (l : List Bool) (hs : 1 ≤ s)
    (P L P0 R0 : Node)
    (hpath : pathNode n C (root s) l = some P)
    (w1 w2 : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (hP : step n C P = .branch w1 L P0)
    (hP0 : step n C P0 = .branch w2 (N 0) R0)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c)
    (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hbounds :
      6 ≤ P.F.D ∧ 0 < P.F.p ∧ 0 < P.F.q :=
    dl_pathNode_root_bounds n C root hroot s l P hs hpath
  have hq : 1 ≤ P.F.q :=
    Nat.succ_le_of_lt hbounds.2.2
  exact dl_left_spine_hKA_of_two_generation_entry
    (n := n) (hn_pos := hn_pos) (C := C)
    (P := P) (L := L) (P0 := P0) (R0 := R0)
    (w1 := w1) (w2 := w2) (N := N) (S := S)
    (hP := hP) (hP0 := hP0)
    (hD := hbounds.1) (hq := hq)
    (t := t) (c := c) (ht := ht) (ht3 := ht3)
    (hc0 := hc0) (hc_small := hc_small)
    (hpqEnd := hpqEnd) (hmEnd := hmEnd) (hDEnd := hDEnd)
    

set_option maxHeartbeats 800000 in
/--
Right-spine HKA with the ancestor bounds obtained from the
actual root-to-ancestor path.
-/
theorem dl_right_spine_hKA_from_root_path
    (n : ℕ) (hn_pos : 0 < n) (C : ℕ)
    (root : ℕ → Node)
    (hroot : ∀ s, (root s).F = rootS s)
    (s : ℕ) (l : List Bool) (hs : 1 ≤ s)
    (P L0 P0 R : Node)
    (hpath : pathNode n C (root s) l = some P)
    (w1 w2 : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (hP : step n C P = .branch w1 P0 R)
    (hP0 : step n C P0 = .branch w2 L0 (N 0))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c)
    (hc_small : c ≤ (1 / 10000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hbounds :
      6 ≤ P.F.D ∧ 0 < P.F.p ∧ 0 < P.F.q :=
    dl_pathNode_root_bounds n C root hroot s l P hs hpath
  have hp : 1 ≤ P.F.p :=
    Nat.succ_le_of_lt hbounds.2.1
  have hP0F :
      P0.F = P.F.leftChild :=
    (step_branch_F n C P P0 R w1 hP).1
  have hN0F :
      (N 0).F = P0.F.rightChild :=
    (step_branch_F n C P0 L0 (N 0) w2 hP0).2
  have hmoNat :=
    dl_right_two_child_product P.F hbounds.1 hp
  have hmoNat' :
      50 ≤ P.F.leftChild.rightChild.q *
        P.F.leftChild.rightChild.p := by
    calc
      50 ≤ P.F.leftChild.rightChild.p *
        P.F.leftChild.rightChild.q := hmoNat
      _ = P.F.leftChild.rightChild.q *
        P.F.leftChild.rightChild.p := Nat.mul_comm _ _
  have hmo0 :
      50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ) := by
    rw [hN0F, hP0F]
    exact_mod_cast hmoNat'
  exact dl_right_spine_hKA_of_endpoint
    n hn_pos N S t c ht ht3 hc0 hc_small
    hqpEnd hmEnd hDEnd hmo0


/--
Left-spine HKA when the spine starts at a root with index s ≥ 7.
The root's initial product supplies the required lower bound 50.
-/
theorem dl_left_root_spine_hKA_of_endpoint
    (n : ℕ) (hn_pos : 0 < n) (s : ℕ)
    (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (hs : 7 ≤ s)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c)
    (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hsR : (7 : ℝ) ≤ s := by
    exact_mod_cast hs
  have hmo0 :
      50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ) := by
    rw [hroot0]
    simp only [rootS, Farey.p, Farey.q]
    push_cast
    nlinarith
  exact dl_left_spine_hKA_of_endpoint
    n hn_pos N S t c ht ht3 hc0 hc_small
    hpqEnd hmEnd hDEnd hmo0

end Sladkey
end DirichletDivisor
