import DirichletDivisor.Sladkey.Box
import DirichletDivisor.Sladkey.Theta

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: (SL) from the span-law box invariant

The span law (right_chain_strips Thm 11) says that every node that is non-terminal after its strips
(branch nodes *and* fallback nodes) satisfies `g_w ≤ 0` and `g ≤ 0`:

`BoxAt  n P : q (w + c₁)² ≤ n K²`,     `BoxAt' n P : p (h + c₂)² ≤ n K²`.

Together with the (proved) offset invariant `(c₁+1)² > 4pn`, `(c₂+1)² > 4qn`, this gives
(box decomposition, span_law Prop. 1) `w < m_w + 1` for a left child and `h < m_h + 1` otherwise, which
is exactly the per-leaf hypothesis (SL) `kpost < mstar + 1`.

* `lt_mstar_aux`    : the real inequality;
* `order_walk`      : on the walk of a root, `p ≤ q` after a left step, `q ≤ p` otherwise (so `M = q` resp. `p`);
* `kpost_lt_mstar`  : (SL) at one post-strip node from the two boxes and the offset invariant;
* `TreeSpan`        : the span law at every branch and every fallback leaf of the tree;
* `treeBox_of_treeSpan`, `hSL_one` : `TreeBox` and (SL) from `TreeSpan`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- The mirror box: `g ≤ 0`, i.e. `p (h + c₂)² ≤ n K²`. -/
def BoxAt' (n : ℕ) (N2 : Node) : Prop :=
  (N2.F.p : ℤ) * ((N2.h : ℤ) + (N2.c2 : ℤ)) ^ 2 ≤ (n : ℤ) * (N2.F.K : ℤ) ^ 2

def Box2 (n : ℕ) (N2 : Node) : Prop := BoxAt n N2 ∧ BoxAt' n N2

/-- The real inequality: `x + c ≤ K √(n/P)` and `(c+1)² > 4Qn` give `x < m* + 1`. -/
theorem lt_mstar_aux (n P Q K x c : ℕ) (hP : 0 < P) (hn : 0 < n) (hK : K ^ 2 = 4 * P * Q + 1)
    (hbox : P * (x + c) ^ 2 ≤ n * K ^ 2) (hoff : 4 * Q * n < (c + 1) ^ 2) :
    (x : ℝ) < Real.sqrt ((n : ℝ) / P) / ((K : ℝ) + Real.sqrt ((K : ℝ) ^ 2 - 1)) + 1 := by
  have hPr : (0 : ℝ) < P := by exact_mod_cast hP
  have hnr : (0 : ℝ) < n := by exact_mod_cast hn
  have hKsq : 0 < K ^ 2 := by rw [hK]; exact Nat.succ_pos _
  have hKn : 0 < K := Nat.pos_of_ne_zero (fun h0 => by rw [h0] at hKsq; norm_num at hKsq)
  have hK0 : (0 : ℝ) < K := by exact_mod_cast hKn
  have hK2r : (K : ℝ) ^ 2 = 4 * P * Q + 1 := by exact_mod_cast hK
  have hPQ : (0 : ℝ) ≤ 4 * P * Q := by positivity
  set a := Real.sqrt ((n : ℝ) / P) with ha
  have ha0 : 0 ≤ a := Real.sqrt_nonneg _
  have ha2 : a ^ 2 = (n : ℝ) / P := Real.sq_sqrt (by positivity)
  set r := Real.sqrt ((K : ℝ) ^ 2 - 1) with hr
  have hr0 : 0 ≤ r := Real.sqrt_nonneg _
  have hr2 : r ^ 2 = 4 * P * Q := by
    rw [hr, Real.sq_sqrt (by linarith)]; linarith
  have hb : (P : ℝ) * ((x : ℝ) + c) ^ 2 ≤ n * (K : ℝ) ^ 2 := by exact_mod_cast hbox
  have hof : (4 : ℝ) * Q * n < ((c : ℝ) + 1) ^ 2 := by exact_mod_cast hoff
  have hlim1 : (x : ℝ) + c ≤ K * a := by
    by_contra hcon
    push_neg at hcon
    have h1 := mul_self_lt_mul_self (by positivity : 0 ≤ (K : ℝ) * a) hcon
    have e2 : (P : ℝ) * (((K : ℝ) * a) * ((K : ℝ) * a)) = n * (K : ℝ) ^ 2 := by
      rw [show ((K : ℝ) * a) * ((K : ℝ) * a) = (K : ℝ) ^ 2 * a ^ 2 by ring, ha2]
      field_simp
    nlinarith [mul_lt_mul_of_pos_left h1 hPr]
  have hlim2 : r * a < (c : ℝ) + 1 := by
    by_contra hcon
    push_neg at hcon
    have h1 := mul_self_le_mul_self (by positivity : (0 : ℝ) ≤ (c : ℝ) + 1) hcon
    have e3 : (r * a) * (r * a) = 4 * Q * n := by
      rw [show (r * a) * (r * a) = r ^ 2 * a ^ 2 by ring, hr2, ha2]
      field_simp
    nlinarith [h1, e3, hof]
  have hKr : (0 : ℝ) < (K : ℝ) + r := by linarith
  have hdiff : ((K : ℝ) - r) * ((K : ℝ) + r) = 1 := by linear_combination hK2r - hr2
  have hfrac : a / ((K : ℝ) + r) = a * ((K : ℝ) - r) := by
    rw [div_eq_iff hKr.ne']
    linear_combination (-a) * hdiff
  rw [hfrac]
  nlinarith [hlim1, hlim2]

theorem order_walk (s : ℕ) (l : List Bool) :
    (l.getLast? = some false → ((rootS s).walk l).p ≤ ((rootS s).walk l).q) ∧
    (l.getLast? ≠ some false → ((rootS s).walk l).q ≤ ((rootS s).walk l).p) := by
  rcases List.eq_nil_or_concat l with rfl | ⟨L, b, rfl⟩
  · refine ⟨fun h => by simp at h, fun _ => ?_⟩
    show s * 1 ≤ (s + 1) * 1
    omega
  · have hw : (rootS s).walk (L ++ [b]) = ((rootS s).walk L).child b := by
      rw [Farey.walk_append]; rfl
    simp only [List.concat_eq_append]
    rw [hw]
    cases b with
    | false =>
      refine ⟨fun _ => ?_, fun h => absurd (by simp) h⟩
      show ((rootS s).walk L).leftChild.p ≤ ((rootS s).walk L).leftChild.q
      rw [Farey.leftChild_p, Farey.leftChild_q]
      exact Farey.p_lt_D _ |>.le
    | true =>
      refine ⟨fun h => by simp at h, fun _ => ?_⟩
      show ((rootS s).walk L).rightChild.q ≤ ((rootS s).walk L).rightChild.p
      rw [Farey.rightChild_q, Farey.rightChild_p]
      exact Farey.q_lt_D _ |>.le

/-- **(SL) at one node**: from the two boxes and the offset invariant. -/
theorem kpost_lt_mstar (n : ℕ) (s : ℕ) (l : List Bool) (P : Node) (hn : 0 < n)
    (hF : P.F = (rootS s).walk l) (hp : 0 < P.F.p) (hbox : Box2 n P) (hoff : OffInv n P) :
    (kpost l P : ℝ) < mstar n P.F + 1 := by
  obtain ⟨hord1, hord2⟩ := order_walk s l
  rw [← hF] at hord1 hord2
  unfold kpost mstar
  by_cases hl : l.getLast? = some false
  · have hle := hord1 hl
    have hM : P.F.M = P.F.q := max_eq_right hle
    rw [if_pos hl, hM]
    have hq : 0 < P.F.q := lt_of_lt_of_le hp hle
    refine lt_mstar_aux n P.F.q P.F.p P.F.K P.w P.c1 hq hn (by rw [P.F.K_sq]; ring) ?_ hoff.1
    have := hbox.1
    unfold BoxAt at this
    exact_mod_cast this
  · have hle := hord2 hl
    have hM : P.F.M = P.F.p := max_eq_left hle
    rw [if_neg hl, hM]
    refine lt_mstar_aux n P.F.p P.F.q P.F.K P.h P.c2 hp hn P.F.K_sq ?_ hoff.2
    have := hbox.2
    unfold BoxAt' at this
    exact_mod_cast this

/-- The span law at the post-strip node of every branch and every fallback leaf. -/
def TreeSpan (n C : ℕ) : ℕ → Node → Prop
  | 0, _ => True
  | fuel + 1, N =>
    match step n C N with
    | .leaf (.fallback _) _ => Box2 n (postStrip n N)
    | .leaf _ _ => True
    | .branch _ L R => Box2 n (postStrip n N) ∧ TreeSpan n C fuel L ∧ TreeSpan n C fuel R

theorem treeBox_of_treeSpan (n C : ℕ) : ∀ (fuel : ℕ) (N : Node),
    TreeSpan n C fuel N → TreeBox n C fuel N := by
  intro fuel
  induction fuel with
  | zero => intro N _; trivial
  | succ f ih =>
    intro N hB
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · simp only [TreeBox, hs]
    · simp only [TreeSpan, hs] at hB
      simp only [TreeBox, hs]
      exact ⟨hB.1.1, ih L hB.2.1, ih R hB.2.2⟩

theorem span_fallback (n C : ℕ) : ∀ (fuel : ℕ) (N : Node), TreeSpan n C fuel N →
    ∀ l ∈ fbP n C fuel N, ∀ M, pathNode n C N l = some M → Box2 n (postStrip n M) := by
  intro fuel
  induction fuel with
  | zero => intro N _ l hl; simp [fbP] at hl
  | succ f ih =>
    intro N hT l hl M hM
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · rcases k with _ | _ | r
      · simp [fbP, hs] at hl
      · simp [fbP, hs] at hl
      · simp only [fbP, hs, List.mem_singleton] at hl
        subst hl
        rw [pathNode_nil] at hM
        cases hM
        simpa only [TreeSpan, hs] using hT
    · simp only [TreeSpan, hs] at hT
      simp only [fbP, hs, List.mem_append, List.mem_map] at hl
      rcases hl with ⟨l', hl', rfl⟩ | ⟨l', hl', rfl⟩
      · rw [pathNode_cons_branch n C N L R false l' w hs] at hM
        exact ih L hT.2.1 l' hl' M hM
      · rw [pathNode_cons_branch n C N L R true l' w hs] at hM
        exact ih R hT.2.2 l' hl' M hM

theorem pathNode_inv (n C : ℕ) : ∀ (l : List Bool) (N M : Node),
    OffInv n N → PosNode N → pathNode n C N l = some M → OffInv n M ∧ PosNode M := by
  intro l
  induction l with
  | nil =>
    intro N M hI hP h
    rw [pathNode_nil] at h
    cases h
    exact ⟨hI, hP⟩
  | cons x l ih =>
    intro N M hI hP h
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · rw [pathNode_cons_leaf n C N x l k w hs] at h
      cases h
    · rw [pathNode_cons_branch n C N L R x l w hs] at h
      have hp : 0 < N.F.p := Nat.mul_pos (farey_a1_pos N.F) hP.2.2.1
      obtain ⟨hIL, hIR⟩ := step_branch_inv n C N L R w hs hI hp
      obtain ⟨hPL, hPR⟩ := posNode_children n C N L R w hs hP
      cases x
      · exact ih L M hIL hPL h
      · exact ih R M hIR hPR h

/-- **(SL) from the span law**, for the tree of one root. -/
theorem hSL_one (n C F : ℕ) (hn : 0 < n) (s : ℕ) (R0 : Node) (hF0 : R0.F = rootS s)
    (hI : OffInv n R0) (hP : PosNode R0) (hT : TreeSpan n C F R0) :
    ∀ l ∈ fbP n C F R0, ∀ M, pathNode n C R0 l = some M →
      (kpost l (postStrip n M) : ℝ) < mstar n (nodeF (s, l)) + 1 := by
  intro l hl M hM
  obtain ⟨hIM, hPM⟩ := pathNode_inv n C l R0 M hI hP hM
  have hFM : M.F = (rootS s).walk l := by
    rw [pathNode_F n C l R0 M hM, hF0]
  have hbox := span_fallback n C F R0 hT l hl M hM
  have hPF : (postStrip n M).F = (rootS s).walk l := by rw [postStrip_F, hFM]
  have hp : 0 < (postStrip n M).F.p := by
    rw [postStrip_F]
    exact Nat.mul_pos (farey_a1_pos M.F) hPM.2.2.1
  have key := kpost_lt_mstar n s l (postStrip n M) hn hPF hp hbox (postStrip_inv n M hIM)
  rw [hPF] at key
  exact key

end Sladkey
end DirichletDivisor
