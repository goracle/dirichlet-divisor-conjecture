import DirichletDivisor.Sladkey.SurvChainWrap
import DirichletDivisor.Sladkey.SurvSpineCross
import DirichletDivisor.Sladkey.SurvFuel
import DirichletDivisor.Sladkey.SurvCrossSize
import DirichletDivisor.Sladkey.Chain

set_option linter.style.whitespace false

/-!
# Sladkey: iterating along a left spine up to the first fallback (steps 2-4 of the `hex` plan)

For a left-chain head `H` (`LeftHeadG`, a root or a right child) that is a branch, the nodes
`leftIter n C H j` are the left spine from `H` (as long as they are branches).  With the crossing
index `jc` of `left_spine_cross`, the chain from `H` hits a fallback leaf at some `k ≤ jc + 2`:

* before the crossing, `left_dichotomy_of_chain` says the next node is a branch or a fallback;
* at the crossing, `left_fallback_of_chain` says it is a fallback.

`left_spine_fallback` returns that node `M` with its path `replicate k false`, its Farey pair
`spineW H.F false k`, the work shape `1 + min w h`, `D ≤ 0.62 t`, and both dimensions `> Λ - 21/2`.

Also: `spineIdx` is constant along a left spine (`spineIdx_spineW_left`).
-/

namespace DirichletDivisor
namespace Sladkey

/-! ### Total versions of the branch components -/

def leftOf (n C : ℕ) (N : Node) : Node :=
  match step n C N with
  | .branch _ L _ => L
  | .leaf _ _ => N

def rightOf (n C : ℕ) (N : Node) : Node :=
  match step n C N with
  | .branch _ _ R => R
  | .leaf _ _ => N

def widOf (n C : ℕ) (N : Node) : ℕ :=
  match step n C N with
  | .branch w _ _ => w
  | .leaf _ _ => 0

theorem step_eq_of_branch (n C : ℕ) (N L R : Node) (w : ℕ) (h : step n C N = .branch w L R) :
    step n C N = .branch (widOf n C N) (leftOf n C N) (rightOf n C N) := by
  simp [widOf, leftOf, rightOf, h]

/-- The `j`-th node of the left spine from `N` (stays at a leaf once a leaf is reached). -/
def leftIter (n C : ℕ) : Node → ℕ → Node
  | N, 0 => N
  | N, j + 1 => leftIter n C (leftOf n C N) j

theorem leftIter_succ (n C : ℕ) : ∀ (j : ℕ) (N : Node),
    leftIter n C N (j + 1) = leftOf n C (leftIter n C N j) := by
  intro j
  induction j with
  | zero => intro N; rfl
  | succ j ih => intro N; exact ih (leftOf n C N)

/-- The first `k` nodes `N, …, leftIter (k-1)` of the left spine from `H` are branches. -/
abbrev BrL (n C : ℕ) (H : Node) (k : ℕ) : Prop :=
  ∀ j, j < k → ∃ (w : ℕ) (L R : Node), step n C (leftIter n C H j) = .branch w L R

theorem leftIter_step (n C : ℕ) (N : Node) (j : ℕ) (w : ℕ) (L R : Node)
    (hs : step n C (leftIter n C N j) = .branch w L R) :
    step n C (leftIter n C N j) = .branch (widOf n C (leftIter n C N j))
      (leftIter n C N (j + 1)) (rightOf n C (leftIter n C N j)) := by
  rw [leftIter_succ]
  exact step_eq_of_branch n C _ L R w hs

theorem pathNode_leftIter (n C : ℕ) : ∀ (k : ℕ) (N : Node),
    BrL n C N k → pathNode n C N (List.replicate k false) = some (leftIter n C N k) := by
  intro k
  induction k with
  | zero => intro N _; simp [pathNode_nil, leftIter]
  | succ k ih =>
    intro N hbr
    obtain ⟨w, L, R, hs⟩ := hbr 0 (by omega)
    have hs' : step n C N = .branch w L R := hs
    have hL : L = leftOf n C N := by simp [leftOf, hs']
    rw [List.replicate_succ, pathNode_cons_branch n C N L R false _ w hs']
    subst hL
    show pathNode n C (leftOf n C N) (List.replicate k false) = some (leftIter n C (leftOf n C N) k)
    apply ih (leftOf n C N)
    intro j hj
    exact hbr (j + 1) (by omega)

theorem leftIter_F (n C : ℕ) (N : Node) : ∀ k : ℕ, BrL n C N k →
    (leftIter n C N k).F = spineW N.F false k := by
  intro k
  induction k with
  | zero => intro _; rfl
  | succ k ih =>
    intro hbr
    obtain ⟨w, L, R, hs⟩ := hbr k (by omega)
    have hF := (step_branch_F n C _ L R w hs).1
    have hL : L = leftOf n C (leftIter n C N k) := by simp [leftOf, hs]
    have ihk := ih (fun j hj => hbr j (by omega))
    rw [leftIter_succ, ← hL, hF, ihk, spineW_succ]
    all_goals rfl

/-! ### Small facts about `spineW` -/

theorem spineW_leftChild_shift (F : Farey) (j : ℕ) :
    spineW F false (j + 1) = spineW F.leftChild false j := by
  induction j with
  | zero => rw [spineW_succ]; all_goals rfl
  | succ j ih => rw [spineW_succ F false (j + 1), ih, spineW_succ F.leftChild false j]

theorem spineW_D_mono (F : Farey) (b : Bool) {j k : ℕ} (h : j ≤ k) :
    (spineW F b j).D ≤ (spineW F b k).D := by
  induction k, h using Nat.le_induction with
  | base => exact le_rfl
  | succ k hk ih => rw [spineW_succ]; exact ih.trans (child_D_gt _ b).le

theorem spineIdx_leftChild (F : Farey) (h : F.p ≤ F.q) :
    spineIdx F.leftChild = spineIdx F := by
  have h2 : F.leftChild.p ≤ F.leftChild.q := by
    rw [Farey.leftChild_p, Farey.leftChild_q]; exact F.p_lt_D.le
  unfold spineIdx
  rw [if_pos h, if_pos h2]
  all_goals rfl

theorem spineIdx_spineW_left (F : Farey) (h : F.p ≤ F.q) (k : ℕ) :
    spineIdx (spineW F false k) = spineIdx F := by
  induction k with
  | zero => rfl
  | succ k ih =>
    obtain ⟨h1, h2⟩ := spineW_left_pq F k
    have hk : (spineW F false k).p ≤ (spineW F false k).q := by omega
    rw [spineW_succ]
    show spineIdx (spineW F false k).leftChild = _
    rw [spineIdx_leftChild _ hk, ih]

/-! ### The left spine from a head reaches a fallback -/

theorem left_spine_fallback_with_lower_det (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (H : Node) (hhead : LeftHeadG n C H) (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hp : 0 < H.F.p) (hpt : (H.F.p : ℝ) ≤ t / 10000)
    (h1000 : 1000 * H.F.p ≤ H.F.D) (h400 : 400 ≤ H.F.D)
    (hD1 : 25 * H.F.leftChild.D ^ 3 < 4 * n)
    (hH : ∃ (w : ℕ) (L R : Node), step n C H = .branch w L R) :
    ∃ (k : ℕ) (M : Node) (r : FallbackReason), 1 ≤ k ∧
      pathNode n C H (List.replicate k false) = some M ∧ M.F = spineW H.F false k ∧
      step n C M = .leaf (.fallback r) (1 + min (postStrip n M).w (postStrip n M).h) ∧
      (M.F.D : ℝ) ≤ 62 / 100 * t ∧
      t / 2 ≤ (M.F.D : ℝ) ∧
      LamOf n (M.F.p : ℝ) (M.F.q : ℝ) (M.F.D : ℝ) - 21 / 2 < ((postStrip n M).w : ℝ) ∧
      LamOf n (M.F.p : ℝ) (M.F.q : ℝ) (M.F.D : ℝ) - 21 / 2 < ((postStrip n M).h : ℝ) := by
  classical
  have hn : 0 < n := by omega
  have hp' : 0 < H.F.leftChild.p := by rw [Farey.leftChild_p]; exact hp
  have h400' : 400 * H.F.leftChild.p ≤ H.F.leftChild.q := by
    rw [Farey.leftChild_p, Farey.leftChild_q]; omega
  obtain ⟨jc, hj1, hj2, hj3⟩ := left_spine_cross H.F.leftChild n hp' h400' hD1
  have hj1' : 25 * (spineW H.F false (jc + 1)).D ^ 3 < 4 * n := by
    rw [spineW_leftChild_shift]; exact hj1
  have hj2' : 4 * n ≤ 25 * (spineW H.F false (jc + 1 + 1)).D ^ 3 := by
    rw [spineW_leftChild_shift]; exact hj2
  have hj3' : 390625 * (spineW H.F false (jc + 1 + 1)).D ^ 3 < 87808 * n := by
    rw [spineW_leftChild_shift]; exact hj3
  have hcurvG : ∀ j, j ≤ jc + 1 → 25 * (spineW H.F false j).D ^ 3 < 4 * n := by
    intro j hj
    have hm := spineW_D_mono H.F false hj
    have h3 := Nat.pow_le_pow_left hm 3
    omega
  have hD62 : ∀ j, j ≤ jc + 1 + 1 → ((spineW H.F false j).D : ℝ) ≤ 62 / 100 * t := by
    intro j hj
    have h1 := D_le_of_cross n _ t ht ht3 hj3'
    have h2 : ((spineW H.F false j).D : ℝ) ≤ ((spineW H.F false (jc + 1 + 1)).D : ℝ) := by
      exact_mod_cast spineW_D_mono H.F false hj
    linarith
  have hpG : ∀ j, (spineW H.F false j).p = H.F.p := fun j => (spineW_left_pq H.F j).1
  have hDG : ∀ j, H.F.D ≤ (spineW H.F false j).D := by
    intro j
    have := spineW_D_ge H.F false j
    omega
  have hstA : ∀ k, BrL n C H k → ∀ j, j < k →
      step n C (leftIter n C H j) = .branch (widOf n C (leftIter n C H j))
        (leftIter n C H (j + 1)) (rightOf n C (leftIter n C H j)) := by
    intro k hbr j hj
    obtain ⟨w, L, R, hs⟩ := hbr j hj
    exact leftIter_step n C H j w L R hs
  have hhA : ∀ k, BrL n C H k → ∀ j, 1 ≤ j → j < k → 11 ≤ (leftIter n C H j).w := by
    intro k hbr j _ hj
    obtain ⟨w, L, R, hs⟩ := hbr j hj
    have h1 := (step_branch_dims n C _ L R w hs).1
    have h2 := postStrip_w_le n (leftIter n C H j)
    omega
  have hFA : ∀ k, BrL n C H k → (leftIter n C H k).F = spineW H.F false k :=
    fun k hbr => leftIter_F n C H k hbr
  have hLam : ∀ k, BrL n C H k → k ≤ jc + 1 + 1 → 0 < (leftIter n C H k).F.p →
      40 ≤ LamOf n ((leftIter n C H k).F.p : ℝ) ((leftIter n C H k).F.q : ℝ)
        ((leftIter n C H k).F.D : ℝ) := by
    intro k hbr hk hp0
    have hF := hFA k hbr
    have hpk : (leftIter n C H k).F.p = H.F.p := by rw [hF]; exact hpG k
    have hDk : H.F.D ≤ (leftIter n C H k).F.D := by rw [hF]; exact hDG k
    have hmo' : 50 ≤ (leftIter n C H k).F.p * (leftIter n C H k).F.q :=
      pq_ge_fifty _ _ _ _ (leftIter n C H k).F.D_eq (leftIter n C H k).F.K_sq hp0
        (by rw [hpk]; omega)
    have hq0 : 0 < (leftIter n C H k).F.q := by
      rcases Nat.eq_zero_or_pos (leftIter n C H k).F.q with h0 | h0
      · rw [h0] at hmo'; simp at hmo'
      · exact h0
    have hDpos : 0 < (leftIter n C H k).F.D :=
      lt_of_lt_of_le hp0 (leftIter n C H k).F.p_lt_D.le
    have hDt : ((leftIter n C H k).F.D : ℝ) ≤ 62 / 100 * t := by
      rw [hF]; exact hD62 k hk
    have hmp' : ((leftIter n C H k).F.p : ℝ) ≤ 1 / 10000 * t := by
      rw [hpk]; linarith
    have hmo : (50 : ℝ) ≤ ((leftIter n C H k).F.p : ℝ) * ((leftIter n C H k).F.q : ℝ) := by
      exact_mod_cast hmo'
    exact lam_ge_forty_cross n _ _ _ t (by exact_mod_cast hp0) (by exact_mod_cast hq0)
      (by exact_mod_cast hDpos) ht ht3 hmo hDt hmp'
  have hcurvA : ∀ k, BrL n C H k → ∀ j, j < k → j ≤ jc + 1 →
      25 * (leftIter n C H j).F.D ^ 3 < 4 * n := by
    intro k hbr j hj hjc
    have hbj : BrL n C H j := fun i hi => hbr i (by omega)
    rw [hFA j hbj]
    exact hcurvG j hjc
  by_contra hnG
  have hall : ∀ m, m ≤ jc + 1 → BrL n C H (m + 1) := by
    intro m
    induction m with
    | zero =>
      intro _ j hj
      have hj0 : j = 0 := by omega
      subst hj0
      exact hH
    | succ m ih =>
      intro hm
      have hbr : BrL n C H (m + 1) := ih (by omega)
      have hcA : ∀ j, j ≤ m → 25 * (leftIter n C H j).F.D ^ 3 < 4 * n :=
        fun j hj => hcurvA (m + 1) hbr j (by omega) (by omega)
      have hmpA : ((leftIter n C H (m + 1)).F.p : ℝ) ≤ t / 10000 := by
        rw [hFA (m + 1) hbr, hpG]; exact hpt
      rcases left_dichotomy_of_chain n C hC hn6 (leftIter n C H)
          (fun j => rightOf n C (leftIter n C H j)) (fun j => widOf n C (leftIter n C H j)) m
          hhead (hstA (m + 1) hbr) (hhA (m + 1) hbr) t ht ht3 hcA hmpA
          (hLam (m + 1) hbr (by omega)) with hb | ⟨r, hr, hw1, hw2⟩
      · obtain ⟨w', L, R, hs⟩ := hb
        intro j hj
        by_cases hjm : j < m + 1
        · exact hbr j hjm
        · have hjm' : j = m + 1 := by omega
          subst hjm'
          exact ⟨w', L, R, hs⟩
      · exfalso
        apply hnG
        refine ⟨m + 1, leftIter n C H (m + 1), r, by omega,
          pathNode_leftIter n C (m + 1) H hbr, hFA (m + 1) hbr, hr, ?_, hw1, hw2⟩
        rw [hFA (m + 1) hbr]
        exact hD62 (m + 1) (by omega)
  have hbrF : BrL n C H (jc + 1 + 1) := hall (jc + 1) le_rfl
  have hcA : ∀ j, j ≤ jc + 1 → 25 * (leftIter n C H j).F.D ^ 3 < 4 * n :=
    fun j hj => hcurvA (jc + 1 + 1) hbrF j (by omega) hj
  have hFe := hFA (jc + 1 + 1) hbrF
  have hbig : 4 * n ≤ 25 * (leftIter n C H (jc + 1 + 1)).F.D ^ 3 := by
    rw [hFe]; exact hj2'
  have hcross : 390625 * (leftIter n C H (jc + 1 + 1)).F.D ^ 3 < 87808 * n := by
    rw [hFe]; exact hj3'
  have hDe := hDG (jc + 1 + 1)
  have h1000e : 1000 * (leftIter n C H (jc + 1 + 1)).F.p ≤ (leftIter n C H (jc + 1 + 1)).F.D := by
    rw [hFe, hpG]; omega
  have h400e : 400 ≤ (leftIter n C H (jc + 1 + 1)).F.D := by
    rw [hFe]; omega
  have hmpe : ((leftIter n C H (jc + 1 + 1)).F.p : ℝ) ≤ t / 10000 := by
    rw [hFe, hpG]; exact hpt
  obtain ⟨r, hr, hw1, hw2⟩ := left_fallback_of_chain n C hC hn6 (leftIter n C H)
    (fun j => rightOf n C (leftIter n C H j)) (fun j => widOf n C (leftIter n C H j)) (jc + 1)
    hhead (hstA (jc + 1 + 1) hbrF) (hhA (jc + 1 + 1) hbrF) t ht ht3 hcA hbig hcross h1000e h400e
    hmpe
  apply hnG
  refine ⟨jc + 1 + 1, leftIter n C H (jc + 1 + 1), r, by omega,
    pathNode_leftIter n C (jc + 1 + 1) H hbrF, hFe, hr, ?_, ?_, hw1, hw2⟩
  · rw [hFe]
    exact hD62 (jc + 1 + 1) le_rfl
  · rw [hFe]
    exact D_ge_of_cross_threshold n _ t ht ht3 hj2'

/--
Compatibility interface for callers that only need the earlier upper
determinant bound and the fallback-size estimates.
-/
theorem left_spine_fallback (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (H : Node) (hhead : LeftHeadG n C H) (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hp : 0 < H.F.p) (hpt : (H.F.p : ℝ) ≤ t / 10000)
    (h1000 : 1000 * H.F.p ≤ H.F.D) (h400 : 400 ≤ H.F.D)
    (hD1 : 25 * H.F.leftChild.D ^ 3 < 4 * n)
    (hH : ∃ (w : ℕ) (L R : Node), step n C H = .branch w L R) :
    ∃ (k : ℕ) (M : Node) (r : FallbackReason), 1 ≤ k ∧
      pathNode n C H (List.replicate k false) = some M ∧ M.F = spineW H.F false k ∧
      step n C M = .leaf (.fallback r) (1 + min (postStrip n M).w (postStrip n M).h) ∧
      (M.F.D : ℝ) ≤ 62 / 100 * t ∧
      LamOf n (M.F.p : ℝ) (M.F.q : ℝ) (M.F.D : ℝ) - 21 / 2 < ((postStrip n M).w : ℝ) ∧
      LamOf n (M.F.p : ℝ) (M.F.q : ℝ) (M.F.D : ℝ) - 21 / 2 < ((postStrip n M).h : ℝ) := by
  obtain ⟨k, M, r, hk, hpath, hF, hstep, hDupper, _hDlower, hw, hh⟩ :=
    left_spine_fallback_with_lower_det n C hC hn6 H hhead t ht ht3 hp hpt
      h1000 h400 hD1 hH
  exact ⟨k, M, r, hk, hpath, hF, hstep, hDupper, hw, hh⟩

end Sladkey
end DirichletDivisor
