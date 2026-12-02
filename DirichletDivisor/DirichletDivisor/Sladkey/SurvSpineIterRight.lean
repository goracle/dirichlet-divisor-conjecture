import DirichletDivisor.Sladkey.SurvSpineIter

set_option linter.style.whitespace false

/-!
# Sladkey: iterating along a right spine up to the first fallback (mirror of `SurvSpineIter`)

For a right-chain head `H` (`RightHeadG`, a root or a left child) that is a branch, the nodes
`rightIter n C H j` are the right spine from `H`.  `right_spine_fallback` returns the first
fallback leaf `M` (path `replicate k true`, Farey pair `spineW H.F true k`, work `1 + min w h`,
`D ≤ 0.62 t`, both dimensions `> Λ - 21/2` with `Λ = LamOf n q p D`).

Also `spineIdx_spineW_right`: `spineIdx` is constant along a right spine started at a node with
`q < p` (apply it to `H.F.rightChild`).
-/

namespace DirichletDivisor
namespace Sladkey

def rightIter (n C : ℕ) : Node → ℕ → Node
  | N, 0 => N
  | N, j + 1 => rightIter n C (rightOf n C N) j

theorem rightIter_succ (n C : ℕ) : ∀ (j : ℕ) (N : Node),
    rightIter n C N (j + 1) = rightOf n C (rightIter n C N j) := by
  intro j
  induction j with
  | zero => intro N; rfl
  | succ j ih => intro N; exact ih (rightOf n C N)

abbrev BrR (n C : ℕ) (H : Node) (k : ℕ) : Prop :=
  ∀ j, j < k → ∃ (w : ℕ) (L R : Node), step n C (rightIter n C H j) = .branch w L R

theorem rightIter_step (n C : ℕ) (N : Node) (j : ℕ) (w : ℕ) (L R : Node)
    (hs : step n C (rightIter n C N j) = .branch w L R) :
    step n C (rightIter n C N j) = .branch (widOf n C (rightIter n C N j))
      (leftOf n C (rightIter n C N j)) (rightIter n C N (j + 1)) := by
  rw [rightIter_succ]
  exact step_eq_of_branch n C _ L R w hs

theorem pathNode_rightIter (n C : ℕ) : ∀ (k : ℕ) (N : Node),
    BrR n C N k → pathNode n C N (List.replicate k true) = some (rightIter n C N k) := by
  intro k
  induction k with
  | zero => intro N _; simp [pathNode_nil, rightIter]
  | succ k ih =>
    intro N hbr
    obtain ⟨w, L, R, hs⟩ := hbr 0 (by omega)
    have hs' : step n C N = .branch w L R := hs
    have hR : R = rightOf n C N := by simp [rightOf, hs']
    rw [List.replicate_succ, pathNode_cons_branch n C N L R true _ w hs']
    subst hR
    show pathNode n C (rightOf n C N) (List.replicate k true) =
      some (rightIter n C (rightOf n C N) k)
    apply ih (rightOf n C N)
    intro j hj
    exact hbr (j + 1) (by omega)

theorem rightIter_F (n C : ℕ) (N : Node) : ∀ k : ℕ, BrR n C N k →
    (rightIter n C N k).F = spineW N.F true k := by
  intro k
  induction k with
  | zero => intro _; rfl
  | succ k ih =>
    intro hbr
    obtain ⟨w, L, R, hs⟩ := hbr k (by omega)
    have hF := (step_branch_F n C _ L R w hs).2
    have hR : R = rightOf n C (rightIter n C N k) := by simp [rightOf, hs]
    have ihk := ih (fun j hj => hbr j (by omega))
    rw [rightIter_succ, ← hR, hF, ihk, spineW_succ]
    all_goals rfl

theorem spineW_rightChild_shift (F : Farey) (j : ℕ) :
    spineW F true (j + 1) = spineW F.rightChild true j := by
  induction j with
  | zero => rw [spineW_succ]; all_goals rfl
  | succ j ih => rw [spineW_succ F true (j + 1), ih, spineW_succ F.rightChild true j]

theorem spineIdx_rightChild (F : Farey) (h : F.q < F.p) :
    spineIdx F.rightChild = spineIdx F := by
  have h2 : ¬ F.rightChild.p ≤ F.rightChild.q := by
    rw [Farey.rightChild_p, Farey.rightChild_q]
    have := F.q_lt_D
    omega
  have h1 : ¬ F.p ≤ F.q := by omega
  unfold spineIdx
  rw [if_neg h1, if_neg h2]
  all_goals rfl

theorem spineIdx_spineW_right (F : Farey) (h : F.q < F.p) (k : ℕ) :
    spineIdx (spineW F true k) = spineIdx F := by
  induction k with
  | zero => rfl
  | succ k ih =>
    obtain ⟨h1, h2⟩ := spineW_right_pq F k
    have hk : (spineW F true k).q < (spineW F true k).p := by omega
    rw [spineW_succ]
    show spineIdx (spineW F true k).rightChild = _
    rw [spineIdx_rightChild _ hk, ih]

/-! ### The right spine from a head reaches a fallback -/

theorem right_spine_fallback_with_lower_det (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (H : Node) (hhead : RightHeadG n C H) (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hq : 0 < H.F.q) (hqt : (H.F.q : ℝ) ≤ t / 10000)
    (h1000 : 1000 * H.F.q ≤ H.F.D) (h400 : 400 ≤ H.F.D)
    (hD1 : 25 * H.F.rightChild.D ^ 3 < 4 * n)
    (hH : ∃ (w : ℕ) (L R : Node), step n C H = .branch w L R) :
    ∃ (k : ℕ) (M : Node) (r : FallbackReason), 1 ≤ k ∧
      pathNode n C H (List.replicate k true) = some M ∧ M.F = spineW H.F true k ∧
      step n C M = .leaf (.fallback r) (1 + min (postStrip n M).w (postStrip n M).h) ∧
      (M.F.D : ℝ) ≤ 62 / 100 * t ∧
      t / 2 ≤ (M.F.D : ℝ) ∧
      LamOf n (M.F.q : ℝ) (M.F.p : ℝ) (M.F.D : ℝ) - 21 / 2 < ((postStrip n M).w : ℝ) ∧
      LamOf n (M.F.q : ℝ) (M.F.p : ℝ) (M.F.D : ℝ) - 21 / 2 < ((postStrip n M).h : ℝ) := by
  classical
  have hn : 0 < n := by omega
  have hq' : 0 < H.F.rightChild.q := by rw [Farey.rightChild_q]; exact hq
  have h400' : 400 * H.F.rightChild.q ≤ H.F.rightChild.p := by
    rw [Farey.rightChild_q, Farey.rightChild_p]; omega
  obtain ⟨jc, hj1, hj2, hj3⟩ := right_spine_cross H.F.rightChild n hq' h400' hD1
  have hj1' : 25 * (spineW H.F true (jc + 1)).D ^ 3 < 4 * n := by
    rw [spineW_rightChild_shift]; exact hj1
  have hj2' : 4 * n ≤ 25 * (spineW H.F true (jc + 1 + 1)).D ^ 3 := by
    rw [spineW_rightChild_shift]; exact hj2
  have hj3' : 390625 * (spineW H.F true (jc + 1 + 1)).D ^ 3 < 87808 * n := by
    rw [spineW_rightChild_shift]; exact hj3
  have hcurvG : ∀ j, j ≤ jc + 1 → 25 * (spineW H.F true j).D ^ 3 < 4 * n := by
    intro j hj
    have hm := spineW_D_mono H.F true hj
    have h3 := Nat.pow_le_pow_left hm 3
    omega
  have hD62 : ∀ j, j ≤ jc + 1 + 1 → ((spineW H.F true j).D : ℝ) ≤ 62 / 100 * t := by
    intro j hj
    have h1 := D_le_of_cross n _ t ht ht3 hj3'
    have h2 : ((spineW H.F true j).D : ℝ) ≤ ((spineW H.F true (jc + 1 + 1)).D : ℝ) := by
      exact_mod_cast spineW_D_mono H.F true hj
    linarith
  have hqG : ∀ j, (spineW H.F true j).q = H.F.q := fun j => (spineW_right_pq H.F j).1
  have hDG : ∀ j, H.F.D ≤ (spineW H.F true j).D := by
    intro j
    have := spineW_D_ge H.F true j
    omega
  have hstA : ∀ k, BrR n C H k → ∀ j, j < k →
      step n C (rightIter n C H j) = .branch (widOf n C (rightIter n C H j))
        (leftOf n C (rightIter n C H j)) (rightIter n C H (j + 1)) := by
    intro k hbr j hj
    obtain ⟨w, L, R, hs⟩ := hbr j hj
    exact rightIter_step n C H j w L R hs
  have hhA : ∀ k, BrR n C H k → ∀ j, 1 ≤ j → j < k → 11 ≤ (rightIter n C H j).h := by
    intro k hbr j _ hj
    obtain ⟨w, L, R, hs⟩ := hbr j hj
    have h1 := (step_branch_dims n C _ L R w hs).2
    have h2 := postStrip_h_le n (rightIter n C H j)
    omega
  have hFA : ∀ k, BrR n C H k → (rightIter n C H k).F = spineW H.F true k :=
    fun k hbr => rightIter_F n C H k hbr
  have hLam : ∀ k, BrR n C H k → k ≤ jc + 1 + 1 → 0 < (rightIter n C H k).F.q →
      0 < (rightIter n C H k).F.p →
      40 ≤ LamOf n ((rightIter n C H k).F.q : ℝ) ((rightIter n C H k).F.p : ℝ)
        ((rightIter n C H k).F.D : ℝ) := by
    intro k hbr hk hq0 _
    have hF := hFA k hbr
    have hqk : (rightIter n C H k).F.q = H.F.q := by rw [hF]; exact hqG k
    have hDk : H.F.D ≤ (rightIter n C H k).F.D := by rw [hF]; exact hDG k
    have hDe : (rightIter n C H k).F.D =
        (rightIter n C H k).F.q + (rightIter n C H k).F.p + (rightIter n C H k).F.K := by
      have := (rightIter n C H k).F.D_eq
      omega
    have hKe : (rightIter n C H k).F.K ^ 2 =
        4 * (rightIter n C H k).F.q * (rightIter n C H k).F.p + 1 := by
      rw [(rightIter n C H k).F.K_sq]; ring
    have hmo' : 50 ≤ (rightIter n C H k).F.q * (rightIter n C H k).F.p :=
      pq_ge_fifty _ _ _ _ hDe hKe hq0 (by rw [hqk]; omega)
    have hp0 : 0 < (rightIter n C H k).F.p := by
      rcases Nat.eq_zero_or_pos (rightIter n C H k).F.p with h0 | h0
      · rw [h0] at hmo'; simp at hmo'
      · exact h0
    have hDpos : 0 < (rightIter n C H k).F.D :=
      lt_of_lt_of_le hq0 (rightIter n C H k).F.q_lt_D.le
    have hDt : ((rightIter n C H k).F.D : ℝ) ≤ 62 / 100 * t := by
      rw [hF]; exact hD62 k hk
    have hmq' : ((rightIter n C H k).F.q : ℝ) ≤ 1 / 10000 * t := by
      rw [hqk]; linarith
    have hmo : (50 : ℝ) ≤ ((rightIter n C H k).F.q : ℝ) * ((rightIter n C H k).F.p : ℝ) := by
      exact_mod_cast hmo'
    exact lam_ge_forty_cross n _ _ _ t (by exact_mod_cast hq0) (by exact_mod_cast hp0)
      (by exact_mod_cast hDpos) ht ht3 hmo hDt hmq'
  have hcurvA : ∀ k, BrR n C H k → ∀ j, j < k → j ≤ jc + 1 →
      25 * (rightIter n C H j).F.D ^ 3 < 4 * n := by
    intro k hbr j hj hjc
    have hbj : BrR n C H j := fun i hi => hbr i (by omega)
    rw [hFA j hbj]
    exact hcurvG j hjc
  by_contra hnG
  have hall : ∀ m, m ≤ jc + 1 → BrR n C H (m + 1) := by
    intro m
    induction m with
    | zero =>
      intro _ j hj
      have hj0 : j = 0 := by omega
      subst hj0
      exact hH
    | succ m ih =>
      intro hm
      have hbr : BrR n C H (m + 1) := ih (by omega)
      have hcA : ∀ j, j ≤ m → 25 * (rightIter n C H j).F.D ^ 3 < 4 * n :=
        fun j hj => hcurvA (m + 1) hbr j (by omega) (by omega)
      have hmqA : ((rightIter n C H (m + 1)).F.q : ℝ) ≤ t / 10000 := by
        rw [hFA (m + 1) hbr, hqG]; exact hqt
      rcases right_dichotomy_of_chain n C hC hn6 (rightIter n C H)
          (fun j => leftOf n C (rightIter n C H j)) (fun j => widOf n C (rightIter n C H j)) m
          hhead (hstA (m + 1) hbr) (hhA (m + 1) hbr) t ht ht3 hcA hmqA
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
        refine ⟨m + 1, rightIter n C H (m + 1), r, by omega,
          pathNode_rightIter n C (m + 1) H hbr, hFA (m + 1) hbr, hr, ?_, hw1, hw2⟩
        rw [hFA (m + 1) hbr]
        exact hD62 (m + 1) (by omega)
  have hbrF : BrR n C H (jc + 1 + 1) := hall (jc + 1) le_rfl
  have hcA : ∀ j, j ≤ jc + 1 → 25 * (rightIter n C H j).F.D ^ 3 < 4 * n :=
    fun j hj => hcurvA (jc + 1 + 1) hbrF j (by omega) hj
  have hFe := hFA (jc + 1 + 1) hbrF
  have hbig : 4 * n ≤ 25 * (rightIter n C H (jc + 1 + 1)).F.D ^ 3 := by
    rw [hFe]; exact hj2'
  have hcross : 390625 * (rightIter n C H (jc + 1 + 1)).F.D ^ 3 < 87808 * n := by
    rw [hFe]; exact hj3'
  have hDe := hDG (jc + 1 + 1)
  have h1000e : 1000 * (rightIter n C H (jc + 1 + 1)).F.q ≤
      (rightIter n C H (jc + 1 + 1)).F.D := by
    rw [hFe, hqG]; omega
  have h400e : 400 ≤ (rightIter n C H (jc + 1 + 1)).F.D := by
    rw [hFe]; omega
  have hmqe : ((rightIter n C H (jc + 1 + 1)).F.q : ℝ) ≤ t / 10000 := by
    rw [hFe, hqG]; exact hqt
  obtain ⟨r, hr, hw1, hw2⟩ := right_fallback_of_chain n C hC hn6 (rightIter n C H)
    (fun j => leftOf n C (rightIter n C H j)) (fun j => widOf n C (rightIter n C H j)) (jc + 1)
    hhead (hstA (jc + 1 + 1) hbrF) (hhA (jc + 1 + 1) hbrF) t ht ht3 hcA hbig hcross h1000e h400e
    hmqe
  apply hnG
  refine ⟨jc + 1 + 1, rightIter n C H (jc + 1 + 1), r, by omega,
    pathNode_rightIter n C (jc + 1 + 1) H hbrF, hFe, hr, ?_, ?_, hw1, hw2⟩
  · rw [hFe]
    exact hD62 (jc + 1 + 1) le_rfl
  · rw [hFe]
    exact D_ge_of_cross_threshold n _ t ht ht3 hj2'

/-- Compatibility interface retaining the original weaker result. -/
theorem right_spine_fallback (n C : ℕ) (hC : C = 10) (hn6 : 1000000 ≤ n)
    (H : Node) (hhead : RightHeadG n C H) (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hq : 0 < H.F.q) (hqt : (H.F.q : ℝ) ≤ t / 10000)
    (h1000 : 1000 * H.F.q ≤ H.F.D) (h400 : 400 ≤ H.F.D)
    (hD1 : 25 * H.F.rightChild.D ^ 3 < 4 * n)
    (hH : ∃ (w : ℕ) (L R : Node), step n C H = .branch w L R) :
    ∃ (k : ℕ) (M : Node) (r : FallbackReason), 1 ≤ k ∧
      pathNode n C H (List.replicate k true) = some M ∧ M.F = spineW H.F true k ∧
      step n C M = .leaf (.fallback r) (1 + min (postStrip n M).w (postStrip n M).h) ∧
      (M.F.D : ℝ) ≤ 62 / 100 * t ∧
      LamOf n (M.F.q : ℝ) (M.F.p : ℝ) (M.F.D : ℝ) - 21 / 2 < ((postStrip n M).w : ℝ) ∧
      LamOf n (M.F.q : ℝ) (M.F.p : ℝ) (M.F.D : ℝ) - 21 / 2 < ((postStrip n M).h : ℝ) := by
  obtain ⟨k, M, r, hk, hpath, hF, hstep, hDupper, _hDlower, hw, hh⟩ :=
    right_spine_fallback_with_lower_det n C hC hn6 H hhead t ht ht3 hq hqt
      h1000 h400 hD1 hH
  exact ⟨k, M, r, hk, hpath, hF, hstep, hDupper, hw, hh⟩

end Sladkey
end DirichletDivisor
