
import DirichletDivisor.Sladkey.WeightedTopRunBridge
import DirichletDivisor.Sladkey.WeightedHeadCurvature
import DirichletDivisor.Sladkey.TreeSpan3RootWide
import DirichletDivisor.Sladkey.SurvHexLoopRootSize
import DirichletDivisor.Sladkey.SurvHexLoopTail
import DirichletDivisor.Sladkey.SurvSpineHKA

set_option linter.style.whitespace false
set_option maxHeartbeats 800000

namespace DirichletDivisor
namespace Sladkey

/--
A left-spine head with the extra ancestor box needed to certify its own
post-strip height box. At a root there is no ancestor; at a non-root head
(the right child of a branch), the parent's width box supplies the child's
height box through `boxAt'_right_child`.
-/
def LeftHeadWideBoxG (n C : ℕ) (N0 : Node) : Prop :=
  RootDataWide n N0 ∨
    ∃ (P L0 : Node) (w0 : ℕ),
      step n C P = .branch w0 L0 N0 ∧ OffInv n P ∧
        0 < P.F.p ∧ 0 < P.F.q ∧ 6 ≤ P.F.D ∧
        BoxAt n (postStrip n P)

/-- Forget the stored ancestor box and recover the ordinary wide head. -/
theorem leftHeadWideBoxG_to (n C : ℕ) (N0 : Node)
    (h : LeftHeadWideBoxG n C N0) : LeftHeadWideG n C N0 := by
  rcases h with hroot | ⟨P, L0, w0, hP, hI, hp, hq, hD, hBox⟩
  · exact Or.inl hroot
  · exact Or.inr ⟨P, L0, w0, hP, hI, hp, hq, hD⟩

/-- Left wide contexts whose non-root head remembers its parent's width box. -/
def LCtxWideBoxG (n C m : ℕ) (N : Node) : Prop :=
  ∃ (A Rr : ℕ → Node) (w : ℕ → ℕ) (j0 : ℕ),
    m ≤ j0 ∧ A j0 = N ∧ LeftHeadWideBoxG n C (A 0) ∧
      (∀ j, j < j0 → step n C (A j) = .branch (w j) (A (j + 1)) (Rr j)) ∧
      (∀ j, 1 ≤ j → j < j0 → 11 ≤ (A j).w)

theorem lctxWideBoxG_to (n C m : ℕ) (N : Node)
    (h : LCtxWideBoxG n C m N) : LCtxWideG n C m N := by
  rcases h with ⟨A, Rr, w, j0, hm, hA, hhead, hst, hwide⟩
  exact ⟨A, Rr, w, j0, hm, hA, leftHeadWideBoxG_to n C (A 0) hhead, hst, hwide⟩

theorem lctxWideBoxG_head (n C : ℕ) (N0 : Node)
    (h : LeftHeadWideBoxG n C N0) : LCtxWideBoxG n C 0 N0 :=
  ⟨fun _ => N0, fun _ => N0, fun _ => 0, 0, le_rfl, rfl, h,
    fun j hj => absurd hj (Nat.not_lt_zero _),
    fun j h1 hj => absurd hj (by omega)⟩

theorem lctxWideBoxG_mono (n C : ℕ) (N : Node) :
    LCtxWideBoxG n C 1 N → LCtxWideBoxG n C 0 N := by
  rintro ⟨A, Rr, w, j0, h1, h2, h3, h4, h5⟩
  exact ⟨A, Rr, w, j0, Nat.zero_le _, h2, h3, h4, h5⟩

/-- Descending to a left child preserves the stored ancestor box. -/
theorem lctxWideBoxG_extend (n C : ℕ) (N L Rn : Node) (w : ℕ)
    (hs : step n C N = .branch w L Rn) (hw : 11 ≤ N.w) :
    LCtxWideBoxG n C 0 N → LCtxWideBoxG n C 1 L := by
  rintro ⟨A, Rr, w', j0, -, hA, hhead, hst, hwide⟩
  refine ⟨extLe A j0 L, extLt Rr j0 Rn, extLt w' j0 w,
    j0 + 1, by omega, ?_, ?_, ?_, ?_⟩
  · exact extLe_gt A j0 L (Nat.lt_succ_self j0)
  · rw [extLe_le A j0 L (Nat.zero_le _)]; exact hhead
  · intro j hj
    by_cases hjl : j < j0
    · rw [extLe_le A j0 L hjl.le, extLe_le A j0 L (by omega : j + 1 ≤ j0),
        extLt_lt w' j0 w hjl, extLt_lt Rr j0 Rn hjl]
      exact hst j hjl
    · have hj0 : j = j0 := by omega
      rw [extLe_le A j0 L (by omega : j ≤ j0),
        extLe_gt A j0 L (by omega : j0 < j + 1),
        extLt_ge w' j0 w (by omega : j0 ≤ j),
        extLt_ge Rr j0 Rn (by omega : j0 ≤ j), hj0, hA]
      exact hs
  · intro j hj1 hj
    by_cases hjl : j < j0
    · rw [extLe_le A j0 L hjl.le]
      exact hwide j hj1 hjl
    · have hj0 : j = j0 := by omega
      rw [extLe_le A j0 L (by omega : j ≤ j0), hj0, hA]
      exact hw


/--
The two source-spine paths carried by the parent-aware contexts, with their
common endpoint made explicit.  This is the combinatorial part of the
wide-context node-data provider; the quantitative entry, box, and HKA fields
are added separately when constructing `WeightedRunSpineData`.
-/
structure WeightedRunSpinePaths (n C : ℕ) (N : Node) where
  leftNodes : ℕ → Node
  rightNodes : ℕ → Node
  leftLength : ℕ
  rightLength : ℕ
  leftIndex : ℕ
  rightIndex : ℕ
  leftHead : LeftHeadWideBoxG n C (leftNodes 0)
  rightHead : RightHeadWideG n C (rightNodes 0)
  leftSpine : IsLeftSpine n leftNodes leftLength
  rightSpine : IsRightSpine n rightNodes rightLength
  leftNode_eq : leftNodes leftIndex = N
  rightNode_eq : rightNodes rightIndex = N
  leftIndex_le : leftIndex ≤ leftLength
  rightIndex_le : rightIndex ≤ rightLength
  leftIndex_eq_length : leftIndex = leftLength
  rightIndex_eq_length : rightIndex = rightLength
  leftSiblings : ℕ → Node
  leftWeights : ℕ → ℕ
  rightSiblings : ℕ → Node
  rightWeights : ℕ → ℕ
  leftStep : ∀ i, i < leftLength →
    step n C (leftNodes i) =
      .branch (leftWeights i) (leftNodes (i + 1)) (leftSiblings i)
  rightStep : ∀ i, i < rightLength →
    step n C (rightNodes i) =
      .branch (rightWeights i) (rightSiblings i) (rightNodes (i + 1))
  leftWide : ∀ i, 1 ≤ i → i < leftLength → 11 ≤ (leftNodes i).w
  rightWide : ∀ i, 1 ≤ i → i < rightLength → 11 ≤ (rightNodes i).h


/--
Outcome-sensitive analytic data for a branch node.  The left-spine HKA
bounds are required only when the column strip fires; the right-spine
bounds are required only when the row strip fires.  The head offsets and
epsilon bounds are retained because the one-sided strip-survival lemmas
consume them even when the other spine needs no HKA estimate.
-/
structure WeightedRunSelectedSpineData (n C : ℕ) (N : Node)
    (P : WeightedRunSpinePaths n C N) : Prop where
  leftEps : eps1 n (P.leftNodes 0) ≤ 13 / 2
  leftOffset : -3 < gOf n (P.leftNodes 0)
  rightEps : eps2 n (P.rightNodes 0) ≤ 13 / 2
  rightOffset : -3 < gwOf n (P.rightNodes 0)
  leftHKA :
    FireCol n N →
      ((∀ j, j ≤ P.leftLength →
        ((j < P.leftLength ∧ FireCol n (P.leftNodes (j + 1))) ∨
          FireCol n (P.leftNodes j)) →
        ((P.leftNodes j).F.K : ℝ) ≤
          (2 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n))) ∧
      (∀ j, j ≤ P.leftLength →
        ((j < P.leftLength ∧ FireCol n (P.leftNodes (j + 1))) ∨
          FireCol n (P.leftNodes j)) →
        3 + (j : ℝ) < (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n)) /
            ((P.leftNodes j).F.p : ℝ)))) ∨
      (P.leftLength = 0 ∧
        (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h)
  rightHKA :
    FireRow n N →
      ((∀ j, j ≤ P.rightLength →
        ((j < P.rightLength ∧ FireRow n (P.rightNodes (j + 1))) ∨
          FireRow n (P.rightNodes j)) →
        ((P.rightNodes j).F.K : ℝ) ≤
          (2 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n))) ∧
      (∀ j, j ≤ P.rightLength →
        ((j < P.rightLength ∧ FireRow n (P.rightNodes (j + 1))) ∨
          FireRow n (P.rightNodes j)) →
        3 + (j : ℝ) < (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n)) /
            ((P.rightNodes j).F.q : ℝ)))) ∨
      (P.rightLength = 0 ∧
        (n : ℤ) < (postStrip n N).H (postStrip n N).w 1)

/--
Extract the two source spines ending at `N` from its left- and right-chain
contexts. The left head retains its parent's post-strip width box as well as
the `WideG` determinant/positivity data; the right head retains the ordinary
`WideG` data.
-/
noncomputable def weightedRunSpinePaths_of_ctxWideG
    (n C : ℕ) (N : Node)
    (hL : LCtxWideBoxG n C 0 N) (hR : RCtxWideG n C 0 N) :
    WeightedRunSpinePaths n C N := by
  classical
  let A : ℕ → Node := Classical.choose hL
  have hL1 : ∃ (Rr : ℕ → Node) (w : ℕ → ℕ) (j : ℕ),
      0 ≤ j ∧ A j = N ∧ LeftHeadWideBoxG n C (A 0) ∧
        (∀ i, i < j → step n C (A i) = .branch (w i) (A (i + 1)) (Rr i)) ∧
        (∀ i, 1 ≤ i → i < j → 11 ≤ (A i).w) := Classical.choose_spec hL
  let Rr : ℕ → Node := Classical.choose hL1
  have hL2 : ∃ (w : ℕ → ℕ) (j : ℕ),
      0 ≤ j ∧ A j = N ∧ LeftHeadWideBoxG n C (A 0) ∧
        (∀ i, i < j → step n C (A i) = .branch (w i) (A (i + 1)) (Rr i)) ∧
        (∀ i, 1 ≤ i → i < j → 11 ≤ (A i).w) := Classical.choose_spec hL1
  let wL : ℕ → ℕ := Classical.choose hL2
  have hL3 : ∃ j : ℕ,
      0 ≤ j ∧ A j = N ∧ LeftHeadWideBoxG n C (A 0) ∧
        (∀ i, i < j → step n C (A i) = .branch (wL i) (A (i + 1)) (Rr i)) ∧
        (∀ i, 1 ≤ i → i < j → 11 ≤ (A i).w) := Classical.choose_spec hL2
  let mL : ℕ := Classical.choose hL3
  have hL4 := Classical.choose_spec hL3
  rcases hL4 with ⟨hmL, hAN, hHeadL, hStepL, hWideL⟩
  have hStartL := leftHeadWideG_spine_start n C (A 0)
    (leftHeadWideBoxG_to n C (A 0) hHeadL)
  have hSL : IsLeftSpine n A mL :=
    isLeftSpine_of_chain n C mL A Rr wL hStartL.1 hStartL.2.1
      hStartL.2.2 hStepL

  let B : ℕ → Node := Classical.choose hR
  have hR1 : ∃ (Ls : ℕ → Node) (w : ℕ → ℕ) (j : ℕ),
      0 ≤ j ∧ B j = N ∧ RightHeadWideG n C (B 0) ∧
        (∀ i, i < j → step n C (B i) = .branch (w i) (Ls i) (B (i + 1))) ∧
        (∀ i, 1 ≤ i → i < j → 11 ≤ (B i).h) := Classical.choose_spec hR
  let Ls : ℕ → Node := Classical.choose hR1
  have hR2 : ∃ (w : ℕ → ℕ) (j : ℕ),
      0 ≤ j ∧ B j = N ∧ RightHeadWideG n C (B 0) ∧
        (∀ i, i < j → step n C (B i) = .branch (w i) (Ls i) (B (i + 1))) ∧
        (∀ i, 1 ≤ i → i < j → 11 ≤ (B i).h) := Classical.choose_spec hR1
  let wR : ℕ → ℕ := Classical.choose hR2
  have hR3 : ∃ j : ℕ,
      0 ≤ j ∧ B j = N ∧ RightHeadWideG n C (B 0) ∧
        (∀ i, i < j → step n C (B i) = .branch (wR i) (Ls i) (B (i + 1))) ∧
        (∀ i, 1 ≤ i → i < j → 11 ≤ (B i).h) := Classical.choose_spec hR2
  let mR : ℕ := Classical.choose hR3
  have hR4 := Classical.choose_spec hR3
  rcases hR4 with ⟨hmR, hBN, hHeadR, hStepR, hWideR⟩
  have hStartR := rightHeadWideG_spine_start n C (B 0) hHeadR
  have hSR : IsRightSpine n B mR :=
    isRightSpine_of_chain n C mR B Ls wR hStartR.1 hStartR.2.1
      hStartR.2.2.1 hStartR.2.2.2 hStepR

  exact
    { leftNodes := A
      rightNodes := B
      leftLength := mL
      rightLength := mR
      leftIndex := mL
      rightIndex := mR
      leftHead := hHeadL
      rightHead := hHeadR
      leftSpine := hSL
      rightSpine := hSR
      leftNode_eq := hAN
      rightNode_eq := hBN
      leftIndex_le := le_rfl
      rightIndex_le := le_rfl
      leftIndex_eq_length := rfl
      rightIndex_eq_length := rfl
      leftSiblings := Rr
      leftWeights := wL
      rightSiblings := Ls
      rightWeights := wR
      leftStep := hStepL
      rightStep := hStepR
      leftWide := hWideL
      rightWide := hWideR }


/--
The two spine depth estimates bound both Farey coordinates by a small
multiple of the cubic scale. A strong K estimate on either side then
forces the node denominator into the standard 5/12 curvature range.

This is the curvature-closure step needed when a completed node-data package
is used as the parent of a restarted child context.
-/
theorem weightedRunNodeCurvature_of_strongLeftK_and_dualDepth
    (n C : ℕ) (N : Node) (d : WeightedRunNodeData n C N)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hK : (N.F.K : ℝ) ≤
      (39 / 250 : ℝ) * Real.sqrt (Real.sqrt ((N.F.p : ℝ) * n))) :
    (N.F.D : ℝ) ≤
      (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (N.F.D : ℝ)) := by
  have hn : 0 < (n : ℝ) := by rw [ht3]; positivity
  have hpNat : 0 < N.F.p := by
    rw [← d.spines.leftNode_eq]
    exact d.spines.leftSpine.hp d.spines.leftIndex d.spines.leftIndex_le
  have hqNat : 0 < N.F.q := by
    rw [← d.spines.rightNode_eq]
    exact d.spines.rightSpine.hq d.spines.rightIndex d.spines.rightIndex_le
  have hp : (0 : ℝ) < (N.F.p : ℝ) := by exact_mod_cast hpNat
  have hq : (0 : ℝ) < (N.F.q : ℝ) := by exact_mod_cast hqNat

  have hPdepthAll :=
    d.spines.leftDepth d.spines.leftIndex d.spines.leftIndex_le
  rw [d.spines.leftNode_eq] at hPdepthAll
  have hPdepth : (3 : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt ((N.F.p : ℝ) * n)) /
          (N.F.p : ℝ)) := by
    have hi : (0 : ℝ) ≤ (d.spines.leftIndex : ℝ) := Nat.cast_nonneg _
    nlinarith
  have hQdepthAll :=
    d.spines.rightDepth d.spines.rightIndex d.spines.rightIndex_le
  rw [d.spines.rightNode_eq] at hQdepthAll
  have hQdepth : (3 : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt ((N.F.q : ℝ) * n)) /
          (N.F.q : ℝ)) := by
    have hi : (0 : ℝ) ≤ (d.spines.rightIndex : ℝ) := Nat.cast_nonneg _
    nlinarith

  have coordinateBound (x : ℝ) (hx : 0 < x)
      (hdepth : (3 : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (x * (n : ℝ))) / x)) :
      x ≤ t / 5 := by
    have hdepth' : (3 : ℝ) <
        ((4 / 5 : ℝ) * Real.sqrt (Real.sqrt (x * (n : ℝ)))) / x := by
      convert hdepth using 1 <;> ring
    have hmul : 3 * x <
        (4 / 5 : ℝ) * Real.sqrt (Real.sqrt (x * (n : ℝ))) :=
      (lt_div_iff₀ hx).mp hdepth'
    have hroot1 : (Real.sqrt (x * (n : ℝ))) ^ 2 = x * (n : ℝ) :=
      Real.sq_sqrt (mul_nonneg hx.le hn.le)
    have hroot2 :
        (Real.sqrt (Real.sqrt (x * (n : ℝ)))) ^ 2 =
          Real.sqrt (x * (n : ℝ)) :=
      Real.sq_sqrt (Real.sqrt_nonneg _)
    have hroot4 :
        (Real.sqrt (Real.sqrt (x * (n : ℝ)))) ^ 4 =
          x * (n : ℝ) := by
      calc
        (Real.sqrt (Real.sqrt (x * (n : ℝ)))) ^ 4 =
            ((Real.sqrt (Real.sqrt (x * (n : ℝ))) ^ 2) ^ 2) := by ring
        _ = (Real.sqrt (x * (n : ℝ))) ^ 2 := by rw [hroot2]
        _ = x * (n : ℝ) := hroot1
    have hpow2 : (3 * x) ^ 2 <
        ((4 / 5 : ℝ) * Real.sqrt (Real.sqrt (x * (n : ℝ)))) ^ 2 := by
      simpa [pow_two] using
        (mul_self_lt_mul_self
          (show (0 : ℝ) ≤ 3 * x by positivity) hmul)
    have hpow4 : (3 * x) ^ 4 <
        ((4 / 5 : ℝ) * Real.sqrt (Real.sqrt (x * (n : ℝ)))) ^ 4 := by
      have hsq : ((3 * x) ^ 2) ^ 2 <
          (((4 / 5 : ℝ) * Real.sqrt (Real.sqrt (x * (n : ℝ)))) ^ 2) ^ 2 := by
        simpa [pow_two] using
          (mul_self_lt_mul_self
            (show (0 : ℝ) ≤ (3 * x) ^ 2 by positivity) hpow2)
      calc
        (3 * x) ^ 4 = ((3 * x) ^ 2) ^ 2 := by ring
        _ < (((4 / 5 : ℝ) *
              Real.sqrt (Real.sqrt (x * (n : ℝ)))) ^ 2) ^ 2 := hsq
        _ = ((4 / 5 : ℝ) *
              Real.sqrt (Real.sqrt (x * (n : ℝ)))) ^ 4 := by ring
    have hraw : 81 * x ^ 4 <
        (256 / 625 : ℝ) * (x * (n : ℝ)) := by
      calc
        81 * x ^ 4 = (3 * x) ^ 4 := by ring
        _ < ((4 / 5 : ℝ) *
              Real.sqrt (Real.sqrt (x * (n : ℝ)))) ^ 4 := hpow4
        _ = (256 / 625 : ℝ) * (x * (n : ℝ)) := by
          rw [mul_pow, hroot4]
          norm_num
    have hcube : x ^ 3 < (n : ℝ) / 125 := by
      by_contra hnot
      have hge : (n : ℝ) / 125 ≤ x ^ 3 := by
        push Not at hnot
        exact hnot
      have hmulge := mul_le_mul_of_nonneg_left hge hx.le
      nlinarith [hraw, mul_pos hx hn]
    have hcube' : x ^ 3 < (t / 5) ^ 3 := by
      rw [ht3] at hcube
      have heq : (t / 5 : ℝ) ^ 3 = t ^ 3 / 125 := by ring
      rw [heq]
      exact hcube
    by_contra hnot
    have hlt : t / 5 < x := lt_of_not_ge hnot
    have hsq : (t / 5 : ℝ) ^ 2 < x ^ 2 := by
      simpa [pow_two] using
        (mul_self_lt_mul_self
          (by positivity : (0 : ℝ) ≤ t / 5) hlt)
    have hpow' : (t / 5 : ℝ) ^ 3 < x ^ 3 := by
      calc
        (t / 5 : ℝ) ^ 3 = (t / 5) ^ 2 * (t / 5) := by ring
        _ ≤ (t / 5) ^ 2 * x :=
          mul_le_mul_of_nonneg_left hlt.le (sq_nonneg (t / 5))
        _ < x ^ 2 * x := mul_lt_mul_of_pos_right hsq hx
        _ = x ^ 3 := by ring
    linarith

  have hpSmall := coordinateBound (N.F.p : ℝ) hp hPdepth
  have hqSmall := coordinateBound (N.F.q : ℝ) hq hQdepth
  have hprodBound :
      (N.F.p : ℝ) * (n : ℝ) ≤ ((7 / 10 : ℝ) * t) ^ 4 := by
    calc
      (N.F.p : ℝ) * (n : ℝ) ≤
          (t / 5) * (n : ℝ) :=
        mul_le_mul_of_nonneg_right hpSmall hn.le
      _ = (1 / 5 : ℝ) * t ^ 4 := by rw [ht3]; ring
      _ ≤ (7 / 10 : ℝ) ^ 4 * t ^ 4 := by
        exact mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
      _ = ((7 / 10 : ℝ) * t) ^ 4 := by ring
  let a : ℝ := (7 / 10 : ℝ) * t
  have hsqrt1 :
      Real.sqrt ((N.F.p : ℝ) * n) ≤ a ^ 2 := by
    calc
      Real.sqrt ((N.F.p : ℝ) * n) ≤ Real.sqrt (a ^ 4) :=
        Real.sqrt_le_sqrt hprodBound
      _ = a ^ 2 := by
        rw [show a ^ 4 = (a ^ 2) ^ 2 by ring]
        exact Real.sqrt_sq (sq_nonneg a)
  have hrootBound :
      Real.sqrt (Real.sqrt ((N.F.p : ℝ) * n)) ≤ a := by
    calc
      Real.sqrt (Real.sqrt ((N.F.p : ℝ) * n)) ≤ Real.sqrt (a ^ 2) :=
        Real.sqrt_le_sqrt hsqrt1
      _ = a := Real.sqrt_sq (by dsimp [a]; positivity)
  have hKsmall : (N.F.K : ℝ) ≤ (11 / 100 : ℝ) * t := by
    calc
      (N.F.K : ℝ) ≤ (39 / 250 : ℝ) *
          Real.sqrt (Real.sqrt ((N.F.p : ℝ) * n)) := hK
      _ ≤ (39 / 250 : ℝ) * a :=
        mul_le_mul_of_nonneg_left hrootBound (by norm_num)
      _ ≤ (11 / 100 : ℝ) * t := by
        dsimp [a]
        nlinarith
  have hDeq : N.F.D = N.F.p + N.F.q + N.F.K := N.F.D_eq
  have hDsmall : (N.F.D : ℝ) ≤ (51 / 100 : ℝ) * t := by
    rw [hDeq]
    push_cast
    nlinarith
  have hDposNat : 0 < N.F.D :=
    lt_of_lt_of_le hpNat N.F.p_lt_D.le
  have hDpos : (0 : ℝ) < (N.F.D : ℝ) := by exact_mod_cast hDposNat
  have hDcube : (N.F.D : ℝ) ^ 3 ≤
      (25 / 144 : ℝ) * (n : ℝ) := by
    calc
      (N.F.D : ℝ) ^ 3 ≤ ((51 / 100 : ℝ) * t) ^ 3 :=
        pow_le_pow_left₀ (Nat.cast_nonneg _) hDsmall 3
      _ = (51 / 100 : ℝ) ^ 3 * t ^ 3 := by ring
      _ ≤ (25 / 144 : ℝ) * t ^ 3 := by
        exact mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
      _ = (25 / 144 : ℝ) * (n : ℝ) := by rw [ht3]
  have hDcube' : (N.F.D : ℝ) ^ 3 ≤
      ((5 / 12 : ℝ) ^ 2) * (n : ℝ) := by
    calc
      (N.F.D : ℝ) ^ 3 ≤ (25 / 144 : ℝ) * (n : ℝ) := hDcube
      _ = ((5 / 12 : ℝ) ^ 2) * (n : ℝ) := by norm_num
  exact hk_of_cube (N.F.D : ℝ) (n : ℝ) (5 / 12 : ℝ)
    hDpos hn (by norm_num) hDcube'



/--
The spine paths alone recover all non-box fields of
`WeightedRunInvariant`: off-invariance, both positive Farey coordinates,
and both positive rectangle dimensions.
-/
theorem weightedRunSpinePaths_invariantCore
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N) :
    OffInv n N ∧ 0 < N.F.p ∧ 0 < N.F.q ∧ 0 < N.w ∧ 0 < N.h := by
  have hInv : OffInv n N := by
    rw [← P.leftNode_eq]
    exact P.leftSpine.inv P.leftIndex P.leftIndex_le
  have hp : 0 < N.F.p := by
    rw [← P.leftNode_eq]
    exact P.leftSpine.hp P.leftIndex P.leftIndex_le
  have hh : 1 ≤ N.h := by
    rw [← P.leftNode_eq]
    exact P.leftSpine.hpos P.leftIndex P.leftIndex_le
  have hq : 0 < N.F.q := by
    rw [← P.rightNode_eq]
    exact P.rightSpine.hq P.rightIndex P.rightIndex_le
  have hw : 1 ≤ N.w := by
    rw [← P.rightNode_eq]
    exact P.rightSpine.hpos P.rightIndex P.rightIndex_le
  exact ⟨hInv, hp, hq, by omega, by omega⟩

/-- Add the two post-strip span boxes to obtain the full weighted invariant. -/
theorem weightedRunInvariant_of_spinePaths
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hBox : BoxAt n N) (hBox' : BoxAt' n N) :
    WeightedRunInvariant n N := by
  rcases weightedRunSpinePaths_invariantCore n C N P with
    ⟨hInv, hp, hq, hw, hh⟩
  exact ⟨hp, hq, hInv, hBox, hBox', hw, hh⟩

private theorem weightedFourthRoot_ge_of_fourth_le
    (a x : ℝ) (ha : 0 ≤ a) (hax : a ^ 4 ≤ x) :
    a ≤ Real.sqrt (Real.sqrt x) := by
  have hroot4 : Real.sqrt (a ^ 4) = a ^ 2 := by
    rw [show a ^ 4 = (a ^ 2) ^ 2 by ring]
    exact Real.sqrt_sq (sq_nonneg a)
  have hroot2 : Real.sqrt (a ^ 2) = a := Real.sqrt_sq ha
  calc
    a = Real.sqrt (a ^ 2) := hroot2.symm
    _ ≤ Real.sqrt (Real.sqrt x) := by
      apply Real.sqrt_le_sqrt
      calc
        a ^ 2 = Real.sqrt (a ^ 4) := hroot4.symm
        _ ≤ Real.sqrt x := Real.sqrt_le_sqrt hax

private theorem weightedFourthRoot_ge_five_wide
    (x : ℝ) (n : ℕ) (t : ℝ)
    (hx : 0 < x) (ht : 0 < t)
    (hn : (n : ℝ) = t ^ 3)
    (hxt : x ≤ t / 10) :
    5 * x ≤ Real.sqrt (Real.sqrt (x * (n : ℝ))) := by
  have htx : 10 * x ≤ t := by nlinarith
  have hpow : (10 * x) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by positivity) htx 3
  have hprod : (5 * x) ^ 4 ≤ x * (n : ℝ) := by
    calc
      (5 * x) ^ 4 = (5 : ℝ) ^ 4 * x ^ 4 := by ring
      _ ≤ (10 : ℝ) ^ 3 * x ^ 4 :=
        mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
      _ = x * (10 * x) ^ 3 := by ring
      _ ≤ x * t ^ 3 := mul_le_mul_of_nonneg_left hpow hx.le
      _ = x * (n : ℝ) := by rw [hn]
  exact weightedFourthRoot_ge_of_fourth_le (5 * x)
    (x * (n : ℝ)) (by positivity) hprod

private theorem weightedFourthRoot_ge_elevenHalves_wide
    (x : ℝ) (n : ℕ) (t : ℝ)
    (hx : 0 < x) (ht : 0 < t)
    (hn : (n : ℝ) = t ^ 3)
    (hxt : x ≤ t / 10) :
    (11 / 2 : ℝ) * x ≤ Real.sqrt (Real.sqrt (x * (n : ℝ))) := by
  have htx : 10 * x ≤ t := by nlinarith
  have hpow : (10 * x) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by positivity) htx 3
  have hprod : ((11 / 2 : ℝ) * x) ^ 4 ≤ x * (n : ℝ) := by
    calc
      ((11 / 2 : ℝ) * x) ^ 4 = (11 / 2 : ℝ) ^ 4 * x ^ 4 := by ring
      _ ≤ (10 : ℝ) ^ 3 * x ^ 4 :=
        mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
      _ = x * (10 * x) ^ 3 := by ring
      _ ≤ x * t ^ 3 := mul_le_mul_of_nonneg_left hpow hx.le
      _ = x * (n : ℝ) := by rw [hn]
  exact weightedFourthRoot_ge_of_fourth_le ((11 / 2 : ℝ) * x)
    (x * (n : ℝ)) (by positivity) hprod

theorem mkRoot_weightedHKA_wide
    (n s w h c1 c2 : ℕ) (t : ℝ)
    (hs : 1 ≤ s) (ht20000 : 20000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hst : (s : ℝ) + 1 ≤ t / 10) :
    ((mkRoot s w h c1 c2).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) ∧
      (3 : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.p : ℝ)) ∧
      ((mkRoot s w h c1 c2).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) ∧
      (3 : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.q : ℝ)) := by
  have ht : 0 < t := by linarith
  have hs0 : 0 < s := by omega
  have hp : ((mkRoot s w h c1 c2).F.p : ℝ) = (s : ℝ) + 1 := by
    rw [mkRoot_p]
    push_cast
    ring
  have hq : ((mkRoot s w h c1 c2).F.q : ℝ) = (s : ℝ) := by
    rw [mkRoot_q]
  have hKNat : (mkRoot s w h c1 c2).F.K = 2 * s + 1 := by
    simp [mkRoot, rootS, Farey.K]
    omega
  have hK : ((mkRoot s w h c1 c2).F.K : ℝ) =
      2 * (s : ℝ) + 1 := by
    rw [hKNat]
    push_cast
    ring
  have hpPos : 0 < ((mkRoot s w h c1 c2).F.p : ℝ) := by
    rw [hp]
    positivity
  have hqPos : 0 < ((mkRoot s w h c1 c2).F.q : ℝ) := by
    rw [hq]
    exact_mod_cast hs0
  have hZp :
      5 * ((mkRoot s w h c1 c2).F.p : ℝ) ≤
        Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) := by
    simpa [hp] using
      (weightedFourthRoot_ge_five_wide ((s : ℝ) + 1) n t (by positivity) ht ht3 hst)
  have hsmallQ : (s : ℝ) ≤ t / 10 := by linarith
  have hZq : (5 : ℝ) * ((mkRoot s w h c1 c2).F.q : ℝ) ≤
      Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) := by
    by_cases hs5 : 5 ≤ s
    · have hZ :
          (11 / 2 : ℝ) * (s : ℝ) ≤ Real.sqrt (Real.sqrt ((s : ℝ) * n)) :=
        weightedFourthRoot_ge_elevenHalves_wide
          (s : ℝ) n t (by exact_mod_cast hs0) ht ht3 hsmallQ
      rw [hq]
      exact le_trans (by nlinarith) hZ
    · have hs4 : s ≤ 4 := by omega
      have hcube : (20000 : ℝ) ^ 3 ≤ t ^ 3 :=
        pow_le_pow_left₀ (by norm_num) ht20000 3
      have hnlarge : (25 : ℝ) ^ 4 ≤ (n : ℝ) := by
        rw [ht3]
        norm_num at hcube
        nlinarith
      have hprod : (25 : ℝ) ^ 4 ≤ (s : ℝ) * (n : ℝ) := by
        have hsR : (1 : ℝ) ≤ s := by exact_mod_cast hs
        nlinarith [hnlarge, hsR]
      have hZ : (25 : ℝ) ≤ Real.sqrt (Real.sqrt ((s : ℝ) * n)) :=
        weightedFourthRoot_ge_of_fourth_le 25 ((s : ℝ) * n)
          (by norm_num) hprod
      rw [hq]
      have hsR : (s : ℝ) ≤ 4 := by exact_mod_cast hs4
      nlinarith [hZ, hsR]
  have hKp : ((mkRoot s w h c1 c2).F.K : ℝ) ≤
      (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) := by
    rw [hK]
    nlinarith [hZp]
  have hKq' : (2 * (s : ℝ) + 1) ≤
      (2 / 5 : ℝ) * Real.sqrt (Real.sqrt ((s : ℝ) * n)) := by
    by_cases hs5 : 5 ≤ s
    · have hZ11 : (11 / 2 : ℝ) * (s : ℝ) ≤
          Real.sqrt (Real.sqrt ((s : ℝ) * n)) :=
        weightedFourthRoot_ge_elevenHalves_wide
          (s : ℝ) n t (by exact_mod_cast hs0) ht ht3 hsmallQ
      nlinarith [hZ11, (show (5 : ℝ) ≤ s by exact_mod_cast hs5)]
    · have hsR : (s : ℝ) ≤ 4 := by
        exact_mod_cast (show s ≤ 4 by omega)
      have hZ25 : (25 : ℝ) ≤ Real.sqrt (Real.sqrt ((s : ℝ) * n)) := by
        have hcube : (20000 : ℝ) ^ 3 ≤ t ^ 3 :=
          pow_le_pow_left₀ (by norm_num) ht20000 3
        have hnlarge : (25 : ℝ) ^ 4 ≤ (n : ℝ) := by
          rw [ht3]
          norm_num at hcube
          nlinarith
        have hprod : (25 : ℝ) ^ 4 ≤ (s : ℝ) * (n : ℝ) := by
          have hsR0 : (1 : ℝ) ≤ s := by exact_mod_cast hs
          nlinarith [hnlarge, hsR0]
        exact weightedFourthRoot_ge_of_fourth_le 25 ((s : ℝ) * n)
          (by norm_num) hprod
      nlinarith [hsR, hZ25]
  have hKq : ((mkRoot s w h c1 c2).F.K : ℝ) ≤
      (2 / 5 : ℝ) *
        Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) := by
    rw [hK, hq]
    exact hKq'
  have hDepthP :
      (3 : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.p : ℝ)) := by
    have hratio :
        (5 : ℝ) ≤
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.p : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.p : ℝ) :=
      (le_div_iff₀ hpPos).2 (by nlinarith [hZp])
    nlinarith [hratio]
  have hDepthQ :
      (3 : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.q : ℝ)) := by
    have hratio :
        (5 : ℝ) ≤
          Real.sqrt (Real.sqrt (((mkRoot s w h c1 c2).F.q : ℝ) * n)) /
            ((mkRoot s w h c1 c2).F.q : ℝ) :=
      (le_div_iff₀ hqPos).2 (by nlinarith [hZq])
    nlinarith [hratio]
  exact ⟨hKp, hDepthP, hKq, hDepthQ⟩


/--
Root endpoint boxes are supplied directly by the root arithmetic.  Keep this
small projection separate from the full root node-data constructor so callers
do not unfold entry and HKA fields merely to obtain the two boxes.
-/
private theorem rootDataWide_postStrip_boxFamilies
    (n : ℕ) (N : Node) (hRoot : RootDataWide n N) :
    BoxAt' n (postStrip n N) ∧ BoxAt n (postStrip n N) := by
  obtain ⟨s, w, h, c1, c2, Y5, X2, Y2, t, hs, ht, ht3, hst,
    hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH, hw0, hh0, hsn, hN⟩ := hRoot
  have hwN : 0 < N.w := by
    rw [hN]
    exact Nat.succ_le_iff.mp hw0
  have hhN : 0 < N.h := by
    rw [hN]
    exact Nat.succ_le_iff.mp hh0
  have hBox : BoxAt n N := by
    rw [hN]
    exact root_boxAt n s w h c1 c2 Y5 X2 Y2
      hs hsn hX2 hX2pos hY2 hC1 hW
  have hBox' : BoxAt' n N := by
    rw [hN]
    exact root_boxAt' n s w h c1 c2 Y5 X2 Y2
      hs hsn hY5 hH hC2
  exact
    ⟨(weightedBoxAt'_postStrip n N (Nat.succ_le_of_lt hhN)).2 hBox',
      (weightedBoxAt_postStrip n N (Nat.succ_le_of_lt hwN)).2 hBox⟩

/--
At a node whose two rectangle axes are wide, the two source contexts alone
supply both post-strip boxes. This needs only the lineage inequalities
g ≤ 0 and g_w ≤ 0; no HKA, entry product, or cube estimate is involved.
-/
theorem weightedRunSpinePaths_boxFamilies_of_wideEndpoint
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hn6 : 1000000 ≤ n)
    (hWidth : 11 ≤ N.w) (hHeight : 11 ≤ N.h) :
    (∀ j, j ≤ P.leftLength →
      BoxAt' n (postStrip n (P.leftNodes j))) ∧
    (∀ j, j ≤ P.rightLength →
      BoxAt n (postStrip n (P.rightNodes j))) := by
  have hLeftHeadBox : BoxAt' n (postStrip n (P.leftNodes 0)) := by
    rcases P.leftHead with hRoot | ⟨P0, L0, w0, hP, hPI, hp0, hq0, hD, hParentBox⟩
    · exact (rootDataWide_postStrip_boxFamilies n (P.leftNodes 0) hRoot).1
    · have hbox := boxAt'_right_child n C (by omega : 0 < n)
        P0 L0 (P.leftNodes 0) w0 hP hp0 hParentBox
      exact (boxAt'_postStrip n (P.leftNodes 0)
        (P.leftSpine.hpos 0 (by omega))).2 hbox
  have hRightHeadBox : BoxAt n (postStrip n (P.rightNodes 0)) := by
    rcases P.rightHead with hRoot | ⟨P0, R0, w0, hP, hPI, hp0, hq0, hD⟩
    · exact (rootDataWide_postStrip_boxFamilies n (P.rightNodes 0) hRoot).2
    · exact (boxAt_left_child n C P0 (P.rightNodes 0) R0 w0 hP).2
  have hLeftEnd : P.leftNodes P.leftLength = N := by
    rw [← P.leftIndex_eq_length]
    exact P.leftNode_eq
  have hRightEnd : P.rightNodes P.rightLength = N := by
    rw [← P.rightIndex_eq_length]
    exact P.rightNode_eq
  have hLeftWide : ∀ i, 1 ≤ i → i ≤ P.leftLength →
      11 ≤ (P.leftNodes i).w := by
    intro i hi1 hiM
    by_cases hiEnd : i = P.leftLength
    · subst i
      simpa [hLeftEnd] using hWidth
    · exact P.leftWide i hi1 (by omega)
  have hRightWide : ∀ i, 1 ≤ i → i ≤ P.rightLength →
      11 ≤ (P.rightNodes i).h := by
    intro i hi1 hiM
    by_cases hiEnd : i = P.rightLength
    · subst i
      simpa [hRightEnd] using hHeight
    · exact P.rightWide i hi1 (by omega)
  have hLeftG := leftHead_g_wide n C hn6 (P.leftNodes 0)
    (leftHeadWideG_to n C (P.leftNodes 0)
      (leftHeadWideBoxG_to n C (P.leftNodes 0) P.leftHead))
    P.leftNodes P.leftSiblings P.leftWeights P.leftLength rfl
    (fun i hi => P.leftStep i hi) hLeftWide
  have hRightGw := rightHead_gw_wide n C hn6 (P.rightNodes 0)
    (rightHeadWideG_to n C (P.rightNodes 0) P.rightHead)
    P.rightNodes P.rightSiblings P.rightWeights P.rightLength rfl
    (fun i hi => P.rightStep i hi) hRightWide
  constructor
  · intro j hj
    by_cases hj0 : j = 0
    · subst j
      exact hLeftHeadBox
    · have hj1 : 1 ≤ j := by omega
      have hg := hLeftG j hj1 hj
      exact boxAt'_post_of_g n (P.leftNodes j)
        (P.leftSpine.hp j hj) (P.leftSpine.hpos j hj) hg
  · intro j hj
    by_cases hj0 : j = 0
    · subst j
      exact hRightHeadBox
    · have hj1 : 1 ≤ j := by omega
      have hgw := hRightGw j hj1 hj
      exact boxAt_post_of_gw n P.rightNodes P.rightLength
        P.rightSpine j hj hgw

/--
A branch or fallback node is wide in both axes, so its full weighted-run
invariant can be recovered from the contexts without constructing the
quantitative spine-HKA data.
-/
theorem weightedRunInvariant_of_ctxWideG_of_wideEndpoint
    (n C : ℕ) (N : Node)
    (hL : LCtxWideBoxG n C 0 N) (hR : RCtxWideG n C 0 N)
    (hn6 : 1000000 ≤ n)
    (hWidth : 11 ≤ N.w) (hHeight : 11 ≤ N.h) :
    WeightedRunInvariant n N := by
  let P := weightedRunSpinePaths_of_ctxWideG n C N hL hR
  have hBoxes :=
    weightedRunSpinePaths_boxFamilies_of_wideEndpoint
      n C N P hn6 hWidth hHeight
  rcases weightedRunSpinePaths_invariantCore n C N P with
    ⟨hI, hp, hq, hw, hh⟩
  have hLeftEnd : P.leftNodes P.leftLength = N := by
    rw [← P.leftIndex_eq_length]
    exact P.leftNode_eq
  have hRightEnd : P.rightNodes P.rightLength = N := by
    rw [← P.rightIndex_eq_length]
    exact P.rightNode_eq
  have hBoxPost : BoxAt n (postStrip n N) := by
    simpa [hRightEnd] using hBoxes.2 P.rightLength le_rfl
  have hBox'Post : BoxAt' n (postStrip n N) := by
    simpa [hLeftEnd] using hBoxes.1 P.leftLength le_rfl
  have hBox : BoxAt n N :=
    (weightedBoxAt_postStrip n N (Nat.succ_le_of_lt hw)).1 hBoxPost
  have hBox' : BoxAt' n N :=
    (weightedBoxAt'_postStrip n N (Nat.succ_le_of_lt hh)).1 hBox'Post
  exact ⟨hp, hq, hI, hBox, hBox', hw, hh⟩


/--
The child invariants are available from the parent-aware contexts when the
corresponding child keeps the direction required by the wide lineage lemma.
For a narrow child, its endpoint box is not inferred from a strict-interior
context hypothesis.
-/
theorem weightedRunInvariant_children_of_branch_contexts
    (n C : ℕ) (N L R : Node) (w : ℕ)
    (hn6 : 1000000 ≤ n)
    (hInv : WeightedRunInvariant n N)
    (hstep : step n C N = .branch w L R)
    (hL : LCtxWideBoxG n C 1 L)
    (hR : RCtxWideG n C 1 R) :
    (11 ≤ L.w → WeightedRunInvariant n L) ∧
    (11 ≤ R.h → WeightedRunInvariant n R) := by
  rcases hL with ⟨A, Rr, wL, jL, hjL, hEndL, hHeadL, hStepsL, hWideL⟩
  rcases hR with ⟨B, Ls, wR, jR, hjR, hEndR, hHeadR, hStepsR, hWideR⟩
  have hGAll (hLwide : 11 ≤ L.w) :
      ∀ i, 1 ≤ i → i ≤ jL → gOf n (A i) ≤ 0 := by
    have hWideL' : ∀ i, 1 ≤ i → i ≤ jL → 11 ≤ (A i).w := by
      intro i hi1 hi
      by_cases hEnd : i = jL
      · subst i
        simpa [hEndL] using hLwide
      · exact hWideL i hi1 (by omega)
    exact leftHead_g_wide n C hn6 (A 0)
      (leftHeadWideG_to n C (A 0)
        (leftHeadWideBoxG_to n C (A 0) hHeadL))
      A Rr wL jL rfl hStepsL hWideL'
  have hGwAll (hRwide : 11 ≤ R.h) :
      ∀ i, 1 ≤ i → i ≤ jR → gwOf n (B i) ≤ 0 := by
    have hWideR' : ∀ i, 1 ≤ i → i ≤ jR → 11 ≤ (B i).h := by
      intro i hi1 hi
      by_cases hEnd : i = jR
      · subst i
        simpa [hEndR] using hRwide
      · exact hWideR i hi1 (by omega)
    exact rightHead_gw_wide n C hn6 (B 0)
      (rightHeadWideG_to n C (B 0) hHeadR)
      B Ls wR jR rfl hStepsR hWideR'
  obtain ⟨⟨hpL, hqL⟩, ⟨hpR, hqR⟩⟩ :=
    step_branch_pq n C N L R w hstep hInv.hp hInv.hq
  obtain ⟨hIL, hIR⟩ :=
    step_branch_inv n C N L R w hstep hInv.hInv hInv.hp
  have hPos := step_branch_pos n C N L R w hstep
  have hBoxL := (boxAt_left_child n C N L R w hstep).1
  have hLheight : 1 ≤ L.h := by omega
  have hParentBox : BoxAt n (postStrip n N) :=
    (weightedBoxAt_postStrip n N (Nat.succ_le_of_lt hInv.hw)).2 hInv.hBox
  have hBoxR' :=
    boxAt'_right_child n C (by omega : 0 < n) N L R w
      hstep hInv.hp hParentBox
  constructor
  · intro hLwide
    have hGL : gOf n L ≤ 0 := by
      rw [← hEndL]
      exact hGAll hLwide jL (by omega) le_rfl
    have hBoxLPost' := boxAt'_post_of_g n L hpL hLheight hGL
    have hBoxL' := (weightedBoxAt'_postStrip n L hLheight).1 hBoxLPost'
    exact ⟨hpL, hqL, hIL, hBoxL, hBoxL', hPos.1, hPos.2.1⟩
  · intro hRwide
    have hGwR : gwOf n R ≤ 0 := by
      rw [← hEndR]
      exact hGwAll hRwide jR (by omega) le_rfl
    have hBoxR := boxAt_of_gw n R hqR hGwR
    exact ⟨hpR, hqR, hIR, hBoxR, hBoxR', hPos.2.2.1, hPos.2.2.2⟩


/--
When a branch node has its complete node data, its two source spines prove
the pre-strip top and right corner exclusions. Combining those with the exact
split coordinates gives the four mixed edge bounds for the children after
their own strips.
-/
theorem weightedRunBranch_postStripMixedChildBoundaries_of_nodeData
    (n C : ℕ) (N L R : Node) (w : ℕ)
    (d : WeightedRunNodeData n C N)
    (hstep : step n C N = .branch w L R)
    (hn : 0 < n) :
    (∀ u ∈ Finset.Icc (1 : ℕ) (postStrip n L).w,
      (n : ℤ) < (postStrip n L).H u ((postStrip n L).h + 1)) ∧
    (n : ℤ) < (postStrip n L).H (postStrip n L).w 1 ∧
    (∀ u ∈ Finset.Icc (1 : ℕ) (postStrip n R).w,
      (n : ℤ) < (postStrip n R).H u ((postStrip n R).h + 1)) ∧
    (∀ v ∈ Finset.Icc (1 : ℕ) (postStrip n R).h,
      (n : ℤ) < (postStrip n R).H (postStrip n R).w.succ v) := by
  rcases step_branch_splitCoordinates n C N L R w hstep with
    ⟨u4, v4, v5, hu4, hv4, hv5, -, -, hu4raw, hV4, hV5⟩
  rcases d.spines with
    ⟨NL, NR, mL, mR, jL, jR, SL, SR, hNL, hNR, hjL, hjR,
      eL, gL, eR, gwR, hBoxL, hBoxR, hKL, hAL, hKR, hAR⟩
  have hCorners := weightedRun_postStripCorners_of_spines
    n N NL NR mL mR jL jR SL SR hNL hjL hNR hjR
    eL gL eR gwR hBoxL hBoxR hKL hAL hKR hAR hn
  have hInvPost := postStrip_inv n N d.invariant.hInv
  have hBoxPost :=
    (weightedBoxAt_postStrip n N
      (Nat.succ_le_of_lt d.invariant.hw)).2 d.invariant.hBox
  have hBox'Post :=
    (weightedBoxAt'_postStrip n N
      (Nat.succ_le_of_lt d.invariant.hh)).2 d.invariant.hBox'
  have hpPost : 0 < (postStrip n N).F.p := by
    rw [postStrip_F]
    exact d.invariant.hp
  exact weightedRunBranch_postStripMixedChildBoundaries_of_step
    n C N L R w u4 v4 v5 hstep hu4 hv4 hv5 hu4raw hV4 hV5
    hpPost hInvPost hBoxPost hBox'Post hCorners.1 hCorners.2


/--
The pre-strip mixed child boundaries depend on the parent invariant and the
two outside corners of its post-strip rectangle, not on how those corners
were obtained. This interface also supports the no-strip/no-strip branch,
where both corners follow directly from the strip tests.
-/
theorem weightedRunBranch_preStripMixedChildBoundaries_of_invariant_and_corners
    (n C : ℕ) (N L R : Node) (w : ℕ)
    (hInv : WeightedRunInvariant n N)
    (hstep : step n C N = .branch w L R)
    (hTopBase : (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h)
    (hRightBase :
      (n : ℤ) < (postStrip n N).H (postStrip n N).w 1) :
    (∀ u ∈ Finset.Icc (1 : ℕ) L.w,
      (n : ℤ) < L.H u (L.h + 1)) ∧
    (n : ℤ) < L.H L.w 1 ∧
    (∀ u ∈ Finset.Icc (1 : ℕ) R.w,
      (n : ℤ) < R.H u (R.h + 1)) ∧
    (∀ v ∈ Finset.Icc (1 : ℕ) R.h,
      (n : ℤ) < R.H (R.w + 1) v) := by
  rcases step_branch_splitCoordinates n C N L R w hstep with
    ⟨u4, v4, v5, hu4, hv4, hv5, -, -, hu4raw, hV4, hV5⟩
  let P := postStrip n N
  have hInvPost : OffInv n P := postStrip_inv n N hInv.hInv
  have hBoxPost : BoxAt n P :=
    (weightedBoxAt_postStrip n N
      (Nat.succ_le_of_lt hInv.hw)).2 hInv.hBox
  have hBox'Post : BoxAt' n P :=
    (weightedBoxAt'_postStrip n N
      (Nat.succ_le_of_lt hInv.hh)).2 hInv.hBox'
  have hpPost : 0 < P.F.p := by
    dsimp [P]
    rw [postStrip_F]
    exact hInv.hp
  have hdim :=
    step_branch_split_strict_dimensions n C N L R w u4 v4 v5
      hstep hu4raw hV4 hV5
  have hu4next_le : u4 + 1 ≤ P.w := by
    exact le_trans (Nat.le_add_right (u4 + 1) v5)
      (Nat.le_of_lt hdim.2)
  have hVmono :=
    weightedVfloor_antitone_of_OffInv_BoxAt n P u4 (u4 + 1)
      (by omega) hu4next_le (by omega) hpPost hInvPost hBoxPost
  have hV4Int : P.Vfloor n u4 = (v4 : ℤ) := by
    change (P.Vfloor n u4).toNat = v4 at hV4
    omega
  have hV5Int : P.Vfloor n (u4 + 1) = (v5 : ℤ) := by
    change (P.Vfloor n (u4 + 1)).toNat = v5 at hV5
    omega
  have hv5leZ : (v5 : ℤ) ≤ (v4 : ℤ) := by
    rw [← hV5Int, ← hV4Int]
    exact hVmono
  have hv5le : v5 ≤ v4 := by exact_mod_cast hv5leZ
  have hCover :=
    weightedBranchCover_of_shifted_tangent n P u4 v4 v5
      hu4 hv4 hv5 (le_of_lt hdim.1) (le_of_lt hdim.2)
      hu4raw hV5 hpPost hInvPost hBoxPost hBox'Post
      hTopBase hRightBase
  have hBounds :=
    weightedChild_boundaries_of_branchCover n P u4 v4 v5
      hu4 hv4 hv5 (le_of_lt hdim.1) (le_of_lt hdim.2) hv5le
      hpPost hInvPost hBox'Post hV4 hCover
  have hChildren :=
    step_branch_children_of_coordinates n C N L R w u4 v4 v5
      hstep hu4raw hV4 hV5
  have hPreP :
      (∀ u ∈ Finset.Icc (1 : ℕ) (P.child1 u4 (u4 + v4)).w,
        (n : ℤ) <
          (P.child1 u4 (u4 + v4)).H u
            ((P.child1 u4 (u4 + v4)).h + 1)) ∧
      (n : ℤ) <
        (P.child1 u4 (u4 + v4)).H
          (P.child1 u4 (u4 + v4)).w 1 ∧
      (∀ u ∈ Finset.Icc (1 : ℕ) (P.child2 (u4 + 1 + v5) v5).w,
        (n : ℤ) <
          (P.child2 (u4 + 1 + v5) v5).H u
            ((P.child2 (u4 + 1 + v5) v5).h + 1)) ∧
      (∀ v ∈ Finset.Icc (1 : ℕ) (P.child2 (u4 + 1 + v5) v5).h,
        (n : ℤ) <
          (P.child2 (u4 + 1 + v5) v5).H
            (P.child2 (u4 + 1 + v5) v5).w.succ v) := by
    refine ⟨hBounds.1.2, not_le.mp hBounds.1.1, hBounds.2.2, hBounds.2.1⟩
  simpa [P, hChildren.1, hChildren.2] using hPreP


/--
A branch node's complete source-spine data also supplies the *pre-strip*
mixed boundaries of its children. The left child has an excluded right
corner and a full top edge; the right child has both full outside edges.
These are the hypotheses used by the boundary-only strip decomposition.
-/
theorem weightedRunBranch_preStripMixedChildBoundaries_of_nodeData
    (n C : ℕ) (N L R : Node) (w : ℕ)
    (d : WeightedRunNodeData n C N)
    (hstep : step n C N = .branch w L R)
    (hn : 0 < n) :
    (∀ u ∈ Finset.Icc (1 : ℕ) L.w,
      (n : ℤ) < L.H u (L.h + 1)) ∧
    (n : ℤ) < L.H L.w 1 ∧
    (∀ u ∈ Finset.Icc (1 : ℕ) R.w,
      (n : ℤ) < R.H u (R.h + 1)) ∧
    (∀ v ∈ Finset.Icc (1 : ℕ) R.h,
      (n : ℤ) < R.H (R.w + 1) v) := by
  rcases step_branch_splitCoordinates n C N L R w hstep with
    ⟨u4, v4, v5, hu4, hv4, hv5, -, -, hu4raw, hV4, hV5⟩
  rcases d.spines with
    ⟨NL, NR, mL, mR, jL, jR, SL, SR, hNL, hNR, hjL, hjR,
      eL, gL, eR, gwR, hBoxL, hBoxR, hKL, hAL, hKR, hAR⟩
  have hCorners := weightedRun_postStripCorners_of_spines
    n N NL NR mL mR jL jR SL SR hNL hjL hNR hjR
    eL gL eR gwR hBoxL hBoxR hKL hAL hKR hAR hn
  let P := postStrip n N
  have hInvPost : OffInv n P := postStrip_inv n N d.invariant.hInv
  have hBoxPost : BoxAt n P :=
    (weightedBoxAt_postStrip n N
      (Nat.succ_le_of_lt d.invariant.hw)).2 d.invariant.hBox
  have hBox'Post : BoxAt' n P :=
    (weightedBoxAt'_postStrip n N
      (Nat.succ_le_of_lt d.invariant.hh)).2 d.invariant.hBox'
  have hpPost : 0 < P.F.p := by
    dsimp [P]
    rw [postStrip_F]
    exact d.invariant.hp
  have hdim :=
    step_branch_split_strict_dimensions n C N L R w u4 v4 v5
      hstep hu4raw hV4 hV5
  have hu4next_le : u4 + 1 ≤ P.w := by
    exact le_trans (Nat.le_add_right (u4 + 1) v5)
      (Nat.le_of_lt hdim.2)
  have hVmono :=
    weightedVfloor_antitone_of_OffInv_BoxAt n P u4 (u4 + 1)
      (by omega) hu4next_le (by omega) hpPost hInvPost hBoxPost
  have hV4Int : P.Vfloor n u4 = (v4 : ℤ) := by
    change (P.Vfloor n u4).toNat = v4 at hV4
    omega
  have hV5Int : P.Vfloor n (u4 + 1) = (v5 : ℤ) := by
    change (P.Vfloor n (u4 + 1)).toNat = v5 at hV5
    omega
  have hv5leZ : (v5 : ℤ) ≤ (v4 : ℤ) := by
    rw [← hV5Int, ← hV4Int]
    exact hVmono
  have hv5le : v5 ≤ v4 := by exact_mod_cast hv5leZ
  have hCover :=
    weightedBranchCover_of_shifted_tangent n P u4 v4 v5
      hu4 hv4 hv5 (le_of_lt hdim.1) (le_of_lt hdim.2)
      hu4raw hV5 hpPost hInvPost hBoxPost hBox'Post
      hCorners.1 hCorners.2
  have hBounds :=
    weightedChild_boundaries_of_branchCover n P u4 v4 v5
      hu4 hv4 hv5 (le_of_lt hdim.1) (le_of_lt hdim.2) hv5le
      hpPost hInvPost hBox'Post hV4 hCover
  have hChildren :=
    step_branch_children_of_coordinates n C N L R w u4 v4 v5
      hstep hu4raw hV4 hV5
  have hPreP :
      (∀ u ∈ Finset.Icc (1 : ℕ) (P.child1 u4 (u4 + v4)).w,
        (n : ℤ) <
          (P.child1 u4 (u4 + v4)).H u
            ((P.child1 u4 (u4 + v4)).h + 1)) ∧
      (n : ℤ) <
        (P.child1 u4 (u4 + v4)).H
          (P.child1 u4 (u4 + v4)).w 1 ∧
      (∀ u ∈ Finset.Icc (1 : ℕ) (P.child2 (u4 + 1 + v5) v5).w,
        (n : ℤ) <
          (P.child2 (u4 + 1 + v5) v5).H u
            ((P.child2 (u4 + 1 + v5) v5).h + 1)) ∧
      (∀ v ∈ Finset.Icc (1 : ℕ) (P.child2 (u4 + 1 + v5) v5).h,
        (n : ℤ) <
          (P.child2 (u4 + 1 + v5) v5).H
            (P.child2 (u4 + 1 + v5) v5).w.succ v) := by
    refine ⟨hBounds.1.2, not_le.mp hBounds.1.1, hBounds.2.2, hBounds.2.1⟩
  simpa [P, hChildren.1, hChildren.2] using hPreP


/--
Every wide root has the complete local data required by the weighted
recursive certificate constructors: invariant, two zero-length source
spines, entry offsets, post-strip boxes, and the wide-scale HKA estimates.
-/
noncomputable def weightedRunNodeData_of_rootDataWide
    (n C : ℕ) (N : Node) (hRoot : RootDataWide n N) :
    WeightedRunNodeData n C N := by
  classical
  -- RootDataWide is a proposition, whereas the result lives in Type.
  -- Extract its existential witnesses using classical choice rather than
  -- eliminating Exists directly into the data structure.
  let s := Classical.choose hRoot
  have h1 := Classical.choose_spec hRoot
  let w := Classical.choose h1
  have h2 := Classical.choose_spec h1
  let h := Classical.choose h2
  have h3 := Classical.choose_spec h2
  let c1 := Classical.choose h3
  have h4 := Classical.choose_spec h3
  let c2 := Classical.choose h4
  have h5 := Classical.choose_spec h4
  let Y5 := Classical.choose h5
  have h6 := Classical.choose_spec h5
  let X2 := Classical.choose h6
  have h7 := Classical.choose_spec h6
  let Y2 := Classical.choose h7
  have h8 := Classical.choose_spec h7
  let t := Classical.choose h8
  have hData := Classical.choose_spec h8
  rcases hData with
    ⟨hs, ht20000, ht3, hst, hX2, hX2pos, hY2, hY5,
      hC1, hC2, hW, hH, hw0, hh0, hsn, hN⟩
  rw [hN]
  let N0 : Node := mkRoot s w h c1 c2
  have hOff : OffInv n N0 := by
    change OffInv n (mkRoot s w h c1 c2)
    exact offInv_mkRoot n s w h c1 c2 X2 Y2
      (Nat.sqrt (n / (s + 1)) + 1) Y5 hs (by omega)
      hY5 hC1 hX2pos hY2 hC2
  have hBox : BoxAt n N0 := by
    change BoxAt n (mkRoot s w h c1 c2)
    exact root_boxAt n s w h c1 c2 Y5 X2 Y2
      hs hsn hX2 hX2pos hY2 hC1 hW
  have hBox' : BoxAt' n N0 := by
    change BoxAt' n (mkRoot s w h c1 c2)
    exact root_boxAt' n s w h c1 c2 Y5 X2 Y2
      hs hsn hY5 hH hC2
  have hInv : WeightedRunInvariant n N0 := by
    refine ⟨?_, ?_, hOff, hBox, hBox', ?_, ?_⟩
    · rw [mkRoot_p]
      omega
    · rw [mkRoot_q]
      omega
    · exact Nat.succ_le_iff.mp hw0
    · exact Nat.succ_le_iff.mp hh0
  let A : ℕ → Node := fun _ => N0
  have hLeftSpine : IsLeftSpine n A 0 := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro j hj
      omega
    · intro j hj
      simpa [A] using hInv.hInv
    · intro j hj
      simpa [A] using (Nat.succ_le_of_lt hInv.hh)
    · intro j hj
      simpa [A] using hInv.hp
  have hRightSpine : IsRightSpine n A 0 := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro j hj
      omega
    · intro j hj
      simpa [A] using hInv.hInv
    · intro j hj
      simpa [A] using (Nat.succ_le_of_lt hInv.hw)
    · intro j hj
      simpa [A] using hInv.hq
  have hLeftBoxPost : BoxAt' n (postStrip n N0) :=
    (weightedBoxAt'_postStrip n N0
      (Nat.succ_le_of_lt hInv.hh)).2 hInv.hBox'
  have hRightBoxPost : BoxAt n (postStrip n N0) :=
    (weightedBoxAt_postStrip n N0
      (Nat.succ_le_of_lt hInv.hw)).2 hInv.hBox
  have ht : 0 < t := by linarith
  have hHKA := mkRoot_weightedHKA_wide n s w h c1 c2 t
    hs ht20000 ht3 hst
  have hEpsLeft : eps1 n N0 ≤ 13 / 2 := by
    have h2 : eps1 n N0 ≤ 2 := by
      change eps1 n (mkRoot s w h c1 c2) ≤ 2
      exact root_eps1_le_of_rootSize n s w h c1 c2 Y5 hs hsn hY5 hC1
    linarith
  have hOffsetLeft : -3 < gOf n N0 := by
    change (-3 : ℝ) < gOf n (mkRoot s w h c1 c2)
    exact lt_trans (by norm_num : (-3 : ℝ) < -2)
      (root_g_gt n s w h c1 c2 Y5 X2 Y2 hs hY5 hH hC2)
  have hEpsRight : eps2 n N0 ≤ 13 / 2 := by
    have h2 : eps2 n N0 ≤ 2 := by
      change eps2 n (mkRoot s w h c1 c2) ≤ 2
      exact root_eps2_le_of_rootSize n s w h c1 c2 X2 Y2
        hs hsn hX2 hX2pos hY2 hC2
    linarith
  have hOffsetRight : -3 < gwOf n N0 := by
    change (-3 : ℝ) < gwOf n (mkRoot s w h c1 c2)
    exact lt_trans (by norm_num : (-3 : ℝ) < -2)
      (root_gw_gt n s w h c1 c2 Y5 X2 Y2
        hs hX2 hX2pos hY2 hC1 hW)
  refine ⟨hInv, ?_⟩
  change WeightedRunSpineData n N0
  refine ⟨A, A, 0, 0, 0, 0, hLeftSpine, hRightSpine,
    rfl, rfl, by omega, by omega,
    ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [A] using hEpsLeft
  · simpa [A] using hOffsetLeft
  · simpa [A] using hEpsRight
  · simpa [A] using hOffsetRight
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hLeftBoxPost
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hRightBoxPost
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hHKA.1
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hHKA.2.1
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hHKA.2.2.1
  · intro j hj
    have hj0 : j = 0 := by omega
    subst j
    simpa [A] using hHKA.2.2.2


/--
The short-span tail of the top-level root loop is always an empty or
terminal leaf. Once its two post-strip outside corners are certified, the
emitted-root invariant therefore gives a one-step weighted recursion
certificate. This is the terminal-tail adapter in the weighted correctness
roadmap; it does not assume the head-range HKA estimate.
-/
theorem rootLoop_tail_weightedRunCertificate_of_outsideCorners
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (ht132 : 132 ≤ t)
    (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n))
    (hsTail : t / 11 < (s : ℝ) + 1)
    (hw : 0 < rootLoopW n s) (hh : 0 < rootLoopH n s)
    (hVOutside :
      (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))).w ≤ 10 →
      (n : ℤ) <
        (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).H 1
          (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).h)
    (hUOutside :
      10 <
        (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).w →
      (n : ℤ) <
        (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).H
          (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).w 1) :
    WeightedRunCertificate n 10 (Nat.sqrt n)
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) := by
  have hn16 : 16 ≤ n := by
    have hcube : (132 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht132 3
    have hnR : (16 : ℝ) ≤ (n : ℝ) := by
      rw [hn]
      nlinarith [hcube]
    exact_mod_cast hnR
  have hspan := rootLoop_span_le_20_of_emitted_tail11
    n s t hn ht ht132 hs hsR hsTail
  let N : Node := mkRoot s (rootLoopW n s) (rootLoopH n s)
    (rootLoopC1 n s) (rootLoopC2 n s)
  have hInv : WeightedRunInvariant n N := by
    exact rootLoop_weightedRunInvariant_of_emitted
      n s hn16 hs hsR hw hh
  have hLeaf := step_empty_or_terminal_of_span_le_20
    n 10 N rfl (by exact hspan)
  obtain ⟨k, hk⟩ : ∃ k, Nat.sqrt n = k + 1 :=
    ⟨Nat.sqrt n - 1, by
      have h1 : 1 ≤ Nat.sqrt n := Nat.le_sqrt.2 (by omega)
      omega⟩
  rw [hk]
  rcases hLeaf with hEmpty | hTerminal
  · exact WeightedRunCertificate.empty hInv hEmpty
  · exact WeightedRunCertificate.terminal hInv hTerminal
      (fun h => hVOutside h)
      (fun h => hUOutside h)

/--
Exactness for a short-span emitted tail root, with only the selected
post-strip corner exclusions left as explicit geometric inputs. Degenerate
zero-width or zero-height roots are handled by the exact empty-region lemma.
-/
theorem rootLoop_tail_weightedRun_eq_regionSpec_of_outsideCorners
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (ht132 : 132 ≤ t)
    (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n))
    (hsTail : t / 11 < (s : ℝ) + 1)
    (hVOutside :
      (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))).w ≤ 10 →
      (n : ℤ) <
        (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).H 1
          (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).h)
    (hUOutside :
      10 <
        (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).w →
      (n : ℤ) <
        (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).H
          (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).w 1) :
    weightedRun n 10 (Nat.sqrt n)
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)) =
      Node.weightedRegionSpec n
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)) := by
  let N : Node := mkRoot s (rootLoopW n s) (rootLoopH n s)
    (rootLoopC1 n s) (rootLoopC2 n s)
  by_cases hw : rootLoopW n s = 0
  · have hN : N.w = 0 := hw
    exact weightedRun_eq_regionSpec_of_emptyDimension
      n 10 (Nat.sqrt n) N (Or.inl hN)
  · by_cases hh : rootLoopH n s = 0
    · have hN : N.h = 0 := hh
      exact weightedRun_eq_regionSpec_of_emptyDimension
        n 10 (Nat.sqrt n) N (Or.inr hN)
    · have hw' : 0 < rootLoopW n s := Nat.pos_of_ne_zero hw
      have hh' : 0 < rootLoopH n s := Nat.pos_of_ne_zero hh
      have hCert :=
        rootLoop_tail_weightedRunCertificate_of_outsideCorners
          n s t hn ht ht132 hs hsR hsTail hw' hh'
          hVOutside
          hUOutside
      exact weightedRun_eq_regionSpec_of_certificate n 10
        (Nat.sqrt n) N hCert




/--
Recover the concrete top-loop root index from an active square-root state.
The next candidate (a₂+1) passes the lower cutoff, so it must precede
`rootLoopStopA1`, the first candidate that fails it. Consequently a₂
is an emitted root, and all three state coordinates agree with the root-loop
definitions. This is WP3's reachable-state-to-root reduction.
-/
theorem weightedTopSquareRootState_rootLoopIndex
    (n xMin a2 x2 y2 c2 : ℕ)
    (hstate : WeightedTopSquareRootState n a2 x2 y2 c2)
    (hactive :
      xMin < Nat.sqrt (n / (a2 + 1)) ∧
        Nat.sqrt (n / (a2 + 1)) < Nat.sqrt n) :
    1 ≤ a2 ∧
      a2 ≤ rootLoopLastRoot n xMin ∧
      x2 = rootLoopX2 n a2 ∧
      y2 = rootLoopY2 n a2 ∧
      c2 = rootLoopC2 n a2 ∧
      (xMin < Nat.sqrt (n / (a2 + 1)) ∧
        Nat.sqrt (n / (a2 + 1)) < Nat.sqrt n) := by
  rcases hstate with ⟨ha2, hx2, hy2, hc2⟩
  have hstop : a2 + 1 < rootLoopStopA1 n xMin := by
    by_contra h
    have hle : rootLoopStopA1 n xMin ≤ a2 + 1 := by omega
    have hindex : rootLoopStopA1 n xMin - 1 ≤ a2 := by omega
    have hmono :=
      sqrt_div_antitone_index n (rootLoopStopA1 n xMin - 1) a2 hindex
    have hstopge : 1 ≤ rootLoopStopA1 n xMin := by
      have hstop2 := (rootLoopStopA1_spec n xMin).1
      omega
    have hmono' : Nat.sqrt (n / (a2 + 1)) ≤
        Nat.sqrt (n / rootLoopStopA1 n xMin) := by
      simpa [Nat.sub_add_cancel hstopge] using hmono
    have hcut := (rootLoopStopA1_spec n xMin).2
    have hbad : Nat.sqrt (n / (a2 + 1)) ≤ xMin := hmono'.trans hcut
    omega
  have hlastEq := rootLoopLastRoot_add_two n xMin
  have hlast : a2 ≤ rootLoopLastRoot n xMin := by omega
  refine ⟨by omega, hlast, ?_, ?_, ?_, hactive⟩
  · simpa [rootLoopX2] using hx2
  · simpa [rootLoopY2, rootLoopX2, hx2] using hy2
  · simpa [rootLoopC2, rootLoopX2, rootLoopY2, hx2, hy2] using hc2


/--
The active node in `weightedTopStepExact` is literally the emitted root
at the index recovered from its square-root state. This packages WP3's
index and coordinate recovery into the concrete node equality consumed by
the WP1 head / WP2 tail certificate split.
-/
theorem weightedTopSquareRootState_activeNode_eq_rootLoop
    (n xMin a2 x2 y2 c2 : ℕ)
    (hstate : WeightedTopSquareRootState n a2 x2 y2 c2)
    (hactive :
      xMin < Nat.sqrt (n / (a2 + 1)) ∧
        Nat.sqrt (n / (a2 + 1)) < Nat.sqrt n) :
    (⟨(a2 + 1) * x2 + y2 -
        ((a2 + 1) * (Nat.sqrt (n / (a2 + 1)) + 1) +
          n / (Nat.sqrt (n / (a2 + 1)) + 1)),
      a2 * (Nat.sqrt (n / (a2 + 1)) + 1) +
          n / (Nat.sqrt (n / (a2 + 1)) + 1) - c2,
      (a2 + 1) * (Nat.sqrt (n / (a2 + 1)) + 1) +
          n / (Nat.sqrt (n / (a2 + 1)) + 1),
      c2,
      (⟨a2 + 1, 1, a2, 1, by omega⟩ : Farey)⟩ : Node) =
      mkRoot a2 (rootLoopW n a2) (rootLoopH n a2)
        (rootLoopC1 n a2) (rootLoopC2 n a2) := by
  have hidx := weightedTopSquareRootState_rootLoopIndex
    n xMin a2 x2 y2 c2 hstate hactive
  rcases hidx with ⟨ha2, hlast, hx2, hy2, hc2, hem⟩
  simp [mkRoot, rootS, rootLoopW, rootLoopH, rootLoopC1, rootLoopC2,
    rootLoopX2, rootLoopY2, rootLoopY5, hx2, hy2, hc2]



/--
The paired path object retains the exact sibling/weight sequences from the
wide contexts. This lets us reuse the two wide-head lineage theorems to build
post-strip boxes along the interiors of both source spines.

The only external box input is the parent's BoxAt when the left-spine head
is a non-root right child: BoxAt' at that right child is then supplied by
boxAt'_right_child. The right-spine head is always boxed for free when it
is a left child.
-/

theorem weightedRunSpinePaths_boxFamilies
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hn6 : 1000000 ≤ n) (hInv : WeightedRunInvariant n N) :
    (∀ j, j ≤ P.leftLength →
      BoxAt' n (postStrip n (P.leftNodes j))) ∧
    (∀ j, j ≤ P.rightLength →
      BoxAt n (postStrip n (P.rightNodes j))) := by
  have hLeftHeadBox : BoxAt' n (postStrip n (P.leftNodes 0)) := by
    rcases P.leftHead with hRoot | ⟨P0, L0, w0, hP, hPI, hp0, hq0, hD, hParentBox⟩
    · exact (rootDataWide_postStrip_boxFamilies n (P.leftNodes 0) hRoot).1
    · have hbox := boxAt'_right_child n C (by omega : 0 < n)
        P0 L0 (P.leftNodes 0) w0 hP hp0 hParentBox
      exact (boxAt'_postStrip n (P.leftNodes 0)
        (P.leftSpine.hpos 0 (by omega))).2 hbox
  have hRightHeadBox : BoxAt n (postStrip n (P.rightNodes 0)) := by
    rcases P.rightHead with hRoot | ⟨P0, R0, w0, hP, hPI, hp0, hq0, hD⟩
    · exact (rootDataWide_postStrip_boxFamilies n (P.rightNodes 0) hRoot).2
    · exact (boxAt_left_child n C P0 (P.rightNodes 0) R0 w0 hP).2
  constructor
  · intro j hj
    by_cases hjend : j = P.leftLength
    · subst j
      rw [← P.leftIndex_eq_length, P.leftNode_eq]
      exact (weightedBoxAt'_postStrip n N
        (Nat.succ_le_of_lt hInv.hh)).2 hInv.hBox'
    · by_cases hj0 : j = 0
      · subst j
        exact hLeftHeadBox
      · have hjlt : j < P.leftLength := by omega
        have hg : gOf n (P.leftNodes j) ≤ 0 := by
          have hAll := leftHead_g_wide n C hn6 (P.leftNodes 0)
            (leftHeadWideG_to n C (P.leftNodes 0)
              (leftHeadWideBoxG_to n C (P.leftNodes 0) P.leftHead))
            P.leftNodes P.leftSiblings P.leftWeights j rfl
            (fun i hi => P.leftStep i (lt_trans hi hjlt))
            (by
              intro i hi1 hij
              exact P.leftWide i hi1 (lt_of_le_of_lt hij hjlt))
          exact hAll j (by omega) le_rfl
        exact boxAt'_post_of_g n (P.leftNodes j)
          (P.leftSpine.hp j hj) (P.leftSpine.hpos j hj) hg
  · intro j hj
    by_cases hjend : j = P.rightLength
    · subst j
      rw [← P.rightIndex_eq_length, P.rightNode_eq]
      exact (weightedBoxAt_postStrip n N
        (Nat.succ_le_of_lt hInv.hw)).2 hInv.hBox
    · by_cases hj0 : j = 0
      · subst j
        exact hRightHeadBox
      · have hjlt : j < P.rightLength := by omega
        have hgw : gwOf n (P.rightNodes j) ≤ 0 := by
          have hAll := rightHead_gw_wide n C hn6 (P.rightNodes 0)
            (rightHeadWideG_to n C (P.rightNodes 0) P.rightHead)
            P.rightNodes P.rightSiblings P.rightWeights j rfl
            (fun i hi => P.rightStep i (lt_trans hi hjlt))
            (by
              intro i hi1 hij
              exact P.rightWide i hi1 (lt_of_le_of_lt hij hjlt))
          exact hAll j (by omega) le_rfl
        exact boxAt_post_of_gw n P.rightNodes P.rightLength P.rightSpine
          j (by omega) hgw



/--
Branch-indexed wide certificate induction. Recursive calls are made only
for branch children; leaf children are certified directly from inherited
boundary data. The external selected-spine provider is therefore requested only
at a branch where the row or column strip fires. No provider is needed for
the root leaf or for a no-strip branch.
-/
theorem weightedRunCertificate_of_spineDataWideBoxG
    (n C : ℕ) (hC : C = 10) (hn : 0 < n)
    (hn6 : 1000000 ≤ n) :
    ∀ (fuel : ℕ) (N : Node),
      WeightedRunFuelBound n C fuel N →
      (∃ w L R, step n C N = .branch w L R) →
      (∀ M (hL : LCtxWideBoxG n C 0 M) (hR : RCtxWideG n C 0 M),
        (∃ w L R, step n C M = .branch w L R) →
        (M.H M.w 1 ≤ (n : ℤ) ∨
          (strip1 n M).H 1 (strip1 n M).h ≤ (n : ℤ)) →
        WeightedRunSelectedSpineData n C M
          (weightedRunSpinePaths_of_ctxWideG n C M hL hR)) →
      LCtxWideBoxG n C 0 N → RCtxWideG n C 0 N →
      WeightedRunCertificate n C (fuel + 1) N := by
  intro fuel
  induction fuel with
  | zero =>
      intro N hFuel hBranch hData hL hR
      rcases hFuel with ⟨k, cost, hLeaf⟩
      rcases hBranch with ⟨w, L, R, hBranch⟩
      rw [hLeaf] at hBranch
      cases hBranch
  | succ fuel ih =>
      intro N hFuel hBranch hData hL hR
      rcases hBranch with ⟨w, L, R, hs⟩
      simp [WeightedRunFuelBound, hs] at hFuel
      have hLbase := lctxWideBoxG_to n C 0 N hL
      have hD := lctxWideG_D n C 0 N hLbase
      have hd := step_branch_dims n C N L R w hs
      rw [hC] at hd
      have hw11 : 11 ≤ N.w := by
        have hpost := postStrip_w_le n N
        omega
      have hh11 : 11 ≤ N.h := by
        have hpost := postStrip_h_le n N
        omega
      have hInv :=
        weightedRunInvariant_of_ctxWideG_of_wideEndpoint
          n C N hL hR hn6 hw11 hh11
      have hLctx1 := lctxWideBoxG_extend n C N L R w hs hw11 hL
      have hRctx1 := rctxWideG_extend n C N L R w hs hh11 hR
      have hRctxL : RCtxWideG n C 0 L :=
        rctxWideG_head n C L
          (Or.inr ⟨N, R, w, hs, hInv.hInv, hInv.hp, hInv.hq, hD⟩)
      have hParentBox : BoxAt n (postStrip n N) :=
        (weightedBoxAt_postStrip n N
          (Nat.succ_le_of_lt hInv.hw)).2 hInv.hBox
      have hLctxR : LCtxWideBoxG n C 0 R :=
        lctxWideBoxG_head n C R
          (Or.inr ⟨N, L, w, hs, hInv.hInv, hInv.hp, hInv.hq, hD,
            hParentBox⟩)
      have hChildInv :=
        weightedRunInvariant_children_of_branch_contexts
          n C N L R w hn6 hInv hs hLctx1 hRctx1
      let P := weightedRunSpinePaths_of_ctxWideG n C N hL hR
      have hBoxes :=
        weightedRunSpinePaths_boxFamilies_of_wideEndpoint
          n C N P hn6 hw11 hh11
      have hTop :
          (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h := by
        by_cases hColumn :
            (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ)
        · have hSelected :=
            hData N hL hR ⟨w, L, R, hs⟩ (Or.inr hColumn)
          have hFireColumn : FireCol n N := hColumn
          rcases hSelected.leftHKA hFireColumn with hHKA | ⟨-, hZeroTop⟩
          · exact weightedRun_postStripTopCorner_of_leftSpine_fireBounds
              n N P.leftNodes P.leftLength P.leftIndex
              P.leftSpine P.leftNode_eq P.leftIndex_le hFireColumn
              hSelected.leftEps hSelected.leftOffset hBoxes.1
              hHKA.1 hHKA.2 hn
          · exact hZeroTop
        · exact weightedPostStrip_topOutside_of_noColumnStrip n N hColumn
      have hRightBase :
          (n : ℤ) < (postStrip n N).H (postStrip n N).w 1 := by
        by_cases hRow : N.H N.w 1 ≤ (n : ℤ)
        · have hSelected :=
            hData N hL hR ⟨w, L, R, hs⟩ (Or.inl hRow)
          have hFireRow : FireRow n N := hRow
          rcases hSelected.rightHKA hFireRow with hHKA | ⟨-, hZeroRight⟩
          · exact weightedRun_postStripRightCorner_of_rightSpine_fireBounds
              n N P.rightNodes P.rightLength P.rightIndex
              P.rightSpine P.rightNode_eq P.rightIndex_le hFireRow
              hSelected.rightEps hSelected.rightOffset hBoxes.2
              hHKA.1 hHKA.2 hn
          · exact hZeroRight
        · exact weightedPostStrip_rightOutside_of_noRowStrip n N
            (Nat.succ_le_of_lt hInv.hw) hRow
      rcases step_branch_splitCoordinates n C N L R w hs with
        ⟨u4, v4, v5, hu4, hv4, hv5, -, -, hu4raw, hV4, hV5⟩
      have hChildBounds :=
        weightedRunBranch_postStripMixedChildBoundaries_of_step
          n C N L R w u4 v4 v5 hs hu4 hv4 hv5 hu4raw hV4 hV5
          (by simpa [postStrip_F] using hInv.hp)
          (postStrip_inv n N hInv.hInv)
          ((weightedBoxAt_postStrip n N
            (Nat.succ_le_of_lt hInv.hw)).2 hInv.hBox)
          ((weightedBoxAt'_postStrip n N
            (Nat.succ_le_of_lt hInv.hh)).2 hInv.hBox')
          hTop hRightBase
      have hChildPreBounds :=
        weightedRunBranch_preStripMixedChildBoundaries_of_invariant_and_corners
          n C N L R w hInv hs hTop hRightBase
      have hChildBasicInv :=
        step_branch_inv n C N L R w hs hInv.hInv hInv.hp
      have hChildBasicPQ :=
        step_branch_pq n C N L R w hs hInv.hp hInv.hq
      rcases hChildBasicPQ with ⟨⟨hpL, hqL⟩, ⟨hpR, hqR⟩⟩
      have hChildPos := step_branch_pos n C N L R w hs
      have hLeft : WeightedRunCertificate n C (fuel + 1) L := by
        rcases hsL : step n C L with ⟨kL, workL⟩ | ⟨wL, LL, LR⟩
        · by_cases hLwide : 11 ≤ L.w
          · exact weightedRunCertificate_leaf_of_inheritedBoundaries
              n C fuel L (hChildInv.1 hLwide) ⟨kL, workL, hsL⟩
              (Or.inr hChildBounds.1) (Or.inl hChildBounds.2.1)
          · have hLsmall : L.w ≤ C := by omega
            exact WeightedRunCertificate.narrowLeftLeaf
              hpL hqL hChildBasicInv.1 hChildPos.1 hChildPos.2.1 hLsmall
              ⟨kL, workL, hsL⟩ hChildPreBounds.1 hChildPreBounds.2.1
        · exact ih L hFuel.1 ⟨wL, LL, LR, hsL⟩ hData
            (lctxWideBoxG_mono n C L hLctx1) hRctxL
      have hRight : WeightedRunCertificate n C (fuel + 1) R := by
        rcases hsR : step n C R with ⟨kR, workR⟩ | ⟨wR, RL, RR⟩
        · by_cases hRwide : 11 ≤ R.h
          · exact weightedRunCertificate_leaf_of_inheritedBoundaries
              n C fuel R (hChildInv.2 hRwide) ⟨kR, workR, hsR⟩
              (Or.inr hChildBounds.2.2.1) (Or.inr hChildBounds.2.2.2)
          · have hRsmall : R.h ≤ C := by omega
            exact WeightedRunCertificate.narrowRightLeaf
              hpR hqR hChildBasicInv.2 hChildPos.2.2.1 hChildPos.2.2.2 hRsmall
              ⟨kR, workR, hsR⟩
              hChildPreBounds.2.2.1 hChildPreBounds.2.2.2
        · exact ih R hFuel.2 ⟨wR, RL, RR, hsR⟩ hData hLctxR
            (rctxWideG_mono n C R hRctx1)
      rcases step_branch_splitCoordinates n C N L R w hs with
        ⟨u4, v4, v5, hu4, hv4, hv5, hv6h, hu7w, hu4raw, hV4, hV5⟩
      have hPostInv : OffInv n (postStrip n N) :=
        postStrip_inv n N hInv.hInv
      have hPostBox : BoxAt n (postStrip n N) :=
        (weightedBoxAt_postStrip n N
          (Nat.succ_le_of_lt hInv.hw)).2 hInv.hBox
      have hPostBox' : BoxAt' n (postStrip n N) :=
        (weightedBoxAt'_postStrip n N
          (Nat.succ_le_of_lt hInv.hh)).2 hInv.hBox'
      have hGeom :=
        weightedRegionSpec_branch_eq_children_of_shifted_tangent
          n (postStrip n N) u4 v4 v5
          hu4 hv4 hv5 hv6h hu7w hu4raw hV4 hV5
          (by simpa [postStrip_F] using hInv.hp)
          (by simpa [postStrip_F] using hInv.hq)
          hPostInv hPostBox hPostBox' hTop hRightBase
      exact WeightedRunCertificate.branch L R hInv ⟨w, hs⟩
        u4 v4 v5 hu4raw hV4 hV5 hGeom hLeft hRight

/--
Root-level wrapper for the box-enriched wide induction. The selected-spine
provider is conditional: it is requested only at a branching node where
the row or column strip fires. The root-leaf case is handled directly from
RootDataWide, and no-strip branches use their boundary-only construction.
-/
theorem weightedRunCertificate_of_rootDataWide_boxSpineData
  (n : ℕ) (N : Node) (hn : 0 < n)
  (hRoot : RootDataWide n N)
  (hData : ∀ M (hL : LCtxWideBoxG n 10 0 M)
      (hR : RCtxWideG n 10 0 M),
    (∃ w L R, step n 10 M = .branch w L R) →
    (M.H M.w 1 ≤ (n : ℤ) ∨
      (strip1 n M).H 1 (strip1 n M).h ≤ (n : ℤ)) →
    WeightedRunSelectedSpineData n 10 M
      (weightedRunSpinePaths_of_ctxWideG n 10 M hL hR)) :
  WeightedRunCertificate n 10 (Nat.sqrt n) N := by
  have hn6 : 1000000 ≤ n := by
    obtain ⟨s, wr, h, c1, c2, Y5, X2, Y2, t, hs, ht20000, ht3,
      hst, hX2, hX2pos, hY2, hY5, hC1, hC2, hW, hH, hw0, hh0, hsn, hN⟩ := hRoot
    have htR : (20000 : ℝ) ≤ t := by exact_mod_cast ht20000
    have htCube : (20000 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) htR 3
    have hnR : (1000000 : ℝ) ≤ (n : ℝ) := by
      rw [ht3]
      nlinarith [htCube]
    exact_mod_cast hnR
  have hBudget := rootDataWide_dimension_sum_le_sqrt n N hRoot
  have hFuel :
      WeightedRunFuelBound n 10 (N.w + N.h + 1) N :=
    weightedRunFuelBound_of_dimensions n 10 N
  have hL : LCtxWideBoxG n 10 0 N :=
    lctxWideBoxG_head n 10 N (Or.inl hRoot)
  have hR : RCtxWideG n 10 0 N :=
    rctxWideG_head n 10 N (Or.inl hRoot)
  have hCertSmall :
      WeightedRunCertificate n 10 (N.w + N.h + 2) N := by
    change WeightedRunCertificate n 10
      ((N.w + N.h + 1) + 1) N
    rcases hstep : step n 10 N with ⟨k, cost⟩ | ⟨w, L, R⟩
    · exact weightedRunCertificate_leaf_of_nodeData
        n 10 (N.w + N.h + 1) N
        (weightedRunNodeData_of_rootDataWide n 10 N hRoot)
        hn ⟨k, cost, hstep⟩
    · exact weightedRunCertificate_of_spineDataWideBoxG
        n 10 rfl hn hn6 (N.w + N.h + 1) N hFuel
        ⟨w, L, R, hstep⟩ hData hL hR
  exact weightedRunCertificate_mono n 10
    (N.w + N.h + 2) (Nat.sqrt n) N (by omega) hCertSmall


/-!
## Spine-local curvature adapters

The head-curvature estimates are not needed afresh at every interior index.
On a left spine, every node after the head is a left child of the preceding
branch, so the standard left-child curvature theorem applies directly.
On a right spine, the corresponding right-child estimate applies whenever
one of the current branch's two distinguished child directions is wide.
These adapters isolate the actual head and terminal-edge obligations for the
later HKA construction.
-/

/-- Every non-head branching node on a left source spine has the standard
2/5 parent-curvature bound. -/
theorem weightedRunSpinePaths_leftInteriorCurvature
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hn6 : 1000000 ≤ n) :
    ∀ j, 1 ≤ j → j < P.leftLength →
      ((P.leftNodes j).F.D : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt
          ((n : ℝ) / (P.leftNodes j).F.D) := by
  intro j hj1 hjlt
  have hprev : j - 1 < P.leftLength := by omega
  have hParentStep := P.leftStep (j - 1) hprev
  have hCurrentStep := P.leftStep j hjlt
  have hParentStep' :
      step n 10 (P.leftNodes (j - 1)) =
        .branch (P.leftWeights (j - 1))
          (P.leftNodes j) (P.leftSiblings (j - 1)) := by
    simpa [hC, Nat.sub_add_cancel (by omega : 1 ≤ j)] using hParentStep
  have hCurrentStep' :
      step n 10 (P.leftNodes j) =
        .branch (P.leftWeights j)
          (P.leftNodes (j + 1)) (P.leftSiblings j) := by
    simpa [hC] using hCurrentStep
  have hInv := P.leftSpine.inv (j - 1) (by omega)
  have hp := P.leftSpine.hp (j - 1) (by omega)
  exact left_child_curvature_of_branch n
    (P.leftNodes (j - 1)) (P.leftNodes j) (P.leftSiblings (j - 1))
    (P.leftWeights (j - 1)) hParentStep' hInv hp hn6
    (P.leftWeights j) (P.leftNodes (j + 1)) (P.leftSiblings j)
    hCurrentStep'

/-- The first node of a right source spine has 2/5 curvature: it is either
a wide root, or a left child of the parent recorded in its head data. -/
theorem weightedRunSpinePaths_rightHeadCurvature
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hn6 : 1000000 ≤ n)
    (hLength : 0 < P.rightLength) :
    ((P.rightNodes 0).F.D : ℝ) ≤
      (2 / 5 : ℝ) * Real.sqrt
        ((n : ℝ) / (P.rightNodes 0).F.D) := by
  rcases P.rightHead with hRoot | ⟨PP, R0, w0, hPP, hPPinv, hpp, hqpp, hD⟩
  · exact rootDataWide_curvature n (P.rightNodes 0) hRoot
  · have hPP' : step n 10 PP =
        .branch w0 (P.rightNodes 0) R0 := by
      simpa [hC] using hPP
    have hCurrent := P.rightStep 0 (by omega)
    have hCurrent' :
        step n 10 (P.rightNodes 0) =
          .branch (P.rightWeights 0)
            (P.rightSiblings 0) (P.rightNodes 1) := by
      simpa [hC] using hCurrent
    exact left_child_curvature_of_branch n PP (P.rightNodes 0) R0
      w0 hPP' hPPinv hpp hn6
      (P.rightWeights 0) (P.rightSiblings 0) (P.rightNodes 1) hCurrent'

/-- Interior right-spine curvature, with the precise wide-child alternative
exposed as an input. The endpoint case is intentionally not inferred from
the path's interior-wide field. -/
theorem weightedRunSpinePaths_rightInteriorCurvature
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBoxes : ∀ j, j ≤ P.rightLength →
      BoxAt n (postStrip n (P.rightNodes j)))
    (hWide : ∀ j, 1 ≤ j → j < P.rightLength →
      11 ≤ (P.rightSiblings j).w ∨ 11 ≤ (P.rightNodes (j + 1)).h) :
    ∀ j, 1 ≤ j → j < P.rightLength →
      ((P.rightNodes j).F.D : ℝ) ≤
        (5 / 12 : ℝ) * Real.sqrt
          ((n : ℝ) / (P.rightNodes j).F.D) := by
  intro j hj1 hjlt
  have hprev : j - 1 < P.rightLength := by omega
  have hParentStep := P.rightStep (j - 1) hprev
  have hCurrentStep := P.rightStep j hjlt
  have hParentStep' :
      step n 10 (P.rightNodes (j - 1)) =
        .branch (P.rightWeights (j - 1))
          (P.rightSiblings (j - 1)) (P.rightNodes j) := by
    simpa [hC, Nat.sub_add_cancel (by omega : 1 ≤ j)] using hParentStep
  have hCurrentStep' :
      step n 10 (P.rightNodes j) =
        .branch (P.rightWeights j)
          (P.rightSiblings j) (P.rightNodes (j + 1)) := by
    simpa [hC] using hCurrentStep
  have hInv := P.rightSpine.inv (j - 1) (by omega)
  have hq := P.rightSpine.hq (j - 1) (by omega)
  have hStart := rightHeadWideG_spine_start n C (P.rightNodes 0) P.rightHead
  have hp := lt_of_lt_of_le hStart.2.1
    (right_p_ge n P.rightNodes P.rightSpine (j - 1) (by omega))
  exact right_parent_curvature_of_wide_child n
    (P.rightNodes (j - 1)) (P.rightSiblings (j - 1))
    (P.rightNodes j) (P.rightSiblings j) (P.rightNodes (j + 1))
    (P.rightWeights (j - 1)) (P.rightWeights j)
    hParentStep' hCurrentStep' hInv hp hq
    (hBoxes j (by omega)) (hWide j hj1 hjlt) hBig



/-- The non-root left-spine head has standard curvature as soon as the
first left child is an interior-wide node. Root heads need no such condition. -/
theorem weightedRunSpinePaths_leftHeadCurvature_of_twoSteps
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hn6 : 1000000 ≤ n)
    (hLength : 2 ≤ P.leftLength) :
    ((P.leftNodes 0).F.D : ℝ) ≤
      (2 / 5 : ℝ) * Real.sqrt
        ((n : ℝ) / (P.leftNodes 0).F.D) := by
  rcases P.leftHead with hRoot | ⟨PP, L0, w0, hPP, hPPinv, hpp, hqpp, hD, hBox⟩
  · exact rootDataWide_curvature n (P.leftNodes 0) hRoot
  · have hPP' : step n 10 PP =
        .branch w0 L0 (P.leftNodes 0) := by
      simpa [hC] using hPP
    have hCurrent := P.leftStep 0 (by omega)
    have hCurrent' :
        step n 10 (P.leftNodes 0) =
          .branch (P.leftWeights 0)
            (P.leftNodes 1) (P.leftSiblings 0) := by
      simpa [hC] using hCurrent
    have hWide : 11 ≤ (P.leftNodes 1).w :=
      P.leftWide 1 (by omega) (by omega)
    have hInvHead : OffInv n (P.leftNodes 0) :=
      (step_branch_inv n 10 PP L0 (P.leftNodes 0) w0 hPP' hPPinv hpp).2
    have hpHead : 0 < (P.leftNodes 0).F.p := by
      have hF := (step_branch_F n 10 PP L0 (P.leftNodes 0) w0 hPP').2
      rw [hF, Farey.rightChild_p]
      exact lt_of_lt_of_le hpp PP.F.p_lt_D.le
    exact left_head_curvature_of_right_parent n PP L0
      (P.leftNodes 0) (P.leftNodes 1) (P.leftSiblings 0)
      w0 (P.leftWeights 0) hPP' hCurrent' hInvHead hpHead hn6 hWide

/--
A branching endpoint is wide in both rectangle directions. This is the
same dimension fact used by the recursive certificate induction, isolated
here so the spine-boundary adapters can consume it directly.
-/
private theorem weightedRunSpinePaths_branchNode_dims
    (n : ℕ) (N L R : Node) (k : ℕ)
    (hstep : step n 10 N = .branch k L R) :
    11 ≤ N.w ∧ 11 ≤ N.h := by
  have hd := step_branch_dims n 10 N L R k hstep
  have hpostW := postStrip_w_le n N
  have hpostH := postStrip_h_le n N
  constructor <;> omega

/--
For a positive-length left path, the head curvature is available whenever
its endpoint has width at least eleven. Only the one-edge case uses this
endpoint-width input; longer paths use the existing interior-wide estimate.
-/
theorem weightedRunSpinePaths_leftHeadCurvature_of_endpointWide
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hn6 : 1000000 ≤ n)
    (hLength : 0 < P.leftLength)
    (hEndWide : 11 ≤ (P.leftNodes P.leftLength).w) :
    ((P.leftNodes 0).F.D : ℝ) ≤
      (2 / 5 : ℝ) * Real.sqrt
        ((n : ℝ) / (P.leftNodes 0).F.D) := by
  by_cases hTwo : 2 ≤ P.leftLength
  · exact weightedRunSpinePaths_leftHeadCurvature_of_twoSteps
      n C N P hC hn6 hTwo
  · have hOne : P.leftLength = 1 := by omega
    rcases P.leftHead with hRoot | ⟨PP, L0, w0, hPP, hPPinv, hpp, hqpp, hD, hBox⟩
    · exact rootDataWide_curvature n (P.leftNodes 0) hRoot
    · have hWide : 11 ≤ (P.leftNodes 1).w := by
        simpa [hOne] using hEndWide
      have hPP' : step n 10 PP =
          .branch w0 L0 (P.leftNodes 0) := by
        simpa [hC] using hPP
      have hCurrent := P.leftStep 0 (by omega)
      have hCurrent' :
          step n 10 (P.leftNodes 0) =
            .branch (P.leftWeights 0)
              (P.leftNodes 1) (P.leftSiblings 0) := by
        simpa [hC] using hCurrent
      have hInvHead : OffInv n (P.leftNodes 0) :=
        (step_branch_inv n 10 PP L0 (P.leftNodes 0) w0
          hPP' hPPinv hpp).2
      have hpHead : 0 < (P.leftNodes 0).F.p := by
        have hF := (step_branch_F n 10 PP L0 (P.leftNodes 0) w0 hPP').2
        rw [hF, Farey.rightChild_p]
        exact lt_of_lt_of_le hpp PP.F.p_lt_D.le
      exact left_head_curvature_of_right_parent n PP L0
        (P.leftNodes 0) (P.leftNodes 1) (P.leftSiblings 0)
        w0 (P.leftWeights 0) hPP' hCurrent' hInvHead hpHead hn6 hWide


/--
A fallback endpoint is wide in both original rectangle directions: the
fallback test gives post-strip dimensions greater than ten, and stripping
never increases either dimension.
-/
private theorem weightedRunSpinePaths_fallbackNode_dims
    (n : ℕ) (N : Node) (r : FallbackReason) (w : ℕ)
    (hstep : step n 10 N = .leaf (.fallback r) w) :
    11 ≤ N.w ∧ 11 ≤ N.h := by
  have hf := step_fallback n 10 N r w hstep
  have hpostW := postStrip_w_le n N
  have hpostH := postStrip_h_le n N
  constructor <;> omega

/-- A fallback endpoint supplies the endpoint-width input for left-head curvature. -/
theorem weightedRunSpinePaths_leftHeadCurvature_of_fallback
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hn6 : 1000000 ≤ n)
    (hLength : 0 < P.leftLength)
    (hFallback : ∃ r w, step n 10 N = .leaf (.fallback r) w) :
    ((P.leftNodes 0).F.D : ℝ) ≤
      (2 / 5 : ℝ) * Real.sqrt
        ((n : ℝ) / (P.leftNodes 0).F.D) := by
  have hEnd : P.leftNodes P.leftLength = N := by
    rw [← P.leftIndex_eq_length]
    exact P.leftNode_eq
  rcases hFallback with ⟨r, w, hNFallback⟩
  have hNFallback :
      step n 10 (P.leftNodes P.leftLength) = .leaf (.fallback r) w := by
    rw [hEnd]
    exact hNFallback
  have hEndWide : 11 ≤ (P.leftNodes P.leftLength).w :=
    (weightedRunSpinePaths_fallbackNode_dims n
      (P.leftNodes P.leftLength) r w hNFallback).1
  exact weightedRunSpinePaths_leftHeadCurvature_of_endpointWide
    n C N P hC hn6 hLength hEndWide

/-- A branching endpoint supplies the endpoint-width input for left-head curvature. -/
theorem weightedRunSpinePaths_leftHeadCurvature_of_branch
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hn6 : 1000000 ≤ n)
    (hLength : 0 < P.leftLength)
    (hBranch : ∃ k L R, step n 10 N = .branch k L R) :
    ((P.leftNodes 0).F.D : ℝ) ≤
      (2 / 5 : ℝ) * Real.sqrt
        ((n : ℝ) / (P.leftNodes 0).F.D) := by
  have hEnd : P.leftNodes P.leftLength = N := by
    rw [← P.leftIndex_eq_length]
    exact P.leftNode_eq
  rcases hBranch with ⟨k, L, R, hNBranch⟩
  have hNBranch' :
      step n 10 (P.leftNodes P.leftLength) = .branch k L R := by
    rw [hEnd]
    exact hNBranch
  have hEndWide : 11 ≤ (P.leftNodes P.leftLength).w :=
    (weightedRunSpinePaths_branchNode_dims n
      (P.leftNodes P.leftLength) L R k hNBranch').1
  exact weightedRunSpinePaths_leftHeadCurvature_of_endpointWide
    n C N P hC hn6 hLength hEndWide

/-- The right-spine interior adapter needs a wide child only at its final
edge: all earlier edges have an interior-wide right child by construction. -/
theorem weightedRunSpinePaths_rightInteriorCurvature_of_lastWide
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBoxes : ∀ j, j ≤ P.rightLength →
      BoxAt n (postStrip n (P.rightNodes j)))
    (hLast : 1 < P.rightLength →
      (11 ≤ (P.rightSiblings (P.rightLength - 1)).w ∨
        11 ≤ (P.rightNodes P.rightLength).h)) :
    ∀ j, 1 ≤ j → j < P.rightLength →
      ((P.rightNodes j).F.D : ℝ) ≤
        (5 / 12 : ℝ) * Real.sqrt
          ((n : ℝ) / (P.rightNodes j).F.D) := by
  have hWide : ∀ j, 1 ≤ j → j < P.rightLength →
      11 ≤ (P.rightSiblings j).w ∨
        11 ≤ (P.rightNodes (j + 1)).h := by
    intro j hj1 hjlt
    by_cases hnext : j + 1 < P.rightLength
    · exact Or.inr (P.rightWide (j + 1) (by omega) hnext)
    · have hEq : j + 1 = P.rightLength := by omega
      have hLen : 1 < P.rightLength := by omega
      have hLast' := hLast hLen
      rcases hLast' with hSibling | hEndpoint
      · have hj : j = P.rightLength - 1 := by omega
        rw [hj]
        exact Or.inl hSibling
      · rw [hEq]
        exact Or.inr hEndpoint
  exact weightedRunSpinePaths_rightInteriorCurvature
    n C N P hC hBig hBoxes hWide

/--
If the current endpoint has height at least eleven, it supplies the
terminal-edge alternative in the right-spine curvature argument.
-/
theorem weightedRunSpinePaths_rightInteriorCurvature_of_endpointWide
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBoxes : ∀ j, j ≤ P.rightLength →
      BoxAt n (postStrip n (P.rightNodes j)))
    (hEndWide : 11 ≤ (P.rightNodes P.rightLength).h) :
    ∀ j, 1 ≤ j → j < P.rightLength →
      ((P.rightNodes j).F.D : ℝ) ≤
        (5 / 12 : ℝ) * Real.sqrt
          ((n : ℝ) / (P.rightNodes j).F.D) := by
  have hLast : 1 < P.rightLength →
      (11 ≤ (P.rightSiblings (P.rightLength - 1)).w ∨
        11 ≤ (P.rightNodes P.rightLength).h) := by
    intro _
    exact Or.inr hEndWide
  exact weightedRunSpinePaths_rightInteriorCurvature_of_lastWide
    n C N P hC hBig hBoxes hLast


/-- A fallback endpoint supplies the endpoint-height input for right-spine curvature. -/
theorem weightedRunSpinePaths_rightInteriorCurvature_of_fallback
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBoxes : ∀ j, j ≤ P.rightLength →
      BoxAt n (postStrip n (P.rightNodes j)))
    (hFallback : ∃ r w, step n 10 N = .leaf (.fallback r) w) :
    ∀ j, 1 ≤ j → j < P.rightLength →
      ((P.rightNodes j).F.D : ℝ) ≤
        (5 / 12 : ℝ) * Real.sqrt
          ((n : ℝ) / (P.rightNodes j).F.D) := by
  have hEnd : P.rightNodes P.rightLength = N := by
    rw [← P.rightIndex_eq_length]
    exact P.rightNode_eq
  rcases hFallback with ⟨r, w, hNFallback⟩
  have hNFallback :
      step n 10 (P.rightNodes P.rightLength) = .leaf (.fallback r) w := by
    rw [hEnd]
    exact hNFallback
  have hEndWide : 11 ≤ (P.rightNodes P.rightLength).h :=
    (weightedRunSpinePaths_fallbackNode_dims n
      (P.rightNodes P.rightLength) r w hNFallback).2
  exact weightedRunSpinePaths_rightInteriorCurvature_of_endpointWide
    n C N P hC hBig hBoxes hEndWide

/-- A branching endpoint supplies the endpoint-height input for right-spine curvature. -/
theorem weightedRunSpinePaths_rightInteriorCurvature_of_endpointBranch
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBoxes : ∀ j, j ≤ P.rightLength →
      BoxAt n (postStrip n (P.rightNodes j)))
    (hBranch : ∃ k L R, step n 10 N = .branch k L R) :
    ∀ j, 1 ≤ j → j < P.rightLength →
      ((P.rightNodes j).F.D : ℝ) ≤
        (5 / 12 : ℝ) * Real.sqrt
          ((n : ℝ) / (P.rightNodes j).F.D) := by
  have hEnd : P.rightNodes P.rightLength = N := by
    rw [← P.rightIndex_eq_length]
    exact P.rightNode_eq
  rcases hBranch with ⟨k, L, R, hNBranch⟩
  have hNBranch' :
      step n 10 (P.rightNodes P.rightLength) = .branch k L R := by
    rw [hEnd]
    exact hNBranch
  have hEndWide : 11 ≤ (P.rightNodes P.rightLength).h :=
    (weightedRunSpinePaths_branchNode_dims n
      (P.rightNodes P.rightLength) L R k hNBranch').2
  exact weightedRunSpinePaths_rightInteriorCurvature_of_endpointWide
    n C N P hC hBig hBoxes hEndWide

/--
At a genuine branch endpoint, the two wide contexts supply all post-strip
boxes, and every strict parent on each source spine has the curvature bound
needed by the weighted HKA survival lemmas.  The left spine has the stronger
2/5 estimate; the right spine has the 5/12 estimate, with the head handled
separately from its interior.
-/
theorem weightedRunSpinePaths_branchEndpointGeometry
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hn6 : 1000000 ≤ n)
    (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBranch : ∃ k L R, step n 10 N = .branch k L R) :
    (∀ j, j ≤ P.leftLength →
      BoxAt' n (postStrip n (P.leftNodes j))) ∧
    (∀ j, j ≤ P.rightLength →
      BoxAt n (postStrip n (P.rightNodes j))) ∧
    (∀ j, j < P.leftLength →
      ((P.leftNodes j).F.D : ℝ) ≤
        (5 / 12 : ℝ) * Real.sqrt
          ((n : ℝ) / (P.leftNodes j).F.D)) ∧
    (∀ j, j < P.rightLength →
      ((P.rightNodes j).F.D : ℝ) ≤
        (5 / 12 : ℝ) * Real.sqrt
          ((n : ℝ) / (P.rightNodes j).F.D)) := by
  rcases hBranch with ⟨k, L, R, hNBranch⟩
  have hDims :=
    weightedRunSpinePaths_branchNode_dims n N L R k hNBranch
  have hBoxes :=
    weightedRunSpinePaths_boxFamilies_of_wideEndpoint
      n C N P hn6 hDims.1 hDims.2
  refine ⟨hBoxes.1, hBoxes.2, ?_, ?_⟩
  · intro j hj
    by_cases hj0 : j = 0
    · subst j
      have hLen : 0 < P.leftLength := by omega
      have hHead :=
        weightedRunSpinePaths_leftHeadCurvature_of_branch
          n C N P hC hn6 hLen ⟨k, L, R, hNBranch⟩
      exact curv_two_fifths_le_five_twelfths _ _
        (Real.sqrt_nonneg _) hHead
    · have hj1 : 1 ≤ j := by omega
      have hInterior :=
        weightedRunSpinePaths_leftInteriorCurvature
          n C N P hC hn6 j hj1 hj
      exact curv_two_fifths_le_five_twelfths _ _
        (Real.sqrt_nonneg _) hInterior
  · intro j hj
    by_cases hj0 : j = 0
    · subst j
      have hLen : 0 < P.rightLength := by omega
      have hHead :=
        weightedRunSpinePaths_rightHeadCurvature
          n C N P hC hn6 hLen
      exact curv_two_fifths_le_five_twelfths _ _
        (Real.sqrt_nonneg _) hHead
    · have hj1 : 1 ≤ j := by omega
      exact weightedRunSpinePaths_rightInteriorCurvature_of_endpointBranch
        n C N P hC hBig hBoxes.2
        ⟨k, L, R, hNBranch⟩ j hj1 hj


/--
Curvature at a branching endpoint whenever at least one child is itself a
branch. A positive left-spine length makes the endpoint a branching left
child, so the 2/5 estimate applies directly. Otherwise a positive
right-spine length makes it a branching right child, where the parent-box and
the wide recursive-child alternative give 5/12. If both source spines have
length zero, the right-head ancestry identifies the endpoint as a root or a
branching left child.
-/
theorem weightedRunSpinePaths_branchCurvature_of_childBranch
    (n C : ℕ) (N L R : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hn6 : 1000000 ≤ n)
    (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBranch : ∃ k, step n 10 N = .branch k L R)
    (hWideChild : 11 ≤ L.w ∨ 11 ≤ R.h) :
    (N.F.D : ℝ) ≤ (5 / 12 : ℝ) *
      Real.sqrt ((n : ℝ) / (N.F.D : ℝ)) := by
  rcases hBranch with ⟨k, hNBranch⟩
  by_cases hLeft : 0 < P.leftLength
  · let i := P.leftLength - 1
    have hi : i < P.leftLength := by
      dsimp [i]
      omega
    have hidx : i + 1 = P.leftLength := by
      dsimp [i]
      omega
    have hEnd : P.leftNodes P.leftLength = N := by
      rw [← P.leftIndex_eq_length]
      exact P.leftNode_eq
    have hParentStep :
        step n 10 (P.leftNodes i) =
          .branch (P.leftWeights i) N (P.leftSiblings i) := by
      simpa [hC, hidx, hEnd] using P.leftStep i hi
    have hCurv := left_child_curvature_of_branch n
      (P.leftNodes i) N (P.leftSiblings i) (P.leftWeights i)
      hParentStep (P.leftSpine.inv i (by omega))
      (P.leftSpine.hp i (by omega)) hn6 k L R hNBranch
    exact curv_two_fifths_le_five_twelfths _ _
      (Real.sqrt_nonneg _) hCurv
  · by_cases hRight : 0 < P.rightLength
    · let i := P.rightLength - 1
      have hi : i < P.rightLength := by
        dsimp [i]
        omega
      have hidx : i + 1 = P.rightLength := by
        dsimp [i]
        omega
      have hEnd : P.rightNodes P.rightLength = N := by
        rw [← P.rightIndex_eq_length]
        exact P.rightNode_eq
      have hParentStep :
          step n 10 (P.rightNodes i) =
            .branch (P.rightWeights i) (P.rightSiblings i) N := by
        simpa [hC, hidx, hEnd] using P.rightStep i hi
      have hDims : 11 ≤ N.w ∧ 11 ≤ N.h :=
        weightedRunSpinePaths_branchNode_dims n N L R k hNBranch
      have hBoxes :
          (∀ j, j ≤ P.leftLength →
            BoxAt' n (postStrip n (P.leftNodes j))) ∧
          (∀ j, j ≤ P.rightLength →
            BoxAt n (postStrip n (P.rightNodes j))) :=
        weightedRunSpinePaths_boxFamilies_of_wideEndpoint
          n C N P hn6 hDims.1 hDims.2
      have hBoxN : BoxAt n (postStrip n N) := by
        have h := hBoxes.2 P.rightLength le_rfl
        simpa [hEnd] using h
      have hpHead : 0 < (P.rightNodes 0).F.p := by
        rcases P.rightHead with hRoot |
            ⟨PP, R0, w0, hP, hPI, hpp, hqpp, hD⟩
        · exact (rootDataWide_basic n (P.rightNodes 0) hRoot).2.1
        · have hP' : step n 10 PP =
              .branch w0 (P.rightNodes 0) R0 := by
            simpa [hC] using hP
          have hF := (step_branch_F n 10 PP (P.rightNodes 0) R0 w0 hP').1
          rw [hF, Farey.leftChild_p]
          exact hpp
      have hpParent : 0 < (P.rightNodes i).F.p :=
        lt_of_lt_of_le hpHead
          (right_p_ge n P.rightNodes P.rightSpine i (by omega))
      exact right_parent_curvature_of_wide_child n
        (P.rightNodes i) (P.rightSiblings i) N L R
        (P.rightWeights i) k hParentStep hNBranch
        (P.rightSpine.inv i (by omega))
        hpParent
        (P.rightSpine.hq i (by omega))
        hBoxN hWideChild hBig
    · have hRightZero : P.rightLength = 0 := by omega
      have hEnd : P.rightNodes 0 = N := by
        have h := P.rightNode_eq
        rw [P.rightIndex_eq_length, hRightZero] at h
        exact h
      rcases P.rightHead with hRoot | ⟨PP, R0, w0, hPP, hPPinv, hpp, hqpp, _hD⟩
      · have hRoot' : RootDataWide n N := by
          simpa [hEnd] using hRoot
        exact curv_two_fifths_le_five_twelfths _ _
          (Real.sqrt_nonneg _)
          (rootDataWide_curvature n N hRoot')
      · have hParentStep :
            step n 10 PP = .branch w0 N R0 := by
          simpa [hC, hEnd] using hPP
        have hCurv := left_child_curvature_of_branch n
          PP N R0 w0 hParentStep hPPinv hpp hn6 k L R hNBranch
        exact curv_two_fifths_le_five_twelfths _ _
          (Real.sqrt_nonneg _) hCurv

private theorem weightedRun_farey_rightChild_injective {F G : Farey}
    (h : F.rightChild = G.rightChild) : F = G := by
  have ha1 : F.a1 + F.a2 = G.a1 + G.a2 := by
    simpa [Farey.rightChild] using congrArg Farey.a1 h
  have hb1 : F.b1 + F.b2 = G.b1 + G.b2 := by
    simpa [Farey.rightChild] using congrArg Farey.b1 h
  have ha2 : F.a2 = G.a2 := by
    simpa [Farey.rightChild] using congrArg Farey.a2 h
  have hb2 : F.b2 = G.b2 := by
    simpa [Farey.rightChild] using congrArg Farey.b2 h
  have ha1' : F.a1 = G.a1 := by omega
  have hb1' : F.b1 = G.b1 := by omega
  cases F with
  | mk a1 b1 a2 b2 hF =>
    cases G with
    | mk c1 d1 c2 d2 hG =>
      have h₁ : a1 = c1 := by simpa using ha1'
      have h₂ : b1 = d1 := by simpa using hb1'
      have h₃ : a2 = c2 := by simpa using ha2
      have h₄ : b2 = d2 := by simpa using hb2
      subst c1
      subst d1
      subst c2
      subst d2
      rfl

/--
If a child determinant has the 5/12 curvature bound, its parent determinant
has the same bound: the parent determinant is one of the child's p or q
coordinates, hence is no larger than the child's determinant.
-/
private theorem weightedRun_parentCurvature_of_childD
    (n Dpar Dchild : ℕ) (hDparPos : 0 < Dpar)
    (hDpar : Dpar ≤ Dchild)
    (hChild : (Dchild : ℝ) ≤
      (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (Dchild : ℝ))) :
    (Dpar : ℝ) ≤
      (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (Dpar : ℝ)) := by
  have hDparR : (0 : ℝ) < Dpar := by exact_mod_cast hDparPos
  have hDchildPos : 0 < Dchild := lt_of_lt_of_le hDparPos hDpar
  have hDchildR : (0 : ℝ) < Dchild := by exact_mod_cast hDchildPos
  have hDleR : (Dpar : ℝ) ≤ Dchild := by exact_mod_cast hDpar
  have hdiv : (n : ℝ) / (Dchild : ℝ) ≤
      (n : ℝ) / (Dpar : ℝ) :=
    div_le_div_of_nonneg_left (Nat.cast_nonneg n) hDparR hDleR
  have hsqrt := Real.sqrt_le_sqrt hdiv
  calc
    (Dpar : ℝ) ≤ (Dchild : ℝ) := hDleR
    _ ≤ (5 / 12 : ℝ) *
        Real.sqrt ((n : ℝ) / (Dchild : ℝ)) := hChild
    _ ≤ (5 / 12 : ℝ) *
        Real.sqrt ((n : ℝ) / (Dpar : ℝ)) :=
      mul_le_mul_of_nonneg_left hsqrt (by norm_num)

/--
The root epsilon and offset bounds, stated directly on the root node. This
keeps entry arguments independent of projections from the noncomputable
root-spine data constructor.
-/
private theorem weightedRun_rootDataWide_headEntries
    (n : ℕ) (N : Node) (hRoot : RootDataWide n N) :
    (eps1 n N ≤ 13 / 2 ∧ -3 < gOf n N) ∧
      (eps2 n N ≤ 13 / 2 ∧ -3 < gwOf n N) := by
  obtain ⟨s, w0, h, c1, c2, Y5, X2, Y2, t,
    hs, ht, ht3, hst, hX2, hX2pos, hY2, hY5, hC1, hC2,
    hW, hH, hw0, hh0, hsn, hN⟩ := hRoot
  subst N
  have he1 := root_eps1_le_of_rootSizeRootBox
    n s w0 h c1 c2 Y5 hs hsn hY5 hC1
  have hg1 := root_g_gt n s w0 h c1 c2 Y5 X2 Y2
    hs hY5 hH hC2
  have he2 := root_eps2_le_of_rootSizeRootBox
    n s w0 h c1 c2 X2 Y2 hs hsn hX2 hX2pos hY2 hC2
  have hg2 := root_gw_gt n s w0 h c1 c2 Y5 X2 Y2
    hs hX2 hX2pos hY2 hC1 hW
  exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩


/--
Entry epsilon and offset bounds for both selected source-spine heads at a
branch. Root heads use the root entry estimates. A non-root right-child head
uses its own head curvature when its left spine is nonempty; if that spine is
empty but the opposite right spine is nonempty, its parent is the last
strict right-spine node. A non-root left-child head is handled by the
left-child curvature theorem, since the head itself is a branch.
-/
theorem weightedRunSpinePaths_headEntryBounds_of_branch
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hn : 0 < n) (hn6 : 1000000 ≤ n)
    (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBranch : ∃ k L R, step n 10 N = .branch k L R) :
    (eps1 n (P.leftNodes 0) ≤ 13 / 2 ∧
      -3 < gOf n (P.leftNodes 0)) ∧
    (eps2 n (P.rightNodes 0) ≤ 13 / 2 ∧
      -3 < gwOf n (P.rightNodes 0)) := by
  have hLeftEntry : eps1 n (P.leftNodes 0) ≤ 13 / 2 ∧
      -3 < gOf n (P.leftNodes 0) := by
    rcases P.leftHead with hRoot |
        ⟨PP, L0, w0, hPP, hPInv, hPp, hPq, hPD, hPBox⟩
    · exact
        (weightedRun_rootDataWide_headEntries n (P.leftNodes 0) hRoot).1
    · by_cases hLeftPos : 0 < P.leftLength
      · have hHeadCurvature :=
          weightedRunSpinePaths_leftHeadCurvature_of_branch
            n C N P hC hn6 hLeftPos hBranch
        have hHeadCurvature' :
            ((P.leftNodes 0).F.D : ℝ) ≤
              (5 / 12 : ℝ) * Real.sqrt
                ((n : ℝ) / (P.leftNodes 0).F.D) :=
          curv_two_fifths_le_five_twelfths _ _
            (Real.sqrt_nonneg _) hHeadCurvature
        have hHeadF : (P.leftNodes 0).F = PP.F.rightChild :=
          (step_branch_F n C PP L0 (P.leftNodes 0) w0 hPP).2
        have hDParentEq : PP.F.D = (P.leftNodes 0).F.p := by
          rw [hHeadF]
          exact (Farey.rightChild_p PP.F).symm
        have hDParentLe : PP.F.D ≤ (P.leftNodes 0).F.D := by
          rw [hDParentEq]
          exact (P.leftNodes 0).F.p_lt_D.le
        have hParentCurvature :
            (PP.F.D : ℝ) ≤
              (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (PP.F.D : ℝ)) :=
          weightedRun_parentCurvature_of_childD n PP.F.D
            (P.leftNodes 0).F.D
            (lt_of_lt_of_le hPp PP.F.p_lt_D.le)
            hDParentLe hHeadCurvature'
        obtain ⟨u4s, v4s, v5s, hu4s, hv4s, hv5s,
            hDims, hRawS, hV4S, hV5S⟩ :=
          step_branch_splitCoordinates n C PP L0 (P.leftNodes 0) w0 hPP
        obtain ⟨v5, hV5, hRaw, hHeadEq, hBound⟩ :=
          step_branch_R_le n C PP L0 (P.leftNodes 0) w0 hPP
        have hu4eq : u4s = u4of n (postStrip n PP) := by omega
        have hu4 : 0 < u4of n (postStrip n PP) := by
          rw [← hu4eq]
          exact hu4s
        have hPostInv : OffInv n (postStrip n PP) :=
          postStrip_inv n PP hPInv
        have hpPost : 0 < (postStrip n PP).F.p := by
          rw [postStrip_F]
          exact hPp
        have hParentCurvaturePost :
            ((postStrip n PP).F.D : ℝ) ≤
              (5 / 12 : ℝ) * Real.sqrt
                ((n : ℝ) / (postStrip n PP).F.D) := by
          simpa only [postStrip_F] using hParentCurvature
        have hEntry := rightStart_weightedEntryBounds n hn
          (postStrip n PP) hPostInv hpPost
          (u4of n (postStrip n PP)) v5 hu4 hRaw hV5
          hParentCurvaturePost
        rw [hHeadEq]
        exact hEntry
      · have hLeftZero : P.leftLength = 0 := by omega
        have hLeftEnd : P.leftNodes 0 = N := by
          have h := P.leftNode_eq
          rw [P.leftIndex_eq_length, hLeftZero] at h
          exact h
        have hHeadFarey : N.F = PP.F.rightChild := by
          have hF :=
            (step_branch_F n C PP L0 (P.leftNodes 0) w0 hPP).2
          simpa [hLeftEnd] using hF
        by_cases hRightPos : 0 < P.rightLength
        · let i := P.rightLength - 1
          have hi : i < P.rightLength := by
            dsimp [i]
            omega
          have hidx : i + 1 = P.rightLength := by
            dsimp [i]
            omega
          have hRightEnd : P.rightNodes P.rightLength = N := by
            rw [← P.rightIndex_eq_length]
            exact P.rightNode_eq
          have hPathStep := P.rightStep i hi
          have hPathFarey : N.F = (P.rightNodes i).F.rightChild := by
            have hF :=
              (step_branch_F n C (P.rightNodes i)
                (P.rightSiblings i) (P.rightNodes (i + 1))
                (P.rightWeights i) hPathStep).2
            simpa [hidx, hRightEnd] using hF
          have hParentFarey : PP.F = (P.rightNodes i).F :=
            weightedRun_farey_rightChild_injective
              (by
                calc
                  PP.F.rightChild = N.F := hHeadFarey.symm
                  _ = (P.rightNodes i).F.rightChild := hPathFarey)
          have hGeom :=
            weightedRunSpinePaths_branchEndpointGeometry
              n C N P hC hn6 hBig hBranch
          have hParentCurvaturePath :
              ((P.rightNodes i).F.D : ℝ) ≤
                (5 / 12 : ℝ) * Real.sqrt
                  ((n : ℝ) / (P.rightNodes i).F.D) :=
            hGeom.2.2.2 i hi
          have hParentCurvature :
              (PP.F.D : ℝ) ≤
                (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (PP.F.D : ℝ)) := by
            simpa [hParentFarey] using hParentCurvaturePath
          obtain ⟨u4s, v4s, v5s, hu4s, hv4s, hv5s,
              hDims, hRawS, hV4S, hV5S⟩ :=
            step_branch_splitCoordinates n C PP L0 (P.leftNodes 0) w0 hPP
          obtain ⟨v5, hV5, hRaw, hHeadEq, hBound⟩ :=
            step_branch_R_le n C PP L0 (P.leftNodes 0) w0 hPP
          have hu4eq : u4s = u4of n (postStrip n PP) := by omega
          have hu4 : 0 < u4of n (postStrip n PP) := by
            rw [← hu4eq]
            exact hu4s
          have hPostInv : OffInv n (postStrip n PP) :=
            postStrip_inv n PP hPInv
          have hpPost : 0 < (postStrip n PP).F.p := by
            rw [postStrip_F]
            exact hPp
          have hParentCurvaturePost :
              ((postStrip n PP).F.D : ℝ) ≤
                (5 / 12 : ℝ) * Real.sqrt
                  ((n : ℝ) / (postStrip n PP).F.D) := by
            simpa only [postStrip_F] using hParentCurvature
          have hEntry := rightStart_weightedEntryBounds n hn
            (postStrip n PP) hPostInv hpPost
            (u4of n (postStrip n PP)) v5 hu4 hRaw hV5
            hParentCurvaturePost
          rw [hHeadEq]
          exact hEntry
        · have hRightZero : P.rightLength = 0 := by omega
          have hRightEnd : P.rightNodes 0 = N := by
            have h := P.rightNode_eq
            rw [P.rightIndex_eq_length, hRightZero] at h
            exact h
          rcases P.rightHead with hRightRoot |
              ⟨QQ, R0, w1, hQQ, hQInv, hQp, hQq, hQD⟩
          · have hRootN : RootDataWide n N := by
              simpa [hRightEnd] using hRightRoot
            have hEntry :
                eps1 n N ≤ 13 / 2 ∧ -3 < gOf n N :=
              (weightedRun_rootDataWide_headEntries n N hRootN).1
            simpa [hLeftEnd] using hEntry
          · have hRightFarey : N.F = QQ.F.leftChild := by
              have hF :=
                (step_branch_F n C QQ (P.rightNodes 0) R0 w1 hQQ).1
              simpa [hRightEnd] using hF
            have hqN : N.F.q = PP.F.q := by
              rw [hHeadFarey, Farey.rightChild_q]
            have hpN : N.F.p = PP.F.D := by
              rw [hHeadFarey, Farey.rightChild_p]
            have hpqN : N.F.p < N.F.q := by
              rw [hRightFarey, Farey.leftChild_p, Farey.leftChild_q]
              exact QQ.F.p_lt_D
            have hqpN : N.F.q < N.F.p := by
              rw [hqN, hpN]
              exact PP.F.q_lt_D
            omega
  have hRightEntry : eps2 n (P.rightNodes 0) ≤ 13 / 2 ∧
      -3 < gwOf n (P.rightNodes 0) := by
    rcases P.rightHead with hRoot |
        ⟨PP, R0, w0, hPP, hPInv, hPp, hPq, hPD⟩
    · exact
        (weightedRun_rootDataWide_headEntries n (P.rightNodes 0) hRoot).2
    · have hHeadBranch :
          ∃ k L R, step n 10 (P.rightNodes 0) = .branch k L R := by
        by_cases hRightPos : 0 < P.rightLength
        · have hStep := P.rightStep 0 (by omega)
          exact ⟨P.rightWeights 0, P.rightSiblings 0,
            P.rightNodes 1, by simpa [hC] using hStep⟩
        · have hRightZero : P.rightLength = 0 := by omega
          have hRightEnd : P.rightNodes 0 = N := by
            have h := P.rightNode_eq
            rw [P.rightIndex_eq_length, hRightZero] at h
            exact h
          rcases hBranch with ⟨k, L, R, hN⟩
          exact ⟨k, L, R, by simpa [hRightEnd] using hN⟩
      have hPP10 : step n 10 PP = .branch w0 (P.rightNodes 0) R0 := by
        simpa [hC] using hPP
      rcases hHeadBranch with ⟨kHead, LHead, RHead, hHeadBranchStep⟩
      have hHeadCurvature :
          ((P.rightNodes 0).F.D : ℝ) ≤
            (2 / 5 : ℝ) * Real.sqrt
              ((n : ℝ) / (P.rightNodes 0).F.D) :=
        left_child_curvature_of_branch n PP (P.rightNodes 0) R0 w0
          hPP10 hPInv hPp hn6 kHead LHead RHead hHeadBranchStep
      have hHeadCurvature' :
          ((P.rightNodes 0).F.D : ℝ) ≤
            (5 / 12 : ℝ) * Real.sqrt
              ((n : ℝ) / (P.rightNodes 0).F.D) :=
        curv_two_fifths_le_five_twelfths _ _
          (Real.sqrt_nonneg _) hHeadCurvature
      have hHeadF : (P.rightNodes 0).F = PP.F.leftChild :=
        (step_branch_F n C PP (P.rightNodes 0) R0 w0 hPP).1
      have hDParentEq : PP.F.D = (P.rightNodes 0).F.q := by
        rw [hHeadF]
        exact (Farey.leftChild_q PP.F).symm
      have hDParentLe : PP.F.D ≤ (P.rightNodes 0).F.D := by
        rw [hDParentEq]
        exact (P.rightNodes 0).F.q_lt_D.le
      have hParentCurvature :
          (PP.F.D : ℝ) ≤
            (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (PP.F.D : ℝ)) :=
        weightedRun_parentCurvature_of_childD n PP.F.D
          (P.rightNodes 0).F.D
          (lt_of_lt_of_le hPp PP.F.p_lt_D.le)
          hDParentLe hHeadCurvature'
      obtain ⟨u4s, v4s, v5s, hu4s, hv4s, hv5s,
          hDims, hRawS, hV4S, hV5S⟩ :=
        step_branch_splitCoordinates n C PP (P.rightNodes 0) R0 w0 hPP
      obtain ⟨v4, hV4, hRaw, hHeadEq, hBound⟩ :=
        step_branch_L_le n C PP (P.rightNodes 0) R0 w0 hPP
      have hu4eq : u4s = u4of n (postStrip n PP) := by omega
      have hu4 : 0 < u4of n (postStrip n PP) := by
        rw [← hu4eq]
        exact hu4s
      have hPostInv : OffInv n (postStrip n PP) :=
        postStrip_inv n PP hPInv
      have hpPost : 0 < (postStrip n PP).F.p := by
        rw [postStrip_F]
        exact hPp
      have hParentCurvaturePost :
          ((postStrip n PP).F.D : ℝ) ≤
            (5 / 12 : ℝ) * Real.sqrt
              ((n : ℝ) / (postStrip n PP).F.D) := by
        simpa only [postStrip_F] using hParentCurvature
      have hEntry := leftStart_weightedEntryBounds n hn
        (postStrip n PP) hPostInv hpPost
        (u4of n (postStrip n PP)) v4 hu4 hRaw hV4
        hParentCurvaturePost
      rw [hHeadEq]
      exact hEntry
  exact ⟨hLeftEntry, hRightEntry⟩

/--
A local branch-survival estimate is stronger than the previous head-entry
route. If a node has a wide left child, its branch certificate gives
`1560 * p * D^2 ≤ n`; the right-child version gives
`1560 * q * D^2 ≤ n`. These bounds directly imply the weighted K estimate
with constant `2/5`, without any small-head or product hypothesis.
-/
private theorem weightedRun_K_of_branchSurvival1560
    (n p D K : ℕ)
    (hp : 0 < p) (hpD : p ≤ D)
    (hKsq : (K : ℝ) ^ 2 ≤
      4 * (p : ℝ) * (D : ℝ) + 1)
    (hB : (1560 : ℝ) * (p : ℝ) * (D : ℝ) ^ 2 ≤ (n : ℝ)) :
    (K : ℝ) ≤ (2 / 5 : ℝ) *
      Real.sqrt (Real.sqrt ((p : ℝ) * n)) := by
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have hpDR : (p : ℝ) ≤ D := by exact_mod_cast hpD
  have hpd : (1 : ℝ) ≤ (p : ℝ) * D := by
    have hp1 : (1 : ℝ) ≤ (p : ℝ) := by
      exact_mod_cast (Nat.succ_le_of_lt hp)
    have hD1 : (1 : ℝ) ≤ D := le_trans hp1 hpDR
    have hmul := mul_nonneg (sub_nonneg.mpr hp1) (sub_nonneg.mpr hD1)
    nlinarith [hmul]
  have hK2 : (K : ℝ) ^ 2 ≤ 5 * (p : ℝ) * D := by
    nlinarith [hKsq]
  have hK4 : (K : ℝ) ^ 4 ≤
      25 * (p : ℝ) ^ 2 * (D : ℝ) ^ 2 := by
    have hpow := pow_le_pow_left₀ (sq_nonneg (K : ℝ)) hK2 2
    calc
      (K : ℝ) ^ 4 = ((K : ℝ) ^ 2) ^ 2 := by ring
      _ ≤ (5 * (p : ℝ) * D) ^ 2 := hpow
      _ = 25 * (p : ℝ) ^ 2 * (D : ℝ) ^ 2 := by ring
  have hBmul : (1560 : ℝ) * (p : ℝ) ^ 2 * (D : ℝ) ^ 2 ≤
      (p : ℝ) * n := by
    calc
      (1560 : ℝ) * (p : ℝ) ^ 2 * (D : ℝ) ^ 2 =
          (p : ℝ) * (1560 * (p : ℝ) * (D : ℝ) ^ 2) := by ring
      _ ≤ (p : ℝ) * n := mul_le_mul_of_nonneg_left hB hpR.le
  have hK4target : (K : ℝ) ^ 4 ≤
      (16 / 625 : ℝ) * ((p : ℝ) * n) := by
    have hmul := mul_le_mul_of_nonneg_left hBmul
      (by norm_num : (0 : ℝ) ≤ (16 / 625 : ℝ))
    nlinarith [hK4, hmul]
  have hpn : 0 ≤ (p : ℝ) * n := by positivity
  have hY2 :
      Real.sqrt (Real.sqrt ((p : ℝ) * n)) ^ 2 =
        Real.sqrt ((p : ℝ) * n) :=
    Real.sq_sqrt (Real.sqrt_nonneg _)
  have hY4 :
      Real.sqrt (Real.sqrt ((p : ℝ) * n)) ^ 4 =
        (p : ℝ) * n := by
    calc
      Real.sqrt (Real.sqrt ((p : ℝ) * n)) ^ 4 =
          (Real.sqrt (Real.sqrt ((p : ℝ) * n)) ^ 2) ^ 2 := by ring
      _ = (p : ℝ) * n := by rw [hY2, Real.sq_sqrt hpn]
  have hTarget4 :
      ((2 / 5 : ℝ) * Real.sqrt (Real.sqrt ((p : ℝ) * n))) ^ 4 =
        (16 / 625 : ℝ) * ((p : ℝ) * n) := by
    rw [mul_pow, hY4]
    norm_num
  by_contra h
  push Not at h
  have hpow := pow_lt_pow_left₀ h
    (by positivity : (0 : ℝ) ≤
      (2 / 5 : ℝ) * Real.sqrt (Real.sqrt ((p : ℝ) * n)))
    (by norm_num : (4 : ℕ) ≠ 0)
  rw [hTarget4] at hpow
  linarith [hK4target]

/--
The same child-survival estimate forces the scale
`sqrt(sqrt(p*n))/p` to exceed six. This supplies enough room for the
additive `3` in the weighted spine depth bound.
-/
private theorem weightedRun_scale_ge_six_of_branchSurvival1560
    (n p D : ℕ) (hn : 0 < n) (hp : 0 < p) (hpD : p ≤ D)
    (hB : (1560 : ℝ) * (p : ℝ) * (D : ℝ) ^ 2 ≤ (n : ℝ)) :
    6 ≤ Real.sqrt (Real.sqrt ((p : ℝ) * n)) / (p : ℝ) := by
  have hpR : (0 : ℝ) < p := by exact_mod_cast hp
  have hDR : (p : ℝ) ≤ D := by exact_mod_cast hpD
  have hDsq : (p : ℝ) ^ 2 ≤ (D : ℝ) ^ 2 := by
    have hdiff : 0 ≤ (D : ℝ) - p := sub_nonneg.mpr hDR
    have hsum : 0 ≤ (D : ℝ) + p := by positivity
    nlinarith [mul_nonneg hdiff hsum]
  have hB3 : (1560 : ℝ) * (p : ℝ) ^ 3 ≤ n := by
    have hmul : 0 ≤ (1560 : ℝ) * (p : ℝ) *
        ((D : ℝ) ^ 2 - (p : ℝ) ^ 2) := by
      exact mul_nonneg (by positivity)
        (sub_nonneg.mpr hDsq)
    nlinarith [hB, hmul]
  have hpn : 0 ≤ (p : ℝ) * n := by positivity
  have hY2 :
      Real.sqrt (Real.sqrt ((p : ℝ) * n)) ^ 2 =
        Real.sqrt ((p : ℝ) * n) :=
    Real.sq_sqrt (Real.sqrt_nonneg _)
  have hY4 :
      Real.sqrt (Real.sqrt ((p : ℝ) * n)) ^ 4 =
        (p : ℝ) * n := by
    calc
      Real.sqrt (Real.sqrt ((p : ℝ) * n)) ^ 4 =
          (Real.sqrt (Real.sqrt ((p : ℝ) * n)) ^ 2) ^ 2 := by ring
      _ = (p : ℝ) * n := by rw [hY2, Real.sq_sqrt hpn]
  have hB4 : (1560 : ℝ) * (p : ℝ) ^ 4 ≤
      (p : ℝ) * n := by
    calc
      (1560 : ℝ) * (p : ℝ) ^ 4 =
          (p : ℝ) * (1560 * (p : ℝ) ^ 3) := by ring
      _ ≤ (p : ℝ) * n := mul_le_mul_of_nonneg_left hB3 hpR.le
  have hSix : 6 * (p : ℝ) ≤
      Real.sqrt (Real.sqrt ((p : ℝ) * n)) := by
    by_contra h
    have hlt : Real.sqrt (Real.sqrt ((p : ℝ) * n)) < 6 * (p : ℝ) :=
      lt_of_not_ge h
    have hpow := pow_lt_pow_left₀ hlt
      (Real.sqrt_nonneg _)
      (by norm_num : (4 : ℕ) ≠ 0)
    rw [hY4] at hpow
    nlinarith [hB4]
  exact (le_div_iff₀ hpR).2 hSix

/-- Interior parents on a left source spine have a wide left child:
the next spine node is itself a branch node. -/
private theorem weightedRunSpinePaths_leftBranchChildBounds
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hn6 : 1000000 ≤ n)
    (hBranch : ∃ k L R, step n 10 N = .branch k L R) :
    ∀ j, j < P.leftLength →
      (1560 : ℝ) * ((P.leftNodes j).F.p : ℝ) *
        ((P.leftNodes j).F.D : ℝ) ^ 2 ≤ (n : ℝ) := by
  rcases hBranch with ⟨k, L, R, hNBranch⟩
  have hEnd : P.leftNodes P.leftLength = N := by
    rw [← P.leftIndex_eq_length]
    exact P.leftNode_eq
  have hDims := weightedRunSpinePaths_branchNode_dims n N L R k hNBranch
  intro j hj
  have hStep :
      step n 10 (P.leftNodes j) =
        .branch (P.leftWeights j) (P.leftNodes (j + 1))
          (P.leftSiblings j) := by
    simpa [hC] using P.leftStep j hj
  have hNextWide : 11 ≤ (P.leftNodes (j + 1)).w := by
    by_cases hEndChild : j + 1 = P.leftLength
    · rw [hEndChild, hEnd]
      exact hDims.1
    · exact P.leftWide (j + 1) (by omega) (by omega)
  exact left_child_B n (P.leftNodes j) (P.leftNodes (j + 1))
    (P.leftSiblings j) (P.leftWeights j) hStep
    (P.leftSpine.inv j (by omega))
    (P.leftSpine.hp j (by omega)) hn6 (by omega)

/-- Interior parents on a right source spine have a wide right child. -/
private theorem weightedRunSpinePaths_rightBranchChildBounds
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hn6 : 1000000 ≤ n)
    (hBranch : ∃ k L R, step n 10 N = .branch k L R) :
    ∀ j, j < P.rightLength →
      (1560 : ℝ) * ((P.rightNodes j).F.q : ℝ) *
        ((P.rightNodes j).F.D : ℝ) ^ 2 ≤ (n : ℝ) := by
  rcases hBranch with ⟨k, L, R, hNBranch⟩
  have hEnd : P.rightNodes P.rightLength = N := by
    rw [← P.rightIndex_eq_length]
    exact P.rightNode_eq
  have hDims := weightedRunSpinePaths_branchNode_dims n N L R k hNBranch
  have hBoxes :=
    weightedRunSpinePaths_boxFamilies_of_wideEndpoint
      n C N P hn6 hDims.1 hDims.2
  have hpHead : 0 < (P.rightNodes 0).F.p := by
    rcases P.rightHead with hRoot | ⟨PP, R0, w0, hP, hPI, hpp, hqpp, hD⟩
    · exact (rootDataWide_basic n (P.rightNodes 0) hRoot).2.1
    · have hP' : step n 10 PP =
          .branch w0 (P.rightNodes 0) R0 := by
        simpa [hC] using hP
      have hF := (step_branch_F n 10 PP (P.rightNodes 0) R0 w0 hP').1
      rw [hF, Farey.leftChild_p]
      exact hpp
  have hpAt : ∀ j, j ≤ P.rightLength → 0 < (P.rightNodes j).F.p := by
    intro j hj
    exact lt_of_lt_of_le hpHead (right_p_ge n P.rightNodes
      P.rightSpine j hj)
  intro j hj
  have hStep :
      step n 10 (P.rightNodes j) =
        .branch (P.rightWeights j) (P.rightSiblings j)
          (P.rightNodes (j + 1)) := by
    simpa [hC] using P.rightStep j hj
  have hNextWide : 11 ≤ (P.rightNodes (j + 1)).h := by
    by_cases hEndChild : j + 1 = P.rightLength
    · rw [hEndChild, hEnd]
      exact hDims.2
    · exact P.rightWide (j + 1) (by omega) (by omega)
  exact right_child_B n (P.rightNodes j) (P.rightSiblings j)
    (P.rightNodes (j + 1)) (P.rightWeights j) hStep
    (P.rightSpine.inv j (by omega))
    (hpAt j (by omega)) (P.rightSpine.hq j (by omega))
    hn6 (hBoxes.2 j (by omega)) hNextWide

/--
For a positive-length left spine, child survival gives the sharp K bound
at every node, including the endpoint. At the endpoint the bound is inherited
from the preceding parent, using `leftChild_q = D`.
-/
theorem weightedRunSpinePaths_leftHKA_of_childSurvival
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hn6 : 1000000 ≤ n)
    (hBranch : ∃ k L R, step n 10 N = .branch k L R)
    (hLength : 0 < P.leftLength) :
    (∀ j, j ≤ P.leftLength →
      ((P.leftNodes j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n))) ∧
    (∀ j, j ≤ P.leftLength → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n)) /
          ((P.leftNodes j).F.p : ℝ))) := by
  have hB :=
    weightedRunSpinePaths_leftBranchChildBounds n C N P hC hn6 hBranch
  have hK :
      ∀ j, j ≤ P.leftLength →
        ((P.leftNodes j).F.K : ℝ) ≤
          (2 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n)) := by
    intro j hj
    by_cases hjlt : j < P.leftLength
    · let hF := (P.leftNodes j).F
      have hqD : (hF.q : ℝ) ≤ (hF.D : ℝ) := by
        exact_mod_cast hF.q_lt_D.le
      have hKsq : ((hF.K : ℕ) : ℝ) ^ 2 ≤
          4 * (hF.p : ℝ) * (hF.D : ℝ) + 1 := by
        have hKnat : hF.K ^ 2 = 4 * hF.p * hF.q + 1 := hF.K_sq
        have hKreal : (hF.K : ℝ) ^ 2 =
            4 * (hF.p : ℝ) * (hF.q : ℝ) + 1 := by exact_mod_cast hKnat
        nlinarith [hKreal, hqD]
      exact weightedRun_K_of_branchSurvival1560 n hF.p hF.D hF.K
        (by simpa [hF] using P.leftSpine.hp j hj)
        hF.p_lt_D.le hKsq (by simpa [hF] using hB j hjlt)
    · have hjEnd : j = P.leftLength := by omega
      subst j
      let i := P.leftLength - 1
      have hi : i < P.leftLength := by dsimp [i]; omega
      have hidx : i + 1 = P.leftLength := by dsimp [i]; omega
      have hBprev := hB i hi
      obtain ⟨u, v, hv, hNode⟩ := P.leftSpine.step i hi
      have hNode' :
          P.leftNodes P.leftLength =
            (postStrip n (P.leftNodes i)).child1 u v := by
        simpa [hidx] using hNode
      have hFarey :
          (P.leftNodes P.leftLength).F =
            (P.leftNodes i).F.leftChild := by
        rw [hNode']
        simp [Node.child1, postStrip_F]
      have hpEq :
          (P.leftNodes P.leftLength).F.p = (P.leftNodes i).F.p := by
        rw [hFarey]
        exact Farey.leftChild_p (P.leftNodes i).F
      have hqEq :
          (P.leftNodes P.leftLength).F.q = (P.leftNodes i).F.D := by
        rw [hFarey]
        exact Farey.leftChild_q (P.leftNodes i).F
      have hKnat :
          (P.leftNodes P.leftLength).F.K ^ 2 =
            4 * (P.leftNodes P.leftLength).F.p *
              (P.leftNodes i).F.D + 1 := by
        have h := (P.leftNodes P.leftLength).F.K_sq
        rw [hqEq] at h
        exact h
      have hKsq : ((P.leftNodes P.leftLength).F.K : ℝ) ^ 2 ≤
          4 * ((P.leftNodes P.leftLength).F.p : ℝ) *
            ((P.leftNodes i).F.D : ℝ) + 1 := by
        exact_mod_cast hKnat.le
      have hpD :
          (P.leftNodes P.leftLength).F.p ≤ (P.leftNodes i).F.D := by
        rw [hpEq]
        exact (P.leftNodes i).F.p_lt_D.le
      have hB' :
          (1560 : ℝ) * ((P.leftNodes P.leftLength).F.p : ℝ) *
            ((P.leftNodes i).F.D : ℝ) ^ 2 ≤ (n : ℝ) := by
        rw [hpEq]
        exact hBprev
      exact weightedRun_K_of_branchSurvival1560 n
        (P.leftNodes P.leftLength).F.p (P.leftNodes i).F.D
        (P.leftNodes P.leftLength).F.K
        (P.leftSpine.hp P.leftLength le_rfl) hpD hKsq hB'
  have hHeadB := hB 0 (by omega)
  have hScale :=
    weightedRun_scale_ge_six_of_branchSurvival1560 n
      (P.leftNodes 0).F.p (P.leftNodes 0).F.D
      (by omega) (P.leftSpine.hp 0 (by omega))
      (P.leftNodes 0).F.p_lt_D.le hHeadB
  have hA :
      ∀ j, j ≤ P.leftLength → 3 + (j : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n)) /
            ((P.leftNodes j).F.p : ℝ)) := by
    intro j hj
    have hpConst := leftSpine_p_constant n P.leftNodes
      P.leftLength P.leftSpine j hj
    have hIndex :
        2 * ((P.leftNodes j).F.p : ℝ) * (j : ℝ) ≤
          (P.leftNodes j).F.K := by
      exact_mod_cast left_two_p_j_le n P.leftNodes P.leftSpine j hj
    rw [hpConst]
    have hKj := hK j hj
    have hIndex0 :
        2 * ((P.leftNodes 0).F.p : ℝ) * (j : ℝ) ≤
          (P.leftNodes j).F.K := by
      simpa [hpConst] using hIndex
    have hKj0 :
        ((P.leftNodes j).F.K : ℝ) ≤
          (2 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((P.leftNodes 0).F.p : ℝ) * n)) := by
      simpa [hpConst] using hKj
    have hJ :
        (j : ℝ) ≤ (1 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((P.leftNodes 0).F.p : ℝ) * n)) /
            ((P.leftNodes 0).F.p : ℝ)) := by
      have hp0 : 0 < ((P.leftNodes 0).F.p : ℝ) := by
        exact_mod_cast P.leftSpine.hp 0 (by omega)
      have hMul :
          5 * ((P.leftNodes 0).F.p : ℝ) * (j : ℝ) ≤
            Real.sqrt (Real.sqrt (((P.leftNodes 0).F.p : ℝ) * n)) := by
        nlinarith [hIndex0, hKj0]
      calc
        (j : ℝ) ≤
            Real.sqrt (Real.sqrt (((P.leftNodes 0).F.p : ℝ) * n)) /
              (5 * ((P.leftNodes 0).F.p : ℝ)) :=
          (le_div_iff₀ (by positivity : (0 : ℝ) <
            5 * ((P.leftNodes 0).F.p : ℝ))).2 (by nlinarith [hMul])
        _ = (1 / 5 : ℝ) *
            (Real.sqrt (Real.sqrt (((P.leftNodes 0).F.p : ℝ) * n)) /
              ((P.leftNodes 0).F.p : ℝ)) := by
          field_simp
          <;> ring
    have hRatio : 0 <
        Real.sqrt (Real.sqrt (((P.leftNodes 0).F.p : ℝ) * n)) /
          ((P.leftNodes 0).F.p : ℝ) := by positivity
    have hThree : (3 : ℝ) ≤ (1 / 2 : ℝ) *
        (Real.sqrt (Real.sqrt (((P.leftNodes 0).F.p : ℝ) * n)) /
          ((P.leftNodes 0).F.p : ℝ)) := by
      nlinarith [hScale]
    have hSum : 3 + (j : ℝ) ≤ (7 / 10 : ℝ) *
        (Real.sqrt (Real.sqrt (((P.leftNodes 0).F.p : ℝ) * n)) /
          ((P.leftNodes 0).F.p : ℝ)) := by
      nlinarith [hThree, hJ]
    have hStrict : (7 / 10 : ℝ) *
        (Real.sqrt (Real.sqrt (((P.leftNodes 0).F.p : ℝ) * n)) /
          ((P.leftNodes 0).F.p : ℝ)) <
        (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((P.leftNodes 0).F.p : ℝ) * n)) /
          ((P.leftNodes 0).F.p : ℝ)) := by
      nlinarith [hRatio]
    exact lt_of_le_of_lt hSum hStrict
  exact ⟨hK, hA⟩

/--
For a positive-length right spine, child survival bounds its own K estimate
at the head and parent survival bounds every later node, including the
endpoint via `rightChild_p = D`.
-/
theorem weightedRunSpinePaths_rightHKA_of_childSurvival
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hn6 : 1000000 ≤ n)
    (hBranch : ∃ k L R, step n 10 N = .branch k L R)
    (hLength : 0 < P.rightLength) :
    (∀ j, j ≤ P.rightLength →
      ((P.rightNodes j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n))) ∧
    (∀ j, j ≤ P.rightLength → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n)) /
          ((P.rightNodes j).F.q : ℝ))) := by
  have hB :=
    weightedRunSpinePaths_rightBranchChildBounds n C N P hC hn6 hBranch
  have hK :
      ∀ j, j ≤ P.rightLength →
        ((P.rightNodes j).F.K : ℝ) ≤
          (2 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n)) := by
    intro j hj
    by_cases hjlt : j < P.rightLength
    · let hF := (P.rightNodes j).F
      have hpD : (hF.p : ℝ) ≤ (hF.D : ℝ) := by
        exact_mod_cast hF.p_lt_D.le
      have hKsq : ((hF.K : ℕ) : ℝ) ^ 2 ≤
          4 * (hF.q : ℝ) * (hF.D : ℝ) + 1 := by
        have hKnat : hF.K ^ 2 = 4 * hF.p * hF.q + 1 := hF.K_sq
        have hKreal : (hF.K : ℝ) ^ 2 =
            4 * (hF.p : ℝ) * (hF.q : ℝ) + 1 := by exact_mod_cast hKnat
        nlinarith [hKreal, hpD]
      exact weightedRun_K_of_branchSurvival1560 n hF.q hF.D hF.K
        (by simpa [hF] using P.rightSpine.hq j hj)
        hF.q_lt_D.le hKsq (by simpa [hF] using hB j hjlt)
    · have hjEnd : j = P.rightLength := by omega
      subst j
      let i := P.rightLength - 1
      have hi : i < P.rightLength := by dsimp [i]; omega
      have hidx : i + 1 = P.rightLength := by dsimp [i]; omega
      have hBprev := hB i hi
      obtain ⟨u, v, hu, hNode⟩ := P.rightSpine.step i hi
      have hNode' :
          P.rightNodes P.rightLength =
            (postStrip n (P.rightNodes i)).child2 u v := by
        simpa [hidx] using hNode
      have hFarey :
          (P.rightNodes P.rightLength).F =
            (P.rightNodes i).F.rightChild := by
        rw [hNode']
        simp [Node.child2, postStrip_F]
      have hqEq :
          (P.rightNodes P.rightLength).F.q = (P.rightNodes i).F.q := by
        rw [hFarey]
        exact Farey.rightChild_q (P.rightNodes i).F
      have hpEq :
          (P.rightNodes P.rightLength).F.p = (P.rightNodes i).F.D := by
        rw [hFarey]
        exact Farey.rightChild_p (P.rightNodes i).F
      have hKnat :
          (P.rightNodes P.rightLength).F.K ^ 2 =
            4 * (P.rightNodes P.rightLength).F.q *
              (P.rightNodes i).F.D + 1 := by
        have h := (P.rightNodes P.rightLength).F.K_sq
        rw [hpEq] at h
        simpa [mul_comm, mul_left_comm, mul_assoc] using h
      have hKsq : ((P.rightNodes P.rightLength).F.K : ℝ) ^ 2 ≤
          4 * ((P.rightNodes P.rightLength).F.q : ℝ) *
            ((P.rightNodes i).F.D : ℝ) + 1 := by
        exact_mod_cast hKnat.le
      have hqD :
          (P.rightNodes P.rightLength).F.q ≤ (P.rightNodes i).F.D := by
        rw [hqEq]
        exact (P.rightNodes i).F.q_lt_D.le
      have hB' :
          (1560 : ℝ) * ((P.rightNodes P.rightLength).F.q : ℝ) *
            ((P.rightNodes i).F.D : ℝ) ^ 2 ≤ (n : ℝ) := by
        rw [hqEq]
        exact hBprev
      exact weightedRun_K_of_branchSurvival1560 n
        (P.rightNodes P.rightLength).F.q (P.rightNodes i).F.D
        (P.rightNodes P.rightLength).F.K
        (P.rightSpine.hq P.rightLength le_rfl) hqD hKsq hB'
  have hHeadB := hB 0 (by omega)
  have hScale :=
    weightedRun_scale_ge_six_of_branchSurvival1560 n
      (P.rightNodes 0).F.q (P.rightNodes 0).F.D
      (by omega) (P.rightSpine.hq 0 (by omega))
      (P.rightNodes 0).F.q_lt_D.le hHeadB
  have hA :
      ∀ j, j ≤ P.rightLength → 3 + (j : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n)) /
            ((P.rightNodes j).F.q : ℝ)) := by
    intro j hj
    have hqConst := rightSpine_q_constant n P.rightNodes
      P.rightLength P.rightSpine j hj
    have hIndex :
        2 * ((P.rightNodes j).F.q : ℝ) * (j : ℝ) ≤
          (P.rightNodes j).F.K := by
      exact_mod_cast right_two_q_j_le n P.rightNodes P.rightSpine j hj
    rw [hqConst]
    have hKj := hK j hj
    have hIndex0 :
        2 * ((P.rightNodes 0).F.q : ℝ) * (j : ℝ) ≤
          (P.rightNodes j).F.K := by
      simpa [hqConst] using hIndex
    have hKj0 :
        ((P.rightNodes j).F.K : ℝ) ≤
          (2 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((P.rightNodes 0).F.q : ℝ) * n)) := by
      simpa [hqConst] using hKj
    have hJ :
        (j : ℝ) ≤ (1 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((P.rightNodes 0).F.q : ℝ) * n)) /
            ((P.rightNodes 0).F.q : ℝ)) := by
      have hq0 : 0 < ((P.rightNodes 0).F.q : ℝ) := by
        exact_mod_cast P.rightSpine.hq 0 (by omega)
      have hMul :
          5 * ((P.rightNodes 0).F.q : ℝ) * (j : ℝ) ≤
            Real.sqrt (Real.sqrt (((P.rightNodes 0).F.q : ℝ) * n)) := by
        nlinarith [hIndex0, hKj0]
      calc
        (j : ℝ) ≤
            Real.sqrt (Real.sqrt (((P.rightNodes 0).F.q : ℝ) * n)) /
              (5 * ((P.rightNodes 0).F.q : ℝ)) :=
          (le_div_iff₀ (by positivity : (0 : ℝ) <
            5 * ((P.rightNodes 0).F.q : ℝ))).2 (by nlinarith [hMul])
        _ = (1 / 5 : ℝ) *
            (Real.sqrt (Real.sqrt (((P.rightNodes 0).F.q : ℝ) * n)) /
              ((P.rightNodes 0).F.q : ℝ)) := by
          field_simp
          <;> ring
    have hRatio : 0 <
        Real.sqrt (Real.sqrt (((P.rightNodes 0).F.q : ℝ) * n)) /
          ((P.rightNodes 0).F.q : ℝ) := by positivity
    have hThree : (3 : ℝ) ≤ (1 / 2 : ℝ) *
        (Real.sqrt (Real.sqrt (((P.rightNodes 0).F.q : ℝ) * n)) /
          ((P.rightNodes 0).F.q : ℝ)) := by
      nlinarith [hScale]
    have hSum : 3 + (j : ℝ) ≤ (7 / 10 : ℝ) *
        (Real.sqrt (Real.sqrt (((P.rightNodes 0).F.q : ℝ) * n)) /
          ((P.rightNodes 0).F.q : ℝ)) := by
      nlinarith [hThree, hJ]
    have hStrict : (7 / 10 : ℝ) *
        (Real.sqrt (Real.sqrt (((P.rightNodes 0).F.q : ℝ) * n)) /
          ((P.rightNodes 0).F.q : ℝ)) <
        (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((P.rightNodes 0).F.q : ℝ) * n)) /
          ((P.rightNodes 0).F.q : ℝ)) := by
      nlinarith [hRatio]
    exact lt_of_le_of_lt hSum hStrict
  exact ⟨hK, hA⟩

/--
When a branch endpoint is itself a non-root left-spine head (hence a right
child of its recorded parent), either wide child of its own branch supplies
its 5/12 curvature. This gives the opposite-coordinate cube input needed by
the left HKA assembler in the zero-length case.
-/
theorem weightedRunSpinePaths_leftHeadQCube_of_branch_of_wideChild
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hn6 : 1000000 ≤ n)
    (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hHeadBox : BoxAt n (postStrip n N))
    (hWide : ∃ k L R, step n 10 N = .branch k L R ∧
      (11 ≤ L.w ∨ 11 ≤ R.h)) :
    P.leftLength = 0 →
      ((P.leftNodes 0).F.q : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ) := by
  intro hLen
  have hIndex : P.leftIndex = 0 := by
    rw [P.leftIndex_eq_length]
    exact hLen
  have hHead : P.leftNodes 0 = N := by
    simpa [hIndex] using P.leftNode_eq
  have hn : 0 < n := by omega
  have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hEndR : P.rightNodes P.rightLength = N := by
    rw [← P.rightIndex_eq_length]
    exact P.rightNode_eq
  have hqN : 0 < N.F.q := by
    have hq := P.rightSpine.hq P.rightLength (Nat.le_refl _)
    rw [hEndR] at hq
    exact hq
  have hHeadDpos : 0 < ((P.leftNodes 0).F.D : ℝ) := by
    have hDnat : 0 < N.F.D := lt_of_lt_of_le hqN N.F.q_lt_D.le
    rw [hHead]
    exact_mod_cast hDnat
  have hHeadBox' : BoxAt n (postStrip n (P.leftNodes 0)) := by
    rw [hHead]
    exact hHeadBox
  obtain ⟨k, L, R, hNBranch, hWideChildren⟩ := hWide
  have hNBranchHead :
      step n 10 (P.leftNodes 0) = .branch k L R := by
    rw [hHead]
    exact hNBranch
  have hHeadCurv :
      ((P.leftNodes 0).F.D : ℝ) ≤
        (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (P.leftNodes 0).F.D) := by
    rcases P.leftHead with hRoot | ⟨PP, L0, w0, hPP, hPPinv, hpp, hqpp, hD, hParentBox⟩
    · have hRootCurv := rootDataWide_curvature n (P.leftNodes 0) hRoot
      exact curv_two_fifths_le_five_twelfths _ _
        (Real.sqrt_nonneg _) hRootCurv
    · have hPP' :
        step n 10 PP = .branch w0 L0 (P.leftNodes 0) := by
        simpa [hC] using hPP
      exact right_parent_curvature_of_wide_child n PP L0
        (P.leftNodes 0) L R w0 k hPP' hNBranchHead
        hPPinv hpp hqpp hHeadBox' hWideChildren hBig
  have hCubeD := cube_of_hk _ _ _ hHeadDpos hnR hHeadCurv
  have hCoeff : (5 / 12 : ℝ) ^ 2 = 25 / 144 := by norm_num
  rw [hCoeff] at hCubeD
  have hqD : ((P.leftNodes 0).F.q : ℝ) ≤
      ((P.leftNodes 0).F.D : ℝ) := by
    exact_mod_cast (P.leftNodes 0).F.q_lt_D.le
  have hCubeQ :
      ((P.leftNodes 0).F.q : ℝ) ^ 3 ≤
        ((P.leftNodes 0).F.D : ℝ) ^ 3 :=
    pow_le_pow_left₀ (Nat.cast_nonneg _) hqD 3
  exact hCubeQ.trans hCubeD

/--
The left half of branch-endpoint HKA assembly.  It packages only the
left-spine entry data; no hypothesis about the right-spine head is requested.
-/
theorem weightedRunSpinePaths_branchEndpointLeftHKA
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (t : ℝ) (hC : C = 10) (hn : 0 < n)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hn6 : 1000000 ≤ n)
    (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBranch : ∃ k L R, step n 10 N = .branch k L R)
    (hHeadP : ((P.leftNodes 0).F.p : ℝ) ≤ t / 10000)
    (hHeadProduct :
      50 ≤ ((P.leftNodes 0).F.p : ℝ) * ((P.leftNodes 0).F.q : ℝ))
    (hHeadQCube0 : P.leftLength = 0 →
      ((P.leftNodes 0).F.q : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ)) :
    (∀ j, j ≤ P.leftLength →
      ((P.leftNodes j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n))) ∧
    (∀ j, j ≤ P.leftLength →
      3 + (j : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n)) /
            ((P.leftNodes j).F.p : ℝ))) := by
  have hGeo :=
    weightedRunSpinePaths_branchEndpointGeometry
      n C N P hC hn6 hBig hBranch
  have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hHeadQCube :
      ((P.leftNodes 0).F.q : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ) := by
    by_cases hLen : P.leftLength = 0
    · exact hHeadQCube0 hLen
    · have hLenPos : 0 < P.leftLength := by omega
      have hHeadCurv := hGeo.2.2.1 0 (by omega)
      have hHeadDpos : 0 < ((P.leftNodes 0).F.D : ℝ) := by
        have hp := P.leftSpine.hp 0 (by omega)
        have hDnat : 0 < (P.leftNodes 0).F.D :=
          lt_of_lt_of_le hp (P.leftNodes 0).F.p_lt_D.le
        exact_mod_cast hDnat
      have hCubeD := cube_of_hk _ _ _ hHeadDpos hnR hHeadCurv
      have hCoeff : (5 / 12 : ℝ) ^ 2 = 25 / 144 := by norm_num
      rw [hCoeff] at hCubeD
      have hqD : ((P.leftNodes 0).F.q : ℝ) ≤
          ((P.leftNodes 0).F.D : ℝ) := by
        exact_mod_cast (P.leftNodes 0).F.q_lt_D.le
      have hCubeQ :
          ((P.leftNodes 0).F.q : ℝ) ^ 3 ≤
            ((P.leftNodes 0).F.D : ℝ) ^ 3 :=
        pow_le_pow_left₀ (Nat.cast_nonneg _) hqD 3
      exact hCubeQ.trans hCubeD
  have hLeft :=
    left_hKA_entry_cross_survival_five_twelfths
      n hn P.leftNodes P.leftSpine t ht ht3
      hHeadP hHeadProduct hHeadQCube hGeo.2.2.1
  exact ⟨hLeft.1, hLeft.2⟩


/--
Left-endpoint HKA from an endpoint branch. The extra wide-child alternative
is needed only when the left spine has length zero: at positive length, the
endpoint geometry already supplies the head's opposite-coordinate cube bound.
-/
theorem weightedRunSpinePaths_branchEndpointLeftHKA_of_wideChild
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (t : ℝ) (hC : C = 10) (hn : 0 < n)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hn6 : 1000000 ≤ n)
    (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBranch : ∃ k L R, step n 10 N = .branch k L R)
    (hWideChild0 : P.leftLength = 0 →
      ∀ k L R, step n 10 N = .branch k L R →
        (11 ≤ L.w ∨ 11 ≤ R.h))
    (hHeadP : ((P.leftNodes 0).F.p : ℝ) ≤ t / 10000)
    (hHeadProduct :
      50 ≤ ((P.leftNodes 0).F.p : ℝ) * ((P.leftNodes 0).F.q : ℝ)) :
    (∀ j, j ≤ P.leftLength →
      ((P.leftNodes j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n))) ∧
    (∀ j, j ≤ P.leftLength →
      3 + (j : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n)) /
            ((P.leftNodes j).F.p : ℝ))) := by
  rcases hBranch with ⟨k, L, R, hBranch⟩
  have hGeo :=
    weightedRunSpinePaths_branchEndpointGeometry
      n C N P hC hn6 hBig ⟨k, L, R, hBranch⟩
  have hEndR : P.rightNodes P.rightLength = N := by
    rw [← P.rightIndex_eq_length]
    exact P.rightNode_eq
  have hHeadBox : BoxAt n (postStrip n N) := by
    have h := hGeo.2.1 P.rightLength (Nat.le_refl _)
    rw [hEndR] at h
    exact h
  have hHeadQCube0 :
      P.leftLength = 0 →
        ((P.leftNodes 0).F.q : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ) := by
    intro hZero
    exact weightedRunSpinePaths_leftHeadQCube_of_branch_of_wideChild
      n C N P hC hn6 hBig hHeadBox
      ⟨k, L, R, hBranch, hWideChild0 hZero k L R hBranch⟩ hZero
  exact weightedRunSpinePaths_branchEndpointLeftHKA
    n C N P t hC hn ht ht3 hn6 hBig
    ⟨k, L, R, hBranch⟩ hHeadP hHeadProduct hHeadQCube0

/--
At a branch endpoint, a zero-length right spine has an automatic opposite
coordinate cube bound. Its head is either a wide root, or a left child whose
own branch supplies the width hypothesis for the standard left-child
curvature theorem. This removes the zero-length cube side condition from the
right-endpoint HKA entry interface.
-/
theorem weightedRunSpinePaths_rightHeadPCube_of_branch
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (hC : C = 10) (hn6 : 1000000 ≤ n)
    (hBranch : ∃ k L R, step n 10 N = .branch k L R) :
    P.rightLength = 0 →
      ((P.rightNodes 0).F.p : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ) := by
  intro hLen
  have hIndex : P.rightIndex = 0 := by
    rw [P.rightIndex_eq_length]
    exact hLen
  have hHead : P.rightNodes 0 = N := by
    simpa [hIndex] using P.rightNode_eq
  rcases hBranch with ⟨k, L, R, hNBranch⟩
  have hNBranchHead :
      step n 10 (P.rightNodes 0) = .branch k L R := by
    rw [hHead]
    exact hNBranch
  have hnR : (0 : ℝ) < (n : ℝ) := by
    have hnNat : 0 < n := by omega
    exact_mod_cast hnNat
  have hHeadCurv :
      ((P.rightNodes 0).F.D : ℝ) ≤
        (5 / 12 : ℝ) *
          Real.sqrt ((n : ℝ) / (P.rightNodes 0).F.D) := by
    rcases P.rightHead with hRoot | ⟨PP, R0, w0, hPP, hPPinv, hpp, hqpp, hD⟩
    · have hRootCurv :=
        rootDataWide_curvature n (P.rightNodes 0) hRoot
      exact curv_two_fifths_le_five_twelfths _ _
        (Real.sqrt_nonneg _) hRootCurv
    · have hPP' :
        step n 10 PP = .branch w0 (P.rightNodes 0) R0 := by
        simpa [hC] using hPP
      have hHeadCurvTwo := left_child_curvature_of_branch n PP
        (P.rightNodes 0) R0 w0 hPP' hPPinv hpp hn6
        k L R hNBranchHead
      exact curv_two_fifths_le_five_twelfths _ _
        (Real.sqrt_nonneg _) hHeadCurvTwo
  have hHeadDpos : 0 < ((P.rightNodes 0).F.D : ℝ) := by
    have hq := P.rightSpine.hq 0 (by omega)
    have hDnat : 0 < (P.rightNodes 0).F.D :=
      lt_of_lt_of_le hq (P.rightNodes 0).F.q_lt_D.le
    exact_mod_cast hDnat
  have hCubeD := cube_of_hk _ _ _ hHeadDpos hnR hHeadCurv
  have hCoeff : (5 / 12 : ℝ) ^ 2 = 25 / 144 := by norm_num
  rw [hCoeff] at hCubeD
  have hpD : ((P.rightNodes 0).F.p : ℝ) ≤
      ((P.rightNodes 0).F.D : ℝ) := by
    exact_mod_cast (P.rightNodes 0).F.p_lt_D.le
  have hCubeP :
      ((P.rightNodes 0).F.p : ℝ) ^ 3 ≤
        ((P.rightNodes 0).F.D : ℝ) ^ 3 :=
    pow_le_pow_left₀ (Nat.cast_nonneg _) hpD 3
  exact hCubeP.trans hCubeD

/--
The right half of branch-endpoint HKA assembly.  It packages only the
right-spine entry data; no hypothesis about the left-spine head is requested.
-/
theorem weightedRunSpinePaths_branchEndpointRightHKA
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (t : ℝ) (hC : C = 10) (hn : 0 < n)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hn6 : 1000000 ≤ n)
    (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBranch : ∃ k L R, step n 10 N = .branch k L R)
    (hHeadQ : ((P.rightNodes 0).F.q : ℝ) ≤ t / 10000)
    (hHeadProduct :
      50 ≤ ((P.rightNodes 0).F.q : ℝ) * ((P.rightNodes 0).F.p : ℝ))
    (hHeadPCube0 : P.rightLength = 0 →
      ((P.rightNodes 0).F.p : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ)) :
    (∀ j, j ≤ P.rightLength →
      ((P.rightNodes j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n))) ∧
    (∀ j, j ≤ P.rightLength →
      3 + (j : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n)) /
            ((P.rightNodes j).F.q : ℝ))) := by
  have hGeo :=
    weightedRunSpinePaths_branchEndpointGeometry
      n C N P hC hn6 hBig hBranch
  have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hHeadPCube :
      ((P.rightNodes 0).F.p : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ) := by
    by_cases hLen : P.rightLength = 0
    · exact hHeadPCube0 hLen
    · have hLenPos : 0 < P.rightLength := by omega
      have hHeadCurv := hGeo.2.2.2 0 (by omega)
      have hHeadDpos : 0 < ((P.rightNodes 0).F.D : ℝ) := by
        have hq := P.rightSpine.hq 0 (by omega)
        have hDnat : 0 < (P.rightNodes 0).F.D :=
          lt_of_lt_of_le hq (P.rightNodes 0).F.q_lt_D.le
        exact_mod_cast hDnat
      have hCubeD := cube_of_hk _ _ _ hHeadDpos hnR hHeadCurv
      have hCoeff : (5 / 12 : ℝ) ^ 2 = 25 / 144 := by norm_num
      rw [hCoeff] at hCubeD
      have hpD : ((P.rightNodes 0).F.p : ℝ) ≤
          ((P.rightNodes 0).F.D : ℝ) := by
        exact_mod_cast (P.rightNodes 0).F.p_lt_D.le
      have hCubeP :
          ((P.rightNodes 0).F.p : ℝ) ^ 3 ≤
            ((P.rightNodes 0).F.D : ℝ) ^ 3 :=
        pow_le_pow_left₀ (Nat.cast_nonneg _) hpD 3
      exact hCubeP.trans hCubeD
  have hRight :=
    right_hKA_entry_cross_survival_five_twelfths
      n hn P.rightNodes P.rightSpine t ht ht3
      hHeadQ hHeadProduct hHeadPCube hGeo.2.2.2
  exact ⟨hRight.1, hRight.2⟩


/-- The right endpoint HKA assembler with its zero-length cube input derived
from the endpoint branch and right-head ancestry. -/
theorem weightedRunSpinePaths_branchEndpointRightHKA_of_branch
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (t : ℝ) (hC : C = 10) (hn : 0 < n)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hn6 : 1000000 ≤ n)
    (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBranch : ∃ k L R, step n 10 N = .branch k L R)
    (hHeadQ : ((P.rightNodes 0).F.q : ℝ) ≤ t / 10000)
    (hHeadProduct :
      50 ≤ ((P.rightNodes 0).F.q : ℝ) * ((P.rightNodes 0).F.p : ℝ)) :
    (∀ j, j ≤ P.rightLength →
      ((P.rightNodes j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n))) ∧
    (∀ j, j ≤ P.rightLength →
      3 + (j : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n)) /
            ((P.rightNodes j).F.q : ℝ))) := by
  have hHeadPCube0 :=
    weightedRunSpinePaths_rightHeadPCube_of_branch
      n C N P hC hn6 hBranch
  exact weightedRunSpinePaths_branchEndpointRightHKA
    n C N P t hC hn ht ht3 hn6 hBig hBranch
    hHeadQ hHeadProduct hHeadPCube0

/--
At a branch endpoint, the geometric package reduces the full spine-HKA
construction to the six entry inequalities at the two spine heads.  The
strict-parent curvature hypotheses are discharged by
`weightedRunSpinePaths_branchEndpointGeometry`; the two survival theorems
then produce the K and depth bounds at every index, including the endpoint.
-/
theorem weightedRunSpinePaths_branchEndpointHKA
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (t : ℝ) (hC : C = 10) (hn : 0 < n)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hn6 : 1000000 ≤ n)
    (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBranch : ∃ k L R, step n 10 N = .branch k L R)
    (hLeftP : ((P.leftNodes 0).F.p : ℝ) ≤ t / 10000)
    (hLeftProduct :
      50 ≤ ((P.leftNodes 0).F.p : ℝ) * ((P.leftNodes 0).F.q : ℝ))
    (hLeftQCube0 : P.leftLength = 0 →
      ((P.leftNodes 0).F.q : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ))
    (hRightQ : ((P.rightNodes 0).F.q : ℝ) ≤ t / 10000)
    (hRightProduct :
      50 ≤ ((P.rightNodes 0).F.q : ℝ) * ((P.rightNodes 0).F.p : ℝ))
    (hRightPCube0 : P.rightLength = 0 →
      ((P.rightNodes 0).F.p : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ)) :
    (∀ j, j ≤ P.leftLength →
      ((P.leftNodes j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n))) ∧
    (∀ j, j ≤ P.leftLength →
      3 + (j : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n)) /
            ((P.leftNodes j).F.p : ℝ))) ∧
    (∀ j, j ≤ P.rightLength →
      ((P.rightNodes j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n))) ∧
    (∀ j, j ≤ P.rightLength →
      3 + (j : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n)) /
            ((P.rightNodes j).F.q : ℝ))) := by
  have hLeft :=
    weightedRunSpinePaths_branchEndpointLeftHKA
      n C N P t hC hn ht ht3 hn6 hBig hBranch
      hLeftP hLeftProduct hLeftQCube0
  have hRight :=
    weightedRunSpinePaths_branchEndpointRightHKA
      n C N P t hC hn ht ht3 hn6 hBig hBranch
      hRightQ hRightProduct hRightPCube0
  exact ⟨hLeft.1, hLeft.2, hRight.1, hRight.2⟩


/--
Hybrid branch-endpoint HKA. Positive-length spines use the direct
child-survival estimates. A zero-length left spine retains the established
wide-child entry theorem; a zero-length right spine uses its established
parent-curvature cube theorem. In particular, no assumption is made that
the children of an arbitrary branch endpoint are themselves wide.
-/
theorem weightedRunSpinePaths_branchEndpointHKA_of_childSurvival
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (t : ℝ) (hC : C = 10) (hn : 0 < n)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hn6 : 1000000 ≤ n)
    (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBranch : ∃ k L R, step n 10 N = .branch k L R)
    (hLeftWideChild0 : P.leftLength = 0 →
      ∀ k L R, step n 10 N = .branch k L R →
        (11 ≤ L.w ∨ 11 ≤ R.h))
    (hLeftP : ((P.leftNodes 0).F.p : ℝ) ≤ t / 10000)
    (hLeftProduct :
      50 ≤ ((P.leftNodes 0).F.p : ℝ) * ((P.leftNodes 0).F.q : ℝ))
    (hRightQ : ((P.rightNodes 0).F.q : ℝ) ≤ t / 10000)
    (hRightProduct :
      50 ≤ ((P.rightNodes 0).F.q : ℝ) * ((P.rightNodes 0).F.p : ℝ)) :
    (∀ j, j ≤ P.leftLength →
      ((P.leftNodes j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n))) ∧
    (∀ j, j ≤ P.leftLength → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n)) /
          ((P.leftNodes j).F.p : ℝ))) ∧
    (∀ j, j ≤ P.rightLength →
      ((P.rightNodes j).F.K : ℝ) ≤
        (2 / 5 : ℝ) *
          Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n))) ∧
    (∀ j, j ≤ P.rightLength → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n)) /
          ((P.rightNodes j).F.q : ℝ))) := by
  have hLeft :
      (∀ j, j ≤ P.leftLength →
        ((P.leftNodes j).F.K : ℝ) ≤
          (2 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n))) ∧
      (∀ j, j ≤ P.leftLength → 3 + (j : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n)) /
            ((P.leftNodes j).F.p : ℝ))) := by
    by_cases hPos : 0 < P.leftLength
    · exact weightedRunSpinePaths_leftHKA_of_childSurvival
        n C N P hC hn6 hBranch hPos
    · have hZero : P.leftLength = 0 := by omega
      have hOld :=
        weightedRunSpinePaths_branchEndpointLeftHKA_of_wideChild
          n C N P t hC hn ht ht3 hn6 hBig hBranch
          hLeftWideChild0 hLeftP hLeftProduct
      constructor
      · intro j hj
        have hK := hOld.1 j hj
        have hY : 0 ≤
            Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n)) :=
          Real.sqrt_nonneg _
        calc
          ((P.leftNodes j).F.K : ℝ) ≤
              (39 / 250 : ℝ) *
                Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n)) := hK
          _ ≤ (2 / 5 : ℝ) *
                Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n)) := by
            nlinarith [hY]
      · exact hOld.2
  have hRight :
      (∀ j, j ≤ P.rightLength →
        ((P.rightNodes j).F.K : ℝ) ≤
          (2 / 5 : ℝ) *
            Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n))) ∧
      (∀ j, j ≤ P.rightLength → 3 + (j : ℝ) <
        (4 / 5 : ℝ) *
          (Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n)) /
            ((P.rightNodes j).F.q : ℝ))) := by
    by_cases hPos : 0 < P.rightLength
    · exact weightedRunSpinePaths_rightHKA_of_childSurvival
        n C N P hC hn6 hBranch hPos
    · have hZero : P.rightLength = 0 := by omega
      have hOld :=
        weightedRunSpinePaths_branchEndpointRightHKA_of_branch
          n C N P t hC hn ht ht3 hn6 hBig hBranch
          hRightQ hRightProduct
      constructor
      · intro j hj
        have hK := hOld.1 j hj
        have hY : 0 ≤
            Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n)) :=
          Real.sqrt_nonneg _
        calc
          ((P.rightNodes j).F.K : ℝ) ≤
              (39 / 250 : ℝ) *
                Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n)) := hK
          _ ≤ (2 / 5 : ℝ) *
                Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n)) := by
            nlinarith [hY]
      · exact hOld.2
  exact ⟨hLeft.1, hLeft.2, hRight.1, hRight.2⟩


/--
Turn the hybrid all-index HKA estimates into the fire-conditional package
consumed by the selected-spine certificate. Only zero-length head paths need
the old entry inequalities.
-/
theorem weightedRunSelectedSpineData_of_branchEndpointChildSurvival
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (t : ℝ) (hC : C = 10) (hn : 0 < n)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hn6 : 1000000 ≤ n)
    (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBranch : ∃ k L R, step n 10 N = .branch k L R)
    (hLeftWideChild0 : P.leftLength = 0 →
      ∀ k L R, step n 10 N = .branch k L R →
        (11 ≤ L.w ∨ 11 ≤ R.h))
    (hLeftP : ((P.leftNodes 0).F.p : ℝ) ≤ t / 10000)
    (hLeftProduct :
      50 ≤ ((P.leftNodes 0).F.p : ℝ) * ((P.leftNodes 0).F.q : ℝ))
    (hRightQ : ((P.rightNodes 0).F.q : ℝ) ≤ t / 10000)
    (hRightProduct :
      50 ≤ ((P.rightNodes 0).F.q : ℝ) * ((P.rightNodes 0).F.p : ℝ))
    (hLeftEps : eps1 n (P.leftNodes 0) ≤ 13 / 2)
    (hLeftOffset : -3 < gOf n (P.leftNodes 0))
    (hRightEps : eps2 n (P.rightNodes 0) ≤ 13 / 2)
    (hRightOffset : -3 < gwOf n (P.rightNodes 0)) :
    WeightedRunSelectedSpineData n C N P := by
  have hHKA :=
    weightedRunSpinePaths_branchEndpointHKA_of_childSurvival
      n C N P t hC hn ht ht3 hn6 hBig hBranch
      hLeftWideChild0 hLeftP hLeftProduct hRightQ hRightProduct
  exact
    { leftEps := hLeftEps
      leftOffset := hLeftOffset
      rightEps := hRightEps
      rightOffset := hRightOffset
      leftHKA := fun _ =>
        Or.inl
          ⟨(fun j hj _ => hHKA.1 j hj),
            (fun j hj _ => hHKA.2.1 j hj)⟩
      rightHKA := fun _ =>
        Or.inl
          ⟨(fun j hj _ => hHKA.2.2.1 j hj),
            (fun j hj _ => hHKA.2.2.2 j hj)⟩ }


/--
Selected branch-spine data with the epsilon/offset entry fields supplied
directly by the root-or-parent ancestry of the paired source paths. The
remaining quantitative inputs are exactly those used by the zero-length
HKA cases.
-/
theorem weightedRunSelectedSpineData_of_branchEndpointChildSurvival_of_headEntry
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (t : ℝ) (hC : C = 10) (hn : 0 < n)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hn6 : 1000000 ≤ n)
    (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBranch : ∃ k L R, step n 10 N = .branch k L R)
    (hLeftWideChild0 : P.leftLength = 0 →
      ∀ k L R, step n 10 N = .branch k L R →
        (11 ≤ L.w ∨ 11 ≤ R.h))
    (hLeftP : ((P.leftNodes 0).F.p : ℝ) ≤ t / 10000)
    (hLeftProduct :
      50 ≤ ((P.leftNodes 0).F.p : ℝ) * ((P.leftNodes 0).F.q : ℝ))
    (hRightQ : ((P.rightNodes 0).F.q : ℝ) ≤ t / 10000)
    (hRightProduct :
      50 ≤ ((P.rightNodes 0).F.q : ℝ) * ((P.rightNodes 0).F.p : ℝ)) :
    WeightedRunSelectedSpineData n C N P := by
  have hEntry :=
    weightedRunSpinePaths_headEntryBounds_of_branch
      n C N P hC hn hn6 hBig hBranch
  exact weightedRunSelectedSpineData_of_branchEndpointChildSurvival
    n C N P t hC hn ht ht3 hn6 hBig hBranch
    hLeftWideChild0 hLeftP hLeftProduct hRightQ hRightProduct
    hEntry.1.1 hEntry.1.2 hEntry.2.1 hEntry.2.2


/--
The branch split coordinate bounds the epsilon scale at a right-child head.
-/
private theorem weightedRun_u4_entry_scale_bound
    (n : ℕ) (N : Node) (u4 : ℕ)
    (hn : 0 < n) (hp : 0 < N.F.p)
    (hu4 : 0 < u4) (hu4raw : u4 + N.c1 = N.u4Raw n)
    (he : 0 < eps1 n N) :
    eps1 n N ≤
      (Real.sqrt (Real.sqrt ((N.F.p : ℝ) * n)) /
        (N.F.p : ℝ)) ^ 2 /
        (4 * ((N.F.D : ℝ) / (N.F.p : ℝ))) := by
  have hD : 0 < N.F.D := lt_of_lt_of_le hp N.F.p_lt_D.le
  have hpR : (0 : ℝ) < N.F.p := by exact_mod_cast hp
  have hDR : (0 : ℝ) < N.F.D := by exact_mod_cast hD
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hKsq : (N.F.K : ℝ) ^ 2 =
      4 * (N.F.p : ℝ) * (N.F.q : ℝ) + 1 := by
    exact_mod_cast N.F.K_sq
  have hDrel : (N.F.D : ℝ) =
      (N.F.p : ℝ) + (N.F.q : ℝ) + (N.F.K : ℝ) := by
    exact_mod_cast N.F.D_eq
  have hKplus :
      ((N.F.K : ℝ) + 2 * (N.F.p : ℝ)) ^ 2 =
        4 * (N.F.p : ℝ) * (N.F.D : ℝ) + 1 := by
    nlinarith [hKsq, hDrel]
  have hRawBox := u4Raw_box n N
  have hRawBoxR :
      (N.F.D : ℝ) * (N.u4Raw n : ℝ) ^ 2 ≤
        ((N.F.K : ℝ) + 2 * (N.F.p : ℝ)) ^ 2 * (n : ℝ) := by
    exact_mod_cast hRawBox
  let x : ℝ := Real.sqrt ((N.F.p : ℝ) * n)
  let raw : ℝ := (N.u4Raw n : ℕ)
  have hxpos : 0 < x := by
    dsimp [x]
    exact Real.sqrt_pos.mpr (mul_pos hpR hnR)
  have hxSq : x ^ 2 = (N.F.p : ℝ) * n := by
    dsimp [x]
    exact Real.sq_sqrt (mul_nonneg hpR.le (Nat.cast_nonneg n))
  have hRawCast : (u4 : ℝ) + (N.c1 : ℝ) = raw := by
    dsimp [raw]
    exact_mod_cast hu4raw
  have hEps : eps1 n N = (N.c1 : ℝ) + 1 - 2 * x := by
    dsimp [x]
    rfl
  have hGapId : (u4 : ℝ) + eps1 n N - 1 = raw - 2 * x := by
    rw [hEps]
    calc
      (u4 : ℝ) + ((N.c1 : ℝ) + 1 - 2 * x) - 1 =
          ((u4 : ℝ) + (N.c1 : ℝ)) + 1 - 2 * x - 1 := by ring
      _ = raw - 2 * x := by rw [hRawCast]; ring
  have hu4R : (1 : ℝ) ≤ u4 := by
    exact_mod_cast (Nat.succ_le_of_lt hu4)
  have hGap : eps1 n N ≤ raw - 2 * x := by
    linarith [hGapId, hu4R]
  have hDen : 4 * x ≤ raw + 2 * x := by
    linarith [hGap, he]
  have hRawProduct :
      (N.F.D : ℝ) * (raw - 2 * x) * (raw + 2 * x) ≤ (n : ℝ) := by
    have hx4 : (2 * x) ^ 2 = 4 * (N.F.p : ℝ) * n := by
      rw [mul_pow, hxSq]
      ring
    have hFactor :
        (raw - 2 * x) * (raw + 2 * x) =
          raw ^ 2 - 4 * (N.F.p : ℝ) * n := by
      calc
        (raw - 2 * x) * (raw + 2 * x) =
            raw ^ 2 - (2 * x) ^ 2 := by ring
        _ = raw ^ 2 - 4 * (N.F.p : ℝ) * n := by rw [hx4]
    calc
      (N.F.D : ℝ) * (raw - 2 * x) * (raw + 2 * x) =
          (N.F.D : ℝ) * ((raw - 2 * x) * (raw + 2 * x) ) := by ring
      _ = (N.F.D : ℝ) * (raw ^ 2 - 4 * (N.F.p : ℝ) * n) := by
        rw [hFactor]
      _ ≤ (n : ℝ) := by nlinarith [hRawBoxR, hKplus]
  have hGapNonneg : (0 : ℝ) ≤ raw - 2 * x :=
    le_trans (le_of_lt he) hGap
  have hMul := mul_le_mul hGap hDen
    (by positivity : (0 : ℝ) ≤ 4 * x) hGapNonneg
  have hMulD := mul_le_mul_of_nonneg_left hMul (le_of_lt hDR)
  have hRawBound :
      eps1 n N ≤ (n : ℝ) / (4 * (N.F.D : ℝ) * x) := by
    apply (le_div_iff₀ (by positivity : (0 : ℝ) < 4 * (N.F.D : ℝ) * x)).2
    nlinarith [hMulD, hRawProduct]
  have hYsq :
      Real.sqrt (Real.sqrt ((N.F.p : ℝ) * n)) ^ 2 = x := by
    dsimp [x]
    exact Real.sq_sqrt (Real.sqrt_nonneg _)
  have hScaleEq :
      (Real.sqrt (Real.sqrt ((N.F.p : ℝ) * n)) /
        (N.F.p : ℝ)) ^ 2 /
        (4 * ((N.F.D : ℝ) / (N.F.p : ℝ))) =
      (n : ℝ) / (4 * (N.F.D : ℝ) * x) := by
    rw [div_pow, hYsq]
    field_simp [hpR.ne', hDR.ne', hxpos.ne']
    nlinarith [hxSq]
  rw [← hScaleEq] at hRawBound
  exact hRawBound


/--
The epsilon-scale estimate gives a direct lower bound for the strip function.
-/
private theorem weightedRun_phi_gt_of_u4_entry_scale
    (n : ℕ) (N : Node)
    (hn : 0 < n) (hp : 0 < N.F.p) (hq : 0 < N.F.q)
    (e : ℝ) (he : 1 < e)
    (hScale :
      e ≤
        (Real.sqrt (Real.sqrt ((N.F.p : ℝ) * n)) /
          (N.F.p : ℝ)) ^ 2 /
          (4 * ((N.F.D : ℝ) / (N.F.p : ℝ)))) :
    3 - e < Phi n N.F.p N.F.K e := by
  let pR : ℝ := (N.F.p : ℝ)
  let qR : ℝ := (N.F.q : ℝ)
  let dR : ℝ := (N.F.D : ℝ)
  let kR : ℝ := (N.F.K : ℝ)
  let r : ℝ := dR / pR
  let k : ℝ := kR / pR
  let Y : ℝ := Real.sqrt (Real.sqrt (pR * n))
  let A : ℝ := Y / pR
  have hpR : 0 < pR := by dsimp [pR]; exact_mod_cast hp
  have hqR : 0 < qR := by dsimp [qR]; exact_mod_cast hq
  have hdR : 0 < dR := by
    dsimp [dR]
    exact_mod_cast (lt_of_lt_of_le hp N.F.p_lt_D.le)
  have hkR : 0 < kR := by
    dsimp [kR]
    exact_mod_cast N.F.K_pos
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have he0 : 0 < e := by linarith
  have hrpos : 0 < r := by
    dsimp [r, dR, pR]
    exact div_pos hdR hpR
  have hYpos : 0 < Y := by
    dsimp [Y]
    exact Real.sqrt_pos.mpr (Real.sqrt_pos.mpr (mul_pos hpR hnR))
  have hKsq : kR ^ 2 = 4 * pR * qR + 1 := by
    dsimp [kR, pR, qR]
    exact_mod_cast N.F.K_sq
  have hDrel : dR = pR + qR + kR := by
    dsimp [dR, pR, qR, kR]
    exact_mod_cast N.F.D_eq
  have hScale' : 4 * r * e ≤ A ^ 2 := by
    have hScaleQuot : e ≤ A ^ 2 / (4 * r) := by
      simpa [A, Y, r, pR, dR] using hScale
    have hScaleMul0 : e * (4 * r) ≤ A ^ 2 :=
      (le_div_iff₀ (by positivity : (0 : ℝ) < 4 * r)).mp hScaleQuot
    nlinarith [hScaleMul0]
  have hkSq : k ^ 2 = 4 * (qR / pR) + 1 / pR ^ 2 := by
    dsimp [k]
    field_simp [hpR.ne']
    nlinarith [hKsq]
  have hrEq : r = 1 + qR / pR + k := by
    dsimp [r, k]
    rw [hDrel]
    field_simp [hpR.ne'] <;> ring
  have hDiffNum :
      16 * pR ^ 2 * (qR / pR + k / 2 - k ^ 2 / 16) =
        12 * pR * qR + 8 * pR * kR - 1 := by
    dsimp [k]
    field_simp [hpR.ne']
    nlinarith [hKsq]
  have hpRone : (1 : ℝ) ≤ pR := by
    dsimp [pR]
    exact_mod_cast (Nat.succ_le_of_lt hp)
  have hqRone : (1 : ℝ) ≤ qR := by
    dsimp [qR]
    exact_mod_cast (Nat.succ_le_of_lt hq)
  have hpq : (1 : ℝ) ≤ pR * qR := by
    simpa using
      (mul_le_mul hpRone hqRone (by norm_num : (0 : ℝ) ≤ 1) hpR.le)
  have hpk : 0 < pR * kR := mul_pos hpR hkR
  have hDiff : 0 < qR / pR + k / 2 - k ^ 2 / 16 := by
    have hRight : 0 < 12 * pR * qR + 8 * pR * kR - 1 := by
      nlinarith [hpq, hpk]
    have hLeft := hDiffNum
    have hPos : 0 < 16 * pR ^ 2 := by positivity
    by_contra hbad
    have hnonpos : qR / pR + k / 2 - k ^ 2 / 16 ≤ 0 :=
      le_of_not_gt hbad
    have hmul := mul_nonpos_of_nonneg_of_nonpos hPos.le hnonpos
    linarith [hLeft, hRight, hmul]
  have hRootSq : (1 + k / 4) ^ 2 < r := by
    rw [hrEq]
    nlinarith [hDiff]
  have hSqrtSq : Real.sqrt r ^ 2 = r :=
    Real.sq_sqrt (le_of_lt hrpos)
  have hRoot : 1 + k / 4 < Real.sqrt r := by
    by_contra hbad
    have hle : Real.sqrt r ≤ 1 + k / 4 := le_of_not_gt hbad
    have hpow := mul_self_le_mul_self (Real.sqrt_nonneg r) hle
    nlinarith [hSqrtSq, hRootSq, hpow]
  have hCoef : 2 < 2 * Real.sqrt r - k / 2 := by
    linarith
  have hScaleMul :
      (4 * r * e) * e ≤ A ^ 2 * e :=
    mul_le_mul_of_nonneg_right hScale' (le_of_lt he0)
  have hLeftSq :
      (2 * e * Real.sqrt r) ^ 2 = 4 * e ^ 2 * r := by
    rw [mul_pow, Real.sq_sqrt (le_of_lt hrpos)]
    ring
  have hRightSq :
      (A * Real.sqrt e) ^ 2 = A ^ 2 * e := by
    rw [mul_pow, Real.sq_sqrt (le_of_lt he0)]
  have hSq :
      (2 * e * Real.sqrt r) ^ 2 ≤ (A * Real.sqrt e) ^ 2 := by
    rw [hLeftSq, hRightSq]
    nlinarith [hScaleMul]
  have hAProd : 2 * e * Real.sqrt r ≤ A * Real.sqrt e := by
    by_contra hbad
    have hlt : A * Real.sqrt e < 2 * e * Real.sqrt r :=
      lt_of_not_ge hbad
    have hpow := mul_self_lt_mul_self (by positivity : (0 : ℝ) ≤ A * Real.sqrt e) hlt
    nlinarith [hSq, hpow]
  have hStrong :
      2 * e < A * Real.sqrt e - k * e / 2 := by
    have hCoefE : 2 * e < e * (2 * Real.sqrt r - k / 2) := by
      nlinarith [hCoef, he0]
    calc
      2 * e < e * (2 * Real.sqrt r - k / 2) := hCoefE
      _ = 2 * e * Real.sqrt r - k * e / 2 := by ring
      _ ≤ A * Real.sqrt e - k * e / 2 := by linarith [hAProd]
  have hPhi := phi_ge_scaled n N.F.p N.F.K e hp hn (le_of_lt he0)
  have hPhiEq :
      A * (Real.sqrt e - ((N.F.K : ℝ) / (2 * Y)) * e) =
        A * Real.sqrt e - k * e / 2 := by
    dsimp [A, k, Y, pR, kR]
    field_simp [hpR.ne', hYpos.ne'] <;> ring
  have hPhiLower :
      A * Real.sqrt e - k * e / 2 ≤ Phi n N.F.p N.F.K e := by
    rw [← hPhiEq]
    exact hPhi
  have hPhiStrong : 2 * e < Phi n N.F.p N.F.K e :=
    lt_of_lt_of_le hStrong hPhiLower
  linarith


/--
Build selected-spine data for a branch endpoint. The false index-zero depth
premise has been removed. In the non-root, zero-left-length case, the
right-child entry identity and the current branch split prove the post-strip
top-corner exclusion internally. In the mirrored zero-right-length case,
a positive left spine makes the endpoint a genuine left child; the last
left-spine parent box then excludes its first-row strip internally.
Positive-length spines and roots retain the original HKA construction.
-/
theorem weightedRunSelectedSpineData_of_branchEndpointChildSurvival_conditional
    (n C : ℕ) (N : Node) (P : WeightedRunSpinePaths n C N)
    (t : ℝ) (hC : C = 10) (hn : 0 < n)
    (_ht : 0 < t) (_ht3 : (n : ℝ) = t ^ 3)
    (hn6 : 1000000 ≤ n)
    (hBig : (20000 : ℝ) ^ 3 ≤ (n : ℝ))
    (hBranch : ∃ k L R, step n 10 N = .branch k L R) :
    WeightedRunSelectedSpineData n C N P := by
  have hEntry :=
    weightedRunSpinePaths_headEntryBounds_of_branch
      n C N P hC hn hn6 hBig hBranch
  have hRootZero :
      P.leftLength = 0 → P.rightLength = 0 → RootDataWide n N := by
    intro hLeftZero hRightZero
    have hLeftEnd : P.leftNodes 0 = N := by
      have h := P.leftNode_eq
      rw [P.leftIndex_eq_length, hLeftZero] at h
      exact h
    have hRightEnd : P.rightNodes 0 = N := by
      have h := P.rightNode_eq
      rw [P.rightIndex_eq_length, hRightZero] at h
      exact h
    rcases P.leftHead with hRootL |
        ⟨PP, L0, w0, hPP, hPPInv, hPp, hPq, hPD, hPBox⟩
    · simpa [hLeftEnd] using hRootL
    · rcases P.rightHead with hRootR |
          ⟨QQ, R0, w1, hQQ, hQQInv, hQp, hQq, hQD⟩
      · simpa [hRightEnd] using hRootR
      · have hLeftFarey : N.F = PP.F.rightChild := by
          have hF :=
            (step_branch_F n C PP L0 (P.leftNodes 0) w0 hPP).2
          simpa [hLeftEnd] using hF
        have hRightFarey : N.F = QQ.F.leftChild := by
          have hF :=
            (step_branch_F n C QQ (P.rightNodes 0) R0 w1 hQQ).1
          simpa [hRightEnd] using hF
        have hqLtP : N.F.q < N.F.p := by
          rw [hLeftFarey, Farey.rightChild_q, Farey.rightChild_p]
          exact PP.F.q_lt_D
        have hpLtQ : N.F.p < N.F.q := by
          rw [hRightFarey, Farey.leftChild_p, Farey.leftChild_q]
          exact QQ.F.p_lt_D
        omega
  have hLeftHKA :
      FireCol n N →
        ((∀ j, j ≤ P.leftLength →
          ((P.leftNodes j).F.K : ℝ) ≤
            (2 / 5 : ℝ) *
              Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n))) ∧
        (∀ j, j ≤ P.leftLength →
          3 + (j : ℝ) < (4 / 5 : ℝ) *
            (Real.sqrt (Real.sqrt (((P.leftNodes j).F.p : ℝ) * n)) /
              ((P.leftNodes j).F.p : ℝ)))) ∨
        (P.leftLength = 0 ∧
          (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h) := by
    intro hFire
    by_cases hLeftPos : 0 < P.leftLength
    · exact Or.inl
        (weightedRunSpinePaths_leftHKA_of_childSurvival
          n C N P hC hn6 hBranch hLeftPos)
    · have hLeftZero : P.leftLength = 0 := by omega
      by_cases hRightPos : 0 < P.rightLength
      · rcases P.leftHead with hRoot |
            ⟨PP, L0, w0, hPP, hPPInv, hPPp, hPPq, hPPD, hPPBox⟩
        · rcases hRoot with
            ⟨s, w0, h, c1, c2, _, _, _, t0,
              hs, ht20000, ht3root, hst, _, _, _, _, _, _, _, _, _, _, _, hRootNode⟩
          have hRootHKA := mkRoot_weightedHKA_wide n s w0 h c1 c2 t0
            hs ht20000 ht3root hst
          refine Or.inl ?_
          constructor
          · intro j hj
            have hj0 : j = 0 := by omega
            subst j
            rw [hRootNode]
            exact hRootHKA.1
          · intro j hj
            have hj0 : j = 0 := by omega
            subst j
            rw [hRootNode]
            simpa using hRootHKA.2.1
        · have hLeftEnd : P.leftNodes 0 = N := by
            have h := P.leftNode_eq
            rw [P.leftIndex_eq_length, hLeftZero] at h
            exact h
          have hRightEnd : P.rightNodes P.rightLength = N := by
            rw [← P.rightIndex_eq_length]
            exact P.rightNode_eq
          have hIN : OffInv n N := by
            rw [← hLeftEnd]
            exact P.leftSpine.inv 0 (by omega)
          have hpN : 0 < N.F.p := by
            rw [← hLeftEnd]
            exact P.leftSpine.hp 0 (by omega)
          have hqN : 0 < N.F.q := by
            rw [← hRightEnd]
            exact P.rightSpine.hq P.rightLength le_rfl
          have hhN : 1 ≤ N.h := by
            rw [← hLeftEnd]
            exact P.leftSpine.hpos 0 (by omega)
          have hBoxParentChild :
              BoxAt' n (P.leftNodes 0) :=
            boxAt'_right_child n C hn PP L0 (P.leftNodes 0) w0
              hPP hPPp hPPBox
          have hBoxN : BoxAt' n N := by
            simpa [hLeftEnd] using hBoxParentChild
          let N2 := postStrip n N
          have hI2 : OffInv n N2 := postStrip_inv n N hIN
          have hp2 : 0 < N2.F.p := by
            dsimp [N2]
            rw [postStrip_F]
            exact hpN
          have hq2 : 0 < N2.F.q := by
            dsimp [N2]
            rw [postStrip_F]
            exact hqN
          have hBoxN2 : BoxAt' n N2 := by
            dsimp [N2]
            exact (boxAt'_postStrip n N hhN).2 hBoxN
          obtain ⟨kN, LN, RN, hNBranch⟩ := hBranch
          obtain ⟨u4N, v4N, v5N, hu4N, hv4N, hv5N,
              hv6hN, hu7wN, hRawN, hV4N, hV5N⟩ :=
            step_branch_splitCoordinates n 10 N LN RN kN hNBranch
          have hScale :=
            weightedRun_u4_entry_scale_bound n N2 u4N hn hp2
              hu4N (by simpa [N2] using hRawN)
              ((eps_pos_of_off n N2 hI2).1)
          have hPPInv2 : OffInv n (postStrip n PP) :=
            postStrip_inv n PP hPPInv
          have hpPP2 : 0 < (postStrip n PP).F.p := by
            rw [postStrip_F]
            exact hPPp
          have hPPBranch : step n 10 PP = .branch w0 L0 (P.leftNodes 0) := by
            simpa [hC] using hPP
          obtain ⟨u4s, v4s, v5s, hu4s, hv4s, hv5s,
              hdimsS, hRawS, hV4S, hV5S⟩ :=
            step_branch_splitCoordinates n 10 PP L0 (P.leftNodes 0) w0 hPPBranch
          obtain ⟨v5, hV5, hRaw, hHeadEq, hBound⟩ :=
            step_branch_R_le n 10 PP L0 (P.leftNodes 0) w0 hPPBranch
          have hu4eq : u4s = u4of n (postStrip n PP) := by omega
          have hu4 : 0 < u4of n (postStrip n PP) := by
            rw [← hu4eq]
            exact hu4s
          obtain ⟨theta, htheta0, htheta1, hgid, hEpsChild⟩ :=
            rightStart_offsetBounds n hn (postStrip n PP) hPPInv2 hpPP2
              (by omega) (u4of n (postStrip n PP)) v5 hRaw hV5
          have hgidN : gOf n N = eps1 n N - 1 - theta := by
            rw [← hLeftEnd, hHeadEq]
            exact hgid
          have hEpsPost : eps1 n N2 = eps1 n N + 1 := by
            dsimp [N2]
            rw [eps1_post_exact, if_pos hFire]
          have hEpsN : 0 < eps1 n N := (eps_pos_of_off n N hIN).1
          have hEpsN2 : 1 < eps1 n N2 := by
            rw [hEpsPost]
            linarith
          have hUpperN2 :=
            weightedV_upperRoot_of_OffInv_BoxAt' n N2 hp2 hI2 hBoxN2
          have hPhi :=
            weightedRun_phi_gt_of_u4_entry_scale n N2 hn hp2 hq2
              (eps1 n N2) hEpsN2 hScale
          have hGPost : gOf n N2 = eps1 n N2 - 2 - theta := by
            calc
              gOf n N2 = gOf n N := by
                dsimp [N2]
                exact gOf_postStrip n N hhN
              _ = eps1 n N - 1 - theta := hgidN
              _ = eps1 n N2 - 2 - theta := by rw [hEpsPost]; ring
          have hGLower : eps1 n N2 - 3 ≤ gOf n N2 := by
            rw [hGPost]
            linarith [htheta1]
          have hTop : (n : ℤ) < N2.H 1 N2.h := by
            by_contra hbad
            have hH : N2.H 1 N2.h ≤ (n : ℤ) := le_of_not_gt hbad
            have hStrip :=
              strip2_g_le n N2 hp2 hI2.1 hH hUpperN2
            linarith
          have hTop' :
              (n : ℤ) < (postStrip n N).H 1 (postStrip n N).h := by
            simpa [N2] using hTop
          exact Or.inr ⟨hLeftZero, hTop'⟩
      · have hRightZero : P.rightLength = 0 := by omega
        have hRoot := hRootZero hLeftZero hRightZero
        rcases hRoot with
          ⟨s, w0, h, c1, c2, _, _, _, t,
            hs, ht20000, ht3, hst, _, _, _, _, _, _, _, _, _, _, _, hN⟩
        subst N
        have hHKA := mkRoot_weightedHKA_wide n s w0 h c1 c2 t
          hs ht20000 ht3 hst
        have hPLeftNode : P.leftNodes 0 =
            mkRoot s w0 h c1 c2 := by
          have h := P.leftNode_eq
          rw [P.leftIndex_eq_length, hLeftZero] at h
          exact h
        refine Or.inl ?_
        constructor
        · intro j hj
          have hj0 : j = 0 := by omega
          subst j
          rw [hPLeftNode]
          exact hHKA.1
        · intro j hj
          have hj0 : j = 0 := by omega
          subst j
          rw [hPLeftNode]
          simpa using hHKA.2.1
  have hRightHKA :
      FireRow n N →
        ((∀ j, j ≤ P.rightLength →
          ((P.rightNodes j).F.K : ℝ) ≤
            (2 / 5 : ℝ) *
              Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n))) ∧
        (∀ j, j ≤ P.rightLength →
          3 + (j : ℝ) < (4 / 5 : ℝ) *
            (Real.sqrt (Real.sqrt (((P.rightNodes j).F.q : ℝ) * n)) /
              ((P.rightNodes j).F.q : ℝ)))) ∨
        (P.rightLength = 0 ∧
          (n : ℤ) < (postStrip n N).H (postStrip n N).w 1) := by
    intro hFire
    by_cases hRightPos : 0 < P.rightLength
    · exact Or.inl
        (weightedRunSpinePaths_rightHKA_of_childSurvival
          n C N P hC hn6 hBranch hRightPos)
    · have hRightZero : P.rightLength = 0 := by omega
      by_cases hLeftPos : 0 < P.leftLength
      · rcases P.rightHead with hRoot |
            ⟨PP, R0, w0, hPP, hPPInv, hPPp, hPPq, hPPD⟩
        · rcases hRoot with
            ⟨s, w0, h, c1, c2, _, _, _, t0,
              hs, ht20000, ht3root, hst, _, _, _, _, _, _, _, _, _, _, _, hRootNode⟩
          have hRootHKA := mkRoot_weightedHKA_wide n s w0 h c1 c2 t0
            hs ht20000 ht3root hst
          refine Or.inl ?_
          constructor
          · intro j hj
            have hj0 : j = 0 := by omega
            subst j
            rw [hRootNode]
            exact hRootHKA.2.2.1
          · intro j hj
            have hj0 : j = 0 := by omega
            subst j
            rw [hRootNode]
            simpa using hRootHKA.2.2.2
        · let i := P.leftLength - 1
          have hi : i < P.leftLength := by
            dsimp [i]
            omega
          have hidx : i + 1 = P.leftLength := by
            dsimp [i]
            omega
          have hEnd : P.leftNodes P.leftLength = N := by
            rw [← P.leftIndex_eq_length]
            exact P.leftNode_eq
          have hPathEnd : P.leftNodes (i + 1) = N := by
            rw [hidx]
            exact hEnd
          have hPathStep := P.leftStep i hi
          obtain ⟨u4s, v4s, v5s, hu4s, hv4s, hv5s,
              hv6hS, hu7wS, hRawS, hV4S, hV5S⟩ :=
            step_branch_splitCoordinates n C (P.leftNodes i)
              (P.leftNodes (i + 1)) (P.leftSiblings i)
              (P.leftWeights i) hPathStep
          obtain ⟨v4, hV4, hRaw, hHeadEq, hBound⟩ :=
            step_branch_L_le n C (P.leftNodes i)
              (P.leftNodes (i + 1)) (P.leftSiblings i)
              (P.leftWeights i) hPathStep
          have hu4eq : u4s = u4of n (postStrip n (P.leftNodes i)) := by
            omega
          have hV4S' :
              ((postStrip n (P.leftNodes i)).Vfloor n
                (u4of n (postStrip n (P.leftNodes i)))).toNat = v4s := by
            simpa [hu4eq] using hV4S
          have hV4Nat :
              ((postStrip n (P.leftNodes i)).Vfloor n
                (u4of n (postStrip n (P.leftNodes i)))).toNat = v4 := by
            rw [← hV4]
            simp
          have hv4eq : v4s = v4 := hV4S'.symm.trans hV4Nat
          have hu4 : 0 < u4of n (postStrip n (P.leftNodes i)) := by
            rw [← hu4eq]
            exact hu4s
          have hv4 : 0 < v4 := by
            rw [← hv4eq]
            exact hv4s
          have hu4w :
              u4of n (postStrip n (P.leftNodes i)) ≤
                (postStrip n (P.leftNodes i)).w := by
            rw [← hu4eq]
            omega
          have hIQ : OffInv n (P.leftNodes i) :=
            P.leftSpine.inv i (by omega)
          have hpQ : 0 < (P.leftNodes i).F.p :=
            P.leftSpine.hp i (by omega)
          have hPostIQ : OffInv n (postStrip n (P.leftNodes i)) :=
            postStrip_inv n (P.leftNodes i) hIQ
          have hpPostQ :
              0 < (postStrip n (P.leftNodes i)).F.p := by
            rw [postStrip_F]
            exact hpQ
          have hGeom :=
            weightedRunSpinePaths_branchEndpointGeometry
              n C N P hC hn6 hBig hBranch
          have hBoxQ : BoxAt' n (postStrip n (P.leftNodes i)) :=
            hGeom.1 i (by omega)
          have hNoFire :=
            weightedLeftChild_firstRowOutside n
              (postStrip n (P.leftNodes i))
              (u4of n (postStrip n (P.leftNodes i))) v4
              hu4 hv4 hu4w hBound hpPostQ hPostIQ hBoxQ hV4Nat
          have hNodeEq :
              N = (postStrip n (P.leftNodes i)).child1
                (u4of n (postStrip n (P.leftNodes i)))
                (u4of n (postStrip n (P.leftNodes i)) + v4) := by
            calc
              N = P.leftNodes (i + 1) := hPathEnd.symm
              _ = (postStrip n (P.leftNodes i)).child1
                    (u4of n (postStrip n (P.leftNodes i)))
                    (u4of n (postStrip n (P.leftNodes i)) + v4) :=
                hHeadEq
          have hFireNode : N.H N.w 1 ≤ (n : ℤ) := by
            change N.H N.w 1 ≤ (n : ℤ) at hFire
            exact hFire
          have hFireChild :
              ((postStrip n (P.leftNodes i)).child1
                  (u4of n (postStrip n (P.leftNodes i)))
                  (u4of n (postStrip n (P.leftNodes i)) + v4)).H
                ((postStrip n (P.leftNodes i)).child1
                  (u4of n (postStrip n (P.leftNodes i)))
                  (u4of n (postStrip n (P.leftNodes i)) + v4)).w 1 ≤
                (n : ℤ) := by
            simpa [hNodeEq] using hFireNode
          exact False.elim (hNoFire hFireChild)
      · have hLeftZero : P.leftLength = 0 := by omega
        have hRoot := hRootZero hLeftZero hRightZero
        rcases hRoot with
          ⟨s, w0, h, c1, c2, Y5, X2, Y2, t,
            hs, ht20000, ht3, hst, hX2, hX2pos, hY2, hY5,
            hC1, hC2, hW, hH, hw0, hh0, hsn, hN⟩
        subst N
        have hHKA := mkRoot_weightedHKA_wide n s w0 h c1 c2 t
          hs ht20000 ht3 hst
        have hPRightNode : P.rightNodes 0 =
            mkRoot s w0 h c1 c2 := by
          have h := P.rightNode_eq
          rw [P.rightIndex_eq_length, hRightZero] at h
          exact h
        refine Or.inl ?_
        constructor
        · intro j hj
          have hj0 : j = 0 := by omega
          subst j
          rw [hPRightNode]
          exact hHKA.2.2.1
        · intro j hj
          have hj0 : j = 0 := by omega
          subst j
          rw [hPRightNode]
          simpa using hHKA.2.2.2
  exact
    { leftEps := hEntry.1.1
      leftOffset := hEntry.1.2
      rightEps := hEntry.2.1
      rightOffset := hEntry.2.2
      leftHKA := by
        intro hFire
        rcases hLeftHKA hFire with ⟨hK, hA⟩ | hZero
        · exact Or.inl ⟨fun j hj _ => hK j hj, fun j hj _ => hA j hj⟩
        · exact Or.inr hZero
      rightHKA := by
        intro hFire
        rcases hRightHKA hFire with ⟨hK, hA⟩ | hZero
        · exact Or.inl ⟨fun j hj _ => hK j hj, fun j hj _ => hA j hj⟩
        · exact Or.inr hZero }


/--
Fallback leaves are wide in both dimensions. Combined with the inherited
mixed boundaries from their parent branch, this constructs their weighted
certificate using only the two wide contexts and the node invariant;
no descendant HKA data is needed.
-/
theorem weightedRunCertificate_fallback_of_inheritedBoundaries_of_ctxWideG
    (n C fuel : ℕ) (N : Node) (hC : C = 10)
    (hn6 : 1000000 ≤ n)
    (hL : LCtxWideBoxG n C 0 N) (hR : RCtxWideG n C 0 N)
    (hstep : ∃ r k, step n C N = .leaf (.fallback r) k)
    (hTop :
      ((n : ℤ) < (postStrip n N).H 1 (postStrip n N).h) ∨
      (∀ u ∈ Finset.Icc (1 : ℕ) (postStrip n N).w,
        (n : ℤ) < (postStrip n N).H u ((postStrip n N).h + 1)))
    (hRight :
      ((n : ℤ) < (postStrip n N).H (postStrip n N).w 1) ∨
      (∀ v ∈ Finset.Icc (1 : ℕ) (postStrip n N).h,
        (n : ℤ) < (postStrip n N).H ((postStrip n N).w + 1) v)) :
    WeightedRunCertificate n C (fuel + 1) N := by
  rcases hstep with ⟨r, k, hN⟩
  have hN10 : step n 10 N = .leaf (.fallback r) k := by
    simpa [hC] using hN
  have hDims :=
    weightedRunSpinePaths_fallbackNode_dims n N r k hN10
  have hInv :=
    weightedRunInvariant_of_ctxWideG_of_wideEndpoint
      n C N hL hR hn6 hDims.1 hDims.2
  exact weightedRunCertificate_leaf_of_inheritedBoundaries
    n C fuel N hInv ⟨.fallback r, k, hN⟩ hTop hRight





end Sladkey
end DirichletDivisor
