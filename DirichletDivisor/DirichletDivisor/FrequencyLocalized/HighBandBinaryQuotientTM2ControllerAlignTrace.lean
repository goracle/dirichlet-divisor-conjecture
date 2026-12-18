module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerAlignSteps

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

/-!
# Divisor alignment loop invariants and reachability

Recursive stack snapshots, marker-count invariants, zero-padding result, and the configuration-level reachability theorem.
-/

/-- The recursive stack snapshot, structural in the width count. -/
noncomputable def quotientAlignRunStacksAux
    (M : HighBandMinFacMachine) :
    ℕ → ℕ → QuotientControllerGadgetStacks M → QuotientControllerGadgetStacks M
  | 0, _, S => quotientAlignFinishStacks M S
  | w + 1, 0, S =>
      quotientAlignRunStacksAux M w 0
        (quotientAlignPadStacks M S (List.replicate w true))
  | w + 1, e + 1, S =>
      quotientAlignRunStacksAux M w e
        (quotientAlignMatchedStacks M S
          (List.replicate w true) (List.replicate e true))

/-- The recursive stack snapshot after matching all factor bits and padding
the remaining high positions of the dividend width. -/
noncomputable def quotientAlignRunStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (w e : ℕ) :
    QuotientControllerGadgetStacks M :=
  quotientAlignRunStacksAux M w e S

theorem quotientAlignRunStacks_zero (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (e : ℕ) :
    quotientAlignRunStacks M S 0 e = quotientAlignFinishStacks M S := rfl

theorem quotientAlignRunStacks_pad (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (w : ℕ) :
    quotientAlignRunStacks M S (w + 1) 0 =
      quotientAlignRunStacks M
        (quotientAlignPadStacks M S (List.replicate w true)) w 0 := rfl

theorem quotientAlignRunStacks_matched (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (w e : ℕ) :
    quotientAlignRunStacks M S (w + 1) (e + 1) =
      quotientAlignRunStacks M
        (quotientAlignMatchedStacks M S
          (List.replicate w true) (List.replicate e true)) w e := rfl

/-- Typed words of width markers (on the stash stack) and zeroes (on sD). -/
def quotientAlignStashWord (M : HighBandMinFacMachine) (n : ℕ) :
    List (QuotientLiftGlobalAlphabet M (quotientAlignStashStack M)) :=
  List.replicate n true

def quotientAlignDivisorWord (M : HighBandMinFacMachine) (n : ℕ) :
    List (QuotientLiftGlobalAlphabet M (quotientAlignDivisorStack M)) :=
  List.replicate n false

theorem quotientAlignStashWord_succ_append (M : HighBandMinFacMachine) (n : ℕ)
    (X : List (QuotientLiftGlobalAlphabet M (quotientAlignStashStack M))) :
    quotientAlignStashWord M (n + 1) ++ X =
      quotientAlignStashWord M n ++
        (List.cons (α := QuotientLiftGlobalAlphabet M (quotientAlignStashStack M)) true X) := by
  induction n with
  | zero => rfl
  | succ n ih => exact congrArg (List.cons (α := QuotientLiftGlobalAlphabet M (quotientAlignStashStack M)) true) ih

theorem quotientAlignDivisorWord_succ_append (M : HighBandMinFacMachine) (n : ℕ)
    (X : List (QuotientLiftGlobalAlphabet M (quotientAlignDivisorStack M))) :
    quotientAlignDivisorWord M (n + 1) ++ X =
      quotientAlignDivisorWord M n ++
        (List.cons (α := QuotientLiftGlobalAlphabet M (quotientAlignDivisorStack M)) false X) := by
  induction n with
  | zero => rfl
  | succ n ih => exact congrArg (List.cons (α := QuotientLiftGlobalAlphabet M (quotientAlignDivisorStack M)) false) ih

/-- Under the no-overflow precondition, alignment consumes all
dividend-width markers. -/
theorem quotientAlignRunStacks_width
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (w e : ℕ) (he : e ≤ w) :
    quotientAlignRunStacks M S w e
      (quotientAlignWidthStack M) = [] := by
  induction w generalizing S e with
  | zero => exact quotientAlignFinishStacks_width M S
  | succ w ih =>
      cases e with
      | zero =>
          exact ih (S := quotientAlignPadStacks M S (List.replicate w true))
            (e := 0) (by omega)
      | succ e =>
          exact ih (S := quotientAlignMatchedStacks M S
            (List.replicate w true) (List.replicate e true)) (e := e) (by omega)

/-- Under the no-overflow precondition, alignment consumes all factor-length
markers. -/
theorem quotientAlignRunStacks_count
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (w e : ℕ) (he : e ≤ w) :
    quotientAlignRunStacks M S w e
      (quotientAlignCountStack M) = [] := by
  induction w generalizing S e with
  | zero => exact quotientAlignFinishStacks_count M S
  | succ w ih =>
      cases e with
      | zero =>
          exact ih (S := quotientAlignPadStacks M S (List.replicate w true))
            (e := 0) (by omega)
      | succ e =>
          exact ih (S := quotientAlignMatchedStacks M S
            (List.replicate w true) (List.replicate e true)) (e := e) (by omega)

/-- Under the no-overflow precondition, the completed alignment has exactly
one stored width marker for every dividend position. -/
theorem quotientAlignRunStacks_stash
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (w e : ℕ) (he : e ≤ w) :
    quotientAlignRunStacks M S w e
      (quotientAlignStashStack M) =
        quotientAlignStashWord M w ++ S (quotientAlignStashStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction w generalizing S e with
  | zero =>
      exact (quotientAlignFinishStacks_stash M S).trans
        (List.nil_append _).symm
  | succ w ih =>
      cases e with
      | zero =>
          have h1 := ih (S := quotientAlignPadStacks M S (List.replicate w true))
            (e := 0) (by omega)
          exact h1.trans
            ((congrArg (fun l => quotientAlignStashWord M w ++ l)
              (quotientAlignPadStacks_stash M S _)).trans
              (quotientAlignStashWord_succ_append M w _).symm)
      | succ e =>
          have h1 := ih (S := quotientAlignMatchedStacks M S
            (List.replicate w true) (List.replicate e true)) (e := e) (by omega)
          exact h1.trans
            ((congrArg (fun l => quotientAlignStashWord M w ++ l)
              (quotientAlignMatchedStacks_stash M S _ _)).trans
              (quotientAlignStashWord_succ_append M w _).symm)

/-- The completed alignment pads precisely the width surplus with zeroes. -/
theorem quotientAlignRunStacks_divisor
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (w e : ℕ) (he : e ≤ w) :
    quotientAlignRunStacks M S w e
      (quotientAlignDivisorStack M) =
        quotientAlignDivisorWord M (w - e) ++
          S (quotientAlignDivisorStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction w generalizing S e with
  | zero =>
      have he0 : e = 0 := by omega
      subst he0
      exact (quotientAlignFinishStacks_divisor M S).trans
        (List.nil_append _).symm
  | succ w ih =>
      cases e with
      | zero =>
          have h1 := ih (S := quotientAlignPadStacks M S (List.replicate w true))
            (e := 0) (by omega)
          exact h1.trans
            ((congrArg (fun l => quotientAlignDivisorWord M (w - 0) ++ l)
              (quotientAlignPadStacks_divisor M S _)).trans
              (quotientAlignDivisorWord_succ_append M w _).symm)
      | succ e =>
          have h1 := ih (S := quotientAlignMatchedStacks M S
            (List.replicate w true) (List.replicate e true)) (e := e) (by omega)
          have hsub : w + 1 - (e + 1) = w - e := by omega
          rw [hsub]
          exact h1.trans
            (congrArg (fun l => quotientAlignDivisorWord M (w - e) ++ l)
              (quotientAlignMatchedStacks_divisor M S _ _))

private theorem highBandMinFacQuotientProgram_alignDivisor
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M (Sum.inr quotientAlignDivisorLabel) =
      quotientAlignDivisorStmt M := rfl

/-- One alignment-statement execution is an edge of the combined table. -/
private theorem quotientAlignDivisor_edge
    (M : HighBandMinFacMachine) (state : Option Bool)
    (S : QuotientControllerGadgetStacks M)
    (c : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M))
    (hStep : Turing.TM2.stepAux (quotientAlignDivisorStmt M)
      (quotientEmbedState M state) S = c) :
    c ∈ Turing.TM2.step (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientAlignDivisorLabel)
        var := quotientEmbedState M state
        stk := S } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  change c ∈ some (Turing.TM2.stepAux
    (highBandMinFacQuotientProgram M (Sum.inr quotientAlignDivisorLabel))
    (quotientEmbedState M state) S)
  rw [highBandMinFacQuotientProgram_alignDivisor, hStep]
  rfl

/-- Execute divisor alignment in the combined finite table. Starting with
w width markers and e factor markers (e ≤ w), the loop zero-pads the width
surplus, stashes all width markers on sNT, empties sW and sCNT, and enters
the width-restoration phase. -/
theorem quotientAlignDivisor_reaches
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : Option Bool) (w e : ℕ) (he : e ≤ w)
    (hWidth : S (quotientAlignWidthStack M) = List.replicate w true)
    (hCount : S (quotientAlignCountStack M) = List.replicate e true) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientAlignDivisorLabel)
        var := quotientEmbedState M state
        stk := S }
      { l := some (Sum.inr quotientRestoreWidthLabel)
        var := quotientEmbedState M none
        stk := quotientAlignRunStacks M S w e } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction w generalizing e S state with
  | zero =>
      have he0 : e = 0 := by omega
      subst he0
      have hW : S (quotientAlignWidthStack M) = [] := hWidth
      have hC : S (quotientAlignCountStack M) = [] := hCount
      exact Relation.ReflTransGen.single
        (quotientAlignDivisor_edge M state S _
          (quotientAlignDivisorStmt_done_step M S state hW hC))
  | succ w ih =>
      cases e with
      | zero =>
          have hWidth' :
              S (quotientAlignWidthStack M) = true :: List.replicate w true :=
            hWidth
          have hCount' : S (quotientAlignCountStack M) = [] := hCount
          have hEdge := quotientAlignDivisor_edge M state S _
            (quotientAlignDivisorStmt_pad_step M S state (List.replicate w true)
              hWidth' hCount')
          have hRest := ih
            (S := quotientAlignPadStacks M S (List.replicate w true))
            (state := none) (e := 0) (by omega)
            (quotientAlignPadStacks_width M S _)
            (quotientAlignPadStacks_count M S _)
          exact Relation.ReflTransGen.head hEdge hRest
      | succ e =>
          have he' : e ≤ w := by omega
          have hWidth' :
              S (quotientAlignWidthStack M) = true :: List.replicate w true :=
            hWidth
          have hCount' :
              S (quotientAlignCountStack M) = true :: List.replicate e true :=
            hCount
          have hEdge := quotientAlignDivisor_edge M state S _
            (quotientAlignDivisorStmt_matched_step M S state
              (List.replicate w true) (List.replicate e true) hWidth' hCount')
          have hRest := ih
            (S := quotientAlignMatchedStacks M S
              (List.replicate w true) (List.replicate e true))
            (state := some true) (e := e) he'
            (quotientAlignMatchedStacks_width M S _ _)
            (quotientAlignMatchedStacks_count M S _ _)
          exact Relation.ReflTransGen.head hEdge hRest

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
