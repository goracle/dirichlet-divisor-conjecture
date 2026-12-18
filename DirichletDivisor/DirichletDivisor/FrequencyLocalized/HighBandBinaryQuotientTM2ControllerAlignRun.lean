module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientFactorFit

@[expose] public section

/-!
# Arbitrary-length divisor-width alignment

The factor is saved MSB-first on sQ while sCNT records its bit length.
The dividend width is held on sW. This loop consumes the two marker stacks
in parallel. Matched positions are stashed on sNT; positions remaining after
the factor markers are exhausted are zero-padded on sD. The width markers
can then be restored before the factor bits are transferred to sD.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

abbrev quotientAlignWidthIndex : Fin nStacks := ⟨sW, by decide⟩
abbrev quotientAlignCountIndex : Fin nStacks := ⟨sCNT, by decide⟩
abbrev quotientAlignDivisorIndex : Fin nStacks := ⟨sD, by decide⟩
abbrev quotientAlignStashIndex : Fin nStacks := ⟨sNT, by decide⟩

def quotientAlignWidthStack (M : HighBandMinFacMachine) :=
  quotientStack M quotientAlignWidthIndex

def quotientAlignCountStack (M : HighBandMinFacMachine) :=
  quotientStack M quotientAlignCountIndex

def quotientAlignDivisorStack (M : HighBandMinFacMachine) :=
  quotientStack M quotientAlignDivisorIndex

def quotientAlignStashStack (M : HighBandMinFacMachine) :=
  quotientStack M quotientAlignStashIndex

def quotientAlignMarkerWord (M : HighBandMinFacMachine) (n : ℕ) :
    List (QuotientLiftGlobalAlphabet M (quotientAlignWidthStack M)) :=
  List.replicate n true

theorem quotientAlignMarkerWord_succ (M : HighBandMinFacMachine) (n : ℕ) :
    quotientAlignMarkerWord M (n + 1) =
      true :: quotientAlignMarkerWord M n := by
  simp [quotientAlignMarkerWord, List.replicate_succ]

private theorem quotientAlign_width_ne_count (M : HighBandMinFacMachine) :
    quotientAlignWidthStack M ≠ quotientAlignCountStack M := by
  intro h
  have hidx := quotientStack_injective M h
  exact (by decide : quotientAlignWidthIndex ≠ quotientAlignCountIndex) hidx

private theorem quotientAlign_width_ne_divisor (M : HighBandMinFacMachine) :
    quotientAlignWidthStack M ≠ quotientAlignDivisorStack M := by
  intro h
  have hidx := quotientStack_injective M h
  exact (by decide : quotientAlignWidthIndex ≠ quotientAlignDivisorIndex) hidx

private theorem quotientAlign_width_ne_stash (M : HighBandMinFacMachine) :
    quotientAlignWidthStack M ≠ quotientAlignStashStack M := by
  intro h
  have hidx := quotientStack_injective M h
  exact (by decide : quotientAlignWidthIndex ≠ quotientAlignStashIndex) hidx

private theorem quotientAlign_count_ne_divisor (M : HighBandMinFacMachine) :
    quotientAlignCountStack M ≠ quotientAlignDivisorStack M := by
  intro h
  have hidx := quotientStack_injective M h
  exact (by decide : quotientAlignCountIndex ≠ quotientAlignDivisorIndex) hidx

private theorem quotientAlign_count_ne_stash (M : HighBandMinFacMachine) :
    quotientAlignCountStack M ≠ quotientAlignStashStack M := by
  intro h
  have hidx := quotientStack_injective M h
  exact (by decide : quotientAlignCountIndex ≠ quotientAlignStashIndex) hidx

private theorem quotientAlign_divisor_ne_stash (M : HighBandMinFacMachine) :
    quotientAlignDivisorStack M ≠ quotientAlignStashStack M := by
  intro h
  have hidx := quotientStack_injective M h
  exact (by decide : quotientAlignDivisorIndex ≠ quotientAlignStashIndex) hidx

private theorem quotientAlign_divisor_ne_width (M : HighBandMinFacMachine) :
    quotientAlignDivisorStack M ≠ quotientAlignWidthStack M :=
  (quotientAlign_width_ne_divisor M).symm

private theorem quotientAlign_stash_ne_count (M : HighBandMinFacMachine) :
    quotientAlignStashStack M ≠ quotientAlignCountStack M :=
  (quotientAlign_count_ne_stash M).symm

private theorem quotientAlign_stash_ne_width (M : HighBandMinFacMachine) :
    quotientAlignStashStack M ≠ quotientAlignWidthStack M :=
  (quotientAlign_width_ne_stash M).symm

private theorem quotientAlign_stash_ne_divisor (M : HighBandMinFacMachine) :
    quotientAlignStashStack M ≠ quotientAlignDivisorStack M :=
  (quotientAlign_divisor_ne_stash M).symm

/-- Snapshot after consuming one width marker and one factor-length marker.
No divisor padding is needed in a matched position. -/
noncomputable def quotientAlignMatchedStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (widthTail countTail : List Bool) :
    QuotientControllerGadgetStacks M := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  classical
  let S₁ := Function.update S (quotientAlignWidthStack M) widthTail
  let S₂ := Function.update S₁ (quotientAlignCountStack M) countTail
  exact Function.update S₂ (quotientAlignStashStack M)
    (true :: S₂ (quotientAlignStashStack M))

/-- Snapshot after consuming a width marker when the factor has no more
bits: add a zero to sD and preserve the width marker on sNT. -/
noncomputable def quotientAlignPadStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (widthTail : List Bool) :
    QuotientControllerGadgetStacks M := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  classical
  let S₁ := Function.update S (quotientAlignWidthStack M) widthTail
  let S₂ := Function.update S₁ (quotientAlignCountStack M) []
  let S₃ := Function.update S₂ (quotientAlignDivisorStack M)
    (false :: S₂ (quotientAlignDivisorStack M))
  exact Function.update S₃ (quotientAlignStashStack M)
    (true :: S₃ (quotientAlignStashStack M))

/-- Snapshot after both marker stacks are exhausted. -/
noncomputable def quotientAlignFinishStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    QuotientControllerGadgetStacks M := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  classical
  exact Function.update
    (Function.update S (quotientAlignWidthStack M) [])
    (quotientAlignCountStack M) []

theorem quotientAlignMatchedStacks_width
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (widthTail countTail : List Bool) :
    quotientAlignMatchedStacks M S widthTail countTail
      (quotientAlignWidthStack M) = widthTail := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientAlignMatchedStacks]
  exact (Function.update_of_ne (quotientAlign_width_ne_stash M) _ _).trans
    ((Function.update_of_ne (quotientAlign_width_ne_count M) _ _).trans
      (Function.update_self _ _ _))

theorem quotientAlignMatchedStacks_count
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (widthTail countTail : List Bool) :
    quotientAlignMatchedStacks M S widthTail countTail
      (quotientAlignCountStack M) = countTail := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientAlignMatchedStacks]
  exact (Function.update_of_ne (quotientAlign_count_ne_stash M) _ _).trans
    (Function.update_self _ _ _)

theorem quotientAlignMatchedStacks_divisor
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (widthTail countTail : List Bool) :
    quotientAlignMatchedStacks M S widthTail countTail
      (quotientAlignDivisorStack M) =
        S (quotientAlignDivisorStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientAlignMatchedStacks]
  exact (Function.update_of_ne (quotientAlign_divisor_ne_stash M) _ _).trans
    ((Function.update_of_ne (quotientAlign_divisor_ne_count M) _ _).trans
      ((Function.update_of_ne (quotientAlign_divisor_ne_width M) _ _).trans
        (Function.update_self _ _ _)))

theorem quotientAlignMatchedStacks_stash
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (widthTail countTail : List Bool) :
    quotientAlignMatchedStacks M S widthTail countTail
      (quotientAlignStashStack M) =
        true :: S (quotientAlignStashStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientAlignMatchedStacks]
  rw [Function.update_self]
  exact congrArg (List.cons true)
    ((Function.update_of_ne (quotientAlign_stash_ne_count M) _ _).trans
      (Function.update_of_ne (quotientAlign_stash_ne_width M) _ _))

theorem quotientAlignPadStacks_width
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (widthTail : List Bool) :
    quotientAlignPadStacks M S widthTail (quotientAlignWidthStack M) =
      widthTail := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientAlignPadStacks]
  exact (Function.update_of_ne (quotientAlign_width_ne_stash M) _ _).trans
    ((Function.update_of_ne (quotientAlign_width_ne_divisor M) _ _).trans
      ((Function.update_of_ne (quotientAlign_width_ne_count M) _ _).trans
        (Function.update_self _ _ _)))

theorem quotientAlignPadStacks_count
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (widthTail : List Bool) :
    quotientAlignPadStacks M S widthTail (quotientAlignCountStack M) = [] := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientAlignPadStacks]
  exact (Function.update_of_ne (quotientAlign_count_ne_stash M) _ _).trans
    ((Function.update_of_ne (quotientAlign_count_ne_divisor M) _ _).trans
      (Function.update_self _ _ _))

theorem quotientAlignPadStacks_divisor
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (widthTail : List Bool) :
    quotientAlignPadStacks M S widthTail (quotientAlignDivisorStack M) =
      false :: S (quotientAlignDivisorStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientAlignPadStacks]
  rw [Function.update_self]
  exact congrArg (List.cons false)
    ((Function.update_of_ne (quotientAlign_divisor_ne_stash M) _ _).trans
      ((Function.update_of_ne (quotientAlign_divisor_ne_count M) _ _).trans
        (Function.update_of_ne (quotientAlign_divisor_ne_width M) _ _)))

theorem quotientAlignPadStacks_stash
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M)
    (widthTail : List Bool) :
    quotientAlignPadStacks M S widthTail (quotientAlignStashStack M) =
      true :: S (quotientAlignStashStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientAlignPadStacks]
  rw [Function.update_self]
  exact congrArg (List.cons true)
    ((Function.update_of_ne (quotientAlign_stash_ne_divisor M) _ _).trans
      ((Function.update_of_ne (quotientAlign_stash_ne_count M) _ _).trans
        (Function.update_of_ne (quotientAlign_stash_ne_width M) _ _)))

theorem quotientAlignFinishStacks_width
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M) :
    quotientAlignFinishStacks M S (quotientAlignWidthStack M) = [] := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientAlignFinishStacks]
  exact (Function.update_of_ne (quotientAlign_width_ne_count M) _ _).trans
    (Function.update_self _ _ _)

theorem quotientAlignFinishStacks_count
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M) :
    quotientAlignFinishStacks M S (quotientAlignCountStack M) = [] := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientAlignFinishStacks]
  exact Function.update_self _ _ _

/-- The matched-marker transition: consume one marker from each input and
stash one marker on sNT. -/
theorem quotientAlignDivisorStmt_matched_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (widthTail countTail : List Bool)
    (hWidth : S (quotientAlignWidthStack M) = true :: widthTail)
    (hCount : S (quotientAlignCountStack M) = true :: countTail) :
    Turing.TM2.stepAux
      (quotientAlignDivisorStmt M) (quotientEmbedState M none) S =
      { l := some (Sum.inr quotientAlignDivisorLabel)
        var := quotientEmbedState M (some true)
        stk := quotientAlignMatchedStacks M S widthTail countTail } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  first
    | rfl
    | (simp [quotientAlignDivisorStmt, quotientAlignMatchedStacks,
        quotientAlignWidthStack, quotientAlignCountStack,
        quotientAlignDivisorStack, quotientAlignStashStack,
        quotientAlignWidthIndex, quotientAlignCountIndex,
        quotientAlignDivisorIndex, quotientAlignStashIndex,
        quotientStack, quotientEmbedState, Turing.TM2.stepAux,
        Function.update, hWidth, hCount])

/-- The padding transition: consume one width marker, find no factor marker,
push a zero onto sD, and stash the width marker on sNT. -/
theorem quotientAlignDivisorStmt_pad_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (widthTail : List Bool)
    (hWidth : S (quotientAlignWidthStack M) = true :: widthTail)
    (hCount : S (quotientAlignCountStack M) = []) :
    Turing.TM2.stepAux
      (quotientAlignDivisorStmt M) (quotientEmbedState M none) S =
      { l := some (Sum.inr quotientAlignDivisorLabel)
        var := quotientEmbedState M none
        stk := quotientAlignPadStacks M S widthTail } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  first
    | rfl
    | (simp [quotientAlignDivisorStmt, quotientAlignPadStacks,
        quotientAlignWidthStack, quotientAlignCountStack,
        quotientAlignDivisorStack, quotientAlignStashStack,
        quotientAlignWidthIndex, quotientAlignCountIndex,
        quotientAlignDivisorIndex, quotientAlignStashIndex,
        quotientStack, quotientEmbedState, Turing.TM2.stepAux,
        Function.update, hWidth, hCount])

/-- Once both marker stacks are empty, alignment advances to width restore. -/
theorem quotientAlignDivisorStmt_done_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (hWidth : S (quotientAlignWidthStack M) = [])
    (hCount : S (quotientAlignCountStack M) = []) :
    Turing.TM2.stepAux
      (quotientAlignDivisorStmt M) (quotientEmbedState M none) S =
      { l := some (Sum.inr quotientRestoreWidthLabel)
        var := quotientEmbedState M none
        stk := quotientAlignFinishStacks M S } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  first
    | rfl
    | (simp [quotientAlignDivisorStmt, quotientAlignFinishStacks,
        quotientAlignWidthStack, quotientAlignCountStack,
        quotientAlignWidthIndex, quotientAlignCountIndex,
        quotientStack, quotientEmbedState, Turing.TM2.stepAux,
        Function.update, hWidth, hCount])

/-- The recursive stack snapshot after matching all factor bits and padding
the remaining high positions of the dividend width. -/
noncomputable def quotientAlignRunStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    ℕ → ℕ → QuotientControllerGadgetStacks M
  | 0, _ => quotientAlignFinishStacks M S
  | w + 1, 0 =>
      quotientAlignRunStacks M
        (quotientAlignPadStacks M S (List.replicate w true)) w 0
  | w + 1, e + 1 =>
      quotientAlignRunStacks M
        (quotientAlignMatchedStacks M S
          (List.replicate w true) (List.replicate e true)) w e
termination_by w _ => w

/-- Under the no-overflow precondition, alignment consumes all
dividend-width markers. -/
theorem quotientAlignRunStacks_width
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (w e : ℕ) (he : e ≤ w) :
    quotientAlignRunStacks M S w e
      (quotientAlignWidthStack M) = [] := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction w generalizing e S with
  | zero =>
      have he0 : e = 0 := by omega
      subst e
      simp [quotientAlignRunStacks, quotientAlignFinishStacks,
        quotientAlignWidthStack]
  | succ w ih =>
      cases e with
      | zero =>
          rw [quotientAlignRunStacks]
          exact ih _ 0 (by omega)
      | succ e =>
          rw [quotientAlignRunStacks]
          exact ih _ (e + 1) (by omega)

/-- Under the no-overflow precondition, alignment consumes all factor-length
markers. -/
theorem quotientAlignRunStacks_count
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (w e : ℕ) (he : e ≤ w) :
    quotientAlignRunStacks M S w e
      (quotientAlignCountStack M) = [] := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction w generalizing e S with
  | zero =>
      have he0 : e = 0 := by omega
      subst e
      simp [quotientAlignRunStacks, quotientAlignFinishStacks,
        quotientAlignCountStack]
  | succ w ih =>
      cases e with
      | zero =>
          rw [quotientAlignRunStacks]
          exact ih 0 _ (by omega)
      | succ e =>
          rw [quotientAlignRunStacks]
          exact ih (e + 1) _ (by omega)

/-- Under the no-overflow precondition, the completed alignment has exactly
one stored width marker for every dividend position. -/
theorem quotientAlignRunStacks_stash
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (w e : ℕ) (he : e ≤ w) :
    quotientAlignRunStacks M S w e
      (quotientAlignStashStack M) =
        List.replicate w true ++ S (quotientAlignStashStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction w generalizing e S with
  | zero =>
      have he0 : e = 0 := by omega
      subst e
      simp [quotientAlignRunStacks, quotientAlignFinishStacks,
        quotientAlignStashStack, quotientAlignWidthStack,
        quotientAlignCountStack, quotientStack, Function.update_apply]
  | succ w ih =>
      cases e with
      | zero =>
          rw [quotientAlignRunStacks]
          rw [ih (quotientAlignPadStacks M S (List.replicate w true)) 0 (by omega)]
          rw [quotientAlignPadStacks_stash]
          simp [List.replicate_succ, List.append_assoc]
      | succ e =>
          have he' : e ≤ w := by omega
          rw [quotientAlignRunStacks]
          rw [ih e
            (quotientAlignMatchedStacks M S
              (List.replicate w true) (List.replicate e true)) he']
          rw [quotientAlignMatchedStacks_stash]
          simp [List.replicate_succ, List.append_assoc]

/-- The completed alignment pads precisely the width surplus with zeroes. -/
theorem quotientAlignRunStacks_divisor
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (w e : ℕ) (he : e ≤ w) :
    quotientAlignRunStacks M S w e
      (quotientAlignDivisorStack M) =
        List.replicate (w - e) false ++
          S (quotientAlignDivisorStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction w generalizing e S with
  | zero =>
      have he0 : e = 0 := by omega
      subst e
      simp [quotientAlignRunStacks, quotientAlignFinishStacks,
        quotientAlignDivisorStack, quotientAlignWidthStack,
        quotientAlignCountStack, quotientStack, Function.update_apply]
  | succ w ih =>
      cases e with
      | zero =>
          rw [quotientAlignRunStacks]
          rw [ih (quotientAlignPadStacks M S (List.replicate w true)) 0 (by omega)]
          rw [quotientAlignPadStacks_divisor]
          simp [List.replicate_succ, List.append_assoc]
      | succ e =>
          have he' : e ≤ w := by omega
          rw [quotientAlignRunStacks]
          rw [ih
            (quotientAlignMatchedStacks M S
              (List.replicate w true) (List.replicate e true)) e he']
          rw [quotientAlignMatchedStacks_divisor]
          simp [Nat.succ_sub_succ_eq_sub]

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
      subst e
      have hW : S (quotientAlignWidthStack M) = [] := by
        simpa using hWidth
      have hC : S (quotientAlignCountStack M) = [] := by
        simpa using hCount
      have hStep := quotientAlignDivisorStmt_done_step M S hW hC
      have hEdge :
          ({ l := some (Sum.inr quotientRestoreWidthLabel)
             var := quotientEmbedState M none
             stk := quotientAlignRunStacks M S 0 0 } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientAlignDivisorLabel)
              var := quotientEmbedState M state
              stk := S } := by
        change
          ({ l := some (Sum.inr quotientRestoreWidthLabel)
             var := quotientEmbedState M none
             stk := quotientAlignRunStacks M S 0 0 } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          some (Turing.TM2.stepAux
            (highBandMinFacQuotientProgram M
              (Sum.inr quotientAlignDivisorLabel))
            (quotientEmbedState M state) S)
        rw [show highBandMinFacQuotientProgram M
          (Sum.inr quotientAlignDivisorLabel) = quotientAlignDivisorStmt M from rfl]
        cases state <;> simpa [highBandMinFacQuotientProgram,
          highBandMinFacQuotientWrapper, quotientAlignDivisorLabel,
          Turing.TM2.stepAux] using hStep
      exact Relation.ReflTransGen.single hEdge
  | succ w ih =>
      cases e with
      | zero =>
          have hWidth' :
              S (quotientAlignWidthStack M) =
                true :: List.replicate w true := by
            simpa [List.replicate_succ] using hWidth
          have hCount' : S (quotientAlignCountStack M) = [] := by
            simpa using hCount
          have hStep := quotientAlignDivisorStmt_pad_step
            M S (List.replicate w true) hWidth' hCount'
          let S' := quotientAlignPadStacks M S (List.replicate w true)
          have hW' : S' (quotientAlignWidthStack M) =
              List.replicate w true := by
            simpa [S'] using quotientAlignPadStacks_width M S _
          have hC' : S' (quotientAlignCountStack M) =
              List.replicate 0 true := by
            simpa [S'] using quotientAlignPadStacks_count M S _
          have hRest := ih S' 0 (by omega) hW' hC'
          have hEdge :
              ({ l := some (Sum.inr quotientAlignDivisorLabel)
                 var := quotientEmbedState M none
                 stk := S' } :
                Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
                  (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
              Turing.TM2.step (highBandMinFacQuotientProgram M)
                { l := some (Sum.inr quotientAlignDivisorLabel)
                  var := quotientEmbedState M state
                  stk := S } := by
            change
              ({ l := some (Sum.inr quotientAlignDivisorLabel)
                 var := quotientEmbedState M none
                 stk := S' } :
                Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
                  (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
              some (Turing.TM2.stepAux
                (highBandMinFacQuotientProgram M
                  (Sum.inr quotientAlignDivisorLabel))
                (quotientEmbedState M state) S)
            rw [show highBandMinFacQuotientProgram M
              (Sum.inr quotientAlignDivisorLabel) = quotientAlignDivisorStmt M from rfl]
            cases state <;> simpa [highBandMinFacQuotientProgram,
              highBandMinFacQuotientWrapper, quotientAlignDivisorLabel,
              quotientAlignDivisorStmt, quotientAlignPadStacks,
              quotientAlignWidthStack, quotientAlignCountStack,
              quotientAlignDivisorStack, quotientAlignStashStack,
              quotientStack, quotientEmbedState, Turing.TM2.stepAux,
              Function.update, hWidth', hCount'] using hStep
          exact Relation.ReflTransGen.head hEdge hRest
      | succ e =>
          have he' : e ≤ w := by omega
          have hWidth' :
              S (quotientAlignWidthStack M) =
                true :: List.replicate w true := by
            simpa [List.replicate_succ] using hWidth
          have hCount' :
              S (quotientAlignCountStack M) =
                true :: List.replicate e true := by
            simpa [List.replicate_succ] using hCount
          have hStep := quotientAlignDivisorStmt_matched_step
            M S (List.replicate w true) (List.replicate e true)
            hWidth' hCount'
          let S' := quotientAlignMatchedStacks M S
            (List.replicate w true) (List.replicate e true)
          have hW' : S' (quotientAlignWidthStack M) =
              List.replicate w true := by
            simpa [S'] using quotientAlignMatchedStacks_width M S _ _
          have hC' : S' (quotientAlignCountStack M) =
              List.replicate e true := by
            simpa [S'] using quotientAlignMatchedStacks_count M S _ _
          have hRest := ih S' e he' hW' hC'
          have hEdge :
              ({ l := some (Sum.inr quotientAlignDivisorLabel)
                 var := quotientEmbedState M (some true)
                 stk := S' } :
                Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
                  (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
              Turing.TM2.step (highBandMinFacQuotientProgram M)
                { l := some (Sum.inr quotientAlignDivisorLabel)
                  var := quotientEmbedState M state
                  stk := S } := by
            change
              ({ l := some (Sum.inr quotientAlignDivisorLabel)
                 var := quotientEmbedState M (some true)
                 stk := S' } :
                Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
                  (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
              some (Turing.TM2.stepAux
                (highBandMinFacQuotientProgram M
                  (Sum.inr quotientAlignDivisorLabel))
                (quotientEmbedState M state) S)
            rw [show highBandMinFacQuotientProgram M
              (Sum.inr quotientAlignDivisorLabel) = quotientAlignDivisorStmt M from rfl]
            cases state <;> simpa [highBandMinFacQuotientProgram,
              highBandMinFacQuotientWrapper, quotientAlignDivisorLabel,
              quotientAlignDivisorStmt, quotientAlignMatchedStacks,
              quotientAlignWidthStack, quotientAlignCountStack,
              quotientAlignDivisorStack, quotientAlignStashStack,
              quotientStack, quotientEmbedState, Turing.TM2.stepAux,
              Function.update, hWidth', hCount'] using hStep
          exact Relation.ReflTransGen.head hEdge hRest

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
