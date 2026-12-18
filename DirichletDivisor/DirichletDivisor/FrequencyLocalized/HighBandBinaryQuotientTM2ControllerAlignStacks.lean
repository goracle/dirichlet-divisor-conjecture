module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientFactorFit

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

/-!
# Divisor alignment stack snapshots

Typed stack indices, disjointness facts, and the matched, padded, and finished alignment snapshots.
-/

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
  unfold quotientAlignMarkerWord
  rfl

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

private theorem quotientAlign_count_ne_width (M : HighBandMinFacMachine) :
    quotientAlignCountStack M ≠ quotientAlignWidthStack M :=
  (quotientAlign_width_ne_count M).symm

private theorem quotientAlign_divisor_ne_count (M : HighBandMinFacMachine) :
    quotientAlignDivisorStack M ≠ quotientAlignCountStack M :=
  (quotientAlign_count_ne_divisor M).symm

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
      (Function.update_of_ne (quotientAlign_divisor_ne_width M) _ _))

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
  exact (Function.update_of_ne (quotientAlign_divisor_ne_stash M) _ _).trans
    ((Function.update_self _ _ _).trans
      (congrArg (List.cons false)
        ((Function.update_of_ne (quotientAlign_divisor_ne_count M) _ _).trans
          (Function.update_of_ne (quotientAlign_divisor_ne_width M) _ _))))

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

theorem quotientAlignFinishStacks_divisor
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M) :
    quotientAlignFinishStacks M S (quotientAlignDivisorStack M) =
      S (quotientAlignDivisorStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientAlignFinishStacks]
  exact (Function.update_of_ne (quotientAlign_divisor_ne_count M) _ _).trans
    (Function.update_of_ne (quotientAlign_divisor_ne_width M) _ _)

theorem quotientAlignFinishStacks_stash
    (M : HighBandMinFacMachine) (S : QuotientControllerGadgetStacks M) :
    quotientAlignFinishStacks M S (quotientAlignStashStack M) =
      S (quotientAlignStashStack M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  dsimp [quotientAlignFinishStacks]
  exact (Function.update_of_ne (quotientAlign_stash_ne_count M) _ _).trans
    (Function.update_of_ne (quotientAlign_stash_ne_width M) _ _)

/-- Branching on a true predicate. -/
end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
