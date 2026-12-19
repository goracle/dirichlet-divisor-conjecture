module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2MinFacCall

@[expose] public section

/-!
# Public-input initialization for the combined minFac/quotient machine

The combined machine's first two persistent-controller phases copy the
public binary input to scratch and restore it while building the persistent
cofactor. This module composes those real TM2 transitions with dividend
preparation and the actual minFac/quotient factor round.

The input remains on the embedded minFac input stack; the persistent
cofactor is a separate copy. The quotient scratch region remains empty until
the dividend-preparation and division phases begin.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2InitialInput

open Computability
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2MinFacCall
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

abbrev PersistentStacks (M : HighBandMinFacMachine) :=
  ∀ k : PersistentControllerStackIndex M,
    List (PersistentControllerAlphabet M k)

abbrev PersistentCfg (M : HighBandMinFacMachine) :=
  Turing.TM2.Cfg (PersistentControllerAlphabet M)
    (PersistentControllerLabel M) (PersistentControllerState M)

abbrev persistentInputStack (M : HighBandMinFacMachine) :
    PersistentControllerStackIndex M :=
  Sum.inl M.machine.tm.k₀

abbrev persistentCofactorStack (M : HighBandMinFacMachine) :
    PersistentControllerStackIndex M :=
  Sum.inr (true, false)

abbrev persistentCopyScratchStack (M : HighBandMinFacMachine) :
    PersistentControllerStackIndex M :=
  Sum.inr (true, true)

abbrev persistentNextInputStack (M : HighBandMinFacMachine) :
    PersistentControllerStackIndex M :=
  Sum.inr (false, false)

/-- One iteration of the persistent next-input load loop. -/
def persistentLoadInputPushStacks
    (M : HighBandMinFacMachine) (S : PersistentStacks M)
    (x : PersistentControllerAlphabet M (persistentInputStack M))
    (xs : List (PersistentControllerAlphabet M (persistentInputStack M))) :
    PersistentStacks M :=
  let S₁ := Function.update S (persistentNextInputStack M) xs
  Function.update S₁ (persistentInputStack M)
    (x :: S₁ (persistentInputStack M))

/-- The terminating next-input load snapshot. -/
def persistentLoadInputDoneStacks
    (M : HighBandMinFacMachine) (S : PersistentStacks M) :
    PersistentStacks M :=
  Function.update S (persistentNextInputStack M) []

/-- Complete stack snapshot after loading every symbol from the next-input
buffer into the embedded minFac input stack. -/
noncomputable def persistentLoadInputRunStacks
    (M : HighBandMinFacMachine) (S : PersistentStacks M) :
    List (PersistentControllerAlphabet M (persistentInputStack M)) →
      PersistentStacks M
  | [] => persistentLoadInputDoneStacks M S
  | x :: xs =>
      persistentLoadInputRunStacks M
        (persistentLoadInputPushStacks M S x xs) xs

/-- One iteration of the persistent input-copy loop. -/
def persistentCopyInputPushStacks
    (M : HighBandMinFacMachine) (S : PersistentStacks M)
    (x : PersistentControllerAlphabet M (persistentInputStack M))
    (xs : List (PersistentControllerAlphabet M (persistentInputStack M))) :
    PersistentStacks M :=
  let S₁ := Function.update S (persistentInputStack M) xs
  Function.update S₁ (persistentCopyScratchStack M)
    (x :: S₁ (persistentCopyScratchStack M))

def persistentCopyInputDoneStacks
    (M : HighBandMinFacMachine) (S : PersistentStacks M) :
    PersistentStacks M :=
  Function.update S (persistentInputStack M) []

/-- Complete stack snapshot after copying every input symbol to scratch. -/
noncomputable def persistentCopyInputRunStacks
    (M : HighBandMinFacMachine) (S : PersistentStacks M) :
    List (PersistentControllerAlphabet M (persistentInputStack M)) →
      PersistentStacks M
  | [] => persistentCopyInputDoneStacks M S
  | x :: xs =>
      persistentCopyInputRunStacks M
        (persistentCopyInputPushStacks M S x xs) xs

/-- One restoration iteration pushes a popped scratch symbol onto both the
original input and the persistent cofactor. -/
def persistentRestoreInputPushStacks
    (M : HighBandMinFacMachine) (S : PersistentStacks M)
    (x : PersistentControllerAlphabet M (persistentCopyScratchStack M))
    (xs : List (PersistentControllerAlphabet M (persistentCopyScratchStack M))) :
    PersistentStacks M :=
  let S₁ := Function.update S (persistentCopyScratchStack M) xs
  let S₂ := Function.update S₁ (persistentInputStack M)
    (x :: S₁ (persistentInputStack M))
  Function.update S₂ (persistentCofactorStack M)
    (x :: S₂ (persistentCofactorStack M))

def persistentRestoreInputDoneStacks
    (M : HighBandMinFacMachine) (S : PersistentStacks M) :
    PersistentStacks M :=
  Function.update S (persistentCopyScratchStack M) []

/-- Complete restoration of a reversed scratch word. -/
noncomputable def persistentRestoreInputRunStacks
    (M : HighBandMinFacMachine) (S : PersistentStacks M) :
    List (PersistentControllerAlphabet M (persistentCopyScratchStack M)) →
      PersistentStacks M
  | [] => persistentRestoreInputDoneStacks M S
  | x :: xs =>
      persistentRestoreInputRunStacks M
        (persistentRestoreInputPushStacks M S x xs) xs

private theorem persistentInput_ne_scratch (M : HighBandMinFacMachine) :
    persistentInputStack M ≠ persistentCopyScratchStack M := by
  intro h
  cases h

private theorem persistentInput_ne_cofactor (M : HighBandMinFacMachine) :
    persistentInputStack M ≠ persistentCofactorStack M := by
  intro h
  cases h

private theorem persistentScratch_ne_cofactor (M : HighBandMinFacMachine) :
    persistentCopyScratchStack M ≠ persistentCofactorStack M := by
  intro h
  cases h

private theorem persistentScratch_ne_input (M : HighBandMinFacMachine) :
    persistentCopyScratchStack M ≠ persistentInputStack M :=
  (persistentInput_ne_scratch M).symm

private theorem persistentCofactor_ne_input (M : HighBandMinFacMachine) :
    persistentCofactorStack M ≠ persistentInputStack M :=
  (persistentInput_ne_cofactor M).symm

private theorem persistentCofactor_ne_scratch (M : HighBandMinFacMachine) :
    persistentCofactorStack M ≠ persistentCopyScratchStack M :=
  (persistentScratch_ne_cofactor M).symm

attribute [local simp] persistentInput_ne_scratch persistentInput_ne_cofactor
  persistentScratch_ne_cofactor persistentScratch_ne_input persistentCofactor_ne_input
  persistentCofactor_ne_scratch

private theorem persistentCopyInputPushStacks_input
    (M : HighBandMinFacMachine) (S : PersistentStacks M) (x xs) :
    persistentCopyInputPushStacks M S x xs (persistentInputStack M) = xs := by
  simp [persistentCopyInputPushStacks, persistentInput_ne_scratch]

private theorem persistentCopyInputPushStacks_scratch
    (M : HighBandMinFacMachine) (S : PersistentStacks M) (x xs) :
    persistentCopyInputPushStacks M S x xs (persistentCopyScratchStack M) =
      x :: S (persistentCopyScratchStack M) := by
  simp [persistentCopyInputPushStacks, persistentInput_ne_scratch] <;> rfl

private theorem persistentRestoreInputPushStacks_scratch
    (M : HighBandMinFacMachine) (S : PersistentStacks M) (x xs) :
    persistentRestoreInputPushStacks M S x xs
        (persistentCopyScratchStack M) = xs := by
  simp [persistentRestoreInputPushStacks, persistentInput_ne_scratch,
    persistentScratch_ne_cofactor] <;> rfl

private theorem persistentRestoreInputPushStacks_input
    (M : HighBandMinFacMachine) (S : PersistentStacks M) (x xs) :
    persistentRestoreInputPushStacks M S x xs
        (persistentInputStack M) =
      x :: S (persistentInputStack M) := by
  simp [persistentRestoreInputPushStacks, persistentInput_ne_scratch,
    persistentInput_ne_cofactor] <;> rfl

private theorem persistentRestoreInputPushStacks_cofactor
    (M : HighBandMinFacMachine) (S : PersistentStacks M) (x xs) :
    persistentRestoreInputPushStacks M S x xs
        (persistentCofactorStack M) =
      x :: S (persistentCofactorStack M) := by
  simp [persistentRestoreInputPushStacks, persistentInput_ne_scratch,
    persistentInput_ne_cofactor, persistentScratch_ne_cofactor] <;> rfl

theorem persistentCopyInputRunStacks_input
    (M : HighBandMinFacMachine) (S : PersistentStacks M) (bits) :
    persistentCopyInputRunStacks M S bits (persistentInputStack M) = [] := by
  induction bits generalizing S with
  | nil =>
      simp [persistentCopyInputRunStacks, persistentCopyInputDoneStacks]
  | cons x xs ih =>
      change persistentCopyInputRunStacks M
          (persistentCopyInputPushStacks M S x xs) xs
          (persistentInputStack M) = []
      exact ih (persistentCopyInputPushStacks M S x xs)

theorem persistentCopyInputRunStacks_scratch
    (M : HighBandMinFacMachine) (S : PersistentStacks M) (bits) :
    persistentCopyInputRunStacks M S bits (persistentCopyScratchStack M) =
      (bits.reverse : (List (PersistentControllerAlphabet M (persistentCopyScratchStack M)))) ++ S (persistentCopyScratchStack M) := by
  induction bits generalizing S with
  | nil =>
      simp [persistentCopyInputRunStacks, persistentCopyInputDoneStacks,
        persistentInput_ne_scratch]
  | cons x xs ih =>
      change persistentCopyInputRunStacks M
          (persistentCopyInputPushStacks M S x xs) xs
          (persistentCopyScratchStack M) =
        ((x :: xs).reverse : (List (PersistentControllerAlphabet M (persistentCopyScratchStack M)))) ++ S (persistentCopyScratchStack M)
      rw [ih, persistentCopyInputPushStacks_scratch]
      simp [List.reverse_cons, List.append_assoc]

theorem persistentCopyInputRunStacks_preserves
    (M : HighBandMinFacMachine) (S : PersistentStacks M) (bits)
    (k : PersistentControllerStackIndex M)
    (hInput : k ≠ persistentInputStack M)
    (hScratch : k ≠ persistentCopyScratchStack M) :
    persistentCopyInputRunStacks M S bits k = S k := by
  induction bits generalizing S with
  | nil =>
      simp [persistentCopyInputRunStacks, persistentCopyInputDoneStacks,
        Function.update_of_ne, hInput]
  | cons x xs ih =>
      change persistentCopyInputRunStacks M
          (persistentCopyInputPushStacks M S x xs) xs k = S k
      rw [ih]
      simp [persistentCopyInputPushStacks, Function.update_of_ne,
        hInput, hScratch]

theorem persistentRestoreInputRunStacks_scratch
    (M : HighBandMinFacMachine) (S : PersistentStacks M) (bits) :
    persistentRestoreInputRunStacks M S bits
        (persistentCopyScratchStack M) = [] := by
  induction bits generalizing S with
  | nil =>
      simp [persistentRestoreInputRunStacks, persistentRestoreInputDoneStacks]
  | cons x xs ih =>
      change persistentRestoreInputRunStacks M
          (persistentRestoreInputPushStacks M S x xs) xs
          (persistentCopyScratchStack M) = []
      exact ih (persistentRestoreInputPushStacks M S x xs)

theorem persistentRestoreInputRunStacks_input
    (M : HighBandMinFacMachine) (S : PersistentStacks M) (bits) :
    persistentRestoreInputRunStacks M S bits (persistentInputStack M) =
      (bits.reverse : (List (PersistentControllerAlphabet M (persistentInputStack M)))) ++ S (persistentInputStack M) := by
  induction bits generalizing S with
  | nil =>
      simp [persistentRestoreInputRunStacks, persistentRestoreInputDoneStacks,
        persistentInput_ne_scratch]
  | cons x xs ih =>
      change persistentRestoreInputRunStacks M
          (persistentRestoreInputPushStacks M S x xs) xs
          (persistentInputStack M) =
        ((x :: xs).reverse : (List (PersistentControllerAlphabet M (persistentInputStack M)))) ++ S (persistentInputStack M)
      rw [ih, persistentRestoreInputPushStacks_input]
      simp [List.reverse_cons, List.append_assoc]

theorem persistentRestoreInputRunStacks_cofactor
    (M : HighBandMinFacMachine) (S : PersistentStacks M) (bits) :
    persistentRestoreInputRunStacks M S bits (persistentCofactorStack M) =
      (bits.reverse : (List (PersistentControllerAlphabet M (persistentCofactorStack M)))) ++ S (persistentCofactorStack M) := by
  induction bits generalizing S with
  | nil =>
      simp [persistentRestoreInputRunStacks, persistentRestoreInputDoneStacks,
        persistentScratch_ne_cofactor]
  | cons x xs ih =>
      change persistentRestoreInputRunStacks M
          (persistentRestoreInputPushStacks M S x xs) xs
          (persistentCofactorStack M) =
        ((x :: xs).reverse : (List (PersistentControllerAlphabet M (persistentCofactorStack M)))) ++ S (persistentCofactorStack M)
      rw [ih, persistentRestoreInputPushStacks_cofactor]
      simp [List.reverse_cons, List.append_assoc]

theorem persistentRestoreInputRunStacks_preserves
    (M : HighBandMinFacMachine) (S : PersistentStacks M) (bits)
    (k : PersistentControllerStackIndex M)
    (hInput : k ≠ persistentInputStack M)
    (hScratch : k ≠ persistentCopyScratchStack M)
    (hCofactor : k ≠ persistentCofactorStack M) :
    persistentRestoreInputRunStacks M S bits k = S k := by
  induction bits generalizing S with
  | nil =>
      simp [persistentRestoreInputRunStacks, persistentRestoreInputDoneStacks,
        Function.update_of_ne, hScratch]
  | cons x xs ih =>
      change persistentRestoreInputRunStacks M
          (persistentRestoreInputPushStacks M S x xs) xs k = S k
      rw [ih]
      simp [persistentRestoreInputPushStacks, Function.update_of_ne,
        hInput, hScratch, hCofactor]

/-- A phase-restricted edge of the original four-phase controller. -/
def PersistentPhaseStep (M : HighBandMinFacMachine) (phase : Bool × Bool)
    (a b : PersistentCfg M) : Prop :=
  a.l = some (Sum.inr phase) ∧
    b ∈ Turing.TM2.step (highBandMinFacPersistentProgram M) a

/-- The finite controller stack embedding commutes with arbitrary updates. -/
theorem persistentControllerLiftStacks_update
    (M : HighBandMinFacMachine) (S : PersistentStacks M)
    (k : PersistentControllerStackIndex M)
    (xs : List (PersistentControllerAlphabet M k)) :
    Function.update (persistentControllerLiftStacks M S)
      (persistentControllerStack M k)
      (cast (congrArg List (persistentControllerStackAlphabet M k)) xs) =
      persistentControllerLiftStacks M (Function.update S k xs) := by
  classical
  cases k with
  | inl k =>
      funext j
      cases j with
      | inl j =>
          by_cases h : j = k
          · subst h
            simp [persistentControllerLiftStacks, persistentControllerStack,
              Function.update]
            all_goals first | rfl | skip
          · simp [persistentControllerLiftStacks, persistentControllerStack,
              Function.update, h]
      | inr j =>
          cases j with
          | inl phase =>
              simp [persistentControllerLiftStacks, persistentControllerStack,
                Function.update]
          | inr i =>
              simp [persistentControllerLiftStacks, persistentControllerStack,
                Function.update]
  | inr phase =>
      cases phase with
      | mk a b =>
          cases a <;> cases b <;>
            (funext j
             cases j with
             | inl k =>
                 simp [persistentControllerLiftStacks, persistentControllerStack,
                   Function.update]
             | inr j =>
                 cases j with
                 | inl phase =>
                     cases phase with
                     | mk c d =>
                         cases c <;> cases d <;>
                           simp [persistentControllerLiftStacks,
                             persistentControllerStack, Function.update] <;>
                           first | rfl | exact cast_eq _ _
                 | inr i =>
                     simp [persistentControllerLiftStacks,
                       persistentControllerStack, Function.update])

/-- Stack-update compatibility in the exact cons form generated by a
TM2 push statement. -/
theorem persistentControllerLiftStacks_update_cons
    (M : HighBandMinFacMachine) (S : PersistentStacks M)
    (k : PersistentControllerStackIndex M)
    (x : PersistentControllerAlphabet M k) :
    Function.update (persistentControllerLiftStacks M S)
      (persistentControllerStack M k)
      (cast (persistentControllerStackAlphabet M k) x ::
        persistentControllerLiftStacks M S (persistentControllerStack M k)) =
      persistentControllerLiftStacks M (Function.update S k (x :: S k)) := by
  classical
  cases k with
  | inl k =>
      funext j
      cases j with
      | inl j =>
          by_cases h : j = k
          · subst h
            simp [persistentControllerLiftStacks, persistentControllerStack,
              Function.update]
            all_goals first | rfl | skip
          · simp [persistentControllerLiftStacks, persistentControllerStack,
              Function.update, h]
      | inr j =>
          cases j with
          | inl phase =>
              simp [persistentControllerLiftStacks, persistentControllerStack,
                Function.update]
          | inr i =>
              simp [persistentControllerLiftStacks, persistentControllerStack,
                Function.update]
  | inr phase =>
      cases phase with
      | mk a b =>
          cases a <;> cases b <;>
            (funext j
             cases j with
             | inl k =>
                 simp [persistentControllerLiftStacks, persistentControllerStack,
                   Function.update]
             | inr j =>
                 cases j with
                 | inl phase =>
                     cases phase with
                     | mk c d =>
                         cases c <;> cases d <;>
                           simp [persistentControllerLiftStacks,
                             persistentControllerStack, Function.update] <;>
                           first | rfl | exact cast_eq _ _
                 | inr i =>
                     simp [persistentControllerLiftStacks,
                       persistentControllerStack, Function.update])

theorem persistentControllerLiftStacks_apply
    (M : HighBandMinFacMachine) (S : PersistentStacks M)
    (k : PersistentControllerStackIndex M) :
    persistentControllerLiftStacks M S (persistentControllerStack M k) =
      cast (congrArg List (persistentControllerStackAlphabet M k)) (S k) := by
  cases k with
  | inl k =>
      rfl
  | inr phase =>
      cases phase with
      | mk a b =>
          cases a <;> cases b <;> rfl

/-- Configuration embedding with the required main-label routing. -/
noncomputable def persistentControllerLiftCfgRouted
    (M : HighBandMinFacMachine) (routeMainThroughDividend : Bool)
    (c : PersistentCfg M) :
    Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) where
  l := c.l.map (persistentControllerTargetLabel M routeMainThroughDividend)
  var := persistentControllerEmbedState M c.var
  stk := persistentControllerLiftStacks M c.stk

/-- Structural simulation of persistent-controller statements over the
expanded quotient stack layout. -/
theorem liftPersistentControllerStmt_stepAux
    (M : HighBandMinFacMachine) (routeMainThroughDividend : Bool)
    (q : Turing.TM2.Stmt (PersistentControllerAlphabet M)
      (PersistentControllerLabel M) (PersistentControllerState M))
    (s : PersistentControllerState M) (S : PersistentStacks M) :
    Turing.TM2.stepAux
        (liftPersistentControllerStmt M routeMainThroughDividend q)
        (persistentControllerEmbedState M s)
        (persistentControllerLiftStacks M S) =
      persistentControllerLiftCfgRouted M routeMainThroughDividend
        (Turing.TM2.stepAux q s S) := by
  induction q generalizing s S with
  | push k f q ih =>
      simp only [liftPersistentControllerStmt.eq_1, Turing.TM2.stepAux.eq_1]
      have hstate :
          persistentControllerProjectState M
            (persistentControllerEmbedState M s) = s :=
        persistentControllerProjectState_embed M s
      simp only [hstate]
      rw [persistentControllerLiftStacks_update_cons]
      exact ih s (Function.update S k (f s :: S k))
  | peek k f q ih =>
      simp only [liftPersistentControllerStmt.eq_2, Turing.TM2.stepAux.eq_2]
      rw [persistentControllerLiftStacks_apply]
      simp only [persistentControllerProjectState_embed]
      have hhead :
          cast (congrArg Option (persistentControllerStackAlphabet M k)).symm
              ((cast (congrArg List
                (persistentControllerStackAlphabet M k)) (S k)).head?) =
            (S k).head? := by
        cases k with
        | inl k => rfl
        | inr phase =>
            cases phase with
            | mk a b => cases a <;> cases b <;> rfl
      rw [hhead]
      exact ih (f s (S k).head?) S
  | pop k f q ih =>
      simp only [liftPersistentControllerStmt.eq_3, Turing.TM2.stepAux.eq_3]
      rw [persistentControllerLiftStacks_apply]
      simp only [persistentControllerProjectState_embed]
      have hhead :
          cast (congrArg Option (persistentControllerStackAlphabet M k)).symm
              ((cast (congrArg List
                (persistentControllerStackAlphabet M k)) (S k)).head?) =
            (S k).head? := by
        cases k with
        | inl k => rfl
        | inr phase =>
            cases phase with
            | mk a b => cases a <;> cases b <;> rfl
      have htail :
          (cast (congrArg List (persistentControllerStackAlphabet M k))
              (S k)).tail =
            cast (congrArg List (persistentControllerStackAlphabet M k))
              (S k).tail := by
        cases k with
        | inl k => rfl
        | inr phase =>
            cases phase with
            | mk a b => cases a <;> cases b <;> rfl
      rw [hhead, htail, persistentControllerLiftStacks_update]
      exact ih (f s (S k).head?) (Function.update S k (S k).tail)
  | load f q ih =>
      simp only [liftPersistentControllerStmt.eq_4, Turing.TM2.stepAux.eq_4]
      simp only [persistentControllerProjectState_embed]
      exact ih (f s) S
  | branch f qt qf iht ihf =>
      simp only [liftPersistentControllerStmt.eq_5, Turing.TM2.stepAux.eq_5]
      simp only [persistentControllerProjectState_embed]
      cases hf : f s <;> simp [hf, iht, ihf]
  | goto f =>
      simp only [liftPersistentControllerStmt, Turing.TM2.stepAux,
        persistentControllerProjectState_embed]
      try rfl
  | halt =>
      simp only [liftPersistentControllerStmt, Turing.TM2.stepAux]
      try rfl

theorem persistentControllerTargetLabel_phase
    (M : HighBandMinFacMachine) (b : Bool) (phase : Bool × Bool) :
    persistentControllerTargetLabel M b (Sum.inr phase) =
      Sum.inr (Sum.inl phase) := by
  cases b <;> first | rfl | simp [persistentControllerTargetLabel]

/-- One controller step is exactly simulated by the corresponding phase of
the combined quotient/minFac table. -/
theorem persistentControllerStep_lift
    (M : HighBandMinFacMachine)
    (phase : Bool × Bool) (hphase : phase ≠ (true, false))
    (c : PersistentCfg M)
    (hc : c.l = some (Sum.inr phase)) :
    Turing.TM2.step (highBandMinFacQuotientProgram M)
        (persistentControllerLiftCfgRouted M
          (persistentControllerRouteMainThroughDividend phase) c) =
      (Turing.TM2.step (highBandMinFacPersistentProgram M) c).map
        (persistentControllerLiftCfgRouted M
          (persistentControllerRouteMainThroughDividend phase)) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  cases c with
  | mk l s S =>
      cases l with
      | none =>
          simp at hc
      | some label =>
          cases label with
          | inl label =>
              simp at hc
          | inr phase' =>
              cases hc
              have e : persistentControllerLiftCfgRouted M
                  (persistentControllerRouteMainThroughDividend phase)
                  { l := some (Sum.inr phase), var := s, stk := S } =
                { l := some (Sum.inr (Sum.inl phase))
                  var := persistentControllerEmbedState M s
                  stk := persistentControllerLiftStacks M S } := by
                unfold persistentControllerLiftCfgRouted
                simp [persistentControllerTargetLabel_phase]
              rw [e]
              change
                some (Turing.TM2.stepAux
                  (highBandMinFacQuotientProgram M
                    (Sum.inr (Sum.inl phase)))
                  (persistentControllerEmbedState M s)
                  (persistentControllerLiftStacks M S)) =
                (some (Turing.TM2.stepAux
                  (highBandMinFacPersistentWrapper M phase) s S)).map
                  (persistentControllerLiftCfgRouted M
                    (persistentControllerRouteMainThroughDividend phase))
              rw [highBandMinFacQuotientProgram_controller M phase hphase]
              rw [liftPersistentControllerStmt_stepAux]
              rfl

/-- A persistent-controller statement *normalizes* the internal state if every
execution path passes through a state-overwriting statement before any jump
or halt. -/
def StmtNormalizes {K : Type*} {Γ : K → Type*} {Λ σ : Type*} :
    Turing.TM2.Stmt Γ Λ σ → Prop
  | .push _ _ q => StmtNormalizes q
  | .peek _ _ _ => True
  | .pop _ _ _ => True
  | .load _ _ => True
  | .branch _ qt qf => StmtNormalizes qt ∧ StmtNormalizes qf
  | .goto _ => False
  | .halt => False

theorem wrapper_normalizes (M : HighBandMinFacMachine) (phase : Bool × Bool) :
    StmtNormalizes (highBandMinFacPersistentWrapper M phase) := by
  rcases phase with ⟨a, b⟩
  cases a <;> cases b <;>
    first
      | exact trivial
      | simp [StmtNormalizes, highBandMinFacPersistentWrapper]

/-- The lifted persistent-controller transition only observes the controller
projection of the enlarged internal state.  For statements that overwrite the
internal state before any jump (all wrapper phases), the first step can thus
be entered from a quotient-local restart state. -/
theorem liftPersistentControllerStmt_stepAux_project
    (M : HighBandMinFacMachine) (routeMainThroughDividend : Bool)
    (q : Turing.TM2.Stmt (PersistentControllerAlphabet M)
      (PersistentControllerLabel M) (PersistentControllerState M))
    (state : QuotientLiftGlobalState M) (S : PersistentStacks M)
    (hq : StmtNormalizes q) :
    Turing.TM2.stepAux
        (liftPersistentControllerStmt M routeMainThroughDividend q)
        state (persistentControllerLiftStacks M S) =
      Turing.TM2.stepAux
        (liftPersistentControllerStmt M routeMainThroughDividend q)
        (persistentControllerEmbedState M
          (persistentControllerProjectState M state))
        (persistentControllerLiftStacks M S) := by
  revert hq
  induction q generalizing state S with
  | push k f q ih =>
      intro hq
      simp only [liftPersistentControllerStmt.eq_1,
        Turing.TM2.stepAux.eq_1, persistentControllerProjectState_embed]
      rw [persistentControllerLiftStacks_update_cons]
      exact ih state (Function.update S k
        (f (persistentControllerProjectState M state) :: S k)) hq
  | peek k f q ih =>
      intro hq
      simp only [liftPersistentControllerStmt.eq_2,
        Turing.TM2.stepAux.eq_2, persistentControllerProjectState_embed]
      try rfl
  | pop k f q ih =>
      intro hq
      simp only [liftPersistentControllerStmt.eq_3,
        Turing.TM2.stepAux.eq_3, persistentControllerProjectState_embed]
      try rfl
  | load f q ih =>
      intro hq
      simp only [liftPersistentControllerStmt.eq_4,
        Turing.TM2.stepAux.eq_4, persistentControllerProjectState_embed]
      try rfl
  | branch f qt qf iht ihf =>
      intro hq
      have hq' : StmtNormalizes qt ∧ StmtNormalizes qf := hq
      simp only [liftPersistentControllerStmt.eq_5,
        Turing.TM2.stepAux.eq_5, persistentControllerProjectState_embed]
      cases hf : f (persistentControllerProjectState M state) <;>
        simp [hf] <;>
        first
          | exact iht state S hq'.1
          | exact ihf state S hq'.2
  | goto f =>
      intro hq
      exact False.elim hq
  | halt =>
      intro hq
      exact False.elim hq

/-- A controller phase can be entered from an arbitrary global internal
state, not just from a state already embedded in the persistent-controller
summand. -/
theorem persistentControllerStep_lift_from_global_state
    (M : HighBandMinFacMachine)
    (phase : Bool × Bool) (hphase : phase ≠ (true, false))
    (state : QuotientLiftGlobalState M)
    (S : PersistentStacks M) :
    Turing.TM2.step (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr (.inl phase))
          var := state
          stk := persistentControllerLiftStacks M S } =
      (Turing.TM2.step (highBandMinFacPersistentProgram M)
        (highBandMinFacPersistentCfg M (Sum.inr phase)
          (persistentControllerProjectState M state) S)).map
        (persistentControllerLiftCfgRouted M
          (persistentControllerRouteMainThroughDividend phase)) := by
  let c : PersistentCfg M :=
    { l := some (Sum.inr phase)
      var := persistentControllerProjectState M state
      stk := S }
  have hbase := persistentControllerStep_lift M phase hphase c rfl
  have hproj :=
    liftPersistentControllerStmt_stepAux_project M
      (persistentControllerRouteMainThroughDividend phase)
      (highBandMinFacPersistentWrapper M phase) state S
      (wrapper_normalizes M phase)
  have htable :
      highBandMinFacQuotientProgram M (Sum.inr (.inl phase)) =
        liftPersistentControllerStmt M
          (persistentControllerRouteMainThroughDividend phase)
          (highBandMinFacPersistentWrapper M phase) :=
    highBandMinFacQuotientProgram_controller M phase hphase
  have e : persistentControllerLiftCfgRouted M
      (persistentControllerRouteMainThroughDividend phase) c =
    { l := some (Sum.inr (Sum.inl phase))
      var := persistentControllerEmbedState M
        (persistentControllerProjectState M state)
      stk := persistentControllerLiftStacks M S } := by
    unfold persistentControllerLiftCfgRouted
    simp [c, persistentControllerTargetLabel_phase]
  rw [e] at hbase
  have hb2 :
      some (Turing.TM2.stepAux
        (highBandMinFacQuotientProgram M (Sum.inr (.inl phase)))
        (persistentControllerEmbedState M
          (persistentControllerProjectState M state))
        (persistentControllerLiftStacks M S)) =
      (Turing.TM2.step (highBandMinFacPersistentProgram M) c).map
        (persistentControllerLiftCfgRouted M
          (persistentControllerRouteMainThroughDividend phase)) := hbase
  rw [htable] at hb2
  change
    some (Turing.TM2.stepAux
      (highBandMinFacQuotientProgram M (Sum.inr (.inl phase)))
      state (persistentControllerLiftStacks M S)) =
    (Turing.TM2.step (highBandMinFacPersistentProgram M)
      (highBandMinFacPersistentCfg M (Sum.inr phase)
        (persistentControllerProjectState M state) S)).map
      (persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend phase))
  rw [htable, hproj]
  exact hb2

/-- Lift a trace whose every transition starts in one fixed controller phase. -/
theorem persistentControllerPhase_reaches_lift
    (M : HighBandMinFacMachine) (phase : Bool × Bool)
    (hphase : phase ≠ (true, false))
    (c₀ c₁ : PersistentCfg M)
    (h : Relation.ReflTransGen (PersistentPhaseStep M phase) c₀ c₁) :
    Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
      (persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend phase) c₀)
      (persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend phase) c₁) := by
  change Relation.ReflTransGen
    (fun a b => b ∈ Turing.TM2.step (highBandMinFacQuotientProgram M) a)
    (persistentControllerLiftCfgRouted M
      (persistentControllerRouteMainThroughDividend phase) c₀)
    (persistentControllerLiftCfgRouted M
      (persistentControllerRouteMainThroughDividend phase) c₁)
  have key : ∀ a b : PersistentCfg M, PersistentPhaseStep M phase a b →
      b.l = b.l ∧ True →
      (fun x y => y ∈ Turing.TM2.step (highBandMinFacQuotientProgram M) x)
        (persistentControllerLiftCfgRouted M
          (persistentControllerRouteMainThroughDividend phase) a)
        (persistentControllerLiftCfgRouted M
          (persistentControllerRouteMainThroughDividend phase) b) := by
    intro a b hab _
    rcases hab with ⟨hlabel, hmem⟩
    have hsource :
        Turing.TM2.step (highBandMinFacPersistentProgram M) a = some b := by
      simpa using hmem
    have hSim := persistentControllerStep_lift M phase hphase a hlabel
    rw [hsource] at hSim
    simpa using hSim
  induction h with
  | refl => exact Relation.ReflTransGen.refl
  | tail _ hab ih => exact ih.tail (key _ _ hab ⟨rfl, trivial⟩)

/-- The copy loop starts with the public input and reaches the restore phase. -/
theorem persistentCopyInput_reaches
    (M : HighBandMinFacMachine) (S : PersistentStacks M)
    (bits : List (PersistentControllerAlphabet M (persistentInputStack M)))
    (state : PersistentControllerState M)
    (hInput : S (persistentInputStack M) = bits) :
    Relation.ReflTransGen (PersistentPhaseStep M (false, false))
      (highBandMinFacPersistentCfg M (Sum.inr (false, false)) state S)
      (highBandMinFacPersistentCfg M (Sum.inr (false, true))
        (Sum.inr (Sum.inr none))
        (persistentCopyInputRunStacks M S bits)) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S state with
  | nil =>
      have hStep :=
        highBandMinFacPersistent_copyInput_done M S state hInput
      have hEdge :
          highBandMinFacPersistentCfg M (Sum.inr (false, true))
              (Sum.inr (Sum.inr none))
              (persistentCopyInputRunStacks M S []) ∈
            Turing.TM2.step (highBandMinFacPersistentProgram M)
              (highBandMinFacPersistentCfg M (Sum.inr (false, false)) state S) := by
        rw [hStep]
        rfl
      exact Relation.ReflTransGen.single ⟨rfl, hEdge⟩
  | cons x xs ih =>
      let S' := persistentCopyInputPushStacks M S x xs
      have hStep :=
        highBandMinFacPersistent_copyInput_step M S x xs state hInput
      have hEdge :
          highBandMinFacPersistentCfg M (Sum.inr (false, false))
              (Sum.inr (Sum.inr (some x))) S' ∈
            Turing.TM2.step (highBandMinFacPersistentProgram M)
              (highBandMinFacPersistentCfg M (Sum.inr (false, false)) state S) := by
        rw [hStep]
        rfl
      have hInput' : S' (persistentInputStack M) = xs := by
        simpa [S', persistentCopyInputPushStacks] using
          persistentCopyInputPushStacks_input M S x xs
      have hrest := ih S' (Sum.inr (Sum.inr (some x))) hInput'
      exact Relation.ReflTransGen.head ⟨rfl, hEdge⟩ hrest

/-- The restore loop returns the same word to minFac input and persistent
cofactor, then hands control to dividend preparation in the combined table. -/
theorem persistentRestoreInput_reaches
    (M : HighBandMinFacMachine) (S : PersistentStacks M)
    (bits : List (PersistentControllerAlphabet M (persistentCopyScratchStack M)))
    (state : PersistentControllerState M)
    (hScratch : S (persistentCopyScratchStack M) = bits) :
    Relation.ReflTransGen (PersistentPhaseStep M (false, true))
      (highBandMinFacPersistentCfg M (Sum.inr (false, true)) state S)
      (highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
        (Sum.inl M.machine.tm.initialState)
        (persistentRestoreInputRunStacks M S bits)) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S state with
  | nil =>
      have hStep :=
        highBandMinFacPersistent_restoreInput_done M S state hScratch
      have hEdge :
          highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
              (Sum.inl M.machine.tm.initialState)
              (persistentRestoreInputRunStacks M S []) ∈
            Turing.TM2.step (highBandMinFacPersistentProgram M)
              (highBandMinFacPersistentCfg M (Sum.inr (false, true)) state S) := by
        rw [hStep]
        rfl
      exact Relation.ReflTransGen.single ⟨rfl, hEdge⟩
  | cons x xs ih =>
      let S' := persistentRestoreInputPushStacks M S x xs
      have hStep :=
        highBandMinFacPersistent_restoreInput_step M S x xs state hScratch
      have hEdge :
          highBandMinFacPersistentCfg M (Sum.inr (false, true))
              (Sum.inr (Sum.inr (some x))) S' ∈
            Turing.TM2.step (highBandMinFacPersistentProgram M)
              (highBandMinFacPersistentCfg M (Sum.inr (false, true)) state S) := by
        rw [hStep]
        rfl
      have hScratch' :
          S' (persistentCopyScratchStack M) = xs := by
        simpa [S', persistentRestoreInputPushStacks] using
          persistentRestoreInputPushStacks_scratch M S x xs
      have hrest := ih S' (Sum.inr (Sum.inr (some x))) hScratch'
      exact Relation.ReflTransGen.head ⟨rfl, hEdge⟩ hrest

theorem persistentNextInput_ne_input (M : HighBandMinFacMachine) :
    persistentNextInputStack M ≠ persistentInputStack M := by
  intro h
  cases h

theorem persistentInput_ne_nextInput (M : HighBandMinFacMachine) :
    persistentInputStack M ≠ persistentNextInputStack M :=
  (persistentNextInput_ne_input M).symm

attribute [local simp] persistentNextInput_ne_input persistentInput_ne_nextInput

/-- Loading drains the next-input buffer. -/
theorem persistentLoadInputRunStacks_next
    (M : HighBandMinFacMachine) (S : PersistentStacks M) (bits) :
    persistentLoadInputRunStacks M S bits
      (persistentNextInputStack M) = [] := by
  induction bits generalizing S with
  | nil =>
      simp [persistentLoadInputRunStacks, persistentLoadInputDoneStacks]
  | cons x xs ih =>
      change persistentLoadInputRunStacks M
          (persistentLoadInputPushStacks M S x xs) xs
          (persistentNextInputStack M) = []
      exact ih (persistentLoadInputPushStacks M S x xs)

/-- Loading reverses the next-input word onto the minFac input stack. -/
theorem persistentLoadInputRunStacks_input
    (M : HighBandMinFacMachine) (S : PersistentStacks M) (bits) :
    persistentLoadInputRunStacks M S bits (persistentInputStack M) =
      bits.reverse ++ S (persistentInputStack M) := by
  induction bits generalizing S with
  | nil =>
      simp [persistentLoadInputRunStacks, persistentLoadInputDoneStacks,
        persistentNextInput_ne_input]
  | cons x xs ih =>
      change persistentLoadInputRunStacks M
          (persistentLoadInputPushStacks M S x xs) xs
          (persistentInputStack M) =
        (x :: xs).reverse ++ S (persistentInputStack M)
      rw [ih]
      simp [persistentLoadInputPushStacks, persistentNextInput_ne_input,
        List.reverse_cons, List.append_assoc] <;> rfl

/-- The next-input load leaves all stacks other than its two resources
unchanged. -/
theorem persistentLoadInputRunStacks_preserves
    (M : HighBandMinFacMachine) (S : PersistentStacks M) (bits)
    (k : PersistentControllerStackIndex M)
    (hInput : k ≠ persistentInputStack M)
    (hNext : k ≠ persistentNextInputStack M) :
    persistentLoadInputRunStacks M S bits k = S k := by
  induction bits generalizing S with
  | nil =>
      simp [persistentLoadInputRunStacks, persistentLoadInputDoneStacks,
        Function.update_of_ne, hNext]
  | cons x xs ih =>
      change persistentLoadInputRunStacks M
          (persistentLoadInputPushStacks M S x xs) xs k = S k
      rw [ih]
      simp only [persistentLoadInputPushStacks]
      rw [Function.update_of_ne hInput]
      exact Function.update_of_ne hNext _ _

/-- The existing persistent controller executes the next-input load loop to
exhaustion. Its input stack receives the reverse of the buffer word, and the
next-input buffer is emptied before control returns to the minFac main label. -/
theorem persistentLoadInput_reaches
    (M : HighBandMinFacMachine) (S : PersistentStacks M)
    (bits : List (PersistentControllerAlphabet M (persistentInputStack M)))
    (state : PersistentControllerState M)
    (hNext : S (persistentNextInputStack M) = bits) :
    Relation.ReflTransGen (PersistentPhaseStep M (true, true))
      (highBandMinFacPersistentCfg M (Sum.inr (true, true)) state S)
      (highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
        (Sum.inl M.machine.tm.initialState)
        (persistentLoadInputRunStacks M S bits)) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S state with
  | nil =>
      have hStep :=
        highBandMinFacPersistent_loadInput_done M S state hNext
      have hEdge :
          highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
              (Sum.inl M.machine.tm.initialState)
              (persistentLoadInputRunStacks M S []) ∈
            Turing.TM2.step (highBandMinFacPersistentProgram M)
              (highBandMinFacPersistentCfg M (Sum.inr (true, true)) state S) := by
        rw [hStep]
        rfl
      exact Relation.ReflTransGen.single ⟨rfl, hEdge⟩
  | cons x xs ih =>
      let S' := persistentLoadInputPushStacks M S x xs
      have hStep :=
        highBandMinFacPersistent_loadInput_step M S x xs state hNext
      have hEdge :
          highBandMinFacPersistentCfg M (Sum.inr (true, true))
              (Sum.inr (Sum.inr (some x))) S' ∈
            Turing.TM2.step (highBandMinFacPersistentProgram M)
              (highBandMinFacPersistentCfg M (Sum.inr (true, true)) state S) := by
        rw [hStep]
        rfl
      have hNext' : S' (persistentNextInputStack M) = xs := by
        change Function.update
          (Function.update S (persistentNextInputStack M) xs)
          (persistentInputStack M)
          (x :: Function.update S (persistentNextInputStack M) xs
            (persistentInputStack M))
          (persistentNextInputStack M) = xs
        rw [Function.update_of_ne (persistentNextInput_ne_input M)]
        exact Function.update_self _ _ _
      have hrest := ih S' (Sum.inr (Sum.inr (some x))) hNext'
      exact Relation.ReflTransGen.head ⟨rfl, hEdge⟩ hrest

/-- Lift a complete next-input load trace into the combined
minFac/quotient table. Returning to the old minFac main label is routed
directly into quotient dividend preparation. -/
theorem persistentLoadInput_reaches_in_combined_table
    (M : HighBandMinFacMachine) (S : PersistentStacks M)
    (bits : List (PersistentControllerAlphabet M (persistentInputStack M)))
    (state : PersistentControllerState M)
    (hNext : S (persistentNextInputStack M) = bits) :
    Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
      (persistentControllerLiftCfgRouted M true
        (highBandMinFacPersistentCfg M (Sum.inr (true, true)) state S))
      { l := some (Sum.inr quotientPrepareDividendLabel)
        var := Sum.inl M.machine.tm.initialState
        stk := persistentControllerLiftStacks M
          (persistentLoadInputRunStacks M S bits) } := by
  have h :=
    persistentLoadInput_reaches M S bits state hNext
  have hlift :=
    persistentControllerPhase_reaches_lift M (true, true) (by decide)
      (highBandMinFacPersistentCfg M (Sum.inr (true, true)) state S)
      (highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
        (Sum.inl M.machine.tm.initialState)
        (persistentLoadInputRunStacks M S bits)) h
  simpa [persistentControllerLiftCfgRouted,
    persistentControllerTargetLabel, persistentControllerEmbedState,
    persistentControllerRouteMainThroughDividend,
    highBandMinFacPersistentCfg] using hlift

/-- Map the live persistent-controller buffers into the enlarged
quotient/controller auxiliary stack family. -/
def quotientInitialAuxBase
    (M : HighBandMinFacMachine) (S : PersistentStacks M) :
    QuotientAuxStackFamily M
  | .inl phase =>
      cast (congrArg List
        (persistentControllerStackAlphabet M (.inr phase))) (S (.inr phase))
  | .inr _ => []

/-- Public binary input word, already typed in the embedded minFac alphabet. -/
def highBandMinFacQuotientInput
    (M : HighBandMinFacMachine) (n : ℕ) :
    List (Option (M.machine.tm.Γ M.machine.tm.k₀)) :=
  List.map some
    (List.map M.machine.inputAlphabet.invFun (Computability.encodeNat n))

/-- Initially only the embedded minFac input stack contains the public word. -/
def quotientInitialPersistentStacks
    (M : HighBandMinFacMachine) (n : ℕ) : PersistentStacks M :=
  Function.update (fun _ => []) (persistentInputStack M)
    (highBandMinFacQuotientInput M n)

/-- Extensionality for the dependent TM2 configuration record. -/
private theorem quotientInitialCfg_ext
    {K : Type*} [DecidableEq K] {Γ : K → Type*} {Λ σ : Type*}
    {a b : Turing.TM2.Cfg Γ Λ σ}
    (hl : a.l = b.l) (hv : a.var = b.var)
    (hs : ∀ k, a.stk k = b.stk k) : a = b := by
  cases a with
  | mk al av astk =>
      cases b with
      | mk bl bv bstk =>
          cases hl
          cases hv
          have hstk : astk = bstk := funext hs
          cases hstk
          rfl

theorem quotientInitList_input
    (tm : Turing.FinTM2) (xs : List (tm.Γ tm.k₀)) :
    (Turing.initList tm xs).stk tm.k₀ = xs := by
  first
  | simp [Turing.initList]
  | (unfold Turing.initList; dsimp only; rw [dif_pos rfl] <;> rfl)
  | exact dif_pos rfl

theorem quotientInitList_other
    (tm : Turing.FinTM2) (xs : List (tm.Γ tm.k₀))
    (k : tm.K) (hk : k ≠ tm.k₀) :
    (Turing.initList tm xs).stk k = [] := by
  first
  | simp [Turing.initList, hk]
  | (unfold Turing.initList; dsimp only; rw [dif_neg hk] <;> rfl)
  | exact dif_neg hk

private theorem cast_list_nil {A B : Type _} (h : A = B) :
    cast (congrArg List h) ([] : List A) = ([] : List B) := by
  subst h
  rfl

/-- The public initial configuration is the lifted persistent-controller
initial configuration. -/
theorem highBandMinFacQuotient_init_is_persistent
    (M : HighBandMinFacMachine) (n : ℕ) :
    Turing.initList (highBandMinFacQuotientFinTM2 M)
        (highBandMinFacQuotientInput M n) =
      persistentControllerLiftCfgRouted M false
        (highBandMinFacPersistentCfg M
          (Sum.inr (false, false))
          (Sum.inr (Sum.inr none))
          (quotientInitialPersistentStacks M n)) := by
  apply quotientInitialCfg_ext
  · first
      | rfl
      | simp [persistentControllerLiftCfgRouted,
          highBandMinFacQuotientFinTM2_main, highBandMinFacPersistentCfg,
          persistentControllerTargetLabel, persistentControllerEmbedLabel]
  · first
      | rfl
      | simp [persistentControllerLiftCfgRouted,
          highBandMinFacQuotientFinTM2, persistentControllerEmbedState,
          highBandMinFacPersistentCfg]
  · intro k
    cases k with
    | inl k =>
        by_cases hk : k = M.machine.tm.k₀
        · subst k
          refine (quotientInitList_input
            (highBandMinFacQuotientFinTM2 M)
            (highBandMinFacQuotientInput M n)).trans ?_
          simp [persistentControllerLiftCfgRouted,
            persistentControllerLiftStacks, quotientInitialPersistentStacks,
            persistentInputStack, highBandMinFacQuotientInput,
            highBandMinFacPersistentCfg] <;> rfl
        · have hne : Sum.inl k ≠
              (highBandMinFacQuotientFinTM2 M).k₀ := by
            rw [(highBandMinFacQuotientFinTM2_io M).1]
            intro h
            injection h with h'
            exact hk h'
          refine (quotientInitList_other (highBandMinFacQuotientFinTM2 M)
            (highBandMinFacQuotientInput M n) (Sum.inl k) hne).trans ?_
          simp [persistentControllerLiftCfgRouted,
            persistentControllerLiftStacks, quotientInitialPersistentStacks,
            persistentInputStack, Function.update, hk,
            highBandMinFacPersistentCfg] <;> rfl
    | inr i =>
        cases i with
        | inl phase =>
            have hne : Sum.inr (Sum.inl phase) ≠
                (highBandMinFacQuotientFinTM2 M).k₀ := by
              rw [(highBandMinFacQuotientFinTM2_io M).1]
              intro h
              cases h
            refine (quotientInitList_other (highBandMinFacQuotientFinTM2 M)
              (highBandMinFacQuotientInput M n) (Sum.inr (Sum.inl phase))
              hne).trans ?_
            simp [persistentControllerLiftCfgRouted,
              persistentControllerLiftStacks, quotientInitialPersistentStacks,
              persistentInputStack, Function.update,
              highBandMinFacPersistentCfg] <;>
              first | rfl | exact (cast_list_nil
                (persistentControllerStackAlphabet M (.inr phase))).symm
        | inr i =>
            have hne : Sum.inr (Sum.inr i) ≠
                (highBandMinFacQuotientFinTM2 M).k₀ := by
              rw [(highBandMinFacQuotientFinTM2_io M).1]
              intro h
              cases h
            refine (quotientInitList_other (highBandMinFacQuotientFinTM2 M)
              (highBandMinFacQuotientInput M n) (Sum.inr (Sum.inr i))
              hne).trans ?_
            simp [persistentControllerLiftCfgRouted,
              persistentControllerLiftStacks] <;> rfl

/-- Execute the actual initial copy/restore controller from the public input.
The input is restored exactly, a separate persistent cofactor is created,
the copy scratch is emptied, and the next-input buffer remains empty. -/
theorem quotientInitialRestore_reaches
    (M : HighBandMinFacMachine) (n : ℕ) :
    ∃ Sfinal : PersistentStacks M,
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (Turing.initList (highBandMinFacQuotientFinTM2 M)
          (highBandMinFacQuotientInput M n))
        { l := some (Sum.inr quotientPrepareDividendLabel)
          var := Sum.inl M.machine.tm.initialState
          stk := persistentControllerLiftStacks M Sfinal }
      ∧ Sfinal (persistentInputStack M) =
          highBandMinFacQuotientInput M n
      ∧ Sfinal (persistentCofactorStack M) =
          highBandMinFacQuotientInput M n
      ∧ Sfinal (persistentCopyScratchStack M) = []
      ∧ Sfinal (.inr (false, false)) = []
      ∧ (∀ k : M.machine.tm.K, k ≠ M.machine.tm.k₀ →
          Sfinal (.inl k) = [])
      ∧ Sfinal (.inr (false, true)) = [] := by
  classical
  let S₀ := quotientInitialPersistentStacks M n
  let state₀ : PersistentControllerState M := Sum.inr (Sum.inr none)
  let bits := highBandMinFacQuotientInput M n
  let S₁ := persistentCopyInputRunStacks M S₀ bits
  let S₂ := persistentRestoreInputRunStacks M S₁ bits.reverse

  have hInitial :
      Turing.initList (highBandMinFacQuotientFinTM2 M) bits =
        persistentControllerLiftCfgRouted M false
          (highBandMinFacPersistentCfg M
            (Sum.inr (false, false)) state₀ S₀) := by
    simpa [bits] using highBandMinFacQuotient_init_is_persistent M n

  have hCopyInput : S₀ (persistentInputStack M) = bits := by
    simp [S₀, quotientInitialPersistentStacks, persistentInputStack, bits]

  have hCopy :=
    persistentCopyInput_reaches M S₀ bits state₀ hCopyInput

  have hCopyLift :=
    persistentControllerPhase_reaches_lift M (false, false) (by decide)
      (highBandMinFacPersistentCfg M (Sum.inr (false, false)) state₀ S₀)
      (highBandMinFacPersistentCfg M (Sum.inr (false, true))
        (Sum.inr (Sum.inr none)) S₁) hCopy

  have hS₁Input : S₁ (persistentInputStack M) = [] :=
    persistentCopyInputRunStacks_input M S₀ bits

  have hS₁Scratch : S₁ (persistentCopyScratchStack M) = bits.reverse := by
    show persistentCopyInputRunStacks M S₀ bits
      (persistentCopyScratchStack M) = bits.reverse
    rw [persistentCopyInputRunStacks_scratch]
    simp [S₀, quotientInitialPersistentStacks, persistentCopyScratchStack,
      persistentInputStack, bits, Function.update_of_ne,
      persistentInput_ne_scratch]

  have hRestore :=
    persistentRestoreInput_reaches M S₁ bits.reverse
      (Sum.inr (Sum.inr none)) hS₁Scratch

  have hRestoreLift :=
    persistentControllerPhase_reaches_lift M (false, true) (by decide)
      (highBandMinFacPersistentCfg M (Sum.inr (false, true))
        (Sum.inr (Sum.inr none)) S₁)
      (highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
        (Sum.inl M.machine.tm.initialState) S₂) hRestore

  have hJoin :
      persistentControllerLiftCfgRouted M
          (persistentControllerRouteMainThroughDividend (false, false))
          (highBandMinFacPersistentCfg M (Sum.inr (false, true))
            (Sum.inr (Sum.inr none)) S₁) =
        persistentControllerLiftCfgRouted M
          (persistentControllerRouteMainThroughDividend (false, true))
          (highBandMinFacPersistentCfg M (Sum.inr (false, true))
            (Sum.inr (Sum.inr none)) S₁) := by
    apply quotientInitialCfg_ext
    · first
        | rfl
        | simp [persistentControllerLiftCfgRouted,
            persistentControllerTargetLabel_phase]
    · rfl
    · intro k
      rfl

  have hWhole :
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (Turing.initList (highBandMinFacQuotientFinTM2 M) bits)
        (persistentControllerLiftCfgRouted M true
          (highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
            (Sum.inl M.machine.tm.initialState) S₂)) := by
    rw [hInitial]
    exact hCopyLift.trans (by
      rw [hJoin]
      exact hRestoreLift)

  have hTarget :
      persistentControllerLiftCfgRouted M true
          (highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
            (Sum.inl M.machine.tm.initialState) S₂) =
        { l := some (Sum.inr quotientPrepareDividendLabel)
          var := Sum.inl M.machine.tm.initialState
          stk := persistentControllerLiftStacks M S₂ } := by
    apply quotientInitialCfg_ext
    · first
        | rfl
        | simp [persistentControllerLiftCfgRouted,
            persistentControllerTargetLabel, highBandMinFacPersistentCfg]
    · rfl
    · intro k
      rfl

  have hInput :
      S₂ (persistentInputStack M) = bits := by
    show persistentRestoreInputRunStacks M S₁ bits.reverse
      (persistentInputStack M) = bits
    rw [persistentRestoreInputRunStacks_input]
    have hS₁ : S₁ (persistentInputStack M) = [] := hS₁Input
    simp [hS₁, List.reverse_reverse]

  have hCofactor :
      S₂ (persistentCofactorStack M) = bits := by
    show persistentRestoreInputRunStacks M S₁ bits.reverse
      (persistentCofactorStack M) = bits
    rw [persistentRestoreInputRunStacks_cofactor]
    have hS₁ : S₁ (persistentCofactorStack M) = [] := by
      calc
        S₁ (persistentCofactorStack M) = S₀ (persistentCofactorStack M) := by
          apply persistentCopyInputRunStacks_preserves
          · exact Ne.symm (persistentInput_ne_cofactor M)
          · exact Ne.symm (persistentScratch_ne_cofactor M)
        _ = [] := by
          simp [S₀, quotientInitialPersistentStacks,
            persistentInputStack, persistentCofactorStack]
    simp [hS₁, List.reverse_reverse]

  have hScratch :
      S₂ (persistentCopyScratchStack M) = [] :=
    persistentRestoreInputRunStacks_scratch M S₁ bits.reverse

  have hNext :
      S₂ (.inr (false, false)) = [] := by
    have h1 :
        S₁ (.inr (false, false)) = S₀ (.inr (false, false)) := by
      apply persistentCopyInputRunStacks_preserves
      · intro h
        cases h
      · intro h
        cases h
    have h2 :
        S₂ (.inr (false, false)) = S₁ (.inr (false, false)) := by
      apply persistentRestoreInputRunStacks_preserves
      · intro h
        cases h
      · intro h
        cases h
      · intro h
        cases h
    rw [h2, h1]
    simp [S₀, quotientInitialPersistentStacks, persistentInputStack]

  have hOtherMinFac :
      ∀ k : M.machine.tm.K, k ≠ M.machine.tm.k₀ →
        S₂ (.inl k) = [] := by
    intro k hk
    have hInputNe :
        (.inl k : PersistentControllerStackIndex M) ≠
          persistentInputStack M := by
      intro h
      change Sum.inl k = Sum.inl M.machine.tm.k₀ at h
      injection h with h'
      exact hk h'
    have hScratchNe :
        (.inl k : PersistentControllerStackIndex M) ≠
          persistentCopyScratchStack M := by
      intro h
      cases h
    have hCofactorNe :
        (.inl k : PersistentControllerStackIndex M) ≠
          persistentCofactorStack M := by
      intro h
      cases h
    have hCopy :
        S₁ (.inl k) = S₀ (.inl k) :=
      persistentCopyInputRunStacks_preserves M S₀ bits (.inl k)
        hInputNe hScratchNe
    have hRestore :
        S₂ (.inl k) = S₁ (.inl k) :=
      persistentRestoreInputRunStacks_preserves M S₁ bits.reverse (.inl k)
        hInputNe hScratchNe hCofactorNe
    have hInitialEmpty : S₀ (.inl k) = [] := by
      simp [S₀, quotientInitialPersistentStacks, persistentInputStack,
        Function.update_of_ne, hk]
    rw [hRestore, hCopy, hInitialEmpty]

  have hInitialAccumulator :
      S₀ (.inr (false, true)) = [] := by
    simp [S₀, quotientInitialPersistentStacks, persistentInputStack]
  have hInputNe :
      (.inr (false, true) : PersistentControllerStackIndex M) ≠
        persistentInputStack M := by
    intro h
    cases h
  have hScratchNe :
      (.inr (false, true) : PersistentControllerStackIndex M) ≠
        persistentCopyScratchStack M := by
    intro h
    cases h
  have hCofactorNe :
      (.inr (false, true) : PersistentControllerStackIndex M) ≠
        persistentCofactorStack M := by
    intro h
    cases h
  have hAccumulatorCopy :
      S₁ (.inr (false, true)) = S₀ (.inr (false, true)) :=
    persistentCopyInputRunStacks_preserves M S₀ bits
      (.inr (false, true)) hInputNe hScratchNe
  have hAccumulatorRestore :
      S₂ (.inr (false, true)) = S₁ (.inr (false, true)) :=
    persistentRestoreInputRunStacks_preserves M S₁ bits.reverse
      (.inr (false, true)) hInputNe hScratchNe hCofactorNe
  have hAccumulator :
      S₂ (.inr (false, true)) = [] := by
    rw [hAccumulatorRestore, hAccumulatorCopy, hInitialAccumulator]

  rw [hTarget] at hWhole
  exact ⟨S₂, hWhole, hInput, hCofactor, hScratch, hNext,
    hOtherMinFac, hAccumulator⟩

/-- Complete first factor round from the public finite-machine input. This
includes the initial persistent copy/restore controller, dividend
preparation, the actual minFac execution, factor-save/alignment, restoring
division, and exact quotient-output dispatch. -/
theorem highBandMinFacQuotient_reaches_firstFactorRound
    (M : HighBandMinFacMachine) (n : ℕ) (hn : 0 < n) :
    ∃ final : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (Turing.initList (highBandMinFacQuotientFinTM2 M)
          (highBandMinFacQuotientInput M n)) final
      ∧ (final.l = none ∨
        final.l = some (Sum.inr (.inl (true, true)))) := by
  obtain ⟨Sfinal, hReach, hInput, hCofactor, hScratch, hNext, hOtherMinFac, _hAccumulator⟩ :=
    quotientInitialRestore_reaches M n
  let base : QuotientAuxStackFamily M := quotientInitialAuxBase M Sfinal
  have hbase : QuotientMinFacCallStart M n base := by
    refine ⟨?_, ?_, ?_⟩
    · have hN : Sfinal (Sum.inr (false, false)) = [] := hNext
      change cast (congrArg List
          (persistentControllerStackAlphabet M (.inr (false, false))))
          (Sfinal (.inr (false, false))) = []
      rw [hN]
      try rfl
    · have hC : Sfinal (Sum.inr (true, false)) =
          highBandMinFacQuotientInput M n := hCofactor
      change cast (congrArg List
          (persistentControllerStackAlphabet M (.inr (true, false))))
          (Sfinal (.inr (true, false))) =
        quotientCofactorWord M (Computability.encodeNat n)
      rw [hC]
      first
        | (change List.map some
              (List.map M.machine.inputAlphabet.invFun
                (Computability.encodeNat n)) =
            List.map (fun bit => some (M.machine.inputAlphabet.invFun bit))
              (Computability.encodeNat n)
           rw [List.map_map]
           try rfl)
        | simp [highBandMinFacQuotientInput, quotientCofactorWord,
            persistentControllerStackAlphabet]
    · intro i
      rfl
  have hInitialStacks :
      quotientMinFacInitialStacks M n base =
        persistentControllerLiftStacks M Sfinal := by
    funext k
    cases k with
    | inl k =>
        by_cases hk : k = M.machine.tm.k₀
        · subst k
          have hInit0 :
              (Turing.initList M.machine.tm
                (List.map M.machine.inputAlphabet.invFun
                  (Computability.encodeNat n))).stk M.machine.tm.k₀ =
                List.map M.machine.inputAlphabet.invFun
                  (Computability.encodeNat n) :=
            quotientInitList_input M.machine.tm _
          have hI : Sfinal (Sum.inl M.machine.tm.k₀) =
              highBandMinFacQuotientInput M n := hInput
          show ((Turing.initList M.machine.tm
                (List.map M.machine.inputAlphabet.invFun
                  (Computability.encodeNat n))).stk M.machine.tm.k₀).map
                some = Sfinal (Sum.inl M.machine.tm.k₀)
          rw [hInit0, hI]
          try rfl
        · have hInit :
              (Turing.initList M.machine.tm
                (List.map M.machine.inputAlphabet.invFun
                  (Computability.encodeNat n))).stk k = [] :=
            quotientInitList_other M.machine.tm _ k hk
          have hSfinal : Sfinal (.inl k) = [] :=
            hOtherMinFac k hk
          show ((Turing.initList M.machine.tm
                (List.map M.machine.inputAlphabet.invFun
                  (Computability.encodeNat n))).stk k).map
                some = Sfinal (Sum.inl k)
          rw [hInit, hSfinal]
          try rfl
    | inr i =>
        cases i with
        | inl phase => rfl
        | inr i => rfl
  have hRound :=
    quotientMinFacCall_reaches_factorRound M n hn base hbase
  rcases hRound with ⟨final, hRun, hEnd⟩
  refine ⟨final, hReach.trans ?_, hEnd⟩
  rw [← hInitialStacks]
  exact hRun

end HighBandBinaryQuotientTM2InitialInput
end ThreeTen
end DirichletDivisor
