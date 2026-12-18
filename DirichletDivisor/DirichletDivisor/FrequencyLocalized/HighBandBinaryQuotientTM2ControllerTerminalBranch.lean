module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerTerminalCleanupChain
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerGadgets

@[expose] public section

/-!
# Quotient-one dispatch composed with terminal cleanup

The dispatcher theorem identifies the exact one-step transition from the
canonical quotient [true]. This module packages that transition together with
the already-proved six-stack cleanup and next-input drain, yielding one
reachability theorem from quotient-one dispatch all the way to halt.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

/-- Stack snapshot immediately after the quotient-one dispatcher has consumed
the singleton output [true]. The dispatcher places a temporary copy of that
bit in the next-input buffer and sQ; terminal cleanup removes both. -/
def quotientOneTerminalDispatchStacks
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M) :
    QuotientTerminalCleanupStacks M :=
  Function.update
    (Function.update
      (Function.update
        (Function.update S
          (quotientStack M ⟨sOUT, by decide⟩) [])
        (nextInputBuffer M)
        [some (M.machine.inputAlphabet.invFun true)])
      (quotientStack M ⟨sQ, by decide⟩) [true])
    (quotientStack M ⟨sOUT, by decide⟩) []

/-- A dispatch update to sOUT or sQ leaves a different quotient stack
unchanged; the temporary next-input write is disjoint from every quotient
stack as well. -/
private theorem quotientOneDispatchStacks_quotient_ne
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (i : Fin nStacks)
    (hOut : (⟨sOUT, by decide⟩ : Fin nStacks) ≠ i)
    (hQ : (⟨sQ, by decide⟩ : Fin nStacks) ≠ i) :
    quotientOneTerminalDispatchStacks M S (quotientStack M i) =
      S (quotientStack M i) := by
  let iOut : Fin nStacks := ⟨sOUT, by decide⟩
  let iQ : Fin nStacks := ⟨sQ, by decide⟩
  have hout : quotientStack M iOut ≠ quotientStack M i := by
    intro hij
    exact hOut (quotientStack_injective M hij)
  have hq : quotientStack M iQ ≠ quotientStack M i := by
    intro hij
    exact hQ (quotientStack_injective M hij)
  unfold quotientOneTerminalDispatchStacks
  let A : QuotientTerminalCleanupStacks M := Function.update S (quotientStack M iOut) []
  let B : QuotientTerminalCleanupStacks M :=
    Function.update A (nextInputBuffer M) [some (M.machine.inputAlphabet.invFun true)]
  let C : QuotientTerminalCleanupStacks M := Function.update B (quotientStack M iQ) [true]
  let D : QuotientTerminalCleanupStacks M := Function.update C (quotientStack M iOut) []
  have h1 : D (quotientStack M i) = C (quotientStack M i) :=
    Function.update_of_ne (Ne.symm hout) [] C
  have h2 : C (quotientStack M i) = B (quotientStack M i) :=
    Function.update_of_ne (Ne.symm hq) [true] B
  have h3 : B (quotientStack M i) = A (quotientStack M i) :=
    Function.update_of_ne (quotientStack_ne_nextInput M i)
      [some (M.machine.inputAlphabet.invFun true)] A
  have h4 : A (quotientStack M i) = S (quotientStack M i) :=
    Function.update_of_ne (Ne.symm hout) [] S
  exact h1.trans (h2.trans (h3.trans h4))

/-- After the first quotient-one dispatch step, the next-input buffer contains
exactly the one temporary symbol written by the dispatcher. -/
theorem quotientOneTerminalDispatchStacks_nextInput
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M) :
    quotientOneTerminalDispatchStacks M S (nextInputBuffer M) =
      [some (M.machine.inputAlphabet.invFun true)] := by
  let iOut : Fin nStacks := ⟨sOUT, by decide⟩
  let iQ : Fin nStacks := ⟨sQ, by decide⟩
  have hout : quotientStack M iOut ≠ nextInputBuffer M :=
    quotientStack_ne_nextInput M iOut
  have hq : quotientStack M iQ ≠ nextInputBuffer M :=
    quotientStack_ne_nextInput M iQ
  unfold quotientOneTerminalDispatchStacks
  let A : QuotientTerminalCleanupStacks M := Function.update S (quotientStack M iOut) []
  let B : QuotientTerminalCleanupStacks M :=
    Function.update A (nextInputBuffer M) [some (M.machine.inputAlphabet.invFun true)]
  let C : QuotientTerminalCleanupStacks M := Function.update B (quotientStack M iQ) [true]
  let D : QuotientTerminalCleanupStacks M := Function.update C (quotientStack M iOut) []
  have h1 : D (nextInputBuffer M) = C (nextInputBuffer M) :=
    Function.update_of_ne (Ne.symm hout) [] C
  have h2 : C (nextInputBuffer M) = B (nextInputBuffer M) :=
    Function.update_of_ne (Ne.symm hq) [true] B
  have h3 : B (nextInputBuffer M) = [some (M.machine.inputAlphabet.invFun true)] :=
    Function.update_self (nextInputBuffer M)
      [some (M.machine.inputAlphabet.invFun true)] A
  exact h1.trans (h2.trans h3)

/-- After quotient-one dispatch, sQ contains the one temporary true bit. -/
theorem quotientOneTerminalDispatchStacks_q
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M) :
    quotientOneTerminalDispatchStacks M S
      (quotientStack M ⟨sQ, by decide⟩) = [true] := by
  let iOut : Fin nStacks := ⟨sOUT, by decide⟩
  let iQ : Fin nStacks := ⟨sQ, by decide⟩
  have hout : quotientStack M iOut ≠ quotientStack M iQ := by
    intro hij
    exact (by decide :
      (⟨sOUT, by decide⟩ : Fin nStacks) ≠ ⟨sQ, by decide⟩)
      (quotientStack_injective M hij)
  unfold quotientOneTerminalDispatchStacks
  let A : QuotientTerminalCleanupStacks M := Function.update S (quotientStack M iOut) []
  let B : QuotientTerminalCleanupStacks M :=
    Function.update A (nextInputBuffer M) [some (M.machine.inputAlphabet.invFun true)]
  let C : QuotientTerminalCleanupStacks M := Function.update B (quotientStack M iQ) [true]
  let D : QuotientTerminalCleanupStacks M := Function.update C (quotientStack M iOut) []
  have h1 : D (quotientStack M iQ) = C (quotientStack M iQ) :=
    Function.update_of_ne (Ne.symm hout) [] C
  have h2 : C (quotientStack M iQ) = [true] :=
    Function.update_self (quotientStack M iQ) [true] B
  exact h1.trans h2

/-- From the actual singleton-quotient dispatcher configuration, execute its
one-step branch into terminal cleanup and then clear all six quotient work
stacks plus the temporary next-input buffer. The final local state is the
wrapper's designated initial state and the machine is halted. -/
theorem highBandMinFacQuotientTerminalBranch_reaches_of_state
    (M : HighBandMinFacMachine)
    (state : QuotientLiftGlobalState M)
    (S : QuotientTerminalCleanupStacks M)
    (nrBits wBits dBits rBits seenBits : List Bool)
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = [true])
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = [])
    (hNR : S (quotientStack M ⟨sNR, by decide⟩) = nrBits)
    (hW : S (quotientStack M ⟨sW, by decide⟩) = wBits)
    (hD : S (quotientStack M ⟨sD, by decide⟩) = dBits)
    (hR : S (quotientStack M ⟨sR, by decide⟩) = rBits)
    (hSeen : S (quotientStack M ⟨sSEEN, by decide⟩) = seenBits) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := state
        stk := S }
      { l := none
        var := Sum.inr (.inl (.inr none))
        stk :=
          Function.update
            (Function.update
              (Function.update
                (Function.update
                  (Function.update
                    (Function.update
                      (Function.update
                        (quotientOneTerminalDispatchStacks M S)
                        (quotientStack M ⟨sNR, by decide⟩) [])
                      (quotientStack M ⟨sW, by decide⟩) [])
                    (quotientStack M ⟨sD, by decide⟩) [])
                  (quotientStack M ⟨sR, by decide⟩) [])
                (quotientStack M ⟨sSEEN, by decide⟩) [])
              (quotientStack M ⟨sQ, by decide⟩) [])
            (nextInputBuffer M) [] } := by
  let iNR : Fin nStacks := ⟨sNR, by decide⟩
  let iW : Fin nStacks := ⟨sW, by decide⟩
  let iD : Fin nStacks := ⟨sD, by decide⟩
  let iR : Fin nStacks := ⟨sR, by decide⟩
  let iSeen : Fin nStacks := ⟨sSEEN, by decide⟩
  have hNR' : quotientOneTerminalDispatchStacks M S
      (quotientStack M iNR) = nrBits :=
    (quotientOneDispatchStacks_quotient_ne M S iNR (by decide) (by decide)).trans hNR
  have hW' : quotientOneTerminalDispatchStacks M S
      (quotientStack M iW) = wBits :=
    (quotientOneDispatchStacks_quotient_ne M S iW (by decide) (by decide)).trans hW
  have hD' : quotientOneTerminalDispatchStacks M S
      (quotientStack M iD) = dBits :=
    (quotientOneDispatchStacks_quotient_ne M S iD (by decide) (by decide)).trans hD
  have hR' : quotientOneTerminalDispatchStacks M S
      (quotientStack M iR) = rBits :=
    (quotientOneDispatchStacks_quotient_ne M S iR (by decide) (by decide)).trans hR
  have hSeen' : quotientOneTerminalDispatchStacks M S
      (quotientStack M iSeen) = seenBits :=
    (quotientOneDispatchStacks_quotient_ne M S iSeen (by decide) (by decide)).trans hSeen
  have hQ' := quotientOneTerminalDispatchStacks_q M S
  have hBuffer' := quotientOneTerminalDispatchStacks_nextInput M S

  have hDispatch :
      highBandMinFacQuotientProgram M
        (Sum.inr quotientPrepareNextInputLabel) =
          quotientPrepareNextInputStmt M := rfl
  have hOneStep0 := quotientPrepareNextInputStmt_one_step
    M S hOut hNext hQ
  have hOneStep :
      Turing.TM2.stepAux (quotientPrepareNextInputStmt M) state S =
        { l := some (Sum.inr quotientTerminalClearDividendLabel)
          var := quotientEmbedState M none
          stk := quotientOneTerminalDispatchStacks M S } := by
    rw [quotientPrepareNextInputStmt_stepAux_state_irrelevant
      M state (quotientEmbedState M (some true)) S]
    exact hOneStep0
  have hedge :
      ({ l := some (Sum.inr quotientTerminalClearDividendLabel)
         var := quotientEmbedState M none
         stk := quotientOneTerminalDispatchStacks M S } :
        Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
          (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
      Turing.TM2.step (highBandMinFacQuotientProgram M)
        { l := some (Sum.inr quotientPrepareNextInputLabel)
          var := quotientEmbedState M (some true)
          stk := S } := by
    change
      ({ l := some (Sum.inr quotientTerminalClearDividendLabel)
         var := quotientEmbedState M none
         stk := quotientOneTerminalDispatchStacks M S } :
        Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
          (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
      some (Turing.TM2.stepAux
        (highBandMinFacQuotientProgram M
          (Sum.inr quotientPrepareNextInputLabel))
        state S)
    rw [hDispatch, hOneStep]
    rfl

  have hCleanup :=
    highBandMinFacQuotientTerminalCleanup_reaches
      M (quotientOneTerminalDispatchStacks M S) none
      nrBits wBits dBits rBits seenBits [true]
      [some (M.machine.inputAlphabet.invFun true)]
      hNR' hW' hD' hR' hSeen' hQ' hBuffer'

  exact Relation.ReflTransGen.head hedge hCleanup

/-- The standard quotient-local entry state is a special case of the
state-independent post-division dispatcher theorem. -/
theorem highBandMinFacQuotientTerminalBranch_reaches
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (nrBits wBits dBits rBits seenBits : List Bool)
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = [true])
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = [])
    (hNR : S (quotientStack M ⟨sNR, by decide⟩) = nrBits)
    (hW : S (quotientStack M ⟨sW, by decide⟩) = wBits)
    (hD : S (quotientStack M ⟨sD, by decide⟩) = dBits)
    (hR : S (quotientStack M ⟨sR, by decide⟩) = rBits)
    (hSeen : S (quotientStack M ⟨sSEEN, by decide⟩) = seenBits) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := quotientEmbedState M (some true)
        stk := S }
      { l := none
        var := Sum.inr (.inl (.inr none))
        stk :=
          Function.update
            (Function.update
              (Function.update
                (Function.update
                  (Function.update
                    (Function.update
                      (Function.update
                        (quotientOneTerminalDispatchStacks M S)
                        (quotientStack M ⟨sNR, by decide⟩) [])
                      (quotientStack M ⟨sW, by decide⟩) [])
                    (quotientStack M ⟨sD, by decide⟩) [])
                  (quotientStack M ⟨sR, by decide⟩) [])
                (quotientStack M ⟨sSEEN, by decide⟩) [])
              (quotientStack M ⟨sQ, by decide⟩) [])
            (nextInputBuffer M) [] } := by
  exact highBandMinFacQuotientTerminalBranch_reaches_of_state
    M (quotientEmbedState M (some true)) S
    nrBits wBits dBits rBits seenBits
    hOut hNext hQ hNR hW hD hR hSeen

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
