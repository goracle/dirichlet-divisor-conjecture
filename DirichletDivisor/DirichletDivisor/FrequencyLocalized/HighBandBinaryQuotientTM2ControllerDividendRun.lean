module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerNonterminalBranch

@[expose] public section

/-!
# Persistent-cofactor to quotient-dividend loop

Before a minFac call, the wrapper copies the persistent LSB-first cofactor
onto the quotient machine's MSB-first dividend stack and creates a matching
width marker for each bit plus one leading-zero marker. This file proves the
arbitrary-length TM2 run of that setup loop and records its exact stack result.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

private abbrev quotientDividendNRIndex : Fin nStacks := ⟨sNR, by decide⟩
private abbrev quotientDividendWidthIndex : Fin nStacks := ⟨sW, by decide⟩

private theorem quotientDividend_nr_ne_width
    (M : HighBandMinFacMachine) :
    quotientStack M quotientDividendNRIndex ≠
      quotientStack M quotientDividendWidthIndex := by
  intro h
  have hidx := quotientStack_injective M h
  exact (by decide : quotientDividendNRIndex ≠ quotientDividendWidthIndex) hidx

/-- Stack snapshot after the dividend-preparation loop consumes one LSB. -/
noncomputable def quotientPrepareDividendPushStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    QuotientControllerGadgetStacks M := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  classical
  let cofactor := persistentCofactor M
  let nr := quotientStack M quotientDividendNRIndex
  let width := quotientStack M quotientDividendWidthIndex
  let S₁ := Function.update S cofactor (quotientCofactorWord M bits)
  let S₂ := Function.update S₁ nr (bit :: S₁ nr)
  exact Function.update S₂ width (true :: S₂ width)

/-- On exhaustion, add the leading zero to the dividend and its width marker,
then return control to the original minFac main label. -/
noncomputable def quotientPrepareDividendDoneStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    QuotientControllerGadgetStacks M := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  classical
  let cofactor := persistentCofactor M
  let nr := quotientStack M quotientDividendNRIndex
  let width := quotientStack M quotientDividendWidthIndex
  let S₁ := Function.update S cofactor []
  let S₂ := Function.update S₁ nr (false :: S₁ nr)
  exact Function.update S₂ width (true :: S₂ width)

/-- The live cofactor stack is exactly the unconsumed suffix after one
preparation iteration. -/
theorem quotientPrepareDividendPushStacks_cofactor
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientPrepareDividendPushStacks M S bit bits
      (persistentCofactor M) = quotientCofactorWord M bits := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientPrepareDividendPushStacks
  let nr := quotientStack M quotientDividendNRIndex
  let width := quotientStack M quotientDividendWidthIndex
  have hnr := quotientStack_ne_persistentCofactor M quotientDividendNRIndex
  have hw := quotientStack_ne_persistentCofactor M quotientDividendWidthIndex
  calc
    Function.update
        (Function.update
          (Function.update S (persistentCofactor M)
            (quotientCofactorWord M bits))
          nr (bit :: Function.update S (persistentCofactor M)
            (quotientCofactorWord M bits) nr))
        width (true :: _) (persistentCofactor M) =
      Function.update
        (Function.update S (persistentCofactor M)
          (quotientCofactorWord M bits))
        nr (bit :: Function.update S (persistentCofactor M)
          (quotientCofactorWord M bits) nr) (persistentCofactor M) := by
            exact Function.update_of_ne (Ne.symm hw) _ _
    _ = Function.update S (persistentCofactor M)
          (quotientCofactorWord M bits) (persistentCofactor M) := by
            exact Function.update_of_ne (Ne.symm hnr) _ _
    _ = quotientCofactorWord M bits := by
            exact Function.update_self _ _ _

/-- Each popped bit is prepended to the MSB-first dividend stack. -/
theorem quotientPrepareDividendPushStacks_dividend
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientPrepareDividendPushStacks M S bit bits
      (quotientStack M quotientDividendNRIndex) =
        bit :: S (quotientStack M quotientDividendNRIndex) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientPrepareDividendPushStacks
  let nr := quotientStack M quotientDividendNRIndex
  let width := quotientStack M quotientDividendWidthIndex
  have hnrw := quotientDividend_nr_ne_width M
  have hnrco := quotientStack_ne_persistentCofactor M quotientDividendNRIndex
  calc
    Function.update
        (Function.update
          (Function.update S (persistentCofactor M)
            (quotientCofactorWord M bits))
          nr (bit :: Function.update S (persistentCofactor M)
            (quotientCofactorWord M bits) nr))
        width (true :: _) nr =
      Function.update
        (Function.update S (persistentCofactor M)
          (quotientCofactorWord M bits))
        nr (bit :: Function.update S (persistentCofactor M)
          (quotientCofactorWord M bits) nr) nr := by
            exact Function.update_of_ne hnrw _ _
    _ = bit :: Function.update S (persistentCofactor M)
          (quotientCofactorWord M bits) nr := by
            exact Function.update_self _ _ _
    _ = bit :: S nr := by
            exact congrArg (List.cons bit)
              (Function.update_of_ne hnrco (quotientCofactorWord M bits) S)

/-- Every popped cofactor bit contributes one width marker. -/
theorem quotientPrepareDividendPushStacks_width
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientPrepareDividendPushStacks M S bit bits
      (quotientStack M quotientDividendWidthIndex) =
        true :: S (quotientStack M quotientDividendWidthIndex) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientPrepareDividendPushStacks
  let nr := quotientStack M quotientDividendNRIndex
  let width := quotientStack M quotientDividendWidthIndex
  have hnrw := quotientDividend_nr_ne_width M
  have hwco := quotientStack_ne_persistentCofactor M quotientDividendWidthIndex
  calc
    Function.update
        (Function.update
          (Function.update S (persistentCofactor M)
            (quotientCofactorWord M bits))
          nr (bit :: _))
        width (true :: _) width =
      true :: Function.update
        (Function.update S (persistentCofactor M)
          (quotientCofactorWord M bits))
        nr (bit :: _) width := by
            exact Function.update_self _ _ _
    _ = true :: Function.update
        (Function.update S (persistentCofactor M)
          (quotientCofactorWord M bits))
        nr width := by
            exact congrArg (List.cons true)
              (Function.update_of_ne (Ne.symm hnrw) _ _)
    _ = true :: Function.update S (persistentCofactor M)
        (quotientCofactorWord M bits) width := by
            exact congrArg (List.cons true)
              (Function.update_of_ne (Ne.symm hwco) _ _)
    _ = true :: S width := by
            exact congrArg (List.cons true)
              (Function.update_of_ne (Ne.symm hwco) _ _)

/-- The terminal snapshot has an empty persistent cofactor. -/
theorem quotientPrepareDividendDoneStacks_cofactor
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    quotientPrepareDividendDoneStacks M S (persistentCofactor M) = [] := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientPrepareDividendDoneStacks
  let nr := quotientStack M quotientDividendNRIndex
  let width := quotientStack M quotientDividendWidthIndex
  have hnr := quotientStack_ne_persistentCofactor M quotientDividendNRIndex
  have hw := quotientStack_ne_persistentCofactor M quotientDividendWidthIndex
  calc
    Function.update
        (Function.update
          (Function.update S (persistentCofactor M) [])
          nr (false :: _))
        width (true :: _) (persistentCofactor M) =
      Function.update
        (Function.update S (persistentCofactor M) [])
        nr (false :: _) (persistentCofactor M) := by
            exact Function.update_of_ne (Ne.symm hw) _ _
    _ = Function.update S (persistentCofactor M) []
          (persistentCofactor M) := by
            exact Function.update_of_ne (Ne.symm hnr) _ _
    _ = [] := by
            exact Function.update_self _ _ _

/-- The final dividend begins with the padding zero and then contains the
original cofactor bits in reverse order. -/
theorem quotientPrepareDividendDoneStacks_dividend
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    quotientPrepareDividendDoneStacks M S
      (quotientStack M quotientDividendNRIndex) =
        false :: S (quotientStack M quotientDividendNRIndex) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientPrepareDividendDoneStacks
  let nr := quotientStack M quotientDividendNRIndex
  let width := quotientStack M quotientDividendWidthIndex
  have hnrw := quotientDividend_nr_ne_width M
  have hnrco := quotientStack_ne_persistentCofactor M quotientDividendNRIndex
  calc
    Function.update
        (Function.update
          (Function.update S (persistentCofactor M) [])
          nr (false :: Function.update S (persistentCofactor M) [] nr))
        width (true :: _) nr =
      Function.update
        (Function.update S (persistentCofactor M) [])
        nr (false :: Function.update S (persistentCofactor M) [] nr) nr := by
            exact Function.update_of_ne hnrw _ _
    _ = false :: Function.update S (persistentCofactor M) [] nr := by
            exact Function.update_self _ _ _
    _ = false :: S nr := by
            exact congrArg (List.cons false)
              (Function.update_of_ne hnrco [] S)

/-- The final width-marker stack receives one extra true marker. -/
theorem quotientPrepareDividendDoneStacks_width
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    quotientPrepareDividendDoneStacks M S
      (quotientStack M quotientDividendWidthIndex) =
        true :: S (quotientStack M quotientDividendWidthIndex) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  unfold quotientPrepareDividendDoneStacks
  let nr := quotientStack M quotientDividendNRIndex
  let width := quotientStack M quotientDividendWidthIndex
  have hnrw := quotientDividend_nr_ne_width M
  have hwco := quotientStack_ne_persistentCofactor M quotientDividendWidthIndex
  calc
    Function.update
        (Function.update
          (Function.update S (persistentCofactor M) [])
          nr (false :: _))
        width (true :: _) width =
      true :: Function.update
        (Function.update S (persistentCofactor M) [])
        nr (false :: _) width := by
            exact Function.update_self _ _ _
    _ = true :: Function.update S (persistentCofactor M) []
          width := by
            exact congrArg (List.cons true)
              (Function.update_of_ne (Ne.symm hnrw) _ _)
    _ = true :: S width := by
            exact congrArg (List.cons true)
              (Function.update_of_ne (Ne.symm hwco) [] S)

/-- One nonempty preparation iteration consumes the least-significant bit
from persistentCofactor, pushes it to sNR and adds a width marker. -/
theorem quotientPrepareDividendStmt_present_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : Option Bool) (bit : Bool) (bits : List Bool)
    (hCofactor :
      S (persistentCofactor M) =
        quotientCofactorWord M (bit :: bits)) :
    Turing.TM2.stepAux
      (quotientPrepareDividendStmt M)
      (quotientEmbedState M state) S =
      { l := some (Sum.inr quotientPrepareDividendLabel)
        var := quotientEmbedState M (some bit)
        stk := quotientPrepareDividendPushStacks M S bit bits } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hhead :
      (S (persistentCofactor M)).head? =
        some (some (M.machine.inputAlphabet.invFun bit)) := by
    rw [hCofactor]
    rfl
  have htail :
      (S (persistentCofactor M)).tail =
        quotientCofactorWord M bits := by
    rw [hCofactor]
    rfl
  simp [quotientPrepareDividendStmt, quotientPrepareDividendPushStacks,
    quotientCofactorWord, quotientEmbedState, Turing.TM2.stepAux,
    hhead, htail, Equiv.apply_symm_apply]

/-- An empty cofactor appends the leading zero and starts the minFac
machine at its original main label with its initial local state. -/
theorem quotientPrepareDividendStmt_empty_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : Option Bool)
    (hCofactor : S (persistentCofactor M) = []) :
    Turing.TM2.stepAux
      (quotientPrepareDividendStmt M)
      (quotientEmbedState M state) S =
      { l := some (Sum.inl M.machine.tm.main)
        var := Sum.inl M.machine.tm.initialState
        stk := quotientPrepareDividendDoneStacks M S } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hhead :
      (S (persistentCofactor M)).head? = none := by
    rw [hCofactor]
    rfl
  have htail :
      (S (persistentCofactor M)).tail = [] := by
    rw [hCofactor]
    rfl
  simp [quotientPrepareDividendStmt, quotientPrepareDividendDoneStacks,
    quotientEmbedState, Turing.TM2.stepAux, hhead, htail]

/-- The combined table dispatches the dividend-preparation label to the
cofactor-to-dividend loop statement. -/
private theorem highBandMinFacQuotientProgram_prepareDividend
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientPrepareDividendLabel) =
        quotientPrepareDividendStmt M := rfl

/-- The recursive stack snapshot after consuming every cofactor bit. -/
noncomputable def quotientPrepareDividendRunStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    List Bool → QuotientControllerGadgetStacks M
  | [] => quotientPrepareDividendDoneStacks M S
  | bit :: bits =>
      quotientPrepareDividendRunStacks M
        (quotientPrepareDividendPushStacks M S bit bits) bits

/-- The preparation loop empties the persistent cofactor stack. -/
theorem quotientPrepareDividendRunStacks_cofactor
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool) :
    quotientPrepareDividendRunStacks M S bits
      (persistentCofactor M) = [] := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      exact quotientPrepareDividendDoneStacks_cofactor M S
  | cons bit bits ih =>
      change quotientPrepareDividendRunStacks M
        (quotientPrepareDividendPushStacks M S bit bits) bits
        (persistentCofactor M) = []
      exact ih (quotientPrepareDividendPushStacks M S bit bits)

/-- After preparation, sNR is the leading zero followed by the original
cofactor bits in MSB-first order. -/
theorem quotientPrepareDividendRunStacks_dividend
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool) :
    quotientPrepareDividendRunStacks M S bits
      (quotientStack M quotientDividendNRIndex) =
        false :: (bits.reverse ++ S (quotientStack M quotientDividendNRIndex)) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      simpa using quotientPrepareDividendDoneStacks_dividend M S
  | cons bit bits ih =>
      change quotientPrepareDividendRunStacks M
        (quotientPrepareDividendPushStacks M S bit bits) bits
        (quotientStack M quotientDividendNRIndex) =
          false :: ((bit :: bits).reverse ++
            S (quotientStack M quotientDividendNRIndex))
      rw [ih, quotientPrepareDividendPushStacks_dividend]
      simp [List.reverse_cons, List.append_assoc]

/-- After preparation, sW contains exactly one true marker per original
cofactor bit plus the extra leading-zero marker. -/
theorem quotientPrepareDividendRunStacks_width
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool) :
    quotientPrepareDividendRunStacks M S bits
      (quotientStack M quotientDividendWidthIndex) =
        List.replicate (bits.length + 1) true ++
          S (quotientStack M quotientDividendWidthIndex) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      simpa using quotientPrepareDividendDoneStacks_width M S
  | cons bit bits ih =>
      change quotientPrepareDividendRunStacks M
        (quotientPrepareDividendPushStacks M S bit bits) bits
        (quotientStack M quotientDividendWidthIndex) =
          List.replicate ((bit :: bits).length + 1) true ++
            S (quotientStack M quotientDividendWidthIndex)
      rw [ih, quotientPrepareDividendPushStacks_width]
      simp [List.replicate_succ, List.length_cons, List.append_assoc]

/-- Execute dividend preparation in the combined finite table. Starting
with the persistent cofactor encoded by bits, the loop builds
false :: bits.reverse on sNR, creates bits.length + 1 width markers,
empties the cofactor stack, and enters the original minFac main label. -/
theorem quotientPrepareDividend_reaches
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : Option Bool) (bits : List Bool)
    (hCofactor :
      S (persistentCofactor M) = quotientCofactorWord M bits) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientPrepareDividendLabel)
        var := quotientEmbedState M state
        stk := S }
      { l := some (Sum.inl M.machine.tm.main)
        var := Sum.inl M.machine.tm.initialState
        stk := quotientPrepareDividendRunStacks M S bits } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S state with
  | nil =>
      have hStep := quotientPrepareDividendStmt_empty_step M S state hCofactor
      have hedge :
          ({ l := some (Sum.inl M.machine.tm.main)
             var := Sum.inl M.machine.tm.initialState
             stk := quotientPrepareDividendRunStacks M S [] } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientPrepareDividendLabel)
              var := quotientEmbedState M state
              stk := S } := by
        change
          ({ l := some (Sum.inl M.machine.tm.main)
             var := Sum.inl M.machine.tm.initialState
             stk := quotientPrepareDividendRunStacks M S [] } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          some (Turing.TM2.stepAux
            (highBandMinFacQuotientProgram M
              (Sum.inr quotientPrepareDividendLabel))
            (quotientEmbedState M state) S)
        rw [highBandMinFacQuotientProgram_prepareDividend, hStep]
        rfl
      exact Relation.ReflTransGen.single hedge
  | cons bit bits ih =>
      let S' := quotientPrepareDividendPushStacks M S bit bits
      have hCofactor' :
          S' (persistentCofactor M) = quotientCofactorWord M bits := by
        simpa [S'] using
          quotientPrepareDividendPushStacks_cofactor M S bit bits
      have hStep :=
        quotientPrepareDividendStmt_present_step M S state bit bits hCofactor
      have hedge :
          ({ l := some (Sum.inr quotientPrepareDividendLabel)
             var := quotientEmbedState M (some bit)
             stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientPrepareDividendLabel)
              var := quotientEmbedState M state
              stk := S } := by
        change
          ({ l := some (Sum.inr quotientPrepareDividendLabel)
             var := quotientEmbedState M (some bit)
             stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          some (Turing.TM2.stepAux
            (highBandMinFacQuotientProgram M
              (Sum.inr quotientPrepareDividendLabel))
            (quotientEmbedState M state) S)
        rw [highBandMinFacQuotientProgram_prepareDividend, hStep]
        rfl
      have hrest := ih S' (some bit) hCofactor'
      exact Relation.ReflTransGen.head hedge hrest

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
