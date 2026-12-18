module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerDividendRun

@[expose] public section

/-!
# Arbitrary-length factor-save phase

After each minFac invocation, this loop drains the LSB-first encoded output.
It stores the wrapped output symbols, in reverse stack order, on the persistent
factor accumulator; it also builds the current factor's MSB-first Boolean
copy on sQ and one width marker per bit on sCNT. Exhaustion writes the factor
delimiter and advances to alignment.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

/-- The embedded minFac output stack in the enlarged stack layout. -/
abbrev quotientFactorOutputStack (M : HighBandMinFacMachine) :
    HighBandMinFacQuotientStackIndex M :=
  Sum.inl M.machine.tm.k₁

abbrev quotientFactorQIndex : Fin nStacks := ⟨sQ, by decide⟩
abbrev quotientFactorCountIndex : Fin nStacks := ⟨sCNT, by decide⟩

/-- The output word as it appears on the lifted minFac output stack:
each minFac symbol is wrapped once by the enlarged stack alphabet. -/
def quotientFactorOutputWord (M : HighBandMinFacMachine) (bits : List Bool) :
    List (QuotientLiftGlobalAlphabet M (quotientFactorOutputStack M)) :=
  bits.map (fun bit => some (M.machine.outputAlphabet.invFun bit))

theorem quotientFactorOutputWord_append
    (M : HighBandMinFacMachine) (a b : List Bool) :
    quotientFactorOutputWord M (a ++ b) =
      quotientFactorOutputWord M a ++ quotientFactorOutputWord M b :=
  List.map_append

/-- The factor accumulator's encoding of a Boolean factor word. The extra
outer Option is the delimiter layer; none separates successive factors. -/
def quotientFactorAccumulatorWord (M : HighBandMinFacMachine) (bits : List Bool) :
    List (QuotientLiftGlobalAlphabet M (factorAccumulator M)) :=
  bits.map (fun bit =>
    (some (some (M.machine.outputAlphabet.invFun bit)) :
      QuotientLiftGlobalAlphabet M (factorAccumulator M)))

theorem quotientFactorAccumulatorWord_append
    (M : HighBandMinFacMachine) (a b : List Bool) :
    quotientFactorAccumulatorWord M (a ++ b) =
      quotientFactorAccumulatorWord M a ++ quotientFactorAccumulatorWord M b :=
  List.map_append

/-- A factor of n bits contributes exactly n width markers. -/
def quotientFactorCountWord (M : HighBandMinFacMachine) (n : ℕ) :
    List (QuotientLiftGlobalAlphabet M
      (quotientStack M quotientFactorCountIndex)) :=
  List.replicate n true

theorem quotientFactorCountWord_succ
    (M : HighBandMinFacMachine) (n : ℕ) :
    quotientFactorCountWord M (n + 1) =
      quotientFactorCountWord M n ++ quotientFactorCountWord M 1 := by
  unfold quotientFactorCountWord
  exact List.replicate_succ'

private theorem quotientFactorOutput_ne_accumulator
    (M : HighBandMinFacMachine) :
    quotientFactorOutputStack M ≠ factorAccumulator M := by
  intro h
  cases h

private theorem quotientFactorOutput_ne_q
    (M : HighBandMinFacMachine) :
    quotientFactorOutputStack M ≠
      quotientStack M quotientFactorQIndex := by
  intro h
  cases h

private theorem quotientFactorOutput_ne_count
    (M : HighBandMinFacMachine) :
    quotientFactorOutputStack M ≠
      quotientStack M quotientFactorCountIndex := by
  intro h
  cases h

private theorem quotientFactorAccumulator_ne_q
    (M : HighBandMinFacMachine) :
    factorAccumulator M ≠ quotientStack M quotientFactorQIndex :=
  (quotientStack_ne_factorAccumulator M quotientFactorQIndex).symm

private theorem quotientFactorAccumulator_ne_count
    (M : HighBandMinFacMachine) :
    factorAccumulator M ≠ quotientStack M quotientFactorCountIndex :=
  (quotientStack_ne_factorAccumulator M quotientFactorCountIndex).symm

private theorem quotientFactorQ_ne_count
    (M : HighBandMinFacMachine) :
    quotientStack M quotientFactorQIndex ≠
      quotientStack M quotientFactorCountIndex := by
  intro h
  have hidx := quotientStack_injective M h
  exact (by decide : quotientFactorQIndex ≠ quotientFactorCountIndex) hidx

/-- Stack snapshot after saving one bit from the minFac output. -/
noncomputable def quotientSaveFactorPushStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    QuotientControllerGadgetStacks M := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  classical
  let output := quotientFactorOutputStack M
  let accumulator := factorAccumulator M
  let q := quotientStack M quotientFactorQIndex
  let count := quotientStack M quotientFactorCountIndex
  let S₁ := Function.update S output (quotientFactorOutputWord M bits)
  let S₂ := Function.update S₁ accumulator
    (some (some (M.machine.outputAlphabet.invFun bit)) :: S₁ accumulator)
  let S₃ := Function.update S₂ q (bit :: S₂ q)
  exact Function.update S₃ count (true :: S₃ count)

/-- On output exhaustion, append a delimiter to the factor accumulator and
move to the divisor-alignment phase. -/
noncomputable def quotientSaveFactorDoneStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    QuotientControllerGadgetStacks M := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  classical
  let S₁ := Function.update S (quotientFactorOutputStack M) []
  exact Function.update S₁ (factorAccumulator M) (none :: S₁ (factorAccumulator M))

/-- Saving one factor bit consumes exactly the corresponding output symbol. -/
theorem quotientSaveFactorPushStacks_output
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientSaveFactorPushStacks M S bit bits
      (quotientFactorOutputStack M) =
        quotientFactorOutputWord M bits := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hOutAcc := quotientFactorOutput_ne_accumulator M
  have hOutQ := quotientFactorOutput_ne_q M
  have hOutCount := quotientFactorOutput_ne_count M
  dsimp only [quotientSaveFactorPushStacks]
  exact (Function.update_of_ne hOutCount _ _).trans
    ((Function.update_of_ne hOutQ _ _).trans
      ((Function.update_of_ne hOutAcc _ _).trans
        (Function.update_self _ _ _)))

/-- The persistent accumulator receives the popped symbol at its head. -/
theorem quotientSaveFactorPushStacks_accumulator
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientSaveFactorPushStacks M S bit bits
      (factorAccumulator M) =
        some (some (M.machine.outputAlphabet.invFun bit)) ::
          S (factorAccumulator M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hOutAcc := quotientFactorOutput_ne_accumulator M
  have hAccQ := quotientFactorAccumulator_ne_q M
  have hAccCount := quotientFactorAccumulator_ne_count M
  dsimp only [quotientSaveFactorPushStacks]
  exact (Function.update_of_ne hAccCount _ _).trans
    ((Function.update_of_ne hAccQ _ _).trans
      ((Function.update_self _ _ _).trans
        (congrArg (List.cons _) (Function.update_of_ne (Ne.symm hOutAcc) _ _))))

/-- The Boolean copy on sQ is built in reverse order. -/
theorem quotientSaveFactorPushStacks_q
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientSaveFactorPushStacks M S bit bits
      (quotientStack M quotientFactorQIndex) =
        bit :: S (quotientStack M quotientFactorQIndex) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hOutQ := quotientFactorOutput_ne_q M
  have hAccQ := quotientFactorAccumulator_ne_q M
  have hQCount := quotientFactorQ_ne_count M
  dsimp only [quotientSaveFactorPushStacks]
  exact (Function.update_of_ne hQCount _ _).trans
    ((Function.update_self _ _ _).trans
      (congrArg (List.cons bit)
        ((Function.update_of_ne (Ne.symm hAccQ) _ _).trans
          (Function.update_of_ne (Ne.symm hOutQ) _ _))))

/-- Every saved factor bit contributes one true marker to sCNT. -/
theorem quotientSaveFactorPushStacks_count
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) :
    quotientSaveFactorPushStacks M S bit bits
      (quotientStack M quotientFactorCountIndex) =
        true :: S (quotientStack M quotientFactorCountIndex) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hOutCount := quotientFactorOutput_ne_count M
  have hAccCount := quotientFactorAccumulator_ne_count M
  have hQCount := quotientFactorQ_ne_count M
  dsimp only [quotientSaveFactorPushStacks]
  exact (Function.update_self _ _ _).trans
    (congrArg (List.cons true)
      ((Function.update_of_ne (Ne.symm hQCount) _ _).trans
        ((Function.update_of_ne (Ne.symm hAccCount) _ _).trans
          (Function.update_of_ne (Ne.symm hOutCount) _ _))))

/-- The delimiter step leaves the minFac output stack empty. -/
theorem quotientSaveFactorDoneStacks_output
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    quotientSaveFactorDoneStacks M S
      (quotientFactorOutputStack M) = [] := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hOutAcc := quotientFactorOutput_ne_accumulator M
  dsimp only [quotientSaveFactorDoneStacks]
  exact (Function.update_of_ne hOutAcc _ _).trans
    (Function.update_self _ _ _)

/-- The delimiter is placed above the reversed encoding of the saved factor. -/
theorem quotientSaveFactorDoneStacks_accumulator
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    quotientSaveFactorDoneStacks M S (factorAccumulator M) =
      none :: S (factorAccumulator M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hOutAcc := quotientFactorOutput_ne_accumulator M
  dsimp only [quotientSaveFactorDoneStacks]
  exact (Function.update_self _ _ _).trans
    (congrArg (List.cons none) (Function.update_of_ne (Ne.symm hOutAcc) _ _))

/-- The delimiter step preserves the current quotient divisor buffer. -/
theorem quotientSaveFactorDoneStacks_q
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    quotientSaveFactorDoneStacks M S
      (quotientStack M quotientFactorQIndex) =
        S (quotientStack M quotientFactorQIndex) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hOutQ := quotientFactorOutput_ne_q M
  have hAccQ := quotientFactorAccumulator_ne_q M
  dsimp only [quotientSaveFactorDoneStacks]
  exact (Function.update_of_ne (Ne.symm hAccQ) _ _).trans
    (Function.update_of_ne (Ne.symm hOutQ) _ _)

/-- The delimiter step preserves the factor-width markers. -/
theorem quotientSaveFactorDoneStacks_count
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    quotientSaveFactorDoneStacks M S
      (quotientStack M quotientFactorCountIndex) =
        S (quotientStack M quotientFactorCountIndex) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hOutCount := quotientFactorOutput_ne_count M
  have hAccCount := quotientFactorAccumulator_ne_count M
  dsimp only [quotientSaveFactorDoneStacks]
  exact (Function.update_of_ne (Ne.symm hAccCount) _ _).trans
    (Function.update_of_ne (Ne.symm hOutCount) _ _)

/-- A present output bit is stored in the factor accumulator, copied to sQ,
and counted on sCNT before the loop repeats. -/
theorem quotientSaveFactorStmt_present_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : Option Bool) (bit : Bool) (bits : List Bool)
    (hOutput :
      S (quotientFactorOutputStack M) =
        quotientFactorOutputWord M (bit :: bits)) :
    Turing.TM2.stepAux
      (quotientSaveFactorStmt M)
      (quotientEmbedState M state) S =
      { l := some (Sum.inr quotientControllerMinFacReturnLabel)
        var := quotientEmbedState M (some bit)
        stk := quotientSaveFactorPushStacks M S bit bits } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hhead :
      (S (quotientFactorOutputStack M)).head? =
        some (some (M.machine.outputAlphabet.invFun bit)) := by
    rw [hOutput]
    rfl
  have htail :
      (S (quotientFactorOutputStack M)).tail =
        quotientFactorOutputWord M bits := by
    rw [hOutput]
    rfl
  unfold quotientSaveFactorStmt
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _
    (quotientEmbedState M (some bit)) hhead htail ?_).trans ?_
  · exact congrArg (quotientEmbedState M)
      (congrArg some (M.machine.outputAlphabet.right_inv bit))
  · first
      | rfl
      | simp [quotientSaveFactorPushStacks, quotientFactorOutputWord,
          quotientFactorAccumulatorWord, quotientEmbedState,
          Turing.TM2.stepAux]

/-- An empty output receives its delimiter and enters divisor alignment. -/
theorem quotientSaveFactorStmt_empty_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : Option Bool)
    (hOutput : S (quotientFactorOutputStack M) = []) :
    Turing.TM2.stepAux
      (quotientSaveFactorStmt M)
      (quotientEmbedState M state) S =
      { l := some (Sum.inr quotientAlignDivisorLabel)
        var := quotientEmbedState M none
        stk := quotientSaveFactorDoneStacks M S } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hhead :
      (S (quotientFactorOutputStack M)).head? = none := by
    rw [hOutput]
    rfl
  have htail :
      (S (quotientFactorOutputStack M)).tail = [] := by
    rw [hOutput]
    rfl
  unfold quotientSaveFactorStmt
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _
    (quotientEmbedState M none) hhead htail rfl).trans ?_
  first
    | rfl
    | simp [quotientSaveFactorDoneStacks, quotientEmbedState,
        Turing.TM2.stepAux]

/-- The combined finite table routes the minFac return label to the
factor-save loop. -/
private theorem highBandMinFacQuotientProgram_saveFactor
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientControllerMinFacReturnLabel) =
        quotientSaveFactorStmt M := by
  exact highBandMinFacQuotientProgram_controller_factorSave M

/-- A Boolean word typed as an sQ-stack word. -/
def quotientFactorQWord (M : HighBandMinFacMachine) (bits : List Bool) :
    List (QuotientLiftGlobalAlphabet M (quotientStack M quotientFactorQIndex)) :=
  bits

theorem quotientFactorQWord_append (M : HighBandMinFacMachine) (a b : List Bool) :
    quotientFactorQWord M (a ++ b) =
      quotientFactorQWord M a ++ quotientFactorQWord M b := rfl

/-- The recursive stack snapshot after consuming all minFac output bits. -/
noncomputable def quotientSaveFactorRunStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    List Bool → QuotientControllerGadgetStacks M
  | [] => quotientSaveFactorDoneStacks M S
  | bit :: bits =>
      quotientSaveFactorRunStacks M
        (quotientSaveFactorPushStacks M S bit bits) bits

/-- The completed factor-save loop empties the embedded minFac output. -/
theorem quotientSaveFactorRunStacks_output
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool) :
    quotientSaveFactorRunStacks M S bits
      (quotientFactorOutputStack M) = [] := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      exact quotientSaveFactorDoneStacks_output M S
  | cons bit bits ih =>
      change quotientSaveFactorRunStacks M
        (quotientSaveFactorPushStacks M S bit bits) bits
        (quotientFactorOutputStack M) = []
      exact ih (quotientSaveFactorPushStacks M S bit bits)

/-- After factor-save, the accumulator contains the delimiter, then the
factor's reversed encoded word, then its previous contents. -/
theorem quotientSaveFactorRunStacks_accumulator
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool) :
    quotientSaveFactorRunStacks M S bits (factorAccumulator M) =
      none :: (quotientFactorAccumulatorWord M bits.reverse ++
        S (factorAccumulator M)) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      exact quotientSaveFactorDoneStacks_accumulator M S
  | cons bit bits ih =>
      change quotientSaveFactorRunStacks M
        (quotientSaveFactorPushStacks M S bit bits) bits
        (factorAccumulator M) =
        none :: (quotientFactorAccumulatorWord M (bit :: bits).reverse ++
          S (factorAccumulator M))
      rw [ih (quotientSaveFactorPushStacks M S bit bits),
        quotientSaveFactorPushStacks_accumulator,
        List.reverse_cons, quotientFactorAccumulatorWord_append, List.append_assoc]
      try rfl

/-- After factor-save, sQ holds the factor's MSB-first bit word. -/
theorem quotientSaveFactorRunStacks_q
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool) :
    quotientSaveFactorRunStacks M S bits
      (quotientStack M quotientFactorQIndex) =
        quotientFactorQWord M bits.reverse ++ S (quotientStack M quotientFactorQIndex) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      exact quotientSaveFactorDoneStacks_q M S
  | cons bit bits ih =>
      change quotientSaveFactorRunStacks M
        (quotientSaveFactorPushStacks M S bit bits) bits
        (quotientStack M quotientFactorQIndex) =
        quotientFactorQWord M (bit :: bits).reverse ++
          S (quotientStack M quotientFactorQIndex)
      rw [ih (quotientSaveFactorPushStacks M S bit bits),
        quotientSaveFactorPushStacks_q, List.reverse_cons,
        quotientFactorQWord_append, List.append_assoc]
      try rfl

/-- After factor-save, sCNT has exactly one marker per output bit. -/
theorem quotientSaveFactorRunStacks_count
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool) :
    quotientSaveFactorRunStacks M S bits
      (quotientStack M quotientFactorCountIndex) =
        quotientFactorCountWord M bits.length ++
          S (quotientStack M quotientFactorCountIndex) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      exact quotientSaveFactorDoneStacks_count M S
  | cons bit bits ih =>
      change quotientSaveFactorRunStacks M
        (quotientSaveFactorPushStacks M S bit bits) bits
        (quotientStack M quotientFactorCountIndex) =
        quotientFactorCountWord M (bit :: bits).length ++
          S (quotientStack M quotientFactorCountIndex)
      rw [ih (quotientSaveFactorPushStacks M S bit bits),
        quotientSaveFactorPushStacks_count, List.length_cons,
        quotientFactorCountWord_succ, List.append_assoc]
      rfl

/-- The actual encoded minFac output word is precisely the stack word used
by the factor-save loop. -/
theorem quotientFactorOutputWord_encodeNat
    (M : HighBandMinFacMachine) (n : ℕ) :
    quotientFactorOutputWord M (Computability.encodeNat (Nat.minFac n)) =
      List.map some (highBandMinFacOutput M n) := by
  simp [quotientFactorOutputWord, highBandMinFacOutput, List.map_map]

/-- Execute factor saving to exhaustion in the combined finite table. -/
theorem quotientSaveFactor_reaches
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (state : Option Bool) (bits : List Bool)
    (hOutput :
      S (quotientFactorOutputStack M) =
        quotientFactorOutputWord M bits) :
    Turing.TM2.Reaches
      (highBandMinFacQuotientProgram M)
      { l := some (Sum.inr quotientControllerMinFacReturnLabel)
        var := quotientEmbedState M state
        stk := S }
      { l := some (Sum.inr quotientAlignDivisorLabel)
        var := quotientEmbedState M none
        stk := quotientSaveFactorRunStacks M S bits } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S state with
  | nil =>
      have hOutput' :
          S (quotientFactorOutputStack M) = [] := by
        simpa [quotientFactorOutputWord] using hOutput
      have hStep :=
        quotientSaveFactorStmt_empty_step M S state hOutput'
      have hedge :
          ({ l := some (Sum.inr quotientAlignDivisorLabel)
             var := quotientEmbedState M none
             stk := quotientSaveFactorRunStacks M S [] } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientControllerMinFacReturnLabel)
              var := quotientEmbedState M state
              stk := S } := by
        change
          ({ l := some (Sum.inr quotientAlignDivisorLabel)
             var := quotientEmbedState M none
             stk := quotientSaveFactorRunStacks M S [] } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          some (Turing.TM2.stepAux
            (highBandMinFacQuotientProgram M
              (Sum.inr quotientControllerMinFacReturnLabel))
            (quotientEmbedState M state) S)
        rw [highBandMinFacQuotientProgram_saveFactor, hStep]
        rfl
      exact Relation.ReflTransGen.single hedge
  | cons bit bits ih =>
      let S' := quotientSaveFactorPushStacks M S bit bits
      have hOutput' :
          S' (quotientFactorOutputStack M) =
            quotientFactorOutputWord M bits := by
        simpa [S'] using
          quotientSaveFactorPushStacks_output M S bit bits
      have hStep :=
        quotientSaveFactorStmt_present_step M S state bit bits hOutput
      have hedge :
          ({ l := some (Sum.inr quotientControllerMinFacReturnLabel)
             var := quotientEmbedState M (some bit)
             stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          Turing.TM2.step (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr quotientControllerMinFacReturnLabel)
              var := quotientEmbedState M state
              stk := S } := by
        change
          ({ l := some (Sum.inr quotientControllerMinFacReturnLabel)
             var := quotientEmbedState M (some bit)
             stk := S' } :
            Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)) ∈
          some (Turing.TM2.stepAux
            (highBandMinFacQuotientProgram M
              (Sum.inr quotientControllerMinFacReturnLabel))
            (quotientEmbedState M state) S)
        rw [highBandMinFacQuotientProgram_saveFactor, hStep]
        rfl
      have hrest := ih S' (some bit) hOutput'
      exact Relation.ReflTransGen.head hedge hrest

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
