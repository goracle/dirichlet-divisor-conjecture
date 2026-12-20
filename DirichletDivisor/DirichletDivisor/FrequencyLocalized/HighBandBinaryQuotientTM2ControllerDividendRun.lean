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

abbrev quotientDividendNRIndex : Fin nStacks := ⟨sNR, by decide⟩
abbrev quotientDividendWidthIndex : Fin nStacks := ⟨sW, by decide⟩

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
  have hnr := quotientStack_ne_persistentCofactor M quotientDividendNRIndex
  have hw := quotientStack_ne_persistentCofactor M quotientDividendWidthIndex
  dsimp only [quotientPrepareDividendPushStacks]
  exact (Function.update_of_ne (Ne.symm hw) _ _).trans
    ((Function.update_of_ne (Ne.symm hnr) _ _).trans (Function.update_self _ _ _))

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
  have hnrw := quotientDividend_nr_ne_width M
  have hnrco := quotientStack_ne_persistentCofactor M quotientDividendNRIndex
  dsimp only [quotientPrepareDividendPushStacks]
  exact (Function.update_of_ne hnrw _ _).trans
    ((Function.update_self _ _ _).trans
      (congrArg (List.cons bit) (Function.update_of_ne hnrco _ _)))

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
  have hnrw := quotientDividend_nr_ne_width M
  have hwco := quotientStack_ne_persistentCofactor M quotientDividendWidthIndex
  dsimp only [quotientPrepareDividendPushStacks]
  exact (Function.update_self _ _ _).trans
    (congrArg (List.cons true)
      ((Function.update_of_ne (Ne.symm hnrw) _ _).trans
        (Function.update_of_ne hwco _ _)))

/-- One dividend-preparation iteration preserves every wrapper stack
outside its cofactor, dividend, and width resources. -/
theorem quotientPrepareDividendPushStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (k : HighBandMinFacQuotientStackIndex M)
    (hCofactor : k ≠ persistentCofactor M)
    (hDividend : k ≠ quotientStack M quotientDividendNRIndex)
    (hWidth : k ≠ quotientStack M quotientDividendWidthIndex) :
    quotientPrepareDividendPushStacks M S bit bits k = S k := by
  classical
  unfold quotientPrepareDividendPushStacks
  exact (Function.update_of_ne hWidth _ _).trans
    ((Function.update_of_ne hDividend _ _).trans
      (Function.update_of_ne hCofactor _ _))

/-- The final leading-zero/width-marker update preserves every stack outside
the same three resources used by dividend preparation. -/
theorem quotientPrepareDividendDoneStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (k : HighBandMinFacQuotientStackIndex M)
    (hCofactor : k ≠ persistentCofactor M)
    (hDividend : k ≠ quotientStack M quotientDividendNRIndex)
    (hWidth : k ≠ quotientStack M quotientDividendWidthIndex) :
    quotientPrepareDividendDoneStacks M S k = S k := by
  classical
  unfold quotientPrepareDividendDoneStacks
  exact (Function.update_of_ne hWidth _ _).trans
    ((Function.update_of_ne hDividend _ _).trans
      (Function.update_of_ne hCofactor _ _))

/-- The terminal snapshot has an empty persistent cofactor. -/
theorem quotientPrepareDividendDoneStacks_cofactor
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    quotientPrepareDividendDoneStacks M S (persistentCofactor M) = [] := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hnr := quotientStack_ne_persistentCofactor M quotientDividendNRIndex
  have hw := quotientStack_ne_persistentCofactor M quotientDividendWidthIndex
  dsimp only [quotientPrepareDividendDoneStacks]
  exact (Function.update_of_ne (Ne.symm hw) _ _).trans
    ((Function.update_of_ne (Ne.symm hnr) _ _).trans (Function.update_self _ _ _))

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
  have hnrw := quotientDividend_nr_ne_width M
  have hnrco := quotientStack_ne_persistentCofactor M quotientDividendNRIndex
  dsimp only [quotientPrepareDividendDoneStacks]
  exact (Function.update_of_ne hnrw _ _).trans
    ((Function.update_self _ _ _).trans
      (congrArg (List.cons false) (Function.update_of_ne hnrco _ _)))

/-- The final width-marker stack receives one extra true marker. -/
theorem quotientPrepareDividendDoneStacks_width
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    quotientPrepareDividendDoneStacks M S
      (quotientStack M quotientDividendWidthIndex) =
        true :: S (quotientStack M quotientDividendWidthIndex) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hnrw := quotientDividend_nr_ne_width M
  have hwco := quotientStack_ne_persistentCofactor M quotientDividendWidthIndex
  dsimp only [quotientPrepareDividendDoneStacks]
  exact (Function.update_self _ _ _).trans
    (congrArg (List.cons true)
      ((Function.update_of_ne (Ne.symm hnrw) _ _).trans
        (Function.update_of_ne hwco _ _)))

/-- Evaluating a `pop` statement, with the popped head and tail named. -/
theorem quotientStepAux_pop_eq {K : Type*} [DecidableEq K] {Γ : K → Type*}
    {Λ σ : Type*} (k : K) (f : σ → Option (Γ k) → σ)
    (q : Turing.TM2.Stmt Γ Λ σ) (v : σ) (S : ∀ k, List (Γ k))
    (h : Option (Γ k)) (t : List (Γ k)) (w : σ)
    (hh : (S k).head? = h) (ht : (S k).tail = t) (hw : f v h = w) :
    Turing.TM2.stepAux (Turing.TM2.Stmt.pop k f q) v S =
      Turing.TM2.stepAux q w (Function.update S k t) := by
  subst hh
  subst ht
  subst hw
  rfl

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
  unfold quotientPrepareDividendStmt
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _ (quotientEmbedState M (some bit))
    hhead htail ?_).trans ?_
  · exact congrArg (quotientEmbedState M)
      (congrArg some (M.machine.inputAlphabet.right_inv bit))
  · first
      | rfl
      | simp [quotientPrepareDividendPushStacks, quotientCofactorWord,
          quotientEmbedState, Turing.TM2.stepAux]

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
  unfold quotientPrepareDividendStmt
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _ (quotientEmbedState M none)
    hhead htail rfl).trans ?_
  first
    | rfl
    | simp [quotientPrepareDividendDoneStacks, quotientEmbedState,
        Turing.TM2.stepAux]

/-- The combined table dispatches the dividend-preparation label to the
cofactor-to-dividend loop statement. -/
private theorem highBandMinFacQuotientProgram_prepareDividend
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (Sum.inr quotientPrepareDividendLabel) =
        quotientPrepareDividendStmt M := rfl

/-- A Boolean word typed as a dividend-stack word. -/
def quotientDividendWord (M : HighBandMinFacMachine) (bits : List Bool) :
    List (QuotientLiftGlobalAlphabet M (quotientStack M quotientDividendNRIndex)) :=
  bits

theorem quotientDividendWord_append (M : HighBandMinFacMachine) (a b : List Bool) :
    quotientDividendWord M (a ++ b) =
      quotientDividendWord M a ++ quotientDividendWord M b := rfl

/-- `n` true markers, typed as a width-stack word. -/
def quotientWidthWord (M : HighBandMinFacMachine) (n : ℕ) :
    List (QuotientLiftGlobalAlphabet M (quotientStack M quotientDividendWidthIndex)) :=
  List.replicate n true

theorem quotientWidthWord_succ (M : HighBandMinFacMachine) (n : ℕ) :
    quotientWidthWord M (n + 1) =
      quotientWidthWord M n ++ quotientWidthWord M 1 := by
  unfold quotientWidthWord
  exact List.replicate_succ'

/-- The recursive stack snapshot after consuming every cofactor bit. -/
noncomputable def quotientPrepareDividendRunStacks
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) :
    List Bool → QuotientControllerGadgetStacks M
  | [] => quotientPrepareDividendDoneStacks M S
  | bit :: bits =>
      quotientPrepareDividendRunStacks M
        (quotientPrepareDividendPushStacks M S bit bits) bits

/-- The complete dividend-preparation snapshot preserves every wrapper stack
outside its cofactor, dividend, and width resources. -/
theorem quotientPrepareDividendRunStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool)
    (k : HighBandMinFacQuotientStackIndex M)
    (hCofactor : k ≠ persistentCofactor M)
    (hDividend : k ≠ quotientStack M quotientDividendNRIndex)
    (hWidth : k ≠ quotientStack M quotientDividendWidthIndex) :
    quotientPrepareDividendRunStacks M S bits k = S k := by
  classical
  induction bits generalizing S with
  | nil =>
      simpa [quotientPrepareDividendRunStacks] using
        quotientPrepareDividendDoneStacks_preserves
          M S k hCofactor hDividend hWidth
  | cons bit bits ih =>
      change quotientPrepareDividendRunStacks M
        (quotientPrepareDividendPushStacks M S bit bits) bits k = S k
      calc
        _ = quotientPrepareDividendPushStacks M S bit bits k :=
          ih (quotientPrepareDividendPushStacks M S bit bits)
        _ = S k :=
          quotientPrepareDividendPushStacks_preserves
            M S bit bits k hCofactor hDividend hWidth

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
        false :: (quotientDividendWord M bits.reverse ++
          S (quotientStack M quotientDividendNRIndex)) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      exact quotientPrepareDividendDoneStacks_dividend M S
  | cons bit bits ih =>
      change quotientPrepareDividendRunStacks M
        (quotientPrepareDividendPushStacks M S bit bits) bits
        (quotientStack M quotientDividendNRIndex) =
          false :: (quotientDividendWord M (bit :: bits).reverse ++
            S (quotientStack M quotientDividendNRIndex))
      rw [ih, quotientPrepareDividendPushStacks_dividend, List.reverse_cons,
        quotientDividendWord_append, List.append_assoc]
      try rfl

/-- After preparation, sW contains exactly one true marker per original
cofactor bit plus the extra leading-zero marker. -/
theorem quotientPrepareDividendRunStacks_width
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool) :
    quotientPrepareDividendRunStacks M S bits
      (quotientStack M quotientDividendWidthIndex) =
        quotientWidthWord M (bits.length + 1) ++
          S (quotientStack M quotientDividendWidthIndex) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      exact quotientPrepareDividendDoneStacks_width M S
  | cons bit bits ih =>
      change quotientPrepareDividendRunStacks M
        (quotientPrepareDividendPushStacks M S bit bits) bits
        (quotientStack M quotientDividendWidthIndex) =
          quotientWidthWord M ((bit :: bits).length + 1) ++
            S (quotientStack M quotientDividendWidthIndex)
      rw [ih, quotientPrepareDividendPushStacks_width, List.length_cons,
        quotientWidthWord_succ M (bits.length + 1), List.append_assoc]
      try rfl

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
