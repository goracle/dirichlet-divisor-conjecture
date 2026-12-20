module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientProgStackBounds
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2PostDivision
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2SetupSourceInput
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerRestartRun
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerNonterminalBranch
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerGadgets
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2NonterminalCleanupTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2TerminalTime

@[expose] public section

/-!
# Uniform length bounds for quotient cleanup stacks

The terminal and nonterminal dispatcher timers are exact, but are expressed
using the five live work-stack lengths at the end of restoring division.
The source-program stack-growth theorem converts those lengths into one
explicit bound in the dividend width. This file isolates that conversion
from the branch-specific controller bookkeeping.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2CleanupLengthBound

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientComposition
open HighBandBinaryQuotientExec
open HighBandBinaryQuotientProgStackBounds
open HighBandBinaryQuotientTM2SetupSourceInput
open HighBandBinaryQuotientTM2PostDivision
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2LiftOver
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientTM2NonterminalCleanupTime
open HighBandBinaryQuotientTM2TerminalTime
open HighBandBinaryQuotientPersistentLayout

/-- Common upper bound for any quotient work stack after source division,
when every source input stack initially has length at most the dividend
width. -/
def quotientDivisionStackLengthBound (w : ℕ) : ℕ :=
  w + w * (14 * w + 21) + 7 * w + 7

/-- Source-level stack growth specialized to an input whose dividend has
exactly w bits and whose initial selected stack has length at most w. -/
theorem binaryQuotientExec_stack_length_le
    (w d : ℕ) (marks bits : List Bool) (S : Stacks)
    (hInput : HighBandBinaryQuotientInput w d marks bits S)
    (hBits : bits.length = w)
    (i : Fin nStacks)
    (hInitial : (S i.val).length ≤ w) :
    (binaryQuotientProgram.exec S i.val).length ≤
      quotientDivisionStackLengthBound w := by
  have hGrowth :=
    binaryQuotientProgram_stack_length_le w d marks bits S hInput i
  rw [hBits] at hGrowth
  unfold quotientDivisionStackLengthBound
  omega

/-- Transfer the source stack bound to the actual wrapper stack family at
the quotient dispatcher port. hPost is the stack-view identity supplied
by quotientResultWrapperStacks; keeping it explicit makes this lemma
independent of the concrete persistent wrapper base. -/
theorem quotientPostDivisionStack_length_le
    (M : HighBandMinFacMachine)
    (SPost : QuotientControllerGadgetStacks M)
    (source : Stacks)
    (w d : ℕ) (marks bits : List Bool)
    (hInput : HighBandBinaryQuotientInput w d marks bits source)
    (hBits : bits.length = w)
    (hPost : ∀ i : Fin nStacks,
      SPost (quotientStack M i) =
        binaryQuotientProgram.exec source i.val)
    (i : Fin nStacks)
    (hInitial : (source i.val).length ≤ w) :
    (SPost (quotientStack M i)).length ≤
      quotientDivisionStackLengthBound w := by
  rw [hPost i]
  exact binaryQuotientExec_stack_length_le
    w d marks bits source hInput hBits i hInitial

/-- The five stacks cleared by both terminal and nonterminal branches
are all bounded by the same width-only estimate at the post-division port.
The input contract gives width-sized dividend, width-marker, and divisor
stacks, while remainder and seen-marker start empty. -/
theorem quotientFiveCleanupStackLengths_le
    (M : HighBandMinFacMachine)
    (SPost : QuotientControllerGadgetStacks M)
    (source : Stacks)
    (w d : ℕ) (marks bits : List Bool)
    (hInput : HighBandBinaryQuotientInput w d marks bits source)
    (hBits : bits.length = w)
    (hPost : ∀ i : Fin nStacks,
      SPost (quotientStack M i) =
        binaryQuotientProgram.exec source i.val) :
    (SPost (quotientStack M ⟨sNR, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (SPost (quotientStack M ⟨sW, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (SPost (quotientStack M ⟨sD, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (SPost (quotientStack M ⟨sR, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (SPost (quotientStack M ⟨sSEEN, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w := by
  have hNR0 : (source sNR).length ≤ w := by
    rw [hInput.dividendStack, hBits]
  have hW0 : (source sW).length ≤ w := by
    rw [hInput.widthStack, hInput.marksWidth]
  have hD0 : (source sD).length ≤ w := by
    rw [hInput.divisorStack, highBandBinaryBitsW_length]
  have hR0 : (source sR).length ≤ w := by
    rw [hInput.remainderEmpty]
    simp
  have hSeen0 : (source sSEEN).length ≤ w := by
    rw [hInput.seenEmpty]
    simp
  exact ⟨
    quotientPostDivisionStack_length_le M SPost source
      w d marks bits hInput hBits hPost ⟨sNR, by decide⟩ hNR0,
    quotientPostDivisionStack_length_le M SPost source
      w d marks bits hInput hBits hPost ⟨sW, by decide⟩ hW0,
    quotientPostDivisionStack_length_le M SPost source
      w d marks bits hInput hBits hPost ⟨sD, by decide⟩ hD0,
    quotientPostDivisionStack_length_le M SPost source
      w d marks bits hInput hBits hPost ⟨sR, by decide⟩ hR0,
    quotientPostDivisionStack_length_le M SPost source
      w d marks bits hInput hBits hPost ⟨sSEEN, by decide⟩ hSeen0⟩

/-- The concrete post-division wrapper stack view is exactly the
compiled source result on each reserved quotient stack. -/
@[simp] theorem quotientResultWrapperStacks_at_quotient
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M) (source : Stacks)
    (i : Fin nStacks) :
    quotientResultWrapperStacks M base source (quotientStack M i) =
      binaryQuotientProgram.exec source i.val := by
  simp [quotientResultWrapperStacks, HighBandBinaryQuotientTM2Step.quotientStackView] <;> rfl

/-- The five cleanup-stack estimates apply directly to the actual
post-division wrapper snapshot, with no additional stack-view hypothesis. -/
theorem quotientResultWrapperStacks_fiveCleanupStackLengths_le
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M)
    (source : Stacks)
    (w d : ℕ) (marks bits : List Bool)
    (hInput : HighBandBinaryQuotientInput w d marks bits source)
    (hBits : bits.length = w) :
    (quotientResultWrapperStacks M base source
      (quotientStack M ⟨sNR, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (quotientResultWrapperStacks M base source
      (quotientStack M ⟨sW, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (quotientResultWrapperStacks M base source
      (quotientStack M ⟨sD, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (quotientResultWrapperStacks M base source
      (quotientStack M ⟨sR, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (quotientResultWrapperStacks M base source
      (quotientStack M ⟨sSEEN, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w := by
  apply quotientFiveCleanupStackLengths_le
    M (quotientResultWrapperStacks M base source) source
    w d marks bits hInput hBits
  intro i
  exact quotientResultWrapperStacks_at_quotient M base source i

private theorem quotientStack_ne_streamOut
    (M : HighBandMinFacMachine) (i : Fin nStacks)
    (h : i ≠ quotientStreamOutIndex) :
    quotientStack M i ≠ quotientStreamOutStack M := by
  intro heq
  apply h
  apply quotientStack_injective M
  exact heq

private theorem quotientStack_ne_streamScratch
    (M : HighBandMinFacMachine) (i : Fin nStacks)
    (h : i ≠ quotientStreamScratchIndex) :
    quotientStack M i ≠ quotientStreamScratchStack M := by
  intro heq
  apply h
  apply quotientStack_injective M
  exact heq

/-- Streaming the output quotient changes only sOUT, sQ, and the
next-input buffer. Every other quotient stack is preserved verbatim. -/
theorem quotientPrepareNextInputLoopRunStacks_preserves_quotientStack
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bits : List Bool) (i : Fin nStacks)
    (hOut : i ≠ quotientStreamOutIndex)
    (hScratch : i ≠ quotientStreamScratchIndex) :
    quotientPrepareNextInputLoopRunStacks M S bits
      (quotientStack M i) = S (quotientStack M i) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hOutStack := quotientStack_ne_streamOut M i hOut
  have hScratchStack := quotientStack_ne_streamScratch M i hScratch
  have hNextStack : quotientStack M i ≠ nextInputBuffer M :=
    quotientStack_ne_nextInput M i
  induction bits generalizing S with
  | nil =>
      change Function.update S (quotientStreamOutStack M) []
        (quotientStack M i) = S (quotientStack M i)
      exact Function.update_of_ne hOutStack [] S
  | cons bit bits ih =>
      change quotientPrepareNextInputLoopRunStacks M
        (quotientPrepareNextInputLoopPushStacks M S bit bits) bits
        (quotientStack M i) = S (quotientStack M i)
      have htail :=
        ih (quotientPrepareNextInputLoopPushStacks M S bit bits)
      rw [htail]
      dsimp [quotientPrepareNextInputLoopPushStacks]
      exact (Function.update_of_ne hScratchStack _ _).trans
        ((Function.update_of_ne hNextStack _ _).trans
          (Function.update_of_ne hOutStack _ _))

/-- Cofactor restoration changes only sQ and the persistent cofactor
stack. Every other quotient stack is preserved verbatim. -/
theorem quotientRestoreCofactorRunStacks_preserves_quotientStack
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M)
    (bits : List Bool) (i : Fin nStacks)
    (hScratch : i ≠ quotientStreamScratchIndex) :
    quotientRestoreCofactorRunStacks M S bits
      (quotientStack M i) = S (quotientStack M i) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hScratchStack := quotientStack_ne_streamScratch M i hScratch
  have hCofactorStack :
      quotientStack M i ≠ quotientRestoreCofactorStack M :=
    quotientStack_ne_persistentCofactor M i
  induction bits generalizing S with
  | nil =>
      change Function.update S (quotientRestoreScratchStack M) []
        (quotientStack M i) = S (quotientStack M i)
      exact Function.update_of_ne
        hScratchStack [] S
  | cons bit bits ih =>
      change quotientRestoreCofactorRunStacks M
        (quotientRestoreCofactorPushStacks M S bit bits) bits
        (quotientStack M i) = S (quotientStack M i)
      have htail :=
        ih (quotientRestoreCofactorPushStacks M S bit bits)
      rw [htail]
      dsimp [quotientRestoreCofactorPushStacks]
      exact (Function.update_of_ne
          hCofactorStack _ _).trans
        (Function.update_of_ne
          hScratchStack _ _)

/-- The five cleanup stacks keep their division-return lengths throughout
both the quotient-output streaming loop and persistent-cofactor restoration.
Consequently the same quadratic width bound applies at cleanup entry. -/
theorem quotientFiveCleanupStackLengths_after_stream_restore_le
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M)
    (source : Stacks)
    (w d : ℕ) (marks dividend : List Bool)
    (hInput : HighBandBinaryQuotientInput w d marks dividend source)
    (hDividend : dividend.length = w)
    (quotientBits seedScratch : List Bool) :
    let SPost := quotientResultWrapperStacks M base source
    let Sstream := quotientPrepareNextInputLoopRunStacks M SPost quotientBits
    let Srestore := quotientRestoreCofactorRunStacks M Sstream
      (quotientBits.reverse ++ seedScratch)
    (Srestore (quotientStack M ⟨sNR, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (Srestore (quotientStack M ⟨sW, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (Srestore (quotientStack M ⟨sD, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (Srestore (quotientStack M ⟨sR, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (Srestore (quotientStack M ⟨sSEEN, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w := by
  dsimp
  let SPost := quotientResultWrapperStacks M base source
  let Sstream := quotientPrepareNextInputLoopRunStacks M SPost quotientBits
  let Srestore := quotientRestoreCofactorRunStacks M Sstream
    (quotientBits.reverse ++ seedScratch)
  have hBase :=
    quotientResultWrapperStacks_fiveCleanupStackLengths_le
      M base source w d marks dividend hInput hDividend
  have hNRStream :
      Sstream (quotientStack M ⟨sNR, by decide⟩) =
        SPost (quotientStack M ⟨sNR, by decide⟩) :=
    quotientPrepareNextInputLoopRunStacks_preserves_quotientStack
      M SPost quotientBits ⟨sNR, by decide⟩ (by decide) (by decide)
  have hWStream :
      Sstream (quotientStack M ⟨sW, by decide⟩) =
        SPost (quotientStack M ⟨sW, by decide⟩) :=
    quotientPrepareNextInputLoopRunStacks_preserves_quotientStack
      M SPost quotientBits ⟨sW, by decide⟩ (by decide) (by decide)
  have hDStream :
      Sstream (quotientStack M ⟨sD, by decide⟩) =
        SPost (quotientStack M ⟨sD, by decide⟩) :=
    quotientPrepareNextInputLoopRunStacks_preserves_quotientStack
      M SPost quotientBits ⟨sD, by decide⟩ (by decide) (by decide)
  have hRStream :
      Sstream (quotientStack M ⟨sR, by decide⟩) =
        SPost (quotientStack M ⟨sR, by decide⟩) :=
    quotientPrepareNextInputLoopRunStacks_preserves_quotientStack
      M SPost quotientBits ⟨sR, by decide⟩ (by decide) (by decide)
  have hSeenStream :
      Sstream (quotientStack M ⟨sSEEN, by decide⟩) =
        SPost (quotientStack M ⟨sSEEN, by decide⟩) :=
    quotientPrepareNextInputLoopRunStacks_preserves_quotientStack
      M SPost quotientBits ⟨sSEEN, by decide⟩ (by decide) (by decide)
  have hNRRestore :
      Srestore (quotientStack M ⟨sNR, by decide⟩) =
        Sstream (quotientStack M ⟨sNR, by decide⟩) :=
    quotientRestoreCofactorRunStacks_preserves_quotientStack
      M Sstream (quotientBits.reverse ++ seedScratch)
      ⟨sNR, by decide⟩ (by decide)
  have hWRestore :
      Srestore (quotientStack M ⟨sW, by decide⟩) =
        Sstream (quotientStack M ⟨sW, by decide⟩) :=
    quotientRestoreCofactorRunStacks_preserves_quotientStack
      M Sstream (quotientBits.reverse ++ seedScratch)
      ⟨sW, by decide⟩ (by decide)
  have hDRestore :
      Srestore (quotientStack M ⟨sD, by decide⟩) =
        Sstream (quotientStack M ⟨sD, by decide⟩) :=
    quotientRestoreCofactorRunStacks_preserves_quotientStack
      M Sstream (quotientBits.reverse ++ seedScratch)
      ⟨sD, by decide⟩ (by decide)
  have hRRestore :
      Srestore (quotientStack M ⟨sR, by decide⟩) =
        Sstream (quotientStack M ⟨sR, by decide⟩) :=
    quotientRestoreCofactorRunStacks_preserves_quotientStack
      M Sstream (quotientBits.reverse ++ seedScratch)
      ⟨sR, by decide⟩ (by decide)
  have hSeenRestore :
      Srestore (quotientStack M ⟨sSEEN, by decide⟩) =
        Sstream (quotientStack M ⟨sSEEN, by decide⟩) :=
    quotientRestoreCofactorRunStacks_preserves_quotientStack
      M Sstream (quotientBits.reverse ++ seedScratch)
      ⟨sSEEN, by decide⟩ (by decide)
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · calc
      (Srestore (quotientStack M ⟨sNR, by decide⟩)).length =
          (SPost (quotientStack M ⟨sNR, by decide⟩)).length := by
            rw [hNRRestore, hNRStream]
      _ ≤ quotientDivisionStackLengthBound w := hBase.1
  · calc
      (Srestore (quotientStack M ⟨sW, by decide⟩)).length =
          (SPost (quotientStack M ⟨sW, by decide⟩)).length := by
            rw [hWRestore, hWStream]
      _ ≤ quotientDivisionStackLengthBound w := hBase.2.1
  · calc
      (Srestore (quotientStack M ⟨sD, by decide⟩)).length =
          (SPost (quotientStack M ⟨sD, by decide⟩)).length := by
            rw [hDRestore, hDStream]
      _ ≤ quotientDivisionStackLengthBound w := hBase.2.2.1
  · calc
      (Srestore (quotientStack M ⟨sR, by decide⟩)).length =
          (SPost (quotientStack M ⟨sR, by decide⟩)).length := by
            rw [hRRestore, hRStream]
      _ ≤ quotientDivisionStackLengthBound w := hBase.2.2.2.1
  · calc
      (Srestore (quotientStack M ⟨sSEEN, by decide⟩)).length =
          (SPost (quotientStack M ⟨sSEEN, by decide⟩)).length := by
            rw [hSeenRestore, hSeenStream]
      _ ≤ quotientDivisionStackLengthBound w := hBase.2.2.2.2

private theorem quotientCleanupIndex_ne_out
    (i : Fin nStacks) (h : i ≠ ⟨sOUT, by decide⟩) :
    quotientStack M i ≠ quotientStack M ⟨sOUT, by decide⟩ := by
  intro heq
  exact h (quotientStack_injective M heq)

private theorem quotientCleanupIndex_ne_q
    (i : Fin nStacks) (h : i ≠ ⟨sQ, by decide⟩) :
    quotientStack M i ≠ quotientStack M ⟨sQ, by decide⟩ := by
  intro heq
  exact h (quotientStack_injective M heq)

/-- The even dispatcher changes sOUT, nextInputBuffer, and sQ only.
Every one of the five cleanup stacks is therefore unchanged. -/
theorem quotientEvenDispatch_preserves_cleanup_stack
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bits : List Bool) (i : Fin nStacks)
    (hOut : i ≠ ⟨sOUT, by decide⟩)
    (hQ : i ≠ ⟨sQ, by decide⟩) :
    quotientEvenNonterminalDispatchStacks M S bits
      (quotientStack M i) = S (quotientStack M i) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hOut' := quotientCleanupIndex_ne_out (M := M) i hOut
  have hQ' := quotientCleanupIndex_ne_q (M := M) i hQ
  have hNext := quotientStack_ne_nextInput M i
  unfold quotientEvenNonterminalDispatchStacks
  simp only [Function.update_of_ne hQ', Function.update_of_ne hNext]
  exact Function.update_of_ne hOut' _ _

/-- The odd dispatcher also changes only sOUT, nextInputBuffer, and sQ,
although it writes those stacks in two successive rounds. -/
theorem quotientOddDispatch_preserves_cleanup_stack
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool) (i : Fin nStacks)
    (hOut : i ≠ ⟨sOUT, by decide⟩)
    (hQ : i ≠ ⟨sQ, by decide⟩) :
    quotientOddAfterSecondScratchPush M S bit bits
      (quotientStack M i) = S (quotientStack M i) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hOut' := quotientCleanupIndex_ne_out (M := M) i hOut
  have hQ' := quotientCleanupIndex_ne_q (M := M) i hQ
  have hNext := quotientStack_ne_nextInput M i
  unfold quotientOddAfterSecondScratchPush
    quotientOddAfterSecondBufferPush
    quotientOddAfterSecondPop
    quotientOddAfterFirstScratchPush
    quotientOddAfterFirstBufferPush
    quotientOddAfterFirstPop
  refine (Function.update_of_ne hQ' _ _).trans ?_
  refine (Function.update_of_ne hNext _ _).trans ?_
  refine (Function.update_of_ne hOut' _ _).trans ?_
  refine (Function.update_of_ne hQ' _ _).trans ?_
  refine (Function.update_of_ne hNext _ _).trans ?_
  exact Function.update_of_ne hOut' _ _

/-- Transfer the five bounds from the post-division wrapper to the even
dispatcher snapshot. -/
theorem quotientEvenDispatch_fiveCleanupStackLengths_le
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M) (source : Stacks)
    (w d : ℕ) (marks dividend bits : List Bool)
    (hInput : HighBandBinaryQuotientInput w d marks dividend source)
    (hDividend : dividend.length = w) :
    (quotientEvenNonterminalDispatchStacks M
      (quotientResultWrapperStacks M base source) bits
      (quotientStack M ⟨sNR, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
    ∧ (quotientEvenNonterminalDispatchStacks M
      (quotientResultWrapperStacks M base source) bits
      (quotientStack M ⟨sW, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
    ∧ (quotientEvenNonterminalDispatchStacks M
      (quotientResultWrapperStacks M base source) bits
      (quotientStack M ⟨sD, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
    ∧ (quotientEvenNonterminalDispatchStacks M
      (quotientResultWrapperStacks M base source) bits
      (quotientStack M ⟨sR, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
    ∧ (quotientEvenNonterminalDispatchStacks M
      (quotientResultWrapperStacks M base source) bits
      (quotientStack M ⟨sSEEN, by decide⟩)).length ≤ quotientDivisionStackLengthBound w := by
  have hBase :=
    quotientResultWrapperStacks_fiveCleanupStackLengths_le
      M base source w d marks dividend hInput hDividend
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [quotientEvenDispatch_preserves_cleanup_stack M
      (quotientResultWrapperStacks M base source) bits
      ⟨sNR, by decide⟩ (by decide) (by decide)]
    exact hBase.1
  · rw [quotientEvenDispatch_preserves_cleanup_stack M
      (quotientResultWrapperStacks M base source) bits
      ⟨sW, by decide⟩ (by decide) (by decide)]
    exact hBase.2.1
  · rw [quotientEvenDispatch_preserves_cleanup_stack M
      (quotientResultWrapperStacks M base source) bits
      ⟨sD, by decide⟩ (by decide) (by decide)]
    exact hBase.2.2.1
  · rw [quotientEvenDispatch_preserves_cleanup_stack M
      (quotientResultWrapperStacks M base source) bits
      ⟨sR, by decide⟩ (by decide) (by decide)]
    exact hBase.2.2.2.1
  · rw [quotientEvenDispatch_preserves_cleanup_stack M
      (quotientResultWrapperStacks M base source) bits
      ⟨sSEEN, by decide⟩ (by decide) (by decide)]
    exact hBase.2.2.2.2

/-- Transfer the five bounds from the post-division wrapper to the odd
dispatcher snapshot. -/
theorem quotientOddDispatch_fiveCleanupStackLengths_le
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M) (source : Stacks)
    (w d : ℕ) (marks dividend : List Bool)
    (hInput : HighBandBinaryQuotientInput w d marks dividend source)
    (hDividend : dividend.length = w)
    (bit : Bool) (bits : List Bool) :
    (quotientOddAfterSecondScratchPush M
      (quotientResultWrapperStacks M base source) bit bits
      (quotientStack M ⟨sNR, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
    ∧ (quotientOddAfterSecondScratchPush M
      (quotientResultWrapperStacks M base source) bit bits
      (quotientStack M ⟨sW, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
    ∧ (quotientOddAfterSecondScratchPush M
      (quotientResultWrapperStacks M base source) bit bits
      (quotientStack M ⟨sD, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
    ∧ (quotientOddAfterSecondScratchPush M
      (quotientResultWrapperStacks M base source) bit bits
      (quotientStack M ⟨sR, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
    ∧ (quotientOddAfterSecondScratchPush M
      (quotientResultWrapperStacks M base source) bit bits
      (quotientStack M ⟨sSEEN, by decide⟩)).length ≤ quotientDivisionStackLengthBound w := by
  have hBase :=
    quotientResultWrapperStacks_fiveCleanupStackLengths_le
      M base source w d marks dividend hInput hDividend
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [quotientOddDispatch_preserves_cleanup_stack M
      (quotientResultWrapperStacks M base source) bit bits
      ⟨sNR, by decide⟩ (by decide) (by decide)]
    exact hBase.1
  · rw [quotientOddDispatch_preserves_cleanup_stack M
      (quotientResultWrapperStacks M base source) bit bits
      ⟨sW, by decide⟩ (by decide) (by decide)]
    exact hBase.2.1
  · rw [quotientOddDispatch_preserves_cleanup_stack M
      (quotientResultWrapperStacks M base source) bit bits
      ⟨sD, by decide⟩ (by decide) (by decide)]
    exact hBase.2.2.1
  · rw [quotientOddDispatch_preserves_cleanup_stack M
      (quotientResultWrapperStacks M base source) bit bits
      ⟨sR, by decide⟩ (by decide) (by decide)]
    exact hBase.2.2.2.1
  · rw [quotientOddDispatch_preserves_cleanup_stack M
      (quotientResultWrapperStacks M base source) bit bits
      ⟨sSEEN, by decide⟩ (by decide) (by decide)]
    exact hBase.2.2.2.2

/-- Generic version of the stream/restore estimate: any dispatcher
snapshot whose five cleanup stacks already satisfy B(w) retains those bounds
through quotient-output streaming and cofactor restoration. -/
theorem quotientFiveCleanupStackLengths_stream_restore_of_bounds
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (w : ℕ) (quotientBits seedScratch : List Bool)
    (hBase :
      (S (quotientStack M ⟨sNR, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
      ∧ (S (quotientStack M ⟨sW, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
      ∧ (S (quotientStack M ⟨sD, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
      ∧ (S (quotientStack M ⟨sR, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
      ∧ (S (quotientStack M ⟨sSEEN, by decide⟩)).length ≤ quotientDivisionStackLengthBound w) :
    let Sstream := quotientPrepareNextInputLoopRunStacks M S quotientBits
    let Srestore := quotientRestoreCofactorRunStacks M Sstream
      (quotientBits.reverse ++ seedScratch)
    (Srestore (quotientStack M ⟨sNR, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
    ∧ (Srestore (quotientStack M ⟨sW, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
    ∧ (Srestore (quotientStack M ⟨sD, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
    ∧ (Srestore (quotientStack M ⟨sR, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
    ∧ (Srestore (quotientStack M ⟨sSEEN, by decide⟩)).length ≤ quotientDivisionStackLengthBound w := by
  dsimp
  let Sstream := quotientPrepareNextInputLoopRunStacks M S quotientBits
  let Srestore := quotientRestoreCofactorRunStacks M Sstream
    (quotientBits.reverse ++ seedScratch)
  have hNRStream :
      Sstream (quotientStack M ⟨sNR, by decide⟩) =
        S (quotientStack M ⟨sNR, by decide⟩) :=
    quotientPrepareNextInputLoopRunStacks_preserves_quotientStack
      M S quotientBits ⟨sNR, by decide⟩ (by decide) (by decide)
  have hWStream :
      Sstream (quotientStack M ⟨sW, by decide⟩) =
        S (quotientStack M ⟨sW, by decide⟩) :=
    quotientPrepareNextInputLoopRunStacks_preserves_quotientStack
      M S quotientBits ⟨sW, by decide⟩ (by decide) (by decide)
  have hDStream :
      Sstream (quotientStack M ⟨sD, by decide⟩) =
        S (quotientStack M ⟨sD, by decide⟩) :=
    quotientPrepareNextInputLoopRunStacks_preserves_quotientStack
      M S quotientBits ⟨sD, by decide⟩ (by decide) (by decide)
  have hRStream :
      Sstream (quotientStack M ⟨sR, by decide⟩) =
        S (quotientStack M ⟨sR, by decide⟩) :=
    quotientPrepareNextInputLoopRunStacks_preserves_quotientStack
      M S quotientBits ⟨sR, by decide⟩ (by decide) (by decide)
  have hSeenStream :
      Sstream (quotientStack M ⟨sSEEN, by decide⟩) =
        S (quotientStack M ⟨sSEEN, by decide⟩) :=
    quotientPrepareNextInputLoopRunStacks_preserves_quotientStack
      M S quotientBits ⟨sSEEN, by decide⟩ (by decide) (by decide)
  have hNRRestore :
      Srestore (quotientStack M ⟨sNR, by decide⟩) =
        Sstream (quotientStack M ⟨sNR, by decide⟩) :=
    quotientRestoreCofactorRunStacks_preserves_quotientStack
      M Sstream (quotientBits.reverse ++ seedScratch)
      ⟨sNR, by decide⟩ (by decide)
  have hWRestore :
      Srestore (quotientStack M ⟨sW, by decide⟩) =
        Sstream (quotientStack M ⟨sW, by decide⟩) :=
    quotientRestoreCofactorRunStacks_preserves_quotientStack
      M Sstream (quotientBits.reverse ++ seedScratch)
      ⟨sW, by decide⟩ (by decide)
  have hDRestore :
      Srestore (quotientStack M ⟨sD, by decide⟩) =
        Sstream (quotientStack M ⟨sD, by decide⟩) :=
    quotientRestoreCofactorRunStacks_preserves_quotientStack
      M Sstream (quotientBits.reverse ++ seedScratch)
      ⟨sD, by decide⟩ (by decide)
  have hRRestore :
      Srestore (quotientStack M ⟨sR, by decide⟩) =
        Sstream (quotientStack M ⟨sR, by decide⟩) :=
    quotientRestoreCofactorRunStacks_preserves_quotientStack
      M Sstream (quotientBits.reverse ++ seedScratch)
      ⟨sR, by decide⟩ (by decide)
  have hSeenRestore :
      Srestore (quotientStack M ⟨sSEEN, by decide⟩) =
        Sstream (quotientStack M ⟨sSEEN, by decide⟩) :=
    quotientRestoreCofactorRunStacks_preserves_quotientStack
      M Sstream (quotientBits.reverse ++ seedScratch)
      ⟨sSEEN, by decide⟩ (by decide)
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · calc
      (Srestore (quotientStack M ⟨sNR, by decide⟩)).length =
          (S (quotientStack M ⟨sNR, by decide⟩)).length := by
            rw [hNRRestore, hNRStream]
      _ ≤ quotientDivisionStackLengthBound w := hBase.1
  · calc
      (Srestore (quotientStack M ⟨sW, by decide⟩)).length =
          (S (quotientStack M ⟨sW, by decide⟩)).length := by
            rw [hWRestore, hWStream]
      _ ≤ quotientDivisionStackLengthBound w := hBase.2.1
  · calc
      (Srestore (quotientStack M ⟨sD, by decide⟩)).length =
          (S (quotientStack M ⟨sD, by decide⟩)).length := by
            rw [hDRestore, hDStream]
      _ ≤ quotientDivisionStackLengthBound w := hBase.2.2.1
  · calc
      (Srestore (quotientStack M ⟨sR, by decide⟩)).length =
          (S (quotientStack M ⟨sR, by decide⟩)).length := by
            rw [hRRestore, hRStream]
      _ ≤ quotientDivisionStackLengthBound w := hBase.2.2.2.1
  · calc
      (Srestore (quotientStack M ⟨sSEEN, by decide⟩)).length =
          (S (quotientStack M ⟨sSEEN, by decide⟩)).length := by
            rw [hSeenRestore, hSeenStream]
      _ ≤ quotientDivisionStackLengthBound w := hBase.2.2.2.2

/-- The exact nonterminal stream/restore/cleanup timer is at most
2*w + 5*B(w) + 9 once the emitted quotient has at most w bits, its dispatch
seed has at most two bits, and the five retained work stacks satisfy B(w). -/
theorem quotientNonterminalRestartSuffix_steps_le
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (state : Option Bool)
    (w : ℕ) (bits seedScratch : List Bool)
    (hOut : S (quotientStreamOutStack M) = bits)
    (hScratch : S (quotientStreamScratchStack M) = seedScratch)
    (hBits : bits.length ≤ w)
    (hSeed : seedScratch.length ≤ 2)
    (hCleanup :
      let Sstream := quotientPrepareNextInputLoopRunStacks M S bits
      let Srestore := quotientRestoreCofactorRunStacks M Sstream
        (bits.reverse ++ seedScratch)
      (Srestore (quotientStack M ⟨sNR, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
      ∧ (Srestore (quotientStack M ⟨sW, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
      ∧ (Srestore (quotientStack M ⟨sD, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
      ∧ (Srestore (quotientStack M ⟨sR, by decide⟩)).length ≤ quotientDivisionStackLengthBound w
      ∧ (Srestore (quotientStack M ⟨sSEEN, by decide⟩)).length ≤ quotientDivisionStackLengthBound w) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M state
        stk := S }
      (some
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M S bits seedScratch }),
      hRun.steps ≤
        2 * w + 5 * quotientDivisionStackLengthBound w + 9 := by
  obtain ⟨hRun, hSteps⟩ :=
    quotientNonterminalRestartSuffix_evalsTo
      M S state bits seedScratch hOut hScratch
  refine ⟨hRun, ?_⟩
  dsimp at hCleanup
  rw [hSteps]
  simp only [List.length_append, List.length_reverse]
  omega

/-- At an even dispatch snapshot, the exact nonterminal suffix has the
same quadratic cleanup bound, with a one-bit seed. -/
theorem quotientEvenDispatch_suffix_steps_le
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M) (source : Stacks)
    (w d : ℕ) (marks dividend bits : List Bool)
    (hInput : HighBandBinaryQuotientInput w d marks dividend source)
    (hDividend : dividend.length = w)
    (hBits : bits.length ≤ w) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some false)
        stk := quotientEvenNonterminalDispatchStacks
          M (quotientResultWrapperStacks M base source) bits }
      (some
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M
            (quotientEvenNonterminalDispatchStacks
              M (quotientResultWrapperStacks M base source) bits) bits [false] }),
      hRun.steps ≤
        2 * w + 5 * quotientDivisionStackLengthBound w + 9 := by
  have hOut :=
    quotientEvenNonterminalDispatchStacks_out M
      (quotientResultWrapperStacks M base source) bits
  have hScratch :=
    quotientEvenNonterminalDispatchStacks_scratch M
      (quotientResultWrapperStacks M base source) bits
  have hBase :=
    quotientEvenDispatch_fiveCleanupStackLengths_le
      M base source w d marks dividend bits hInput hDividend
  have hCleanup :=
    quotientFiveCleanupStackLengths_stream_restore_of_bounds
      M (quotientEvenNonterminalDispatchStacks
        M (quotientResultWrapperStacks M base source) bits)
      w bits [false] hBase
  have hSeed : ([false] : List Bool).length ≤ 2 := by decide
  exact quotientNonterminalRestartSuffix_steps_le
    M (quotientEvenNonterminalDispatchStacks
        M (quotientResultWrapperStacks M base source) bits)
    (some false) w bits [false] hOut hScratch hBits hSeed hCleanup

/-- At an odd dispatch snapshot, the exact nonterminal suffix has the same
quadratic cleanup bound, with a two-bit seed. -/
theorem quotientOddDispatch_suffix_steps_le
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M) (source : Stacks)
    (w d : ℕ) (marks dividend : List Bool)
    (hInput : HighBandBinaryQuotientInput w d marks dividend source)
    (hDividend : dividend.length = w)
    (hQ : quotientResultWrapperStacks M base source
      (quotientStack M ⟨sQ, by decide⟩) = [])
    (bit : Bool) (bits : List Bool)
    (hBits : bits.length ≤ w) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some bit)
        stk := quotientOddAfterSecondScratchPush
          M (quotientResultWrapperStacks M base source) bit bits }
      (some
        { l := some (Sum.inr (.inl (true, true)))
          var := quotientEmbedState M none
          stk := quotientNonterminalRestartResultStacks M
            (quotientOddAfterSecondScratchPush
              M (quotientResultWrapperStacks M base source) bit bits)
            bits [bit, true] }),
      hRun.steps ≤
        2 * w + 5 * quotientDivisionStackLengthBound w + 9 := by
  have hOut :=
    quotientOddAfterSecondScratchPush_output M
      (quotientResultWrapperStacks M base source) bit bits
  have hScratch :=
    quotientOddAfterSecondScratchPush_scratch M
      (quotientResultWrapperStacks M base source) bit bits hQ
  have hBase :=
    quotientOddDispatch_fiveCleanupStackLengths_le
      M base source w d marks dividend hInput hDividend bit bits
  have hCleanup :=
    quotientFiveCleanupStackLengths_stream_restore_of_bounds
      M (quotientOddAfterSecondScratchPush
        M (quotientResultWrapperStacks M base source) bit bits)
      w bits [bit, true] hBase
  have hSeed : ([bit, true] : List Bool).length ≤ 2 := by simp
  exact quotientNonterminalRestartSuffix_steps_le
    M (quotientOddAfterSecondScratchPush
        M (quotientResultWrapperStacks M base source) bit bits)
    (some bit) w bits [bit, true] hOut hScratch hBits hSeed hCleanup

/-- The trimming pass only removes leading zeroes from its input
stream; it never increases the number of bits. -/
private theorem highBandStripAux_length_le :
    ∀ (seen : Bool) (bits acc : List Bool),
      (highBandStripAux seen bits acc).length ≤ bits.length + acc.length := by
  intro seen bits acc
  induction bits generalizing seen acc with
  | nil =>
      simp [highBandStripAux]
  | cons bit bits ih =>
      cases bit with
      | false =>
          cases seen with
          | false =>
              change (highBandStripAux false bits acc).length ≤
                bits.length + 1 + acc.length
              have h := ih false acc
              omega
          | true =>
              change (highBandStripAux true bits (false :: acc)).length ≤
                bits.length + 1 + acc.length
              have h := ih true (false :: acc)
              simp only [List.length_cons] at h
              omega
      | true =>
          change (highBandStripAux true bits (true :: acc)).length ≤
            bits.length + 1 + acc.length
          have h := ih true (true :: acc)
          simp only [List.length_cons] at h
          omega

/-- The canonical output encoding has no more bits than the
MSB-first dividend supplied to the long-division stream. -/
theorem binaryQuotientProgram_output_length_le
    (w d : ℕ) (marks bits : List Bool) (S : Stacks)
    (hInput : HighBandBinaryQuotientInput w d marks bits S) :
    ((binaryQuotientProgram.exec S) sOUT).length ≤ bits.length := by
  have hComp :=
    highBandBinaryQuotient_binaryQuotientProgram_exec
      w d marks bits S hInput
  have hStreamLength :
      (highBandBinaryDivStream d 0 bits).1.length = bits.length := by
    simpa using
      (highBandBinaryDivStream_zero_spec d hInput.divisorPos bits).2.2
  calc
    ((binaryQuotientProgram.exec S) sOUT).length =
        (highBandStripAux false (highBandBinaryDivStream d 0 bits).1 []).length := by
          rw [hComp.1]
    _ ≤ (highBandBinaryDivStream d 0 bits).1.length + [].length :=
      highBandStripAux_length_le false
        (highBandBinaryDivStream d 0 bits).1 []
    _ = bits.length := by simp [hStreamLength]

/-- The quotient-one branch clears five bounded work stacks, one
two-symbol quotient scratch stack, and drains a one-symbol temporary buffer.
Including its single dispatcher transition, its cost is at most 5*B(w)+10. -/
theorem quotientTerminalBranch_steps_le
    (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (state : QuotientLiftGlobalState M)
    (nrBits wBits dBits rBits seenBits : List Bool)
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = [true])
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = [])
    (hNR : S (quotientStack M ⟨sNR, by decide⟩) = nrBits)
    (hW : S (quotientStack M ⟨sW, by decide⟩) = wBits)
    (hD : S (quotientStack M ⟨sD, by decide⟩) = dBits)
    (hR : S (quotientStack M ⟨sR, by decide⟩) = rBits)
    (hSeen : S (quotientStack M ⟨sSEEN, by decide⟩) = seenBits)
    (w : ℕ)
    (hNRlen : nrBits.length ≤ quotientDivisionStackLengthBound w)
    (hWlen : wBits.length ≤ quotientDivisionStackLengthBound w)
    (hDlen : dBits.length ≤ quotientDivisionStackLengthBound w)
    (hRlen : rBits.length ≤ quotientDivisionStackLengthBound w)
    (hSeenlen : seenBits.length ≤ quotientDivisionStackLengthBound w) :
    ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      { l := some (Sum.inr quotientPrepareNextInputLabel)
        var := state
        stk := S }
      (some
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
              (nextInputBuffer M) [] }),
      hRun.steps ≤ 5 * quotientDivisionStackLengthBound w + 10 := by
  obtain ⟨hRun, hSteps⟩ :=
    quotientTerminalBranch_evalsTo M S state nrBits wBits dBits rBits seenBits
      hOut hNext hQ hNR hW hD hR hSeen
  refine ⟨hRun, ?_⟩
  rw [hSteps]
  omega

private theorem quotientStreamOut_ne_copyScratch
    (M : HighBandMinFacMachine) :
    quotientStreamOutStack M ≠ persistentCopyScratch M := by
  exact quotientStack_ne_persistentCopyScratch M ⟨sOUT, by decide⟩

private theorem quotientStreamScratch_ne_copyScratch
    (M : HighBandMinFacMachine) :
    quotientStreamScratchStack M ≠ persistentCopyScratch M := by
  exact quotientStack_ne_persistentCopyScratch M ⟨sQ, by decide⟩

private theorem quotientNextInput_ne_copyScratch
    (M : HighBandMinFacMachine) :
    nextInputBuffer M ≠ persistentCopyScratch M := by
  simp [nextInputBuffer, persistentCopyScratch]

private theorem quotientRestoreScratch_ne_copyScratch
    (M : HighBandMinFacMachine) :
    quotientRestoreScratchStack M ≠ persistentCopyScratch M := by
  exact quotientStreamScratch_ne_copyScratch M

private theorem quotientRestoreCofactor_ne_copyScratch
    (M : HighBandMinFacMachine) :
    quotientRestoreCofactorStack M ≠ persistentCopyScratch M := by
  simp [quotientRestoreCofactorStack, persistentCofactor,
    persistentCopyScratch]

/-- Output-bit streaming does not touch the persistent copy scratch. -/
theorem quotientPrepareNextInputLoopRunStacks_preserves_copyScratch
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M) (bits : List Bool) :
    quotientPrepareNextInputLoopRunStacks M S bits
      (persistentCopyScratch M) = S (persistentCopyScratch M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      change Function.update S (quotientStreamOutStack M) []
        (persistentCopyScratch M) = S (persistentCopyScratch M)
      exact Function.update_of_ne
        (Ne.symm (quotientStreamOut_ne_copyScratch M)) [] S
  | cons bit bits ih =>
      change quotientPrepareNextInputLoopRunStacks M
        (quotientPrepareNextInputLoopPushStacks M S bit bits) bits
        (persistentCopyScratch M) = S (persistentCopyScratch M)
      rw [ih]
      dsimp [quotientPrepareNextInputLoopPushStacks]
      exact (Function.update_of_ne
          (Ne.symm (quotientStreamScratch_ne_copyScratch M)) _ _).trans
        ((Function.update_of_ne
          (Ne.symm (quotientNextInput_ne_copyScratch M)) _ _).trans
          (Function.update_of_ne
            (Ne.symm (quotientStreamOut_ne_copyScratch M)) _ _))

/-- Cofactor restoration does not touch the persistent copy scratch. -/
theorem quotientRestoreCofactorRunStacks_preserves_copyScratch
    (M : HighBandMinFacMachine)
    (S : QuotientRestoreCofactorStacks M) (bits : List Bool) :
    quotientRestoreCofactorRunStacks M S bits
      (persistentCopyScratch M) = S (persistentCopyScratch M) := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  induction bits generalizing S with
  | nil =>
      change Function.update S (quotientRestoreScratchStack M) []
        (persistentCopyScratch M) = S (persistentCopyScratch M)
      exact Function.update_of_ne
        (Ne.symm (quotientRestoreScratch_ne_copyScratch M)) [] S
  | cons bit bits ih =>
      change quotientRestoreCofactorRunStacks M
        (quotientRestoreCofactorPushStacks M S bit bits) bits
        (persistentCopyScratch M) = S (persistentCopyScratch M)
      rw [ih]
      dsimp [quotientRestoreCofactorPushStacks]
      exact (Function.update_of_ne
          (Ne.symm (quotientRestoreCofactor_ne_copyScratch M)) _ _).trans
        (Function.update_of_ne
          (Ne.symm (quotientRestoreScratch_ne_copyScratch M)) _ _)

/-- The normal five-stack cleanup preserves the persistent copy scratch. -/
theorem quotientFiveStackCleanupSnapshot_preserves_copyScratch
    (M : HighBandMinFacMachine) (S : QuotientCleanupStacks M) :
    quotientFiveStackCleanupSnapshot M S (persistentCopyScratch M) =
      S (persistentCopyScratch M) := by
  classical
  unfold quotientFiveStackCleanupSnapshot
  have hNR := quotientStack_ne_persistentCopyScratch M ⟨sNR, by decide⟩
  have hW := quotientStack_ne_persistentCopyScratch M ⟨sW, by decide⟩
  have hD := quotientStack_ne_persistentCopyScratch M ⟨sD, by decide⟩
  have hR := quotientStack_ne_persistentCopyScratch M ⟨sR, by decide⟩
  have hSeen := quotientStack_ne_persistentCopyScratch M ⟨sSEEN, by decide⟩
  exact (Function.update_of_ne (Ne.symm hSeen) _ _).trans
    ((Function.update_of_ne (Ne.symm hR) _ _).trans
      ((Function.update_of_ne (Ne.symm hD) _ _).trans
        ((Function.update_of_ne (Ne.symm hW) _ _).trans
          (Function.update_of_ne (Ne.symm hNR) _ _))))

/-- The whole stream/restore/restart-cleanup suffix preserves the copy
scratch stack exactly. -/
theorem quotientNonterminalRestartResultStacks_preserves_copyScratch
    (M : HighBandMinFacMachine)
    (S : QuotientControllerStreamStacks M)
    (bits seedScratch : List Bool) :
    quotientNonterminalRestartResultStacks M S bits seedScratch
      (persistentCopyScratch M) = S (persistentCopyScratch M) := by
  unfold quotientNonterminalRestartResultStacks
  have hCleanup :=
    quotientFiveStackCleanupSnapshot_preserves_copyScratch M
      (quotientRestoreCofactorRunStacks M
        (quotientPrepareNextInputLoopRunStacks M S bits)
        (bits.reverse ++ seedScratch))
  have hRestore :=
    quotientRestoreCofactorRunStacks_preserves_copyScratch M
      (quotientPrepareNextInputLoopRunStacks M S bits)
      (bits.reverse ++ seedScratch)
  have hStream :=
    quotientPrepareNextInputLoopRunStacks_preserves_copyScratch M S bits
  exact hCleanup.trans (hRestore.trans hStream)

/-- The even dispatch touches only quotient output/scratch and the
next-input buffer, never the persistent copy scratch. -/
theorem quotientEvenNonterminalDispatchStacks_preserves_copyScratch
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool) :
    quotientEvenNonterminalDispatchStacks M S bits
      (persistentCopyScratch M) = S (persistentCopyScratch M) := by
  classical
  unfold quotientEvenNonterminalDispatchStacks
  have h1 := Ne.symm (quotientStack_ne_persistentCopyScratch M ⟨sQ, by decide⟩)
  have h2 := Ne.symm (quotientNextInput_ne_copyScratch M)
  have h3 := Ne.symm (quotientStack_ne_persistentCopyScratch M ⟨sOUT, by decide⟩)
  first
    | (simp only [Function.update_of_ne h1, Function.update_of_ne h2,
        Function.update_of_ne h3]; done)
    | (simp only [Function.update_of_ne h1, Function.update_of_ne h2]
       exact Function.update_of_ne h3 _ _)
    | (simp only [Function.update_of_ne h1, Function.update_of_ne h2]
       exact dif_neg h3)
    | (erw [Function.update_of_ne h3, Function.update_of_ne h2,
        Function.update_of_ne h1])
    | (simp [Function.update_of_ne, h1, h2, h3])
    | (simp [Function.update, dif_neg h1, dif_neg h2, dif_neg h3])

/-- The odd dispatcher touches only quotient output/scratch and the
next-input buffer, never the persistent copy scratch. -/
theorem quotientOddAfterSecondScratchPush_preserves_copyScratch
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bit : Bool) (bits : List Bool) :
    quotientOddAfterSecondScratchPush M S bit bits
      (persistentCopyScratch M) = S (persistentCopyScratch M) := by
  classical
  unfold quotientOddAfterSecondScratchPush
    quotientOddAfterSecondBufferPush
    quotientOddAfterSecondPop
    quotientOddAfterFirstScratchPush
    quotientOddAfterFirstBufferPush
    quotientOddAfterFirstPop
  simp only [Function.update_of_ne
    (Ne.symm (quotientStack_ne_persistentCopyScratch M ⟨sQ, by decide⟩)),
    Function.update_of_ne
    (Ne.symm (quotientNextInput_ne_copyScratch M)),
    Function.update_of_ne
    (Ne.symm (quotientStack_ne_persistentCopyScratch M ⟨sOUT, by decide⟩))]
  rfl

end HighBandBinaryQuotientTM2CleanupLengthBound
end ThreeTen
end DirichletDivisor
