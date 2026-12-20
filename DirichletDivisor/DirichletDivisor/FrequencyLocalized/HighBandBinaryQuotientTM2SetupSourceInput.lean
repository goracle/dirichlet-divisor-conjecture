module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2PostDivisionArithmetic
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerFactorSaveRun
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerAlignTrace
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerRestoreWidthTrace
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerTransferDivisorTrace

@[expose] public section

/-!
# The live quotient setup snapshot satisfies the source arithmetic contract

The preceding modules separately prove factor-save, divisor alignment,
width restoration, and factor-buffer transfer.  This module composes their
recursive stack snapshots.  Starting at the minFac-return port with the
prepared dividend and a buffered factor, the final quotient-stack view
satisfies the complete source input contract for binary restoring division.

The hypotheses describe the boundary supplied by the minFac call and the
previous dividend-preparation phase.  They are kept explicit here so this
module does not silently claim the as-yet-unproved minFac-call preservation
and factor/cofactor induction.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2SetupSourceInput

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientExec
open HighBandBinaryQuotientComposition
open HighBandBinaryQuotientTM2PostDivisionArithmetic
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout

/-- Two distinct source-stack indices embed as distinct controller stacks. -/
theorem quotientSourceStack_ne
    (M : HighBandMinFacMachine) (i j : Fin nStacks) (h : i ≠ j) :
    quotientStack M i ≠ quotientStack M j := by
  intro heq
  exact h (quotientStack_injective M heq)

/-- The source quotient-stack view of a live controller stack family.
All source indices lie below the reserved sixteen-stack bound; the modulus
makes this a total function on the source program's natural-number indices. -/
def quotientControllerSourceStackView
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) : Stacks :=
  fun i => S
    (quotientStack M
      ⟨i % nStacks, Nat.mod_lt i (by decide)⟩)

@[simp] theorem quotientControllerSourceStackView_apply
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (i : Fin nStacks) :
    quotientControllerSourceStackView M S i.val =
      S (quotientStack M i) := by
  show S (quotientStack M ⟨i.val % nStacks, Nat.mod_lt i.val (by decide)⟩) =
    S (quotientStack M i)
  rw [show (⟨i.val % nStacks, Nat.mod_lt i.val (by decide)⟩ : Fin nStacks) = i from
    Fin.ext (Nat.mod_eq_of_lt i.isLt)]

/-- Boundary contract at the minFac-return port, after dividend preparation
and before factor-save. The dividend and width markers are already present;
the minFac output is buffered separately on its designated output stack;
all quotient work stacks and the next-input buffer are empty. -/
structure HighBandBinaryQuotientSetupStart
    (M : HighBandMinFacMachine)
    (cofactorBits factorBits : List Bool)
    (S : QuotientControllerGadgetStacks M) : Prop where
  factorFits : factorBits.length ≤ cofactorBits.length
  factorPositive : 0 < highBandBinaryValueLSB factorBits
  nextInputEmpty : S (nextInputBuffer M) = []
  factorOutput :
    S (quotientFactorOutputStack M) =
      quotientFactorOutputWord M factorBits
  dividend :
    S (quotientStack M quotientDividendNRIndex) =
      false :: cofactorBits.reverse
  width :
    S (quotientStack M quotientDividendWidthIndex) =
      List.replicate (cofactorBits.length + 1) true
  divisorEmpty :
    S (quotientStack M quotientAlignDivisorIndex) = []
  factorBufferEmpty :
    S (quotientStack M quotientFactorQIndex) = []
  factorCountEmpty :
    S (quotientStack M quotientFactorCountIndex) = []
  stashEmpty :
    S (quotientStack M quotientAlignStashIndex) = []
  remainderEmpty : S (quotientStack M ⟨sR, by decide⟩) = []
  temporaryEmpty : S (quotientStack M ⟨sTMP, by decide⟩) = []
  dividendCopyEmpty : S (quotientStack M ⟨sNT, by decide⟩) = []
  previousBitEmpty : S (quotientStack M ⟨sPREV, by decide⟩) = []
  borrowEmpty : S (quotientStack M ⟨sBOR, by decide⟩) = []
  differenceEmpty : S (quotientStack M ⟨sDT, by decide⟩) = []
  shiftedEmpty : S (quotientStack M ⟨sS, by decide⟩) = []
  candidateEmpty : S (quotientStack M ⟨sX, by decide⟩) = []
  quotientMSBEmpty : S (quotientStack M ⟨sQMSB, by decide⟩) = []
  outputEmpty : S (quotientStack M ⟨sOUT, by decide⟩) = []
  seenEmpty : S (quotientStack M ⟨sSEEN, by decide⟩) = []

/-- The recursive factor-save loop preserves a stack outside the four
resources it explicitly updates. -/
theorem quotientSaveFactorPushStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (k : HighBandMinFacQuotientStackIndex M)
    (hOutput : k ≠ quotientFactorOutputStack M)
    (hAccumulator : k ≠ factorAccumulator M)
    (hQ : k ≠ quotientStack M quotientFactorQIndex)
    (hCount : k ≠ quotientStack M quotientFactorCountIndex) :
    quotientSaveFactorPushStacks M S bit bits k = S k := by
  classical
  simp [quotientSaveFactorPushStacks, Function.update_apply,
    hOutput, hAccumulator, hQ, hCount]

theorem quotientSaveFactorDoneStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (k : HighBandMinFacQuotientStackIndex M)
    (hOutput : k ≠ quotientFactorOutputStack M)
    (hAccumulator : k ≠ factorAccumulator M) :
    quotientSaveFactorDoneStacks M S k = S k := by
  classical
  simp [quotientSaveFactorDoneStacks, Function.update_apply,
    hOutput, hAccumulator]

theorem quotientSaveFactorRunStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool)
    (k : HighBandMinFacQuotientStackIndex M)
    (hOutput : k ≠ quotientFactorOutputStack M)
    (hAccumulator : k ≠ factorAccumulator M)
    (hQ : k ≠ quotientStack M quotientFactorQIndex)
    (hCount : k ≠ quotientStack M quotientFactorCountIndex) :
    quotientSaveFactorRunStacks M S bits k = S k := by
  induction bits generalizing S with
  | nil =>
      simpa [quotientSaveFactorRunStacks] using
        quotientSaveFactorDoneStacks_preserves M S k hOutput hAccumulator
  | cons bit bits ih =>
      change quotientSaveFactorRunStacks M
        (quotientSaveFactorPushStacks M S bit bits) bits k = S k
      calc
        _ = quotientSaveFactorPushStacks M S bit bits k :=
          ih (quotientSaveFactorPushStacks M S bit bits)
        _ = S k :=
          quotientSaveFactorPushStacks_preserves
            M S bit bits k hOutput hAccumulator hQ hCount

/-- The three alignment snapshots preserve every stack outside their
width/count/divisor/stash working area. -/
theorem quotientAlignMatchedStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (widthTail countTail : List Bool)
    (k : HighBandMinFacQuotientStackIndex M)
    (hWidth : k ≠ quotientAlignWidthStack M)
    (hCount : k ≠ quotientAlignCountStack M)
    (hStash : k ≠ quotientAlignStashStack M) :
    quotientAlignMatchedStacks M S widthTail countTail k = S k := by
  classical
  simp [quotientAlignMatchedStacks, Function.update, hWidth, hCount, hStash]

theorem quotientAlignPadStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (widthTail : List Bool)
    (k : HighBandMinFacQuotientStackIndex M)
    (hWidth : k ≠ quotientAlignWidthStack M)
    (hCount : k ≠ quotientAlignCountStack M)
    (hDivisor : k ≠ quotientAlignDivisorStack M)
    (hStash : k ≠ quotientAlignStashStack M) :
    quotientAlignPadStacks M S widthTail k = S k := by
  classical
  simp [quotientAlignPadStacks, Function.update, hWidth, hCount, hDivisor, hStash]

theorem quotientAlignFinishStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (k : HighBandMinFacQuotientStackIndex M)
    (hWidth : k ≠ quotientAlignWidthStack M)
    (hCount : k ≠ quotientAlignCountStack M) :
    quotientAlignFinishStacks M S k = S k := by
  classical
  simp [quotientAlignFinishStacks, Function.update_apply,
    hWidth, hCount]

theorem quotientAlignRunStacksAux_preserves
    (M : HighBandMinFacMachine) (w e : ℕ)
    (S : QuotientControllerGadgetStacks M)
    (k : HighBandMinFacQuotientStackIndex M)
    (hWidth : k ≠ quotientAlignWidthStack M)
    (hCount : k ≠ quotientAlignCountStack M)
    (hDivisor : k ≠ quotientAlignDivisorStack M)
    (hStash : k ≠ quotientAlignStashStack M) :
    quotientAlignRunStacksAux M w e S k = S k := by
  induction w generalizing e S with
  | zero =>
      simpa [quotientAlignRunStacksAux] using
        quotientAlignFinishStacks_preserves M S k hWidth hCount
  | succ w ih =>
      cases e with
      | zero =>
          change quotientAlignRunStacksAux M w 0
            (quotientAlignPadStacks M S (List.replicate w true)) k = S k
          calc
            _ = quotientAlignPadStacks M S (List.replicate w true) k :=
              ih 0 _
            _ = S k :=
              quotientAlignPadStacks_preserves
                M S (List.replicate w true) k
                hWidth hCount hDivisor hStash
      | succ e =>
          change quotientAlignRunStacksAux M w e
            (quotientAlignMatchedStacks M S
              (List.replicate w true) (List.replicate e true)) k = S k
          calc
            _ = quotientAlignMatchedStacks M S
                (List.replicate w true) (List.replicate e true) k :=
              ih e _
            _ = S k :=
              quotientAlignMatchedStacks_preserves
                M S (List.replicate w true) (List.replicate e true) k
                hWidth hCount hStash

theorem quotientAlignRunStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (w e : ℕ)
    (k : HighBandMinFacQuotientStackIndex M)
    (hWidth : k ≠ quotientAlignWidthStack M)
    (hCount : k ≠ quotientAlignCountStack M)
    (hDivisor : k ≠ quotientAlignDivisorStack M)
    (hStash : k ≠ quotientAlignStashStack M) :
    quotientAlignRunStacks M S w e k = S k := by
  exact quotientAlignRunStacksAux_preserves
    M w e S k hWidth hCount hDivisor hStash

/-- Width restoration changes only the stash and width-marker stacks. -/
theorem quotientRestoreWidthPushStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (stashTail : List Bool)
    (k : HighBandMinFacQuotientStackIndex M)
    (hStash : k ≠ quotientAlignStashStack M)
    (hWidth : k ≠ quotientAlignWidthStack M) :
    quotientRestoreWidthPushStacks M S stashTail k = S k := by
  classical
  simp [quotientRestoreWidthPushStacks, Function.update, hStash, hWidth]

theorem quotientRestoreWidthRunStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (w : ℕ)
    (k : HighBandMinFacQuotientStackIndex M)
    (hStash : k ≠ quotientAlignStashStack M)
    (hWidth : k ≠ quotientAlignWidthStack M) :
    quotientRestoreWidthRunStacks M w S k = S k := by
  induction w generalizing S with
  | zero =>
      rfl
  | succ w ih =>
      change quotientRestoreWidthRunStacks M w
        (quotientRestoreWidthPushStacks M S (List.replicate w true)) k = S k
      calc
        _ = quotientRestoreWidthPushStacks M S (List.replicate w true) k :=
          ih _
        _ = S k :=
          quotientRestoreWidthPushStacks_preserves
            M S (List.replicate w true) k hStash hWidth

/-- Factor-buffer transfer changes only sQ and sD. -/
theorem quotientTransferDivisorPushStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (bit : Bool) (bits : List Bool)
    (k : HighBandMinFacQuotientStackIndex M)
    (hQ : k ≠ quotientTransferQStack M)
    (hD : k ≠ quotientTransferDStack M) :
    quotientTransferDivisorPushStacks M S bit bits k = S k := by
  classical
  simp [quotientTransferDivisorPushStacks, Function.update, hQ, hD]

theorem quotientTransferDivisorDoneStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (k : HighBandMinFacQuotientStackIndex M)
    (hQ : k ≠ quotientTransferQStack M) :
    quotientTransferDivisorDoneStacks M S k = S k := by
  classical
  simp [quotientTransferDivisorDoneStacks, Function.update_apply, hQ]

theorem quotientTransferDivisorRunStacks_preserves
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (bits : List Bool)
    (k : HighBandMinFacQuotientStackIndex M)
    (hQ : k ≠ quotientTransferQStack M)
    (hD : k ≠ quotientTransferDStack M) :
    quotientTransferDivisorRunStacks M S bits k = S k := by
  induction bits generalizing S with
  | nil =>
      simpa [quotientTransferDivisorRunStacks] using
        quotientTransferDivisorDoneStacks_preserves M S k hQ
  | cons bit bits ih =>
      change quotientTransferDivisorRunStacks M
        (quotientTransferDivisorPushStacks M S bit bits) bits k = S k
      calc
        _ = quotientTransferDivisorPushStacks M S bit bits k :=
          ih (quotientTransferDivisorPushStacks M S bit bits)
        _ = S k :=
          quotientTransferDivisorPushStacks_preserves M S bit bits k hQ hD

/-- The actual source-stack view of the four composed controller snapshots:
factor-save, alignment, width restoration, and divisor transfer. -/
noncomputable def quotientSetupAtDivision
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (factorBits : List Bool) (width : ℕ) :
    QuotientControllerGadgetStacks M :=
  quotientTransferDivisorRunStacks M
    (quotientRestoreWidthRunStacks M width
      (quotientAlignRunStacks M
        (quotientSaveFactorRunStacks M S factorBits)
        width factorBits.length))
    factorBits.reverse

/-- Any stack outside the working areas of the four setup phases is untouched. -/
theorem quotientSetupAtDivision_scratch
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (factorBits : List Bool) (w : ℕ) (i : Fin nStacks)
    (hQ : i ≠ quotientFactorQIndex) (hC : i ≠ quotientFactorCountIndex)
    (hW : i ≠ quotientAlignWidthIndex) (hAC : i ≠ quotientAlignCountIndex)
    (hD : i ≠ quotientAlignDivisorIndex) (hSt : i ≠ quotientAlignStashIndex)
    (hOut : quotientStack M i ≠ quotientFactorOutputStack M)
    (hAcc : quotientStack M i ≠ factorAccumulator M) :
    quotientSetupAtDivision M S factorBits w (quotientStack M i) =
      S (quotientStack M i) := by
  unfold quotientSetupAtDivision
  rw [quotientTransferDivisorRunStacks_preserves M _ _ _
        (quotientSourceStack_ne M i quotientFactorQIndex hQ)
        (quotientSourceStack_ne M i quotientAlignDivisorIndex hD),
      quotientRestoreWidthRunStacks_preserves M _ _ _
        (quotientSourceStack_ne M i quotientAlignStashIndex hSt)
        (quotientSourceStack_ne M i quotientAlignWidthIndex hW),
      quotientAlignRunStacks_preserves M _ _ _ _
        (quotientSourceStack_ne M i quotientAlignWidthIndex hW)
        (quotientSourceStack_ne M i quotientAlignCountIndex hAC)
        (quotientSourceStack_ne M i quotientAlignDivisorIndex hD)
        (quotientSourceStack_ne M i quotientAlignStashIndex hSt),
      quotientSaveFactorRunStacks_preserves M S factorBits _ hOut hAcc
        (quotientSourceStack_ne M i quotientFactorQIndex hQ)
        (quotientSourceStack_ne M i quotientFactorCountIndex hC)]

/-- The four quotient-setup phases leave the persistent copy scratch
buffer untouched. -/
theorem quotientSetupAtDivision_preserves_persistentCopyScratch
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (factorBits : List Bool) (width : ℕ) :
    quotientSetupAtDivision M S factorBits width
        (persistentCopyScratch M) =
      S (persistentCopyScratch M) := by
  unfold quotientSetupAtDivision
  have hFactorSave :=
    quotientSaveFactorRunStacks_preserves M S factorBits
      (persistentCopyScratch M)
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)
  have hAlign :=
    quotientAlignRunStacks_preserves M
      (quotientSaveFactorRunStacks M S factorBits) width factorBits.length
      (persistentCopyScratch M)
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)
  have hWidth :=
    quotientRestoreWidthRunStacks_preserves M
      (quotientAlignRunStacks M
        (quotientSaveFactorRunStacks M S factorBits) width factorBits.length)
      width (persistentCopyScratch M)
      (by intro h; cases h)
      (by intro h; cases h)
  have hTransfer :=
    quotientTransferDivisorRunStacks_preserves M
      (quotientRestoreWidthRunStacks M width
        (quotientAlignRunStacks M
          (quotientSaveFactorRunStacks M S factorBits) width factorBits.length))
      factorBits.reverse (persistentCopyScratch M)
      (by intro h; cases h)
      (by intro h; cases h)
  exact hTransfer.trans (hWidth.trans (hAlign.trans hFactorSave))

/-- A minFac-return snapshot with the dividend already prepared is
transformed by the real setup stack snapshots into a valid source input for
the restoring-division program. The divisor stack is reconstructed from
the factor word plus exactly the high-order zero padding produced by
alignment; all quotient scratch stacks are empty. -/
theorem quotientSetupAtDivision_sourceInput
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (cofactorBits factorBits : List Bool)
    (h : HighBandBinaryQuotientSetupStart M cofactorBits factorBits S) :
    HighBandBinaryQuotientInput
      (cofactorBits.length + 1)
      (highBandBinaryValueLSB factorBits)
      (List.replicate (cofactorBits.length + 1) true)
      (false :: cofactorBits.reverse)
      (quotientControllerSourceStackView M
        (quotientSetupAtDivision M S factorBits
          (cofactorBits.length + 1))) := by
  classical
  let w := cofactorBits.length + 1
  let e := factorBits.length
  let S₁ := quotientSaveFactorRunStacks M S factorBits
  let S₂ := quotientAlignRunStacks M S₁ w e
  let S₃ := quotientRestoreWidthRunStacks M w S₂
  let S₄ := quotientTransferDivisorRunStacks M S₃ factorBits.reverse

  have he : e ≤ w := by have := h.factorFits; dsimp [e, w]; omega
  have hS₁Q :
      S₁ (quotientStack M quotientFactorQIndex) = factorBits.reverse := by
    have h1 := quotientSaveFactorRunStacks_q M S factorBits
    rw [h.factorBufferEmpty, List.append_nil] at h1
    exact h1
  have hS₁Count :
      S₁ (quotientStack M quotientFactorCountIndex) =
        List.replicate e true := by
    have h1 := quotientSaveFactorRunStacks_count M S factorBits
    rw [h.factorCountEmpty, List.append_nil] at h1
    exact h1
  have hS₁Width :
      S₁ (quotientStack M quotientDividendWidthIndex) =
        List.replicate w true := by
    refine (quotientSaveFactorRunStacks_preserves M S factorBits
      (quotientStack M quotientDividendWidthIndex)
      (by intro hEq; cases hEq)
      (quotientStack_ne_factorAccumulator M quotientDividendWidthIndex)
      (quotientSourceStack_ne M quotientDividendWidthIndex quotientFactorQIndex
        (by decide))
      (quotientSourceStack_ne M quotientDividendWidthIndex quotientFactorCountIndex
        (by decide))).trans ?_
    simpa [w] using h.width
  have hS₁NR :
      S₁ (quotientStack M quotientDividendNRIndex) =
        false :: cofactorBits.reverse :=
    (quotientSaveFactorRunStacks_preserves M S factorBits
      (quotientStack M quotientDividendNRIndex)
      (by intro hEq; cases hEq)
      (quotientStack_ne_factorAccumulator M quotientDividendNRIndex)
      (quotientSourceStack_ne M quotientDividendNRIndex quotientFactorQIndex
        (by decide))
      (quotientSourceStack_ne M quotientDividendNRIndex quotientFactorCountIndex
        (by decide))).trans h.dividend
  have hS₁D :
      S₁ (quotientAlignDivisorStack M) = [] :=
    (quotientSaveFactorRunStacks_preserves M S factorBits
      (quotientAlignDivisorStack M)
      (by intro hEq; cases hEq)
      (quotientStack_ne_factorAccumulator M quotientAlignDivisorIndex)
      (quotientSourceStack_ne M quotientAlignDivisorIndex quotientFactorQIndex
        (by decide))
      (quotientSourceStack_ne M quotientAlignDivisorIndex quotientFactorCountIndex
        (by decide))).trans h.divisorEmpty
  have hS₁NT :
      S₁ (quotientAlignStashStack M) = [] :=
    (quotientSaveFactorRunStacks_preserves M S factorBits
      (quotientAlignStashStack M)
      (by intro hEq; cases hEq)
      (quotientStack_ne_factorAccumulator M quotientAlignStashIndex)
      (quotientSourceStack_ne M quotientAlignStashIndex quotientFactorQIndex
        (by decide))
      (quotientSourceStack_ne M quotientAlignStashIndex quotientFactorCountIndex
        (by decide))).trans h.stashEmpty

  have hAlignWidth : S₁ (quotientAlignWidthStack M) = List.replicate w true := hS₁Width
  have hAlignCount : S₁ (quotientAlignCountStack M) = List.replicate e true := hS₁Count

  have hS₂Width :
      S₂ (quotientAlignWidthStack M) = [] := by
    simpa [S₂, S₁, w, quotientAlignWidthStack] using
      quotientAlignRunStacks_width M S₁ w e he
  have hS₂Count :
      S₂ (quotientAlignCountStack M) = [] := by
    simpa [S₂, S₁, e, quotientAlignCountStack] using
      quotientAlignRunStacks_count M S₁ w e he
  have hS₂Stash :
      S₂ (quotientAlignStashStack M) = List.replicate w true := by
    have h1 := quotientAlignRunStacks_stash M S₁ w e he
    rw [hS₁NT, List.append_nil] at h1
    exact h1
  have hS₂D :
      S₂ (quotientAlignDivisorStack M) =
        List.replicate (w - e) false := by
    have h1 := quotientAlignRunStacks_divisor M S₁ w e he
    rw [hS₁D, List.append_nil] at h1
    exact h1

  have hS₂Q :
      S₂ (quotientStack M quotientFactorQIndex) = factorBits.reverse :=
    (quotientAlignRunStacks_preserves M S₁ w e
      (quotientStack M quotientFactorQIndex)
      (quotientSourceStack_ne M quotientFactorQIndex quotientAlignWidthIndex
        (by decide))
      (quotientSourceStack_ne M quotientFactorQIndex quotientAlignCountIndex
        (by decide))
      (quotientSourceStack_ne M quotientFactorQIndex quotientAlignDivisorIndex
        (by decide))
      (quotientSourceStack_ne M quotientFactorQIndex quotientAlignStashIndex
        (by decide))).trans hS₁Q
  have hS₂NR :
      S₂ (quotientStack M quotientDividendNRIndex) =
        false :: cofactorBits.reverse :=
    (quotientAlignRunStacks_preserves M S₁ w e
      (quotientStack M quotientDividendNRIndex)
      (quotientSourceStack_ne M quotientDividendNRIndex quotientAlignWidthIndex
        (by decide))
      (quotientSourceStack_ne M quotientDividendNRIndex quotientAlignCountIndex
        (by decide))
      (quotientSourceStack_ne M quotientDividendNRIndex quotientAlignDivisorIndex
        (by decide))
      (quotientSourceStack_ne M quotientDividendNRIndex quotientAlignStashIndex
        (by decide))).trans hS₁NR

  have hS₃Stash :
      S₃ (quotientAlignStashStack M) = [] := by
    simpa [S₃, S₂, w, quotientAlignStashStack] using
      quotientRestoreWidthRunStacks_stash_empty M S₂ w hS₂Stash
  have hS₃Width :
      S₃ (quotientAlignWidthStack M) = List.replicate w true := by
    have h1 := quotientRestoreWidthRunStacks_width M S₂ w
    rw [hS₂Width, List.append_nil] at h1
    exact h1

  have hS₃Q :
      S₃ (quotientStack M quotientFactorQIndex) = factorBits.reverse :=
    (quotientRestoreWidthRunStacks_preserves M S₂ w
      (quotientStack M quotientFactorQIndex)
      (quotientSourceStack_ne M quotientFactorQIndex quotientAlignStashIndex
        (by decide))
      (quotientSourceStack_ne M quotientFactorQIndex quotientAlignWidthIndex
        (by decide))).trans hS₂Q
  have hS₃D :
      S₃ (quotientAlignDivisorStack M) = List.replicate (w - e) false :=
    (quotientRestoreWidthRunStacks_preserves M S₂ w
      (quotientAlignDivisorStack M)
      (quotientAlign_divisor_ne_stash M)
      (quotientAlign_divisor_ne_width M)).trans hS₂D
  have hS₃NR :
      S₃ (quotientStack M quotientDividendNRIndex) =
        false :: cofactorBits.reverse :=
    (quotientRestoreWidthRunStacks_preserves M S₂ w
      (quotientStack M quotientDividendNRIndex)
      (quotientSourceStack_ne M quotientDividendNRIndex quotientAlignStashIndex
        (by decide))
      (quotientSourceStack_ne M quotientDividendNRIndex quotientAlignWidthIndex
        (by decide))).trans hS₂NR

  have hS₄Q :
      S₄ (quotientStack M quotientFactorQIndex) = [] := by
    simpa [S₄, S₃, quotientTransferQStack, quotientFactorQIndex] using
      quotientTransferDivisorRunStacks_q M S₃ factorBits.reverse
  have hS₄D :
      S₄ (quotientAlignDivisorStack M) =
        factorBits ++ List.replicate (w - e) false := by
    have h1 := quotientTransferDivisorRunStacks_factor_padded
      M S₃ factorBits w e []
      (by rw [List.append_nil]; exact hS₃D)
    rw [List.append_nil] at h1
    exact h1
  have hS₄NR :
      S₄ (quotientStack M quotientDividendNRIndex) =
        false :: cofactorBits.reverse :=
    (quotientTransferDivisorRunStacks_preserves M S₃ factorBits.reverse
      (quotientStack M quotientDividendNRIndex)
      (quotientSourceStack_ne M quotientDividendNRIndex quotientFactorQIndex
        (by decide))
      (quotientSourceStack_ne M quotientDividendNRIndex quotientAlignDivisorIndex
        (by decide))).trans hS₃NR
  have hS₄W :
      S₄ (quotientStack M quotientDividendWidthIndex) =
        List.replicate w true :=
    (quotientTransferDivisorRunStacks_preserves M S₃ factorBits.reverse
      (quotientStack M quotientDividendWidthIndex)
      (quotientSourceStack_ne M quotientDividendWidthIndex quotientFactorQIndex
        (by decide))
      (quotientSourceStack_ne M quotientDividendWidthIndex quotientAlignDivisorIndex
        (by decide))).trans hS₃Width
  have hS₃CNT :
      S₃ (quotientStack M quotientFactorCountIndex) = [] :=
    (quotientRestoreWidthRunStacks_preserves M S₂ w
      (quotientStack M quotientFactorCountIndex)
      (quotientSourceStack_ne M quotientFactorCountIndex quotientAlignStashIndex
        (by decide))
      (quotientSourceStack_ne M quotientFactorCountIndex quotientAlignWidthIndex
        (by decide))).trans hS₂Count
  have hS₄CNT :
      S₄ (quotientStack M quotientFactorCountIndex) = [] :=
    (quotientTransferDivisorRunStacks_preserves M S₃ factorBits.reverse
      (quotientStack M quotientFactorCountIndex)
      (quotientSourceStack_ne M quotientFactorCountIndex quotientFactorQIndex
        (by decide))
      (quotientSourceStack_ne M quotientFactorCountIndex quotientAlignDivisorIndex
        (by decide))).trans hS₃CNT
  have hS₄NT :
      S₄ (quotientStack M quotientAlignStashIndex) = [] :=
    (quotientTransferDivisorRunStacks_preserves M S₃ factorBits.reverse
      (quotientStack M quotientAlignStashIndex)
      (quotientSourceStack_ne M quotientAlignStashIndex quotientFactorQIndex
        (by decide))
      (quotientSourceStack_ne M quotientAlignStashIndex quotientAlignDivisorIndex
        (by decide))).trans hS₃Stash

  have hS₄R : S₄ (quotientStack M ⟨sR, by decide⟩) = [] :=
    (quotientSetupAtDivision_scratch M S factorBits w ⟨sR, by decide⟩
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (by intro heq; cases heq)
      (quotientStack_ne_factorAccumulator M ⟨sR, by decide⟩)).trans h.remainderEmpty
  have hS₄TMP : S₄ (quotientStack M ⟨sTMP, by decide⟩) = [] :=
    (quotientSetupAtDivision_scratch M S factorBits w ⟨sTMP, by decide⟩
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (by intro heq; cases heq)
      (quotientStack_ne_factorAccumulator M ⟨sTMP, by decide⟩)).trans h.temporaryEmpty
  have hPrev : S₄ (quotientStack M ⟨sPREV, by decide⟩) = [] :=
    (quotientSetupAtDivision_scratch M S factorBits w ⟨sPREV, by decide⟩
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (by intro heq; cases heq)
      (quotientStack_ne_factorAccumulator M ⟨sPREV, by decide⟩)).trans h.previousBitEmpty
  have hBOR : S₄ (quotientStack M ⟨sBOR, by decide⟩) = [] :=
    (quotientSetupAtDivision_scratch M S factorBits w ⟨sBOR, by decide⟩
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (by intro heq; cases heq)
      (quotientStack_ne_factorAccumulator M ⟨sBOR, by decide⟩)).trans h.borrowEmpty
  have hDT : S₄ (quotientStack M ⟨sDT, by decide⟩) = [] :=
    (quotientSetupAtDivision_scratch M S factorBits w ⟨sDT, by decide⟩
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (by intro heq; cases heq)
      (quotientStack_ne_factorAccumulator M ⟨sDT, by decide⟩)).trans h.differenceEmpty
  have hS : S₄ (quotientStack M ⟨sS, by decide⟩) = [] :=
    (quotientSetupAtDivision_scratch M S factorBits w ⟨sS, by decide⟩
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (by intro heq; cases heq)
      (quotientStack_ne_factorAccumulator M ⟨sS, by decide⟩)).trans h.shiftedEmpty
  have hX : S₄ (quotientStack M ⟨sX, by decide⟩) = [] :=
    (quotientSetupAtDivision_scratch M S factorBits w ⟨sX, by decide⟩
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (by intro heq; cases heq)
      (quotientStack_ne_factorAccumulator M ⟨sX, by decide⟩)).trans h.candidateEmpty
  have hQMSB : S₄ (quotientStack M ⟨sQMSB, by decide⟩) = [] :=
    (quotientSetupAtDivision_scratch M S factorBits w ⟨sQMSB, by decide⟩
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (by intro heq; cases heq)
      (quotientStack_ne_factorAccumulator M ⟨sQMSB, by decide⟩)).trans h.quotientMSBEmpty
  have hOUT : S₄ (quotientStack M ⟨sOUT, by decide⟩) = [] :=
    (quotientSetupAtDivision_scratch M S factorBits w ⟨sOUT, by decide⟩
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (by intro heq; cases heq)
      (quotientStack_ne_factorAccumulator M ⟨sOUT, by decide⟩)).trans h.outputEmpty
  have hSEEN : S₄ (quotientStack M ⟨sSEEN, by decide⟩) = [] :=
    (quotientSetupAtDivision_scratch M S factorBits w ⟨sSEEN, by decide⟩
      (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
      (by intro heq; cases heq)
      (quotientStack_ne_factorAccumulator M ⟨sSEEN, by decide⟩)).trans h.seenEmpty

  have hS₃CNT :
      S₃ (quotientStack M quotientFactorCountIndex) = [] :=
    (quotientRestoreWidthRunStacks_preserves M S₂ w
      (quotientStack M quotientFactorCountIndex)
      (quotientSourceStack_ne M quotientFactorCountIndex quotientAlignStashIndex
        (by decide))
      (quotientSourceStack_ne M quotientFactorCountIndex quotientAlignWidthIndex
        (by decide))).trans hS₂Count
  have hS₄CNT :
      S₄ (quotientStack M quotientFactorCountIndex) = [] :=
    (quotientTransferDivisorRunStacks_preserves M S₃ factorBits.reverse
      (quotientStack M quotientFactorCountIndex)
      (quotientSourceStack_ne M quotientFactorCountIndex quotientFactorQIndex
        (by decide))
      (quotientSourceStack_ne M quotientFactorCountIndex quotientAlignDivisorIndex
        (by decide))).trans hS₃CNT
  have hS₄NT : S₄ (quotientAlignStashStack M) = [] :=
    (quotientTransferDivisorRunStacks_preserves M S₃ factorBits.reverse
      (quotientAlignStashStack M)
      (quotientSourceStack_ne M quotientAlignStashIndex quotientFactorQIndex (by decide))
      (quotientSourceStack_ne M quotientAlignStashIndex quotientAlignDivisorIndex (by decide))).trans
      hS₃Stash

  rcases highBandBinaryPreparedWords_spec
      cofactorBits factorBits h.factorFits h.factorPositive with
    ⟨hWidthPos, hDivisorPos, hDivisorBound, hDividendLength,
      hDividendValue, hFixedDivisor⟩
  refine
    { widthPos := hWidthPos
      divisorPos := hDivisorPos
      divisorBound := hDivisorBound
      marksWidth := by simp
      widthStack := ?_
      dividendStack := ?_
      divisorStack := ?_
      remainderEmpty := ?_
      countEmpty := ?_
      temporaryEmpty := ?_
      dividendCopyEmpty := ?_
      previousBitEmpty := ?_
      borrowEmpty := ?_
      differenceEmpty := ?_
      shiftedEmpty := ?_
      candidateEmpty := ?_
      quotientEmpty := ?_
      quotientMSBEmpty := ?_
      outputEmpty := ?_
      seenEmpty := ?_ }
  · exact (quotientControllerSourceStackView_apply M S₄ quotientDividendWidthIndex).trans hS₄W
  · exact (quotientControllerSourceStackView_apply M S₄ quotientDividendNRIndex).trans hS₄NR
  · exact (quotientControllerSourceStackView_apply M S₄ quotientAlignDivisorIndex).trans
      (hS₄D.trans hFixedDivisor)
  · first
    | exact (quotientControllerSourceStackView_apply M S₄ ⟨sR, by decide⟩).trans hS₄R
    | simpa [quotientControllerSourceStackView_apply, S₄, S₃, S₂, S₁] using hS₄R
  · first
    | exact (quotientControllerSourceStackView_apply M S₄ quotientFactorCountIndex).trans hS₄CNT
    | simpa [quotientControllerSourceStackView_apply, S₄, S₃, S₂, S₁] using hS₄CNT
  · first
    | exact (quotientControllerSourceStackView_apply M S₄ ⟨sTMP, by decide⟩).trans hS₄TMP
    | simpa [quotientControllerSourceStackView_apply, S₄, S₃, S₂, S₁] using hS₄TMP
  · first
    | exact (quotientControllerSourceStackView_apply M S₄ quotientAlignStashIndex).trans hS₄NT
    | simpa [quotientControllerSourceStackView_apply, S₄, S₃, S₂, S₁] using hS₄NT
  · first
    | exact (quotientControllerSourceStackView_apply M S₄ ⟨sPREV, by decide⟩).trans hPrev
    | simpa [quotientControllerSourceStackView_apply, S₄, S₃, S₂, S₁] using hPrev
  · first
    | exact (quotientControllerSourceStackView_apply M S₄ ⟨sBOR, by decide⟩).trans hBOR
    | simpa [quotientControllerSourceStackView_apply, S₄, S₃, S₂, S₁] using hBOR
  · first
    | exact (quotientControllerSourceStackView_apply M S₄ ⟨sDT, by decide⟩).trans hDT
    | simpa [quotientControllerSourceStackView_apply, S₄, S₃, S₂, S₁] using hDT
  · first
    | exact (quotientControllerSourceStackView_apply M S₄ ⟨sS, by decide⟩).trans hS
    | simpa [quotientControllerSourceStackView_apply, S₄, S₃, S₂, S₁] using hS
  · first
    | exact (quotientControllerSourceStackView_apply M S₄ ⟨sX, by decide⟩).trans hX
    | simpa [quotientControllerSourceStackView_apply, S₄, S₃, S₂, S₁] using hX
  · first
    | exact (quotientControllerSourceStackView_apply M S₄ quotientFactorQIndex).trans hS₄Q
    | simpa [quotientControllerSourceStackView_apply, S₄, S₃, S₂, S₁] using hS₄Q
  · first
    | exact (quotientControllerSourceStackView_apply M S₄ ⟨sQMSB, by decide⟩).trans hQMSB
    | simpa [quotientControllerSourceStackView_apply, S₄, S₃, S₂, S₁] using hQMSB
  · first
    | exact (quotientControllerSourceStackView_apply M S₄ ⟨sOUT, by decide⟩).trans hOUT
    | simpa [quotientControllerSourceStackView_apply, S₄, S₃, S₂, S₁] using hOUT
  · first
    | exact (quotientControllerSourceStackView_apply M S₄ ⟨sSEEN, by decide⟩).trans hSEEN
    | simpa [quotientControllerSourceStackView_apply, S₄, S₃, S₂, S₁] using hSEEN

/-- The next-input buffer is still empty at quotient entry when it was empty
at the minFac-return boundary. -/
theorem quotientSetupAtDivision_nextInput
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (factorBits : List Bool) (width : ℕ)
    (hNext : S (nextInputBuffer M) = []) :
    quotientSetupAtDivision M S factorBits width
      (nextInputBuffer M) = [] := by
  classical
  exact
    (quotientTransferDivisorRunStacks_preserves M
      (quotientRestoreWidthRunStacks M width
        (quotientAlignRunStacks M
          (quotientSaveFactorRunStacks M S factorBits) width factorBits.length))
      factorBits.reverse (nextInputBuffer M)
      (by intro heq; cases heq) (by intro heq; cases heq)).trans
    ((quotientRestoreWidthRunStacks_preserves M
      (quotientAlignRunStacks M
        (quotientSaveFactorRunStacks M S factorBits) width factorBits.length)
      width (nextInputBuffer M)
      (by intro heq; cases heq) (by intro heq; cases heq)).trans
    ((quotientAlignRunStacks_preserves M
      (quotientSaveFactorRunStacks M S factorBits) width factorBits.length
      (nextInputBuffer M)
      (by intro heq; cases heq) (by intro heq; cases heq)
      (by intro heq; cases heq) (by intro heq; cases heq)).trans
    ((quotientSaveFactorRunStacks_preserves M S factorBits
      (nextInputBuffer M)
      (by intro heq; cases heq) (by intro heq; cases heq)
      (by intro heq; cases heq) (by intro heq; cases heq)).trans hNext)))

/-- After the setup pipeline, every embedded minFac stack other
than its designated output stack is unchanged. -/
theorem quotientSetupAtDivision_preserves_minFacStack
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (factorBits : List Bool) (width : ℕ)
    (k : M.machine.tm.K) (hk : k ≠ M.machine.tm.k₁) :
    quotientSetupAtDivision M S factorBits width (Sum.inl k) =
      S (Sum.inl k) := by
  unfold quotientSetupAtDivision
  have hSave :
      quotientSaveFactorRunStacks M S factorBits (Sum.inl k) = S (Sum.inl k) :=
    quotientSaveFactorRunStacks_preserves M S factorBits (Sum.inl k)
      (by
        intro h
        have h' : k = M.machine.tm.k₁ := by
          first
            | (simp [quotientFactorOutputStack] at h; exact h)
            | exact Sum.inl.inj h
            | (unfold quotientFactorOutputStack at h; exact Sum.inl.inj h)
        exact hk h')
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)
  have hAlign :=
    quotientAlignRunStacks_preserves M
      (quotientSaveFactorRunStacks M S factorBits) width factorBits.length
      (Sum.inl k)
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)
  have hWidth :=
    quotientRestoreWidthRunStacks_preserves M
      (quotientAlignRunStacks M
        (quotientSaveFactorRunStacks M S factorBits) width factorBits.length)
      width (Sum.inl k)
      (by intro h; cases h)
      (by intro h; cases h)
  have hTransfer :=
    quotientTransferDivisorRunStacks_preserves M
      (quotientRestoreWidthRunStacks M width
        (quotientAlignRunStacks M
          (quotientSaveFactorRunStacks M S factorBits) width factorBits.length))
      factorBits.reverse (Sum.inl k)
      (by intro h; cases h)
      (by intro h; cases h)
  exact hTransfer.trans (hWidth.trans (hAlign.trans hSave))

/-- Factor-save consumes the designated minFac output stack, and the later
alignment/restore/transfer phases do not touch it. -/
theorem quotientSetupAtDivision_factorOutput_empty
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M)
    (factorBits : List Bool) (width : ℕ) :
    quotientSetupAtDivision M S factorBits width
      (quotientFactorOutputStack M) = [] := by
  unfold quotientSetupAtDivision
  have hSave :
      quotientSaveFactorRunStacks M S factorBits
        (quotientFactorOutputStack M) = [] :=
    quotientSaveFactorRunStacks_output M S factorBits
  have hAlign :=
    quotientAlignRunStacks_preserves M
      (quotientSaveFactorRunStacks M S factorBits) width factorBits.length
      (quotientFactorOutputStack M)
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)
      (by intro h; cases h)
  have hWidth :=
    quotientRestoreWidthRunStacks_preserves M
      (quotientAlignRunStacks M
        (quotientSaveFactorRunStacks M S factorBits) width factorBits.length)
      width (quotientFactorOutputStack M)
      (by intro h; cases h)
      (by intro h; cases h)
  have hTransfer :=
    quotientTransferDivisorRunStacks_preserves M
      (quotientRestoreWidthRunStacks M width
        (quotientAlignRunStacks M
          (quotientSaveFactorRunStacks M S factorBits) width factorBits.length))
      factorBits.reverse (quotientFactorOutputStack M)
      (by intro h; cases h)
      (by intro h; cases h)
  exact hTransfer.trans (hWidth.trans (hAlign.trans hSave))

end HighBandBinaryQuotientTM2SetupSourceInput
end ThreeTen
end DirichletDivisor
