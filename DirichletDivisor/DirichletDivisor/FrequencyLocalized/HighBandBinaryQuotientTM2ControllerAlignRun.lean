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
private theorem alignStepAux_branch_true {K : Type*} [DecidableEq K] {Γ : K → Type*}
    {Λ σ : Type*} (p : σ → Bool) (q₁ q₂ : Turing.TM2.Stmt Γ Λ σ) (v : σ)
    (S : ∀ k, List (Γ k)) (hp : p v = true) :
    Turing.TM2.stepAux (Turing.TM2.Stmt.branch p q₁ q₂) v S =
      Turing.TM2.stepAux q₁ v S := by
  show cond (p v) _ _ = _
  first
    | (rw [hp]; rfl)
    | rw [hp]

/-- Branching on a false predicate. -/
private theorem alignStepAux_branch_false {K : Type*} [DecidableEq K] {Γ : K → Type*}
    {Λ σ : Type*} (p : σ → Bool) (q₁ q₂ : Turing.TM2.Stmt Γ Λ σ) (v : σ)
    (S : ∀ k, List (Γ k)) (hp : p v = false) :
    Turing.TM2.stepAux (Turing.TM2.Stmt.branch p q₁ q₂) v S =
      Turing.TM2.stepAux q₂ v S := by
  show cond (p v) _ _ = _
  first
    | (rw [hp]; rfl)
    | rw [hp]

/-- The matched-marker transition: consume one marker from each input and
stash one marker on sNT. -/
theorem quotientAlignDivisorStmt_matched_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (state : Option Bool)
    (widthTail countTail : List Bool)
    (hWidth : S (quotientAlignWidthStack M) = true :: widthTail)
    (hCount : S (quotientAlignCountStack M) = true :: countTail) :
    Turing.TM2.stepAux
      (quotientAlignDivisorStmt M) (quotientEmbedState M state) S =
      { l := some (Sum.inr quotientAlignDivisorLabel)
        var := quotientEmbedState M (some true)
        stk := quotientAlignMatchedStacks M S widthTail countTail } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hWh : (S (quotientAlignWidthStack M)).head? = some true :=
    (congrArg List.head? hWidth).trans rfl
  have hWt : (S (quotientAlignWidthStack M)).tail = widthTail :=
    (congrArg List.tail hWidth).trans rfl
  have e1 : (Function.update S (quotientAlignWidthStack M) widthTail)
      (quotientAlignCountStack M) = S (quotientAlignCountStack M) :=
    Function.update_of_ne (quotientAlign_count_ne_width M) _ _
  have hCh : ((Function.update S (quotientAlignWidthStack M) widthTail)
      (quotientAlignCountStack M)).head? = some true :=
    (congrArg List.head? e1).trans ((congrArg List.head? hCount).trans rfl)
  have hCt : ((Function.update S (quotientAlignWidthStack M) widthTail)
      (quotientAlignCountStack M)).tail = countTail :=
    (congrArg List.tail e1).trans ((congrArg List.tail hCount).trans rfl)
  unfold quotientAlignDivisorStmt
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _ (quotientEmbedState M (some true))
    hWh hWt rfl).trans ?_
  refine (alignStepAux_branch_true _ _ _ _ _ ?_).trans ?_
  · rfl
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _ (quotientEmbedState M (some true))
    hCh hCt rfl).trans ?_
  refine (alignStepAux_branch_true _ _ _ _ _ ?_).trans ?_
  · rfl
  rfl

/-- The padding transition: consume one width marker, find no factor marker,
push a zero onto sD, and stash the width marker on sNT. -/
theorem quotientAlignDivisorStmt_pad_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (state : Option Bool)
    (widthTail : List Bool)
    (hWidth : S (quotientAlignWidthStack M) = true :: widthTail)
    (hCount : S (quotientAlignCountStack M) = []) :
    Turing.TM2.stepAux
      (quotientAlignDivisorStmt M) (quotientEmbedState M state) S =
      { l := some (Sum.inr quotientAlignDivisorLabel)
        var := quotientEmbedState M none
        stk := quotientAlignPadStacks M S widthTail } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hWh : (S (quotientAlignWidthStack M)).head? = some true :=
    (congrArg List.head? hWidth).trans rfl
  have hWt : (S (quotientAlignWidthStack M)).tail = widthTail :=
    (congrArg List.tail hWidth).trans rfl
  have e1 : (Function.update S (quotientAlignWidthStack M) widthTail)
      (quotientAlignCountStack M) = S (quotientAlignCountStack M) :=
    Function.update_of_ne (quotientAlign_count_ne_width M) _ _
  have hCh : ((Function.update S (quotientAlignWidthStack M) widthTail)
      (quotientAlignCountStack M)).head? = none :=
    (congrArg List.head? e1).trans (by simp [hCount])
  have hCt : ((Function.update S (quotientAlignWidthStack M) widthTail)
      (quotientAlignCountStack M)).tail = [] :=
    (congrArg List.tail e1).trans (by simp [hCount])
  unfold quotientAlignDivisorStmt
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _ (quotientEmbedState M (some true))
    hWh hWt rfl).trans ?_
  refine (alignStepAux_branch_true _ _ _ _ _ ?_).trans ?_
  · rfl
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _ (quotientEmbedState M none)
    hCh hCt rfl).trans ?_
  refine (alignStepAux_branch_false _ _ _ _ _ ?_).trans ?_
  · rfl
  rfl

/-- Once both marker stacks are empty, alignment advances to width restore. -/
theorem quotientAlignDivisorStmt_done_step
    (M : HighBandMinFacMachine)
    (S : QuotientControllerGadgetStacks M) (state : Option Bool)
    (hWidth : S (quotientAlignWidthStack M) = [])
    (hCount : S (quotientAlignCountStack M) = []) :
    Turing.TM2.stepAux
      (quotientAlignDivisorStmt M) (quotientEmbedState M state) S =
      { l := some (Sum.inr quotientRestoreWidthLabel)
        var := quotientEmbedState M none
        stk := quotientAlignFinishStacks M S } := by
  classical
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  have hWh : (S (quotientAlignWidthStack M)).head? = none := by simp [hWidth]
  have hWt : (S (quotientAlignWidthStack M)).tail = [] := by simp [hWidth]
  have e1 : (Function.update S (quotientAlignWidthStack M) [])
      (quotientAlignCountStack M) = S (quotientAlignCountStack M) :=
    Function.update_of_ne (quotientAlign_count_ne_width M) _ _
  have hCh : ((Function.update S (quotientAlignWidthStack M) [])
      (quotientAlignCountStack M)).head? = none :=
    (congrArg List.head? e1).trans (by simp [hCount])
  have hCt : ((Function.update S (quotientAlignWidthStack M) [])
      (quotientAlignCountStack M)).tail = [] :=
    (congrArg List.tail e1).trans (by simp [hCount])
  unfold quotientAlignDivisorStmt
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _ (quotientEmbedState M none)
    hWh hWt rfl).trans ?_
  refine (alignStepAux_branch_false _ _ _ _ _ ?_).trans ?_
  · rfl
  refine (quotientStepAux_pop_eq _ _ _ _ _ _ _ (quotientEmbedState M none)
    hCh hCt rfl).trans ?_
  refine (alignStepAux_branch_false _ _ _ _ _ ?_).trans ?_
  · rfl
  rfl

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
