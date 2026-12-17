module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2Lift

@[expose] public section

/-!
# Lift the persistent minFac controller into the quotient stack layout

The existing persistent restart controller and the compiled quotient routine
must share one finite statement table. This module embeds the controller's
four wrapper stacks into the left part of the enlarged auxiliary region,
embeds its labels and local states into disjoint summands, and combines the
persistent controller, finite quotient setup/return phases, and quotient
syntax-tree statements.

The quotient labels are present in the same finite table. The factor-save
phase buffers the minFac result, aligns it to the dividend width, and dispatches
into the quotient root. Quotient halt checks the canonical output for q = 1.
That terminal path clears the quotient work area and next-input buffer and
halts with the factor accumulator; the nonterminal path reconstructs the next
input and persistent cofactor, clears retained quotient stacks, and restarts
minFac. The global factor-list execution invariant and runtime theorem remain
open.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2ControllerLift

open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift

/-- Stack indices used by the already-built four-phase persistent
controller, before reserving the disjoint quotient stacks. -/
abbrev PersistentControllerStackIndex (M : HighBandMinFacMachine) :=
  HighBandLiftStackIndex M (Bool × Bool)

/-- Stack alphabets of the existing persistent controller. -/
abbrev PersistentControllerAlphabet (M : HighBandMinFacMachine) :=
  highBandLiftAlphabet M (Bool × Bool)
    (HighBandMinFacPersistentAuxAlphabet M)

/-- Labels of the existing persistent controller. -/
abbrev PersistentControllerLabel (M : HighBandMinFacMachine) :=
  HighBandLiftLabel M (Bool × Bool)

/-- Internal states of the existing persistent controller. -/
abbrev PersistentControllerState (M : HighBandMinFacMachine) :=
  HighBandLiftState M (HighBandMinFacPersistentLocalState M)

/-- Embed a controller stack index into the expanded layout. Its original
minFac stacks remain on the left and its four buffers occupy the first
auxiliary summand. -/
def persistentControllerStack (M : HighBandMinFacMachine) :
    PersistentControllerStackIndex M →
      HighBandMinFacQuotientStackIndex M
  | .inl k => .inl k
  | .inr phase => .inr (.inl phase)

/-- The controller stack alphabet is definitionally the alphabet of its
image in the expanded layout. -/
theorem persistentControllerStackAlphabet
    (M : HighBandMinFacMachine)
    (k : PersistentControllerStackIndex M) :
    PersistentControllerAlphabet M k =
      QuotientLiftGlobalAlphabet M (persistentControllerStack M k) := by
  cases k with
  | inl k =>
      rfl
  | inr phase =>
      cases phase with
      | mk a b =>
          cases a <;> cases b <;> rfl

/-- Embed a controller internal state into the controller summand of the
enlarged machine's internal state. -/
def persistentControllerEmbedState (M : HighBandMinFacMachine)
    (s : PersistentControllerState M) : QuotientLiftGlobalState M :=
  match s with
  | .inl v => .inl v
  | .inr localState => .inr (.inl localState)

/-- Project an enlarged state back to the controller state space. On the
quotient-only summand, use a fixed harmless controller-local state; this
branch is irrelevant on states produced by the embedding above. -/
def persistentControllerProjectState (M : HighBandMinFacMachine)
    (s : QuotientLiftGlobalState M) : PersistentControllerState M :=
  match s with
  | .inl v => .inl v
  | .inr (.inl localState) => .inr localState
  | .inr (.inr _) =>
      .inr (Sum.inl
        (none : Option (Option (M.machine.tm.Γ M.machine.tm.k₁))))

@[simp] theorem persistentControllerProjectState_embed
    (M : HighBandMinFacMachine) (s : PersistentControllerState M) :
    persistentControllerProjectState M
      (persistentControllerEmbedState M s) = s := by
  cases s <;> rfl

/-- Embed a persistent-controller label into the controller-label
summand of the expanded table. Embedded minFac labels remain unchanged. -/
def persistentControllerEmbedLabel (M : HighBandMinFacMachine)
    (l : PersistentControllerLabel M) : QuotientLiftGlobalLabel M :=
  match l with
  | .inl label => .inl label
  | .inr phase => .inr (.inl phase)

/-- Controller phases which return to the minFac main label must first
rebuild the quotient dividend and its width markers. -/
def persistentControllerRouteMainThroughDividend : Bool × Bool → Bool
  | (false, true) => true
  | (true, true) => true
  | _ => false

/-- Target-label map for lifted controller statements. Only controller
transitions targeting the minFac main label are intercepted; they enter the
finite dividend-preparation phase first. -/
noncomputable def persistentControllerTargetLabel
    (M : HighBandMinFacMachine) (routeMainThroughDividend : Bool)
    (l : PersistentControllerLabel M) : QuotientLiftGlobalLabel M := by
  classical
  cases routeMainThroughDividend with
  | false =>
      exact persistentControllerEmbedLabel M l
  | true =>
      cases l with
      | inl label =>
          by_cases h : label = M.machine.tm.main
          · subst label
            exact Sum.inr quotientPrepareDividendLabel
          · exact Sum.inl label
      | inr phase =>
          exact Sum.inr (.inl phase)

/-- Embed an entire persistent-controller stack family into the
expanded quotient layout. The sixteen quotient stacks are initially empty. -/
def persistentControllerLiftStacks (M : HighBandMinFacMachine)
    (S : ∀ k : PersistentControllerStackIndex M,
      List (PersistentControllerAlphabet M k)) :
    ∀ k : HighBandMinFacQuotientStackIndex M,
      List (QuotientLiftGlobalAlphabet M k)
  | .inl k => S (.inl k)
  | .inr (.inl phase) =>
      cast (congrArg List
        (persistentControllerStackAlphabet M (.inr phase)))
        (S (.inr phase))
  | .inr (.inr _) => []

@[simp] theorem persistentControllerLiftStacks_minFac
    (M : HighBandMinFacMachine)
    (S : ∀ k : PersistentControllerStackIndex M,
      List (PersistentControllerAlphabet M k))
    (k : M.machine.tm.K) :
    persistentControllerLiftStacks M S (.inl k) = S (.inl k) :=
  rfl

@[simp] theorem persistentControllerLiftStacks_quotient
    (M : HighBandMinFacMachine)
    (S : ∀ k : PersistentControllerStackIndex M,
      List (PersistentControllerAlphabet M k))
    (i : Fin nStacks) :
    persistentControllerLiftStacks M S (quotientStack M i) = [] :=
  rfl

/-- Configuration embedding for the complete persistent controller. Its
four controller buffers and original minFac stacks are preserved; quotient
work stacks are empty. -/
def persistentControllerLiftCfg (M : HighBandMinFacMachine)
    (c : Turing.TM2.Cfg (PersistentControllerAlphabet M)
      (PersistentControllerLabel M) (PersistentControllerState M)) :
    Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) where
  l := c.l.map (persistentControllerEmbedLabel M)
  var := persistentControllerEmbedState M c.var
  stk := persistentControllerLiftStacks M c.stk

@[simp] theorem persistentControllerLiftCfg_label
    (M : HighBandMinFacMachine)
    (c : Turing.TM2.Cfg (PersistentControllerAlphabet M)
      (PersistentControllerLabel M) (PersistentControllerState M)) :
    (persistentControllerLiftCfg M c).l =
      c.l.map (persistentControllerEmbedLabel M) :=
  rfl

@[simp] theorem persistentControllerLiftCfg_state
    (M : HighBandMinFacMachine)
    (c : Turing.TM2.Cfg (PersistentControllerAlphabet M)
      (PersistentControllerLabel M) (PersistentControllerState M)) :
    (persistentControllerLiftCfg M c).var =
      persistentControllerEmbedState M c.var :=
  rfl

/-- Lift a statement from the persistent controller into the enlarged
machine. The controller's stack, state, and label operations are transported
through the three embeddings above. -/
noncomputable def liftPersistentControllerStmt
    (M : HighBandMinFacMachine) (routeMainThroughDividend : Bool) :
    Turing.TM2.Stmt (PersistentControllerAlphabet M)
      (PersistentControllerLabel M) (PersistentControllerState M) →
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)
  | .push k f q =>
      .push (persistentControllerStack M k)
        (fun s =>
          cast (persistentControllerStackAlphabet M k)
            (f (persistentControllerProjectState M s)))
        (liftPersistentControllerStmt M routeMainThroughDividend q)
  | .peek k f q =>
      .peek (persistentControllerStack M k)
        (fun s head =>
          persistentControllerEmbedState M
            (f (persistentControllerProjectState M s)
              (cast
                (congrArg Option (persistentControllerStackAlphabet M k)).symm
                head)))
        (liftPersistentControllerStmt M routeMainThroughDividend q)
  | .pop k f q =>
      .pop (persistentControllerStack M k)
        (fun s head =>
          persistentControllerEmbedState M
            (f (persistentControllerProjectState M s)
              (cast
                (congrArg Option (persistentControllerStackAlphabet M k)).symm
                head)))
        (liftPersistentControllerStmt M routeMainThroughDividend q)
  | .load f q =>
      .load
        (fun s =>
          persistentControllerEmbedState M
            (f (persistentControllerProjectState M s)))
        (liftPersistentControllerStmt M routeMainThroughDividend q)
  | .branch f qt qf =>
      .branch (fun s => f (persistentControllerProjectState M s))
        (liftPersistentControllerStmt M routeMainThroughDividend qt)
        (liftPersistentControllerStmt M routeMainThroughDividend qf)
  | .goto f =>
      .goto (fun s =>
        persistentControllerTargetLabel M routeMainThroughDividend
          (f (persistentControllerProjectState M s)))
  | .halt =>
      .halt

/-- A halted minFac invocation must enter the factor-save phase. -/
def quotientControllerMinFacReturnLabel : QuotientLiftLabel :=
  .inl (true, false)

/-- A completed quotient invocation begins the output-transfer phase. -/
def quotientControllerDivisionReturnLabel : QuotientLiftLabel :=
  Sum.inr (Sum.inl 4)

/-- One dividend-preparation transition. The persistent cofactor is
stored LSB-first. Each pop pushes that bit onto the quotient dividend stack,
reversing the word to MSB-first, and pushes one width marker. On exhaustion,
a leading zero and its marker are added, so the divisor will fit the
restoring-division routine's strict half-width bound. -/
def quotientPrepareDividendStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop (persistentCofactor M)
    (fun _ head =>
      quotientEmbedState M
        (head.bind (fun symbol => symbol.map M.machine.inputAlphabet)))
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.push
        (quotientStack M ⟨sNR, by decide⟩)
        (fun state =>
          match state with
          | Sum.inr (.inr (some bit)) => bit
          | _ => false)
        (Turing.TM2.Stmt.push
          (quotientStack M ⟨sW, by decide⟩)
          (fun _ => true)
          (Turing.TM2.Stmt.goto
            (fun _ => Sum.inr quotientPrepareDividendLabel))))
      (Turing.TM2.Stmt.push
        (quotientStack M ⟨sNR, by decide⟩)
        (fun _ => false)
        (Turing.TM2.Stmt.push
          (quotientStack M ⟨sW, by decide⟩)
          (fun _ => true)
          (Turing.TM2.Stmt.load
            (fun _ => Sum.inl M.machine.tm.initialState)
            (Turing.TM2.Stmt.goto
              (fun _ => Sum.inl M.machine.tm.main))))))

/-- Save each minFac output bit to the factor accumulator and to the
quotient's temporary MSB-first divisor buffer. The original output is
LSB-first, so pushing its popped bits onto sQ reverses it. -/
def quotientSaveFactorStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop (Sum.inl M.machine.tm.k₁)
    (fun _ head =>
      quotientEmbedState M
        (head.bind (fun symbol => symbol.map M.machine.outputAlphabet)))
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.push (factorAccumulator M)
        (fun state =>
          match state with
          | Sum.inr (.inr (some bit)) =>
              some (some (M.machine.outputAlphabet.invFun bit))
          | _ => none)
        (Turing.TM2.Stmt.push
          (quotientStack M ⟨sQ, by decide⟩)
          (fun state =>
            match state with
            | Sum.inr (.inr (some bit)) => bit
            | _ => false)
          (Turing.TM2.Stmt.push
            (quotientStack M ⟨sCNT, by decide⟩)
            (fun _ => true)
            (Turing.TM2.Stmt.goto
              (fun _ => Sum.inr quotientControllerMinFacReturnLabel)))))
      (Turing.TM2.Stmt.push (factorAccumulator M)
        (fun _ => none)
        (Turing.TM2.Stmt.goto
          (fun _ => Sum.inr quotientAlignDivisorLabel))))

/-- Consume one dividend-width marker and one factor-length marker. Matched
positions are counted on sNT; excess width is padded by a zero on sD. The
overflow branch is unreachable when minFac's factor is at most the cofactor. -/
def quotientAlignDivisorStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop
    (quotientStack M ⟨sW, by decide⟩)
    (fun _ head => quotientEmbedState M head)
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.pop
        (quotientStack M ⟨sCNT, by decide⟩)
        (fun _ head => quotientEmbedState M head)
        (Turing.TM2.Stmt.branch
          (fun state =>
            match state with
            | Sum.inr (.inr (some _)) => true
            | _ => false)
          (Turing.TM2.Stmt.push
            (quotientStack M ⟨sNT, by decide⟩)
            (fun _ => true)
            (Turing.TM2.Stmt.goto
              (fun _ => Sum.inr quotientAlignDivisorLabel)))
          (Turing.TM2.Stmt.push
            (quotientStack M ⟨sD, by decide⟩)
            (fun _ => false)
            (Turing.TM2.Stmt.push
              (quotientStack M ⟨sNT, by decide⟩)
              (fun _ => true)
              (Turing.TM2.Stmt.goto
                (fun _ => Sum.inr quotientAlignDivisorLabel))))))
      (Turing.TM2.Stmt.pop
        (quotientStack M ⟨sCNT, by decide⟩)
        (fun _ head => quotientEmbedState M head)
        (Turing.TM2.Stmt.branch
          (fun state =>
            match state with
            | Sum.inr (.inr (some _)) => true
            | _ => false)
          Turing.TM2.Stmt.halt
          (Turing.TM2.Stmt.goto
            (fun _ => Sum.inr quotientRestoreWidthLabel)))))

/-- Put back the width markers stashed during alignment. This leaves sNT
empty, as required by the quotient routine's initial-stack contract. -/
def quotientRestoreWidthStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop
    (quotientStack M ⟨sNT, by decide⟩)
    (fun _ head => quotientEmbedState M head)
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.push
        (quotientStack M ⟨sW, by decide⟩)
        (fun _ => true)
        (Turing.TM2.Stmt.goto
          (fun _ => Sum.inr quotientRestoreWidthLabel)))
      (Turing.TM2.Stmt.load
        (fun _ => quotientEmbedState M none)
        (Turing.TM2.Stmt.goto
          (fun _ => Sum.inr quotientTransferDivisorLabel))))

/-- Transfer the buffered MSB-first factor bits onto sD. Stack pushes reverse
them, yielding the LSB-first padded divisor expected by binaryQuotientProgram.
The last transition enters the quotient syntax-tree root with a clean state. -/
def quotientTransferDivisorStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop
    (quotientStack M ⟨sQ, by decide⟩)
    (fun _ head => quotientEmbedState M head)
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.push
        (quotientStack M ⟨sD, by decide⟩)
        (fun state =>
          match state with
          | Sum.inr (.inr (some bit)) => bit
          | _ => false)
        (Turing.TM2.Stmt.goto
          (fun _ => Sum.inr quotientTransferDivisorLabel)))
      (Turing.TM2.Stmt.load
        (fun _ => quotientEmbedState M none)
        (Turing.TM2.Stmt.goto
          (fun _ =>
            Sum.inr (quotientProgramNodeLabel
              (progNodeEntry binaryQuotientProgram))))))

/-- Inspect the first LSB-first output bit. For canonical positive
binary encodings, q = 1 exactly when this bit is true and sOUT is then empty.
The impossible empty-output case halts without entering a false restart. -/
def quotientPrepareNextInputStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop
    (quotientStack M ⟨sOUT, by decide⟩)
    (fun _ head => quotientEmbedState M head)
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.branch
        (fun state =>
          match state with
          | Sum.inr (.inr (some true)) => true
          | _ => false)
        (Turing.TM2.Stmt.push (nextInputBuffer M)
          (fun _ => some (M.machine.inputAlphabet.invFun true))
          (Turing.TM2.Stmt.push
            (quotientStack M ⟨sQ, by decide⟩)
            (fun _ => true)
            (Turing.TM2.Stmt.pop
              (quotientStack M ⟨sOUT, by decide⟩)
              (fun _ head => quotientEmbedState M head)
              (Turing.TM2.Stmt.branch
                (fun state =>
                  match state with
                  | Sum.inr (.inr (some _)) => true
                  | _ => false)
                (Turing.TM2.Stmt.push (nextInputBuffer M)
                  (fun state =>
                    match state with
                    | Sum.inr (.inr (some bit)) =>
                        some (M.machine.inputAlphabet.invFun bit)
                    | _ => none)
                  (Turing.TM2.Stmt.push
                    (quotientStack M ⟨sQ, by decide⟩)
                    (fun state =>
                      match state with
                      | Sum.inr (.inr (some bit)) => bit
                      | _ => false)
                    (Turing.TM2.Stmt.goto
                      (fun _ => Sum.inr quotientPrepareNextInputLoopLabel))))
                (Turing.TM2.Stmt.goto
                  (fun _ => Sum.inr quotientTerminalClearDividendLabel))))))
        (Turing.TM2.Stmt.push (nextInputBuffer M)
          (fun _ => some (M.machine.inputAlphabet.invFun false))
          (Turing.TM2.Stmt.push
            (quotientStack M ⟨sQ, by decide⟩)
            (fun _ => false)
            (Turing.TM2.Stmt.goto
              (fun _ => Sum.inr quotientPrepareNextInputLoopLabel)))))
      Turing.TM2.Stmt.halt)

/-- The quotient-one branch has a concrete one-step stack semantics. For
canonical output [true], the dispatcher consumes that bit, temporarily writes
it to both transfer buffers, observes the second pop as empty, and jumps to
terminal cleanup. -/
theorem quotientPrepareNextInputStmt_one_step
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandMinFacQuotientStackIndex M,
      List (QuotientLiftGlobalAlphabet M k))
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = [true])
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    Turing.TM2.stepAux
      (quotientPrepareNextInputStmt M)
      (quotientEmbedState M (some true)) S =
      { l := some (Sum.inr quotientTerminalClearDividendLabel)
        var := quotientEmbedState M none
        stk :=
          Function.update
            (Function.update
              (Function.update
                (Function.update S
                  (quotientStack M ⟨sOUT, by decide⟩) [])
                (nextInputBuffer M)
                [some (M.machine.inputAlphabet.invFun true)])
              (quotientStack M ⟨sQ, by decide⟩) [true])
            (quotientStack M ⟨sOUT, by decide⟩) [] } := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let out : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sOUT, by decide⟩
  let next : HighBandMinFacQuotientStackIndex M := nextInputBuffer M
  let q : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sQ, by decide⟩
  let S₁ := Function.update S out []
  let S₂ := Function.update S₁ next
    [some (M.machine.inputAlphabet.invFun true)]
  let S₃ := Function.update S₂ q [true]
  let S₄ := Function.update S₃ out []
  have hOut' : S out = [true] := hOut
  have hhead : (S out).head? = some true := by
    rw [hOut']
    rfl
  have htail : (S out).tail = [] := by
    rw [hOut']
    rfl
  have houtNext : out ≠ next := by
    simp [out, next, quotientStack, nextInputBuffer]
  have houtQ : out ≠ q := by
    intro h
    have hidx := quotientStack_injective M h
    exact (by decide :
      (⟨sOUT, by decide⟩ : Fin nStacks) ≠ ⟨sQ, by decide⟩) hidx
  have hnextQ : next ≠ q := by
    simp [next, q, quotientStack, nextInputBuffer]
  have hS₁out : S₁ out = [] := by
    simp [S₁]
  have hS₁next : S₁ next = [] := by
    dsimp [S₁]
    rw [Function.update_of_ne (Ne.symm houtNext)]
    exact hNext
  have hS₁q : S₁ q = [] := by
    dsimp [S₁]
    rw [Function.update_of_ne (Ne.symm houtQ)]
    exact hQ
  have hS₂out : S₂ out = [] := by
    dsimp [S₂]
    rw [Function.update_of_ne houtNext]
    exact hS₁out
  have hS₂q : S₂ q = [] := by
    dsimp [S₂]
    rw [Function.update_of_ne (Ne.symm hnextQ)]
    exact hS₁q
  have hS₃out : S₃ out = [] := by
    dsimp [S₃]
    rw [Function.update_of_ne houtQ]
    exact hS₂out
  have hSecondStack :
      (Function.update S₂ q (true :: S₂ q)) out = [] := by
    rw [hS₂q]
    exact hS₃out
  change
    Turing.TM2.stepAux
      (quotientPrepareNextInputStmt M)
      (quotientEmbedState M (some true)) S =
      { l := some (Sum.inr quotientTerminalClearDividendLabel)
        var := quotientEmbedState M none
        stk := S₄ }
  simp only [quotientPrepareNextInputStmt, out,
    Turing.TM2.stepAux.eq_1, Turing.TM2.stepAux.eq_3,
    Turing.TM2.stepAux.eq_5, Turing.TM2.stepAux.eq_6,
    hhead, htail]
  simp only [Turing.TM2.stepAux]
  simp [out, next, q, quotientEmbedState, S₁, S₂, S₃, S₄,
    Turing.TM2.stepAux.eq_1, Turing.TM2.stepAux.eq_3,
    Turing.TM2.stepAux.eq_5, Turing.TM2.stepAux.eq_6,
    hhead, htail, hS₁next, hS₁q, hS₂q, hS₃out, hSecondStack,
    houtNext, houtQ, hnextQ, Function.update_apply]
  refine ⟨rfl, ?_⟩
  show Function.update (Function.update S₂ q (true :: S₂ q)) out [] =
    Function.update S₃ out []
  rw [hS₂q]
  all_goals rfl

/-- A positive even quotient starts with a false LSB. The dispatcher
consumes that bit, copies it to both MSB-first transfer stacks, and enters
the streaming loop without inspecting a second output bit. -/
theorem quotientPrepareNextInputStmt_even_step
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandMinFacQuotientStackIndex M,
      List (QuotientLiftGlobalAlphabet M k))
    (bits : List Bool)
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = false :: bits)
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    Turing.TM2.stepAux
      (quotientPrepareNextInputStmt M)
      (quotientEmbedState M (some false)) S =
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some false)
        stk :=
          Function.update
            (Function.update
              (Function.update S
                (quotientStack M ⟨sOUT, by decide⟩) bits)
              (nextInputBuffer M)
              [some (M.machine.inputAlphabet.invFun false)])
            (quotientStack M ⟨sQ, by decide⟩) [false] } := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let out : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sOUT, by decide⟩
  let next : HighBandMinFacQuotientStackIndex M := nextInputBuffer M
  let q : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sQ, by decide⟩
  let S₁ := Function.update S out bits
  let S₂ := Function.update S₁ next
    [some (M.machine.inputAlphabet.invFun false)]
  let S₃ := Function.update S₂ q [false]
  have hOut' : S out = false :: bits := hOut
  have hhead : (S out).head? = some false := by
    rw [hOut']
    rfl
  have htail : (S out).tail = bits := by
    rw [hOut']
    rfl
  have houtNext : out ≠ next := by
    simp [out, next, quotientStack, nextInputBuffer]
  have houtQ : out ≠ q := by
    intro h
    have hidx := quotientStack_injective M h
    exact (by decide :
      (⟨sOUT, by decide⟩ : Fin nStacks) ≠ ⟨sQ, by decide⟩) hidx
  have hnextQ : next ≠ q := by
    simp [next, q, quotientStack, nextInputBuffer]
  have hS₁next : S₁ next = [] :=
    (Function.update_of_ne (Ne.symm houtNext) bits S).trans hNext
  have hS₁q : S₁ q = [] :=
    (Function.update_of_ne (Ne.symm houtQ) bits S).trans hQ
  have hS₂q : S₂ q = [] :=
    (Function.update_of_ne (Ne.symm hnextQ) _ S₁).trans hS₁q
  change
    Turing.TM2.stepAux
      (quotientPrepareNextInputStmt M)
      (quotientEmbedState M (some false)) S =
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some false)
        stk := S₃ }
  simp only [quotientPrepareNextInputStmt, out,
    Turing.TM2.stepAux.eq_1, Turing.TM2.stepAux.eq_3,
    Turing.TM2.stepAux.eq_5, Turing.TM2.stepAux.eq_6,
    hhead, htail]
  simp only [Turing.TM2.stepAux]
  simp [out, next, q, quotientEmbedState, S₁, S₂, S₃,
    hS₁next, hS₁q, hS₂q,
    houtNext, houtQ, hnextQ, Function.update_apply]
  show Function.update S₂ q (false :: S₂ q) = S₃
  rw [hS₂q]
  all_goals rfl

/-- An odd quotient greater than one has at least two output bits.
After consuming the initial true LSB, the dispatcher consumes the next bit,
copies both bits into the transfer stacks, and enters the streaming loop. -/
theorem quotientPrepareNextInputStmt_odd_nonterminal_step
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandMinFacQuotientStackIndex M,
      List (QuotientLiftGlobalAlphabet M k))
    (bit : Bool) (bits : List Bool)
    (hOut : S (quotientStack M ⟨sOUT, by decide⟩) = true :: bit :: bits)
    (hNext : S (nextInputBuffer M) = [])
    (hQ : S (quotientStack M ⟨sQ, by decide⟩) = []) :
    Turing.TM2.stepAux
      (quotientPrepareNextInputStmt M)
      (quotientEmbedState M (some true)) S =
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some bit)
        stk :=
          Function.update
            (Function.update
              (Function.update
                (Function.update
                  (Function.update
                    (Function.update S
                      (quotientStack M ⟨sOUT, by decide⟩) (bit :: bits))
                    (nextInputBuffer M)
                    [some (M.machine.inputAlphabet.invFun true)])
                  (quotientStack M ⟨sQ, by decide⟩) [true])
                (quotientStack M ⟨sOUT, by decide⟩) bits)
              (nextInputBuffer M)
              (some (M.machine.inputAlphabet.invFun bit) ::
                Function.update
                  (Function.update
                    (Function.update
                      (Function.update S
                        (quotientStack M ⟨sOUT, by decide⟩) (bit :: bits))
                      (nextInputBuffer M)
                      [some (M.machine.inputAlphabet.invFun true)])
                    (quotientStack M ⟨sQ, by decide⟩) [true])
                  (quotientStack M ⟨sOUT, by decide⟩) bits
                  (nextInputBuffer M)))
            (quotientStack M ⟨sQ, by decide⟩)
            (bit ::
              Function.update
                (Function.update
                  (Function.update
                    (Function.update S
                      (quotientStack M ⟨sOUT, by decide⟩) (bit :: bits))
                    (nextInputBuffer M)
                    [some (M.machine.inputAlphabet.invFun true)])
                  (quotientStack M ⟨sQ, by decide⟩) [true])
                (quotientStack M ⟨sOUT, by decide⟩) bits
                (quotientStack M ⟨sQ, by decide⟩)) } := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  let out : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sOUT, by decide⟩
  let next : HighBandMinFacQuotientStackIndex M := nextInputBuffer M
  let q : HighBandMinFacQuotientStackIndex M :=
    quotientStack M ⟨sQ, by decide⟩
  let S₁ := Function.update S out (bit :: bits)
  let S₂ := Function.update S₁ next
    [some (M.machine.inputAlphabet.invFun true)]
  let S₃ := Function.update S₂ q [true]
  let S₄ := Function.update S₃ out bits
  let S₅ := Function.update S₄ next
    (some (M.machine.inputAlphabet.invFun bit) :: S₄ next)
  let S₆ := Function.update S₅ q (bit :: S₅ q)
  have hOut' : S out = true :: bit :: bits := hOut
  have hhead : (S out).head? = some true := by
    rw [hOut']
    rfl
  have htail : (S out).tail = bit :: bits := by
    rw [hOut']
    rfl
  have houtNext : out ≠ next := by
    simp [out, next, quotientStack, nextInputBuffer]
  have houtQ : out ≠ q := by
    intro h
    have hidx := quotientStack_injective M h
    exact (by decide :
      (⟨sOUT, by decide⟩ : Fin nStacks) ≠ ⟨sQ, by decide⟩) hidx
  have hnextQ : next ≠ q := by
    simp [next, q, quotientStack, nextInputBuffer]
  have hS₁out : S₁ out = bit :: bits := rfl
  have hS₁next : S₁ next = [] :=
    (Function.update_of_ne (Ne.symm houtNext) (bit :: bits) S).trans hNext
  have hS₁q : S₁ q = [] :=
    (Function.update_of_ne (Ne.symm houtQ) (bit :: bits) S).trans hQ
  have hS₂out : S₂ out = bit :: bits :=
    (Function.update_of_ne houtNext
      [some (M.machine.inputAlphabet.invFun true)] S₁).trans hS₁out
  have hS₂q : S₂ q = [] :=
    (Function.update_of_ne (Ne.symm hnextQ)
      [some (M.machine.inputAlphabet.invFun true)] S₁).trans hS₁q
  have hS₂next :
      S₂ next = [some (M.machine.inputAlphabet.invFun true)] := rfl
  have hS₃out : S₃ out = bit :: bits :=
    (Function.update_of_ne houtQ [true] S₂).trans hS₂out
  have hS₃next :
      S₃ next = [some (M.machine.inputAlphabet.invFun true)] :=
    (Function.update_of_ne hnextQ [true] S₂).trans hS₂next
  have hS₃q : S₃ q = [true] := rfl
  have hhead₂ : (S₃ out).head? = some bit := by
    rw [hS₃out]
    rfl
  have htail₂ : (S₃ out).tail = bits := by
    rw [hS₃out]
    rfl
  have hS₄next :
      S₄ next = [some (M.machine.inputAlphabet.invFun true)] :=
    (Function.update_of_ne (Ne.symm houtNext) bits S₃).trans hS₃next
  have hS₄q : S₄ q = [true] :=
    (Function.update_of_ne (Ne.symm houtQ) bits S₃).trans hS₃q
  have hS₅q : S₅ q = [true] :=
    (Function.update_of_ne (Ne.symm hnextQ)
      (some (M.machine.inputAlphabet.invFun bit) :: S₄ next) S₄).trans hS₄q
  change
    Turing.TM2.stepAux
      (quotientPrepareNextInputStmt M)
      (quotientEmbedState M (some true)) S =
      { l := some (Sum.inr quotientPrepareNextInputLoopLabel)
        var := quotientEmbedState M (some bit)
        stk := S₆ }
  have hhead₁ : (Function.update S (quotientStack M ⟨sOUT, by decide⟩) (bit :: bits)
      (quotientStack M ⟨sOUT, by decide⟩)).head? = some bit := rfl
  have htail₁ : (Function.update S (quotientStack M ⟨sOUT, by decide⟩) (bit :: bits)
      (quotientStack M ⟨sOUT, by decide⟩)).tail = bits := rfl
  -- Every step is a definitional computation; only implicit `List` type arguments differ
  -- syntactically, which blocks `simp`.  Try definitional unfolding first.
  try rfl
  all_goals simp only [quotientPrepareNextInputStmt, out,
    Turing.TM2.stepAux.eq_1, Turing.TM2.stepAux.eq_3,
    Turing.TM2.stepAux.eq_5, Turing.TM2.stepAux.eq_6,
    hhead, htail]
  all_goals simp only [Turing.TM2.stepAux]
  all_goals first
    | rfl
    | simp [out, next, q, quotientEmbedState, S₁, S₂, S₃, S₄, S₅, S₆,
        hhead₁, htail₁,
        hS₁out, hS₁next, hS₁q, hS₂out, hS₂q, hS₂next,
        hS₃out, hS₃next, hS₃q,
        hhead₂, htail₂, hS₄next, hS₄q, hS₅q,
        houtNext, houtQ, hnextQ, Function.update_apply]

/-- Stream the remaining canonical quotient bits. The next-input buffer
becomes MSB-first, while sQ is kept as a second MSB-first copy for rebuilding
the persistent LSB-first cofactor. -/
def quotientPrepareNextInputLoopStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop
    (quotientStack M ⟨sOUT, by decide⟩)
    (fun _ head => quotientEmbedState M head)
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.push (nextInputBuffer M)
        (fun state =>
          match state with
          | Sum.inr (.inr (some bit)) =>
              some (M.machine.inputAlphabet.invFun bit)
          | _ => none)
        (Turing.TM2.Stmt.push
          (quotientStack M ⟨sQ, by decide⟩)
          (fun state =>
            match state with
            | Sum.inr (.inr (some bit)) => bit
            | _ => false)
          (Turing.TM2.Stmt.goto
            (fun _ => Sum.inr quotientPrepareNextInputLoopLabel))))
      (Turing.TM2.Stmt.goto
        (fun _ => Sum.inr quotientRestoreCofactorLabel)))

/-- sQ now contains the quotient in MSB-first order. Popping it and pushing
onto persistentCofactor restores the LSB-first representation consumed by
the dividend-preparation phase. -/
def quotientRestoreCofactorStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop
    (quotientStack M ⟨sQ, by decide⟩)
    (fun _ head => quotientEmbedState M head)
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.push (persistentCofactor M)
        (fun state =>
          match state with
          | Sum.inr (.inr (some bit)) =>
              some (M.machine.inputAlphabet.invFun bit)
          | _ => none)
        (Turing.TM2.Stmt.goto
          (fun _ => Sum.inr quotientRestoreCofactorLabel)))
      (Turing.TM2.Stmt.goto
        (fun _ => Sum.inr quotientClearDividendLabel)))

/-- Repeatedly pop one quotient work stack. An absent head advances to the
next cleanup phase; a present head loops after consuming that symbol. -/
def quotientClearStackStmt (M : HighBandMinFacMachine)
    (i : Fin nStacks) (loopLabel : QuotientLiftLabel)
    (nextLabel : QuotientLiftGlobalLabel M) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop (quotientStack M i)
    (fun _ head => quotientEmbedState M head)
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.goto
        (fun _ => Sum.inr loopLabel))
      (Turing.TM2.Stmt.goto
        (fun _ => nextLabel)))

/-- Clear the persistent next-input buffer on the quotient-one terminal path.
The pop callback records only presence, since the original input symbol is
irrelevant; when the buffer is empty the machine halts with factorAccumulator
as its sole nonempty designated output stack. -/
def quotientClearNextInputBufferStmt (M : HighBandMinFacMachine) :
    Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
      (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  Turing.TM2.Stmt.pop (nextInputBuffer M)
    (fun _ head => quotientEmbedState M (head.map (fun _ => true)))
    (Turing.TM2.Stmt.branch
      (fun state =>
        match state with
        | Sum.inr (.inr (some _)) => true
        | _ => false)
      (Turing.TM2.Stmt.goto
        (fun _ => Sum.inr quotientTerminalClearNextInputLabel))
      (Turing.TM2.Stmt.load
        (fun _ => Sum.inr (.inl (.inr none)))
        Turing.TM2.Stmt.halt))

/-- The persistent-controller phases, quotient transfer/cleanup phases, and
all quotient syntax-tree labels share one wrapper-label type. -/
noncomputable def highBandMinFacQuotientWrapper (M : HighBandMinFacMachine) :
    QuotientLiftLabel →
      Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)
  | .inl (true, false) =>
      quotientSaveFactorStmt M
  | .inl phase =>
      liftPersistentControllerStmt M
        (persistentControllerRouteMainThroughDividend phase)
        (highBandMinFacPersistentWrapper M phase)
  | .inr (.inl setup) =>
      match setup with
      | 0 => quotientPrepareDividendStmt M
      | 1 => quotientAlignDivisorStmt M
      | 2 => quotientRestoreWidthStmt M
      | 3 => quotientTransferDivisorStmt M
      | 4 => quotientPrepareNextInputStmt M
      | 5 => quotientPrepareNextInputLoopStmt M
      | 6 => quotientRestoreCofactorStmt M
      | 7 =>
          quotientClearStackStmt M ⟨sNR, by decide⟩
            quotientClearDividendLabel (Sum.inr (Sum.inl 8))
      | 8 =>
          quotientClearStackStmt M ⟨sW, by decide⟩
            quotientClearWidthLabel (Sum.inr (Sum.inl 9))
      | 9 =>
          quotientClearStackStmt M ⟨sD, by decide⟩
            quotientClearDivisorLabel (Sum.inr (Sum.inl 10))
      | 10 =>
          quotientClearStackStmt M ⟨sR, by decide⟩
            quotientClearRemainderLabel (Sum.inr (Sum.inl 11))
      | 11 =>
          quotientClearStackStmt M ⟨sSEEN, by decide⟩
            quotientClearSeenLabel (Sum.inr (.inl (true, true)))
      | 12 =>
          quotientClearStackStmt M ⟨sNR, by decide⟩
            quotientTerminalClearDividendLabel (Sum.inr (Sum.inl 13))
      | 13 =>
          quotientClearStackStmt M ⟨sW, by decide⟩
            quotientTerminalClearWidthLabel (Sum.inr (Sum.inl 14))
      | 14 =>
          quotientClearStackStmt M ⟨sD, by decide⟩
            quotientTerminalClearDivisorLabel (Sum.inr (Sum.inl 15))
      | 15 =>
          quotientClearStackStmt M ⟨sR, by decide⟩
            quotientTerminalClearRemainderLabel (Sum.inr (Sum.inl 16))
      | 16 =>
          quotientClearStackStmt M ⟨sSEEN, by decide⟩
            quotientTerminalClearSeenLabel (Sum.inr (Sum.inl 17))
      | 17 =>
          quotientClearStackStmt M ⟨sQ, by decide⟩
            quotientTerminalClearBufferLabel (Sum.inr (Sum.inl 18))
      | 18 => quotientClearNextInputBufferStmt M
      | _ => Turing.TM2.Stmt.halt
  | .inr (.inr node) =>
      liftQuotientStmt M quotientControllerDivisionReturnLabel
        (binaryQuotientTM2Program node)

/-- One combined statement table: the original minFac table, the lifted
persistent restart controller, and the quotient routine all use the same
expanded finite stack, label, and internal-state spaces.

The minFac halt is intercepted by the factor-save phase. That phase stores
the output chunk, builds a width-padded LSB-first divisor, and starts the
quotient program. Quotient halt inspects the canonical output's low bit and
length: the one-symbol word [true] selects terminal cleanup, while all other
positive quotients are copied to the next-input buffer and persistent
cofactor before the normal five-stack cleanup and restart. The global
factor-list execution invariant and runtime theorem remain open. -/
noncomputable def highBandMinFacQuotientProgram (M : HighBandMinFacMachine) :
    QuotientLiftGlobalLabel M →
      Turing.TM2.Stmt (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M) :=
  highBandLiftProgram M
    HighBandMinFacQuotientAuxIndex
    (HighBandMinFacQuotientAuxAlphabet M)
    QuotientLiftLabel (QuotientLiftLocalState M)
    quotientControllerMinFacReturnLabel
    (highBandMinFacQuotientWrapper M)

@[simp] theorem highBandMinFacQuotientProgram_minFac
    (M : HighBandMinFacMachine) (label : M.machine.tm.Λ) :
    highBandMinFacQuotientProgram M (.inl label) =
      highBandLiftStmt M
        HighBandMinFacQuotientAuxIndex
        (HighBandMinFacQuotientAuxAlphabet M)
        QuotientLiftLabel (QuotientLiftLocalState M)
        quotientControllerMinFacReturnLabel (M.machine.tm.m label) := rfl

@[simp] theorem highBandMinFacQuotientProgram_controller
    (M : HighBandMinFacMachine) (phase : Bool × Bool)
    (hphase : phase ≠ (true, false)) :
    highBandMinFacQuotientProgram M (.inr (.inl phase)) =
      liftPersistentControllerStmt M
        (persistentControllerRouteMainThroughDividend phase)
        (highBandMinFacPersistentWrapper M phase) := by
  cases phase with
  | mk a b =>
    cases a <;> cases b
    · rfl
    · rfl
    · exact (hphase rfl).elim
    · rfl

@[simp] theorem highBandMinFacQuotientProgram_controller_factorSave
    (M : HighBandMinFacMachine) :
    highBandMinFacQuotientProgram M
      (.inr (.inl (true, false))) = quotientSaveFactorStmt M := rfl

@[simp] theorem highBandMinFacQuotientProgram_quotient
    (M : HighBandMinFacMachine)
    (node : ProgNode binaryQuotientProgram) :
    highBandMinFacQuotientProgram M (.inr (.inr (.inr node))) =
      liftQuotientStmt M quotientControllerDivisionReturnLabel
        (binaryQuotientTM2Program node) := rfl

/-- The single combined quotient/minFac controller packaged as an
actual finite-alphabet TM2. Its public input is the original minFac input
stack (Option-wrapped because it is embedded); its designated output is the
persistent factor accumulator. This is a machine package, not yet a
TM2ComputableInTime correctness theorem for the repeated-call protocol. -/
noncomputable def highBandMinFacQuotientFinTM2
    (M : HighBandMinFacMachine) : Turing.FinTM2 := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  letI : Fintype M.machine.tm.K := M.machine.tm.kFin
  letI : Fintype M.machine.tm.Λ := M.machine.tm.ΛFin
  letI : Fintype M.machine.tm.σ := M.machine.tm.σFin
  letI : Fintype (M.machine.tm.Γ M.machine.tm.k₀) :=
    M.machine.tm.Γk₀Fin
  letI : Finite (M.machine.tm.Γ M.machine.tm.k₁) :=
    M.finiteAlphabets M.machine.tm.k₁
  letI : Fintype (M.machine.tm.Γ M.machine.tm.k₁) :=
    Fintype.ofFinite (M.machine.tm.Γ M.machine.tm.k₁)
  letI : Fintype (HighBandMinFacPersistentLocalState M) := inferInstance
  letI : Fintype (QuotientLiftLocalState M) := inferInstance
  letI : Fintype (HighBandMinFacQuotientStackIndex M) := inferInstance
  letI : Fintype (QuotientLiftLabel) := by
    letI : Fintype (ProgNode binaryQuotientProgram) :=
      progNodeFintype binaryQuotientProgram
    infer_instance
  letI : Fintype (QuotientLiftGlobalLabel M) := inferInstance
  letI : Fintype (QuotientLiftGlobalState M) := inferInstance
  letI : Fintype
      (QuotientLiftGlobalAlphabet M (Sum.inl M.machine.tm.k₀)) := by
    change Fintype (Option (M.machine.tm.Γ M.machine.tm.k₀))
    infer_instance
  letI : Fintype
      (QuotientLiftGlobalAlphabet M (factorAccumulator M)) := by
    change Fintype (Option (Option (M.machine.tm.Γ M.machine.tm.k₁)))
    infer_instance
  exact
    { K := HighBandMinFacQuotientStackIndex M
      kDecidableEq := inferInstance
      kFin := inferInstance
      k₀ := Sum.inl M.machine.tm.k₀
      k₁ := factorAccumulator M
      Γ := QuotientLiftGlobalAlphabet M
      Λ := QuotientLiftGlobalLabel M
      main := Sum.inr (.inl (false, false))
      ΛFin := inferInstance
      σ := QuotientLiftGlobalState M
      initialState := Sum.inr (.inl (.inr none))
      σFin := inferInstance
      Γk₀Fin := inferInstance
      m := highBandMinFacQuotientProgram M }

/-- Every stack alphabet of the combined machine is finite. This follows
from the original minFac finite-alphabet contract and the finite wrapper
alphabets in the expanded quotient layout. -/
theorem highBandMinFacQuotientFinTM2_finiteAlphabets
    (M : HighBandMinFacMachine) :
    ∀ k, Finite ((highBandMinFacQuotientFinTM2 M).Γ k) := by
  intro k
  exact highBandMinFacQuotientLift_finite M k

/-- The combined machine's public input is the embedded original minFac
input stack, and its designated output is the persistent factor accumulator. -/
@[simp] theorem highBandMinFacQuotientFinTM2_io
    (M : HighBandMinFacMachine) :
    (highBandMinFacQuotientFinTM2 M).k₀ = Sum.inl M.machine.tm.k₀ ∧
    (highBandMinFacQuotientFinTM2 M).k₁ = factorAccumulator M := by
  exact ⟨rfl, rfl⟩

/-- The main label of the combined finite machine starts the persistent
cofactor-copy phase; the quotient code is entered only from a later
controller call site. -/
@[simp] theorem highBandMinFacQuotientFinTM2_main
    (M : HighBandMinFacMachine) :
    (highBandMinFacQuotientFinTM2 M).main =
      Sum.inr (.inl (false, false)) := rfl

end HighBandBinaryQuotientTM2ControllerLift
end ThreeTen
end DirichletDivisor
