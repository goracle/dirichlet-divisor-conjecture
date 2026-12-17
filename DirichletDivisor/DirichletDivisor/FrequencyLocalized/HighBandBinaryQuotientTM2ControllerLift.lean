module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2Lift
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2ControllerGadgets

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
            quotientClearDividendLabel (Sum.inr quotientClearWidthLabel)
      | 8 =>
          quotientClearStackStmt M ⟨sW, by decide⟩
            quotientClearWidthLabel (Sum.inr quotientClearDivisorLabel)
      | 9 =>
          quotientClearStackStmt M ⟨sD, by decide⟩
            quotientClearDivisorLabel (Sum.inr quotientClearRemainderLabel)
      | 10 =>
          quotientClearStackStmt M ⟨sR, by decide⟩
            quotientClearRemainderLabel (Sum.inr quotientClearSeenLabel)
      | 11 =>
          quotientClearStackStmt M ⟨sSEEN, by decide⟩
            quotientClearSeenLabel (Sum.inr (.inl (true, true)))
      | 12 =>
          quotientClearStackStmt M ⟨sNR, by decide⟩
            quotientTerminalClearDividendLabel (Sum.inr quotientTerminalClearWidthLabel)
      | 13 =>
          quotientClearStackStmt M ⟨sW, by decide⟩
            quotientTerminalClearWidthLabel (Sum.inr quotientTerminalClearDivisorLabel)
      | 14 =>
          quotientClearStackStmt M ⟨sD, by decide⟩
            quotientTerminalClearDivisorLabel (Sum.inr quotientTerminalClearRemainderLabel)
      | 15 =>
          quotientClearStackStmt M ⟨sR, by decide⟩
            quotientTerminalClearRemainderLabel (Sum.inr quotientTerminalClearSeenLabel)
      | 16 =>
          quotientClearStackStmt M ⟨sSEEN, by decide⟩
            quotientTerminalClearSeenLabel (Sum.inr quotientTerminalClearBufferLabel)
      | 17 =>
          quotientClearStackStmt M ⟨sQ, by decide⟩
            quotientTerminalClearBufferLabel (Sum.inr quotientTerminalClearNextInputLabel)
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
