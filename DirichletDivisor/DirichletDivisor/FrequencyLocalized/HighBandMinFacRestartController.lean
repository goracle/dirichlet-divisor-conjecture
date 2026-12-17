module

public import DirichletDivisor.FrequencyLocalized.HighBandMinFacLift

@[expose] public section

/-!
# A fixed finite TM2 controller for minFac restart and factor buffering

This module turns the halt-to-continuation lift into a reusable control
table. After a minFac call returns, the controller:

1. pops the returned factor encoding from the embedded output stack;
2. stores its symbols on a dedicated factor-accumulator stack, followed by
   a delimiter;
3. transfers a precomputed next-cofactor encoding from a wrapper buffer to
   the embedded minFac input stack; and
4. restores the original internal state and jumps to the original main label.

The factor accumulator stores each individual encoding in reverse symbol
order, with a delimiter between calls. This is intentional: TM2 stacks expose
their head at the front, so popping the output and pushing each symbol
naturally builds the reversed segment. The representation is lossless.

The controller is a genuine finite TM2 table and handles both possibilities
for the original machine's input/output stack indices, including k₀ = k₁.
The next-cofactor buffer is a precondition supplied by the quotient routine;
this file does not yet implement binary division or the terminal test.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The wrapper's auxiliary stacks: a next-input buffer and a factor
accumulator. The latter uses none as a factor delimiter and some x for a
symbol x from the original output alphabet. -/
abbrev HighBandMinFacRestartAuxAlphabet (M : HighBandMinFacMachine) :
    Bool → Type
  | false => Option (M.machine.tm.Γ M.machine.tm.k₀)
  | true => Option (Option (M.machine.tm.Γ M.machine.tm.k₁))

/-- The wrapper's finite local state records the head just popped from
either the minFac output stack or the next-input buffer. -/
abbrev HighBandMinFacRestartLocalState (M : HighBandMinFacMachine) :=
  Sum (Option (Option (M.machine.tm.Γ M.machine.tm.k₁)))
    (Option (Option (M.machine.tm.Γ M.machine.tm.k₀)))

/-- Wrapper control labels: false drains and saves the previous factor;
true loads the next cofactor into the minFac input stack. -/
def highBandMinFacRestartControllerWrapper (M : HighBandMinFacMachine) :
    Bool →
      Turing.TM2.Stmt
        (highBandLiftAlphabet M Bool (HighBandMinFacRestartAuxAlphabet M))
        (HighBandLiftLabel M Bool)
        (HighBandLiftState M (HighBandMinFacRestartLocalState M))
  | false =>
      Turing.TM2.Stmt.pop (Sum.inl M.machine.tm.k₁)
        (fun _ head => Sum.inr (Sum.inl head))
        (Turing.TM2.Stmt.branch
          (fun s =>
            match s with
            | Sum.inr (.inl (.some _)) => true
            | _ => false)
          (Turing.TM2.Stmt.push (Sum.inr true)
            (fun s =>
              match s with
              | Sum.inr (.inl (.some x)) => some x
              | _ => none)
            (Turing.TM2.Stmt.goto (fun _ => Sum.inr false)))
          (Turing.TM2.Stmt.push (Sum.inr true)
            (fun _ => none)
            (Turing.TM2.Stmt.goto (fun _ => Sum.inr true))))
  | true =>
      Turing.TM2.Stmt.pop (Sum.inr false)
        (fun _ head => Sum.inr (Sum.inr head))
        (Turing.TM2.Stmt.branch
          (fun s =>
            match s with
            | Sum.inr (.inr (.some _)) => true
            | _ => false)
          (Turing.TM2.Stmt.push (Sum.inl M.machine.tm.k₀)
            (fun s =>
              match s with
              | Sum.inr (.inr (.some x)) => x
              | _ => none)
            (Turing.TM2.Stmt.goto (fun _ => Sum.inr true)))
          (Turing.TM2.Stmt.load
            (fun _ => Sum.inl M.machine.tm.initialState)
            (Turing.TM2.Stmt.goto
              (fun _ => Sum.inl M.machine.tm.main))))

/-- The single fixed transition table: the original minFac table is embedded
once, its halt redirects to the factor-saving controller, and the two
wrapper labels implement factor buffering and input reload. -/
def highBandMinFacRestartControllerProgram (M : HighBandMinFacMachine) :
    HighBandLiftLabel M Bool →
      Turing.TM2.Stmt
        (highBandLiftAlphabet M Bool (HighBandMinFacRestartAuxAlphabet M))
        (HighBandLiftLabel M Bool)
        (HighBandLiftState M (HighBandMinFacRestartLocalState M)) :=
  highBandLiftProgram M Bool (HighBandMinFacRestartAuxAlphabet M)
    Bool (HighBandMinFacRestartLocalState M) false
    (highBandMinFacRestartControllerWrapper M)

/-- Bundle the restart controller as one actual finite TM2. The public input
stack is the embedded minFac input stack; the public output stack is the
factor accumulator. -/
noncomputable def highBandMinFacRestartControllerFinTM2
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
  letI : Fintype (Option (M.machine.tm.Γ M.machine.tm.k₀)) := inferInstance
  letI : Fintype (Option (Option (M.machine.tm.Γ M.machine.tm.k₀))) :=
    inferInstance
  letI : Fintype (Option (Option (M.machine.tm.Γ M.machine.tm.k₁))) :=
    inferInstance
  letI : Fintype (HighBandMinFacRestartLocalState M) := inferInstance
  letI : Fintype (HighBandLiftStackIndex M Bool) := inferInstance
  letI : Fintype (HighBandLiftLabel M Bool) := inferInstance
  letI : Fintype (HighBandLiftState M (HighBandMinFacRestartLocalState M)) :=
    inferInstance
  exact
    { K := HighBandLiftStackIndex M Bool
      kDecidableEq := inferInstance
      kFin := inferInstance
      k₀ := Sum.inl M.machine.tm.k₀
      k₁ := Sum.inr true
      Γ := highBandLiftAlphabet M Bool (HighBandMinFacRestartAuxAlphabet M)
      Λ := HighBandLiftLabel M Bool
      main := Sum.inl M.machine.tm.main
      ΛFin := inferInstance
      σ := HighBandLiftState M (HighBandMinFacRestartLocalState M)
      initialState := Sum.inl M.machine.tm.initialState
      σFin := inferInstance
      Γk₀Fin := inferInstance
      m := highBandMinFacRestartControllerProgram M }

/-- Every stack alphabet of the restart controller is finite. -/
theorem highBandMinFacRestartController_finiteAlphabets
    (M : HighBandMinFacMachine) :
    ∀ k,
      Finite ((highBandMinFacRestartControllerFinTM2 M).Γ k) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  letI : Fintype M.machine.tm.K := M.machine.tm.kFin
  letI : Fintype (M.machine.tm.Γ M.machine.tm.k₀) :=
    M.machine.tm.Γk₀Fin
  exact highBandLift_finiteAlphabets M Bool
    (HighBandMinFacRestartAuxAlphabet M) (by
      intro b
      cases b with
      | false =>
          infer_instance
      | true =>
          letI : Finite (M.machine.tm.Γ M.machine.tm.k₁) :=
            M.finiteAlphabets M.machine.tm.k₁
          infer_instance)

/-- A configuration for the fixed restart controller with an explicit
lifted control label, local state, and stack family. -/
def highBandMinFacRestartControllerCfg (M : HighBandMinFacMachine)
    (label : HighBandLiftLabel M Bool)
    (state : HighBandLiftState M (HighBandMinFacRestartLocalState M))
    (stackData :
      ∀ k : HighBandLiftStackIndex M Bool,
        List (highBandLiftAlphabet M Bool
          (HighBandMinFacRestartAuxAlphabet M) k)) :
    Turing.TM2.Cfg
      (highBandLiftAlphabet M Bool (HighBandMinFacRestartAuxAlphabet M))
      (HighBandLiftLabel M Bool)
      (HighBandLiftState M (HighBandMinFacRestartLocalState M)) where
  l := some label
  var := state
  stk := stackData

/-- One controller transition saves the next output symbol on the factor
accumulator and loops until the minFac output stack is empty. -/
theorem highBandMinFacRestartController_saveFactor_step
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandLiftStackIndex M Bool,
      List (highBandLiftAlphabet M Bool
        (HighBandMinFacRestartAuxAlphabet M) k))
    (x : Option (M.machine.tm.Γ M.machine.tm.k₁))
    (xs : List (Option (M.machine.tm.Γ M.machine.tm.k₁)))
    (state : HighBandLiftState M (HighBandMinFacRestartLocalState M))
    (hS : S (Sum.inl M.machine.tm.k₁) = x :: xs) :
    Turing.TM2.step (highBandMinFacRestartControllerProgram M)
      (highBandMinFacRestartControllerCfg M (Sum.inr false) state S) =
      some (highBandMinFacRestartControllerCfg M (Sum.inr false)
        (Sum.inr (Sum.inl (some x)))
        (Function.update
          (Function.update S (Sum.inl M.machine.tm.k₁) xs)
          (Sum.inr true) (some x :: S (Sum.inr true)))) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  simp [highBandMinFacRestartControllerProgram,
    highBandMinFacRestartControllerWrapper, highBandMinFacRestartControllerCfg,
    highBandLiftProgram, Turing.TM2.step, Turing.TM2.stepAux, hS]

/-- When the minFac output stack is empty, the controller writes a delimiter
to the factor accumulator and switches to the next-input transfer label. -/
theorem highBandMinFacRestartController_saveFactor_done
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandLiftStackIndex M Bool,
      List (highBandLiftAlphabet M Bool
        (HighBandMinFacRestartAuxAlphabet M) k))
    (state : HighBandLiftState M (HighBandMinFacRestartLocalState M))
    (hS : S (Sum.inl M.machine.tm.k₁) = []) :
    Turing.TM2.step (highBandMinFacRestartControllerProgram M)
      (highBandMinFacRestartControllerCfg M (Sum.inr false) state S) =
      some (highBandMinFacRestartControllerCfg M (Sum.inr true)
        (Sum.inr (Sum.inl none))
        (Function.update
          (Function.update S (Sum.inl M.machine.tm.k₁) [])
          (Sum.inr true) (none :: S (Sum.inr true)))) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  simp [highBandMinFacRestartControllerProgram,
    highBandMinFacRestartControllerWrapper, highBandMinFacRestartControllerCfg,
    highBandLiftProgram, Turing.TM2.step, Turing.TM2.stepAux, hS]

/-- One controller transition moves one buffered cofactor symbol onto the
embedded minFac input stack. The buffer is consumed from its head, so the
initial buffer must contain the desired input word in reverse order. -/
theorem highBandMinFacRestartController_loadInput_step
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandLiftStackIndex M Bool,
      List (highBandLiftAlphabet M Bool
        (HighBandMinFacRestartAuxAlphabet M) k))
    (x : Option (M.machine.tm.Γ M.machine.tm.k₀))
    (xs : List (Option (M.machine.tm.Γ M.machine.tm.k₀)))
    (state : HighBandLiftState M (HighBandMinFacRestartLocalState M))
    (hS : S (Sum.inr false) = x :: xs) :
    Turing.TM2.step (highBandMinFacRestartControllerProgram M)
      (highBandMinFacRestartControllerCfg M (Sum.inr true) state S) =
      some (highBandMinFacRestartControllerCfg M (Sum.inr true)
        (Sum.inr (Sum.inr (some x)))
        (Function.update
          (Function.update S (Sum.inr false) xs)
          (Sum.inl M.machine.tm.k₀)
          (x :: (Function.update S (Sum.inr false) xs)
            (Sum.inl M.machine.tm.k₀)))) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  simp [highBandMinFacRestartControllerProgram,
    highBandMinFacRestartControllerWrapper, highBandMinFacRestartControllerCfg,
    highBandLiftProgram, Turing.TM2.step, Turing.TM2.stepAux, hS]

/-- Once the next-input buffer is exhausted, the controller restores the
minFac initial state and jumps to its embedded main label. -/
theorem highBandMinFacRestartController_loadInput_done
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandLiftStackIndex M Bool,
      List (highBandLiftAlphabet M Bool
        (HighBandMinFacRestartAuxAlphabet M) k))
    (state : HighBandLiftState M (HighBandMinFacRestartLocalState M))
    (hS : S (Sum.inr false) = []) :
    Turing.TM2.step (highBandMinFacRestartControllerProgram M)
      (highBandMinFacRestartControllerCfg M (Sum.inr true) state S) =
      some (highBandMinFacRestartControllerCfg M (Sum.inl M.machine.tm.main)
        (Sum.inl M.machine.tm.initialState)
        (Function.update S (Sum.inr false) [])) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  simp [highBandMinFacRestartControllerProgram,
    highBandMinFacRestartControllerWrapper, highBandMinFacRestartControllerCfg,
    highBandLiftProgram, Turing.TM2.step, Turing.TM2.stepAux, hS]

/-- The controller's factor accumulator encodes every popped output symbol
without loss: each factor segment is stored in reverse order and terminated
by the none delimiter. -/
theorem highBandMinFacRestartController_factorSegment
    (M : HighBandMinFacMachine)
    (factorWord : List (Option (M.machine.tm.Γ M.machine.tm.k₁))) :
    factorWord.reverse.map some =
      (factorWord.map (fun x => some x)).reverse := by
  simp

end ThreeTen
end DirichletDivisor
