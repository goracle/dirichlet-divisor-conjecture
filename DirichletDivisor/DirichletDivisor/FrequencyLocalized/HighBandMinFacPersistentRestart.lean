module

public import DirichletDivisor.FrequencyLocalized.HighBandMinFacRestartController

@[expose] public section

/-!
# Persistent-cofactor restart controller

This is the next fixed-table layer after the factor-buffer controller. Its
initial two passes copy the original binary cofactor to a persistent wrapper
stack while restoring the original input stack byte-for-byte:

* copy pass: pop the embedded minFac input onto a scratch stack;
* restore pass: pop scratch, pushing each symbol both back onto the minFac
  input and onto the persistent-cofactor stack.

The later factor-save and next-input-load loops are the same finite actions
as before. In particular, the persistent cofactor stack is not the temporary
next-input buffer: the quotient routine can read the preserved dividend
without depending on the minFac input/output stacks being distinct.

This module supplies the finite table and local one-step equations. It does
not yet implement the bit-serial quotient computation or the terminal test.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Four wrapper stacks: next cofactor, factor accumulator, persistent
original cofactor, and temporary copy stack. -/
abbrev HighBandMinFacPersistentAuxAlphabet (M : HighBandMinFacMachine) :
    Bool × Bool → Type
  | (false, false) => Option (M.machine.tm.Γ M.machine.tm.k₀)
  | (false, true) => Option (Option (M.machine.tm.Γ M.machine.tm.k₁))
  | (true, false) => Option (M.machine.tm.Γ M.machine.tm.k₀)
  | (true, true) => Option (M.machine.tm.Γ M.machine.tm.k₀)

/-- Local state carries either the last popped minFac-output symbol or the
last popped input/cofactor symbol. -/
abbrev HighBandMinFacPersistentLocalState (M : HighBandMinFacMachine) :=
  Sum (Option (Option (M.machine.tm.Γ M.machine.tm.k₁)))
    (Option (Option (M.machine.tm.Γ M.machine.tm.k₀)))

/-- The four wrapper phases: initial copy, copy restoration, factor save,
and next-input load. -/
def highBandMinFacPersistentWrapper (M : HighBandMinFacMachine) :
    Bool × Bool →
      Turing.TM2.Stmt
        (highBandLiftAlphabet M (Bool × Bool)
          (HighBandMinFacPersistentAuxAlphabet M))
        (HighBandLiftLabel M (Bool × Bool))
        (HighBandLiftState M (HighBandMinFacPersistentLocalState M))
  | (false, false) =>
      Turing.TM2.Stmt.pop (Sum.inl M.machine.tm.k₀)
        (fun _ head => Sum.inr (Sum.inr head))
        (Turing.TM2.Stmt.branch
          (fun s =>
            match s with
            | Sum.inr (.inr (.some _)) => true
            | _ => false)
          (Turing.TM2.Stmt.push (Sum.inr (true, true))
            (fun s =>
              match s with
              | Sum.inr (.inr (.some x)) => x
              | _ => none)
            (Turing.TM2.Stmt.goto (fun _ => Sum.inr (false, false))))
          (Turing.TM2.Stmt.goto (fun _ => Sum.inr (false, true))))
  | (false, true) =>
      Turing.TM2.Stmt.pop (Sum.inr (true, true))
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
            (Turing.TM2.Stmt.push (Sum.inr (true, false))
              (fun s =>
                match s with
                | Sum.inr (.inr (.some x)) => x
                | _ => none)
              (Turing.TM2.Stmt.goto (fun _ => Sum.inr (false, true)))))
          (Turing.TM2.Stmt.load
            (fun _ => Sum.inl M.machine.tm.initialState)
            (Turing.TM2.Stmt.goto (fun _ => Sum.inl M.machine.tm.main))))
  | (true, false) =>
      Turing.TM2.Stmt.pop (Sum.inl M.machine.tm.k₁)
        (fun _ head => Sum.inr (Sum.inl head))
        (Turing.TM2.Stmt.branch
          (fun s =>
            match s with
            | Sum.inr (.inl (.some _)) => true
            | _ => false)
          (Turing.TM2.Stmt.push (Sum.inr (false, true))
            (fun s =>
              match s with
              | Sum.inr (.inl (.some x)) => some x
              | _ => none)
            (Turing.TM2.Stmt.goto (fun _ => Sum.inr (true, false))))
          (Turing.TM2.Stmt.push (Sum.inr (false, true))
            (fun _ => none)
            (Turing.TM2.Stmt.goto (fun _ => Sum.inr (true, true)))))
  | (true, true) =>
      Turing.TM2.Stmt.pop (Sum.inr (false, false))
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
            (Turing.TM2.Stmt.goto (fun _ => Sum.inr (true, true))))
          (Turing.TM2.Stmt.load
            (fun _ => Sum.inl M.machine.tm.initialState)
            (Turing.TM2.Stmt.goto (fun _ => Sum.inl M.machine.tm.main))))

/-- One fixed table: original minFac code plus four wrapper phases. -/
def highBandMinFacPersistentProgram (M : HighBandMinFacMachine) :
    HighBandLiftLabel M (Bool × Bool) →
      Turing.TM2.Stmt
        (highBandLiftAlphabet M (Bool × Bool)
          (HighBandMinFacPersistentAuxAlphabet M))
        (HighBandLiftLabel M (Bool × Bool))
        (HighBandLiftState M (HighBandMinFacPersistentLocalState M)) :=
  highBandLiftProgram M (Bool × Bool)
    (HighBandMinFacPersistentAuxAlphabet M)
    (Bool × Bool) (HighBandMinFacPersistentLocalState M) (true, false)
    (highBandMinFacPersistentWrapper M)

/-- The persistent-cofactor controller as a genuine finite-alphabet TM2.
Its external input is the embedded minFac input stack and its external
output is the factor accumulator. -/
noncomputable def highBandMinFacPersistentFinTM2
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
  letI : Fintype (HighBandMinFacPersistentLocalState M) := inferInstance
  letI : Fintype (Bool × Bool) := inferInstance
  letI : Fintype (HighBandLiftStackIndex M (Bool × Bool)) := inferInstance
  letI : Fintype (HighBandLiftLabel M (Bool × Bool)) := inferInstance
  letI : Fintype
      (HighBandLiftState M (HighBandMinFacPersistentLocalState M)) :=
    inferInstance
  exact
    { K := HighBandLiftStackIndex M (Bool × Bool)
      kDecidableEq := inferInstance
      kFin := inferInstance
      k₀ := Sum.inl M.machine.tm.k₀
      k₁ := Sum.inr (false, true)
      Γ := highBandLiftAlphabet M (Bool × Bool)
        (HighBandMinFacPersistentAuxAlphabet M)
      Λ := HighBandLiftLabel M (Bool × Bool)
      main := Sum.inr (false, false)
      ΛFin := inferInstance
      σ := HighBandLiftState M (HighBandMinFacPersistentLocalState M)
      initialState := Sum.inr (Sum.inr none)
      σFin := inferInstance
      Γk₀Fin := inferInstance
      m := highBandMinFacPersistentProgram M }

/-- Every stack alphabet of the persistent restart machine is finite. -/
theorem highBandMinFacPersistent_finiteAlphabets
    (M : HighBandMinFacMachine) :
    ∀ k, Finite ((highBandMinFacPersistentFinTM2 M).Γ k) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  letI : Fintype M.machine.tm.K := M.machine.tm.kFin
  letI : Fintype (M.machine.tm.Γ M.machine.tm.k₀) :=
    M.machine.tm.Γk₀Fin
  letI : Finite (M.machine.tm.Γ M.machine.tm.k₁) :=
    M.finiteAlphabets M.machine.tm.k₁
  letI : Fintype (M.machine.tm.Γ M.machine.tm.k₁) :=
    Fintype.ofFinite (M.machine.tm.Γ M.machine.tm.k₁)
  exact highBandLift_finiteAlphabets M (Bool × Bool)
    (HighBandMinFacPersistentAuxAlphabet M) (by
      intro i
      cases i with
      | mk a b =>
        cases a <;> cases b <;>
          simp [HighBandMinFacPersistentAuxAlphabet] <;> infer_instance)

/-- A configuration for the persistent restart machine at a specified
lifted label, local state, and stack family. -/
def highBandMinFacPersistentCfg (M : HighBandMinFacMachine)
    (label : HighBandLiftLabel M (Bool × Bool))
    (state : HighBandLiftState M (HighBandMinFacPersistentLocalState M))
    (stackData :
      ∀ k : HighBandLiftStackIndex M (Bool × Bool),
        List (highBandLiftAlphabet M (Bool × Bool)
          (HighBandMinFacPersistentAuxAlphabet M) k)) :
    Turing.TM2.Cfg
      (highBandLiftAlphabet M (Bool × Bool)
        (HighBandMinFacPersistentAuxAlphabet M))
      (HighBandLiftLabel M (Bool × Bool))
      (HighBandLiftState M (HighBandMinFacPersistentLocalState M)) where
  l := some label
  var := state
  stk := stackData

/-- Copy-pass step: move one original input symbol to the scratch stack. -/
theorem highBandMinFacPersistent_copyInput_step
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandLiftStackIndex M (Bool × Bool),
      List (highBandLiftAlphabet M (Bool × Bool)
        (HighBandMinFacPersistentAuxAlphabet M) k))
    (x : Option (M.machine.tm.Γ M.machine.tm.k₀))
    (xs : List (Option (M.machine.tm.Γ M.machine.tm.k₀)))
    (state : HighBandLiftState M (HighBandMinFacPersistentLocalState M))
    (hS : S (Sum.inl M.machine.tm.k₀) = x :: xs) :
    Turing.TM2.step (highBandMinFacPersistentProgram M)
      (highBandMinFacPersistentCfg M (Sum.inr (false, false)) state S) =
      some (highBandMinFacPersistentCfg M (Sum.inr (false, false))
        (Sum.inr (Sum.inr (some x)))
        (Function.update
          (Function.update S (Sum.inl M.machine.tm.k₀) xs)
          (Sum.inr (true, true))
          (x :: (Function.update S (Sum.inl M.machine.tm.k₀) xs)
            (Sum.inr (true, true))))) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  simp [highBandMinFacPersistentProgram, highBandMinFacPersistentWrapper,
    highBandMinFacPersistentCfg, highBandLiftProgram, Turing.TM2.step, hS]

/-- Copy-pass completion: an empty input stack advances to the restoration
phase without changing any other stack. -/
theorem highBandMinFacPersistent_copyInput_done
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandLiftStackIndex M (Bool × Bool),
      List (highBandLiftAlphabet M (Bool × Bool)
        (HighBandMinFacPersistentAuxAlphabet M) k))
    (state : HighBandLiftState M (HighBandMinFacPersistentLocalState M))
    (hS : S (Sum.inl M.machine.tm.k₀) = []) :
    Turing.TM2.step (highBandMinFacPersistentProgram M)
      (highBandMinFacPersistentCfg M (Sum.inr (false, false)) state S) =
      some (highBandMinFacPersistentCfg M (Sum.inr (false, true))
        (Sum.inr (Sum.inr none))
        (Function.update S (Sum.inl M.machine.tm.k₀) [])) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  simp [highBandMinFacPersistentProgram, highBandMinFacPersistentWrapper,
    highBandMinFacPersistentCfg, highBandLiftProgram, Turing.TM2.step, hS]

/-- Restoration step: move one scratch symbol to both the original minFac
input stack and the persistent-cofactor stack. -/
theorem highBandMinFacPersistent_restoreInput_step
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandLiftStackIndex M (Bool × Bool),
      List (highBandLiftAlphabet M (Bool × Bool)
        (HighBandMinFacPersistentAuxAlphabet M) k))
    (x : Option (M.machine.tm.Γ M.machine.tm.k₀))
    (xs : List (Option (M.machine.tm.Γ M.machine.tm.k₀)))
    (state : HighBandLiftState M (HighBandMinFacPersistentLocalState M))
    (hS : S (Sum.inr (true, true)) = x :: xs) :
    Turing.TM2.step (highBandMinFacPersistentProgram M)
      (highBandMinFacPersistentCfg M (Sum.inr (false, true)) state S) =
      some (highBandMinFacPersistentCfg M (Sum.inr (false, true))
        (Sum.inr (Sum.inr (some x)))
        (Function.update
          (Function.update
            (Function.update S (Sum.inr (true, true)) xs)
            (Sum.inl M.machine.tm.k₀)
            (x :: (Function.update S (Sum.inr (true, true)) xs)
              (Sum.inl M.machine.tm.k₀)))
          (Sum.inr (true, false))
          (x :: (Function.update
            (Function.update S (Sum.inr (true, true)) xs)
            (Sum.inl M.machine.tm.k₀)
            (x :: (Function.update S (Sum.inr (true, true)) xs)
              (Sum.inl M.machine.tm.k₀)))
            (Sum.inr (true, false))))) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  simp [highBandMinFacPersistentProgram, highBandMinFacPersistentWrapper,
    highBandMinFacPersistentCfg, highBandLiftProgram, Turing.TM2.step, hS]

/-- Once scratch is empty, restore the original minFac state and enter its
main label. At that point the original input and persistent-cofactor stacks
contain the same binary word (the list-level invariant is established by
the copy/restore transition equations). -/
theorem highBandMinFacPersistent_restoreInput_done
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandLiftStackIndex M (Bool × Bool),
      List (highBandLiftAlphabet M (Bool × Bool)
        (HighBandMinFacPersistentAuxAlphabet M) k))
    (state : HighBandLiftState M (HighBandMinFacPersistentLocalState M))
    (hS : S (Sum.inr (true, true)) = []) :
    Turing.TM2.step (highBandMinFacPersistentProgram M)
      (highBandMinFacPersistentCfg M (Sum.inr (false, true)) state S) =
      some (highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
        (Sum.inl M.machine.tm.initialState)
        (Function.update S (Sum.inr (true, true)) [])) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  simp [highBandMinFacPersistentProgram, highBandMinFacPersistentWrapper,
    highBandMinFacPersistentCfg, highBandLiftProgram, Turing.TM2.step, hS]

/-- Factor-save step: copy one returned output symbol to the delimited
factor accumulator. -/
theorem highBandMinFacPersistent_saveFactor_step
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandLiftStackIndex M (Bool × Bool),
      List (highBandLiftAlphabet M (Bool × Bool)
        (HighBandMinFacPersistentAuxAlphabet M) k))
    (x : Option (M.machine.tm.Γ M.machine.tm.k₁))
    (xs : List (Option (M.machine.tm.Γ M.machine.tm.k₁)))
    (state : HighBandLiftState M (HighBandMinFacPersistentLocalState M))
    (hS : S (Sum.inl M.machine.tm.k₁) = x :: xs) :
    Turing.TM2.step (highBandMinFacPersistentProgram M)
      (highBandMinFacPersistentCfg M (Sum.inr (true, false)) state S) =
      some (highBandMinFacPersistentCfg M (Sum.inr (true, false))
        (Sum.inr (Sum.inl (some x)))
        (Function.update
          (Function.update S (Sum.inl M.machine.tm.k₁) xs)
          (Sum.inr (false, true))
          (some x :: (Function.update S (Sum.inl M.machine.tm.k₁) xs)
            (Sum.inr (false, true))))) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  simp [highBandMinFacPersistentProgram, highBandMinFacPersistentWrapper,
    highBandMinFacPersistentCfg, highBandLiftProgram, Turing.TM2.step, hS]

/-- An empty minFac output is followed by one delimiter and then the
next-input phase. -/
theorem highBandMinFacPersistent_saveFactor_done
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandLiftStackIndex M (Bool × Bool),
      List (highBandLiftAlphabet M (Bool × Bool)
        (HighBandMinFacPersistentAuxAlphabet M) k))
    (state : HighBandLiftState M (HighBandMinFacPersistentLocalState M))
    (hS : S (Sum.inl M.machine.tm.k₁) = []) :
    Turing.TM2.step (highBandMinFacPersistentProgram M)
      (highBandMinFacPersistentCfg M (Sum.inr (true, false)) state S) =
      some (highBandMinFacPersistentCfg M (Sum.inr (true, true))
        (Sum.inr (Sum.inl none))
        (Function.update
          (Function.update S (Sum.inl M.machine.tm.k₁) [])
          (Sum.inr (false, true))
          (none :: (Function.update S (Sum.inl M.machine.tm.k₁) [])
            (Sum.inr (false, true))))) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  simp [highBandMinFacPersistentProgram, highBandMinFacPersistentWrapper,
    highBandMinFacPersistentCfg, highBandLiftProgram, Turing.TM2.step, hS]

/-- Next-input step: move one symbol from the precomputed quotient buffer
onto the embedded minFac input stack. -/
theorem highBandMinFacPersistent_loadInput_step
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandLiftStackIndex M (Bool × Bool),
      List (highBandLiftAlphabet M (Bool × Bool)
        (HighBandMinFacPersistentAuxAlphabet M) k))
    (x : Option (M.machine.tm.Γ M.machine.tm.k₀))
    (xs : List (Option (M.machine.tm.Γ M.machine.tm.k₀)))
    (state : HighBandLiftState M (HighBandMinFacPersistentLocalState M))
    (hS : S (Sum.inr (false, false)) = x :: xs) :
    Turing.TM2.step (highBandMinFacPersistentProgram M)
      (highBandMinFacPersistentCfg M (Sum.inr (true, true)) state S) =
      some (highBandMinFacPersistentCfg M (Sum.inr (true, true))
        (Sum.inr (Sum.inr (some x)))
        (Function.update
          (Function.update S (Sum.inr (false, false)) xs)
          (Sum.inl M.machine.tm.k₀)
          (x :: (Function.update S (Sum.inr (false, false)) xs)
            (Sum.inl M.machine.tm.k₀)))) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  simp [highBandMinFacPersistentProgram, highBandMinFacPersistentWrapper,
    highBandMinFacPersistentCfg, highBandLiftProgram, Turing.TM2.step, hS]

/-- When the next-input buffer is empty, restore the minFac initial state
and restart its original main label. -/
theorem highBandMinFacPersistent_loadInput_done
    (M : HighBandMinFacMachine)
    (S : ∀ k : HighBandLiftStackIndex M (Bool × Bool),
      List (highBandLiftAlphabet M (Bool × Bool)
        (HighBandMinFacPersistentAuxAlphabet M) k))
    (state : HighBandLiftState M (HighBandMinFacPersistentLocalState M))
    (hS : S (Sum.inr (false, false)) = []) :
    Turing.TM2.step (highBandMinFacPersistentProgram M)
      (highBandMinFacPersistentCfg M (Sum.inr (true, true)) state S) =
      some (highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
        (Sum.inl M.machine.tm.initialState)
        (Function.update S (Sum.inr (false, false)) [])) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  simp [highBandMinFacPersistentProgram, highBandMinFacPersistentWrapper,
    highBandMinFacPersistentCfg, highBandLiftProgram, Turing.TM2.step, hS]

/-- The scratch/restore procedure preserves the binary word, at the
list level: reversing twice recovers the exact original sequence. -/
theorem highBandMinFacPersistent_copy_restore_word
    (word : List α) :
    word.reverse.reverse = word := by
  exact List.reverse_reverse word

end ThreeTen
end DirichletDivisor
