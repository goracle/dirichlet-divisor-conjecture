module

public import DirichletDivisor.FrequencyLocalized.HighBandMachineContract

@[expose] public section

/-!
# A finite-table lifting for the high-band minimum-factor subroutine

This module isolates the control-table part of the repeated-minimum-factor
wrapper. It embeds every stack of the fixed Nat.minFac TM2 machine into a
larger stack family, embeds its labels and internal states into disjoint sums,
and redirects every original halt instruction to one wrapper continuation.

The original stacks use Option-wrapped alphabets in the lifted machine:
none is reserved as a harmless total value when a lifted instruction is
evaluated outside the embedded subroutine state, while every symbol actually
written by the subroutine is stored as some symbol. Wrapper stacks retain
their own alphabets. The lifted subroutine therefore has one fixed finite
control table; the wrapper continuation can save the output, update the
cofactor, and jump back to the embedded main label.

This is the structural table transformation only. The wrapper statements,
their bit-serial quotient routine, and the global execution-time theorem are
separate obligations; this file does not claim to construct a complete
factorization machine.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Stack indices of the combined machine: original minFac stacks on the
left, wrapper-owned stacks on the right. -/
abbrev HighBandLiftStackIndex (M : HighBandMinFacMachine) (W : Type) :=
  Sum M.machine.tm.K W

/-- Alphabet of a lifted stack. Original minFac alphabets are wrapped in
Option; wrapper stacks keep their prescribed alphabets. -/
abbrev highBandLiftAlphabet (M : HighBandMinFacMachine)
    (W : Type) (WΓ : W → Type) :
    HighBandLiftStackIndex M W → Type
  | .inl k => Option (M.machine.tm.Γ k)
  | .inr w => WΓ w

/-- Label type of the combined control table. -/
abbrev HighBandLiftLabel (M : HighBandMinFacMachine) (WL : Type) :=
  Sum M.machine.tm.Λ WL

/-- Internal-state type of the combined control table. -/
abbrev HighBandLiftState (M : HighBandMinFacMachine) (WS : Type) :=
  Sum M.machine.tm.σ WS

/-- Lift one minFac statement into the combined machine.

The halt leaf is replaced by a jump to Sum.inr resumeLabel. This lets the
outer wrapper resume after an ordinary minFac return instead of terminating
the combined machine. -/
def highBandLiftStmt (M : HighBandMinFacMachine)
    (W : Type) (WΓ : W → Type) (WL : Type) (WS : Type)
    (resumeLabel : WL) :
    Turing.TM2.Stmt M.machine.tm.Γ M.machine.tm.Λ M.machine.tm.σ →
      Turing.TM2.Stmt (highBandLiftAlphabet M W WΓ)
        (HighBandLiftLabel M WL) (HighBandLiftState M WS)
  | .push k f q =>
      .push (Sum.inl k)
        (fun s => match s with
          | Sum.inl v =>
              (some (f v) :
                highBandLiftAlphabet M W WΓ (Sum.inl k))
          | Sum.inr _ =>
              (none : highBandLiftAlphabet M W WΓ (Sum.inl k)))
        (highBandLiftStmt M W WΓ WL WS resumeLabel q)
  | .peek k f q =>
      .peek (Sum.inl k)
        (fun s head => match s with
          | Sum.inl v => Sum.inl (f v (Option.join head))
          | Sum.inr w => Sum.inr w)
        (highBandLiftStmt M W WΓ WL WS resumeLabel q)
  | .pop k f q =>
      .pop (Sum.inl k)
        (fun s head => match s with
          | Sum.inl v => Sum.inl (f v (Option.join head))
          | Sum.inr w => Sum.inr w)
        (highBandLiftStmt M W WΓ WL WS resumeLabel q)
  | .load f q =>
      .load (fun s => match s with
        | Sum.inl v => Sum.inl (f v)
        | Sum.inr w => Sum.inr w)
        (highBandLiftStmt M W WΓ WL WS resumeLabel q)
  | .branch f qt qf =>
      .branch (fun s => match s with
        | Sum.inl v => f v
        | Sum.inr _ => false)
        (highBandLiftStmt M W WΓ WL WS resumeLabel qt)
        (highBandLiftStmt M W WΓ WL WS resumeLabel qf)
  | .goto f =>
      .goto (fun s => match s with
        | Sum.inl v => Sum.inl (f v)
        | Sum.inr _ => Sum.inr resumeLabel)
  | .halt =>
      .goto (fun _ => Sum.inr resumeLabel)

/-- The combined transition table. Every original minFac label is mapped
through highBandLiftStmt; wrapper labels are supplied by one fixed wrapper
program. In particular, the original subroutine is not re-created at each
loop iteration. -/
def highBandLiftProgram (M : HighBandMinFacMachine)
    (W : Type) (WΓ : W → Type) (WL : Type) (WS : Type)
    (resumeLabel : WL)
    (wrapper : WL →
      Turing.TM2.Stmt (highBandLiftAlphabet M W WΓ)
        (HighBandLiftLabel M WL) (HighBandLiftState M WS)) :
    HighBandLiftLabel M WL →
      Turing.TM2.Stmt (highBandLiftAlphabet M W WΓ)
        (HighBandLiftLabel M WL) (HighBandLiftState M WS)
  | Sum.inl label =>
      highBandLiftStmt M W WΓ WL WS resumeLabel (M.machine.tm.m label)
  | Sum.inr label => wrapper label

/-- Bundle the lifted transition table as one finite TM2 machine. The
input and output stacks are wrapper-owned stacks; the wrapper is responsible
for copying the external binary input onto the embedded minFac input stack
and for eventually writing its complete output to the designated wrapper
output stack. -/
def highBandLiftFinTM2 (M : HighBandMinFacMachine)
    (W : Type) [DecidableEq W] [Fintype W]
    (WΓ : W → Type)
    (inputStack outputStack : W)
    [Fintype (WΓ inputStack)]
    (WL : Type) [Fintype WL]
    (WS : Type) [Fintype WS]
    (wrapperMain resumeLabel : WL) (wrapperInitial : WS)
    (wrapper :
      WL →
      Turing.TM2.Stmt (highBandLiftAlphabet M W WΓ)
        (HighBandLiftLabel M WL) (HighBandLiftState M WS)) :
    Turing.FinTM2 := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  letI : Fintype M.machine.tm.K := M.machine.tm.kFin
  letI : Fintype M.machine.tm.Λ := M.machine.tm.ΛFin
  letI : Fintype M.machine.tm.σ := M.machine.tm.σFin
  letI : Fintype (HighBandLiftStackIndex M W) := inferInstance
  letI : Fintype (HighBandLiftLabel M WL) := inferInstance
  letI : Fintype (HighBandLiftState M WS) := inferInstance
  letI : Fintype (highBandLiftAlphabet M W WΓ (Sum.inr inputStack)) := by
    change Fintype (WΓ inputStack)
    infer_instance
  exact
    { K := HighBandLiftStackIndex M W
      kDecidableEq := inferInstance
      kFin := inferInstance
      k₀ := Sum.inr inputStack
      k₁ := Sum.inr outputStack
      Γ := highBandLiftAlphabet M W WΓ
      Λ := HighBandLiftLabel M WL
      main := Sum.inr wrapperMain
      ΛFin := inferInstance
      σ := HighBandLiftState M WS
      initialState := Sum.inr wrapperInitial
      σFin := inferInstance
      Γk₀Fin := inferInstance
      m := highBandLiftProgram M W WΓ WL WS resumeLabel wrapper }

/-- The disjoint-sum lift preserves the all-stacks finite-alphabet property
of the single-call machine, provided the wrapper alphabets are finite. -/
theorem highBandLift_finiteAlphabets (M : HighBandMinFacMachine)
    (W : Type) (WΓ : W → Type)
    (hWΓ : ∀ w, Finite (WΓ w)) :
    ∀ k : HighBandLiftStackIndex M W,
      Finite (highBandLiftAlphabet M W WΓ k) := by
  intro k
  cases k with
  | inl k =>
      exact (Option.finite_iff).2 (M.finiteAlphabets k)
  | inr w =>
      exact hWΓ w

/-- Embed a stack family into the lifted stack family, storing each original
symbol as some symbol and leaving wrapper stacks empty. -/
def highBandLiftStacks (M : HighBandMinFacMachine)
    (W : Type) (WΓ : W → Type)
    (S : ∀ k : M.machine.tm.K, List (M.machine.tm.Γ k)) :
    ∀ k : HighBandLiftStackIndex M W,
      List (highBandLiftAlphabet M W WΓ k)
  | Sum.inl k => (S k).map some
  | Sum.inr _ => []

/-- Embed a minFac configuration into the lifted configuration space.
A subroutine halt becomes the wrapper continuation label; a nonterminal
label remains on the embedded minFac side. -/
def highBandLiftCfg (M : HighBandMinFacMachine)
    (W : Type) (WΓ : W → Type) (WL : Type) (WS : Type)
    (resumeLabel : WL)
    (c : Turing.TM2.Cfg M.machine.tm.Γ M.machine.tm.Λ M.machine.tm.σ) :
    Turing.TM2.Cfg (highBandLiftAlphabet M W WΓ)
      (HighBandLiftLabel M WL) (HighBandLiftState M WS) where
  l := match c.l with
    | none => some (Sum.inr resumeLabel)
    | some label => some (Sum.inl label)
  var := Sum.inl c.var
  stk := highBandLiftStacks M W WΓ c.stk

/-- Lifting stacks commutes with updating an original stack, when
the update is mapped pointwise into the Option-wrapped alphabet. -/
theorem highBandLiftStacks_update (M : HighBandMinFacMachine)
    (W : Type) [DecidableEq W] (WΓ : W → Type)
    (S : ∀ k : M.machine.tm.K, List (M.machine.tm.Γ k))
    (k : M.machine.tm.K) (xs : List (M.machine.tm.Γ k)) :
    Function.update (highBandLiftStacks M W WΓ S) (Sum.inl k)
        (xs.map some) =
      highBandLiftStacks M W WΓ (Function.update S k xs) := by
  funext j
  cases j with
  | inl j =>
      by_cases h : j = k
      · subst j
        simp [highBandLiftStacks, Function.update]
      · simp [highBandLiftStacks, Function.update, h]
  | inr w =>
      simp [highBandLiftStacks, Function.update]

/-- One complete TM2 statement of the minFac program, when started in
the embedded subroutine state and with the original stacks embedded, has
exactly the lifted configuration obtained by applying the embedding to the
original statement result. In particular, an original halt becomes the
wrapper continuation rather than a halt of the combined machine. -/
theorem highBandLiftStmt_stepAux (M : HighBandMinFacMachine)
    (W : Type) [DecidableEq W] (WΓ : W → Type) (WL : Type) (WS : Type)
    (resumeLabel : WL)
    (q : Turing.TM2.Stmt M.machine.tm.Γ M.machine.tm.Λ M.machine.tm.σ)
    (s : M.machine.tm.σ)
    (S : ∀ k : M.machine.tm.K, List (M.machine.tm.Γ k)) :
    Turing.TM2.stepAux
        (highBandLiftStmt M W WΓ WL WS resumeLabel q)
        (Sum.inl s)
        (highBandLiftStacks M W WΓ S) =
      highBandLiftCfg M W WΓ WL WS resumeLabel
        (Turing.TM2.stepAux q s S) := by
  induction q generalizing s S with
  | push k f q ih =>
      simp only [highBandLiftStmt.eq_1, Turing.TM2.stepAux.eq_1]
      change Turing.TM2.stepAux
          (highBandLiftStmt M W WΓ WL WS resumeLabel q) (Sum.inl s)
          (Function.update (highBandLiftStacks M W WΓ S) (Sum.inl k)
            (List.map some (f s :: S k))) =
        highBandLiftCfg M W WΓ WL WS resumeLabel
          (Turing.TM2.stepAux q s (Function.update S k (f s :: S k)))
      have hstacks := highBandLiftStacks_update
        (M := M) (W := W) (WΓ := WΓ) (S := S) (k := k)
        (xs := f s :: S k)
      rw [hstacks]
      exact ih s (Function.update S k (f s :: S k))
  | peek k f q ih =>
      simp only [highBandLiftStmt.eq_2, Turing.TM2.stepAux.eq_2]
      have hhead :
          Option.join ((highBandLiftStacks M W WΓ S (Sum.inl k)).head?) =
            (S k).head? := by
        change Option.join (((S k).map some).head?) = (S k).head?
        cases S k <;> rfl
      rw [hhead]
      exact ih (f s (S k).head?) S
  | pop k f q ih =>
      simp only [highBandLiftStmt.eq_3, Turing.TM2.stepAux.eq_3]
      have hhead :
          Option.join ((highBandLiftStacks M W WΓ S (Sum.inl k)).head?) =
            (S k).head? := by
        change Option.join (((S k).map some).head?) = (S k).head?
        cases S k <;> rfl
      have htail :
          (highBandLiftStacks M W WΓ S (Sum.inl k)).tail =
            (S k).tail.map some := by
        change ((S k).map some).tail = (S k).tail.map some
        simp
      rw [hhead, htail]
      have hstacks := highBandLiftStacks_update
        (M := M) (W := W) (WΓ := WΓ) (S := S) (k := k)
        (xs := (S k).tail)
      rw [hstacks]
      exact ih (f s (S k).head?) (Function.update S k (S k).tail)
  | load f q ih =>
      simp only [highBandLiftStmt.eq_4, Turing.TM2.stepAux.eq_4]
      exact ih (f s) S
  | branch f qt qf iht ihf =>
      simp only [highBandLiftStmt.eq_5, Turing.TM2.stepAux.eq_5]
      cases hf : f s <;> simp [iht, ihf]
  | goto f =>
      simp [highBandLiftStmt.eq_6, Turing.TM2.stepAux.eq_6,
        highBandLiftCfg]
  | halt =>
      simp [highBandLiftStmt.eq_7, Turing.TM2.stepAux.eq_7,
        highBandLiftCfg]

/-- One actual machine step of the embedded minFac program is exactly
the lifted image of the corresponding original TM2 step. This upgrades the
statement-level correspondence above to the machine's configuration-level
transition relation. -/
theorem highBandLift_step_original (M : HighBandMinFacMachine)
    (W : Type) [DecidableEq W] (WΓ : W → Type) (WL : Type) (WS : Type)
    (resumeLabel : WL)
    (wrapper : WL →
      Turing.TM2.Stmt (highBandLiftAlphabet M W WΓ)
        (HighBandLiftLabel M WL) (HighBandLiftState M WS))
    (c : Turing.TM2.Cfg M.machine.tm.Γ M.machine.tm.Λ M.machine.tm.σ)
    (label : M.machine.tm.Λ)
    (hc : c.l = some label) :
    Turing.TM2.step
        (highBandLiftProgram M W WΓ WL WS resumeLabel wrapper)
        (highBandLiftCfg M W WΓ WL WS resumeLabel c) =
      some (highBandLiftCfg M W WΓ WL WS resumeLabel
        (Turing.TM2.stepAux (M.machine.tm.m label) c.var c.stk)) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  letI : DecidableEq (HighBandLiftStackIndex M W) := inferInstance
  cases c with
  | mk l s S =>
      cases l with
      | none =>
          simp at hc
      | some label' =>
          cases hc
          change some (Turing.TM2.stepAux
              (highBandLiftProgram M W WΓ WL WS resumeLabel wrapper
                (Sum.inl label))
              (Sum.inl s) (highBandLiftStacks M W WΓ S)) =
            some (highBandLiftCfg M W WΓ WL WS resumeLabel
              (Turing.TM2.stepAux (M.machine.tm.m label) s S))
          change some (Turing.TM2.stepAux
              (highBandLiftStmt M W WΓ WL WS resumeLabel
                (M.machine.tm.m label))
              (Sum.inl s) (highBandLiftStacks M W WΓ S)) =
            some (highBandLiftCfg M W WΓ WL WS resumeLabel
              (Turing.TM2.stepAux (M.machine.tm.m label) s S))
          exact congrArg some
            (highBandLiftStmt_stepAux M W WΓ WL WS resumeLabel
              (M.machine.tm.m label) s S)

/-- At the return boundary, the lifted original program has redirected
control to the wrapper continuation while retaining the original terminal
internal state. -/
@[simp] theorem highBandLift_haltConfig_label (M : HighBandMinFacMachine)
    (W : Type) (WΓ : W → Type) (WL : Type) (WS : Type)
    (resumeLabel : WL) (n : ℕ) :
    (highBandLiftCfg M W WΓ WL WS resumeLabel
      (highBandMinFacHaltConfig M n)).l = some (Sum.inr resumeLabel) :=
  rfl

@[simp] theorem highBandLift_haltConfig_state (M : HighBandMinFacMachine)
    (W : Type) (WΓ : W → Type) (WL : Type) (WS : Type)
    (resumeLabel : WL) (n : ℕ) :
    (highBandLiftCfg M W WΓ WL WS resumeLabel
      (highBandMinFacHaltConfig M n)).var =
        Sum.inl M.machine.tm.initialState :=
  rfl

/-- The first transition after a minFac return is exactly the
wrapper continuation's statement, started with the original machine's
terminal state and all lifted stacks. In particular the wrapper gets direct
access to the factor still on the embedded output stack. -/
theorem highBandLift_step_at_return (M : HighBandMinFacMachine)
    (W : Type) [DecidableEq W] (WΓ : W → Type) (WL : Type) (WS : Type)
    (resumeLabel : WL)
    (wrapper : WL →
      Turing.TM2.Stmt (highBandLiftAlphabet M W WΓ)
        (HighBandLiftLabel M WL) (HighBandLiftState M WS))
    (n : ℕ) :
    Turing.TM2.step
        (highBandLiftProgram M W WΓ WL WS resumeLabel wrapper)
        (highBandLiftCfg M W WΓ WL WS resumeLabel
          (highBandMinFacHaltConfig M n)) =
      some (Turing.TM2.stepAux (wrapper resumeLabel)
        (Sum.inl M.machine.tm.initialState)
        (highBandLiftStacks M W WΓ (highBandMinFacHaltConfig M n).stk)) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  letI : DecidableEq (HighBandLiftStackIndex M W) := inferInstance
  rfl

/-- The result stack at the return boundary still contains the exact
minimum-factor encoding, now stored in the Option-wrapped alphabet. -/
theorem highBandLift_haltConfig_output_stack (M : HighBandMinFacMachine)
    (W : Type) (WΓ : W → Type) (WL : Type) (WS : Type)
    (resumeLabel : WL) (n : ℕ) :
    (highBandLiftCfg M W WΓ WL WS resumeLabel
      (highBandMinFacHaltConfig M n)).stk (Sum.inl M.machine.tm.k₁) =
        (highBandMinFacOutput M n).map some := by
  change ((highBandMinFacHaltConfig M n).stk M.machine.tm.k₁).map some =
    (highBandMinFacOutput M n).map some
  rw [highBand_minFac_halt_output_stack]

/-- Every non-output stack of the minFac subroutine is empty at the wrapper
continuation boundary. -/
theorem highBandLift_haltConfig_other_stack_empty (M : HighBandMinFacMachine)
    (W : Type) (WΓ : W → Type) (WL : Type) (WS : Type)
    (resumeLabel : WL) (n : ℕ)
    (k : M.machine.tm.K) (hk : k ≠ M.machine.tm.k₁) :
    (highBandLiftCfg M W WΓ WL WS resumeLabel
      (highBandMinFacHaltConfig M n)).stk (Sum.inl k) = [] := by
  change ((highBandMinFacHaltConfig M n).stk k).map some = []
  rw [highBand_minFac_halt_other_stack_empty M n k hk]
  rfl

/-- Wrapper-owned stacks are untouched by a minFac invocation. -/
@[simp] theorem highBandLift_haltConfig_wrapper_stack_empty
    (M : HighBandMinFacMachine) (W : Type) (WΓ : W → Type)
    (WL : Type) (WS : Type) (resumeLabel : WL) (n : ℕ) (w : W) :
    (highBandLiftCfg M W WΓ WL WS resumeLabel
      (highBandMinFacHaltConfig M n)).stk (Sum.inr w) = [] :=
  rfl

@[simp] theorem highBandLiftStmt_halt (M : HighBandMinFacMachine)
    (W : Type) (WΓ : W → Type) (WL : Type) (WS : Type)
    (resumeLabel : WL) :
    highBandLiftStmt M W WΓ WL WS resumeLabel
      (Turing.TM2.Stmt.halt :
        Turing.TM2.Stmt M.machine.tm.Γ M.machine.tm.Λ M.machine.tm.σ) =
      Turing.TM2.Stmt.goto (fun _ : HighBandLiftState M WS =>
        Sum.inr resumeLabel) := rfl

@[simp] theorem highBandLiftProgram_original (M : HighBandMinFacMachine)
    (W : Type) (WΓ : W → Type) (WL : Type) (WS : Type)
    (resumeLabel : WL)
    (wrapper : WL →
      Turing.TM2.Stmt (highBandLiftAlphabet M W WΓ)
        (HighBandLiftLabel M WL) (HighBandLiftState M WS))
    (label : M.machine.tm.Λ) :
    highBandLiftProgram M W WΓ WL WS resumeLabel wrapper (Sum.inl label) =
      highBandLiftStmt M W WΓ WL WS resumeLabel (M.machine.tm.m label) := rfl

@[simp] theorem highBandLiftProgram_wrapper (M : HighBandMinFacMachine)
    (W : Type) (WΓ : W → Type) (WL : Type) (WS : Type)
    (resumeLabel : WL)
    (wrapper : WL →
      Turing.TM2.Stmt (highBandLiftAlphabet M W WΓ)
        (HighBandLiftLabel M WL) (HighBandLiftState M WS))
    (label : WL) :
    highBandLiftProgram M W WΓ WL WS resumeLabel wrapper (Sum.inr label) =
      wrapper label := rfl


/-- **Whole-run lifting.**  A complete execution of the fixed minFac table,
from any original configuration to a halted output configuration, is
simulated by the lifted table with exactly the same number of TM2 steps.
The original final `halt` step is the transition redirected to
`resumeLabel`; it is not an extra step after the original run. -/
theorem highBandLift_iterate_minFac (M : HighBandMinFacMachine)
    (W : Type) [DecidableEq W] (WΓ : W → Type) (WL : Type) (WS : Type)
    (resumeLabel : WL)
    (wrapper : WL →
      Turing.TM2.Stmt (highBandLiftAlphabet M W WΓ)
        (HighBandLiftLabel M WL) (HighBandLiftState M WS))
    (c₀ : Turing.TM2.Cfg M.machine.tm.Γ M.machine.tm.Λ M.machine.tm.σ) :
    ∀ n (c₁ : Turing.TM2.Cfg M.machine.tm.Γ M.machine.tm.Λ M.machine.tm.σ),
      (fun c => c.bind (Turing.TM2.step M.machine.tm.m))^[n] (some c₀) = some c₁ →
      (fun c => c.bind (Turing.TM2.step
        (highBandLiftProgram M W WΓ WL WS resumeLabel wrapper)))^[n]
          (some (highBandLiftCfg M W WΓ WL WS resumeLabel c₀)) =
        some (highBandLiftCfg M W WΓ WL WS resumeLabel c₁) := by
  let lift := highBandLiftCfg M W WΓ WL WS resumeLabel
  let oldNext :
      Option (Turing.TM2.Cfg M.machine.tm.Γ M.machine.tm.Λ M.machine.tm.σ) →
        Option (Turing.TM2.Cfg M.machine.tm.Γ M.machine.tm.Λ M.machine.tm.σ) :=
    fun c => c.bind (Turing.TM2.step M.machine.tm.m)
  let newNext :
      Option (Turing.TM2.Cfg (highBandLiftAlphabet M W WΓ)
        (HighBandLiftLabel M WL) (HighBandLiftState M WS)) →
        Option (Turing.TM2.Cfg (highBandLiftAlphabet M W WΓ)
          (HighBandLiftLabel M WL) (HighBandLiftState M WS)) :=
    fun c => c.bind (Turing.TM2.step
      (highBandLiftProgram M W WΓ WL WS resumeLabel wrapper))
  intro n
  induction n with
  | zero =>
      intro c₁ h
      simp only [Function.iterate_zero_apply] at h ⊢
      cases Option.some.inj h
      rfl
  | succ n ih =>
      intro c₁ h
      change oldNext^[Nat.succ n] (some c₀) = some c₁ at h
      change newNext^[Nat.succ n] (some (lift c₀)) = some (lift c₁)
      rw [Function.iterate_succ_apply'] at h ⊢
      cases hmid : oldNext^[n] (some c₀) with
      | none =>
          simp [oldNext, hmid] at h
      | some cmid =>
          have hOldStep :
              Turing.TM2.step M.machine.tm.m cmid = some c₁ := by
            simpa [oldNext, hmid] using h
          have hprefix : newNext^[n] (some (lift c₀)) = some (lift cmid) :=
            ih cmid hmid
          have hLiftStep : Turing.TM2.step
              (highBandLiftProgram M W WΓ WL WS resumeLabel wrapper)
              (lift cmid) = some (lift c₁) := by
            cases cmid with
            | mk l s S =>
              cases l with
              | none =>
                  simp [Turing.TM2.step] at hOldStep
              | some label =>
                  have hOldCalc :
                      Turing.TM2.step M.machine.tm.m
                          ⟨some label, s, S⟩ =
                        some (Turing.TM2.stepAux (M.machine.tm.m label) s S) := rfl
                  have hEq :
                      Turing.TM2.stepAux (M.machine.tm.m label) s S = c₁ :=
                    Option.some.inj (hOldCalc.symm.trans hOldStep)
                  rw [← hEq]
                  exact highBandLift_step_original M W WΓ WL WS resumeLabel wrapper
                    ⟨some label, s, S⟩ label rfl
          calc
            newNext (newNext^[n] (some (lift c₀))) =
                newNext (some (lift cmid)) := by rw [hprefix]
            _ = some (lift c₁) := by simpa [newNext] using hLiftStep

/-- The actual one-call minFac execution witness lifts into the combined
transition table.  Its original input and output stacks are embedded on the
left summand; at the end the output is available at the wrapper continuation.
The time bound is unchanged. This is a `def` because `EvalsToInTime` is
Type-valued execution-trace data, not a proposition. -/
def highBandLift_minFac_call_in_time (M : HighBandMinFacMachine)
    (W : Type) [DecidableEq W] (WΓ : W → Type) (WL : Type) (WS : Type)
    (resumeLabel : WL)
    (wrapper : WL →
      Turing.TM2.Stmt (highBandLiftAlphabet M W WΓ)
        (HighBandLiftLabel M WL) (HighBandLiftState M WS))
    (n : ℕ) :
    StateTransition.EvalsToInTime
      (Turing.TM2.step (highBandLiftProgram M W WΓ WL WS resumeLabel wrapper))
      (highBandLiftCfg M W WΓ WL WS resumeLabel
        (Turing.initList M.machine.tm
          (List.map M.machine.inputAlphabet.invFun (Computability.encodeNat n))))
      (some (highBandLiftCfg M W WΓ WL WS resumeLabel
        (highBandMinFacHaltConfig M n)))
      (M.machine.time (Computability.encodeNat n).length) := by
  let c₀ := Turing.initList M.machine.tm
    (List.map M.machine.inputAlphabet.invFun (Computability.encodeNat n))
  let c₁ := highBandMinFacHaltConfig M n
  have hRun := highBand_minFac_machine_outputs M n
  change StateTransition.EvalsToInTime
    (Turing.TM2.step M.machine.tm.m) c₀ (some c₁)
    (M.machine.time (Computability.encodeNat n).length) at hRun
  refine ⟨⟨hRun.steps, ?_⟩, hRun.steps_le_m⟩
  exact highBandLift_iterate_minFac M W WΓ WL WS resumeLabel wrapper c₀
    hRun.steps c₁ hRun.evals_in_steps


/-!
## A concrete finite TM2 for one minimum-factor call

The generic lift above can now be instantiated as an actual `FinTM2`.
The designated input and output stacks are the embedded minFac stacks. The
auxiliary stack is unused in this one-call specialization. The only wrapper
continuation resets the control state to the combined machine's initial
state and halts, leaving the subroutine's output stack untouched.
-/

/-- The auxiliary stack alphabet for the one-call lift. -/
abbrev highBandMinFacLiftAuxAlphabet (_ : Unit) := Unit

/-- The wrapper continuation used after the original minFac halt. -/
def highBandMinFacLiftOneCallWrapper (M : HighBandMinFacMachine) :
    Unit →
      Turing.TM2.Stmt
        (highBandLiftAlphabet M Unit highBandMinFacLiftAuxAlphabet)
        (HighBandLiftLabel M Unit)
        (HighBandLiftState M Unit) :=
  fun _ =>
    Turing.TM2.Stmt.load
      (fun _ => Sum.inl M.machine.tm.initialState)
      Turing.TM2.Stmt.halt

/-- The single-call minFac table, with the original input and output stacks
embedded into the left summand and the original halt redirected through one
wrapper continuation. -/
def highBandMinFacLiftOneCallProgram (M : HighBandMinFacMachine) :
    HighBandLiftLabel M Unit →
      Turing.TM2.Stmt
        (highBandLiftAlphabet M Unit highBandMinFacLiftAuxAlphabet)
        (HighBandLiftLabel M Unit)
        (HighBandLiftState M Unit) :=
  highBandLiftProgram M Unit highBandMinFacLiftAuxAlphabet Unit Unit ()
    (highBandMinFacLiftOneCallWrapper M)

/-- A genuine finite-stack TM2 object for one minFac call. Its input and
output stacks are the embedded input and output stacks of the supplied
machine, with each original symbol wrapped in `some`. The wrapper's one
auxiliary stack is reserved for later repeated-call work. -/
def highBandMinFacLiftOneCallFinTM2 (M : HighBandMinFacMachine) :
    Turing.FinTM2 := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  letI : Fintype M.machine.tm.K := M.machine.tm.kFin
  letI : Fintype M.machine.tm.Λ := M.machine.tm.ΛFin
  letI : Fintype M.machine.tm.σ := M.machine.tm.σFin
  letI : Fintype (M.machine.tm.Γ M.machine.tm.k₀) :=
    M.machine.tm.Γk₀Fin
  letI : Fintype (Option (M.machine.tm.Γ M.machine.tm.k₀)) := inferInstance
  letI : DecidableEq (HighBandLiftStackIndex M Unit) := inferInstance
  letI : Fintype (HighBandLiftStackIndex M Unit) := inferInstance
  letI : Fintype (HighBandLiftLabel M Unit) := inferInstance
  letI : Fintype (HighBandLiftState M Unit) := inferInstance
  exact
    { K := HighBandLiftStackIndex M Unit
      kDecidableEq := inferInstance
      kFin := inferInstance
      k₀ := Sum.inl M.machine.tm.k₀
      k₁ := Sum.inl M.machine.tm.k₁
      Γ := highBandLiftAlphabet M Unit highBandMinFacLiftAuxAlphabet
      Λ := HighBandLiftLabel M Unit
      main := Sum.inl M.machine.tm.main
      ΛFin := inferInstance
      σ := HighBandLiftState M Unit
      initialState := Sum.inl M.machine.tm.initialState
      σFin := inferInstance
      Γk₀Fin := inferInstance
      m := highBandMinFacLiftOneCallProgram M }

/-- The binary input to the lifted one-call machine, with every original
input symbol embedded into the option alphabet. -/
def highBandMinFacLiftOneCallInput (M : HighBandMinFacMachine) (n : ℕ) :
    List (Option (M.machine.tm.Γ M.machine.tm.k₀)) :=
  (List.map M.machine.inputAlphabet.invFun (Computability.encodeNat n)).map some

/-- The binary minFac output expected on the lifted one-call output stack. -/
def highBandMinFacLiftOneCallOutput (M : HighBandMinFacMachine) (n : ℕ) :
    List (Option (M.machine.tm.Γ M.machine.tm.k₁)) :=
  (List.map M.machine.outputAlphabet.invFun
    (Computability.encodeNat (Nat.minFac n))).map some


/-- The output encoding for an arbitrary natural-number result, before
applying the computed function. -/
def highBandMinFacLiftOneCallEncodeOutput (M : HighBandMinFacMachine)
    (m : ℕ) : List (Option (M.machine.tm.Γ M.machine.tm.k₁)) :=
  (List.map M.machine.outputAlphabet.invFun
    (Computability.encodeNat m)).map some


/-- Extensionality for TM2 configurations, including their stack family. -/
private theorem highBandTM2Cfg_ext {K : Type*} [DecidableEq K]
    {Γ : K → Type*} {Λ σ : Type*}
    {a b : Turing.TM2.Cfg Γ Λ σ}
    (hl : a.l = b.l) (hv : a.var = b.var)
    (hs : ∀ k, a.stk k = b.stk k) : a = b := by
  cases a with
  | mk al av astk =>
    cases b with
    | mk bl bv bstk =>
      cases hl
      cases hv
      have hstk : astk = bstk := funext hs
      cases hstk
      rfl

/-- Mathlib's `initList` places its argument on the designated input stack.
This holds for an arbitrary decidable-equality instance on the stack index:
it is exactly the `k = tm.k₀` branch of the `dite` in the definition. -/
private theorem highBandInitList_stk_k₀ (tm : Turing.FinTM2)
    (s : List (tm.Γ tm.k₀)) :
    (Turing.initList tm s).stk tm.k₀ = s := by
  first
  | simp [Turing.initList]
  | (unfold Turing.initList; dsimp only; rw [dif_pos rfl] <;> rfl)
  | exact dif_pos rfl

/-- Mathlib's `haltList` places its argument on the designated output stack. -/
private theorem highBandHaltList_stk_k₁ (tm : Turing.FinTM2)
    (s : List (tm.Γ tm.k₁)) :
    (Turing.haltList tm s).stk tm.k₁ = s := by
  first
  | simp [Turing.haltList]
  | (unfold Turing.haltList; dsimp only; rw [dif_pos rfl] <;> rfl)
  | exact dif_pos rfl

/-- The lifted one-call machine starts in exactly the image of the
original minFac machine's canonical input configuration. -/
theorem highBandMinFacLiftOneCall_init_eq (M : HighBandMinFacMachine)
    (n : ℕ) :
    Turing.initList (highBandMinFacLiftOneCallFinTM2 M)
        (highBandMinFacLiftOneCallInput M n) =
      highBandLiftCfg M Unit highBandMinFacLiftAuxAlphabet Unit Unit ()
        (Turing.initList M.machine.tm
          (List.map M.machine.inputAlphabet.invFun (Computability.encodeNat n))) := by
  apply highBandTM2Cfg_ext
  · rfl
  · rfl
  · intro k
    cases k with
    | inl k =>
        by_cases hk : k = M.machine.tm.k₀
        · subst k
          have h1 := highBandInitList_stk_k₀
            (highBandMinFacLiftOneCallFinTM2 M)
            (highBandMinFacLiftOneCallInput M n)
          have h2 := highBandInitList_stk_k₀ M.machine.tm
            (List.map M.machine.inputAlphabet.invFun
              (Computability.encodeNat n))
          refine h1.trans ?_
          change highBandMinFacLiftOneCallInput M n =
            List.map some ((Turing.initList M.machine.tm
              (List.map M.machine.inputAlphabet.invFun
                (Computability.encodeNat n))).stk M.machine.tm.k₀)
          exact congrArg (List.map some) h2.symm
        · simp [Turing.initList, highBandMinFacLiftOneCallFinTM2,
            highBandMinFacLiftOneCallInput, highBandLiftCfg,
            highBandLiftStacks, hk]
    | inr w =>
        simp [Turing.initList, highBandMinFacLiftOneCallFinTM2,
          highBandMinFacLiftOneCallInput, highBandLiftCfg,
          highBandLiftStacks]

/-- The wrapper's return step turns the redirected minFac halt into the
canonical halted configuration of the lifted finite machine. The factor
output is left on the designated output stack. -/
theorem highBandMinFacLiftOneCall_return_step (M : HighBandMinFacMachine)
    (n : ℕ) :
    Turing.TM2.step (highBandMinFacLiftOneCallProgram M)
      (highBandLiftCfg M Unit highBandMinFacLiftAuxAlphabet Unit Unit ()
        (highBandMinFacHaltConfig M n)) =
      some (Turing.haltList (highBandMinFacLiftOneCallFinTM2 M)
        (highBandMinFacLiftOneCallOutput M n)) := by
  change Turing.TM2.step
    (highBandLiftProgram M Unit highBandMinFacLiftAuxAlphabet Unit Unit ()
      (highBandMinFacLiftOneCallWrapper M))
    (highBandLiftCfg M Unit highBandMinFacLiftAuxAlphabet Unit Unit ()
      (highBandMinFacHaltConfig M n)) =
    some (Turing.haltList (highBandMinFacLiftOneCallFinTM2 M)
      (highBandMinFacLiftOneCallOutput M n))
  rw [highBandLift_step_at_return M Unit highBandMinFacLiftAuxAlphabet
    Unit Unit () (highBandMinFacLiftOneCallWrapper M) n]
  apply congrArg some
  apply highBandTM2Cfg_ext
  · rfl
  · rfl
  · intro k
    cases k with
    | inl k =>
        by_cases hk : k = M.machine.tm.k₁
        · subst k
          have h1 := highBandHaltList_stk_k₁
            (highBandMinFacLiftOneCallFinTM2 M)
            (highBandMinFacLiftOneCallOutput M n)
          refine Eq.trans ?_ h1.symm
          change List.map some
              ((highBandMinFacHaltConfig M n).stk M.machine.tm.k₁) =
            highBandMinFacLiftOneCallOutput M n
          exact congrArg (List.map some)
            (highBand_minFac_halt_output_stack M n)
        · simp [Turing.TM2.stepAux, highBandMinFacLiftOneCallWrapper,
            highBandLiftStacks, highBandMinFacHaltConfig,
            Turing.haltList, highBandMinFacLiftOneCallFinTM2, hk]
    | inr w =>
        simp [Turing.TM2.stepAux, highBandMinFacLiftOneCallWrapper,
          highBandLiftStacks, Turing.haltList,
          highBandMinFacLiftOneCallFinTM2]

/-- A single call to the actual finite lifted TM2 computes Nat.minFac.
Its runtime is at most the original minFac runtime plus the one wrapper
return step. -/
def highBandMinFacLiftOneCall_outputs (M : HighBandMinFacMachine)
    (n : ℕ) :
    Turing.TM2OutputsInTime (highBandMinFacLiftOneCallFinTM2 M)
      (highBandMinFacLiftOneCallInput M n)
      (some (highBandMinFacLiftOneCallOutput M n))
      (M.machine.time (Computability.encodeNat n).length + 1) := by
  change StateTransition.EvalsToInTime
    (Turing.TM2.step (highBandMinFacLiftOneCallProgram M))
    (Turing.initList (highBandMinFacLiftOneCallFinTM2 M)
      (highBandMinFacLiftOneCallInput M n))
    (some (Turing.haltList (highBandMinFacLiftOneCallFinTM2 M)
      (highBandMinFacLiftOneCallOutput M n)))
    (M.machine.time (Computability.encodeNat n).length + 1)
  have hRun :
      StateTransition.EvalsToInTime
        (Turing.TM2.step (highBandLiftProgram M Unit
          highBandMinFacLiftAuxAlphabet Unit Unit ()
          (highBandMinFacLiftOneCallWrapper M)))
        (Turing.initList (highBandMinFacLiftOneCallFinTM2 M)
          (highBandMinFacLiftOneCallInput M n))
        (some (highBandLiftCfg M Unit highBandMinFacLiftAuxAlphabet
          Unit Unit () (highBandMinFacHaltConfig M n)))
        (M.machine.time (Computability.encodeNat n).length) := by
    rw [highBandMinFacLiftOneCall_init_eq]
    exact highBandLift_minFac_call_in_time M Unit
      highBandMinFacLiftAuxAlphabet Unit Unit ()
      (highBandMinFacLiftOneCallWrapper M) n
  have hReturn :
      StateTransition.EvalsToInTime
        (Turing.TM2.step (highBandLiftProgram M Unit
          highBandMinFacLiftAuxAlphabet Unit Unit ()
          (highBandMinFacLiftOneCallWrapper M)))
        (highBandLiftCfg M Unit highBandMinFacLiftAuxAlphabet
          Unit Unit () (highBandMinFacHaltConfig M n))
        (some (Turing.haltList (highBandMinFacLiftOneCallFinTM2 M)
          (highBandMinFacLiftOneCallOutput M n))) 1 := by
    refine ⟨⟨1, ?_⟩, Nat.le_refl _⟩
    change (fun c => c.bind (Turing.TM2.step
      (highBandLiftProgram M Unit highBandMinFacLiftAuxAlphabet Unit Unit ()
        (highBandMinFacLiftOneCallWrapper M))))^[1]
      (some (highBandLiftCfg M Unit highBandMinFacLiftAuxAlphabet
        Unit Unit () (highBandMinFacHaltConfig M n))) =
      some (Turing.haltList (highBandMinFacLiftOneCallFinTM2 M)
        (highBandMinFacLiftOneCallOutput M n))
    rw [Function.iterate_succ_apply']
    simp only [Function.iterate_zero_apply, Option.bind_some]
    exact highBandMinFacLiftOneCall_return_step M n
  have hCombined := StateTransition.EvalsToInTime.trans
    (Turing.TM2.step (highBandLiftProgram M Unit
      highBandMinFacLiftAuxAlphabet Unit Unit ()
      (highBandMinFacLiftOneCallWrapper M)))
    (M.machine.time (Computability.encodeNat n).length) 1
    (Turing.initList (highBandMinFacLiftOneCallFinTM2 M)
      (highBandMinFacLiftOneCallInput M n))
    (highBandLiftCfg M Unit highBandMinFacLiftAuxAlphabet
      Unit Unit () (highBandMinFacHaltConfig M n))
    (some (Turing.haltList (highBandMinFacLiftOneCallFinTM2 M)
      (highBandMinFacLiftOneCallOutput M n)))
    hRun hReturn
  simpa [Nat.add_comm, highBandMinFacLiftOneCallProgram] using hCombined


/-- Bundle the lifted finite machine with its exact wrapped binary encodings.
The encoding alphabet is `Option` of the original machine alphabet, and
the encoding maps every bit to `some bit`; this makes the alphabet
equivalences definitional identities and preserves input length. -/
def highBandMinFacLiftOneCallComputableInTime (M : HighBandMinFacMachine) :
    Turing.TM2ComputableInTime
      (fun n => highBandMinFacLiftOneCallInput M n)
      (fun m => highBandMinFacLiftOneCallEncodeOutput M m)
      Nat.minFac where
  tm := highBandMinFacLiftOneCallFinTM2 M
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := fun s => M.machine.time s + 1
  outputsFun := by
    intro n
    change Turing.TM2OutputsInTime
      (highBandMinFacLiftOneCallFinTM2 M)
      (List.map (fun x => x) (highBandMinFacLiftOneCallInput M n))
      (some (List.map (fun x => x)
        (highBandMinFacLiftOneCallEncodeOutput M (Nat.minFac n))))
      (M.machine.time
        (highBandMinFacLiftOneCallInput M n).length + 1)
    have hin : List.map (fun x => x) (highBandMinFacLiftOneCallInput M n) =
        highBandMinFacLiftOneCallInput M n := by simp
    have hout : List.map (fun x => x)
        (highBandMinFacLiftOneCallEncodeOutput M (Nat.minFac n)) =
        highBandMinFacLiftOneCallOutput M n := by
      simp [highBandMinFacLiftOneCallEncodeOutput,
        highBandMinFacLiftOneCallOutput]
    have hlen : (highBandMinFacLiftOneCallInput M n).length =
        (Computability.encodeNat n).length := by
      simp [highBandMinFacLiftOneCallInput]
    have key : ∀ (l : List ((highBandMinFacLiftOneCallFinTM2 M).Γ
          (highBandMinFacLiftOneCallFinTM2 M).k₀))
        (o : List ((highBandMinFacLiftOneCallFinTM2 M).Γ
          (highBandMinFacLiftOneCallFinTM2 M).k₁)) (t : ℕ),
        l = highBandMinFacLiftOneCallInput M n →
        o = highBandMinFacLiftOneCallOutput M n →
        t = M.machine.time (Computability.encodeNat n).length + 1 →
        Turing.TM2OutputsInTime (highBandMinFacLiftOneCallFinTM2 M)
          l (some o) t := by
      intro l o t hl ho ht
      subst hl
      subst ho
      subst ht
      exact highBandMinFacLiftOneCall_outputs M n
    exact key _ _ _ hin hout (by rw [hlen])

/-- Every stack alphabet of the bundled one-call machine is finite. -/
theorem highBandMinFacLiftOneCall_finiteAlphabets
    (M : HighBandMinFacMachine) :
    ∀ k,
      Finite ((highBandMinFacLiftOneCallFinTM2 M).Γ k) := by
  letI : DecidableEq M.machine.tm.K := M.machine.tm.kDecidableEq
  letI : Fintype M.machine.tm.K := M.machine.tm.kFin
  exact highBandLift_finiteAlphabets M Unit
    highBandMinFacLiftAuxAlphabet (fun _ => inferInstance)


/-- Wrapping each input symbol in `some` does not change the binary input
length seen by the lifted one-call machine. -/
@[simp] theorem highBandMinFacLiftOneCallInput_length
    (M : HighBandMinFacMachine) (n : ℕ) :
    (highBandMinFacLiftOneCallInput M n).length =
      (Computability.encodeNat n).length := by
  simp [highBandMinFacLiftOneCallInput]

/-- Wrapping each output symbol in `some` preserves its encoded length. -/
@[simp] theorem highBandMinFacLiftOneCallEncodeOutput_length
    (M : HighBandMinFacMachine) (m : ℕ) :
    (highBandMinFacLiftOneCallEncodeOutput M m).length =
      (Computability.encodeNat m).length := by
  simp [highBandMinFacLiftOneCallEncodeOutput]

/-- The extra return transition preserves the subexponential bit-time
property of the original fixed minFac machine. -/
theorem highBandMinFacLiftOneCall_time_subexponential
    (M : HighBandMinFacMachine)
    (hM : HighBandMinFacSubexponential M) :
    HighBandSubexponentialBitTime
      (highBandMinFacLiftOneCallComputableInTime M).time := by
  change HighBandSubexponentialBitTime
    (fun s => M.machine.time s + 1)
  change HighBandSubexponentialBitTime M.machine.time at hM
  intro k hk
  obtain ⟨C, hC⟩ := hM k hk
  refine ⟨C + 1, ?_⟩
  intro n
  have hp0 : 0 < (2 : ℕ) ^ (n / k) := Nat.pow_pos (by omega)
  have hp : 1 ≤ 2 ^ (n / k) := by omega
  calc
    M.machine.time n + 1 ≤ C * 2 ^ (n / k) + 1 :=
      Nat.add_le_add_right (hC n) 1
    _ ≤ C * 2 ^ (n / k) + 2 ^ (n / k) :=
      Nat.add_le_add_left hp _
    _ = (C + 1) * 2 ^ (n / k) := by ring

end ThreeTen
end DirichletDivisor
