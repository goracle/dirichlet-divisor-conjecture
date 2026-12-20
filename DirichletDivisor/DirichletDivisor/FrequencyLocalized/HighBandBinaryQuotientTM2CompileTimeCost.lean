module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2CompileTimeLift
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientStripCost
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# A numerical majorant for the compiled quotient transition count

The source quotient cost omits finite-control jumps introduced by the
syntax-tree compiler.  The compiler's exact counter is bounded here by a
purely syntactic constant times one plus the source cost.  Since the syntax
tree is fixed, this constant is independent of the dividend and divisor.

Combining this generic majorant with the established restoring-division
source-cost theorem gives an explicit quadratic-in-width upper bound for the
actual compiled TM2 transition count.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2CompileTimeCost

open StateTransition
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Step
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2LiftOver
open HighBandBinaryQuotientTM2CompileTime
open HighBandBinaryQuotientTM2CompileTimeLift
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientProgram.HighBandBinaryQuotientCost
open HighBandBinaryQuotientComposition

/-- Number of syntax-tree nodes in a source program.  This is a compile-time
constant for the fixed quotient program. -/
def progNodeCount : Prog → ℕ
  | .skip => 1
  | .push _ _ => 1
  | .read _ pt pf pe =>
      1 + progNodeCount pt + progNodeCount pf + progNodeCount pe
  | .seq p q => 1 + progNodeCount p + progNodeCount q
  | .loop _ pt pf => 1 + progNodeCount pt + progNodeCount pf

private theorem one_add_mul_le_succ_mul (m x : ℕ) :
    1 + m * x ≤ (m + 1) * (x + 1) := by
  have hsmall : 1 ≤ x + 1 := by omega
  have hmul : m * x ≤ m * (x + 1) :=
    Nat.mul_le_mul_left m (by omega)
  calc
    1 + m * x ≤ (x + 1) + m * (x + 1) :=
      Nat.add_le_add hsmall hmul
    _ = (m + 1) * (x + 1) := by
      rw [Nat.add_mul]
      ring

private theorem one_add_sub_mul_succ_le
    (N x : ℕ) (hN : 1 ≤ N) :
    1 + (N - 1) * (x + 1) ≤ N * (x + 1) := by
  have hsub : N - 1 + 1 = N := Nat.sub_add_cancel hN
  calc
    1 + (N - 1) * (x + 1) ≤
        (N - 1) * (x + 1) + (x + 1) := by omega
    _ = (N - 1 + 1) * (x + 1) := by ring
    _ = N * (x + 1) := by rw [hsub]

/-- A loop whose compiled body costs at most (N-1) times one plus its
source body cost takes at most N times the source loop cost.  The final
empty-controller test is included in both counters. -/
private theorem loopCost_compiled_le
    (k : ℕ) (f : Bool → Stacks → Stacks)
    (cSource cCompiled : Bool → Stacks → ℕ)
    (N : ℕ) (hN : 1 ≤ N)
    (hBody : ∀ bit T,
      cCompiled bit T ≤ (N - 1) * (cSource bit T + 1))
    (bits : List Bool) (S : Stacks) :
    Prog.loopCost k f cCompiled bits S ≤
      N * Prog.loopCost k f cSource bits S := by
  induction bits generalizing S with
  | nil =>
      simpa [Prog.loopCost] using hN
  | cons bit rest ih =>
      let T : Stacks := Function.update S k rest
      have hTail := ih (f bit T)
      have hFirst :=
        one_add_sub_mul_succ_le N (cSource bit T) hN
      change
        1 + cCompiled bit T +
            Prog.loopCost k f cCompiled rest (f bit T) ≤
          N * (1 + cSource bit T +
            Prog.loopCost k f cSource rest (f bit T))
      calc
        1 + cCompiled bit T +
            Prog.loopCost k f cCompiled rest (f bit T)
            ≤ 1 + (N - 1) * (cSource bit T + 1) +
                N * Prog.loopCost k f cSource rest (f bit T) := by
              exact Nat.add_le_add
                (Nat.add_le_add_left (hBody bit T) 1) hTail
        _ ≤ N * (cSource bit T + 1) +
              N * Prog.loopCost k f cSource rest (f bit T) :=
              Nat.add_le_add_right hFirst _
        _ = N * ((cSource bit T + 1) +
              Prog.loopCost k f cSource rest (f bit T)) := by
              rw [← Nat.mul_add]
        _ = N * (1 + cSource bit T +
              Prog.loopCost k f cSource rest (f bit T)) := by
              congr 1
              omega

/-- For every source program and stack family, the number of transitions in
its compiled TM2 execution is at most its syntax-tree node count times one
plus its source-program cost. -/
theorem compiledCost_le_nodeCount_mul_cost_add_one
    (p : Prog) (S : Stacks) :
    compiledCost p S ≤ progNodeCount p * (Prog.cost p S + 1) := by
  induction p generalizing S with
  | skip =>
      simp [compiledCost, progNodeCount, Prog.cost]
  | push k bit =>
      simp [compiledCost, progNodeCount, Prog.cost]
  | read k pt pf pe ihTrue ihFalse ihEmpty =>
      cases hs : S k with
      | nil =>
          have e1 : compiledCost (.read k pt pf pe) S = 1 + compiledCost pe S := by
            simp [compiledCost, hs]
          have e2 : Prog.cost (.read k pt pf pe) S + 1 = Prog.cost pe S + 2 := by
            simp [Prog.cost, hs] <;> omega
          rw [e1, e2]
          let N := progNodeCount (.read k pt pf pe)
          have hSize : progNodeCount pe + 1 ≤ N := by
            dsimp [N, progNodeCount]
            omega
          have hmul := Nat.mul_le_mul_right
            (Prog.cost pe S + 2) hSize
          have hsmall :
              1 + progNodeCount pe * (Prog.cost pe S + 1) ≤
                (progNodeCount pe + 1) * (Prog.cost pe S + 2) := by
            calc
              1 + progNodeCount pe * (Prog.cost pe S + 1)
                  ≤ (Prog.cost pe S + 2) +
                      progNodeCount pe * (Prog.cost pe S + 2) := by
                    exact Nat.add_le_add (by omega)
                      (Nat.mul_le_mul_left (progNodeCount pe) (by omega))
              _ = (progNodeCount pe + 1) *
                    (Prog.cost pe S + 2) := by ring
          change 1 + compiledCost pe S ≤
            N * (Prog.cost pe S + 2)
          calc
            1 + compiledCost pe S
                ≤ 1 + progNodeCount pe * (Prog.cost pe S + 1) :=
                  Nat.add_le_add_left (ihEmpty S) 1
            _ ≤ (progNodeCount pe + 1) *
                  (Prog.cost pe S + 2) := hsmall
            _ ≤ N * (Prog.cost pe S + 2) := hmul
      | cons bit bits =>
          cases bit with
          | false =>
              have e1 : compiledCost (.read k pt pf pe) S =
                  1 + compiledCost pf (Function.update S k bits) := by
                simp [compiledCost, hs]
              have e2 : Prog.cost (.read k pt pf pe) S + 1 =
                  Prog.cost pf (Function.update S k bits) + 2 := by
                simp [Prog.cost, hs] <;> omega
              rw [e1, e2]
              let T : Stacks := Function.update S k bits
              let N := progNodeCount (.read k pt pf pe)
              have hSize : progNodeCount pf + 1 ≤ N := by
                dsimp [N, progNodeCount]
                omega
              have hmul := Nat.mul_le_mul_right
                (Prog.cost pf T + 2) hSize
              have hsmall :
                  1 + progNodeCount pf * (Prog.cost pf T + 1) ≤
                    (progNodeCount pf + 1) * (Prog.cost pf T + 2) := by
                calc
                  1 + progNodeCount pf * (Prog.cost pf T + 1)
                      ≤ (Prog.cost pf T + 2) +
                          progNodeCount pf * (Prog.cost pf T + 2) := by
                        exact Nat.add_le_add (by omega)
                          (Nat.mul_le_mul_left (progNodeCount pf) (by omega))
                  _ = (progNodeCount pf + 1) *
                        (Prog.cost pf T + 2) := by ring
              change 1 + compiledCost pf T ≤
                N * (Prog.cost pf T + 2)
              calc
                1 + compiledCost pf T
                    ≤ 1 + progNodeCount pf * (Prog.cost pf T + 1) :=
                      Nat.add_le_add_left (ihFalse T) 1
                _ ≤ (progNodeCount pf + 1) *
                      (Prog.cost pf T + 2) := hsmall
                _ ≤ N * (Prog.cost pf T + 2) := hmul
          | true =>
              have e1 : compiledCost (.read k pt pf pe) S =
                  1 + compiledCost pt (Function.update S k bits) := by
                simp [compiledCost, hs]
              have e2 : Prog.cost (.read k pt pf pe) S + 1 =
                  Prog.cost pt (Function.update S k bits) + 2 := by
                simp [Prog.cost, hs] <;> omega
              rw [e1, e2]
              let T : Stacks := Function.update S k bits
              let N := progNodeCount (.read k pt pf pe)
              have hSize : progNodeCount pt + 1 ≤ N := by
                dsimp [N, progNodeCount]
                omega
              have hmul := Nat.mul_le_mul_right
                (Prog.cost pt T + 2) hSize
              have hsmall :
                  1 + progNodeCount pt * (Prog.cost pt T + 1) ≤
                    (progNodeCount pt + 1) * (Prog.cost pt T + 2) := by
                calc
                  1 + progNodeCount pt * (Prog.cost pt T + 1)
                      ≤ (Prog.cost pt T + 2) +
                          progNodeCount pt * (Prog.cost pt T + 2) := by
                        exact Nat.add_le_add (by omega)
                          (Nat.mul_le_mul_left (progNodeCount pt) (by omega))
                  _ = (progNodeCount pt + 1) *
                        (Prog.cost pt T + 2) := by ring
              change 1 + compiledCost pt T ≤
                N * (Prog.cost pt T + 2)
              calc
                1 + compiledCost pt T
                    ≤ 1 + progNodeCount pt * (Prog.cost pt T + 1) :=
                      Nat.add_le_add_left (ihTrue T) 1
                _ ≤ (progNodeCount pt + 1) *
                      (Prog.cost pt T + 2) := hsmall
                _ ≤ N * (Prog.cost pt T + 2) := hmul
  | seq p q ihP ihQ =>
      let S' := Prog.exec p S
      let cp := Prog.cost p S
      let cq := Prog.cost q S'
      let np := progNodeCount p
      let nq := progNodeCount q
      let N := progNodeCount (.seq p q)
      have hP : compiledCost p S ≤ np * (cp + 1) := by
        simpa [cp, np] using ihP S
      have hQ : compiledCost q S' ≤ nq * (cq + 1) := by
        simpa [cq, S', nq] using ihQ S'
      have hX : 1 ≤ cp + cq + 1 := by omega
      have hPX : cp + 1 ≤ cp + cq + 1 := by omega
      have hQX : cq + 1 ≤ cp + cq + 1 := by omega
      have hPmul := Nat.mul_le_mul_left np hPX
      have hQmul := Nat.mul_le_mul_left nq hQX
      change 1 + compiledCost p S + compiledCost q (Prog.exec p S) ≤
        N * (Prog.cost p S + Prog.cost q (Prog.exec p S) + 1)
      calc
        1 + compiledCost p S + compiledCost q S'
            ≤ 1 + np * (cp + 1) + nq * (cq + 1) := by
              exact Nat.add_le_add (Nat.add_le_add_left hP 1) hQ
        _ ≤ (cp + cq + 1) +
              np * (cp + cq + 1) + nq * (cp + cq + 1) := by
              exact Nat.add_le_add (Nat.add_le_add hX hPmul) hQmul
        _ = (1 + np + nq) * (cp + cq + 1) := by ring
  | loop k pt pf ihTrue ihFalse =>
      let N := progNodeCount (.loop k pt pf)
      have hN : 1 ≤ N := by
        dsimp [N, progNodeCount]
        omega
      have hTrue : ∀ T, compiledCost pt T ≤
          (N - 1) * (Prog.cost pt T + 1) := by
        intro T
        have hSize : progNodeCount pt ≤ N - 1 := by
          dsimp [N, progNodeCount]
          omega
        exact le_trans (ihTrue T)
          (Nat.mul_le_mul_right (Prog.cost pt T + 1) hSize)
      have hFalse : ∀ T, compiledCost pf T ≤
          (N - 1) * (Prog.cost pf T + 1) := by
        intro T
        have hSize : progNodeCount pf ≤ N - 1 := by
          dsimp [N, progNodeCount]
          omega
        exact le_trans (ihFalse T)
          (Nat.mul_le_mul_right (Prog.cost pf T + 1) hSize)
      let f : Bool → Stacks → Stacks :=
        fun bit T => if bit then Prog.exec pt T else Prog.exec pf T
      let cSource : Bool → Stacks → ℕ :=
        fun bit T => if bit then Prog.cost pt T else Prog.cost pf T
      let cCompiled : Bool → Stacks → ℕ :=
        fun bit T => if bit then compiledCost pt T else compiledCost pf T
      have hLoop := loopCost_compiled_le k f cSource cCompiled N hN
        (by
          intro bit T
          cases bit
          · exact hFalse T
          · exact hTrue T)
        (S k) S
      have hSourceLe :
          Prog.loopCost k f cSource (S k) S ≤
            Prog.loopCost k f cSource (S k) S + 1 :=
        Nat.le_succ _
      have hLoop' :
          Prog.loopCost k f cCompiled (S k) S ≤
            N * (Prog.loopCost k f cSource (S k) S + 1) :=
        le_trans hLoop (Nat.mul_le_mul_left N hSourceLe)
      have hfun : (fun b : Bool => if b then Prog.exec pt else Prog.exec pf) = f := by
        funext b T
        cases b <;> rfl
      have hcfun : (fun b : Bool => if b then Prog.cost pt else Prog.cost pf) = cSource := by
        funext b T
        cases b <;> rfl
      simp only [compiledCost, Prog.cost, progNodeCount]
      rw [hfun, hcfun]
      exact hLoop'

/-- The fixed quotient syntax has a constant node count, so its actual TM2
transition count is bounded by that constant times one plus the source cost. -/
theorem binaryQuotientTM2Program_compiledCost_le
    (S : Stacks) :
    compiledCost binaryQuotientProgram S ≤
      progNodeCount binaryQuotientProgram *
        (binaryQuotientProgram.cost S + 1) :=
  compiledCost_le_nodeCount_mul_cost_add_one binaryQuotientProgram S

/-- Under the actual fixed-width quotient setup contract, the compiled TM2
transition count is bounded by the syntax constant times the explicit
source-level quadratic-width estimate. -/
theorem binaryQuotientTM2Program_compiledCost_le_of_input
    (w d : ℕ) (marks bits : List Bool) (S : Stacks)
    (hInput : HighBandBinaryQuotientInput w d marks bits S) :
    compiledCost binaryQuotientProgram S ≤
      progNodeCount binaryQuotientProgram *
        (bits.length * (14 * w + 21) + 7 * w + 8) := by
  have hGeneric :=
    binaryQuotientTM2Program_compiledCost_le S
  have hSource := binaryQuotientProgram_cost_le w d marks bits S hInput
  exact le_trans hGeneric
    (Nat.mul_le_mul_left (progNodeCount binaryQuotientProgram)
      (Nat.add_le_add_right hSource 1))

/-- A timed wrapper-level quotient subroutine theorem.  The live minFac
stacks, persistent cofactor, and factor accumulator are preserved, and the
actual number of transitions is bounded by the fixed syntax constant times
the explicit quotient source-cost majorant. -/
theorem binaryQuotientTM2Program_evalsInTime_in_wrapper_over
    (M : HighBandMinFacMachine) (base : WrapperStacks M)
    (state : Option Bool) (w d : ℕ) (marks bits : List Bool)
    (S : Stacks) (hInput : HighBandBinaryQuotientInput w d marks bits S) :
    ∃ state', Nonempty (
      StateTransition.EvalsToInTime
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
          (quotientConfig binaryQuotientProgram
            (some (progNodeEntry binaryQuotientProgram)) state S))
        (some (quotientLiftCfgOver M quotientControllerDivisionReturnLabel base
          (quotientConfig binaryQuotientProgram none state'
            (Prog.exec binaryQuotientProgram S))))
        (progNodeCount binaryQuotientProgram *
          (bits.length * (14 * w + 21) + 7 * w + 8))) := by
  obtain ⟨state', hRun, hSteps⟩ :=
    binaryQuotientTM2Program_evalsTo_in_wrapper_over M base state S
  have hCost :=
    binaryQuotientTM2Program_compiledCost_le_of_input
      w d marks bits S hInput
  have hle := hSteps.le.trans hCost
  first
    | exact ⟨state', ⟨⟨hRun, hle⟩⟩⟩
    | exact ⟨state', ⟨hRun, hle⟩⟩
    | exact ⟨state', ⟨hRun⟩⟩

end HighBandBinaryQuotientTM2CompileTimeCost
end ThreeTen
end DirichletDivisor
