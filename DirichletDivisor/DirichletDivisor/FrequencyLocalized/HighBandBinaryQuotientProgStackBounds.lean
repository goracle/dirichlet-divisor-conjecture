module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2SourceInvariant
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientStripCost

@[expose] public section

/-!
# Stack-growth bounds for the source quotient program

The source cost counts every push, read, and loop iteration. Consequently,
under the loop well-formedness invariant, no individual stack can grow by
more than the total source cost. This turns the exact cleanup-loop timers
into uniform bounds from the fixed-width quotient input contract.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientProgStackBounds

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientProgram.HighBandBinaryQuotientCost
open HighBandBinaryQuotientTM2SourceInvariant
open HighBandBinaryQuotientComposition

/-- Popping the head of a stack cannot increase the length of any stack
entry, including the popped stack itself. -/
private theorem update_pop_stack_length_le
    (S : Stacks) (k i : ℕ) (bit : Bool) (bits : List Bool)
    (hPop : S k = bit :: bits) :
    (Function.update S k bits i).length ≤ (S i).length := by
  by_cases hik : i = k
  · subst i
    simp [Function.update, hPop]
  · simp [Function.update_of_ne hik]

/-- Length growth across a source controller loop is bounded by the sum of
its body costs. The controller itself is never modified by a branch body. -/
private theorem loopExec_stack_length_le
    (k i : ℕ) (f : Bool → Stacks → Stacks)
    (c : Bool → Stacks → ℕ)
    (hPreserve : ∀ b T, f b T k = T k)
    (hBody : ∀ b T, (f b T i).length ≤ (T i).length + c b T) :
    ∀ (bits : List Bool) (S : Stacks), bits = S k →
      (Prog.loopExec k f bits S i).length ≤
        (S i).length + Prog.loopCost k f c bits S := by
  intro bits
  induction bits with
  | nil =>
      intro S hbits
      simp [Prog.loopExec, Prog.loopCost]
  | cons bit bits ih =>
      intro S hbits
      let T : Stacks := Function.update S k bits
      have hPop : S k = bit :: bits := hbits.symm
      have hTail : bits = (f bit T) k := by
        rw [hPreserve]
        simp [T, Function.update]
      have hUpdate :
          (T i).length ≤ (S i).length := by
        exact update_pop_stack_length_le S k i bit bits hPop
      have hRest := ih (f bit T) hTail
      change
        (Prog.loopExec k f bits (f bit (Function.update S k bits)) i).length ≤
          (S i).length +
            (1 + c bit (Function.update S k bits) +
              Prog.loopCost k f c bits
                (f bit (Function.update S k bits)))
      calc
        (Prog.loopExec k f bits (f bit (Function.update S k bits)) i).length
            ≤ (f bit T i).length + Prog.loopCost k f c bits (f bit T) :=
              hRest
        _ ≤ (T i).length + c bit T +
              Prog.loopCost k f c bits (f bit T) :=
          Nat.add_le_add_right (hBody bit T) _
        _ ≤ (S i).length + c bit T +
              Prog.loopCost k f c bits (f bit T) := by
          omega
        _ ≤ (S i).length +
              (1 + c bit T + Prog.loopCost k f c bits (f bit T)) := by
          omega

/-- **General source stack-growth bound.** For a well-formed source program,
the length of any stack after execution is at most its initial length plus
the source-program cost. Reads and loop-controller pops can only decrease
stack length; every possible increase is charged to a push instruction. -/
theorem exec_stack_length_le_add_cost
    (p : Prog) :
    ∀ (S : Stacks) (i : ℕ), p.WF = true →
      (Prog.exec p S i).length ≤ (S i).length + p.cost S := by
  induction p with
  | skip =>
      intro S i hWF
      simp [Prog.exec, Prog.cost]
  | push k bit =>
      intro S i hWF
      by_cases hik : i = k
      · subst i
        simp [Prog.exec, Prog.cost, Function.update]
      · simp [Prog.exec, Prog.cost, Function.update_of_ne hik] <;> omega
  | read k pt pf pe ihT ihF ihE =>
      intro S i hWF
      have hWF' := hWF
      simp only [Prog.WF, Bool.and_eq_true] at hWF'
      rcases hWF' with ⟨⟨hptWF, hpfWF⟩, hpeWF⟩
      cases hStack : S k with
      | nil =>
          have hBranch := ihE S i hpeWF
          have hBound :
              (Prog.exec pe S i).length ≤
                (S i).length + (1 + Prog.cost pe S) := by
            exact le_trans hBranch (by omega)
          simpa [Prog.exec, Prog.cost, hStack] using hBound
      | cons bit bits =>
          let T : Stacks := Function.update S k bits
          have hPop :
              (T i).length ≤ (S i).length := by
            exact update_pop_stack_length_le S k i bit bits hStack
          cases bit with
          | false =>
              have hBranch := ihF T i hpfWF
              have hBound :
                  (Prog.exec pf T i).length ≤
                    (S i).length + (1 + Prog.cost pf T) := by
                calc
                  (Prog.exec pf T i).length
                      ≤ (T i).length + Prog.cost pf T := hBranch
                  _ ≤ (S i).length + Prog.cost pf T :=
                    Nat.add_le_add_right hPop _
                  _ ≤ (S i).length + (1 + Prog.cost pf T) := by omega
              simpa [Prog.exec, Prog.cost, hStack, T] using hBound
          | true =>
              have hBranch := ihT T i hptWF
              have hBound :
                  (Prog.exec pt T i).length ≤
                    (S i).length + (1 + Prog.cost pt T) := by
                calc
                  (Prog.exec pt T i).length
                      ≤ (T i).length + Prog.cost pt T := hBranch
                  _ ≤ (S i).length + Prog.cost pt T :=
                    Nat.add_le_add_right hPop _
                  _ ≤ (S i).length + (1 + Prog.cost pt T) := by omega
              simpa [Prog.exec, Prog.cost, hStack, T] using hBound
  | seq p q ihP ihQ =>
      intro S i hWF
      have hWF' := hWF
      simp only [Prog.WF, Bool.and_eq_true] at hWF'
      rcases hWF' with ⟨hpWF, hqWF⟩
      let T : Stacks := Prog.exec p S
      have hP := ihP S i hpWF
      have hQ := ihQ T i hqWF
      change (Prog.exec q (Prog.exec p S) i).length ≤
        (S i).length + (p.cost S + q.cost (Prog.exec p S))
      calc
        (Prog.exec q (Prog.exec p S) i).length
            ≤ (T i).length + q.cost T := by
              simpa [T] using hQ
        _ ≤ (S i).length + (p.cost S + q.cost (Prog.exec p S)) := by
          have hT : (T i).length ≤ (S i).length + p.cost S := hP
          have hc : q.cost T = q.cost (Prog.exec p S) := rfl
          omega
  | loop k pt pf ihT ihF =>
      intro S i hWF
      have hWF' := hWF
      simp [Prog.WF] at hWF'
      rcases hWF' with ⟨⟨⟨hUsesT, hUsesF⟩, hTWF⟩, hFWF⟩
      have hPreserve :
          ∀ (b : Bool) (T : Stacks),
            (if b = true then Prog.exec pt else Prog.exec pf) T k = T k := by
        intro b T
        cases b with
        | false =>
            simpa using exec_stack_eq_of_not_uses pf k T hUsesF
        | true =>
            simpa using exec_stack_eq_of_not_uses pt k T hUsesT
      have hBody :
          ∀ (b : Bool) (T : Stacks),
            ((if b = true then Prog.exec pt else Prog.exec pf) T i).length ≤
              (T i).length +
                (if b = true then Prog.cost pt else Prog.cost pf) T := by
        intro b T
        cases b with
        | false =>
            simpa using ihF T i hFWF
        | true =>
            simpa using ihT T i hTWF
      have hLoop :=
        loopExec_stack_length_le k i
          (fun b => if b = true then Prog.exec pt else Prog.exec pf)
          (fun b => if b = true then Prog.cost pt else Prog.cost pf)
          hPreserve hBody (S k) S rfl
      first
        | exact hLoop
        | simpa [Prog.exec, Prog.cost] using hLoop

/-- For the fixed quotient syntax, every output/work stack is bounded by its
initial length plus the explicit quadratic-in-width source-cost majorant. -/
theorem binaryQuotientProgram_stack_length_le
    (w d : ℕ) (marks bits : List Bool) (S : Stacks)
    (hInput : HighBandBinaryQuotientInput w d marks bits S)
    (i : Fin nStacks) :
    (binaryQuotientProgram.exec S i.val).length ≤
      (S i.val).length +
        bits.length * (14 * w + 21) + 7 * w + 7 := by
  have hGrowth :=
    exec_stack_length_le_add_cost binaryQuotientProgram S i.val
      binaryQuotientProgram_WF
  have hCost :=
    binaryQuotientProgram_cost_le w d marks bits S hInput
  exact hGrowth.trans (by omega)

end HighBandBinaryQuotientProgStackBounds
end ThreeTen
end DirichletDivisor
