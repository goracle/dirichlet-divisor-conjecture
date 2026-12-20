module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2CompileTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientStripCost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Numeric majorant for the compiled quotient time

`compiledCost p S ≤ progSize p * (Prog.cost p S + 1)`: the compiler's exact transition count is at
most the syntax-tree size times the source cost (plus one).  Combined with the exact `EvalsTo`
step-count witness this gives a polynomial-in-source-cost TM2 time bound for the compiled program.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2CompileTime

open StateTransition
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Step
open HighBandBinaryQuotientTM2CompileContext
open HighBandBinaryQuotientTM2SourceInvariant

/-- Number of syntax-tree nodes. -/
def progSize : Prog → ℕ
  | .skip => 1
  | .push _ _ => 1
  | .read _ pt pf pe => 1 + progSize pt + progSize pf + progSize pe
  | .seq p q => 1 + progSize p + progSize q
  | .loop _ pt pf => 1 + progSize pt + progSize pf

/-- Generic comparison of two loop-cost recurrences whose body costs are comparable. -/
theorem loopCost_le_aux (k : ℕ) (f₁ f₂ : Bool → Stacks → Stacks) (c d : Bool → Stacks → ℕ)
    (B : ℕ) (hf : ∀ b T, f₁ b T = f₂ b T) (hcd : ∀ b T, c b T ≤ B * (d b T + 1)) :
    ∀ (bits : List Bool) (T : Stacks),
      Prog.loopCost k f₁ c bits T ≤ (B + 1) * (Prog.loopCost k f₂ d bits T + 1) := by
  intro bits
  induction bits with
  | nil =>
      intro T
      simp only [Prog.loopCost]
      omega
  | cons b l ih =>
      intro T
      simp only [Prog.loopCost]
      rw [hf b (Function.update T k l)]
      have h1 := hcd b (Function.update T k l)
      have h2 := ih (f₂ b (Function.update T k l))
      nlinarith [h1, h2, Nat.zero_le (d b (Function.update T k l)),
        Nat.zero_le (B * d b (Function.update T k l))]

/-- **Numeric majorant for the compiled cost.** -/
theorem compiledCost_le (p : Prog) :
    ∀ S : Stacks, compiledCost p S ≤ progSize p * (Prog.cost p S + 1) := by
  induction p with
  | skip =>
      intro S
      simp [compiledCost, progSize, Prog.cost]
  | push k b =>
      intro S
      simp [compiledCost, progSize, Prog.cost]
  | read k pt pf pe iht ihf ihe =>
      intro S
      cases hs : S k with
      | nil =>
          simp only [compiledCost, Prog.cost, progSize, hs]
          have h := ihe S
          nlinarith [h, Nat.zero_le (progSize pt * (Prog.cost pe S)),
            Nat.zero_le (progSize pf * (Prog.cost pe S)),
            Nat.zero_le (progSize pt), Nat.zero_le (progSize pf)]
      | cons b l =>
          cases b
          · simp only [compiledCost, Prog.cost, progSize, hs]
            have h := ihf (Function.update S k l)
            nlinarith [h, Nat.zero_le (progSize pt * (Prog.cost pf (Function.update S k l))),
              Nat.zero_le (progSize pe * (Prog.cost pf (Function.update S k l))),
              Nat.zero_le (progSize pt), Nat.zero_le (progSize pe)]
          · simp only [compiledCost, Prog.cost, progSize, hs]
            have h := iht (Function.update S k l)
            nlinarith [h, Nat.zero_le (progSize pf * (Prog.cost pt (Function.update S k l))),
              Nat.zero_le (progSize pe * (Prog.cost pt (Function.update S k l))),
              Nat.zero_le (progSize pf), Nat.zero_le (progSize pe)]
  | seq p q ihp ihq =>
      intro S
      simp only [compiledCost, Prog.cost, progSize]
      have h1 := ihp S
      have h2 := ihq (Prog.exec p S)
      nlinarith [h1, h2, Nat.zero_le (progSize p * Prog.cost q (Prog.exec p S)),
        Nat.zero_le (progSize q * Prog.cost p S), Nat.zero_le (progSize p),
        Nat.zero_le (progSize q)]
  | loop k pt pf iht ihf =>
      intro S
      have hcd : ∀ (b : Bool) (T : Stacks),
          (fun (bit : Bool) (T : Stacks) =>
              if bit then compiledCost pt T else compiledCost pf T) b T ≤
            (progSize pt + progSize pf) *
              ((fun (b : Bool) => if b then Prog.cost pt else Prog.cost pf) b T + 1) := by
        intro b T
        cases b
        · exact (ihf T).trans (Nat.mul_le_mul_right _ (by omega))
        · exact (iht T).trans (Nat.mul_le_mul_right _ (by omega))
      have hf : ∀ (b : Bool) (T : Stacks),
          (fun (bit : Bool) (T : Stacks) =>
              if bit then Prog.exec pt T else Prog.exec pf T) b T =
            (fun (b : Bool) => if b then Prog.exec pt else Prog.exec pf) b T := by
        intro b T
        cases b <;> rfl
      have key := loopCost_le_aux k
        (fun (bit : Bool) (T : Stacks) => if bit then Prog.exec pt T else Prog.exec pf T)
        (fun (b : Bool) => if b then Prog.exec pt else Prog.exec pf)
        (fun (bit : Bool) (T : Stacks) => if bit then compiledCost pt T else compiledCost pf T)
        (fun (b : Bool) => if b then Prog.cost pt else Prog.cost pf)
        (progSize pt + progSize pf) hf hcd (S k) S
      simp only [compiledCost, Prog.cost, progSize]
      refine key.trans (le_of_eq ?_)
      ring

/-- **Timed compiled quotient program, source-cost form.**  The compiled TM2 run on a source
configuration takes at most `progSize * (Prog.cost + 1)` transitions. -/
theorem binaryQuotientTM2Program_evalsTo_le (state : Option Bool) (S : Stacks) :
    ∃ state', ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step binaryQuotientTM2Program)
      (quotientConfig binaryQuotientProgram
        (some (progNodeEntry binaryQuotientProgram)) state S)
      (some (quotientConfig binaryQuotientProgram none state'
        (Prog.exec binaryQuotientProgram S))),
      hRun.steps ≤ progSize binaryQuotientProgram * (Prog.cost binaryQuotientProgram S + 1) := by
  obtain ⟨state', hRun, hSteps⟩ := binaryQuotientTM2Program_evalsTo state S
  exact ⟨state', hRun, hSteps ▸ compiledCost_le binaryQuotientProgram S⟩

/-- **Concrete timed quotient run.**  From a valid fixed-width quotient input (`n`-bit dividend,
width `w`) the compiled TM2 program reaches the source-program output in at most
`progSize * (n * (14 w + 21) + 7 w + 8)` transitions. -/
theorem binaryQuotientTM2Program_evalsTo_concrete (w d : ℕ) (marks bits : List Bool)
    (S : Stacks) (state : Option Bool)
    (h : HighBandBinaryQuotientComposition.HighBandBinaryQuotientInput w d marks bits S) :
    ∃ state', ∃ hRun : StateTransition.EvalsTo
      (Turing.TM2.step binaryQuotientTM2Program)
      (quotientConfig binaryQuotientProgram
        (some (progNodeEntry binaryQuotientProgram)) state S)
      (some (quotientConfig binaryQuotientProgram none state'
        (Prog.exec binaryQuotientProgram S))),
      hRun.steps ≤ progSize binaryQuotientProgram *
        (bits.length * (14 * w + 21) + 7 * w + 8) := by
  obtain ⟨state', hRun, hle⟩ := binaryQuotientTM2Program_evalsTo_le state S
  have hc := HighBandBinaryQuotientProgram.HighBandBinaryQuotientCost.binaryQuotientProgram_cost_le w d marks bits S h
  refine ⟨state', hRun, hle.trans (Nat.mul_le_mul_left _ ?_)⟩
  omega

end HighBandBinaryQuotientTM2CompileTime
end ThreeTen
end DirichletDivisor
