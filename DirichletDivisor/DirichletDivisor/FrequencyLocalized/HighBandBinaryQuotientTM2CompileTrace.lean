module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2CompileLoopTrace

@[expose] public section

/-!
# Recursive multi-step simulation of the quotient TM2 compiler

For every well-formed source subtree recorded in a quotient compiler
context, the actual global TM2 table reaches the configuration described by
the source execution function. Read and sequence nodes compose their child
traces; loop nodes use the separately proved finite-controller trace
composition lemma.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2CompileTrace

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Step
open HighBandBinaryQuotientTM2CompileContext
open HighBandBinaryQuotientTM2CompileLoopTrace

/-- The compiled global quotient table simulates source execution for every
well-formed syntax subtree in a valid static compiler context. -/
theorem binaryQuotientTM2Program_reaches_exec
    {p : Prog} {h : StackIndicesBelow nStacks p}
    {embed : ProgNode p → ProgNode binaryQuotientProgram}
    {exit : Option (ProgNode binaryQuotientProgram)}
    (ctx : QuotientCompileContext p h embed exit)
    (hWF : Prog.WF p = true)
    (state : Option Bool) (S : Stacks) :
    ∃ state',
      Turing.TM2.Reaches binaryQuotientTM2Program
        (quotientConfig binaryQuotientProgram
          (some (embed (progNodeEntry p))) state S)
        (quotientConfig binaryQuotientProgram exit state'
          (Prog.exec p S)) := by
  induction p generalizing exit state S with
  | skip =>
      have hStep0 :=
        binaryQuotientTM2Program_context_step ctx state S
      have hStep :
          Turing.TM2.step binaryQuotientTM2Program
            (quotientConfig binaryQuotientProgram
              (some (embed (progNodeEntry Prog.skip))) state S) =
            some (quotientConfig binaryQuotientProgram exit
              (quotientJumpState exit state) (Prog.exec Prog.skip S)) := by
        simpa [compileAtEntryConfig, quotientJumpState, Prog.exec] using hStep0
      exact ⟨quotientJumpState exit state, quotient_reaches_of_step hStep⟩
  | push k bit =>
      have hStep0 :=
        binaryQuotientTM2Program_context_step ctx state S
      have hStep :
          Turing.TM2.step binaryQuotientTM2Program
            (quotientConfig binaryQuotientProgram
              (some (embed (progNodeEntry (.push k bit)))) state S) =
            some (quotientConfig binaryQuotientProgram exit
              (quotientJumpState exit state) (Prog.exec (.push k bit) S)) := by
        simpa [compileAtEntryConfig, quotientJumpState, Prog.exec] using hStep0
      exact ⟨quotientJumpState exit state, quotient_reaches_of_step hStep⟩
  | read k pt pf pe ihTrue ihFalse ihEmpty =>
      have hWF' := hWF
      simp only [Prog.WF, Bool.and_eq_true] at hWF'
      rcases hWF' with ⟨⟨hWFpt, hWFpf⟩, hWFpe⟩
      cases hs : S k with
      | nil =>
          have hUpdate : Function.update S k [] = S := by
            funext i
            by_cases hi : i = k
            · subst i
              simp [hs]
            · simp [Function.update_of_ne hi]
          have hStep0 :=
            binaryQuotientTM2Program_context_step ctx state S
          have hStep :
              Turing.TM2.step binaryQuotientTM2Program
                (quotientConfig binaryQuotientProgram
                  (some (embed (progNodeEntry (.read k pt pf pe)))) state S) =
                some (quotientConfig binaryQuotientProgram
                  (some (embed
                    (Sum.inr (Sum.inr (Sum.inr (progNodeEntry pe)))))
                  ) none S) := by
            rw [hStep0]
            simp [compileAtEntryConfig, hs, hUpdate]
          have hHead := quotient_reaches_of_step hStep
          obtain ⟨state', hTail⟩ :=
            ihEmpty (h := h.2.2.2)
              (embed := fun x => embed (Sum.inr (Sum.inr (Sum.inr x))))
              (exit := exit) (ctx := QuotientCompileContext.readEmpty ctx)
              hWFpe none S
          refine ⟨state', ?_⟩
          simp [Prog.exec, hs]
          exact hHead.trans hTail
      | cons bit bits =>
          cases bit with
          | false =>
              let T : Stacks := Function.update S k bits
              have hStep0 :=
                binaryQuotientTM2Program_context_step ctx state S
              have hStep :
                  Turing.TM2.step binaryQuotientTM2Program
                    (quotientConfig binaryQuotientProgram
                      (some (embed (progNodeEntry (.read k pt pf pe)))) state S) =
                    some (quotientConfig binaryQuotientProgram
                      (some (embed
                        (Sum.inr (Sum.inr (Sum.inl (progNodeEntry pf))))))
                      (some false) T) := by
                rw [hStep0]
                simp [compileAtEntryConfig, hs, T]
              have hHead := quotient_reaches_of_step hStep
              obtain ⟨state', hTail⟩ :=
                ihFalse (h := h.2.2.1)
                  (embed := fun x =>
                    embed (Sum.inr (Sum.inr (Sum.inl x))))
                  (exit := exit) (ctx := QuotientCompileContext.readFalse ctx)
                  hWFpf (some false) T
              refine ⟨state', ?_⟩
              simp [Prog.exec, hs, T]
              exact hHead.trans hTail
          | true =>
              let T : Stacks := Function.update S k bits
              have hStep0 :=
                binaryQuotientTM2Program_context_step ctx state S
              have hStep :
                  Turing.TM2.step binaryQuotientTM2Program
                    (quotientConfig binaryQuotientProgram
                      (some (embed (progNodeEntry (.read k pt pf pe)))) state S) =
                    some (quotientConfig binaryQuotientProgram
                      (some (embed
                        (Sum.inr (Sum.inl (progNodeEntry pt)))))
                      (some true) T) := by
                rw [hStep0]
                simp [compileAtEntryConfig, hs, T]
              have hHead := quotient_reaches_of_step hStep
              obtain ⟨state', hTail⟩ :=
                ihTrue (h := h.2.1)
                  (embed := fun x => embed (Sum.inr (Sum.inl x)))
                  (exit := exit) (ctx := QuotientCompileContext.readTrue ctx)
                  hWFpt (some true) T
              refine ⟨state', ?_⟩
              simp [Prog.exec, hs, T]
              exact hHead.trans hTail
  | seq p q ihLeft ihRight =>
      have hWF' := hWF
      simp only [Prog.WF, Bool.and_eq_true] at hWF'
      rcases hWF' with ⟨hWFp, hWFq⟩
      have hStep0 :=
        binaryQuotientTM2Program_context_step ctx state S
      have hStep :
          Turing.TM2.step binaryQuotientTM2Program
            (quotientConfig binaryQuotientProgram
              (some (embed (progNodeEntry (.seq p q)))) state S) =
            some (quotientConfig binaryQuotientProgram
              (some (embed
                (Sum.inr (Sum.inl (progNodeEntry p)))))
              state S) := by
        rw [hStep0]
        simp [compileAtEntryConfig]
      have hHead := quotient_reaches_of_step hStep
      obtain ⟨state₁, hLeft⟩ :=
        ihLeft (h := h.1)
          (embed := fun x => embed (Sum.inr (Sum.inl x)))
          (exit := some (embed
            (Sum.inr (Sum.inr (progNodeEntry q)))))
          (ctx := QuotientCompileContext.seqLeft ctx) hWFp state S
      obtain ⟨state₂, hRight⟩ :=
        ihRight (h := h.2)
          (embed := fun x => embed (Sum.inr (Sum.inr x)))
          (exit := exit) (ctx := QuotientCompileContext.seqRight ctx)
          hWFq state₁ (Prog.exec p S)
      refine ⟨state₂, ?_⟩
      simp [Prog.exec]
      exact hHead.trans (hLeft.trans hRight)
  | loop k pt pf ihTrue ihFalse =>
      have hWF' := hWF
      simp only [Prog.WF, Bool.and_eq_true] at hWF'
      rcases hWF' with ⟨⟨⟨hUnusedTrue, hUnusedFalse⟩,
        hWFpt⟩, hWFpf⟩
      have hTrue :
          ∀ T : Stacks, ∃ state',
            Turing.TM2.Reaches binaryQuotientTM2Program
              (quotientConfig binaryQuotientProgram
                (some (embed
                  (Sum.inr (Sum.inl (progNodeEntry pt)))))
                (some true) T)
              (quotientConfig binaryQuotientProgram
                (some (embed (Sum.inl ())))
                state' (Prog.exec pt T)) := by
        intro T
        exact ihTrue (h := h.2.1)
          (embed := fun x => embed (Sum.inr (Sum.inl x)))
          (exit := some (embed (Sum.inl ())))
          (ctx := QuotientCompileContext.loopTrue ctx) hWFpt (some true) T
      have hFalse :
          ∀ T : Stacks, ∃ state',
            Turing.TM2.Reaches binaryQuotientTM2Program
              (quotientConfig binaryQuotientProgram
                (some (embed
                  (Sum.inr (Sum.inr (progNodeEntry pf)))))
                (some false) T)
              (quotientConfig binaryQuotientProgram
                (some (embed (Sum.inl ())))
                state' (Prog.exec pf T)) := by
        intro T
        exact ihFalse (h := h.2.2)
          (embed := fun x => embed (Sum.inr (Sum.inr x)))
          (exit := some (embed (Sum.inl ())))
          (ctx := QuotientCompileContext.loopFalse ctx) hWFpf (some false) T
      obtain ⟨stL, hr⟩ :=
        compileLoop_reaches_of_body_traces ctx hWF hTrue hFalse state S
      have hfun : (fun (bit : Bool) (T : Stacks) =>
            if bit = true then Prog.exec pt T else Prog.exec pf T) =
          (fun b : Bool => if b = true then Prog.exec pt else Prog.exec pf) := by
        funext b T
        cases b <;> rfl
      rw [hfun] at hr
      exact ⟨stL, by simpa [Prog.exec] using hr⟩

/-- The complete binary quotient source program is simulated by the actual
finite-label TM2 table, from its root to the source execution result. -/
theorem binaryQuotientTM2Program_reaches
    (state : Option Bool) (S : Stacks) :
    ∃ state',
      Turing.TM2.Reaches binaryQuotientTM2Program
        (quotientConfig binaryQuotientProgram
          (some (progNodeEntry binaryQuotientProgram)) state S)
        (quotientConfig binaryQuotientProgram none state'
          (Prog.exec binaryQuotientProgram S)) := by
  exact binaryQuotientTM2Program_reaches_exec
    QuotientCompileContext.root binaryQuotientProgram_WF state S

end HighBandBinaryQuotientTM2CompileTrace
end ThreeTen
end DirichletDivisor
