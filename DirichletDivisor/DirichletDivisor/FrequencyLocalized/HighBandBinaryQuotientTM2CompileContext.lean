module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2Step
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2SourceInvariant

@[expose] public section

/-!
# Syntax-tree contexts for the compiled quotient TM2

A source subtree is represented in the complete quotient machine by an
embedding of its syntax-tree labels and a statically fixed exit label. This
inductive context records exactly the embeddings and exits introduced by
read, sequence, and loop nodes. It lets later trace proofs refer to the
actual global statement table, rather than a separately compiled copy.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2CompileContext

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Step

/-- A well-bounded source subtree together with its occurrence embedding
into the complete quotient syntax tree and its static continuation. -/
inductive QuotientCompileContext :
    (p : Prog) →
    StackIndicesBelow nStacks p →
    (ProgNode p → ProgNode binaryQuotientProgram) →
    Option (ProgNode binaryQuotientProgram) → Prop
  | root :
      QuotientCompileContext binaryQuotientProgram
        ((stackIndicesBelow_iff nStacks binaryQuotientProgram).1
          binaryQuotientProgram_stacks)
        (fun x => x) none
  | readTrue {k pt pf pe}
      {h : StackIndicesBelow nStacks (.read k pt pf pe)}
      {embed : ProgNode (.read k pt pf pe) → ProgNode binaryQuotientProgram}
      {exit}
      (parent : QuotientCompileContext (.read k pt pf pe) h embed exit) :
      QuotientCompileContext pt h.2.1
        (fun x => embed (Sum.inr (Sum.inl x))) exit
  | readFalse {k pt pf pe}
      {h : StackIndicesBelow nStacks (.read k pt pf pe)}
      {embed : ProgNode (.read k pt pf pe) → ProgNode binaryQuotientProgram}
      {exit}
      (parent : QuotientCompileContext (.read k pt pf pe) h embed exit) :
      QuotientCompileContext pf h.2.2.1
        (fun x => embed (Sum.inr (Sum.inr (Sum.inl x)))) exit
  | readEmpty {k pt pf pe}
      {h : StackIndicesBelow nStacks (.read k pt pf pe)}
      {embed : ProgNode (.read k pt pf pe) → ProgNode binaryQuotientProgram}
      {exit}
      (parent : QuotientCompileContext (.read k pt pf pe) h embed exit) :
      QuotientCompileContext pe h.2.2.2
        (fun x => embed (Sum.inr (Sum.inr (Sum.inr x)))) exit
  | seqLeft {p q}
      {h : StackIndicesBelow nStacks (.seq p q)}
      {embed : ProgNode (.seq p q) → ProgNode binaryQuotientProgram}
      {exit}
      (parent : QuotientCompileContext (.seq p q) h embed exit) :
      QuotientCompileContext p h.1
        (fun x => embed (Sum.inr (Sum.inl x)))
        (some (embed (Sum.inr (Sum.inr (progNodeEntry q)))))
  | seqRight {p q}
      {h : StackIndicesBelow nStacks (.seq p q)}
      {embed : ProgNode (.seq p q) → ProgNode binaryQuotientProgram}
      {exit}
      (parent : QuotientCompileContext (.seq p q) h embed exit) :
      QuotientCompileContext q h.2
        (fun x => embed (Sum.inr (Sum.inr x))) exit
  | loopTrue {k pt pf}
      {h : StackIndicesBelow nStacks (.loop k pt pf)}
      {embed : ProgNode (.loop k pt pf) → ProgNode binaryQuotientProgram}
      {exit}
      (parent : QuotientCompileContext (.loop k pt pf) h embed exit) :
      QuotientCompileContext pt h.2.1
        (fun x => embed (Sum.inr (Sum.inl x)))
        (some (embed (Sum.inl ())))
  | loopFalse {k pt pf}
      {h : StackIndicesBelow nStacks (.loop k pt pf)}
      {embed : ProgNode (.loop k pt pf) → ProgNode binaryQuotientProgram}
      {exit}
      (parent : QuotientCompileContext (.loop k pt pf) h embed exit) :
      QuotientCompileContext pf h.2.2
        (fun x => embed (Sum.inr (Sum.inr x)))
        (some (embed (Sum.inl ())))

/-- At every occurrence recorded by a compile context, the global quotient
table contains exactly the locally compiled subtree statement, with the
same finite-stack bound and continuation. -/
theorem binaryQuotientTM2Program_eq_compileAt
    {p : Prog} {h : StackIndicesBelow nStacks p}
    {embed : ProgNode p → ProgNode binaryQuotientProgram}
    {exit : Option (ProgNode binaryQuotientProgram)}
    (ctx : QuotientCompileContext p h embed exit) :
    ∀ node : ProgNode p,
      binaryQuotientTM2Program (embed node) =
        compileAt binaryQuotientProgram p embed exit h node := by
  induction ctx with
  | root =>
      intro node
      rfl
  | readTrue parent ih =>
      intro node
      simpa [compileAt] using ih (Sum.inr (Sum.inl node))
  | readFalse parent ih =>
      intro node
      simpa [compileAt] using
        ih (Sum.inr (Sum.inr (Sum.inl node)))
  | readEmpty parent ih =>
      intro node
      simpa [compileAt] using
        ih (Sum.inr (Sum.inr (Sum.inr node)))
  | seqLeft parent ih =>
      intro node
      simpa [compileAt] using ih (Sum.inr (Sum.inl node))
  | seqRight parent ih =>
      intro node
      simpa [compileAt] using ih (Sum.inr (Sum.inr node))
  | loopTrue parent ih =>
      intro node
      simpa [compileAt] using ih (Sum.inr (Sum.inl node))
  | loopFalse parent ih =>
      intro node
      simpa [compileAt] using ih (Sum.inr (Sum.inr node))

/-- The actual global TM2 table performs the expected one-step source
operation at the entry of any subtree in a compile context. -/
theorem binaryQuotientTM2Program_context_step
    {p : Prog} {h : StackIndicesBelow nStacks p}
    {embed : ProgNode p → ProgNode binaryQuotientProgram}
    {exit : Option (ProgNode binaryQuotientProgram)}
    (ctx : QuotientCompileContext p h embed exit)
    (state : Option Bool) (S : Stacks) :
    Turing.TM2.step binaryQuotientTM2Program
      (quotientConfig binaryQuotientProgram
        (some (embed (progNodeEntry p))) state S) =
      some (compileAtEntryConfig binaryQuotientProgram p
        embed exit state S) := by
  change some (Turing.TM2.stepAux
      (binaryQuotientTM2Program (embed (progNodeEntry p)))
      state (quotientStackView S)) =
    some (compileAtEntryConfig binaryQuotientProgram p
      embed exit state S)
  apply congrArg some
  rw [binaryQuotientTM2Program_eq_compileAt ctx]
  exact compileAt_entry_step binaryQuotientProgram p embed exit h state S

end HighBandBinaryQuotientTM2CompileContext
end ThreeTen
end DirichletDivisor
