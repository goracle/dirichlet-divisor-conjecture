module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientProgStackBounds
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2PostDivision
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2SetupSourceInput

@[expose] public section

/-!
# Uniform length bounds for quotient cleanup stacks

The terminal and nonterminal dispatcher timers are exact, but are expressed
using the five live work-stack lengths at the end of restoring division.
The source-program stack-growth theorem converts those lengths into one
explicit bound in the dividend width. This file isolates that conversion
from the branch-specific controller bookkeeping.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2CleanupLengthBound

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientComposition
open HighBandBinaryQuotientExec
open HighBandBinaryQuotientProgStackBounds
open HighBandBinaryQuotientTM2SetupSourceInput
open HighBandBinaryQuotientTM2PostDivision
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2LiftOver
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout

/-- Common upper bound for any quotient work stack after source division,
when every source input stack initially has length at most the dividend
width. -/
def quotientDivisionStackLengthBound (w : ℕ) : ℕ :=
  w + w * (14 * w + 21) + 7 * w + 7

/-- Source-level stack growth specialized to an input whose dividend has
exactly w bits and whose initial selected stack has length at most w. -/
theorem binaryQuotientExec_stack_length_le
    (w d : ℕ) (marks bits : List Bool) (S : Stacks)
    (hInput : HighBandBinaryQuotientInput w d marks bits S)
    (hBits : bits.length = w)
    (i : Fin nStacks)
    (hInitial : (S i.val).length ≤ w) :
    (binaryQuotientProgram.exec S i.val).length ≤
      quotientDivisionStackLengthBound w := by
  have hGrowth :=
    binaryQuotientProgram_stack_length_le w d marks bits S hInput i
  unfold quotientDivisionStackLengthBound
  omega

/-- Transfer the source stack bound to the actual wrapper stack family at
the quotient dispatcher port. hPost is the stack-view identity supplied
by quotientResultWrapperStacks; keeping it explicit makes this lemma
independent of the concrete persistent wrapper base. -/
theorem quotientPostDivisionStack_length_le
    (M : HighBandMinFacMachine)
    (SPost : QuotientControllerGadgetStacks M)
    (source : Stacks)
    (w d : ℕ) (marks bits : List Bool)
    (hInput : HighBandBinaryQuotientInput w d marks bits source)
    (hBits : bits.length = w)
    (hPost : ∀ i : Fin nStacks,
      SPost (quotientStack M i) =
        binaryQuotientProgram.exec source i.val)
    (i : Fin nStacks)
    (hInitial : (source i.val).length ≤ w) :
    (SPost (quotientStack M i)).length ≤
      quotientDivisionStackLengthBound w := by
  rw [hPost i]
  exact binaryQuotientExec_stack_length_le
    w d marks bits source hInput hBits i hInitial

/-- The five stacks cleared by both terminal and nonterminal branches
are all bounded by the same width-only estimate at the post-division port.
The input contract gives width-sized dividend, width-marker, and divisor
stacks, while remainder and seen-marker start empty. -/
theorem quotientFiveCleanupStackLengths_le
    (M : HighBandMinFacMachine)
    (SPost : QuotientControllerGadgetStacks M)
    (source : Stacks)
    (w d : ℕ) (marks bits : List Bool)
    (hInput : HighBandBinaryQuotientInput w d marks bits source)
    (hBits : bits.length = w)
    (hPost : ∀ i : Fin nStacks,
      SPost (quotientStack M i) =
        binaryQuotientProgram.exec source i.val) :
    (SPost (quotientStack M ⟨sNR, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (SPost (quotientStack M ⟨sW, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (SPost (quotientStack M ⟨sD, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (SPost (quotientStack M ⟨sR, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (SPost (quotientStack M ⟨sSEEN, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w := by
  have hNR0 : (source sNR).length ≤ w := by
    rw [hInput.dividendStack, hBits]
  have hW0 : (source sW).length ≤ w := by
    rw [hInput.widthStack, hInput.marksWidth]
  have hD0 : (source sD).length ≤ w := by
    rw [hInput.divisorStack, highBandBinaryBitsW_length]
  have hR0 : (source sR).length ≤ w := by
    rw [hInput.remainderEmpty]
    simp
  have hSeen0 : (source sSEEN).length ≤ w := by
    rw [hInput.seenEmpty]
    simp
  exact ⟨
    quotientPostDivisionStack_length_le M SPost source
      w d marks bits hInput hBits hPost ⟨sNR, by decide⟩ hNR0,
    quotientPostDivisionStack_length_le M SPost source
      w d marks bits hInput hBits hPost ⟨sW, by decide⟩ hW0,
    quotientPostDivisionStack_length_le M SPost source
      w d marks bits hInput hBits hPost ⟨sD, by decide⟩ hD0,
    quotientPostDivisionStack_length_le M SPost source
      w d marks bits hInput hBits hPost ⟨sR, by decide⟩ hR0,
    quotientPostDivisionStack_length_le M SPost source
      w d marks bits hInput hBits hPost ⟨sSEEN, by decide⟩ hSeen0⟩

/-- The concrete post-division wrapper stack view is exactly the
compiled source result on each reserved quotient stack. -/
@[simp] theorem quotientResultWrapperStacks_at_quotient
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M) (source : Stacks)
    (i : Fin nStacks) :
    quotientResultWrapperStacks M base source (quotientStack M i) =
      binaryQuotientProgram.exec source i.val := by
  simp [quotientResultWrapperStacks, quotientStackView]

/-- The five cleanup-stack estimates apply directly to the actual
post-division wrapper snapshot, with no additional stack-view hypothesis. -/
theorem quotientResultWrapperStacks_fiveCleanupStackLengths_le
    (M : HighBandMinFacMachine)
    (base : WrapperStacks M)
    (source : Stacks)
    (w d : ℕ) (marks bits : List Bool)
    (hInput : HighBandBinaryQuotientInput w d marks bits source)
    (hBits : bits.length = w) :
    (quotientResultWrapperStacks M base source
      (quotientStack M ⟨sNR, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (quotientResultWrapperStacks M base source
      (quotientStack M ⟨sW, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (quotientResultWrapperStacks M base source
      (quotientStack M ⟨sD, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (quotientResultWrapperStacks M base source
      (quotientStack M ⟨sR, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w
    ∧ (quotientResultWrapperStacks M base source
      (quotientStack M ⟨sSEEN, by decide⟩)).length ≤
        quotientDivisionStackLengthBound w := by
  apply quotientFiveCleanupStackLengths_le
    M (quotientResultWrapperStacks M base source) source
    w d marks bits hInput hBits
  intro i
  exact quotientResultWrapperStacks_at_quotient M base source i

end HighBandBinaryQuotientTM2CleanupLengthBound
end ThreeTen
end DirichletDivisor
