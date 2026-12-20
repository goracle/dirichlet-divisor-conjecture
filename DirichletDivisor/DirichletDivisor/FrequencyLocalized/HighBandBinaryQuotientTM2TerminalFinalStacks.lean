module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2PostDivisionScratch

@[expose] public section

set_option linter.style.whitespace false

/-!
# Terminal final stack family, as small standalone lemmas

The quotient-one terminal branch ends in the stack family obtained from the dispatcher
snapshot by seven cleanup writes.  Facts about it are proved here, outside the large
round theorem, so each is a short update-chain argument over a small context.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2TerminalFinalStacks

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2ControllerLift

/-- The seven terminal-cleanup writes over the quotient-one dispatcher snapshot. -/
def quotientTerminalFinalStacks (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M) : QuotientTerminalCleanupStacks M :=
  Function.update
    (Function.update
      (Function.update
        (Function.update
          (Function.update
            (Function.update
              (Function.update (quotientOneTerminalDispatchStacks M S)
                (quotientStack M ⟨sNR, by decide⟩) [])
              (quotientStack M ⟨sW, by decide⟩) [])
            (quotientStack M ⟨sD, by decide⟩) [])
          (quotientStack M ⟨sR, by decide⟩) [])
        (quotientStack M ⟨sSEEN, by decide⟩) [])
      (quotientStack M ⟨sQ, by decide⟩) [])
    (nextInputBuffer M) []

/-- Any stack outside the cleaned/dispatched ones is unchanged. -/
theorem quotientTerminalFinalStacks_of_ne (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M) (x : HighBandMinFacQuotientStackIndex M)
    (hNR : x ≠ quotientStack M ⟨sNR, by decide⟩)
    (hW : x ≠ quotientStack M ⟨sW, by decide⟩)
    (hD : x ≠ quotientStack M ⟨sD, by decide⟩)
    (hR : x ≠ quotientStack M ⟨sR, by decide⟩)
    (hSEEN : x ≠ quotientStack M ⟨sSEEN, by decide⟩)
    (hQ : x ≠ quotientStack M ⟨sQ, by decide⟩)
    (hNext : x ≠ nextInputBuffer M)
    (hOUT : x ≠ quotientStack M ⟨sOUT, by decide⟩) :
    quotientTerminalFinalStacks M S x = S x := by
  classical
  unfold quotientTerminalFinalStacks quotientOneTerminalDispatchStacks
  exact (Function.update_of_ne hNext _ _).trans
    ((Function.update_of_ne hQ _ _).trans
      ((Function.update_of_ne hSEEN _ _).trans
        ((Function.update_of_ne hR _ _).trans
          ((Function.update_of_ne hD _ _).trans
            ((Function.update_of_ne hW _ _).trans
              ((Function.update_of_ne hNR _ _).trans
                ((Function.update_of_ne hOUT _ _).trans
                  ((Function.update_of_ne hQ _ _).trans
                    ((Function.update_of_ne hNext _ _).trans
                      (Function.update_of_ne hOUT _ _))))))))))

theorem quotientTerminalFinalStacks_next (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M) :
    quotientTerminalFinalStacks M S (nextInputBuffer M) = [] := by
  classical
  unfold quotientTerminalFinalStacks
  exact Function.update_self _ _ _

theorem quotientTerminalFinalStacks_inl (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M) (k : M.machine.tm.K) :
    quotientTerminalFinalStacks M S (Sum.inl k) = S (Sum.inl k) :=
  quotientTerminalFinalStacks_of_ne M S _
    (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
    (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
    (fun h => by cases h) (fun h => by cases h)

theorem quotientTerminalFinalStacks_persistentCofactor (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M) :
    quotientTerminalFinalStacks M S (persistentCofactor M) =
      S (persistentCofactor M) :=
  quotientTerminalFinalStacks_of_ne M S _
    (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
    (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
    (fun h => by cases h) (fun h => by cases h)

theorem quotientTerminalFinalStacks_persistentCopyScratch (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M) :
    quotientTerminalFinalStacks M S (persistentCopyScratch M) =
      S (persistentCopyScratch M) :=
  quotientTerminalFinalStacks_of_ne M S _
    (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
    (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
    (fun h => by cases h) (fun h => by cases h)

theorem quotientTerminalFinalStacks_factorAccumulator (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M) :
    quotientTerminalFinalStacks M S (factorAccumulator M) =
      S (factorAccumulator M) :=
  quotientTerminalFinalStacks_of_ne M S _
    (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
    (fun h => by cases h) (fun h => by cases h) (fun h => by cases h)
    (fun h => by cases h) (fun h => by cases h)

/-- Distinct quotient-stack indices give distinct stacks. -/
theorem quotientStack_ne_of_val_ne (M : HighBandMinFacMachine) {i j : Fin nStacks}
    (h : i.val ≠ j.val) : quotientStack M i ≠ quotientStack M j := by
  intro hh
  apply h
  unfold quotientStack at hh
  exact congrArg Fin.val (Sum.inr.inj (Sum.inr.inj hh))

/-- Quotient stacks outside the cleaned set keep their `S` value. -/
theorem quotientTerminalFinalStacks_quotient_of_val (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M) (i : Fin nStacks)
    (hNR : i.val ≠ sNR) (hW : i.val ≠ sW) (hD : i.val ≠ sD) (hR : i.val ≠ sR)
    (hSEEN : i.val ≠ sSEEN) (hQ : i.val ≠ sQ) (hOUT : i.val ≠ sOUT) :
    quotientTerminalFinalStacks M S (quotientStack M i) = S (quotientStack M i) :=
  quotientTerminalFinalStacks_of_ne M S _
    (quotientStack_ne_of_val_ne M (j := ⟨sNR, by decide⟩) hNR)
    (quotientStack_ne_of_val_ne M (j := ⟨sW, by decide⟩) hW)
    (quotientStack_ne_of_val_ne M (j := ⟨sD, by decide⟩) hD)
    (quotientStack_ne_of_val_ne M (j := ⟨sR, by decide⟩) hR)
    (quotientStack_ne_of_val_ne M (j := ⟨sSEEN, by decide⟩) hSEEN)
    (quotientStack_ne_of_val_ne M (j := ⟨sQ, by decide⟩) hQ)
    (fun h => by cases h)
    (quotientStack_ne_of_val_ne M (j := ⟨sOUT, by decide⟩) hOUT)

/-- The cleaned quotient stacks and the dispatched output stack are empty. -/
theorem quotientTerminalFinalStacks_quotient_cleaned (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M) (i : Fin nStacks)
    (hi : i.val = sNR ∨ i.val = sW ∨ i.val = sD ∨ i.val = sR ∨ i.val = sSEEN ∨
      i.val = sQ ∨ i.val = sOUT) :
    quotientTerminalFinalStacks M S (quotientStack M i) = [] := by
  classical
  obtain ⟨v, hv⟩ := i
  unfold quotientTerminalFinalStacks quotientOneTerminalDispatchStacks
  have hne : ∀ (a b : ℕ) (ha : a < nStacks) (hb : b < nStacks), a ≠ b →
      quotientStack M ⟨a, ha⟩ ≠ quotientStack M ⟨b, hb⟩ :=
    fun a b ha hb h => quotientStack_ne_of_val_ne M (i := ⟨a, ha⟩) (j := ⟨b, hb⟩) h
  have hnx : ∀ (a : ℕ) (ha : a < nStacks), quotientStack M ⟨a, ha⟩ ≠ nextInputBuffer M :=
    fun a ha h => by cases h
  simp only [] at hi
  rcases hi with h | h | h | h | h | h | h <;> subst h <;>
    (repeat
      first
        | exact Function.update_self _ _ _
        | (refine (Function.update_of_ne ?_ _ _).trans ?_
           · first
              | exact hnx _ _
              | exact hne _ _ _ _ (by decide)))

/-- All sixteen quotient stacks are empty at the terminal endpoint, given the nine
source scratch stacks are empty. -/
theorem quotientTerminalFinalStacks_quotient_empty (M : HighBandMinFacMachine)
    (S : QuotientTerminalCleanupStacks M)
    (hCNT : S (quotientStack M ⟨sCNT, by decide⟩) = [])
    (hNT : S (quotientStack M ⟨sNT, by decide⟩) = [])
    (hPREV : S (quotientStack M ⟨sPREV, by decide⟩) = [])
    (hBOR : S (quotientStack M ⟨sBOR, by decide⟩) = [])
    (hS : S (quotientStack M ⟨sS, by decide⟩) = [])
    (hX : S (quotientStack M ⟨sX, by decide⟩) = [])
    (hDT : S (quotientStack M ⟨sDT, by decide⟩) = [])
    (hTMP : S (quotientStack M ⟨sTMP, by decide⟩) = [])
    (hQMSB : S (quotientStack M ⟨sQMSB, by decide⟩) = []) :
    ∀ i : Fin nStacks, quotientTerminalFinalStacks M S (quotientStack M i) = [] := by
  intro i
  by_cases hc : i.val = sNR ∨ i.val = sW ∨ i.val = sD ∨ i.val = sR ∨ i.val = sSEEN ∨
      i.val = sQ ∨ i.val = sOUT
  · exact quotientTerminalFinalStacks_quotient_cleaned M S i hc
  · have hc' : i.val ≠ sNR ∧ i.val ≠ sW ∧ i.val ≠ sD ∧ i.val ≠ sR ∧ i.val ≠ sSEEN ∧
        i.val ≠ sQ ∧ i.val ≠ sOUT := by
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> intro h <;> apply hc <;> simp [h]
    obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := hc'
    rw [quotientTerminalFinalStacks_quotient_of_val M S i h1 h2 h3 h4 h5 h6 h7]
    obtain ⟨v, hv⟩ := i
    have hv16 : v < 16 := hv
    simp only [] at h1 h2 h3 h4 h5 h6 h7
    interval_cases v <;>
      first
        | exact hCNT | exact hNT | exact hPREV | exact hBOR | exact hS | exact hX
        | exact hDT | exact hTMP | exact hQMSB
        | exact (h1 rfl).elim | exact (h2 rfl).elim | exact (h3 rfl).elim
        | exact (h4 rfl).elim | exact (h5 rfl).elim | exact (h6 rfl).elim
        | exact (h7 rfl).elim

end HighBandBinaryQuotientTM2TerminalFinalStacks
end ThreeTen
end DirichletDivisor
