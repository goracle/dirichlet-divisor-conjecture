module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2InitialInputTime

@[expose] public section

/-!
# Exact timed public-input prelude

Compose the actual initial copy and restore loops into one timed execution
from the finite machine's public initList configuration.  The endpoint
retains the original minFac input, creates the persistent cofactor, and
leaves all controller/quotient scratch stacks in their prescribed initial
state.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2InitialPreludeTime

open StateTransition
open HighBandBinaryQuotientTM2InitialInput
open HighBandBinaryQuotientTM2InitialInputTime
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientPersistentLayout

/-- The real public input copy followed by restoration into both the minFac
input and the persistent cofactor takes exactly twice the public word length
plus two handoff transitions. -/
theorem quotientInitialPrelude_evalsTo
    (M : HighBandMinFacMachine) (n : ℕ) :
    ∃ Sfinal : PersistentStacks M,
      ∃ hRun : StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        (Turing.initList (highBandMinFacQuotientFinTM2 M)
          (highBandMinFacQuotientInput M n))
        (some (persistentControllerLiftCfgRouted M true
          (highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
            (Sum.inl M.machine.tm.initialState) Sfinal))),
      hRun.steps = 2 * (highBandMinFacQuotientInput M n).length + 2
      ∧ Sfinal (persistentInputStack M) = highBandMinFacQuotientInput M n
      ∧ Sfinal (persistentCofactorStack M) = highBandMinFacQuotientInput M n
      ∧ Sfinal (persistentCopyScratchStack M) = []
      ∧ Sfinal (persistentNextInputStack M) = []
      ∧ Sfinal (.inr (false, true)) = []
      ∧ (∀ k : M.machine.tm.K, k ≠ M.machine.tm.k₀ →
          Sfinal (.inl k) = []) := by
  classical
  let bits := highBandMinFacQuotientInput M n
  let S₀ := quotientInitialPersistentStacks M n
  let S₁ := persistentCopyInputRunStacks M S₀ bits
  let S₂ := persistentRestoreInputRunStacks M S₁ bits.reverse
  let state₀ : PersistentControllerState M := Sum.inr (Sum.inr none)

  have hInput₀ : S₀ (persistentInputStack M) = bits := by
    simp [S₀, quotientInitialPersistentStacks, persistentInputStack, bits]

  obtain ⟨hCopy, hCopySteps⟩ :=
    quotientInitialCopy_evalsTo M S₀ state₀ bits hInput₀

  have hS₁Input : S₁ (persistentInputStack M) = [] :=
    persistentCopyInputRunStacks_input M S₀ bits

  have hS₁Scratch :
      S₁ (persistentCopyScratchStack M) = bits.reverse := by
    have hInputNeScratch :
        persistentInputStack M ≠ persistentCopyScratchStack M := by
      intro h
      cases h
    rw [persistentCopyInputRunStacks_scratch]
    simp [S₀, quotientInitialPersistentStacks, persistentInputStack,
      persistentCopyScratchStack, Function.update_of_ne,
      hInputNeScratch]

  have hRestoreInput :
      S₁ (persistentCofactorStack M) = [] := by
    calc
      S₁ (persistentCofactorStack M) = S₀ (persistentCofactorStack M) := by
        apply persistentCopyInputRunStacks_preserves
        · intro h
          cases h
        · intro h
          cases h
      _ = [] := by
        simp [S₀, quotientInitialPersistentStacks,
          persistentInputStack, persistentCofactorStack]

  obtain ⟨hRestore, hRestoreSteps⟩ :=
    quotientInitialRestorePass_evalsTo M S₁
      (Sum.inr (Sum.inr none)) bits.reverse hS₁Scratch

  have hMiddle :
      persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend (false, false))
        (highBandMinFacPersistentCfg M (Sum.inr (false, true))
          (Sum.inr (Sum.inr none)) S₁) =
      persistentControllerLiftCfgRouted M
        (persistentControllerRouteMainThroughDividend (false, true))
        (highBandMinFacPersistentCfg M (Sum.inr (false, true))
          (Sum.inr (Sum.inr none)) S₁) := by
    simp [persistentControllerRouteMainThroughDividend,
      persistentControllerLiftCfgRouted, persistentControllerTargetLabel,
      persistentControllerEmbedLabel]

  rw [← hMiddle] at hRestore

  have hInitial :
      Turing.initList (highBandMinFacQuotientFinTM2 M) bits =
        persistentControllerLiftCfgRouted M
          (persistentControllerRouteMainThroughDividend (false, false))
          (highBandMinFacPersistentCfg M
            (Sum.inr (false, false)) state₀ S₀) := by
    simpa [bits, persistentControllerRouteMainThroughDividend] using
      highBandMinFacQuotient_init_is_persistent M n

  rw [← hInitial] at hCopy

  let hRun := StateTransition.EvalsTo.trans
    (Turing.TM2.step (highBandMinFacQuotientProgram M))
    (Turing.initList (highBandMinFacQuotientFinTM2 M) bits)
    (persistentControllerLiftCfgRouted M
      (persistentControllerRouteMainThroughDividend (false, false))
      (highBandMinFacPersistentCfg M (Sum.inr (false, true))
        (Sum.inr (Sum.inr none)) S₁))
    (some (persistentControllerLiftCfgRouted M true
      (highBandMinFacPersistentCfg M (Sum.inl M.machine.tm.main)
        (Sum.inl M.machine.tm.initialState) S₂)))
    hCopy hRestore

  have hSteps : hRun.steps = 2 * bits.length + 2 := by
    first
      | (change hRestore.steps + hCopy.steps = 2 * bits.length + 2
         rw [hCopySteps, hRestoreSteps]
         simp [List.length_reverse]
         omega)
      | (change hCopy.steps + hRestore.steps = 2 * bits.length + 2
         rw [hCopySteps, hRestoreSteps]
         simp [List.length_reverse]
         omega)

  have hInputFinal : S₂ (persistentInputStack M) = bits := by
    rw [persistentRestoreInputRunStacks_input, hS₁Input]
    simp [List.reverse_reverse]

  have hCofactorFinal : S₂ (persistentCofactorStack M) = bits := by
    rw [persistentRestoreInputRunStacks_cofactor, hRestoreInput]
    simp [List.reverse_reverse]

  have hScratchFinal :
      S₂ (persistentCopyScratchStack M) = [] :=
    persistentRestoreInputRunStacks_scratch M S₁ bits.reverse

  have hNextFinal : S₂ (persistentNextInputStack M) = [] := by
    have hCopyNext :
        S₁ (persistentNextInputStack M) =
          S₀ (persistentNextInputStack M) := by
      apply persistentCopyInputRunStacks_preserves
      · intro h
        cases h
      · intro h
        cases h
    have hRestoreNext :
        S₂ (persistentNextInputStack M) =
          S₁ (persistentNextInputStack M) := by
      apply persistentRestoreInputRunStacks_preserves
      · intro h
        cases h
      · intro h
        cases h
      · intro h
        cases h
    rw [hRestoreNext, hCopyNext]
    simp [S₀, quotientInitialPersistentStacks, persistentInputStack,
      persistentNextInputStack]

  have hAccumulatorFinal : S₂ (.inr (false, true)) = [] := by
    have hCopyAccumulator :
        S₁ (.inr (false, true)) = S₀ (.inr (false, true)) := by
      apply persistentCopyInputRunStacks_preserves
      · intro h
        cases h
      · intro h
        cases h
    have hRestoreAccumulator :
        S₂ (.inr (false, true)) = S₁ (.inr (false, true)) := by
      apply persistentRestoreInputRunStacks_preserves
      · intro h
        cases h
      · intro h
        cases h
      · intro h
        cases h
    rw [hRestoreAccumulator, hCopyAccumulator]
    simp [S₀, quotientInitialPersistentStacks, persistentInputStack]

  have hOtherMinFac :
      ∀ k : M.machine.tm.K, k ≠ M.machine.tm.k₀ →
        S₂ (.inl k) = [] := by
    intro k hk
    have hInputNe :
        (Sum.inl k : PersistentControllerStackIndex M) ≠
          persistentInputStack M := by
      intro h
      injection h with h'
      exact hk h'
    have hScratchNe :
        (Sum.inl k : PersistentControllerStackIndex M) ≠
          persistentCopyScratchStack M := by
      intro h
      cases h
    have hCofactorNe :
        (Sum.inl k : PersistentControllerStackIndex M) ≠
          persistentCofactorStack M := by
      intro h
      cases h
    have hCopy :
        S₁ (.inl k) = S₀ (.inl k) :=
      persistentCopyInputRunStacks_preserves M S₀ bits (.inl k)
        hInputNe hScratchNe
    have hRestore :
        S₂ (.inl k) = S₁ (.inl k) :=
      persistentRestoreInputRunStacks_preserves M S₁ bits.reverse (.inl k)
        hInputNe hScratchNe hCofactorNe
    have hEmpty : S₀ (.inl k) = [] := by
      simp [S₀, quotientInitialPersistentStacks,
        persistentInputStack, Function.update_of_ne, hk]
    rw [hRestore, hCopy, hEmpty]

  exact ⟨S₂, hRun, hSteps, hInputFinal, hCofactorFinal,
    hScratchFinal, hNextFinal, hAccumulatorFinal, hOtherMinFac⟩

end HighBandBinaryQuotientTM2InitialPreludeTime
end ThreeTen
end DirichletDivisor
