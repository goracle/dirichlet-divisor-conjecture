module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2RestartFactorRoundDispatchTime

@[expose] public section

/-!
# Well-founded timing of repeated minFac/quotient factor rounds

A nonterminal restart snapshot carries the reduced cofactor in two forms:
the persistent cofactor stack is canonical LSB-first, and the next-input
buffer is the corresponding load-order word. The timed one-round theorem
returns exactly this contract for q / minFac(q), as well as empty minFac and
quotient workspaces. Since minFac(q) is prime and greater than one for q>1,
the remaining cofactor strictly decreases. Strong induction therefore
composes the timed rounds into one finite-time execution ending at halt.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2RestartFactorizationTime

open Computability
open StateTransition
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2InitialInput
open HighBandBinaryQuotientTM2RestartIteration
open HighBandBinaryQuotientTM2RestartFactorRoundTime
open HighBandBinaryQuotientTM2RestartFactorRoundDispatchTime
open HighBandBinaryQuotientTM2CleanupLengthBound

/-- Re-index an `EvalsTo` witness along an equality of end configurations,
keeping the step count. -/
private theorem evalsTo_cast_end
    {C : Type*} {step : C → Option C} {a b b' : C}
    (h : StateTransition.EvalsTo step a (some b)) (hb : b = b') :
    ∃ h' : StateTransition.EvalsTo step a (some b'), h'.steps = h.steps := by
  subst hb
  exact ⟨h, rfl⟩

/-- Exact clean-restart contract for a remaining cofactor q. -/
structure QuotientRestartStateInvariant
    (M : HighBandMinFacMachine) (q : ℕ)
    (S : QuotientControllerGadgetStacks M) : Prop where
  quotientEmpty : ∀ i : Fin nStacks, S (quotientStack M i) = []
  minFacEmpty : ∀ k : M.machine.tm.K, S (Sum.inl k) = []
  persistentCopyScratchEmpty : S (persistentCopyScratch M) = []
  nextInput :
    S (nextInputBuffer M) =
      quotientNextWord M (Computability.encodeNat q).reverse
  persistentCofactor :
    S (persistentCofactor M) =
      quotientCofactorWord M (Computability.encodeNat q)

/-- One timed round either halts (the reduced quotient is one), or reaches a
new clean restart snapshot whose buffers encode q / minFac(q). In either
case the accumulator has received exactly the current minFac word. -/
theorem quotientRestartFactorRound_successor_evalsInTime
    (M : HighBandMinFacMachine)
    (q : ℕ) (hq : 1 < q)
    (S : QuotientControllerGadgetStacks M)
    (state : QuotientLiftGlobalState M)
    (hInv : QuotientRestartStateInvariant M q S) :
    ∃ final : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M),
      ∃ extraSteps : ℕ,
        Nonempty (StateTransition.EvalsToInTime
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          { l := some (Sum.inr (.inl (true, true)))
            var := state
            stk := S }
          (some final)
          (quotientRestartFactorRoundTimeBound M q
              (Computability.encodeNat q).reverse + extraSteps))
        ∧ (
          (final.l = none
            ∧ final.var = (highBandMinFacQuotientFinTM2 M).initialState
            ∧ Computability.encodeNat (q / Nat.minFac q) = [true]
            ∧ final.stk (factorAccumulator M) =
                quotientFactorAccumulatorPush M
                  (Computability.encodeNat (Nat.minFac q)).reverse
                  (S (factorAccumulator M))
            ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
            ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
            ∧ final.stk (nextInputBuffer M) = []
            ∧ final.stk (persistentCofactor M) = []
            ∧ final.stk (persistentCopyScratch M) = [])
          ∨ (final.l = some (Sum.inr (.inl (true, true)))
            ∧ final.var = quotientEmbedState M none
            ∧ 1 < q / Nat.minFac q
            ∧ QuotientRestartStateInvariant M (q / Nat.minFac q) final.stk
            ∧ final.stk (factorAccumulator M) =
                quotientFactorAccumulatorPush M
                  (Computability.encodeNat (Nat.minFac q)).reverse
                  (S (factorAccumulator M))))
        ∧ extraSteps ≤
          2 * (Computability.encodeNat q).length +
            5 * quotientDivisionStackLengthBound
              ((Computability.encodeNat q).length + 1) + 10
        ∧ final.stk (persistentCopyScratch M) = [] := by
  have hq0 : 0 < q := by omega
  obtain ⟨final, extraSteps, hTime, _hControl, hOutcome⟩ :=
    quotientRestartFactorRoundAndDispatch_evalsInTime
      M S state q (Computability.encodeNat q).reverse
      hInv.quotientEmpty hInv.minFacEmpty hInv.nextInput
      hInv.persistentCofactor (by simp [List.reverse_reverse])
      hInv.persistentCopyScratchEmpty hq0
  have hOneEncoding : Computability.encodeNat (1 : ℕ) = [true] := by
    first | rfl | decide | simp [Computability.encodeNat, Computability.encodeNum]
  have hQuotientPositive : 0 < q / Nat.minFac q :=
    Nat.div_pos (Nat.minFac_le hq0) (Nat.minFac_pos q)
  have hExtraBound := hOutcome.2.1
  have hCopyBound := hOutcome.2.2
  have hCopyEmpty : final.stk (persistentCopyScratch M) = [] := by
    rw [hCopyBound, hInv.persistentCopyScratchEmpty]
  rcases hOutcome.1 with hterminal | heven | hodd
  · rcases hterminal with
      ⟨hLabel, hEncoding, hAccumulator, hQuotientEmpty, hMinFacEmpty,
        hNextEmpty, hCofactorEmpty, hTerminalCopyEmpty⟩
    exact ⟨final, extraSteps, hTime,
      Or.inl ⟨hLabel, hEncoding, hAccumulator, hQuotientEmpty,
        hMinFacEmpty, hNextEmpty, hCofactorEmpty, hTerminalCopyEmpty⟩,
      hExtraBound, hCopyEmpty⟩
  · obtain ⟨tail, hLab, hVar, hEnc, hQE, hMFE, hNB, hCof, hAcc⟩ := heven
    have hQuotientNeOne : q / Nat.minFac q ≠ 1 := by
      intro hOne
      rw [hOne, hOneEncoding] at hEnc
      cases hEnc
    have hQuotientGtOne : 1 < q / Nat.minFac q := by
      omega
    have hLoadOrder :
        (Computability.encodeNat (q / Nat.minFac q)).reverse =
          tail.reverse ++ [false] := by
      rw [hEnc]
      simp
    have hNext' :
        final.stk (nextInputBuffer M) =
          quotientNextWord M
            (Computability.encodeNat (q / Nat.minFac q)).reverse := by
      rw [hLoadOrder]
      exact hNB
    have hCofactor' :
        final.stk (persistentCofactor M) =
          quotientCofactorWord M
            (Computability.encodeNat (q / Nat.minFac q)) := by
      rw [hEnc]
      exact hCof
    have hCopy' : final.stk (persistentCopyScratch M) = [] := by
      rw [hCopyBound, hInv.persistentCopyScratchEmpty]
    have hInv' : QuotientRestartStateInvariant M
        (q / Nat.minFac q) final.stk :=
      ⟨hQE, hMFE, hCopy', hNext', hCofactor'⟩
    exact ⟨final, extraSteps, hTime,
      Or.inr ⟨hLab, hVar, hQuotientGtOne, hInv', hAcc⟩,
      hExtraBound, hCopyEmpty⟩
  · obtain ⟨bit, tail, hLab, hVar, hEnc, hQE, hMFE, hNB, hCof, hAcc⟩ := hodd
    have hQuotientNeOne : q / Nat.minFac q ≠ 1 := by
      intro hOne
      rw [hOne, hOneEncoding] at hEnc
      cases hEnc
    have hQuotientGtOne : 1 < q / Nat.minFac q := by
      omega
    have hLoadOrder :
        (Computability.encodeNat (q / Nat.minFac q)).reverse =
          tail.reverse ++ [bit, true] := by
      rw [hEnc]
      simp
    have hNext' :
        final.stk (nextInputBuffer M) =
          quotientNextWord M
            (Computability.encodeNat (q / Nat.minFac q)).reverse := by
      rw [hLoadOrder]
      exact hNB
    have hCofactor' :
        final.stk (persistentCofactor M) =
          quotientCofactorWord M
            (Computability.encodeNat (q / Nat.minFac q)) := by
      rw [hEnc]
      exact hCof
    have hCopy' : final.stk (persistentCopyScratch M) = [] := by
      rw [hCopyBound, hInv.persistentCopyScratchEmpty]
    have hInv' : QuotientRestartStateInvariant M
        (q / Nat.minFac q) final.stk :=
      ⟨hQE, hMFE, hCopy', hNext', hCofactor'⟩
    exact ⟨final, extraSteps, hTime,
      Or.inr ⟨hLab, hVar, hQuotientGtOne, hInv', hAcc⟩,
      hExtraBound, hCopyEmpty⟩

/-- Strong induction on the remaining cofactor composes all timed rounds.
The total allowance is the sum of the per-round factor/dispatch allowances
selected by the one-round witnesses. This proves finite-time termination;
an explicit uniform asymptotic majorant for that sum is a separate step. -/
theorem quotientRestartFactorization_halts_evalsInTime
    (M : HighBandMinFacMachine) :
    ∀ q : ℕ, 1 < q →
      ∀ (S : QuotientControllerGadgetStacks M)
        (state : QuotientLiftGlobalState M),
        QuotientRestartStateInvariant M q S →
      ∃ final : Turing.TM2.Cfg
          (QuotientLiftGlobalAlphabet M)
          (QuotientLiftGlobalLabel M)
          (QuotientLiftGlobalState M),
        ∃ totalSteps : ℕ,
          Nonempty (StateTransition.EvalsToInTime
            (Turing.TM2.step (highBandMinFacQuotientProgram M))
            { l := some (Sum.inr (.inl (true, true)))
              var := state
              stk := S }
            (some final) totalSteps)
          ∧ final.l = none
          ∧ final.var = (highBandMinFacQuotientFinTM2 M).initialState
          ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
          ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
          ∧ final.stk (nextInputBuffer M) = []
          ∧ final.stk (persistentCofactor M) = []
          ∧ final.stk (persistentCopyScratch M) = [] := by
  intro q
  induction q using Nat.strong_induction_on with
  | _ q ih =>
      intro hq S state hInv
      obtain ⟨roundFinal, extraSteps, hRoundTime, hRoundResult⟩ :=
        quotientRestartFactorRound_successor_evalsInTime
          M q hq S state hInv
      rcases hRoundResult.1 with hTerminal | hRestart
      · rcases hTerminal with
          ⟨hLabel, hState, _hEncoding, _hAccumulator, hQuotientEmpty,
            hMinFacEmpty, hNextEmpty, hCofactorEmpty, hCopyEmpty⟩
        exact ⟨roundFinal,
          quotientRestartFactorRoundTimeBound M q
            (Computability.encodeNat q).reverse + extraSteps,
          hRoundTime, hLabel, hState, hQuotientEmpty, hMinFacEmpty,
          hNextEmpty, hCofactorEmpty, hCopyEmpty⟩
      · rcases hRestart with
          ⟨hRestartLabel, hRestartState, hNextGtOne, hNextInvariant,
            _hAccumulator⟩
        have hMinFacPrime : Nat.Prime (Nat.minFac q) :=
          Nat.minFac_prime (by omega)
        have hDecrease :
            q / Nat.minFac q < q :=
          Nat.div_lt_self (by omega) hMinFacPrime.one_lt
        obtain ⟨final, nextSteps, hNextTime, hFinalHalt, hFinalState,
            hFinalQuotientEmpty, hFinalMinFacEmpty, hFinalNextEmpty,
            hFinalCofactorEmpty, hFinalCopyScratch⟩ :=
          ih (q / Nat.minFac q) hDecrease hNextGtOne
            roundFinal.stk (quotientEmbedState M none) hNextInvariant
        obtain ⟨hRoundTimed⟩ := hRoundTime
        obtain ⟨hNextTimed⟩ := hNextTime
        let startCfg : Turing.TM2.Cfg
            (QuotientLiftGlobalAlphabet M)
            (QuotientLiftGlobalLabel M)
            (QuotientLiftGlobalState M) :=
          { l := some (Sum.inr (.inl (true, true)))
            var := state
            stk := S }
        let nextStart : Turing.TM2.Cfg
            (QuotientLiftGlobalAlphabet M)
            (QuotientLiftGlobalLabel M)
            (QuotientLiftGlobalState M) :=
          { l := some (Sum.inr (.inl (true, true)))
            var := quotientEmbedState M none
            stk := roundFinal.stk }
        have hRoundEnd : roundFinal = nextStart := by
          have key : ∀ (r : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M))
              (a : Option (QuotientLiftGlobalLabel M))
              (b : QuotientLiftGlobalState M),
              r.l = a → r.var = b →
                r = { l := a, var := b, stk := r.stk } := by
            intro r a b h1 h2
            rcases r with ⟨l, v, st⟩
            change l = a at h1
            change v = b at h2
            subst h1
            subst h2
            rfl
          exact key roundFinal _ _ hRestartLabel hRestartState
        let hRoundRun : StateTransition.EvalsTo
            (Turing.TM2.step (highBandMinFacQuotientProgram M))
            startCfg (some roundFinal) :=
          ⟨hRoundTimed.steps, hRoundTimed.evals_in_steps⟩
        obtain ⟨hRoundRun', hRoundSteps⟩ := evalsTo_cast_end hRoundRun hRoundEnd
        let hNextRun : StateTransition.EvalsTo
            (Turing.TM2.step (highBandMinFacQuotientProgram M))
            nextStart (some final) :=
          ⟨hNextTimed.steps, hNextTimed.evals_in_steps⟩
        let hAll := StateTransition.EvalsTo.trans
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          startCfg nextStart (some final) hRoundRun' hNextRun
        let roundAllowance :=
          quotientRestartFactorRoundTimeBound M q
            (Computability.encodeNat q).reverse + extraSteps
        have hAllBound :
            hAll.steps ≤ roundAllowance + nextSteps := by
          calc
            hAll.steps = hNextRun.steps + hRoundRun'.steps := rfl
            _ ≤ nextSteps + roundAllowance := by
              rw [hRoundSteps]
              exact Nat.add_le_add hNextTimed.steps_le_m hRoundTimed.steps_le_m
            _ = roundAllowance + nextSteps := Nat.add_comm _ _
        refine ⟨final, roundAllowance + nextSteps, ?_,
          hFinalHalt, hFinalState, hFinalQuotientEmpty, hFinalMinFacEmpty,
          hFinalNextEmpty, hFinalCofactorEmpty, hFinalCopyScratch⟩
        exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩

end HighBandBinaryQuotientTM2RestartFactorizationTime
end ThreeTen
end DirichletDivisor
