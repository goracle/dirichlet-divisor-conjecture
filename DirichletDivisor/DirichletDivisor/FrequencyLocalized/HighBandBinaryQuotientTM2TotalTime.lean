module

public import DirichletDivisor.FrequencyLocalized.HighBandMachineContract
public import DirichletDivisor.FrequencyLocalized.HighBandWindowCost
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2RestartFactorRoundTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2RestartFactorizationTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2InitialFactorizationTime
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2CleanupLengthBound

@[expose] public section

/-!
# Arithmetic envelopes for the complete repeated-factorization time

The timed TM2 proof already supplies one public-input-to-halt execution.
This module records two arithmetic facts needed to turn that existential
trace into a uniform time bound:

* every nonterminal minFac round removes exactly one entry from the canonical
  repeated-factorization output, so the round count is bounded by the
  divisor-count envelope already used in the analytic ledger;
* the square of the binary input length is bounded by n^epsilon for every
  positive epsilon, allowing the quadratic controller/division overhead to
  be absorbed into the same subpower envelope as the single-call minFac time;
* the clean-restart induction composes these uniform round budgets and gives
  a real-power bound for the total repeated-factorization time.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2TotalTime

open HighBandBinaryQuotientTM2CleanupLengthBound
open HighBandBinaryQuotientTM2RestartFactorRoundTime
open HighBandBinaryQuotientTM2RestartFactorizationTime
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2RestartIteration
open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2CompileTimeCost
open HighBandBinaryQuotientTM2InitialInput
open HighBandBinaryQuotientTM2InitialFactorizationTime

/-- One smallest-prime-factor extraction removes precisely the head of the
canonical prime-factor list. -/
theorem highBandRepeatedMinFacCount_div_minFac
    (q : ℕ) (hq : 1 < q) :
    highBandRepeatedMinFacCount q =
      highBandRepeatedMinFacCount (q / Nat.minFac q) + 1 := by
  have hq2 : 2 ≤ q := by omega
  have hrec :
      highBandRepeatedMinFacOutput q =
        Nat.minFac q ::
          highBandRepeatedMinFacOutput (q / Nat.minFac q) := by
    simpa [Nat.sub_add_cancel hq2] using
      highBandRepeatedMinFacOutput_add_two (q - 2)
  have hlen := congrArg List.length hrec
  simpa only [List.length_cons, highBandRepeatedMinFacOutput_length] using hlen

/-- Every positive binary input has a subpower bound for the square of its
bit length, with a constant depending only on epsilon. -/
theorem highBand_nat_size_add_one_sq_rpow_envelope
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_size : ℝ, 0 ≤ C_size ∧
      ∀ q : ℕ, 1 ≤ q →
        ((Nat.size q : ℝ) + 1) ^ 2 ≤
          C_size * (q : ℝ) ^ ε := by
  obtain ⟨C_log, hC_log, hLog⟩ :=
    highBand_log_add_one_sq_rpow_envelope ε hε
  let A : ℝ := 1 / Real.log 2 + 2
  have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hA : 0 ≤ A := by
    dsimp [A]
    positivity
  refine ⟨A ^ 2 * C_log, mul_nonneg (sq_nonneg A) hC_log, ?_⟩
  intro q hq
  have hqpos : 0 < q := by omega
  have hqreal : (1 : ℝ) ≤ (q : ℝ) := by exact_mod_cast hq
  have hlogNonneg : 0 ≤ Real.log (q : ℝ) := Real.log_nonneg hqreal
  have hnatLog :
      (Nat.log 2 q : ℝ) ≤ Real.log (q : ℝ) / Real.log 2 := by
    have h := Real.natLog_le_logb q 2
    rw [← Real.log_div_log] at h
    exact h
  have hsize :
      (Nat.size q : ℝ) + 1 ≤ A * (Real.log (q : ℝ) + 1) := by
    rw [highBand_nat_size_eq_log_two_add_one q hqpos]
    dsimp [A]
    have hrecip : 0 < (Real.log 2)⁻¹ := inv_pos.mpr hlog2
    have hdenom : 0 < Real.log 2 := hlog2
    push_cast
    have e : (1 / Real.log 2 + 2) * (Real.log (q : ℝ) + 1) =
        Real.log (q : ℝ) / Real.log 2 + 1 / Real.log 2 +
          2 * Real.log (q : ℝ) + 2 := by ring
    have h2 : 0 ≤ 1 / Real.log 2 := le_of_lt (one_div_pos.mpr hlog2)
    rw [e]
    linarith [hnatLog, hlogNonneg, h2]
  have hleftNonneg : 0 ≤ (Nat.size q : ℝ) + 1 := by positivity
  have hrightNonneg : 0 ≤ A * (Real.log (q : ℝ) + 1) := by
    exact mul_nonneg hA (by positivity)
  have hsq :
      ((Nat.size q : ℝ) + 1) ^ 2 ≤
        (A * (Real.log (q : ℝ) + 1)) ^ 2 := by
    nlinarith
  calc
    ((Nat.size q : ℝ) + 1) ^ 2
        ≤ (A * (Real.log (q : ℝ) + 1)) ^ 2 := hsq
    _ = A ^ 2 * (Real.log (q : ℝ) + 1) ^ 2 := by ring
    _ ≤ A ^ 2 * (C_log * (q : ℝ) ^ ε) := by
      exact mul_le_mul_of_nonneg_left (hLog q hq) (sq_nonneg A)
    _ = (A ^ 2 * C_log) * (q : ℝ) ^ ε := by ring

/-- The arithmetic coefficient absorbing compiled restoring division
and the quadratic dispatcher suffix. -/
def quotientRoundPolynomialCoefficient
    (M : HighBandMinFacMachine) : ℕ :=
  400 * (progNodeCount binaryQuotientProgram + 1)

/-- The full one-round allowance (loader, dividend preparation, one minFac
call, compiled division, and the newly proved dispatch suffix) is bounded by
the actual minFac runtime plus a fixed quadratic in the current bitlength. -/
theorem quotientRestartFactorRoundBudget_le
    (M : HighBandMinFacMachine) (q : ℕ) (hq : 1 < q) :
    let L := (Computability.encodeNat q).length
    quotientRestartFactorRoundTimeBound M q (Computability.encodeNat q).reverse +
        (2 * L + 5 * quotientDivisionStackLengthBound (L + 1) + 10)
      ≤ M.machine.time L +
        quotientRoundPolynomialCoefficient M * (L + 1) ^ 2 := by
  dsimp only
  have hqpos : 0 < q := by omega
  have hFactorSize :
      Nat.size (Nat.minFac q) ≤ Nat.size q := by
    apply Nat.size_le.mpr
    have hqPow : q < 2 ^ Nat.size q := by
      rw [highBand_nat_size_eq_log_two_add_one q hqpos]
      exact Nat.lt_pow_succ_log_self (by decide) q
    exact lt_of_le_of_lt
      (Nat.le_of_dvd hqpos (Nat.minFac_dvd q)) hqPow
  have hFactorLength :
      (Computability.encodeNat (Nat.minFac q)).length ≤
        (Computability.encodeNat q).length := by
    rw [highBand_encodeNat_length_eq_size,
      highBand_encodeNat_length_eq_size]
    exact hFactorSize
  have hLoadLength :
      (quotientNextWord M (Computability.encodeNat q).reverse).length =
        (Computability.encodeNat q).length := by
    first
      | (simp [quotientNextWord]; done)
      | (simp [quotientNextWord]
         refine Eq.trans (List.length_map ..) ?_
         exact List.length_reverse)
  simp only [quotientRestartFactorRoundTimeBound, quotientDivisionStackLengthBound,
    quotientRoundPolynomialCoefficient, hLoadLength, List.length_cons,
    List.length_reverse]
  generalize (Computability.encodeNat q).length = L at hFactorLength ⊢
  generalize (Computability.encodeNat (Nat.minFac q)).length = Lf at hFactorLength ⊢
  generalize progNodeCount binaryQuotientProgram = C
  generalize M.machine.time L = T
  nlinarith [Nat.zero_le (C * L ^ 2), Nat.zero_le (C * L), Nat.zero_le C,
    Nat.zero_le (L ^ 2), Nat.zero_le L, hFactorLength]


/-- Re-index an EvalsTo witness along an equality of end configurations,
keeping the step count. -/
private theorem evalsTo_cast_end
    {C : Type*} {step : C → Option C} {a b b' : C}
    (h : StateTransition.EvalsTo step a (some b)) (hb : b = b') :
    ∃ h' : StateTransition.EvalsTo step a (some b'), h'.steps = h.steps := by
  subst hb
  exact ⟨h, rfl⟩

/-- Exact polynomial allowance for the controller suffix following a
complete restart factor round. -/
def quotientRestartDispatcherOverhead (q : ℕ) : ℕ :=
  2 * (Computability.encodeNat q).length +
    5 * quotientDivisionStackLengthBound
      ((Computability.encodeNat q).length + 1) + 10

/-- Strong induction with a real-valued uniform one-round budget.
The total number of rounds is exactly the repeated-factorization count,
so the aggregate execution uses at most that count times the uniform
per-round allowance. -/
theorem quotientRestartFactorization_halts_evalsInTime_le_round_count_real
    (M : HighBandMinFacMachine) (N : ℕ) (T : ℝ) (hT : 0 ≤ T)
    (hRoundBudget : ∀ q : ℕ, 1 < q → q ≤ N →
      ((quotientRestartFactorRoundTimeBound M q
          (Computability.encodeNat q).reverse +
        quotientRestartDispatcherOverhead q : ℕ) : ℝ) ≤ T) :
    ∀ q : ℕ, q ≤ N → 1 < q →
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
          ∧ (totalSteps : ℝ) ≤
              (highBandRepeatedMinFacCount q : ℝ) * T
          ∧ final.stk (persistentCopyScratch M) = []
          ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
          ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
          ∧ final.stk (nextInputBuffer M) = []
          ∧ final.stk (persistentCofactor M) = [] := by
  intro q
  induction q using Nat.strong_induction_on with
  | _ q ih =>
      intro hqN hq S state hInv
      obtain ⟨roundFinal, extraSteps, hRoundTime, hRoundResult⟩ :=
        quotientRestartFactorRound_successor_evalsInTime
          M q hq S state hInv
      have hExtraBound := hRoundResult.2.1
      have hCopyBound := hRoundResult.2.2
      have hRoundAllowance :
          ((quotientRestartFactorRoundTimeBound M q
              (Computability.encodeNat q).reverse + extraSteps : ℕ) : ℝ) ≤ T := by
        have hExtraReal :
            (extraSteps : ℝ) ≤ (quotientRestartDispatcherOverhead q : ℝ) := by
          exact_mod_cast hExtraBound
        calc
          ((quotientRestartFactorRoundTimeBound M q
              (Computability.encodeNat q).reverse + extraSteps : ℕ) : ℝ)
              = (quotientRestartFactorRoundTimeBound M q
                  (Computability.encodeNat q).reverse : ℝ) +
                  (extraSteps : ℝ) := by norm_cast
          _ ≤ (quotientRestartFactorRoundTimeBound M q
                  (Computability.encodeNat q).reverse : ℝ) +
                (quotientRestartDispatcherOverhead q : ℝ) :=
              add_le_add le_rfl hExtraReal
          _ = ((quotientRestartFactorRoundTimeBound M q
                  (Computability.encodeNat q).reverse +
                quotientRestartDispatcherOverhead q : ℕ) : ℝ) := by
              norm_cast
          _ ≤ T := hRoundBudget q hq hqN
      have hCountRec :=
        highBandRepeatedMinFacCount_div_minFac q hq
      have hCountRecReal :
          (highBandRepeatedMinFacCount
            (q / Nat.minFac q) : ℝ) + 1 =
            (highBandRepeatedMinFacCount q : ℝ) := by
        exact_mod_cast hCountRec.symm
      rcases hRoundResult.1 with hTerminal | hRestart
      · rcases hTerminal with
          ⟨hLabel, hState, hEncoding, _hAccumulator, hQuotientEmpty,
            hMinFacEmpty, hNextEmpty, hCofactorEmpty, hTerminalCopyEmpty⟩
        have hCountPositive :
            1 ≤ highBandRepeatedMinFacCount q := by
          rw [hCountRec]
          omega
        have hCountPositiveReal :
            (1 : ℝ) ≤ (highBandRepeatedMinFacCount q : ℝ) := by
          exact_mod_cast hCountPositive
        have hTotalBound :
            ((quotientRestartFactorRoundTimeBound M q
                (Computability.encodeNat q).reverse + extraSteps : ℕ) : ℝ) ≤
              (highBandRepeatedMinFacCount q : ℝ) * T := by
          calc
            ((quotientRestartFactorRoundTimeBound M q
                (Computability.encodeNat q).reverse + extraSteps : ℕ) : ℝ)
                ≤ T := hRoundAllowance
            _ = 1 * T := by ring
            _ ≤ (highBandRepeatedMinFacCount q : ℝ) * T :=
              mul_le_mul_of_nonneg_right hCountPositiveReal hT
        exact ⟨roundFinal,
          quotientRestartFactorRoundTimeBound M q
            (Computability.encodeNat q).reverse + extraSteps,
          hRoundTime, hLabel, hState,
          by rw [hCopyBound, hInv.persistentCopyScratchEmpty],
          hQuotientEmpty, hMinFacEmpty, hNextEmpty, hCofactorEmpty,
          hTotalBound⟩
      · rcases hRestart with
          ⟨hRestartLabel, hRestartState, hNextGtOne, hNextInvariant,
            _hAccumulator⟩
        have hMinFacPrime : Nat.Prime (Nat.minFac q) :=
          Nat.minFac_prime (by omega)
        have hDecrease :
            q / Nat.minFac q < q :=
          Nat.div_lt_self (by omega) hMinFacPrime.one_lt
        have hNextBound : q / Nat.minFac q ≤ N := by omega
        obtain ⟨final, nextSteps, hNextTime, hFinalHalt, hFinalState,
            hFinalCopyScratch, hFinalQuotientEmpty, hFinalMinFacEmpty,
            hFinalNextEmpty, hFinalCofactorEmpty, hNextCost⟩ :=
          ih (q / Nat.minFac q) hDecrease hNextBound hNextGtOne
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
          have key : ∀ (r : Turing.TM2.Cfg
              (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M)
              (QuotientLiftGlobalState M))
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
        obtain ⟨hRoundRun', hRoundSteps⟩ :=
          evalsTo_cast_end hRoundRun hRoundEnd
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
        have hAllBoundReal :
            (hAll.steps : ℝ) ≤ (roundAllowance : ℝ) + (nextSteps : ℝ) := by
          exact_mod_cast hAllBound
        have hTotalBound :
            ((roundAllowance + nextSteps : ℕ) : ℝ) ≤
              (highBandRepeatedMinFacCount q : ℝ) * T := by
          calc
            ((roundAllowance + nextSteps : ℕ) : ℝ) =
                (roundAllowance : ℝ) + (nextSteps : ℝ) :=
              Nat.cast_add _ _
            _ ≤ T +
                (highBandRepeatedMinFacCount
                  (q / Nat.minFac q) : ℝ) * T :=
              add_le_add hRoundAllowance hNextCost
            _ = ((highBandRepeatedMinFacCount
                  (q / Nat.minFac q) : ℝ) + 1) * T := by ring
            _ = (highBandRepeatedMinFacCount q : ℝ) * T := by
              rw [← hCountRecReal]
        refine ⟨final, roundAllowance + nextSteps, ?_, hFinalHalt,
          hFinalState, hFinalCopyScratch, hFinalQuotientEmpty,
          hFinalMinFacEmpty, hFinalNextEmpty, hFinalCofactorEmpty, hTotalBound⟩
        exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩

theorem quotientRestartFactorRoundBudget_rpow_envelope
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_round : ℝ, 0 ≤ C_round ∧
      ∀ q : ℕ, 1 < q →
        ((quotientRestartFactorRoundTimeBound M q
            (Computability.encodeNat q).reverse +
          quotientRestartDispatcherOverhead q : ℕ) : ℝ) ≤
            C_round * (q : ℝ) ^ ε := by
  obtain ⟨C_time, hC_time, hTimeBound⟩ :=
    highBand_subexponential_bit_time_rpow_envelope
      M.machine.time hTime ε hε
  obtain ⟨C_size, hC_size, hSizeBound⟩ :=
    highBand_nat_size_add_one_sq_rpow_envelope ε hε
  let C_round := C_time +
    (quotientRoundPolynomialCoefficient M : ℝ) * C_size
  have hC_round : 0 ≤ C_round := by
    dsimp [C_round]
    positivity
  refine ⟨C_round, hC_round, ?_⟩
  intro q hq
  have hqpos : 0 < q := by omega
  let L := (Computability.encodeNat q).length
  have hL : L = Nat.size q := by
    simp [L, highBand_encodeNat_length_eq_size]
  have hTimeL :
      (M.machine.time L : ℝ) ≤
        C_time * (q : ℝ) ^ ε := by
    simpa [L, highBand_encodeNat_length_eq_size] using
      hTimeBound q (by omega)
  have hSizeL :
      ((L : ℝ) + 1) ^ 2 ≤
        C_size * (q : ℝ) ^ ε := by
    simpa [L, hL] using
      hSizeBound q (by omega)
  have hRoundNat :=
    quotientRestartFactorRoundBudget_le M q hq
  have hRoundReal :
      ((quotientRestartFactorRoundTimeBound M q
          (Computability.encodeNat q).reverse +
        quotientRestartDispatcherOverhead q : ℕ) : ℝ) ≤
        (M.machine.time L : ℝ) +
          (quotientRoundPolynomialCoefficient M : ℝ) *
            ((L : ℝ) + 1) ^ 2 := by
    exact_mod_cast hRoundNat
  calc
    ((quotientRestartFactorRoundTimeBound M q
        (Computability.encodeNat q).reverse +
      quotientRestartDispatcherOverhead q : ℕ) : ℝ)
        ≤ (M.machine.time L : ℝ) +
            (quotientRoundPolynomialCoefficient M : ℝ) *
              ((L : ℝ) + 1) ^ 2 := hRoundReal
    _ ≤ C_time * (q : ℝ) ^ ε +
          (quotientRoundPolynomialCoefficient M : ℝ) *
            (C_size * (q : ℝ) ^ ε) := by
      exact add_le_add hTimeL
        (mul_le_mul_of_nonneg_left hSizeL (by positivity))
    _ = C_round * (q : ℝ) ^ ε := by
      dsimp [C_round]
      ring

/-- Subexponential minFac time, together with the quadratic controller
bound, gives a subpower bound for the complete clean-restart factorization.
The `2*epsilon` exponent accounts for the product of the round count and
the uniform per-round envelope. -/
theorem quotientRestartFactorization_halts_evalsInTime_rpow_envelope
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_restart : ℝ, 0 ≤ C_restart ∧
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
              ∧ final.stk (persistentCopyScratch M) = []
              ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
              ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
              ∧ final.stk (nextInputBuffer M) = []
              ∧ final.stk (persistentCofactor M) = []
              ∧ (totalSteps : ℝ) ≤
                  C_restart * (q : ℝ) ^ (2 * ε) := by
  obtain ⟨C_round, hC_round, hRound⟩ :=
    quotientRestartFactorRoundBudget_rpow_envelope M hTime ε hε
  obtain ⟨C_count, hC_count, hCount⟩ :=
    highBand_repeated_minFac_count_rpow_envelope ε hε
  let C_restart := C_round * C_count
  have hC_restart : 0 ≤ C_restart := by
    dsimp [C_restart]
    positivity
  refine ⟨C_restart, hC_restart, ?_⟩
  intro q hq S state hInv
  have hqpos : q ≠ 0 := by omega
  have hqreal : (1 : ℝ) ≤ (q : ℝ) := by
    exact_mod_cast (show 1 ≤ q by omega)
  have hCountPlus :
      ((highBandRepeatedMinFacCount q + 1 : ℕ) : ℝ) ≤
        C_count * (q : ℝ) ^ ε := by
    exact hCount q (by omega)
  have hCount :
      (highBandRepeatedMinFacCount q : ℝ) ≤
        C_count * (q : ℝ) ^ ε := by
    have hCountOne : (0 : ℝ) ≤ 1 := by norm_num
    push_cast at hCountPlus
    linarith
  let Treal := C_round * (q : ℝ) ^ ε
  have hTnonneg : 0 ≤ Treal := by
    dsimp [Treal]
    positivity
  have hRoundBudget : ∀ r : ℕ, 1 < r → r ≤ q →
      ((quotientRestartFactorRoundTimeBound M r
          (Computability.encodeNat r).reverse +
        quotientRestartDispatcherOverhead r : ℕ) : ℝ) ≤ Treal := by
    intro r hr hle
    have hRoundReal := hRound r hr
    have hrreal : (r : ℝ) ≤ (q : ℝ) := by exact_mod_cast hle
    have hrPower :
        (r : ℝ) ^ ε ≤ (q : ℝ) ^ ε :=
      Real.rpow_le_rpow (by positivity) hrreal hε.le
    calc
      ((quotientRestartFactorRoundTimeBound M r
          (Computability.encodeNat r).reverse +
        quotientRestartDispatcherOverhead r : ℕ) : ℝ)
          ≤ C_round * (r : ℝ) ^ ε := hRoundReal
      _ ≤ C_round * (q : ℝ) ^ ε := by
        exact mul_le_mul_of_nonneg_left hrPower hC_round
      _ = Treal := by rfl
  obtain ⟨final, totalSteps, hRun, hHalt, hFinalState, hFinalCopyScratch,
      hFinalQuotientEmpty, hFinalMinFacEmpty, hFinalNextEmpty,
      hFinalCofactorEmpty, hStepsBound⟩ :=
    quotientRestartFactorization_halts_evalsInTime_le_round_count_real
      M q Treal hTnonneg hRoundBudget q (Nat.le_refl q) hq S state hInv
  have hTotal :
      (totalSteps : ℝ) ≤
        C_count * C_round * (q : ℝ) ^ (2 * ε) := by
    calc
      (totalSteps : ℝ) ≤
          (highBandRepeatedMinFacCount q : ℝ) * Treal :=
        hStepsBound
      _ ≤ (C_count * (q : ℝ) ^ ε) * Treal := by
        exact mul_le_mul_of_nonneg_right hCount hTnonneg
      _ = C_count * C_round *
            ((q : ℝ) ^ ε * (q : ℝ) ^ ε) := by
        dsimp [Treal]
        ring
      _ = C_count * C_round * (q : ℝ) ^ (ε + ε) := by
        rw [← Real.rpow_add (by linarith : (0 : ℝ) < (q : ℝ))]
      _ = C_count * C_round * (q : ℝ) ^ (2 * ε) := by
        rw [show ε + ε = 2 * ε by ring]
  refine ⟨final, totalSteps, hRun, hHalt, hFinalState, hFinalCopyScratch,
    hFinalQuotientEmpty, hFinalMinFacEmpty, hFinalNextEmpty,
    hFinalCofactorEmpty, ?_⟩
  calc
    (totalSteps : ℝ) ≤ C_count * C_round * (q : ℝ) ^ (2 * ε) := hTotal
    _ = C_restart * (q : ℝ) ^ (2 * ε) := by
      dsimp [C_restart]
      ring


/-- The first public round (prelude, first minFac call, first compiled division,
and the dispatcher suffix) is bounded by the minFac bit-time plus the same
fixed quadratic. -/
theorem quotientInitialRoundBudget_le
    (M : HighBandMinFacMachine) (n : ℕ) (hn : 0 < n) :
    quotientInitialDivisionTimeBound M n +
        (2 * ((Computability.encodeNat n).length + 1) +
          5 * quotientDivisionStackLengthBound
            ((Computability.encodeNat n).length + 1) + 10)
      ≤ M.machine.time (Computability.encodeNat n).length +
        quotientRoundPolynomialCoefficient M *
          ((Computability.encodeNat n).length + 1) ^ 2 := by
  have hFactorSize :
      Nat.size (Nat.minFac n) ≤ Nat.size n := by
    apply Nat.size_le.mpr
    have hnPow : n < 2 ^ Nat.size n := by
      rw [highBand_nat_size_eq_log_two_add_one n hn]
      exact Nat.lt_pow_succ_log_self (by decide) n
    exact lt_of_le_of_lt
      (Nat.le_of_dvd hn (Nat.minFac_dvd n)) hnPow
  have hFactorLength :
      (Computability.encodeNat (Nat.minFac n)).length ≤
        (Computability.encodeNat n).length := by
    rw [highBand_encodeNat_length_eq_size,
      highBand_encodeNat_length_eq_size]
    exact hFactorSize
  simp only [quotientInitialDivisionTimeBound, quotientDivisionStackLengthBound,
    quotientRoundPolynomialCoefficient, List.length_cons, List.length_reverse]
  generalize (Computability.encodeNat n).length = L at hFactorLength ⊢
  generalize (Computability.encodeNat (Nat.minFac n)).length = Lf at hFactorLength ⊢
  generalize progNodeCount binaryQuotientProgram = C
  generalize M.machine.time L = T
  nlinarith [Nat.zero_le (C * L ^ 2), Nat.zero_le (C * L), Nat.zero_le C,
    Nat.zero_le (L ^ 2), Nat.zero_le L, hFactorLength]

theorem quotientInitialRoundBudget_rpow_envelope
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_init : ℝ, 0 ≤ C_init ∧
      ∀ n : ℕ, 0 < n →
        ((quotientInitialDivisionTimeBound M n +
          (2 * ((Computability.encodeNat n).length + 1) +
            5 * quotientDivisionStackLengthBound
              ((Computability.encodeNat n).length + 1) + 10) : ℕ) : ℝ) ≤
            C_init * (n : ℝ) ^ ε := by
  obtain ⟨C_time, hC_time, hTimeBound⟩ :=
    highBand_subexponential_bit_time_rpow_envelope
      M.machine.time hTime ε hε
  obtain ⟨C_size, hC_size, hSizeBound⟩ :=
    highBand_nat_size_add_one_sq_rpow_envelope ε hε
  let C_init := C_time +
    (quotientRoundPolynomialCoefficient M : ℝ) * C_size
  have hC_init : 0 ≤ C_init := by
    dsimp [C_init]
    positivity
  refine ⟨C_init, hC_init, ?_⟩
  intro n hn
  let L := (Computability.encodeNat n).length
  have hL : L = Nat.size n := by
    simp [L, highBand_encodeNat_length_eq_size]
  have hTimeL :
      (M.machine.time L : ℝ) ≤ C_time * (n : ℝ) ^ ε := by
    simpa [L, highBand_encodeNat_length_eq_size] using
      hTimeBound n (by omega)
  have hSizeL :
      ((L : ℝ) + 1) ^ 2 ≤ C_size * (n : ℝ) ^ ε := by
    simpa [L, hL] using hSizeBound n (by omega)
  have hRoundNat := quotientInitialRoundBudget_le M n hn
  have hRoundReal :
      ((quotientInitialDivisionTimeBound M n +
          (2 * ((Computability.encodeNat n).length + 1) +
            5 * quotientDivisionStackLengthBound
              ((Computability.encodeNat n).length + 1) + 10) : ℕ) : ℝ) ≤
        (M.machine.time L : ℝ) +
          (quotientRoundPolynomialCoefficient M : ℝ) * ((L : ℝ) + 1) ^ 2 := by
    exact_mod_cast hRoundNat
  calc
    ((quotientInitialDivisionTimeBound M n +
          (2 * ((Computability.encodeNat n).length + 1) +
            5 * quotientDivisionStackLengthBound
              ((Computability.encodeNat n).length + 1) + 10) : ℕ) : ℝ)
        ≤ (M.machine.time L : ℝ) +
          (quotientRoundPolynomialCoefficient M : ℝ) * ((L : ℝ) + 1) ^ 2 :=
      hRoundReal
    _ ≤ C_time * (n : ℝ) ^ ε +
          (quotientRoundPolynomialCoefficient M : ℝ) *
            (C_size * (n : ℝ) ^ ε) := by
      exact add_le_add hTimeL
        (mul_le_mul_of_nonneg_left hSizeL (by positivity))
    _ = C_init * (n : ℝ) ^ ε := by
      dsimp [C_init]
      ring

/-- Generic real-valued composition of the public first round with the
uniform restart induction. -/
theorem quotientInitialFactorization_halts_evalsInTime_le_real
    (M : HighBandMinFacMachine) (n : ℕ) (hn : 0 < n)
    (T0 T : ℝ) (hT : 0 ≤ T)
    (hInitBudget :
      ((quotientInitialDivisionTimeBound M n +
          (2 * ((Computability.encodeNat n).length + 1) +
            5 * quotientDivisionStackLengthBound
              ((Computability.encodeNat n).length + 1) + 10) : ℕ) : ℝ) ≤ T0)
    (hRoundBudget : ∀ r : ℕ, 1 < r → r ≤ n →
      ((quotientRestartFactorRoundTimeBound M r
          (Computability.encodeNat r).reverse +
        quotientRestartDispatcherOverhead r : ℕ) : ℝ) ≤ T) :
    ∃ final : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M),
      ∃ totalSteps : ℕ,
        Nonempty (StateTransition.EvalsToInTime
          (Turing.TM2.step (highBandMinFacQuotientProgram M))
          (Turing.initList (highBandMinFacQuotientFinTM2 M)
            (highBandMinFacQuotientInput M n))
          (some final) totalSteps)
        ∧ final.l = none
        ∧ final.var = (highBandMinFacQuotientFinTM2 M).initialState
        ∧ final.stk (persistentCopyScratch M) = []
        ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
        ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
        ∧ final.stk (nextInputBuffer M) = []
        ∧ final.stk (persistentCofactor M) = []
        ∧ (totalSteps : ℝ) ≤
            T0 + (highBandRepeatedMinFacCount (n / Nat.minFac n) : ℝ) * T := by
  classical
  obtain ⟨roundFinal, extraSteps, hRoundTime, hRoundResult⟩ :=
    quotientInitialFactorRound_successor_evalsInTime M n hn
  have hExtra := hRoundResult.2.1
  have hFirstCopyScratch := hRoundResult.2.2
  have hAllowance :
      ((quotientInitialDivisionTimeBound M n + extraSteps : ℕ) : ℝ) ≤ T0 := by
    refine le_trans ?_ hInitBudget
    exact_mod_cast Nat.add_le_add_left hExtra _
  have hCountNonneg :
      0 ≤ (highBandRepeatedMinFacCount (n / Nat.minFac n) : ℝ) * T :=
    mul_nonneg (Nat.cast_nonneg _) hT
  rcases hRoundResult.1 with hTerminal | hRestart
  · rcases hTerminal with
        ⟨hHalt, hState, _hEncoding, hQuotientEmpty, hMinFacEmpty,
          hNextEmpty, hCofactorEmpty, hTerminalCopyEmpty⟩
    refine ⟨roundFinal, quotientInitialDivisionTimeBound M n + extraSteps,
      hRoundTime, hHalt, hState, hTerminalCopyEmpty, hQuotientEmpty,
      hMinFacEmpty, hNextEmpty, hCofactorEmpty, ?_⟩
    linarith
  · rcases hRestart with
      ⟨hRestartLabel, hRestartState, hNextGtOne, hNextInvariant⟩
    have hMinFacPrime : Nat.Prime (Nat.minFac n) :=
      Nat.minFac_prime (by
        rintro rfl
        simp at hNextGtOne)
    have hDecrease : n / Nat.minFac n < n :=
      Nat.div_lt_self hn hMinFacPrime.one_lt
    obtain ⟨final, nextSteps, hNextTime, hFinalHalt, hFinalState,
        hFinalCopyScratch, hFinalQuotientEmpty, hFinalMinFacEmpty,
        hFinalNextEmpty, hFinalCofactorEmpty, hNextCost⟩ :=
      quotientRestartFactorization_halts_evalsInTime_le_round_count_real
        M n T hT hRoundBudget (n / Nat.minFac n) hDecrease.le hNextGtOne
        roundFinal.stk (quotientEmbedState M none) hNextInvariant
    obtain ⟨hRoundTimed⟩ := hRoundTime
    obtain ⟨hNextTimed⟩ := hNextTime
    let startCfg : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M) :=
      Turing.initList (highBandMinFacQuotientFinTM2 M)
        (highBandMinFacQuotientInput M n)
    let nextStart : Turing.TM2.Cfg
        (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M)
        (QuotientLiftGlobalState M) :=
      { l := some (Sum.inr (.inl (true, true)))
        var := quotientEmbedState M none
        stk := roundFinal.stk }
    have hRoundEnd : roundFinal = nextStart := by
      have key : ∀ (r : Turing.TM2.Cfg
          (QuotientLiftGlobalAlphabet M)
          (QuotientLiftGlobalLabel M)
          (QuotientLiftGlobalState M))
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
    obtain ⟨hRoundRun', hRoundSteps⟩ :=
      evalsTo_cast_end hRoundRun hRoundEnd
    let hNextRun : StateTransition.EvalsTo
        (Turing.TM2.step (highBandMinFacQuotientProgram M))
        nextStart (some final) :=
      ⟨hNextTimed.steps, hNextTimed.evals_in_steps⟩
    let hAll := StateTransition.EvalsTo.trans
      (Turing.TM2.step (highBandMinFacQuotientProgram M))
      startCfg nextStart (some final) hRoundRun' hNextRun
    let roundAllowance :=
      quotientInitialDivisionTimeBound M n + extraSteps
    have hAllBound : hAll.steps ≤ roundAllowance + nextSteps := by
      calc
        hAll.steps = hNextRun.steps + hRoundRun'.steps := rfl
        _ ≤ nextSteps + roundAllowance := by
          rw [hRoundSteps]
          exact Nat.add_le_add hNextTimed.steps_le_m hRoundTimed.steps_le_m
        _ = roundAllowance + nextSteps := Nat.add_comm _ _
    refine ⟨final, roundAllowance + nextSteps, ?_, hFinalHalt,
      hFinalState, hFinalCopyScratch, hFinalQuotientEmpty,
      hFinalMinFacEmpty, hFinalNextEmpty, hFinalCofactorEmpty, ?_⟩
    · exact ⟨⟨⟨hAll.steps, hAll.evals_in_steps⟩, hAllBound⟩⟩
    · calc
        ((roundAllowance + nextSteps : ℕ) : ℝ) =
            (roundAllowance : ℝ) + (nextSteps : ℝ) := Nat.cast_add _ _
        _ ≤ T0 + (highBandRepeatedMinFacCount (n / Nat.minFac n) : ℝ) * T :=
          add_le_add hAllowance hNextCost

/-- Under subexponential minFac bit time, the full public-input factorization
halts in at most `C * n^(2*epsilon)` steps. -/
theorem quotientInitialFactorization_halts_evalsInTime_rpow_envelope
    (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_total : ℝ, 0 ≤ C_total ∧
      ∀ n : ℕ, 0 < n →
        ∃ final : Turing.TM2.Cfg
            (QuotientLiftGlobalAlphabet M)
            (QuotientLiftGlobalLabel M)
            (QuotientLiftGlobalState M),
          ∃ totalSteps : ℕ,
            Nonempty (StateTransition.EvalsToInTime
              (Turing.TM2.step (highBandMinFacQuotientProgram M))
              (Turing.initList (highBandMinFacQuotientFinTM2 M)
                (highBandMinFacQuotientInput M n))
              (some final) totalSteps)
            ∧ final.l = none
            ∧ final.var = (highBandMinFacQuotientFinTM2 M).initialState
            ∧ final.stk (persistentCopyScratch M) = []
            ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
            ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
            ∧ final.stk (nextInputBuffer M) = []
            ∧ final.stk (persistentCofactor M) = []
            ∧ (totalSteps : ℝ) ≤ C_total * (n : ℝ) ^ (2 * ε) := by
  obtain ⟨C_init, hC_init, hInit⟩ :=
    quotientInitialRoundBudget_rpow_envelope M hTime ε hε
  obtain ⟨C_round, hC_round, hRound⟩ :=
    quotientRestartFactorRoundBudget_rpow_envelope M hTime ε hε
  obtain ⟨C_count, hC_count, hCount⟩ :=
    highBand_repeated_minFac_count_rpow_envelope ε hε
  refine ⟨C_init + C_count * C_round, by positivity, ?_⟩
  intro n hn
  have hnreal : (1 : ℝ) ≤ (n : ℝ) := by
    exact_mod_cast (show 1 ≤ n by omega)
  have hnpos : (0 : ℝ) < (n : ℝ) := by linarith
  have hpow : (n : ℝ) ^ ε ≤ (n : ℝ) ^ (2 * ε) :=
    Real.rpow_le_rpow_of_exponent_le hnreal (by linarith)
  have hpow2 : (n : ℝ) ^ ε * (n : ℝ) ^ ε = (n : ℝ) ^ (2 * ε) := by
    rw [← Real.rpow_add hnpos]
    rw [show ε + ε = 2 * ε by ring]
  let Treal := C_round * (n : ℝ) ^ ε
  have hTnonneg : 0 ≤ Treal := by
    dsimp [Treal]
    positivity
  have hRoundBudget : ∀ r : ℕ, 1 < r → r ≤ n →
      ((quotientRestartFactorRoundTimeBound M r
          (Computability.encodeNat r).reverse +
        quotientRestartDispatcherOverhead r : ℕ) : ℝ) ≤ Treal := by
    intro r hr hle
    have hRoundReal := hRound r hr
    have hrreal : (r : ℝ) ≤ (n : ℝ) := by exact_mod_cast hle
    have hrPower : (r : ℝ) ^ ε ≤ (n : ℝ) ^ ε :=
      Real.rpow_le_rpow (by positivity) hrreal hε.le
    calc
      ((quotientRestartFactorRoundTimeBound M r
          (Computability.encodeNat r).reverse +
        quotientRestartDispatcherOverhead r : ℕ) : ℝ)
          ≤ C_round * (r : ℝ) ^ ε := hRoundReal
      _ ≤ C_round * (n : ℝ) ^ ε :=
        mul_le_mul_of_nonneg_left hrPower hC_round
      _ = Treal := rfl
  obtain ⟨final, totalSteps, hRun, hHalt, hFinalState, hFinalCopyScratch,
      hFinalQuotientEmpty, hFinalMinFacEmpty, hFinalNextEmpty,
      hFinalCofactorEmpty, hBound⟩ :=
    quotientInitialFactorization_halts_evalsInTime_le_real
      M n hn (C_init * (n : ℝ) ^ ε) Treal hTnonneg (hInit n hn) hRoundBudget
  refine ⟨final, totalSteps, hRun, hHalt, hFinalState, hFinalCopyScratch,
    hFinalQuotientEmpty, hFinalMinFacEmpty, hFinalNextEmpty,
    hFinalCofactorEmpty, ?_⟩
  -- the cofactor count is at most the full repeated-factorization count
  have hCountMono :
      (highBandRepeatedMinFacCount (n / Nat.minFac n) : ℝ) ≤
        C_count * (n : ℝ) ^ ε := by
    by_cases hn1 : 1 < n
    · have hrec := highBandRepeatedMinFacCount_div_minFac n hn1
      have hplus := hCount n (by omega)
      have hrecReal :
          (highBandRepeatedMinFacCount n : ℝ) =
            (highBandRepeatedMinFacCount (n / Nat.minFac n) : ℝ) + 1 := by
        exact_mod_cast hrec
      push_cast at hplus
      linarith
    · have hn1' : n = 1 := by omega
      subst hn1'
      have hz : highBandRepeatedMinFacCount (1 / Nat.minFac 1) = 0 := by
        simp [highBandRepeatedMinFacCount]
      rw [hz]
      simp only [Nat.cast_zero]
      positivity
  calc
    (totalSteps : ℝ)
        ≤ C_init * (n : ℝ) ^ ε +
          (highBandRepeatedMinFacCount (n / Nat.minFac n) : ℝ) * Treal :=
      hBound
    _ ≤ C_init * (n : ℝ) ^ ε + (C_count * (n : ℝ) ^ ε) * Treal := by
      exact add_le_add le_rfl
        (mul_le_mul_of_nonneg_right hCountMono hTnonneg)
    _ = C_init * (n : ℝ) ^ ε +
          C_count * C_round * ((n : ℝ) ^ ε * (n : ℝ) ^ ε) := by
      dsimp [Treal]
      ring
    _ = C_init * (n : ℝ) ^ ε +
          C_count * C_round * (n : ℝ) ^ (2 * ε) := by
      rw [hpow2]
    _ ≤ C_init * (n : ℝ) ^ (2 * ε) +
          C_count * C_round * (n : ℝ) ^ (2 * ε) := by
      exact add_le_add (mul_le_mul_of_nonneg_left hpow hC_init) le_rfl
    _ = (C_init + C_count * C_round) * (n : ℝ) ^ (2 * ε) := by ring

end HighBandBinaryQuotientTM2TotalTime
end ThreeTen
end DirichletDivisor
