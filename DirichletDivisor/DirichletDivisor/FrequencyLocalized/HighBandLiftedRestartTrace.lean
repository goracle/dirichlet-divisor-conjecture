module

public import DirichletDivisor.FrequencyLocalized.HighBandMinFacLift
public import DirichletDivisor.FrequencyLocalized.HighBandRestartTrace

@[expose] public section

/-!
# Restart traces using the lifted finite minFac machine

The one-call lift is now an actual finite-alphabet TM2 with its own exact
wrapped binary input/output and a one-step return transition. This file
rebuilds the repeated-minimum-factor restart trace using that one fixed
lifted TM2 object at every node.

The result is still a sequence of canonical machine invocations, not one
uninterrupted execution: the quotient must still be moved to the input
stack, and the returned factor must still be buffered, by a concrete
wrapper controller. The purpose here is to close the gap between the
abstract restart trace and the actual lifted one-call machine, including
the accumulated one-step wrapper overhead.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- One actual timed invocation of the lifted finite minFac machine. -/
abbrev HighBandMinFacLiftRun (M : HighBandMinFacMachine) (n : ℕ) : Type :=
  Turing.TM2OutputsInTime (highBandMinFacLiftOneCallFinTM2 M)
    (highBandMinFacLiftOneCallInput M n)
    (some (highBandMinFacLiftOneCallOutput M n))
    (M.machine.time (Computability.encodeNat n).length + 1)

/-- A restarted sequence of executions of the same lifted finite TM2.
Each node records the actual lifted execution on the current cofactor. -/
inductive HighBandMinFacLiftRestartTrace (M : HighBandMinFacMachine) : ℕ → Type
  | terminal : HighBandMinFacLiftRestartTrace M 1
  | step (n : ℕ) (hn : 1 < n)
      (run : HighBandMinFacLiftRun M n)
      (tail : HighBandMinFacLiftRestartTrace M (n / Nat.minFac n)) :
      HighBandMinFacLiftRestartTrace M n

namespace HighBandMinFacLiftRestartTrace

/-- The ordered list of minimum factors emitted by the lifted restart trace. -/
def factors {M : HighBandMinFacMachine} :
    {n : ℕ} → HighBandMinFacLiftRestartTrace M n → List ℕ
  | _, .terminal => []
  | _, .step n _ _ tail => Nat.minFac n :: factors tail

/-- Number of lifted finite-machine invocations in the restart trace. -/
def calls {M : HighBandMinFacMachine} :
    {n : ℕ} → HighBandMinFacLiftRestartTrace M n → ℕ
  | _, .terminal => 0
  | _, .step _ _ _ tail => tail.calls + 1

/-- Actual number of TM2 transitions used by all lifted invocations. -/
def elapsed {M : HighBandMinFacMachine} :
    {n : ℕ} → HighBandMinFacLiftRestartTrace M n → ℕ
  | _, .terminal => 0
  | _, .step _ _ run tail => run.steps + tail.elapsed

/-- Sum of the certified per-invocation time bounds. The extra one in each
summand is the lifted wrapper's return transition. -/
def timeBudget {M : HighBandMinFacMachine} :
    {n : ℕ} → HighBandMinFacLiftRestartTrace M n → ℕ
  | _, .terminal => 0
  | _, .step n _ _ tail =>
      (M.machine.time (Computability.encodeNat n).length + 1) +
        tail.timeBudget

@[simp] theorem factors_terminal (M : HighBandMinFacMachine) :
    (HighBandMinFacLiftRestartTrace.terminal :
      HighBandMinFacLiftRestartTrace M 1).factors = [] :=
  rfl

@[simp] theorem calls_terminal (M : HighBandMinFacMachine) :
    (HighBandMinFacLiftRestartTrace.terminal :
      HighBandMinFacLiftRestartTrace M 1).calls = 0 :=
  rfl

@[simp] theorem elapsed_terminal (M : HighBandMinFacMachine) :
    (HighBandMinFacLiftRestartTrace.terminal :
      HighBandMinFacLiftRestartTrace M 1).elapsed = 0 :=
  rfl

@[simp] theorem timeBudget_terminal (M : HighBandMinFacMachine) :
    (HighBandMinFacLiftRestartTrace.terminal :
      HighBandMinFacLiftRestartTrace M 1).timeBudget = 0 :=
  rfl

/-- Every lifted restart trace emits exactly Mathlib's canonical repeated
minimum-factor list. -/
theorem factors_eq_primeFactorsList {M : HighBandMinFacMachine} :
    ∀ {n : ℕ} (t : HighBandMinFacLiftRestartTrace M n),
      t.factors = highBandRepeatedMinFacOutput n := by
  intro n t
  induction t with
  | terminal =>
      simp [HighBandMinFacLiftRestartTrace.factors,
        highBandRepeatedMinFacOutput]
  | @step n hn run tail ih =>
      have hrec :
          highBandRepeatedMinFacOutput n =
            Nat.minFac n ::
              highBandRepeatedMinFacOutput (n / Nat.minFac n) := by
        obtain ⟨k, rfl⟩ : ∃ k : ℕ, n = k + 2 := ⟨n - 2, by omega⟩
        exact highBandRepeatedMinFacOutput_add_two k
      simp only [HighBandMinFacLiftRestartTrace.factors, hrec, ih]

/-- The number of lifted calls equals the length of the returned factor list. -/
theorem calls_eq_factors_length {M : HighBandMinFacMachine} :
    ∀ {n : ℕ} (t : HighBandMinFacLiftRestartTrace M n),
      t.calls = t.factors.length := by
  intro n t
  induction t with
  | terminal => rfl
  | @step n hn run tail ih =>
      simp [HighBandMinFacLiftRestartTrace.calls,
        HighBandMinFacLiftRestartTrace.factors, ih]

/-- Every lifted invocation's actual transition count is bounded by its
certified one-call time, including the return transition. -/
theorem elapsed_le_timeBudget {M : HighBandMinFacMachine} :
    ∀ {n : ℕ} (t : HighBandMinFacLiftRestartTrace M n),
      t.elapsed ≤ t.timeBudget := by
  intro n t
  induction t with
  | terminal => rfl
  | @step n hn run tail ih =>
      simp only [HighBandMinFacLiftRestartTrace.elapsed,
        HighBandMinFacLiftRestartTrace.timeBudget]
      exact Nat.add_le_add run.steps_le_m ih

/-- Convert any abstract restart trace into actual executions of the single
lifted finite TM2. The run at each node is the proved one-call lifted run. -/
def ofOriginal {M : HighBandMinFacMachine} :
    {n : ℕ} → HighBandMinFacRestartTrace M n →
      HighBandMinFacLiftRestartTrace M n
  | _, .terminal => .terminal
  | _, .step n hn _ tail =>
      .step n hn (highBandMinFacLiftOneCall_outputs M n) (ofOriginal tail)

/-- A lifted restart trace exists for every positive input. -/
theorem exists_of_pos (M : HighBandMinFacMachine) :
    ∀ n : ℕ, 0 < n →
      Nonempty (HighBandMinFacLiftRestartTrace M n) := by
  intro n hn
  obtain ⟨t⟩ := HighBandMinFacRestartTrace.exists_of_pos M n hn
  exact ⟨ofOriginal t⟩

/-- The summed certified time of the lifted invocations is bounded by
(C n^\epsilon) times the number of calls. The additive one-step return
cost per invocation is absorbed into the same subpower envelope. -/
theorem timeBudget_le_call_envelope
    (M : HighBandMinFacMachine)
    (hM : HighBandMinFacSubexponential M)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_F : ℝ, 0 ≤ C_F ∧
      ∀ {n : ℕ} (t : HighBandMinFacLiftRestartTrace M n), 0 < n →
        (t.timeBudget : ℝ) ≤
          C_F * (n : ℝ) ^ ε * (t.calls : ℝ) := by
  obtain ⟨C_time, hC_time, hMinFac⟩ :=
    highBand_minFac_machine_rpow_envelope M hM ε hε
  refine ⟨C_time + 1, by positivity, ?_⟩
  intro n t
  induction t with
  | terminal =>
      intro hn
      simp [HighBandMinFacLiftRestartTrace.timeBudget,
        HighBandMinFacLiftRestartTrace.calls]
  | @step n hn run tail ih =>
      intro _
      have hmin : 1 < Nat.minFac n :=
        (Nat.minFac_prime (by omega : n ≠ 1)).one_lt
      have hquot_pos : 0 < n / Nat.minFac n := by
        have hmul : Nat.minFac n * (n / Nat.minFac n) = n :=
          Nat.mul_div_cancel' (Nat.minFac_dvd n)
        by_contra hq
        have hq0 : n / Nat.minFac n = 0 := Nat.eq_zero_of_not_pos hq
        rw [hq0] at hmul
        simp at hmul
        omega
      have hquot_le : n / Nat.minFac n ≤ n :=
        Nat.le_of_lt (Nat.div_lt_self (by omega) hmin)
      have hrun_time :
          (M.machine.time (Computability.encodeNat n).length : ℝ) ≤
            C_time * (n : ℝ) ^ ε :=
        hMinFac n (by omega)
      have hnreal : 1 ≤ (n : ℝ) := by
        exact_mod_cast (show 1 ≤ n by omega)
      have hpow_one : 1 ≤ (n : ℝ) ^ ε :=
        Real.one_le_rpow hnreal (le_of_lt hε)
      have hrun :
          ((M.machine.time (Computability.encodeNat n).length + 1 : ℕ) : ℝ) ≤
            (C_time + 1) * (n : ℝ) ^ ε := by
        push_cast
        nlinarith
      have hrun' :
          (M.machine.time (Computability.encodeNat n).length : ℝ) + 1 ≤
            (C_time + 1) * (n : ℝ) ^ ε := by
        exact_mod_cast hrun
      have hpow :
          (↑(n / Nat.minFac n) : ℝ) ^ ε ≤ (n : ℝ) ^ ε :=
        Real.rpow_le_rpow (by positivity)
          (by exact_mod_cast hquot_le) (by linarith)
      have htail := ih hquot_pos
      have htail' :
          (tail.timeBudget : ℝ) ≤
            (C_time + 1) * (n : ℝ) ^ ε * (tail.calls : ℝ) := by
        calc
          (tail.timeBudget : ℝ) ≤
              (C_time + 1) *
                (↑(n / Nat.minFac n) : ℝ) ^ ε *
                  (tail.calls : ℝ) := htail
          _ ≤ (C_time + 1) * (n : ℝ) ^ ε * (tail.calls : ℝ) := by
              apply mul_le_mul_of_nonneg_right _ (by positivity)
              exact mul_le_mul_of_nonneg_left hpow (by positivity)
      simp only [HighBandMinFacLiftRestartTrace.timeBudget,
        HighBandMinFacLiftRestartTrace.calls]
      push_cast
      calc
        ((M.machine.time (Computability.encodeNat n).length : ℝ) + 1) +
            (tail.timeBudget : ℝ) ≤
              (C_time + 1) * (n : ℝ) ^ ε +
                (C_time + 1) * (n : ℝ) ^ ε * (tail.calls : ℝ) :=
          add_le_add hrun' htail'
        _ = (C_time + 1) * (n : ℝ) ^ ε *
              ((tail.calls : ℝ) + 1) := by ring

/-- For every positive input, the summed certified time for the lifted
restart protocol is (O(n^\eta)) for every (eta>0). This remains a
restart-trace bound: the controller that performs quotient updates and
buffer transfers in one uninterrupted TM2 is the next construction. -/
theorem timeBudget_rpow
    (M : HighBandMinFacMachine)
    (hM : HighBandMinFacSubexponential M)
    (η : ℝ) (hη : 0 < η) :
    ∃ C : ℝ, 0 ≤ C ∧
      ∀ {n : ℕ} (t : HighBandMinFacLiftRestartTrace M n), 0 < n →
        (t.timeBudget : ℝ) ≤ C * (n : ℝ) ^ η := by
  obtain ⟨C_F, hC_F, hCall⟩ :=
    timeBudget_le_call_envelope M hM (η / 2) (by positivity)
  obtain ⟨C_tau, hC_tau, hCount⟩ :=
    highBandRepeatedMinFacOutput_length_rpow_envelope (η / 2) (by positivity)
  refine ⟨C_F * C_tau, mul_nonneg hC_F hC_tau, ?_⟩
  intro n t hn
  have hcalls_eq :
      t.calls = (highBandRepeatedMinFacOutput n).length := by
    rw [calls_eq_factors_length, factors_eq_primeFactorsList]
  have hcalls :
      (t.calls : ℝ) ≤ C_tau * (n : ℝ) ^ (η / 2) := by
    calc
      (t.calls : ℝ) ≤ ((t.calls + 1 : ℕ) : ℝ) := by
        exact_mod_cast Nat.le_succ _
      _ = (((highBandRepeatedMinFacOutput n).length + 1 : ℕ) : ℝ) := by
        rw [hcalls_eq]
      _ ≤ C_tau * (n : ℝ) ^ (η / 2) :=
        hCount n (Nat.ne_of_gt hn)
  have hhalf :
      (n : ℝ) ^ (η / 2) * (n : ℝ) ^ (η / 2) =
        (n : ℝ) ^ η := by
    rw [← Real.rpow_add (by positivity : 0 < (n : ℝ))]
    congr 1
    ring
  calc
    (t.timeBudget : ℝ) ≤
        C_F * (n : ℝ) ^ (η / 2) * (t.calls : ℝ) :=
      hCall t hn
    _ ≤ C_F * (n : ℝ) ^ (η / 2) *
        (C_tau * (n : ℝ) ^ (η / 2)) :=
      mul_le_mul_of_nonneg_left hcalls (by positivity)
    _ = (C_F * C_tau) *
        ((n : ℝ) ^ (η / 2) * (n : ℝ) ^ (η / 2)) := by ring
    _ = (C_F * C_tau) * (n : ℝ) ^ η := by rw [hhalf]

/-- The actual elapsed time of all lifted invocations satisfies the same
subpower bound as the certified time budget. -/
theorem elapsed_rpow
    (M : HighBandMinFacMachine)
    (hM : HighBandMinFacSubexponential M)
    (η : ℝ) (hη : 0 < η) :
    ∃ C : ℝ, 0 ≤ C ∧
      ∀ {n : ℕ} (t : HighBandMinFacLiftRestartTrace M n), 0 < n →
        (t.elapsed : ℝ) ≤ C * (n : ℝ) ^ η := by
  obtain ⟨C, hC, hBudget⟩ := timeBudget_rpow M hM η hη
  refine ⟨C, hC, ?_⟩
  intro n t hn
  have hElapsed : (t.elapsed : ℝ) ≤ (t.timeBudget : ℝ) := by
    exact_mod_cast elapsed_le_timeBudget t
  exact hElapsed.trans (hBudget t hn)

end HighBandMinFacLiftRestartTrace

end ThreeTen
end DirichletDivisor
