module

public import DirichletDivisor.FrequencyLocalized.HighBandMachineContract

@[expose] public section

/-!
# Certified repeated-call traces for the high-band minimum-factor machine

HighBandMinFacMachine is one fixed finite-alphabet TM2 machine computing
Nat.minFac. The structure below records the actual TM2OutputsInTime execution
witness at every successive cofactor

  n, n / minFac n, (n / minFac n) / minFac (n / minFac n), ...

until the cofactor reaches one.

This is a restart protocol: every call starts from the machine's canonical
initList configuration and ends at its canonical haltList configuration.
The file proves that the recorded outputs are exactly primeFactorsList n,
and bounds the sum of the actual TM2 step counts. It does NOT yet compile the
restart protocol into one combined TM2 transition table.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The actual timed TM2 execution of the fixed minimum-factor machine on n. -/
abbrev HighBandMinFacRun (M : HighBandMinFacMachine) (n : ℕ) : Type :=
  Turing.TM2OutputsInTime M.machine.tm
    (List.map M.machine.inputAlphabet.invFun (Computability.encodeNat n))
    (some (List.map M.machine.outputAlphabet.invFun
      (Computability.encodeNat (Nat.minFac n))))
    (M.machine.time (Computability.encodeNat n).length)

/-- A restarted sequence of calls. The terminal state is cofactor one; every
step records one actual timed TM2 execution, then recurses on the exact
quotient by the minimum factor. -/
inductive HighBandMinFacRestartTrace (M : HighBandMinFacMachine) : ℕ → Type
  | terminal : HighBandMinFacRestartTrace M 1
  | step (n : ℕ) (hn : 1 < n)
      (run : HighBandMinFacRun M n)
      (tail : HighBandMinFacRestartTrace M (n / Nat.minFac n)) :
      HighBandMinFacRestartTrace M n

namespace HighBandMinFacRestartTrace

/-- The ordered list of factors returned by a restarted trace. -/
def factors {M : HighBandMinFacMachine} :
    {n : ℕ} → HighBandMinFacRestartTrace M n → List ℕ
  | _, .terminal => []
  | _, .step n _ _ tail => Nat.minFac n :: factors tail

/-- Number of actual minimum-factor invocations in the trace. -/
def calls {M : HighBandMinFacMachine} :
    {n : ℕ} → HighBandMinFacRestartTrace M n → ℕ
  | _, .terminal => 0
  | _, .step _ _ _ tail => tail.calls + 1

/-- Sum of the actual TM2 step counts in the restarted execution trace. -/
def elapsed {M : HighBandMinFacMachine} :
    {n : ℕ} → HighBandMinFacRestartTrace M n → ℕ
  | _, .terminal => 0
  | _, .step _ _ run tail => run.steps + tail.elapsed

@[simp] theorem factors_terminal (M : HighBandMinFacMachine) :
    (HighBandMinFacRestartTrace.terminal : HighBandMinFacRestartTrace M 1).factors = [] :=
  rfl

@[simp] theorem calls_terminal (M : HighBandMinFacMachine) :
    (HighBandMinFacRestartTrace.terminal : HighBandMinFacRestartTrace M 1).calls = 0 :=
  rfl

@[simp] theorem elapsed_terminal (M : HighBandMinFacMachine) :
    (HighBandMinFacRestartTrace.terminal : HighBandMinFacRestartTrace M 1).elapsed = 0 :=
  rfl

/-- Every trace emits precisely Mathlib's canonical repeated-minimum-factor
list. In particular, no factor is dropped or duplicated by the restart
protocol. -/
theorem factors_eq_primeFactorsList {M : HighBandMinFacMachine} :
    ∀ {n : ℕ} (t : HighBandMinFacRestartTrace M n),
      t.factors = highBandRepeatedMinFacOutput n := by
  intro n t
  induction t with
  | terminal =>
      simp [HighBandMinFacRestartTrace.factors, highBandRepeatedMinFacOutput]
  | @step n hn run tail ih =>
      have hrec :
          highBandRepeatedMinFacOutput n =
            Nat.minFac n ::
              highBandRepeatedMinFacOutput (n / Nat.minFac n) := by
        obtain ⟨k, rfl⟩ : ∃ k : ℕ, n = k + 2 := ⟨n - 2, by omega⟩
        exact highBandRepeatedMinFacOutput_add_two k
      simp only [HighBandMinFacRestartTrace.factors, hrec, ih]

/-- The number of calls is exactly the length of the canonical factor list. -/
theorem calls_eq_factors_length {M : HighBandMinFacMachine} :
    ∀ {n : ℕ} (t : HighBandMinFacRestartTrace M n),
      t.calls = t.factors.length := by
  intro n t
  induction t with
  | terminal => rfl
  | @step n hn run tail ih =>
      simp [HighBandMinFacRestartTrace.calls,
        HighBandMinFacRestartTrace.factors, ih]

/-- The restarted execution emits prime factors only. -/
theorem factors_all_prime {M : HighBandMinFacMachine} :
    ∀ {n : ℕ} (t : HighBandMinFacRestartTrace M n),
      ∀ p ∈ t.factors, Nat.Prime p := by
  intro n t
  induction t with
  | terminal => simp [HighBandMinFacRestartTrace.factors]
  | @step n hn run tail ih =>
      intro p hp
      simp only [HighBandMinFacRestartTrace.factors, List.mem_cons] at hp
      rcases hp with rfl | hp
      · exact Nat.minFac_prime (by omega)
      · exact ih p hp

/-- The product of all factors emitted by the restarted executions is the
original positive input. -/
theorem factors_prod_eq {M : HighBandMinFacMachine} :
    ∀ {n : ℕ} (t : HighBandMinFacRestartTrace M n),
      t.factors.prod = n := by
  intro n t
  induction t with
  | terminal => simp [HighBandMinFacRestartTrace.factors]
  | @step n hn run tail ih =>
      rw [HighBandMinFacRestartTrace.factors, List.prod_cons, ih]
      exact Nat.mul_div_cancel' (Nat.minFac_dvd n)


/-- A list of integers all at least two has product at least two to the
length of the list. -/
private theorem two_pow_length_le_prod :
    ∀ l : List ℕ, (∀ p ∈ l, 2 ≤ p) → 2 ^ l.length ≤ l.prod
  | [], _ => by simp
  | p :: ps, hl => by
      have hp : 2 ≤ p := hl p (by simp)
      have hps : ∀ q ∈ ps, 2 ≤ q := by
        intro q hq
        exact hl q (by simp [hq])
      have hrec := two_pow_length_le_prod ps hps
      calc
        2 ^ (p :: ps).length = 2 ^ (ps.length + 1) := by simp
        _ = 2 ^ ps.length * 2 := by rw [pow_succ]
        _ ≤ ps.prod * p := Nat.mul_le_mul hrec hp
        _ = (p :: ps).prod := by simp [Nat.mul_comm]

/-- A restarted minimum-factor trace uses at most log₂(n) calls. Each
emitted factor is prime (hence at least two), while their product is the
original input. This gives a bit-length-sized deterministic loop budget. -/
theorem calls_le_nat_log_two {M : HighBandMinFacMachine} :
    ∀ {n : ℕ} (t : HighBandMinFacRestartTrace M n), 0 < n →
      t.calls ≤ Nat.log 2 n := by
  intro n t hn
  rw [calls_eq_factors_length t]
  have hpow : 2 ^ t.factors.length ≤ t.factors.prod := by
    apply two_pow_length_le_prod
    intro p hp
    exact (factors_all_prime t p hp).two_le
  rw [factors_prod_eq t] at hpow
  exact Nat.le_log_of_pow_le (by decide : 1 < 2) hpow

/-- The number of restarted calls is strictly smaller than the binary input
size. In particular, a source-language loop bounded by Nat.size n suffices
to execute every call and its final termination check. -/
theorem calls_lt_input_size {M : HighBandMinFacMachine} :
    ∀ {n : ℕ} (t : HighBandMinFacRestartTrace M n), 0 < n →
      t.calls < Nat.size n := by
  intro n t hn
  have hcalls := calls_le_nat_log_two t hn
  rw [highBand_nat_size_eq_log_two_add_one n hn]
  omega


/-- Binary storage needed for the emitted factors, reserving one delimiter
cell after each encoded factor. This is the size of the concatenated output
buffer when factor boundaries are explicitly marked. -/
def encodedFactorStorageCells {M : HighBandMinFacMachine} {n : ℕ}
    (t : HighBandMinFacRestartTrace M n) : ℕ :=
  (t.factors.map (fun p => (Computability.encodeNat p).length + 1)).sum

/-- A list of nonnegative entries individually bounded by B has total sum at
most its length times B. -/
private theorem list_sum_le_length_mul_bound
    (l : List ℕ) (B : ℕ) (h : ∀ x ∈ l, x ≤ B) :
    l.sum ≤ l.length * B := by
  induction l with
  | nil => simp
  | cons a l ih =>
      have ha : a ≤ B := h a (by simp)
      have htail : ∀ x ∈ l, x ≤ B := by
        intro x hx
        exact h x (by simp [hx])
      have hsum := ih htail
      simp only [List.sum_cons, List.length_cons, Nat.add_mul, one_mul]
      omega

/-- The full encoded factor list, including one delimiter cell per factor,
uses at most L(L+1) cells, where L is the original input bit length.

Each factor divides the original input and therefore has at most L bits.
There are fewer than L factors by calls_lt_input_size. This quadratic
buffer bound is one of the space estimates needed by a concrete restart
wrapper. -/
theorem encodedFactorStorageCells_le_size_mul_size_add_one
    {M : HighBandMinFacMachine} {n : ℕ}
    (t : HighBandMinFacRestartTrace M n) (hn : 0 < n) :
    t.encodedFactorStorageCells ≤ Nat.size n * (Nat.size n + 1) := by
  unfold encodedFactorStorageCells
  calc
    (t.factors.map (fun p => (Computability.encodeNat p).length + 1)).sum
        ≤ (t.factors.map (fun p => (Computability.encodeNat p).length + 1)).length *
            (Nat.size n + 1) := by
          apply list_sum_le_length_mul_bound
          intro k hk
          obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hk
          have hmem' : p ∈ highBandRepeatedMinFacOutput n := by
            rw [← factors_eq_primeFactorsList t]
            exact hp
          have hmem : p ∈ n.primeFactorsList := by
            simpa [highBandRepeatedMinFacOutput] using hmem'
          have hp_le : p ≤ n := Nat.le_of_mem_primeFactorsList hmem
          have hbits : (Computability.encodeNat p).length ≤ Nat.size n := by
            rw [highBand_encodeNat_length_eq_size]
            exact Nat.size_le_size hp_le
          exact Nat.add_le_add_right hbits 1
    _ = t.factors.length * (Nat.size n + 1) := by simp
    _ = t.calls * (Nat.size n + 1) := by
          rw [← calls_eq_factors_length t]
    _ ≤ Nat.size n * (Nat.size n + 1) :=
          Nat.mul_le_mul_right _ (Nat.le_of_lt (calls_lt_input_size t hn))


/-- A looser but simpler quadratic form of the factor-buffer bound. Since
every positive input has at least one binary digit, the output buffer takes
at most twice the square of the input bit length. -/
theorem encodedFactorStorageCells_le_two_mul_size_sq
    {M : HighBandMinFacMachine} {n : ℕ}
    (t : HighBandMinFacRestartTrace M n) (hn : 0 < n) :
    t.encodedFactorStorageCells ≤ 2 * Nat.size n ^ 2 := by
  have hsize : 1 ≤ Nat.size n := by
    rw [highBand_nat_size_eq_log_two_add_one n hn]
    omega
  have hbuffer := encodedFactorStorageCells_le_size_mul_size_add_one t hn
  have hquad :
      Nat.size n * (Nat.size n + 1) ≤ 2 * Nat.size n ^ 2 := by
    nlinarith
  exact hbuffer.trans hquad


/-- For positive entries, the product of the powers
\(2^{\lfloor\log_2 p\rfloor}\) is bounded by the product of the entries. -/
private theorem list_pow_two_sum_log_le_prod :
    ∀ l : List ℕ, (∀ p ∈ l, 0 < p) →
      2 ^ (l.map (Nat.log 2)).sum ≤ l.prod := by
  intro l
  induction l with
  | nil =>
      intro _
      simp
  | cons p ps ih =>
      intro hpos
      have hp0 : p ≠ 0 := by
        have hp := hpos p (by simp)
        omega
      have htail : ∀ q ∈ ps, 0 < q := by
        intro q hq
        exact hpos q (by simp [hq])
      have hp : 2 ^ Nat.log 2 p ≤ p := Nat.pow_log_le_self 2 hp0
      have hps := ih htail
      simpa only [List.map_cons, List.sum_cons, List.prod_cons, pow_add] using
        (Nat.mul_le_mul hp hps)

/-- The sum of binary lengths of positive list entries is the sum of their
floor-logarithms plus the number of entries. -/
private theorem list_size_sum_eq_log_sum_add_length
    (l : List ℕ) (hpos : ∀ p ∈ l, 0 < p) :
    (l.map Nat.size).sum = (l.map (Nat.log 2)).sum + l.length := by
  induction l with
  | nil => simp
  | cons p ps ih =>
      have hp : 0 < p := hpos p (by simp)
      have htail : ∀ q ∈ ps, 0 < q := by
        intro q hq
        exact hpos q (by simp [hq])
      simp only [List.map_cons, List.sum_cons, List.length_cons]
      rw [highBand_nat_size_eq_log_two_add_one p hp, ih htail]
      omega

/-- The sum of the lengths of the binary factor encodings, plus one
delimiter per factor, equals the sum of their binary sizes plus the list
length. -/
private theorem list_encoded_factor_storage_eq_size_sum_add_length
    (l : List ℕ) :
    (l.map (fun p => (Computability.encodeNat p).length + 1)).sum =
      (l.map Nat.size).sum + l.length := by
  induction l with
  | nil => simp
  | cons p ps ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons]
      rw [highBand_encodeNat_length_eq_size, ih]
      omega

/-- Encoding every factor in binary and inserting one delimiter after each
factor takes only linear space in the input bit length.

The key point is multiplicativity of the product of the emitted primes:
the sum of their floor-logarithms is at most the floor-logarithm of the
original input. The extra one bit for each factor encoding and one delimiter
per factor cost at most two more times the number of factors; that count is
itself at most \(\log_2 n\). -/
theorem encodedFactorStorageCells_le_three_mul_size
    {M : HighBandMinFacMachine} {n : ℕ}
    (t : HighBandMinFacRestartTrace M n) (hn : 0 < n) :
    t.encodedFactorStorageCells ≤ 3 * Nat.size n := by
  have hpos : ∀ p ∈ t.factors, 0 < p := by
    intro p hp
    have hprime : Nat.Prime p := factors_all_prime t p hp
    have hp2 : 2 ≤ p := hprime.two_le
    omega
  have hpow :
      2 ^ (t.factors.map (Nat.log 2)).sum ≤ t.factors.prod :=
    list_pow_two_sum_log_le_prod t.factors hpos
  rw [factors_prod_eq t] at hpow
  have hlogsum :
      (t.factors.map (Nat.log 2)).sum ≤ Nat.log 2 n :=
    Nat.le_log_of_pow_le (by decide : 1 < 2) hpow
  have hlength : t.factors.length ≤ Nat.log 2 n := by
    rw [← calls_eq_factors_length t]
    exact calls_le_nat_log_two t hn
  have hlogsize : Nat.log 2 n ≤ Nat.size n := by
    rw [highBand_nat_size_eq_log_two_add_one n hn]
    omega
  have hencoded :
      t.encodedFactorStorageCells =
        (t.factors.map Nat.size).sum + t.factors.length := by
    simpa [encodedFactorStorageCells] using
      list_encoded_factor_storage_eq_size_sum_add_length t.factors
  have hsize :
      (t.factors.map Nat.size).sum =
        (t.factors.map (Nat.log 2)).sum + t.factors.length :=
    list_size_sum_eq_log_sum_add_length t.factors hpos
  calc
    t.encodedFactorStorageCells
        = (t.factors.map (Nat.log 2)).sum + 2 * t.factors.length := by
          rw [hencoded, hsize]
          omega
    _ ≤ Nat.log 2 n + 2 * Nat.log 2 n := by omega
    _ = 3 * Nat.log 2 n := by omega
    _ ≤ 3 * Nat.size n := Nat.mul_le_mul_left 3 hlogsize

/-- A restarted trace exists for every positive input. -/
theorem exists_of_pos (M : HighBandMinFacMachine) :
    ∀ n : ℕ, 0 < n → Nonempty (HighBandMinFacRestartTrace M n) := by
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
      intro hn
      by_cases hn1 : n = 1
      · subst n
        exact ⟨HighBandMinFacRestartTrace.terminal⟩
      · have hn' : 1 < n := by omega
        have hmin : 1 < Nat.minFac n :=
          (Nat.minFac_prime hn1).one_lt
        have hmul : Nat.minFac n * (n / Nat.minFac n) = n :=
          Nat.mul_div_cancel' (Nat.minFac_dvd n)
        have hquot_pos : 0 < n / Nat.minFac n := by
          by_contra hq
          have hq0 : n / Nat.minFac n = 0 := Nat.eq_zero_of_not_pos hq
          rw [hq0] at hmul
          simp at hmul
          omega
        have hquot_lt : n / Nat.minFac n < n :=
          Nat.div_lt_self (by omega) hmin
        obtain ⟨tail⟩ := ih (n / Nat.minFac n) hquot_lt hquot_pos
        exact ⟨HighBandMinFacRestartTrace.step n hn'
          (highBand_minFac_machine_outputs M n) tail⟩

end HighBandMinFacRestartTrace

/-- The actual step count of a restarted trace is bounded by its per-call
subpower envelope times its number of calls. This estimate keeps the original
input as the common scale, even though the machine is restarted on smaller
cofactors. -/
theorem highBand_restart_trace_elapsed_le_call_envelope
    (M : HighBandMinFacMachine)
    (hM : HighBandMinFacSubexponential M)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C_F : ℝ, 0 ≤ C_F ∧
      ∀ {n : ℕ} (t : HighBandMinFacRestartTrace M n), 0 < n →
        (t.elapsed : ℝ) ≤ C_F * (n : ℝ) ^ ε * (t.calls : ℝ) := by
  obtain ⟨C_F, hCF, hMinFac⟩ :=
    highBand_minFac_machine_rpow_envelope M hM ε hε
  refine ⟨C_F, hCF, ?_⟩
  intro n t
  induction t with
  | terminal =>
      intro hn
      simp [HighBandMinFacRestartTrace.elapsed,
        HighBandMinFacRestartTrace.calls]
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
      have hrun : (run.steps : ℝ) ≤ C_F * (n : ℝ) ^ ε := by
        calc
          (run.steps : ℝ) ≤
              (M.machine.time (Computability.encodeNat n).length : ℝ) := by
                exact_mod_cast run.steps_le_m
          _ ≤ C_F * (n : ℝ) ^ ε := hMinFac n (by omega)
      have hpow :
          (↑(n / Nat.minFac n) : ℝ) ^ ε ≤ (n : ℝ) ^ ε :=
        Real.rpow_le_rpow (by positivity)
          (by exact_mod_cast hquot_le) (by linarith)
      have htail := ih hquot_pos
      have htail' :
          (tail.elapsed : ℝ) ≤ C_F * (n : ℝ) ^ ε * (tail.calls : ℝ) := by
        calc
          (tail.elapsed : ℝ) ≤
              C_F * (↑(n / Nat.minFac n) : ℝ) ^ ε * (tail.calls : ℝ) := htail
          _ ≤ C_F * (n : ℝ) ^ ε * (tail.calls : ℝ) := by
              apply mul_le_mul_of_nonneg_right _ (by positivity)
              exact mul_le_mul_of_nonneg_left hpow hCF
      simp only [HighBandMinFacRestartTrace.elapsed,
        HighBandMinFacRestartTrace.calls]
      push_cast
      calc
        (run.steps : ℝ) + (tail.elapsed : ℝ) ≤
            C_F * (n : ℝ) ^ ε +
              C_F * (n : ℝ) ^ ε * (tail.calls : ℝ) :=
          add_le_add hrun htail'
        _ = C_F * (n : ℝ) ^ ε * ((tail.calls : ℝ) + 1) := by ring

/-- Restarted-call total time. For every positive input, the sum of the
actual TM2 step counts in the repeated-minimum-factor protocol is
O(n^(ε+δ)) for arbitrary positive ε and δ. The proof uses the exact
primeFactorsList output length as the number of calls.

This is a bound for the explicit sequence of separate TM2 executions, not yet
for a single compiled TM2 machine. -/
theorem highBand_restart_trace_elapsed_rpow_envelope
    (M : HighBandMinFacMachine)
    (hM : HighBandMinFacSubexponential M)
    (ε δ : ℝ) (hε : 0 < ε) (hδ : 0 < δ) :
    ∃ C : ℝ, 0 ≤ C ∧
      ∀ {n : ℕ} (t : HighBandMinFacRestartTrace M n), 0 < n →
        (t.elapsed : ℝ) ≤ C * (n : ℝ) ^ ε * (n : ℝ) ^ δ := by
  obtain ⟨C_F, hCF, hCall⟩ :=
    highBand_restart_trace_elapsed_le_call_envelope M hM ε hε
  obtain ⟨C_tau, hCtau, hCount⟩ :=
    highBandRepeatedMinFacOutput_length_rpow_envelope δ hδ
  refine ⟨C_F * C_tau, mul_nonneg hCF hCtau, ?_⟩
  intro n t hn
  have hcalls_eq :
      t.calls = (highBandRepeatedMinFacOutput n).length := by
    rw [HighBandMinFacRestartTrace.calls_eq_factors_length,
      HighBandMinFacRestartTrace.factors_eq_primeFactorsList]
  have hcalls :
      (t.calls : ℝ) ≤ C_tau * (n : ℝ) ^ δ := by
    calc
      (t.calls : ℝ) ≤ ((t.calls + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.le_succ _
      _ = (((highBandRepeatedMinFacOutput n).length + 1 : ℕ) : ℝ) := by
        rw [hcalls_eq]
      _ ≤ C_tau * (n : ℝ) ^ δ := hCount n (Nat.ne_of_gt hn)
  calc
    (t.elapsed : ℝ) ≤ C_F * (n : ℝ) ^ ε * (t.calls : ℝ) :=
      hCall t hn
    _ ≤ C_F * (n : ℝ) ^ ε * (C_tau * (n : ℝ) ^ δ) :=
      mul_le_mul_of_nonneg_left hcalls (by positivity)
    _ = (C_F * C_tau) * (n : ℝ) ^ ε * (n : ℝ) ^ δ := by ring

/-- A single-exponent form of the restarted-call bound: for every
eta > 0, the sum of the actual TM2 steps in the restart protocol is
O(n^eta). -/
theorem highBand_restart_trace_elapsed_rpow
    (M : HighBandMinFacMachine)
    (hM : HighBandMinFacSubexponential M)
    (η : ℝ) (hη : 0 < η) :
    ∃ C : ℝ, 0 ≤ C ∧
      ∀ {n : ℕ} (t : HighBandMinFacRestartTrace M n), 0 < n →
        (t.elapsed : ℝ) ≤ C * (n : ℝ) ^ η := by
  obtain ⟨C, hC, hbound⟩ :=
    highBand_restart_trace_elapsed_rpow_envelope M hM (η / 2) (η / 2)
      (by positivity) (by positivity)
  refine ⟨C, hC, ?_⟩
  intro n t hn
  have hpow :
      (n : ℝ) ^ (η / 2) * (n : ℝ) ^ (η / 2) = (n : ℝ) ^ η := by
    rw [← Real.rpow_add (by positivity : 0 < (n : ℝ))]
    congr 1
    ring
  calc
    (t.elapsed : ℝ) ≤ C * (n : ℝ) ^ (η / 2) * (n : ℝ) ^ (η / 2) :=
      hbound t hn
    _ = C * (n : ℝ) ^ η := by
      calc
        C * (n : ℝ) ^ (η / 2) * (n : ℝ) ^ (η / 2) =
            C * ((n : ℝ) ^ (η / 2) * (n : ℝ) ^ (η / 2)) := by ring
        _ = C * (n : ℝ) ^ η := by rw [hpow]

end ThreeTen
end DirichletDivisor
