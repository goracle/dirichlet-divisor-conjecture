module

public import Mathlib.Data.Nat.Factors
public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2Accumulator

@[expose] public section

/-!
# Correctness of the persistent factor accumulator

The accumulator stores completed minFac outputs as delimiter-separated
binary chunks. This file proves the arithmetic invariant represented by that
concrete stack: after processing a pending cofactor q, the newly accumulated
factors are exactly the reverse of Mathlib's recursive minFac factor list.
Consequently their product is q.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2AccumulatorCorrectness

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientTM2InitialInput
open HighBandBinaryQuotientTM2MinFacCall
open HighBandBinaryQuotientTM2RestartIteration
open HighBandBinaryQuotientTM2Accumulator
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2ControllerLift

/-- The factor sequence represented by a completed minFac recursion.
For n = 1 the actual machine records the single terminal factor 1; for
n > 1 it records the prime-factor list in reverse order because every new
factor chunk is pushed onto the front of the accumulator. -/
def quotientMinFacFactorSequence (n : ℕ) : List ℕ :=
  if n = 1 then [1] else (Nat.primeFactorsList n).reverse

/-- Reversing a natural-number factor list does not change its product. -/
theorem prod_reverse_nat (xs : List ℕ) : xs.reverse.prod = xs.prod := by
  induction xs with
  | nil =>
      rfl
  | cons x xs ih =>
      calc
        (x :: xs).reverse.prod = (xs.reverse ++ [x]).prod := by
          rw [List.reverse_cons]
        _ = xs.reverse.prod * x := by simp
        _ = xs.prod * x := by rw [ih]
        _ = x * xs.prod := Nat.mul_comm _ _
        _ = (x :: xs).prod := by simp

/-- The product represented by the completed factor sequence is the input. -/
theorem quotientMinFacFactorSequence_prod (n : ℕ) (hn : 0 < n) :
    (quotientMinFacFactorSequence n).prod = n := by
  by_cases h : n = 1
  · simp [quotientMinFacFactorSequence, h]
  · have hn0 : n ≠ 0 := Nat.ne_of_gt hn
    simp only [quotientMinFacFactorSequence, if_neg h]
    calc
      (Nat.primeFactorsList n).reverse.prod =
          (Nat.primeFactorsList n).prod :=
        prod_reverse_nat _
      _ = n := Nat.prod_primeFactorsList hn0

/-- One symbol in the accumulator alphabet. A delimiter is outer none;
a payload bit is some (some γ). -/
abbrev QuotientFactorAccumulatorSymbol (M : HighBandMinFacMachine) :=
  QuotientLiftGlobalAlphabet M (factorAccumulator M)

/-- Decode a delimiter-free factor word back to its Boolean payload bits.
Malformed nested-option symbols are rejected. -/
def quotientFactorAccumulatorDecodeWord (M : HighBandMinFacMachine) :
    List (QuotientFactorAccumulatorSymbol M) → Option (List Bool)
  | [] => some []
  | some (some symbol) :: rest =>
      (quotientFactorAccumulatorDecodeWord M rest).map
        (fun bits => M.machine.outputAlphabet symbol :: bits)
  | _ => none

/-- Take the next delimiter-free payload word. The returned suffix starts
with the next delimiter, or is empty at the end of the accumulator. -/
def quotientFactorAccumulatorTakeChunk (M : HighBandMinFacMachine) :
    List (QuotientFactorAccumulatorSymbol M) →
      List (QuotientFactorAccumulatorSymbol M) ×
        List (QuotientFactorAccumulatorSymbol M)
  | [] => ([], [])
  | none :: rest => ([], none :: rest)
  | symbol :: rest =>
      let (word, suffix) := quotientFactorAccumulatorTakeChunk M rest
      (symbol :: word, suffix)

theorem quotientFactorAccumulatorWord_cons
    (M : HighBandMinFacMachine) (bit : Bool) (bits : List Bool) :
    quotientFactorAccumulatorWord M (bit :: bits) =
      (some (some (M.machine.outputAlphabet.symm bit)) :
        QuotientFactorAccumulatorSymbol M) ::
        quotientFactorAccumulatorWord M bits := rfl

/-- The chunk splitter never returns a suffix longer than its input. -/
theorem quotientFactorAccumulatorTakeChunk_suffix_length_le
    (M : HighBandMinFacMachine)
    (symbols : List (QuotientFactorAccumulatorSymbol M)) :
    (quotientFactorAccumulatorTakeChunk M symbols).2.length ≤
      symbols.length := by
  induction symbols with
  | nil =>
      simp [quotientFactorAccumulatorTakeChunk]
  | cons symbol symbols ih =>
      cases symbol with
      | none =>
          simp [quotientFactorAccumulatorTakeChunk]
      | some payload =>
          have hs : quotientFactorAccumulatorTakeChunk M (some payload :: symbols) =
              (some payload :: (quotientFactorAccumulatorTakeChunk M symbols).1,
                (quotientFactorAccumulatorTakeChunk M symbols).2) := by
            first
            | rfl
            | simp [quotientFactorAccumulatorTakeChunk]
          rw [hs]
          exact Nat.le_succ_of_le ih

/-- A delimiter-free word followed by an encoded factor-list suffix is
split exactly at the delimiter. -/
theorem quotientFactorAccumulatorTakeChunk_word_append
    (M : HighBandMinFacMachine) (bits : List Bool) (factors : List ℕ) :
    quotientFactorAccumulatorTakeChunk M
      (quotientFactorAccumulatorWord M bits ++
        quotientFactorAccumulatorEncoding M factors) =
      (quotientFactorAccumulatorWord M bits,
        quotientFactorAccumulatorEncoding M factors) := by
  induction bits with
  | nil =>
      cases factors <;> rfl
  | cons bit bits ih =>
      have hs : ∀ (p : Option (M.machine.tm.Γ M.machine.tm.k₁))
          (rest : List (QuotientFactorAccumulatorSymbol M)),
          quotientFactorAccumulatorTakeChunk M
              ((some p : QuotientFactorAccumulatorSymbol M) :: rest) =
            ((some p : QuotientFactorAccumulatorSymbol M) ::
                (quotientFactorAccumulatorTakeChunk M rest).1,
              (quotientFactorAccumulatorTakeChunk M rest).2) := by
        intro p rest
        first
        | rfl
        | simp [quotientFactorAccumulatorTakeChunk]
      exact (hs (some (M.machine.outputAlphabet.symm bit))
          (quotientFactorAccumulatorWord M bits ++
            quotientFactorAccumulatorEncoding M factors)).trans
        (congrArg (fun r : List (QuotientFactorAccumulatorSymbol M) ×
            List (QuotientFactorAccumulatorSymbol M) =>
          ((some (some (M.machine.outputAlphabet.symm bit)) :
              QuotientFactorAccumulatorSymbol M) :: r.1, r.2)) ih)

/-- The payload decoder is inverse to the alphabet-coded Boolean word. -/
theorem quotientFactorAccumulatorDecodeWord_word
    (M : HighBandMinFacMachine) (bits : List Bool) :
    quotientFactorAccumulatorDecodeWord M
      (quotientFactorAccumulatorWord M bits) = some bits := by
  induction bits with
  | nil =>
      rfl
  | cons bit bits ih =>
      have hs : quotientFactorAccumulatorDecodeWord M
          (quotientFactorAccumulatorWord M (bit :: bits)) =
          (quotientFactorAccumulatorDecodeWord M
            (quotientFactorAccumulatorWord M bits)).map
            (fun bits' => M.machine.outputAlphabet
              (M.machine.outputAlphabet.symm bit) :: bits') := by
        first
        | rfl
        | simp [quotientFactorAccumulatorDecodeWord, quotientFactorAccumulatorWord]
      exact hs.trans (by
        rw [ih]
        simp)

/-- Parse the complete delimiter-separated accumulator into its factor
values. Every payload word is interpreted MSB-first, hence reversed before
applying the LSB-first binary-value interpreter. -/
def quotientFactorAccumulatorDecode (M : HighBandMinFacMachine) :
    List (QuotientFactorAccumulatorSymbol M) → Option (List ℕ)
  | [] => some []
  | none :: rest =>
      match quotientFactorAccumulatorDecodeWord M
          (quotientFactorAccumulatorTakeChunk M rest).1 with
      | none => none
      | some bits =>
          match quotientFactorAccumulatorDecode M
              (quotientFactorAccumulatorTakeChunk M rest).2 with
          | none => none
          | some factors =>
              some (highBandBinaryValueLSB bits.reverse :: factors)
  | _ => none
termination_by symbols => symbols.length
decreasing_by
  have hSuffix :=
    quotientFactorAccumulatorTakeChunk_suffix_length_le M rest
  first
  | exact Nat.lt_succ_of_le hSuffix
  | (simp_wf
     exact Nat.lt_succ_of_le hSuffix)
  | (simp_wf
     omega)

/-- The concrete accumulator parser recovers exactly the factor list used
to construct the stack encoding. -/
theorem quotientFactorAccumulatorDecode_encoding
    (M : HighBandMinFacMachine) (factors : List ℕ) :
    quotientFactorAccumulatorDecode M
      (quotientFactorAccumulatorEncoding M factors) = some factors := by
  induction factors with
  | nil =>
      show quotientFactorAccumulatorDecode M [] = some []
      first
      | exact quotientFactorAccumulatorDecode.eq_1 M
      | (rw [quotientFactorAccumulatorDecode])
      | simp [quotientFactorAccumulatorDecode]
  | cons factor factors ih =>
      have h2 := quotientFactorAccumulatorDecode.eq_2 M
        (quotientFactorAccumulatorWord M
          (Computability.encodeNat factor).reverse ++
          quotientFactorAccumulatorEncoding M factors)
      refine h2.trans ?_
      first
      | (rw [quotientFactorAccumulatorTakeChunk_word_append,
          quotientFactorAccumulatorDecodeWord_word, ih]
         simp [highBandBinaryValueLSB_encodeNat])
      | simp [quotientFactorAccumulatorTakeChunk_word_append,
          quotientFactorAccumulatorDecodeWord_word, ih,
          highBandBinaryValueLSB_encodeNat]

/-- The accumulator encoding respects list concatenation. -/
theorem quotientFactorAccumulatorEncoding_append
    (M : HighBandMinFacMachine) (xs ys : List ℕ) :
    quotientFactorAccumulatorEncoding M (xs ++ ys) =
      quotientFactorAccumulatorEncoding M xs ++
        quotientFactorAccumulatorEncoding M ys := by
  induction xs with
  | nil =>
      rfl
  | cons x xs ih =>
      simp [quotientFactorAccumulatorEncoding, ih, List.append_assoc]

/-- From every clean nonterminal restart port, the machine halts with the
previous accumulator followed by the complete reverse minFac factorization
of the pending cofactor. The stack order is newest factor first. -/
theorem quotient_nonterminal_port_halts_with_accumulator
    (M : HighBandMinFacMachine) :
    ∀ (q : ℕ)
      (cfg : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M))
      (factors : List ℕ),
      0 < q →
      cfg.l = some (Sum.inr (.inl (true, true))) →
      (∀ i : Fin nStacks, cfg.stk (quotientStack M i) = []) →
      (∀ k : M.machine.tm.K, cfg.stk (Sum.inl k) = []) →
      ((∃ tail : List Bool,
          Computability.encodeNat q = false :: tail
          ∧ cfg.stk (nextInputBuffer M) =
              quotientNextWord M (tail.reverse ++ [false])
          ∧ cfg.stk (persistentCofactor M) =
              quotientCofactorWord M (false :: tail)) ∨
        (∃ bit : Bool, ∃ tail : List Bool,
          Computability.encodeNat q = true :: bit :: tail
          ∧ cfg.stk (nextInputBuffer M) =
              quotientNextWord M (tail.reverse ++ [bit, true])
          ∧ cfg.stk (persistentCofactor M) =
              quotientCofactorWord M (true :: bit :: tail))) →
      cfg.stk (factorAccumulator M) =
        quotientFactorAccumulatorEncoding M factors →
      ∃ final : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
          (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
        Turing.TM2.Reaches (highBandMinFacQuotientProgram M) cfg final
        ∧ final.l = none
        ∧ final.stk (factorAccumulator M) =
          quotientFactorAccumulatorEncoding M
            ((Nat.primeFactorsList q).reverse ++ factors) := by
  intro q
  induction q using Nat.strong_induction_on with
  | _ q ih =>
    intro cfg factors hq hl hQ hMinFac hcase hAccumulator
    obtain ⟨label, state, stks⟩ := cfg
    dsimp only at hl hQ hMinFac
    subst hl

    have hqNeOne : q ≠ 1 := by
      intro h
      subst q
      rcases hcase with ⟨tail, hEncode, _, _⟩ |
          ⟨bit, tail, hEncode, _, _⟩ <;>
        simp [highBand_encodeNat_one] at hEncode

    have hlt : q / Nat.minFac q < q :=
      Nat.div_lt_self hq (Nat.minFac_prime hqNeOne).one_lt
    have hpos : 0 < q / Nat.minFac q :=
      Nat.div_pos (Nat.minFac_le hq) (Nat.minFac_pos q)

    have hPrimeFactorization :
        Nat.primeFactorsList q =
          Nat.minFac q :: Nat.primeFactorsList (q / Nat.minFac q) := by
      cases q with
      | zero =>
          omega
      | succ q =>
          cases q with
          | zero =>
              omega
          | succ q =>
              simpa using Nat.primeFactorsList_add_two q

    have hStep :
        ∃ final : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
            (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
          Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
            { l := some (Sum.inr (.inl (true, true)))
              var := state
              stk := stks } final
          ∧ (final.l = none
              ∧ Computability.encodeNat (q / Nat.minFac q) = [true]
              ∧ final.stk (factorAccumulator M) =
                  quotientFactorAccumulatorPush M
                    (Computability.encodeNat (Nat.minFac q)).reverse
                    (stks (factorAccumulator M)) ∨
            (final.l = some (Sum.inr (.inl (true, true)))
              ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
              ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
              ∧ ∃ tail : List Bool,
                  Computability.encodeNat (q / Nat.minFac q) = false :: tail
                  ∧ final.stk (nextInputBuffer M) =
                      quotientNextWord M (tail.reverse ++ [false])
                  ∧ final.stk (persistentCofactor M) =
                      quotientCofactorWord M (false :: tail)
                  ∧ final.stk (factorAccumulator M) =
                      quotientFactorAccumulatorPush M
                    (Computability.encodeNat (Nat.minFac q)).reverse
                    (stks (factorAccumulator M))) ∨
            (final.l = some (Sum.inr (.inl (true, true)))
              ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
              ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
              ∧ ∃ bit : Bool, ∃ tail : List Bool,
                  Computability.encodeNat (q / Nat.minFac q) = true :: bit :: tail
                  ∧ final.stk (nextInputBuffer M) =
                      quotientNextWord M (tail.reverse ++ [bit, true])
                  ∧ final.stk (persistentCofactor M) =
                      quotientCofactorWord M (true :: bit :: tail)
                  ∧ final.stk (factorAccumulator M) =
                      quotientFactorAccumulatorPush M
                    (Computability.encodeNat (Nat.minFac q)).reverse
                    (stks (factorAccumulator M)))) := by
      rcases hcase with ⟨tail, hEncode, hNext, hCofactor⟩ |
          ⟨bit, tail, hEncode, hNext, hCofactor⟩
      · exact quotientEvenRestart_reaches_nextFactorRound
          M state stks q tail hQ hMinFac hEncode hNext hCofactor hq
      · exact quotientOddRestart_reaches_nextFactorRound
          M state stks q bit tail hQ hMinFac hEncode hNext hCofactor hq

    rcases hStep with ⟨final, hReach, hResult⟩
    rcases hResult with hterminal | heven | hodd
    · rcases hterminal with ⟨hHalt, hQuotientOne, hAccumulatorRound⟩
      have hQuotientValue :
          q / Nat.minFac q = 1 := by
        calc
          q / Nat.minFac q =
              highBandBinaryValueLSB (Computability.encodeNat
                (q / Nat.minFac q)) := by
                  rw [highBandBinaryValueLSB_encodeNat]
          _ = highBandBinaryValueLSB [true] := by rw [hQuotientOne]
          _ = 1 := rfl

      have hMul :
          Nat.minFac q * (q / Nat.minFac q) = q :=
        Nat.mul_div_cancel' (Nat.minFac_dvd q)

      have hqEq : q = Nat.minFac q := by
        calc
          q = Nat.minFac q * (q / Nat.minFac q) := hMul.symm
          _ = Nat.minFac q := by rw [hQuotientValue, Nat.mul_one]

      have hPrime : Nat.Prime q := by
        rw [hqEq]
        exact Nat.minFac_prime hqNeOne

      have hFactors :
          (Nat.primeFactorsList q).reverse ++ factors =
            Nat.minFac q :: factors := by
        rw [Nat.primeFactorsList_prime hPrime, ← hqEq]
        try simp

      have hAccumulatorFinal :
          final.stk (factorAccumulator M) =
            quotientFactorAccumulatorEncoding M
              ((Nat.primeFactorsList q).reverse ++ factors) := by
        calc
          final.stk (factorAccumulator M) =
              quotientFactorAccumulatorEncoding M
                (Nat.minFac q :: factors) := by
                  rw [hAccumulatorRound,
                    show stks (factorAccumulator M) = _ from hAccumulator]
                  try rfl
          _ = quotientFactorAccumulatorEncoding M
                ((Nat.primeFactorsList q).reverse ++ factors) := by
                  rw [← hFactors]

      exact ⟨final, hReach, hHalt, hAccumulatorFinal⟩

    · rcases heven with
        ⟨hl', hQ', hMinFac', tail, hEncode', hNext', hCofactor',
          hAccumulatorRound⟩
      have hAccumulatorNext :
          final.stk (factorAccumulator M) =
            quotientFactorAccumulatorEncoding M
              (Nat.minFac q :: factors) := by
        rw [hAccumulatorRound,
          show stks (factorAccumulator M) = _ from hAccumulator]
        try rfl

      have hIH :
          ∃ halted : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
            Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
              final halted
            ∧ halted.l = none
            ∧ halted.stk (factorAccumulator M) =
                quotientFactorAccumulatorEncoding M
                  ((Nat.primeFactorsList (q / Nat.minFac q)).reverse ++
                    (Nat.minFac q :: factors)) :=
        ih (q / Nat.minFac q) hlt final (Nat.minFac q :: factors)
          hpos hl' hQ' hMinFac'
          (Or.inl ⟨tail, hEncode', hNext', hCofactor'⟩)
          hAccumulatorNext
      rcases hIH with ⟨halted, hIHReach, hIHHalt, hIHAccumulator⟩

      have hFactorList :
          (Nat.primeFactorsList q).reverse ++ factors =
            (Nat.primeFactorsList (q / Nat.minFac q)).reverse ++
              (Nat.minFac q :: factors) := by
        rw [hPrimeFactorization, List.reverse_cons]
        simp [List.append_assoc]

      have hFinalAccumulator :
          halted.stk (factorAccumulator M) =
            quotientFactorAccumulatorEncoding M
              ((Nat.primeFactorsList q).reverse ++ factors) := by
        rw [hIHAccumulator, hFactorList]

      exact ⟨halted, hReach.trans hIHReach, hIHHalt, hFinalAccumulator⟩

    · rcases hodd with
        ⟨hl', hQ', hMinFac', bit, tail, hEncode', hNext', hCofactor',
          hAccumulatorRound⟩
      have hAccumulatorNext :
          final.stk (factorAccumulator M) =
            quotientFactorAccumulatorEncoding M
              (Nat.minFac q :: factors) := by
        rw [hAccumulatorRound,
          show stks (factorAccumulator M) = _ from hAccumulator]
        try rfl

      have hIH :
          ∃ halted : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
              (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
            Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
              final halted
            ∧ halted.l = none
            ∧ halted.stk (factorAccumulator M) =
                quotientFactorAccumulatorEncoding M
                  ((Nat.primeFactorsList (q / Nat.minFac q)).reverse ++
                    (Nat.minFac q :: factors)) :=
        ih (q / Nat.minFac q) hlt final (Nat.minFac q :: factors)
          hpos hl' hQ' hMinFac'
          (Or.inr ⟨bit, tail, hEncode', hNext', hCofactor'⟩)
          hAccumulatorNext
      rcases hIH with ⟨halted, hIHReach, hIHHalt, hIHAccumulator⟩

      have hFactorList :
          (Nat.primeFactorsList q).reverse ++ factors =
            (Nat.primeFactorsList (q / Nat.minFac q)).reverse ++
              (Nat.minFac q :: factors) := by
        rw [hPrimeFactorization, List.reverse_cons]
        simp [List.append_assoc]

      have hFinalAccumulator :
          halted.stk (factorAccumulator M) =
            quotientFactorAccumulatorEncoding M
              ((Nat.primeFactorsList q).reverse ++ factors) := by
        rw [hIHAccumulator, hFactorList]

      exact ⟨halted, hReach.trans hIHReach, hIHHalt, hFinalAccumulator⟩

/-- The single combined machine halts on every positive public input with
the accumulator equal to the reverse minFac factorization. The n = 1 case
records the one terminal factor 1; for n > 1, the chunks are exactly the
prime factors in reverse order. -/
theorem highBandMinFacQuotient_halts_with_accumulator
    (M : HighBandMinFacMachine) (n : ℕ) (hn : 0 < n) :
    ∃ final : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (Turing.initList (highBandMinFacQuotientFinTM2 M)
          (highBandMinFacQuotientInput M n)) final
      ∧ final.l = none
      ∧ final.stk (factorAccumulator M) =
          quotientFactorAccumulatorEncoding M
            (quotientMinFacFactorSequence n) := by
  obtain ⟨final, hReach, hResult⟩ :=
    highBandMinFacQuotient_reaches_firstFactorRound_with_full_reset M n hn
  rcases hResult with hterminal | heven | hodd
  · rcases hterminal with ⟨hHalt, hQuotientOne, hAccumulator⟩
    by_cases hnOne : n = 1
    · have hFactor : Nat.minFac n = 1 := by simp [hnOne]
      refine ⟨final, hReach, hHalt, ?_⟩
      have hseq : quotientMinFacFactorSequence n = [1] := by
        simp [quotientMinFacFactorSequence, hnOne]
      rw [hseq, hAccumulator, hFactor]
      try rfl
    · have hMul :
          Nat.minFac n * (n / Nat.minFac n) = n :=
        Nat.mul_div_cancel' (Nat.minFac_dvd n)
      have hQuotient :
          n / Nat.minFac n = 1 := by
        calc
          n / Nat.minFac n =
              highBandBinaryValueLSB (Computability.encodeNat
                (n / Nat.minFac n)) := by
                  rw [highBandBinaryValueLSB_encodeNat]
          _ = highBandBinaryValueLSB [true] := by rw [hQuotientOne]
          _ = 1 := rfl
      have hEq : n = Nat.minFac n := by
        calc
          n = Nat.minFac n * (n / Nat.minFac n) := hMul.symm
          _ = Nat.minFac n := by rw [hQuotient, Nat.mul_one]
      have hPrime : Nat.Prime n := by
        rw [hEq]
        exact Nat.minFac_prime hnOne
      have hFactors :
          quotientMinFacFactorSequence n = [Nat.minFac n] := by
        unfold quotientMinFacFactorSequence
        rw [if_neg hnOne, Nat.primeFactorsList_prime hPrime, ← hEq]
        try simp
      refine ⟨final, hReach, hHalt, ?_⟩
      rw [hFactors, hAccumulator]
      try rfl

  · rcases heven with
      ⟨hl, hQ, hMinFac, tail, hEncoding, hNext, hCofactor,
        hAccumulator⟩
    have hPrefix :
        final.stk (factorAccumulator M) =
          quotientFactorAccumulatorEncoding M
            [Nat.minFac n] := by
      rw [hAccumulator]
      try rfl
    have hIH :=
      quotient_nonterminal_port_halts_with_accumulator M
        (n / Nat.minFac n) final [Nat.minFac n]
        (Nat.div_pos (Nat.minFac_le hn) (Nat.minFac_pos n))
        hl hQ hMinFac
        (Or.inl ⟨tail, hEncoding, hNext, hCofactor⟩)
        hPrefix
    rcases hIH with ⟨halted, hIHReach, hIHHalt, hIHAccumulator⟩
    have hFactorList :
        quotientMinFacFactorSequence n =
          (Nat.primeFactorsList (n / Nat.minFac n)).reverse ++
            [Nat.minFac n] := by
      unfold quotientMinFacFactorSequence
      have hnNeOne : n ≠ 1 := by
        intro h
        subst n
        simp [highBand_encodeNat_one] at hEncoding
      rw [if_neg hnNeOne]
      have hP :
          Nat.primeFactorsList n =
            Nat.minFac n :: Nat.primeFactorsList (n / Nat.minFac n) := by
        cases n with
        | zero =>
            omega
        | succ k =>
            cases k with
            | zero =>
                omega
            | succ k =>
                simpa using Nat.primeFactorsList_add_two k
      rw [hP, List.reverse_cons]
      try simp [List.append_assoc]
    rw [← hFactorList] at hIHAccumulator
    exact ⟨halted, hReach.trans hIHReach, hIHHalt, hIHAccumulator⟩

  · rcases hodd with
      ⟨hl, hQ, hMinFac, bit, tail, hEncoding, hNext, hCofactor,
        hAccumulator⟩
    have hPrefix :
        final.stk (factorAccumulator M) =
          quotientFactorAccumulatorEncoding M
            [Nat.minFac n] := by
      rw [hAccumulator]
      try rfl
    have hIH :=
      quotient_nonterminal_port_halts_with_accumulator M
        (n / Nat.minFac n) final [Nat.minFac n]
        (Nat.div_pos (Nat.minFac_le hn) (Nat.minFac_pos n))
        hl hQ hMinFac
        (Or.inr ⟨bit, tail, hEncoding, hNext, hCofactor⟩)
        hPrefix
    rcases hIH with ⟨halted, hIHReach, hIHHalt, hIHAccumulator⟩
    have hFactorList :
        quotientMinFacFactorSequence n =
          (Nat.primeFactorsList (n / Nat.minFac n)).reverse ++
            [Nat.minFac n] := by
      unfold quotientMinFacFactorSequence
      have hnNeOne : n ≠ 1 := by
        intro h
        subst n
        simp [highBand_encodeNat_one] at hEncoding
      rw [if_neg hnNeOne]
      have hP :
          Nat.primeFactorsList n =
            Nat.minFac n :: Nat.primeFactorsList (n / Nat.minFac n) := by
        cases n with
        | zero =>
            omega
        | succ k =>
            cases k with
            | zero =>
                omega
            | succ k =>
                simpa using Nat.primeFactorsList_add_two k
      rw [hP, List.reverse_cons]
      try simp [List.append_assoc]
    rw [← hFactorList] at hIHAccumulator
    exact ⟨halted, hReach.trans hIHReach, hIHHalt, hIHAccumulator⟩

/-- One public execution theorem packages the concrete accumulator
representation and the arithmetic product invariant in the same halted
configuration. -/
theorem highBandMinFacQuotient_halts_with_accumulator_product
    (M : HighBandMinFacMachine) (n : ℕ) (hn : 0 < n) :
    ∃ final : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (Turing.initList (highBandMinFacQuotientFinTM2 M)
          (highBandMinFacQuotientInput M n)) final
      ∧ final.l = none
      ∧ final.stk (factorAccumulator M) =
          quotientFactorAccumulatorEncoding M
            (quotientMinFacFactorSequence n)
      ∧ (quotientMinFacFactorSequence n).prod = n := by
  obtain ⟨final, hReach, hHalt, hAccumulator⟩ :=
    highBandMinFacQuotient_halts_with_accumulator M n hn
  exact ⟨final, hReach, hHalt, hAccumulator,
    quotientMinFacFactorSequence_prod n hn⟩

/-- End-to-end output correctness: the halted machine's actual
delimiter-separated stack decodes to the expected factor list, and the
decoded factors multiply to the original input. -/
theorem highBandMinFacQuotient_halts_with_decoded_factors
    (M : HighBandMinFacMachine) (n : ℕ) (hn : 0 < n) :
    ∃ final : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (Turing.initList (highBandMinFacQuotientFinTM2 M)
          (highBandMinFacQuotientInput M n)) final
      ∧ final.l = none
      ∧ quotientFactorAccumulatorDecode M
          (final.stk (factorAccumulator M)) =
            some (quotientMinFacFactorSequence n)
      ∧ (quotientMinFacFactorSequence n).prod = n := by
  obtain ⟨final, hReach, hHalt, hAccumulator, hProduct⟩ :=
    highBandMinFacQuotient_halts_with_accumulator_product M n hn
  refine ⟨final, hReach, hHalt, ?_, hProduct⟩
  rw [hAccumulator]
  exact quotientFactorAccumulatorDecode_encoding M
    (quotientMinFacFactorSequence n)

end HighBandBinaryQuotientTM2AccumulatorCorrectness
end ThreeTen
end DirichletDivisor
