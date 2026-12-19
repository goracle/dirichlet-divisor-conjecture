module

public import DirichletDivisor.FrequencyLocalized.HighBandBinaryQuotientTM2RestartIteration

@[expose] public section

/-!
# Termination of the repeated minFac/quotient TM2 wrapper

Round-to-round induction: from the public input, the first factor round either
halts or lands at a clean nonterminal restart port. From any clean restart port
the next round either halts or lands at another clean port whose quotient is
strictly smaller. Strong induction on the pending cofactor value shows the
wrapper halts.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace HighBandBinaryQuotientTM2Halting

open HighBandBinaryQuotientProgram
open HighBandBinaryQuotientProgram.Prog
open HighBandBinaryQuotientExec
open HighBandBinaryQuotientComposition
open HighBandBinaryQuotientTM2PostDivision
open HighBandBinaryQuotientTM2PostDivisionArithmetic
open HighBandBinaryQuotientTM2ControllerLift
open HighBandBinaryQuotientPersistentLayout
open HighBandBinaryQuotientTM2LiftOver
open HighBandBinaryQuotientTM2InitialInput
open HighBandBinaryQuotientTM2Lift
open HighBandBinaryQuotientTM2Step
open HighBandBinaryQuotientTM2SetupSourceInput
open HighBandBinaryQuotientTM2Compiler
open HighBandBinaryQuotientTM2MinFacCall
open HighBandBinaryQuotientTM2FactorRound
open HighBandBinaryQuotientTM2RestartIteration

set_option linter.style.whitespace false

/-- Every clean nonterminal restart port carrying the pending cofactor `q`
leads to a halting configuration. -/
theorem quotient_nonterminal_port_halts (M : HighBandMinFacMachine) :
    ∀ (q : ℕ)
      (cfg : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M)),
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
        (∃ (bit : Bool) (tail : List Bool),
          Computability.encodeNat q = true :: bit :: tail
          ∧ cfg.stk (nextInputBuffer M) =
              quotientNextWord M (tail.reverse ++ [bit, true])
          ∧ cfg.stk (persistentCofactor M) =
              quotientCofactorWord M (true :: bit :: tail))) →
      ∃ final : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
          (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
        Turing.TM2.Reaches (highBandMinFacQuotientProgram M) cfg final
        ∧ final.l = none := by
  intro q
  induction q using Nat.strong_induction_on with
  | _ q ih =>
  intro cfg hq hl hQ hM hcase
  obtain ⟨l, v, s⟩ := cfg
  dsimp only at hl hQ hM
  subst hl
  have hq1 : q ≠ 1 := by
    intro h
    rw [h] at hcase
    rcases hcase with ⟨tail, he, -⟩ | ⟨bit, tail, he, -⟩ <;>
      simp [highBand_encodeNat_one] at he
  have hlt : q / Nat.minFac q < q :=
    Nat.div_lt_self hq (Nat.minFac_prime hq1).one_lt
  have hpos : 0 < q / Nat.minFac q :=
    Nat.div_pos (Nat.minFac_le hq) (Nat.minFac_pos q)
  obtain ⟨final, hreach, hres⟩ :
      ∃ final : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
          (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
        Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
          { l := some (Sum.inr (.inl (true, true))), var := v, stk := s } final
        ∧ (final.l = none ∧ Computability.encodeNat (q / Nat.minFac q) = [true] ∨
          (final.l = some (Sum.inr (.inl (true, true)))
            ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
            ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
            ∧ ∃ tail : List Bool,
                Computability.encodeNat (q / Nat.minFac q) = false :: tail
                ∧ final.stk (nextInputBuffer M) =
                    quotientNextWord M (tail.reverse ++ [false])
                ∧ final.stk (persistentCofactor M) =
                    quotientCofactorWord M (false :: tail)) ∨
          (final.l = some (Sum.inr (.inl (true, true)))
            ∧ (∀ i : Fin nStacks, final.stk (quotientStack M i) = [])
            ∧ (∀ k : M.machine.tm.K, final.stk (Sum.inl k) = [])
            ∧ ∃ bit : Bool, ∃ tail : List Bool,
                Computability.encodeNat (q / Nat.minFac q) = true :: bit :: tail
                ∧ final.stk (nextInputBuffer M) =
                    quotientNextWord M (tail.reverse ++ [bit, true])
                ∧ final.stk (persistentCofactor M) =
                    quotientCofactorWord M (true :: bit :: tail))) := by
    rcases hcase with ⟨tail, he, hn, hc⟩ | ⟨bit, tail, he, hn, hc⟩
    · obtain ⟨f, hr, h⟩ := quotientEvenRestart_reaches_nextFactorRound M v s q tail
        hQ hM he hn hc hq
      refine ⟨f, hr, ?_⟩
      rcases h with h | h | h
      · exact Or.inl ⟨h.1, h.2.1⟩
      · obtain ⟨t, a, b, c, -⟩ := h.2.2.2
        exact Or.inr (Or.inl ⟨h.1, h.2.1, h.2.2.1, t, a, b, c⟩)
      · obtain ⟨bt, t, a, b, c, -⟩ := h.2.2.2
        exact Or.inr (Or.inr ⟨h.1, h.2.1, h.2.2.1, bt, t, a, b, c⟩)
    · obtain ⟨f, hr, h⟩ := quotientOddRestart_reaches_nextFactorRound M v s q bit tail
        hQ hM he hn hc hq
      refine ⟨f, hr, ?_⟩
      rcases h with h | h | h
      · exact Or.inl ⟨h.1, h.2.1⟩
      · obtain ⟨t, a, b, c, -⟩ := h.2.2.2
        exact Or.inr (Or.inl ⟨h.1, h.2.1, h.2.2.1, t, a, b, c⟩)
      · obtain ⟨bt, t, a, b, c, -⟩ := h.2.2.2
        exact Or.inr (Or.inr ⟨h.1, h.2.1, h.2.2.1, bt, t, a, b, c⟩)
  rcases hres with ⟨hnone, -⟩ |
      ⟨hl', hQ', hM', tail', he', hn', hc'⟩ |
      ⟨hl', hQ', hM', bit', tail', he', hn', hc'⟩
  · exact ⟨final, hreach, hnone⟩
  · obtain ⟨f, h1, h2⟩ := ih _ hlt final hpos hl' hQ' hM'
      (Or.inl ⟨tail', he', hn', hc'⟩)
    exact ⟨f, hreach.trans h1, h2⟩
  · obtain ⟨f, h1, h2⟩ := ih _ hlt final hpos hl' hQ' hM'
      (Or.inr ⟨bit', tail', he', hn', hc'⟩)
    exact ⟨f, hreach.trans h1, h2⟩

/-- The fixed repeated-minFac TM2 wrapper halts on every positive input. -/
theorem highBandMinFacQuotient_halts
    (M : HighBandMinFacMachine) (n : ℕ) (hn : 0 < n) :
    ∃ final : Turing.TM2.Cfg (QuotientLiftGlobalAlphabet M)
        (QuotientLiftGlobalLabel M) (QuotientLiftGlobalState M),
      Turing.TM2.Reaches (highBandMinFacQuotientProgram M)
        (Turing.initList (highBandMinFacQuotientFinTM2 M)
          (highBandMinFacQuotientInput M n)) final
      ∧ final.l = none := by
  obtain ⟨final, hreach, hres⟩ :=
    highBandMinFacQuotient_reaches_firstFactorRound_with_full_reset M n hn
  have hpos : 0 < n / Nat.minFac n :=
    Nat.div_pos (Nat.minFac_le hn) (Nat.minFac_pos n)
  rcases hres with ⟨hnone, -, _hAccumulator⟩ |
      ⟨hl, hQ, hM, tail, he, hn', hc, _hAccumulator⟩ |
      ⟨hl, hQ, hM, bit, tail, he, hn', hc, _hAccumulator⟩
  · exact ⟨final, hreach, hnone⟩
  · obtain ⟨f, h1, h2⟩ := quotient_nonterminal_port_halts M _ final hpos hl hQ hM
      (Or.inl ⟨tail, he, hn', hc⟩)
    exact ⟨f, hreach.trans h1, h2⟩
  · obtain ⟨f, h1, h2⟩ := quotient_nonterminal_port_halts M _ final hpos hl hQ hM
      (Or.inr ⟨bit, tail, he, hn', hc⟩)
    exact ⟨f, hreach.trans h1, h2⟩

end HighBandBinaryQuotientTM2Halting
end ThreeTen
end DirichletDivisor
