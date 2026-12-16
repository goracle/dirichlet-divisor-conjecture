module

public import DirichletDivisor.FrequencyLocalized.CubicTotalCalls
public import DirichletDivisor.FrequencyLocalized.LowMode

@[expose] public section

set_option linter.style.whitespace false

/-!
# Folding the low-band charge into the total-calls ledger

`CubicTotalCalls.cubic_total_calls_le` charges every harmonic `1 ≤ h ≤ H = cubicCutoff N`
uniformly at the `H`-rate block-query cost `H · #blocks`.  That uniform charge already proves
the end-to-end `N^{3/10+o(1)}` bound, but it does not exhibit that the `h ≤ L` share of it is
cheaper and needs no cubic rounding table or external cubic-sum primitive
(`LowModeBlockLedger`, `LowModeAggregateLedger`): the low band only ever uses the self-contained
degree-`lowEnvOrder N L` Taylor polynomial.

This file makes that split explicit.  `cubicCutoff_blocks_eq_low_add_rest` rewrites the single
`H · #blocks` term as `L · #blocks + (H - L) · #blocks` for any `L ≤ H`, and
`cubic_total_calls_low_separated_le` reassembles `cubic_total_calls_le`'s conclusion on this
split sum while separately bounding the low share at its own, cheaper `L`-rate
(`low_mode_calls_le_three_tenths`, `≤ 3 L (log₂ Y + 1) N^{3/10}`, `LowMode.lean`, no external
evaluator). The total is unchanged — this is purely an accounting refinement that isolates the
low band's table-free charge inside the existing budget, not a new complexity bound. -/

namespace DirichletDivisor
namespace ThreeTen

/-- Splitting the uniform `H`-rate block-query charge at any `L ≤ H = cubicCutoff N`: the
`h ≤ L` share and the `L < h ≤ H` share sum back to the original charge. -/
theorem cubicCutoff_blocks_eq_low_add_rest (N Y L : ℕ) (hL : L ≤ cubicCutoff N) :
    (cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ) =
      (L : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ) +
        ((cubicCutoff N - L : ℕ) : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ) := by
  have hsplit : (cubicCutoff N : ℝ) = (L : ℝ) + ((cubicCutoff N - L : ℕ) : ℝ) := by
    rw [Nat.cast_sub hL]
    ring
  rw [hsplit]
  ring

/-- **The low-band charge, isolated.**  The `h ≤ L` share of the block-query cost is at most
`3 L (log₂ Y + 1) N^{3/10}`, no rounded cubic key and no external Hiary-style primitive
required — restated here from `LowMode.low_mode_calls_le_three_tenths` for direct use alongside
`cubic_total_calls_le`. -/
theorem low_mode_charge_isolated_le (N Y L : ℕ) (hN : 2 ^ 36 ≤ N) :
    (L : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)
      ≤ 3 * (L : ℝ) * ((Nat.log 2 Y : ℝ) + 1) * (N : ℝ) ^ (3 / 10 : ℝ) :=
  low_mode_calls_le_three_tenths N Y L hN

/-- **Total calls with the low-band charge folded in and isolated.**  Same conclusion and same
bound as `cubic_total_calls_le`, with the `H`-rate block-query term rewritten as
`(low-band charge) + (rest)`; the low-band summand alone satisfies the cheaper, table-free
`L`-rate bound of `low_mode_charge_isolated_le`. -/
theorem cubic_total_calls_low_separated_le (N Y L : ℕ) (hN : 2 ^ 36 ≤ N) (hY : Y ^ 30 ≤ N ^ 11)
    (hL : L ≤ cubicCutoff N)
    (A : ℝ) (hA : 0 ≤ A) (F : ℝ)
    (hF : F ≤ 4 * (N : ℝ) ^ (3 / 10 : ℝ) * (1 + Real.log (N : ℝ) / 2)) :
    ((L : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)
        + ((cubicCutoff N - L : ℕ) : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ))
      + (cubicShellStart N : ℝ)
      + ∑ j ∈ Finset.range (Nat.log 2 Y + 1),
          ((window (N : ℝ) ((Y : ℝ) * nearThreshold ((cubicCutoff N : ℝ) * 2 ^ j) (N : ℝ) A)).card
            : ℝ)
      + F
    ≤ (29 + 4 * A ^ 2 / dilC ^ 2) * (N : ℝ) ^ (3 / 10 : ℝ) * (Real.log (N : ℝ) + 1) ^ 2
    ∧ (L : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)
      ≤ 3 * (L : ℝ) * ((Nat.log 2 Y : ℝ) + 1) * (N : ℝ) ^ (3 / 10 : ℝ) := by
  have hmain := cubic_total_calls_le N Y hN hY A hA F hF
  have hsplit := cubicCutoff_blocks_eq_low_add_rest N Y L hL
  refine ⟨?_, low_mode_charge_isolated_le N Y L hN⟩
  linarith [hmain, hsplit]

end ThreeTen
end DirichletDivisor
