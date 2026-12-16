module

public import DirichletDivisor.FrequencyLocalized.OraclePrecision
public import DirichletDivisor.FrequencyLocalized.LowModeTotalCalls

@[expose] public section

set_option linter.style.whitespace false

/-!
# Low + middle band: total evaluator queries and combined oracle error

`OraclePrecision` closes the `≤ 1/N` oracle-error ledger for the low band and the middle band
separately, and `CubicDyadic` bounds the block-query count `H · #blocks`.  This file assembles the
two bands:

* `lowMid_moment_queries_le` — the number of prefix-moment oracle queries of both bands together
  (`L · #blocks · (D_low + 1) + H · #blocks · (D_mid + 1)`) is at most
  `6 N^{3/10} (⌊log₂ Y⌋ + 1) · ((672 L + 24 log₂ N + 6734) + (24 log₂ N + 7694))`,
  i.e. `N^{3/10}` times a polylogarithm for `L` polylogarithmic.
* `lowMid_oracle_error_le_two_inv` — with a single evaluator `eval` meeting both accuracy
  contracts, the combined weighted oracle error of the two bands is `≤ 2/N`.

Nothing here constructs an evaluator: `eval`, its accuracy `ε`, and its per-query cost
(polylogarithmic) remain explicit hypotheses.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- **Total moment queries of the low and middle bands.**  The low band charges `L` harmonics
(each block needs `D_low + 1` moments), the middle band charges all `H = cubicCutoff N`
harmonics (each block needs `D_mid + 1` moments).  For `L ≤ H` this is `N^{3/10}` times a
polylogarithm. -/
theorem lowMid_moment_queries_le (N Y L : ℕ) (hN : 2 ^ 36 ≤ N) (hL : L ≤ cubicCutoff N) :
    ((L : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)) *
        ((672 * L + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ) +
      ((cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)) *
        ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ)
    ≤ 6 * (N : ℝ) ^ (3 / 10 : ℝ) * ((Nat.log 2 Y : ℝ) + 1) *
        (((672 * L + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ) +
          ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ)) := by
  have hq := cubicDyadicBlocks_queryCount_le N Y hN
  have hLc : (L : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ) ≤
      (cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ) :=
    mul_le_mul_of_nonneg_right (by exact_mod_cast hL) (Nat.cast_nonneg _)
  have hd1 : (0 : ℝ) ≤ ((672 * L + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ) := Nat.cast_nonneg _
  have hd2 : (0 : ℝ) ≤ ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ) := Nat.cast_nonneg _
  have hB : (0 : ℝ) ≤ 6 * (N : ℝ) ^ (3 / 10 : ℝ) * ((Nat.log 2 Y : ℝ) + 1) := by positivity
  calc ((L : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)) *
          ((672 * L + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ) +
        ((cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)) *
          ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ)
      ≤ ((cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)) *
          ((672 * L + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ) +
        ((cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)) *
          ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ) :=
        add_le_add (mul_le_mul_of_nonneg_right hLc hd1) le_rfl
    _ = ((cubicCutoff N : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)) *
          (((672 * L + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ) +
            ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ)) := by ring
    _ ≤ (6 * (N : ℝ) ^ (3 / 10 : ℝ) * ((Nat.log 2 Y : ℝ) + 1)) *
          (((672 * L + 24 * Nat.log 2 N + 6734 : ℕ) : ℝ) +
            ((24 * Nat.log 2 N + 7694 : ℕ) : ℝ)) :=
        mul_le_mul_of_nonneg_right hq (add_nonneg hd1 hd2)

/-- **Combined oracle error of the low and middle bands.**  One evaluator `eval` per band
(the low band's takes no cubic key) with moment accuracy `ε` meeting both precision budgets
gives total weighted oracle error `≤ 2/N`. -/
theorem lowMid_oracle_error_le_two_inv
    (evalMid : ℕ → ℕ → ℕ → ℤ → ℤ → ℤ → ℂ) (evalLow : ℕ → ℕ → ℕ → ℤ → ℤ → ℂ) (ε : ℝ)
    (N Y L : ℕ) (hN : 2 ^ 36 ≤ N) (hLH : (L : ℝ) ≤ 2 * (N : ℝ) ^ (1 / 15 : ℝ))
    (Hs : Finset ℕ) (hHs : Hs ⊆ Finset.Icc 1 (cubicCutoff N)) (hε : 0 ≤ ε)
    (horacleMid : ∀ h ∈ Hs, ∀ p ∈ cubicDyadicBlocks N Y, ∀ m ≤ cubicShellMomentDegree N,
      ‖evalMid (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2)
          (cubicShellKey3 h N p.1 p.2) -
        cubicPrefixMoment (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2)
          (cubicShellKey3 h N p.1 p.2)‖ ≤ ε)
    (horacleLow : ∀ h ∈ Finset.Icc 1 L, ∀ p ∈ cubicDyadicBlocks N Y,
      ∀ m ≤ lowShellMomentDegree N L,
      ‖evalLow (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2) -
        cubicPrefixMoment (cubicBlockLength N p.1) (cubicBlockLength N p.1) m
          (cubicShellKey1 h N p.1 p.2) (cubicShellKey2 h N p.1 p.2) 0‖ ≤ ε)
    (hprecMid : (ε * (2 * (Y : ℝ) * Real.exp (2 * Real.pi * (1 / 2 + 2)))) *
        (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) ≤ 1 / (N : ℝ))
    (hprecLow : (ε * (2 * (Y : ℝ) * Real.exp (2 * Real.pi * ((L : ℝ) + 2)))) *
        (6 * ((Nat.log 2 Y : ℝ) + 1) * cubicScale N) ≤ 1 / (N : ℝ)) :
    (∑ h ∈ Hs, (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖cubicShellOracleBlock evalMid N p.1 h p.2 (cubicBlockLength N p.1) -
            cubicShellTaylorBlock N p.1 h p.2 (cubicBlockLength N p.1)‖) +
      (∑ h ∈ Finset.Icc 1 L, (1 / (h : ℝ) ^ 2) *
        ∑ p ∈ cubicDyadicBlocks N Y,
          ‖lowShellOracleBlock evalLow N p.1 h L p.2 (cubicBlockLength N p.1) -
            lowShellTaylorBlock N p.1 h L p.2 (cubicBlockLength N p.1)‖) ≤
      2 / (N : ℝ) := by
  have hMid := cubicShell_oracle_error_le_inv_closed evalMid ε N Y hN Hs hHs hε
    horacleMid hprecMid
  have hLow := lowShell_oracle_error_le_inv_closed evalLow ε N Y L hN hLH hε
    horacleLow hprecLow
  calc _ ≤ 1 / (N : ℝ) + 1 / (N : ℝ) := add_le_add hMid hLow
    _ = 2 / (N : ℝ) := by ring

end ThreeTen
end DirichletDivisor
