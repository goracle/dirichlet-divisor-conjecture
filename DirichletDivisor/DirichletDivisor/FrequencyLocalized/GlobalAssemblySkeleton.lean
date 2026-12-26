import DirichletDivisor.FrequencyLocalized.MidEvaluatorContract
import DirichletDivisor.FrequencyLocalized.HighBandBernoulliMachineBridge
import DirichletDivisor.FrequencyLocalized.LowSide

set_option linter.style.whitespace false

/-!
# Global assembly skeleton at `θ = 3/10` (sorry-bearing; NOT part of the green build claim)

Purpose: surface interface mismatches between the five regimes early
(`notes/3-10_status_report_2026-12-17.md` §3.5, §5 item 4).  Nothing here is proved; every `sorry`
marks an open interface.  The file has not been compiled by the author (no Lean toolchain in the
authoring container): run `lake build DirichletDivisor.FrequencyLocalized.GlobalAssemblySkeleton`.

Regimes and the existing statements they should be fed from:

| regime | error source | cost source |
|---|---|---|
| small columns `a < X₀` | exact `B₂` term (`splineBernS`), error 0 | `X₀ · polylog` (`O(log N)` per column) |
| low harmonics | `LowEvaluatorFamily.oracle_error_le_inv` (`≤ 1/N`) | `LowEvaluatorFamily.low_cost_le` |
| mid harmonics | `MidEvaluatorFamily.oracle_error_le_inv` (`≤ 1/N`) | `MidEvaluatorFamily.mid_cost_le` |
| high harmonics | `highBand_splineBernS_and_spectral_large_column_total_bit_time_certificate` (`≤ 2/N`) | same theorem, `C_total N^{3/10+η}` |
| low-side forest | exact | `lowSide_charge_at_balance` (`4 N^{3/10}(1+log N/2)`) |

Known interface mismatches found while writing this (see `GlobalSkeleton.mismatch_*` below):
1. Cost units differ: low/mid are in *evaluator queries × per-query cost*, high is in *TM2 bit
   operations*, the forest is in *branch-length charge*.  A common unit is needed (`RegimeCost`).
2. Exponent form differs: low/mid give `N^{3/10}(log N)^k`, high gives `C N^{3/10+η}` for every `η>0`.
3. Split point: the high theorem splits columns at `A` (small `a < A`, large `A ≤ a ≤ Y`) with
   `1 ≤ A ≤ Y`, while low/mid are indexed by `cubicDyadicBlocks N Y` (shells from `X₀`), so `A = X₀`
   must be matched with the first dyadic shell.
4. Harmonic split: high uses `H ≥ N^{1/15}` real, mid uses `cubicCutoff N = ⌊N^{1/15}⌋+1`; the
   partition-of-unity overlap `ψ_mid + ψ_low` vs `Θ(h/(2H))` is not yet tied to either.
5. Error scale: the three analytic errors are weighted differently (`1/h²` weights inside low/mid,
   none in high); the final rounding step needs total `< 1/2`, i.e. `1/N + 1/N + 2/N` plus the
   smoothing defect, which is not yet in the ledger.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace GlobalSkeleton

/-- A regime's contribution: an error bound and a cost bound at scale `N`, in one common unit. -/
structure RegimeLedger where
  err : ℕ → ℝ
  cost : ℕ → ℝ

/-- Cost envelope `C · N^{θ+η}` for all large `N`. -/
def CostEnvelope (L : RegimeLedger) (θ η : ℝ) : Prop :=
  ∃ C N₀ : ℝ, 0 ≤ C ∧ ∀ N : ℕ, N₀ ≤ (N : ℝ) → L.cost N ≤ C * (N : ℝ) ^ (θ + η)

/-- Error envelope `c / N` for all large `N`. -/
def ErrorEnvelope (L : RegimeLedger) (c : ℝ) : Prop :=
  ∃ N₀ : ℝ, ∀ N : ℕ, N₀ ≤ (N : ℝ) → L.err N ≤ c / (N : ℝ)

/-- The five regimes. -/
structure FiveRegimes where
  small : RegimeLedger
  low : RegimeLedger
  mid : RegimeLedger
  high : RegimeLedger
  forest : RegimeLedger

/-- Interface: every regime meets its error budget (`0, 1, 1, 2, 0` over `N`). -/
structure ErrorBudget (R : FiveRegimes) : Prop where
  small : ErrorEnvelope R.small 0
  low : ErrorEnvelope R.low 1
  mid : ErrorEnvelope R.mid 1
  high : ErrorEnvelope R.high 2
  forest : ErrorEnvelope R.forest 0

/-- Interface: every regime meets the `N^{3/10+η}` runtime envelope, for every `η > 0`. -/
structure RuntimeBudget (R : FiveRegimes) : Prop where
  small : ∀ η > 0, CostEnvelope R.small (3 / 10) η
  low : ∀ η > 0, CostEnvelope R.low (3 / 10) η
  mid : ∀ η > 0, CostEnvelope R.mid (3 / 10) η
  high : ∀ η > 0, CostEnvelope R.high (3 / 10) η
  forest : ∀ η > 0, CostEnvelope R.forest (3 / 10) η

/-- Total error `≤ 4/N`, hence `< 1/2` for large `N` (rounding step). -/
theorem total_error_le (R : FiveRegimes) (h : ErrorBudget R) :
    ∃ N₀ : ℝ, ∀ N : ℕ, N₀ ≤ (N : ℝ) →
      R.small.err N + R.low.err N + R.mid.err N + R.high.err N + R.forest.err N ≤ 4 / (N : ℝ) := by
  sorry

/-- Total runtime `C N^{3/10+η}` for every `η > 0`. -/
theorem total_runtime_le (R : FiveRegimes) (h : RuntimeBudget R) (η : ℝ) (hη : 0 < η) :
    CostEnvelope
      ⟨fun N => R.small.err N, fun N =>
        R.small.cost N + R.low.cost N + R.mid.cost N + R.high.cost N + R.forest.cost N⟩
      (3 / 10) η := by
  sorry

/-! ### Open interfaces: each regime's ledger from the existing theorems -/

/-- Interface mismatch 1/2: low-band ledger from `LowEvaluatorFamily` (queries × cost, polylog
factor). Needs an evaluator family, which does not exist yet (`LowEvaluatorFamily` is a hypothesis). -/
theorem low_ledger (C : ℕ) (F : LowEvaluatorFamily C) :
    ∃ L : RegimeLedger, ErrorEnvelope L 1 ∧ ∀ η > 0, CostEnvelope L (3 / 10) η := by
  sorry

/-- Same for the mid band; needs a `MidEvaluatorFamily` (Hiary cubic evaluator, the largest open block). -/
theorem mid_ledger (F : MidEvaluatorFamily) :
    ∃ L : RegimeLedger, ErrorEnvelope L 1 ∧ ∀ η > 0, CostEnvelope L (3 / 10) η := by
  sorry

/-- High band: needs unit conversion bit-ops → common unit, and `A = X₀` matching (mismatch 3). -/
theorem high_ledger (M : HighBandMinFacMachine)
    (hTime : HighBandSubexponentialBitTime M.machine.time) :
    ∃ L : RegimeLedger, ErrorEnvelope L 2 ∧ ∀ η > 0, CostEnvelope L (3 / 10) η := by
  sorry

/-- Small columns: exact `B₂({N/a})`, `O(log N)` each, `X₀ = N^{3/10}` columns. -/
theorem small_ledger :
    ∃ L : RegimeLedger, ErrorEnvelope L 0 ∧ ∀ η > 0, CostEnvelope L (3 / 10) η := by
  sorry

/-- Forest: `lowSide_charge_at_balance` gives the cost; its hypotheses `hLeaves`/`hSpines`
(smoothed-correction traversal produces this forest) are still open per `LowSide.lean`. -/
theorem forest_ledger :
    ∃ L : RegimeLedger, ErrorEnvelope L 0 ∧ ∀ η > 0, CostEnvelope L (3 / 10) η := by
  sorry

/-- **Global theorem (skeleton).**  The divisor-sum value is recovered by rounding the sum of the
five regimes, and the whole computation costs `N^{3/10+η}`. -/
theorem global_three_tenths
    (C : ℕ) (FL : LowEvaluatorFamily C) (FM : MidEvaluatorFamily)
    (M : HighBandMinFacMachine) (hTime : HighBandSubexponentialBitTime M.machine.time) :
    ∃ R : FiveRegimes, ErrorBudget R ∧ RuntimeBudget R := by
  sorry

end GlobalSkeleton
end ThreeTen
end DirichletDivisor
