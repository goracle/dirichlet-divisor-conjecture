import DirichletDivisor.ThreeTen.Arch
import DirichletDivisor.ThreeTen.CostPlan

set_option linter.style.whitespace false

/-!
# The S-side evaluator from three counted plans

Last of the four `Arch.lean` evaluators to be charged to real work.  `Arch.SEvaluator` splits the
smoothed-sum side into bulk (B-process rows/blocks, exponent `eHigh λ y`), endpoint rows
(`eEnd λ y = y − λ`) and elementary terms (exponent `0`), each with a free `cost` and a
`CostBound` field.

`SPlan` replaces the three cost fields by three `CountedPlan`s (`CostPlan.lean`): each piece is
an explicit call set whose cardinality carries the exponent, and whose per-call cost is a named
polylog primitive.  The three outputs are sums over those same call sets, and the only
correctness datum left is `assembles`: that they add up to the ledger's `cS`.

Index types record the intended call sets:

* bulk `(n, b, j)` — frequency `n ≤ M`, dyadic dual band `b`, block `j` within the band
  (the `OscRegroup` frequency-first form, rows grouped as in `BlockPlan`);
* endpoint `(n, k)` — the `a = Y` transition rows, one per frequency and dual index;
* elementary `n` — the closed-form `elemBox` pieces.

`toEvaluator` then produces an `Arch.SEvaluator` whose three cost bounds are theorems.  What is
*not* proved here: the concrete `calls` sets for the cone geometry and their cardinality bounds
(the analogue of `BlockPlan.card_blockIndex_le` for the unbalanced cone), and `assembles`
itself — which is the content of WP-B3…B6.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The S side presented as three counted plans plus the assembly identity. -/
structure SPlan (Lg : ThreeTenBaseLedger) (lam y : ℝ) where
  /-- B-process bulk: one call per block of dual rows. -/
  bulk : CountedPlan (ℕ × ℕ × ℕ) (eHigh lam y)
  /-- Endpoint (`a = Y`) transition rows. -/
  endpoint : CountedPlan (ℕ × ℕ) (eEnd lam y)
  /-- Elementary closed-form terms. -/
  elementary : CountedPlan ℕ 0
  /-- The three outputs assemble to the ledger's `cS`. -/
  assembles : ∀ n : ℕ,
    bulk.output n + endpoint.output n + elementary.output n = Lg.cS n

namespace SPlan

variable {Lg : ThreeTenBaseLedger} {lam y : ℝ} (P : SPlan Lg lam y)

/-- The assembled S-side output. -/
noncomputable def output (n : ℕ) : ℝ :=
  P.bulk.output n + P.endpoint.output n + P.elementary.output n

theorem output_eq_cS (n : ℕ) : P.output n = Lg.cS n := P.assembles n

/-- **The `Arch.SEvaluator` with all three cost bounds proved** from the call counts. -/
noncomputable def toEvaluator : SEvaluator Lg lam y where
  bulkOutput := P.bulk.output
  endpointOutput := P.endpoint.output
  elementaryOutput := P.elementary.output
  output := P.output
  output_decomp := fun _ => rfl
  output_eq_cS := P.assembles
  bulkCost := P.bulk.cost
  bulk_cost_bound := P.bulk.cost_bound
  endpointCost := P.endpoint.cost
  endpoint_cost_bound := P.endpoint.cost_bound
  elementaryCost := P.elementary.cost
  elementary_cost_bound := P.elementary.cost_bound

/-- Each cost of the evaluator is the corresponding plan's counted cost, by definition. -/
theorem toEvaluator_costs :
    (P.toEvaluator).bulkCost = P.bulk.cost ∧
      (P.toEvaluator).endpointCost = P.endpoint.cost ∧
      (P.toEvaluator).elementaryCost = P.elementary.cost :=
  ⟨rfl, rfl, rfl⟩

end SPlan

end ThreeTen
end DirichletDivisor
