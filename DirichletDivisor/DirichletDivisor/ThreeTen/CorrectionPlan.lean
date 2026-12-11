import DirichletDivisor.ThreeTen.Arch
import DirichletDivisor.ThreeTen.CorrQuadrature

set_option linter.style.whitespace false

/-!
# The correction evaluator as a counted call set

Second instance of the pattern started in `BlockPlan.lean` / `BalancedPlan.lean`: an evaluator
whose **output and cost are sums over the same explicit finite set of primitive calls**, so that
the cost field charges the computation producing the output instead of being free data.

Here the call set is the correction window `W = {m : |N - m| < L}` (`CorrWindow.lean`): one call
per integer `m ∈ W`, returning that integer's restricted divisor count `d_{Y,X}(m)` and the
defect value `Ehat n m`. `CorrPlan` bundles

* `output n = Σ_{m ∈ W} d_{Y,X}(m) · Ehat n m` — exactly the `hcomp` shape required by
  `CorrQuadrature.hCorr_of_quadrature`, so `CorrPlan.hCorr` discharges the ledger field;
* `cost N = Σ_{m ∈ W} callCost N m` — the same index set;
* `cost_le` : `cost N ≤ N^λ · (3 · fc N)` — **proved** from `CorrWindow.card_window_le`
  (`#W ≤ 2L + 1`) and the scale hypothesis `L ≤ N^λ`.

The two remaining assumptions are named and separated:

* `fc` with `hcall`/`hfactor` — the per-call cost envelope, `N^{o(1)}`. This is the *classical,
  repo-allowed* input (one factorization per integer, Lenstra–Pomerance), not a research gap.
* `η` with `hacc` in `CorrPlan.hCorr` — per-value accuracy of `Ehat` (WP-C).

`CorrPlan.toEvaluator` produces an `Arch.CorrectionEvaluator` whose `cost_bound` is this theorem.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset MeasureTheory

/-- A correction evaluator given as a plan: one primitive call per integer of the window. -/
structure CorrPlan (lam : ℝ) where
  /-- Column and row cutoffs of the restricted divisor count. -/
  Y : ℕ → ℕ
  X : ℕ → ℕ
  /-- Smoothing radius (the ledger's `L`). -/
  L : ℕ → ℝ
  /-- Output of the per-value defect evaluator at integer `m`. -/
  Ehat : ℕ → ℕ → ℝ
  /-- Cost of the single call at integer `m`, at scale `N`. -/
  callCost : ℝ → ℕ → ℝ
  /-- Per-call cost envelope. -/
  fc : ℝ → ℝ
  hlam : 0 ≤ lam
  hL : ∀ n : ℕ, 0 ≤ L n
  /-- The window radius is at most `N^λ`. -/
  hLscale : ∀ N : ℝ, 2 ≤ N → L ⌊N⌋₊ ≤ N ^ lam
  hfcnn : ∀ N : ℝ, 2 ≤ N → 0 ≤ fc N
  /-- Every call of the plan costs at most the envelope. -/
  hcall : ∀ N : ℝ, 2 ≤ N → ∀ m ∈ window ((⌊N⌋₊ : ℝ) + 1) (L ⌊N⌋₊), callCost N m ≤ fc N
  /-- The envelope is `N^{o(1)}` (factoring; classical). -/
  hfactor : ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → fc N ≤ C * N ^ ε

namespace CorrPlan

variable {lam : ℝ} (P : CorrPlan lam)

/-- The plan's call set at scale `N`: the correction window. -/
noncomputable def calls (N : ℝ) : Finset ℕ :=
  window ((⌊N⌋₊ : ℝ) + 1) (P.L ⌊N⌋₊)

/-- The assembled correction value: one term per call. -/
noncomputable def output (n : ℕ) : ℝ :=
  ∑ m ∈ window ((n : ℝ) + 1) (P.L n), (dYX (P.Y n) (P.X n) m : ℝ) * P.Ehat n m

/-- The plan's cost: the same index set as `output`. -/
noncomputable def cost (N : ℝ) : ℝ :=
  ∑ m ∈ P.calls N, P.callCost N m

/-- The `N^{o(1)}` factor of the cost bound. -/
noncomputable def factorCost (N : ℝ) : ℝ := 3 * P.fc N

/-- **The correction cost bound, proved** from the window cardinality and the per-call envelope. -/
theorem cost_le : ∀ N : ℝ, 2 ≤ N → P.cost N ≤ N ^ lam * P.factorCost N := by
  intro N hN
  have hN1 : (1 : ℝ) ≤ N := by linarith
  have hfc0 : 0 ≤ P.fc N := P.hfcnn N hN
  have hcard : ((window ((⌊N⌋₊ : ℝ) + 1) (P.L ⌊N⌋₊)).card : ℝ) ≤ 2 * P.L ⌊N⌋₊ + 1 :=
    card_window_le ((⌊N⌋₊ : ℝ) + 1) (P.L ⌊N⌋₊) (by positivity) (P.hL _)
  have hscale := P.hLscale N hN
  have hone : (1 : ℝ) ≤ N ^ lam := Real.one_le_rpow hN1 P.hlam
  unfold cost calls factorCost
  calc ∑ m ∈ window ((⌊N⌋₊ : ℝ) + 1) (P.L ⌊N⌋₊), P.callCost N m
      ≤ ∑ _m ∈ window ((⌊N⌋₊ : ℝ) + 1) (P.L ⌊N⌋₊), P.fc N :=
        Finset.sum_le_sum (P.hcall N hN)
    _ = ((window ((⌊N⌋₊ : ℝ) + 1) (P.L ⌊N⌋₊)).card : ℝ) * P.fc N := by
        rw [Finset.sum_const, nsmul_eq_mul]
    _ ≤ (2 * P.L ⌊N⌋₊ + 1) * P.fc N := mul_le_mul_of_nonneg_right hcard hfc0
    _ ≤ (2 * N ^ lam + 1) * P.fc N := by
        apply mul_le_mul_of_nonneg_right _ hfc0
        linarith
    _ ≤ N ^ lam * (3 * P.fc N) := by
        nlinarith [mul_nonneg hfc0 (sub_nonneg.mpr hone)]

/-- `factorCost` is `N^{o(1)}` because `fc` is. -/
theorem factorCost_bound :
    ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → P.factorCost N ≤ C * N ^ ε := by
  intro ε hε
  obtain ⟨C, hC, h⟩ := P.hfactor ε hε
  refine ⟨3 * C, by linarith, fun N hN => ?_⟩
  unfold factorCost
  calc 3 * P.fc N ≤ 3 * (C * N ^ ε) := by
        have := h N hN
        linarith
    _ = 3 * C * N ^ ε := by ring

/-- The `Arch.CorrectionEvaluator` built from the plan: its `cost_bound` is `cost_le`. -/
noncomputable def toEvaluator (Lg : ThreeTenBaseLedger)
    (hout : ∀ n : ℕ, P.output n = Lg.cCorr n) : CorrectionEvaluator Lg lam where
  output := P.output
  output_eq_cCorr := hout
  cost := P.cost
  factorCost := P.factorCost
  cost_bound := P.cost_le
  hfactor := P.factorCost_bound

/-- **The ledger field `hCorr` for the plan's output**, from per-value accuracy only
(`CorrQuadrature.hCorr_of_quadrature` with `hcomp` holding by definition). -/
theorem hCorr (N0 : ℝ) (ψ : ℕ → Measure ℝ) (η eQuad : ℕ → ℝ) (hη : ∀ n : ℕ, 0 ≤ η n)
    (hacc : ∀ n : ℕ, ∀ m ∈ window ((n : ℝ) + 1) (P.L n),
      |P.Ehat n m - defect (ψ n) ((n : ℝ) + 1 - (m : ℝ))| ≤ η n)
    (hbud : ∀ n : ℕ, (P.Y n : ℝ) * (2 * P.L n + 1) * η n ≤ eQuad n) :
    ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
      |P.output n - corrSum (ψ n) (P.L n) ((n : ℝ) + 1) (P.Y n) (P.X n)| ≤ eQuad n :=
  hCorr_of_quadrature N0 P.Y P.X ψ P.L P.output eQuad η P.Ehat P.hL hη
    (fun _ => rfl) hacc hbud

end CorrPlan

end ThreeTen
end DirichletDivisor
