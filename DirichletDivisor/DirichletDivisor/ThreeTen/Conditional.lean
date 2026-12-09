import DirichletDivisor.CostLedger
import DirichletDivisor.NearestInteger
import DirichletDivisor.ThreeTen.Costs

set_option linter.style.whitespace false

/-!
# Conditional `N^{3/10+o(1)}` theorem (`notes/3-10_conditional_case.md` §7)

`ThreeTenData` packages one run of the partial-Riesz / box-spline evaluator for
`A_n = R(n+1)` (the Hoying sum).  Its fields split into three kinds.

**Open research obligations** (the items still open in the notes):
* `herr` — the global ledger: exact decomposition (§7.1), finite-interval B-process with the
  `a = Y` Fresnel endpoint (§7.2), dual tail (§7.3), block approximation and precision
  (§7.4, §7.6) together give `|Â(n) - R(n+1)| < 1/4`.

**Structural cost model** (each field says how the run's work is counted, not what its
exponent is; the exponent `3/10` is then PROVED here):
* `hhigh` — high side: per-block polylog work `Pf` over the dyadic shells `X_j ≤ N^{2/5} Pf`
  of the restricted cone, each shell costing `shellCost N (N^{4/15}) X_j` (eqs. 4.8–4.10);
* `hlow`  — low side: per-node polylog work over a forest whose branch count is the spine
  charge `4 N^{3/10}(1 + log N / 2)` — exactly the output of
  `lowSide_charge_at_balance` (proved from the Sladkey development);
* `hend`  — `a = Y` endpoint rows: `N^{1/15}` rows, polylog each;
* `helem` — elementary main terms: polylog;
* `hcorr` — local correction: `≤ 2L + 1` integers with `L = N^{3/10}`, each costing
  `factorCost`.

**Classical input** (allowed by the repo convention):
* `hfactor` — factoring is `N^{o(1)}` expected time (Lenstra–Pomerance).

`ThreeTenData.correct_and_fast` : for `n + 1 ≥ N0`, `a(n) = round Â(n)`; and for every
`ε > 0` the total cost is `≤ C_ε N^{3/10 + ε}` for all `N ≥ 2`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- One run of the `3/10` evaluator: output, ledger, and structural cost model. -/
structure ThreeTenData where
  /-- Output `Â(n)`. -/
  Ahat : ℕ → ℝ
  /-- Threshold above which the ledger is claimed. -/
  N0 : ℝ
  /-- **Open:** the global error ledger (§7 items 1, 2, 3, 6). -/
  herr : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → |Ahat n - R ((n : ℝ) + 1)| < 1 / 4
  /-- Polylogarithmic work/precision factor (block degree, bit length, …). -/
  Pf : ℝ → ℝ
  Pf_one : ∀ N : ℝ, 2 ≤ N → 1 ≤ Pf N
  Pf_poly : Polylog Pf
  /-- Dyadic shells of the restricted cone `Q ≤ X ≤ M`, `M ≤ N^{2/5} Pf`. -/
  nShells : ℝ → ℕ
  nShells_poly : Polylog (fun N => (nShells N : ℝ))
  shellX : ℝ → ℕ → ℝ
  shellX_nonneg : ∀ N : ℝ, ∀ j : ℕ, 0 ≤ shellX N j
  shellX_le : ∀ N : ℝ, ∀ j : ℕ, 2 ≤ N → shellX N j ≤ N ^ (2 / 5 : ℝ) * Pf N
  /-- Cost components, as functions of `N = n + 1`. -/
  highCost : ℝ → ℝ
  lowCost : ℝ → ℝ
  endCost : ℝ → ℝ
  elemCost : ℝ → ℝ
  corrCost : ℝ → ℝ
  factorCost : ℝ → ℝ
  /-- High side (4.8)–(4.10), cubic table on the restricted cone. -/
  hhigh : ∀ N : ℝ, 2 ≤ N →
    highCost N ≤ Pf N * ∑ j ∈ range (nShells N), shellCost N (N ^ (4 / 15 : ℝ)) (shellX N j)
  /-- Low side: the spine charge at frontier `P ≤ N^{4/15}` (`lowSide_charge_at_balance`). -/
  hlow : ∀ N : ℝ, 2 ≤ N →
    lowCost N ≤ Pf N * (4 * N ^ (3 / 10 : ℝ) * (1 + Real.log N / 2))
  /-- The `a = Y` Fresnel endpoint: `N^{1/15}` active rows. -/
  hend : ∀ N : ℝ, 2 ≤ N → endCost N ≤ Pf N * N ^ (1 / 15 : ℝ)
  /-- Elementary main terms (harmonic numbers, Bernoulli polynomial part). -/
  helem : ∀ N : ℝ, 2 ≤ N → elemCost N ≤ Pf N
  /-- Local correction: `2L + 1` integers near `N`, `L = N^{3/10}`. -/
  hcorr : ∀ N : ℝ, 2 ≤ N → corrCost N ≤ (2 * N ^ (3 / 10 : ℝ) + 1) * factorCost N
  factor_nonneg : ∀ N : ℝ, 2 ≤ N → 0 ≤ factorCost N
  /-- **Classical:** factoring in `N^{o(1)}` (Lenstra–Pomerance, expected time). -/
  hfactor : ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → factorCost N ≤ C * N ^ ε

namespace ThreeTenData

variable (D : ThreeTenData)

/-- Total cost. -/
def totalCost (N : ℝ) : ℝ :=
  D.highCost N + D.lowCost N + D.endCost N + D.elemCost N + D.corrCost N

theorem Pf_nonneg (N : ℝ) (hN : 2 ≤ N) : 0 ≤ D.Pf N := by
  have := D.Pf_one N hN
  linarith

/-- **High side is `CostBound (3/10)`.** -/
theorem high_costBound : CostBound (3 / 10) D.highCost := by
  have hp1 : Polylog (fun N => (D.nShells N : ℝ) * D.Pf N) :=
    Polylog.mul D.nShells_poly D.Pf_poly D.Pf_nonneg
  have hp2 : Polylog (fun N => D.Pf N * ((D.nShells N : ℝ) * D.Pf N)) :=
    Polylog.mul D.Pf_poly hp1 (fun N hN => mul_nonneg (Nat.cast_nonneg _) (D.Pf_nonneg N hN))
  have hp3 : Polylog (fun N => 4 * (D.Pf N * ((D.nShells N : ℝ) * D.Pf N))) :=
    Polylog.mul (Polylog.const 4 (by norm_num)) hp2
      (fun N hN => mul_nonneg (D.Pf_nonneg N hN)
        (mul_nonneg (Nat.cast_nonneg _) (D.Pf_nonneg N hN)))
  refine costBound_of_le (costBound_of_polylog (3 / 10) hp3) (fun N hN => ?_)
  have hN1 : 1 ≤ N := by linarith
  have hsum := shellSum_le N (D.Pf N) hN1 (D.Pf_one N hN) (D.nShells N) (D.shellX N)
    (D.shellX_nonneg N) (fun j => D.shellX_le N j hN)
  calc D.highCost N
      ≤ D.Pf N * ∑ j ∈ range (D.nShells N), shellCost N (N ^ (4 / 15 : ℝ)) (D.shellX N j) :=
        D.hhigh N hN
    _ ≤ D.Pf N * ((D.nShells N : ℝ) * (4 * (N ^ (3 / 10 : ℝ) * D.Pf N))) :=
        mul_le_mul_of_nonneg_left hsum (D.Pf_nonneg N hN)
    _ = N ^ (3 / 10 : ℝ) * (4 * (D.Pf N * ((D.nShells N : ℝ) * D.Pf N))) := by ring

/-- **Low side is `CostBound (3/10)`.** -/
theorem low_costBound : CostBound (3 / 10) D.lowCost := by
  have hp : Polylog (fun N => 4 * (D.Pf N * (1 + Real.log N / 2))) := by
    have h1 : Polylog (fun N => D.Pf N * (1 + Real.log N / 2)) :=
      Polylog.mul D.Pf_poly Polylog.one_add_log_half
        (fun N hN => by
          have := log_nonneg_of_two_le hN
          linarith)
    exact Polylog.mul (Polylog.const 4 (by norm_num)) h1
      (fun N hN => mul_nonneg (D.Pf_nonneg N hN) (by
          have := log_nonneg_of_two_le hN
          linarith))
  refine costBound_of_le (costBound_of_polylog (3 / 10) hp) (fun N hN => ?_)
  calc D.lowCost N ≤ D.Pf N * (4 * N ^ (3 / 10 : ℝ) * (1 + Real.log N / 2)) := D.hlow N hN
    _ = N ^ (3 / 10 : ℝ) * (4 * (D.Pf N * (1 + Real.log N / 2))) := by ring

/-- **Endpoint is `CostBound (3/10)`** (it is in fact `N^{1/15+o(1)}`). -/
theorem end_costBound : CostBound (3 / 10) D.endCost := by
  refine costBound_of_le (costBound_of_polylog (3 / 10) D.Pf_poly) (fun N hN => ?_)
  have hN1 : 1 ≤ N := by linarith
  calc D.endCost N ≤ D.Pf N * N ^ (1 / 15 : ℝ) := D.hend N hN
    _ ≤ D.Pf N * N ^ (3 / 10 : ℝ) :=
        mul_le_mul_of_nonneg_left (endpoint_le N hN1) (D.Pf_nonneg N hN)
    _ = N ^ (3 / 10 : ℝ) * D.Pf N := by ring

/-- **Elementary terms are `CostBound (3/10)`.** -/
theorem elem_costBound : CostBound (3 / 10) D.elemCost := by
  refine costBound_of_le (costBound_of_polylog (3 / 10) D.Pf_poly) (fun N hN => ?_)
  have hN1 : 1 ≤ N := by linarith
  have hpow : 1 ≤ N ^ (3 / 10 : ℝ) := Real.one_le_rpow hN1 (by norm_num)
  have hP := D.Pf_nonneg N hN
  calc D.elemCost N ≤ D.Pf N := D.helem N hN
    _ = 1 * D.Pf N := by ring
    _ ≤ N ^ (3 / 10 : ℝ) * D.Pf N := mul_le_mul_of_nonneg_right hpow hP

/-- **Correction is `≤ C N^{3/10+ε}`** for every `ε > 0`. -/
theorem corr_le (ε : ℝ) (hε : 0 < ε) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → D.corrCost N ≤ C * N ^ (3 / 10 + ε) := by
  obtain ⟨C, hC, h⟩ := D.hfactor ε hε
  refine ⟨3 * C, by positivity, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hN1 : 1 ≤ N := by linarith
  have hpow : 1 ≤ N ^ (3 / 10 : ℝ) := Real.one_le_rpow hN1 (by norm_num)
  have hf0 := D.factor_nonneg N hN
  have hpos : 0 ≤ N ^ (3 / 10 : ℝ) := by linarith
  calc D.corrCost N ≤ (2 * N ^ (3 / 10 : ℝ) + 1) * D.factorCost N := D.hcorr N hN
    _ ≤ (3 * N ^ (3 / 10 : ℝ)) * D.factorCost N :=
        mul_le_mul_of_nonneg_right (by linarith) hf0
    _ ≤ (3 * N ^ (3 / 10 : ℝ)) * (C * N ^ ε) :=
        mul_le_mul_of_nonneg_left (h N hN) (by linarith)
    _ = 3 * C * N ^ (3 / 10 + ε) := by
        rw [Real.rpow_add hN0]
        ring

/-- **Speed.**  For every `ε > 0`, total cost `≤ C N^{3/10 + ε}`. -/
theorem cost_le (ε : ℝ) (hε : 0 < ε) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → D.totalCost N ≤ C * N ^ (3 / 10 + ε) := by
  obtain ⟨C1, h1, e1⟩ := D.high_costBound.eps (b := 3 / 10) le_rfl ε hε
  obtain ⟨C2, h2, e2⟩ := D.low_costBound.eps (b := 3 / 10) le_rfl ε hε
  obtain ⟨C3, h3, e3⟩ := D.end_costBound.eps (b := 3 / 10) le_rfl ε hε
  obtain ⟨C4, h4, e4⟩ := D.elem_costBound.eps (b := 3 / 10) le_rfl ε hε
  obtain ⟨C5, h5, e5⟩ := D.corr_le ε hε
  refine ⟨C1 + C2 + C3 + C4 + C5, by positivity, fun N hN => ?_⟩
  have a1 := e1 N hN
  have a2 := e2 N hN
  have a3 := e3 N hN
  have a4 := e4 N hN
  have a5 := e5 N hN
  unfold totalCost
  have hexp : (C1 + C2 + C3 + C4 + C5) * N ^ (3 / 10 + ε)
      = C1 * N ^ (3 / 10 + ε) + C2 * N ^ (3 / 10 + ε) + C3 * N ^ (3 / 10 + ε)
        + C4 * N ^ (3 / 10 + ε) + C5 * N ^ (3 / 10 + ε) := by ring
  rw [hexp]
  linarith

/-- **Correctness.**  For `n + 1 ≥ N0`, the nearest integer to `Â(n)` is `a(n)`. -/
theorem correct (n : ℕ) (hn : D.N0 ≤ (n : ℝ) + 1) :
    (hoyingSum n : ℤ) = round (D.Ahat n) :=
  (round_eq_hoyingSum_of_R n (D.Ahat n) (D.herr n hn)).symm

/-- **Top-level conditional `3/10` statement.** -/
theorem correct_and_fast :
    (∀ n : ℕ, D.N0 ≤ (n : ℝ) + 1 → (hoyingSum n : ℤ) = round (D.Ahat n)) ∧
    (∀ ε : ℝ, 0 < ε →
      ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → D.totalCost N ≤ C * N ^ (3 / 10 + ε)) :=
  ⟨fun n hn => D.correct n hn, fun ε hε => D.cost_le ε hε⟩

end ThreeTenData

end ThreeTen
end DirichletDivisor
