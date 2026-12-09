import DirichletDivisor.NearestInteger
import DirichletDivisor.ThreeTen.Hyperbola

set_option linter.style.whitespace false

/-!
# The `3/10` error ledger (`3-10_conditional_case.md` §7, items 1–3 and 6)

The exact identity `R_exact_decomp` (proved) gives, for `N = n + 1`,

  `R(N) = 2 (S - Corr) - Box + Mid`.

The evaluator outputs `Â = 2 (cS - cCorr) - Box + cMid`: `Box` is computed exactly; the
other three are approximations.  `ThreeTenLedger` records one error source per open
analytic obligation, each required to be `≤ 1/N`:

| field     | source                                                              |
|-----------|---------------------------------------------------------------------|
| `eElem`   | evaluating `H_Y` and `m₂` in `S = Elem + Osc` (`smoothS_split`)     |
| `eBproc`  | finite-interval B-process: cubic-and-higher saddle remainders, IBP  |
| `eEnd`    | the `a = Y` incomplete-Fresnel endpoint after its explicit term     |
| `eTail`   | box-spline dual tail `nk > M`                                       |
| `eBlock`  | Chebyshev block approximation + table/precision rounding            |
| `eQuad`   | quadrature of the `O(L)` defect values in `Corr`                    |
| `eMid`    | `Mid` (lens `a, b > Y`) by the low Farey forest `m ≤ P = N/Y²`      |

Each "≤ 1/N" is how the notes state them ("`< N^{-A}` for any fixed `A`").  The budget
`2·5 + 2 + 1 = 13` sources' worth of `1/N` is `< 1/4` once `N ≥ 64`, so the output rounds
to `a(n)` (`ThreeTenLedger.correct`).

`S = Elem + Osc` is exact (`BernoulliReal.smoothS_split`), so the B-process sources
(`eBproc`, `eEnd`, `eTail`, `eBlock`) concern only `Osc`.  The split of `S`'s error into the
five sources is still an inequality field (`hS`): the B-process transformation theorem.
`hMid` asks that the low forest's cells tile the lens `a, b > Y` exactly (the low/high
transfer of `3-10_low_forest_real_recursion.md` §5).  Everything else here is proved.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory

/-- The `3/10` error ledger for a family of runs indexed by `n` (`N = n + 1`). -/
structure ThreeTenLedger where
  /-- Threshold; at least `64` so that `13/N < 1/4`. -/
  N0 : ℝ
  hN0 : 64 ≤ N0
  /-- Column cutoff `Y ≈ N^{11/30}`, with `Y² ≤ N`. -/
  Y : ℕ → ℕ
  hY : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → (Y n : ℝ) ^ 2 ≤ (n : ℝ) + 1
  /-- Width of the `b`-range, `X ≥ N + L` (so `S` is the full smoothed partial mean). -/
  X : ℕ → ℕ
  /-- Smoothing measure and radius (`L ≈ N^{3/10}`; the box spline is one instance). -/
  ψ : ℕ → Measure ℝ
  L : ℕ → ℝ
  hL : ∀ n : ℕ, 0 ≤ L n
  hψ : ∀ n : ℕ, CompactMeanZero (ψ n) (L n)
  hX : ∀ n : ℕ, (n : ℝ) + 1 + L n ≤ (X n : ℝ)
  /-- Computed approximations. -/
  cS : ℕ → ℝ
  cCorr : ℕ → ℝ
  cMid : ℕ → ℝ
  /-- Error sources. -/
  eElem : ℕ → ℝ
  eBproc : ℕ → ℝ
  eEnd : ℕ → ℝ
  eTail : ℕ → ℝ
  eBlock : ℕ → ℝ
  eQuad : ℕ → ℝ
  eMid : ℕ → ℝ
  /-- **Open (B-process transformation theorem):** the smoothed partial mean is computed
  up to the five analytic sources. -/
  hS : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
    |cS n - smoothS (ψ n) ((n : ℝ) + 1) (Y n) (X n)|
      ≤ eElem n + eBproc n + eEnd n + eTail n + eBlock n
  /-- **Open (quadrature of the defect):** the local correction. -/
  hCorr : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
    |cCorr n - corrSum (ψ n) (L n) ((n : ℝ) + 1) (Y n) (X n)| ≤ eQuad n
  /-- **Open (low/high transfer):** the lens `a, b > Y`, by the `m ≤ P` Farey forest. -/
  hMid : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → |cMid n - midTerm ((n : ℝ) + 1) (Y n)| ≤ eMid n
  /-- **Open (per-source analytic bounds):** each source is `≤ 1/N`. -/
  bElem : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → eElem n ≤ 1 / ((n : ℝ) + 1)
  bBproc : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → eBproc n ≤ 1 / ((n : ℝ) + 1)
  bEnd : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → eEnd n ≤ 1 / ((n : ℝ) + 1)
  bTail : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → eTail n ≤ 1 / ((n : ℝ) + 1)
  bBlock : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → eBlock n ≤ 1 / ((n : ℝ) + 1)
  bQuad : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → eQuad n ≤ 1 / ((n : ℝ) + 1)
  bMid : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → eMid n ≤ 1 / ((n : ℝ) + 1)

namespace ThreeTenLedger

variable (Lg : ThreeTenLedger)

/-- The evaluator's output `Â(n) = 2 (cS - cCorr) - Box + cMid`. -/
noncomputable def Ahat (n : ℕ) : ℝ :=
  2 * (Lg.cS n - Lg.cCorr n) - boxTerm ((n : ℝ) + 1) (Lg.Y n) + Lg.cMid n

/-- `⌊N⌋₊ ≤ X`, from `N + L ≤ X`. -/
theorem floor_le_X (n : ℕ) : ⌊(n : ℝ) + 1⌋₊ ≤ Lg.X n := by
  have h1 : ((⌊(n : ℝ) + 1⌋₊ : ℕ) : ℝ) ≤ (n : ℝ) + 1 :=
    Nat.floor_le (by positivity)
  have h2 := Lg.hX n
  have h3 := Lg.hL n
  have h4 : ((⌊(n : ℝ) + 1⌋₊ : ℕ) : ℝ) ≤ (Lg.X n : ℝ) := by linarith
  exact_mod_cast h4

/-- **Error budget.**  `|Â(n) - R(N)| ≤ 13/N`. -/
theorem err_le (n : ℕ) (hn : Lg.N0 ≤ (n : ℝ) + 1) :
    |Lg.Ahat n - R ((n : ℝ) + 1)| ≤ 13 / ((n : ℝ) + 1) := by
  have hN0 : (0 : ℝ) ≤ (n : ℝ) + 1 := by positivity
  have hdec := R_exact_decomp (Lg.hψ n) (Lg.hL n) ((n : ℝ) + 1) hN0 (Lg.Y n) (Lg.X n)
    (Lg.hY n hn) (Lg.floor_le_X n)
  have hS := Lg.hS n hn
  have hC := Lg.hCorr n hn
  have hM := Lg.hMid n hn
  have b1 := Lg.bElem n hn
  have b2 := Lg.bBproc n hn
  have b3 := Lg.bEnd n hn
  have b4 := Lg.bTail n hn
  have b5 := Lg.bBlock n hn
  have b6 := Lg.bQuad n hn
  have b7 := Lg.bMid n hn
  set S := smoothS (Lg.ψ n) ((n : ℝ) + 1) (Lg.Y n) (Lg.X n) with hSdef
  set Co := corrSum (Lg.ψ n) (Lg.L n) ((n : ℝ) + 1) (Lg.Y n) (Lg.X n) with hCodef
  set Mi := midTerm ((n : ℝ) + 1) (Lg.Y n) with hMidef
  set u := 1 / ((n : ℝ) + 1) with hu
  have e13 : 13 / ((n : ℝ) + 1) = 13 * u := by rw [hu]; ring
  have hdiff : Lg.Ahat n - R ((n : ℝ) + 1)
      = 2 * (Lg.cS n - S) - 2 * (Lg.cCorr n - Co) + (Lg.cMid n - Mi) := by
    unfold Ahat
    rw [hdec]
    ring
  rw [hdiff, e13]
  have a1 := abs_le.mp hS
  have a2 := abs_le.mp hC
  have a3 := abs_le.mp hM
  rw [abs_le]
  constructor <;> linarith [a1.1, a1.2, a2.1, a2.2, a3.1, a3.2]

/-- `13/N < 1/4` for `N ≥ 64`. -/
theorem budget (N : ℝ) (hN : 64 ≤ N) : 13 / N < 1 / 4 := by
  rw [div_lt_div_iff₀ (show (0 : ℝ) < N by linarith) (show (0 : ℝ) < 4 by norm_num)]
  linarith

/-- **The ledger closes:** `|Â(n) - R(n+1)| < 1/4`. -/
theorem herr (n : ℕ) (hn : Lg.N0 ≤ (n : ℝ) + 1) :
    |Lg.Ahat n - R ((n : ℝ) + 1)| < 1 / 4 :=
  lt_of_le_of_lt (Lg.err_le n hn) (budget _ (Lg.hN0.trans hn))

/-- **Correctness.**  For `n + 1 ≥ N0`, `a(n) = round Â(n)`. -/
theorem correct (n : ℕ) (hn : Lg.N0 ≤ (n : ℝ) + 1) :
    (hoyingSum n : ℤ) = round (Lg.Ahat n) :=
  (round_eq_hoyingSum_of_R n (Lg.Ahat n) (Lg.herr n hn)).symm

end ThreeTenLedger

end ThreeTen
end DirichletDivisor
