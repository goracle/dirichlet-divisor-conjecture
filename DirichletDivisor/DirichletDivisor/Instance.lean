import DirichletDivisor.CostModel

set_option linter.style.whitespace false

open Finset

namespace DirichletDivisor

/-! # DRAFT (not compiled): remaining cost fields and the assembled instance

Diagonal, small shells and local window, then `AlgorithmData.ofLedger`: an `AlgorithmData`
whose **cost side is fully proved** and whose only free inputs are the §6 ledger claims
(`LedgerClaims`) and the factoring hypothesis (Lenstra–Pomerance).
-/

/-! ## Diagonal: `√M` evaluations, exponent 5/28 -/

theorem sqrt_Mpar (A N : ℝ) (hN : 0 < N) :
    Real.sqrt (Mpar A N) = N ^ (5 / 28 : ℝ) * (((A + 6) * Real.log N) ^ 2 / 2) := by
  rw [Mpar_eq A N hN, Real.sqrt_mul (Real.rpow_nonneg hN.le _)]
  have h1 : Real.sqrt (N ^ (5 / 14 : ℝ)) = N ^ (5 / 28 : ℝ) := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_mul hN.le]
    norm_num
  have h2 : Real.sqrt (Ppar A N) = ((A + 6) * Real.log N) ^ 2 / 2 := by
    have : Ppar A N = (((A + 6) * Real.log N) ^ 2 / 2) ^ 2 := by
      unfold Ppar
      ring
    rw [this]
    exact Real.sqrt_sq (by positivity)
  rw [h1, h2]

/-- Diagonal terms `a² ≤ M`: `⌊√M⌋` evaluations, each `(log N)^w`. -/
noncomputable def diagCostM (w : ℕ) (A N : ℝ) : ℝ :=
  Real.log N ^ w * Real.sqrt (Mpar A N)

theorem diagCostM_costBound (w : ℕ) (A : ℝ) (_hA : 0 ≤ A) :
    CostBound (5 / 28) (diagCostM w A) := by
  refine ⟨(A + 6) ^ 2 / 2, w + 2, by positivity, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  unfold diagCostM
  rw [sqrt_Mpar A N hN0]
  apply le_of_eq
  ring

/-! ## Small shells: direct evaluation of the `≤ N^{9/28}(1 + ln N)` pairs -/

/-- Direct evaluation of all pairs `(a, b)`, `a ≤ b`, `ab ≤ N^{9/28}` (at most
`N^{9/28}(1 + ln N)` of them), each `(log N)^w`.  The pair-count bound is part of the
*model* here, not yet proved from the definition of the shell. -/
noncomputable def smallCostM (w : ℕ) (N : ℝ) : ℝ :=
  Real.log N ^ w * (N ^ (9 / 28 : ℝ) * (1 + Real.log N))

theorem smallCostM_costBound (w : ℕ) : CostBound (9 / 28) (smallCostM w) := by
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hinv : 0 ≤ 1 / Real.log 2 := one_div_nonneg.2 hl2.le
  refine ⟨1 + 1 / Real.log 2, w + 1, by linarith, fun N hN => ?_⟩
  have hlogN : Real.log 2 ≤ Real.log N := Real.log_le_log (by norm_num) hN
  have hlog0 : 0 ≤ Real.log N := by linarith
  have h1 : 1 ≤ Real.log N / Real.log 2 := (one_le_div hl2).2 hlogN
  have e : (1 + 1 / Real.log 2) * Real.log N = Real.log N + Real.log N / Real.log 2 := by
    ring
  have h3 : 1 + Real.log N ≤ (1 + 1 / Real.log 2) * Real.log N := by
    rw [e]
    linarith
  have hNn : 0 ≤ N ^ (9 / 28 : ℝ) := Real.rpow_nonneg (by linarith) _
  have hLw : 0 ≤ Real.log N ^ w := pow_nonneg hlog0 w
  unfold smallCostM
  calc Real.log N ^ w * (N ^ (9 / 28 : ℝ) * (1 + Real.log N))
      ≤ Real.log N ^ w * (N ^ (9 / 28 : ℝ) * ((1 + 1 / Real.log 2) * Real.log N)) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h3 hNn) hLw
    _ = (1 + 1 / Real.log 2) * N ^ (9 / 28 : ℝ) * Real.log N ^ (w + 1) := by ring

/-! ## Local correction window: `H = N^{9/28}` integers, each factored -/

noncomputable def localCostM (factorCost : ℝ → ℝ) (N : ℝ) : ℝ :=
  N ^ (9 / 28 : ℝ) * factorCost N

/-! ## The assembled instance -/

/-- The analytic (ledger) side of `AlgorithmData`: an output `Ahat` and error components,
with the §6 error budget (eq. 33).  *This* is what the real algorithm must supply. -/
structure LedgerClaims where
  Ahat : ℕ → ℝ
  Ehank : ℕ → ℝ
  Ek2 : ℕ → ℝ
  Enon : ℕ → ℝ
  hsum : ∀ n : ℕ, (2 : ℝ) ^ 65536 ≤ (n : ℝ) + 1 →
    |Ahat n - R ((n : ℝ) + 1)| ≤ Ehank n + Ek2 n + Enon n
  hH : ∀ n : ℕ, (2 : ℝ) ^ 65536 ≤ (n : ℝ) + 1 →
    Ehank n ≤ 4.8e-4 * ((n : ℝ) + 1) ^ (-(1 / 4) : ℝ)
  hK : ∀ n : ℕ, (2 : ℝ) ^ 65536 ≤ (n : ℝ) + 1 →
    Ek2 n ≤ 2 * ((n : ℝ) + 1) ^ (3 / 4 : ℝ) *
      Real.exp (-(2 * Real.pi * Real.sqrt (((n : ℝ) + 1) / 2)))
  hn : ∀ n : ℕ, (2 : ℝ) ^ 65536 ≤ (n : ℝ) + 1 →
    Enon n ≤ (2 : ℝ) ^ 60 * (((n : ℝ) + 1) ^ 4)⁻¹

/-- `AlgorithmData` with all cost fields **proved** from the shell cost model; the ledger and
the factoring bound are inputs. -/
noncomputable def AlgorithmData.ofLedger (w : ℕ) (A : ℝ) (hA : 0 ≤ A) (L : LedgerClaims)
    (factorCost : ℝ → ℝ)
    (hfactor : ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → factorCost N ≤ C * N ^ ε) :
    AlgorithmData where
  Ahat := L.Ahat
  Ehank := L.Ehank
  Ek2 := L.Ek2
  Enon := L.Enon
  hsum := L.hsum
  hH := L.hH
  hK := L.hK
  hn := L.hn
  blockCost := blockCostM w A
  tableCost := tableCostM w A
  rowCost := rowCostM w A
  diagCost := diagCostM w A
  smallCost := smallCostM w
  localCost := localCostM factorCost
  factorCost := factorCost
  hblock := blockCostM_costBound w A hA
  htable := tableCostM_costBound w A hA
  hrow := rowCostM_costBound w A hA
  hdiag := diagCostM_costBound w A hA
  hsmall := smallCostM_costBound w
  hlocal := fun _ _ => le_refl _
  hfactor := hfactor

/-- Top-level statement for the assembled instance: correctness by rounding for
`n + 1 ≥ 2^65536`, and total cost `≤ C_ε N^{9/28+ε}` for every `ε > 0`. -/
theorem instance_correct_and_fast (w : ℕ) (A : ℝ) (hA : 0 ≤ A) (L : LedgerClaims)
    (factorCost : ℝ → ℝ)
    (hfactor : ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → factorCost N ≤ C * N ^ ε) :
    (∀ n : ℕ, (2 : ℝ) ^ 65536 ≤ (n : ℝ) + 1 → (hoyingSum n : ℤ) = round (L.Ahat n)) ∧
    (∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N →
      (AlgorithmData.ofLedger w A hA L factorCost hfactor).totalCost N
        ≤ C * N ^ (9 / 28 + ε)) :=
  algorithm_correct_and_fast (AlgorithmData.ofLedger w A hA L factorCost hfactor)

end DirichletDivisor
