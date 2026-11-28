import DirichletDivisor.ProgramModel

set_option linter.style.whitespace false

open Finset

namespace DirichletDivisor

/-! # DRAFT (not compiled): one program, one `Ahat`, one tick count

`AlgProgram.Ahat` and `AlgProgram.ticks` are projections of the SAME run, so the
correctness and cost statements below are about the same object (this was not the case in
`AlgorithmData.ofLedger`, where `Ahat` and the cost formulas were unrelated).

Concrete, proved stages: `diagStage`, `smallStage` (ProgramModel).
Still abstract (to be replaced by programs): `blk` (blocks + tables + terminal rows, all shells
`X > N^{9/28}`) and `loc` (the `H`-window correction).  Their *specs* are hypotheses:
* `blk` value = the exact pair sum over `X0 < ab ≤ M` (idealised; a real approximate block
  evaluation would replace this by an error bound that feeds the ledger),
* `blk` ticks ≤ block + table + row cost formulas,
* `loc` ticks ≤ `localCostM factorCost`.
-/

/-- Stage outputs `(value, ticks)` as functions of `n`; `f n` is the dual-term oracle
(cost `c n` ticks per call). -/
structure AlgProgram where
  f : ℕ → ℕ → ℝ
  c : ℕ → ℕ
  blk : ℕ → ℝ × ℕ
  loc : ℕ → ℝ × ℕ

/-- Small-shell cutoff `X0 = ⌊N^{9/28}⌋`, `N = n + 1`. -/
noncomputable def X0n (n : ℕ) : ℕ := ⌊((n : ℝ) + 1) ^ (9 / 28 : ℝ)⌋₊

/-- Dual cutoff `M = ⌊Mpar A N⌋`, `N = n + 1`. -/
noncomputable def Mn (A : ℝ) (n : ℕ) : ℕ := ⌊Mpar A ((n : ℝ) + 1)⌋₊

/-- The output: `2 (small + blocks) - diag + local`. -/
noncomputable def AlgProgram.Ahat (P : AlgProgram) (A : ℝ) (n : ℕ) : ℝ :=
  2 * ((smallStage (P.f n) (P.c n) (X0n n)).1 + (P.blk n).1)
    - (diagStage (P.f n) (P.c n) (Mn A n)).1 + (P.loc n).1

/-- Total ticks of the same run. -/
noncomputable def AlgProgram.ticks (P : AlgProgram) (A : ℝ) (n : ℕ) : ℕ :=
  (smallStage (P.f n) (P.c n) (X0n n)).2 + (diagStage (P.f n) (P.c n) (Mn A n)).2
    + (P.blk n).2 + (P.loc n).2

/-! ## Value: the run computes `∑_{m ≤ M} d(m) f(m) + loc` -/

theorem ite_split (a : Prop) [Decidable a] (q X0 M : ℕ) (hXM : X0 ≤ M) (x : ℝ) :
    (if a ∧ q ≤ M then x else 0)
      = (if a ∧ q ≤ X0 then x else 0) + (if a ∧ X0 < q ∧ q ≤ M then x else 0) := by
  by_cases ha : a <;> by_cases h2 : q ≤ X0 <;> by_cases h3 : q ≤ M <;> simp [ha, h2, h3] <;> omega

theorem pair_split (M X0 : ℕ) (hXM : X0 ≤ M) (f : ℕ → ℝ) :
    ∑ p ∈ ((Icc 1 M) ×ˢ (Icc 1 M)).filter (fun p => p.1 ≤ p.2 ∧ p.1 * p.2 ≤ M),
        f (p.1 * p.2)
      = ∑ p ∈ ((Icc 1 M) ×ˢ (Icc 1 M)).filter (fun p => p.1 ≤ p.2 ∧ p.1 * p.2 ≤ X0),
          f (p.1 * p.2)
        + ∑ p ∈ ((Icc 1 M) ×ˢ (Icc 1 M)).filter
            (fun p => p.1 ≤ p.2 ∧ X0 < p.1 * p.2 ∧ p.1 * p.2 ≤ M), f (p.1 * p.2) := by
  simp only [Finset.sum_filter, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun p _ => ite_split _ _ _ _ hXM _

theorem small_pairs_eq (X0 M : ℕ) (hXM : X0 ≤ M) (f : ℕ → ℝ) :
    ∑ p ∈ ((Icc 1 X0) ×ˢ (Icc 1 X0)).filter (fun p => p.1 ≤ p.2 ∧ p.1 * p.2 ≤ X0),
        f (p.1 * p.2)
      = ∑ p ∈ ((Icc 1 M) ×ˢ (Icc 1 M)).filter (fun p => p.1 ≤ p.2 ∧ p.1 * p.2 ≤ X0),
          f (p.1 * p.2) := by
  have hset : ((Icc 1 X0) ×ˢ (Icc 1 X0)).filter (fun p => p.1 ≤ p.2 ∧ p.1 * p.2 ≤ X0)
      = ((Icc 1 M) ×ˢ (Icc 1 M)).filter (fun p => p.1 ≤ p.2 ∧ p.1 * p.2 ≤ X0) := by
    ext ⟨a, b⟩
    simp only [Finset.mem_filter, Finset.mem_product, Finset.mem_Icc]
    constructor
    · rintro ⟨⟨⟨ha, haX⟩, hb, hbX⟩, hab, hq⟩
      exact ⟨⟨⟨ha, haX.trans hXM⟩, hb, hbX.trans hXM⟩, hab, hq⟩
    · rintro ⟨⟨⟨ha, _⟩, hb, _⟩, hab, hq⟩
      have h1 : a ≤ a * b := by nlinarith
      have h2 : b ≤ a * b := by nlinarith
      exact ⟨⟨⟨ha, by omega⟩, hb, by omega⟩, hab, hq⟩
  rw [hset]

theorem X0n_le_Mn (A : ℝ) (hA : 0 ≤ A) (n : ℕ) (hN : 2 ≤ (n : ℝ) + 1) :
    X0n n ≤ Mn A n := by
  have hN0 : 0 < (n : ℝ) + 1 := by linarith
  unfold X0n Mn
  apply Nat.floor_le_floor
  rw [Mpar_eq A _ hN0]
  calc ((n : ℝ) + 1) ^ (9 / 28 : ℝ)
      ≤ ((n : ℝ) + 1) ^ (5 / 14 : ℝ) :=
        Real.rpow_le_rpow_of_exponent_le (by linarith) (by norm_num)
    _ ≤ ((n : ℝ) + 1) ^ (5 / 14 : ℝ) * Ppar A ((n : ℝ) + 1) :=
        le_mul_of_one_le_right (Real.rpow_nonneg hN0.le _) (Ppar_ge_one A _ hA hN)

/-- Spec of `blk` for `N ≥ N0`: the exact pair sum over `X0 < ab ≤ M`, `a ≤ b`. -/
def BlkValSpec (P : AlgProgram) (A : ℝ) (N0 : ℝ) : Prop :=
  ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → (P.blk n).1
    = ∑ p ∈ ((Icc 1 (Mn A n)) ×ˢ (Icc 1 (Mn A n))).filter
        (fun p => p.1 ≤ p.2 ∧ X0n n < p.1 * p.2 ∧ p.1 * p.2 ≤ Mn A n),
        P.f n (p.1 * p.2)

theorem AlgProgram.Ahat_eq (P : AlgProgram) (A : ℝ) (hA : 0 ≤ A) (N0 : ℝ) (hN0 : 2 ≤ N0)
    (hblk : BlkValSpec P A N0) (n : ℕ) (hn : N0 ≤ (n : ℝ) + 1) :
    P.Ahat A n = ∑ m ∈ Icc 1 (Mn A n), (d m : ℝ) * P.f n m + (P.loc n).1 := by
  have hXM : X0n n ≤ Mn A n := X0n_le_Mn A hA n (hN0.trans hn)
  have h1 := divisor_factorization (Mn A n) (P.f n)
  have hs := smallStage_val (P.f n) (P.c n) (X0n n)
  have hd := diagStage_val (P.f n) (P.c n) (Mn A n)
  have hsplit := pair_split (Mn A n) (X0n n) hXM (P.f n)
  have hse := small_pairs_eq (X0n n) (Mn A n) hXM (P.f n)
  unfold AlgProgram.Ahat
  rw [hs, hd, hblk n hn]
  linarith [h1, hsplit, hse]

/-! ## Cost: ticks of the run are bounded by the formulas -/

theorem AlgProgram.ticks_le (P : AlgProgram) (w : ℕ) (A : ℝ) (hA : 0 ≤ A) (N0 : ℝ)
    (hN0 : 2 ≤ N0) (factorCost : ℝ → ℝ)
    (hc : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → ((P.c n : ℕ) : ℝ) + 2 ≤ Real.log ((n : ℝ) + 1) ^ w)
    (hblkc : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → (((P.blk n).2 : ℕ) : ℝ)
      ≤ blockCostM w A ((n : ℝ) + 1) + tableCostM w A ((n : ℝ) + 1)
        + rowCostM w A ((n : ℝ) + 1))
    (hlocc : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → (((P.loc n).2 : ℕ) : ℝ)
      ≤ localCostM factorCost ((n : ℝ) + 1))
    (n : ℕ) (hn : N0 ≤ (n : ℝ) + 1) :
    ((P.ticks A n : ℕ) : ℝ)
      ≤ blockCostM w A ((n : ℝ) + 1) + tableCostM w A ((n : ℝ) + 1)
        + rowCostM w A ((n : ℝ) + 1) + diagCostM w A ((n : ℝ) + 1)
        + smallCostM w ((n : ℝ) + 1) + localCostM factorCost ((n : ℝ) + 1) := by
  have hN2 : 2 ≤ (n : ℝ) + 1 := hN0.trans hn
  have hc2 := hc n hn
  have hs := smallStage_le_smallCostM w ((n : ℝ) + 1) hN2 (P.f n) (P.c n) hc2
  have hd := diagStage_le_diagCostM w A ((n : ℝ) + 1) hA hN2 (P.f n) (P.c n) (by linarith)
  have hb := hblkc n hn
  have hl := hlocc n hn
  simp only [AlgProgram.ticks, Nat.cast_add]
  unfold X0n Mn
  linarith

/-! ## Top-level statement about the single run -/

/-- Correctness (rounding, `N ≥ 2^65536`) and cost (`≤ C N^{9/28+ε}` ticks for `N ≥ N0`) of
the SAME run.  Open inputs: the ledger claims `L` (with `L.Ahat = P.Ahat A`), the `blk`/`loc`
cost specs, the oracle-cost bound `hc` (bit-complexity assumption) and factoring. -/
theorem runAlg_correct_and_fast (P : AlgProgram) (w : ℕ) (A : ℝ) (hA : 0 ≤ A) (N0 : ℝ)
    (hN0 : 2 ≤ N0) (L : LedgerClaims) (hL : L.Ahat = P.Ahat A) (factorCost : ℝ → ℝ)
    (hfactor : ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → factorCost N ≤ C * N ^ ε)
    (hc : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → ((P.c n : ℕ) : ℝ) + 2 ≤ Real.log ((n : ℝ) + 1) ^ w)
    (hblkc : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → (((P.blk n).2 : ℕ) : ℝ)
      ≤ blockCostM w A ((n : ℝ) + 1) + tableCostM w A ((n : ℝ) + 1)
        + rowCostM w A ((n : ℝ) + 1))
    (hlocc : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → (((P.loc n).2 : ℕ) : ℝ)
      ≤ localCostM factorCost ((n : ℝ) + 1)) :
    (∀ n : ℕ, (2 : ℝ) ^ 65536 ≤ (n : ℝ) + 1 → (hoyingSum n : ℤ) = round (P.Ahat A n)) ∧
    (∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 ≤ C ∧ ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
      ((P.ticks A n : ℕ) : ℝ) ≤ C * ((n : ℝ) + 1) ^ (9 / 28 + ε)) := by
  obtain ⟨hcorr, hcost⟩ := instance_correct_and_fast w A hA L factorCost hfactor
  refine ⟨fun n hN => ?_, fun ε hε => ?_⟩
  · rw [← hL]
    exact hcorr n hN
  · obtain ⟨C, hC, hC'⟩ := hcost ε hε
    refine ⟨C, hC, fun n hn => ?_⟩
    have hN2 : 2 ≤ (n : ℝ) + 1 := hN0.trans hn
    calc ((P.ticks A n : ℕ) : ℝ)
        ≤ blockCostM w A ((n : ℝ) + 1) + tableCostM w A ((n : ℝ) + 1)
          + rowCostM w A ((n : ℝ) + 1) + diagCostM w A ((n : ℝ) + 1)
          + smallCostM w ((n : ℝ) + 1) + localCostM factorCost ((n : ℝ) + 1) :=
          P.ticks_le w A hA N0 hN0 factorCost hc hblkc hlocc n hn
      _ = (AlgorithmData.ofLedger w A hA L factorCost hfactor).totalCost ((n : ℝ) + 1) := rfl
      _ ≤ C * ((n : ℝ) + 1) ^ (9 / 28 + ε) := hC' _ hN2

end DirichletDivisor
