import DirichletDivisor.BlockCost

set_option linter.style.whitespace false

open Finset

namespace DirichletDivisor

/-! # DRAFT (not compiled): the local correction window as an actual loop

`P.loc n` in `AlgProgram` was abstract.  Here it is a loop over the `2⌈H⌉ + 5` integers
`lo, lo+1, …` around `N = n + 1`, where `H = N^{9/28}`.  Per integer `k` the loop

* spends `fc n k` ticks (factoring `k` and building the correction weight `g n k`),
* plus one tick of loop overhead.

`fc` is the *per-integer factoring tick count*; it is a parameter, bounded only through the
hypothesis `hfc` (`fc ≤ factorCost N` on the window).  In the note this factoring step is the
Lenstra–Pomerance algorithm, whose running time is *expected* `N^{o(1)}`, not deterministic and
not polylog; `hfc` is therefore an assumption about the factoring routine, exactly as
`hfactor` already was.

Proved here: the exact value (`locLoop_val`), the exact tick identity (`locLoop_cost`), the real
tick bound (`locLoop_cost_le`), the window-length bound `locLen ≤ 9 H`, and the assembled
statement `runAlg_correct_and_fast_concrete_loc` with `hlocc` discharged.

NOT proved here: that the window `[locLo, locLo + locLen)` covers `|k - N| ≤ H + 2`, or that
`g n k` is the right weight.  The value of `loc` enters the statement only through the ledger
hypothesis `hL : L.Ahat = P.Ahat A`, as before.
-/

/-! ## The loop -/

def locLoop (g : ℕ → ℝ) (fc : ℕ → ℕ) (lo : ℕ) : ℕ → ℝ × ℕ
  | 0 => (0, 0)
  | i + 1 => ((locLoop g fc lo i).1 + g (lo + i), (locLoop g fc lo i).2 + (fc (lo + i) + 1))

theorem locLoop_val (g : ℕ → ℝ) (fc : ℕ → ℕ) (lo len : ℕ) :
    (locLoop g fc lo len).1 = ∑ i ∈ range len, g (lo + i) := by
  induction len with
  | zero => simp [locLoop]
  | succ len ih =>
    rw [Finset.sum_range_succ, ← ih]
    simp [locLoop]

theorem locLoop_cost (g : ℕ → ℝ) (fc : ℕ → ℕ) (lo len : ℕ) :
    (locLoop g fc lo len).2 = ∑ i ∈ range len, (fc (lo + i) + 1) := by
  induction len with
  | zero => simp [locLoop]
  | succ len ih =>
    rw [Finset.sum_range_succ, ← ih]
    simp [locLoop]

theorem locLoop_cost_le (g : ℕ → ℝ) (fc : ℕ → ℕ) (lo : ℕ) (F : ℝ) :
    ∀ len : ℕ, (∀ i, i < len → (fc (lo + i) : ℝ) ≤ F) →
      (((locLoop g fc lo len).2 : ℕ) : ℝ) ≤ (len : ℝ) * (F + 1)
  | 0, _ => by simp [locLoop]
  | len + 1, h => by
    have ih := locLoop_cost_le g fc lo F len (fun i hi => h i (Nat.lt_succ_of_lt hi))
    have hl := h len (Nat.lt_succ_self len)
    have e : (((len + 1 : ℕ) : ℝ)) * (F + 1) = (len : ℝ) * (F + 1) + (F + 1) := by
      push_cast
      ring
    show (((locLoop g fc lo len).2 + (fc (lo + len) + 1) : ℕ) : ℝ) ≤ ((len + 1 : ℕ) : ℝ) * (F + 1)
    rw [e]
    push_cast
    linarith

/-! ## The concrete window -/

/-- `⌈H⌉` with `H = N^{9/28}`, `N = n + 1`. -/
noncomputable def Hn (n : ℕ) : ℕ := ⌈((n : ℝ) + 1) ^ (9 / 28 : ℝ)⌉₊

/-- First integer of the window (natural subtraction; `N - H - 2` for the sizes of interest). -/
noncomputable def locLo (n : ℕ) : ℕ := n + 1 - (Hn n + 2)

/-- Number of integers in the window. -/
noncomputable def locLen (n : ℕ) : ℕ := 2 * Hn n + 5

/-- The `loc` stage: `g n k` is the weight of integer `k`, `fc n k` its factoring ticks. -/
noncomputable def locProg (g : ℕ → ℕ → ℝ) (fc : ℕ → ℕ → ℕ) (n : ℕ) : ℝ × ℕ :=
  locLoop (g n) (fc n) (locLo n) (locLen n)

theorem locLen_le (n : ℕ) (hN : 2 ≤ (n : ℝ) + 1) :
    (locLen n : ℝ) ≤ 9 * ((n : ℝ) + 1) ^ (9 / 28 : ℝ) := by
  have hH1 : (1 : ℝ) ≤ ((n : ℝ) + 1) ^ (9 / 28 : ℝ) :=
    Real.one_le_rpow (by linarith) (by norm_num)
  have hc : (⌈((n : ℝ) + 1) ^ (9 / 28 : ℝ)⌉₊ : ℝ) < ((n : ℝ) + 1) ^ (9 / 28 : ℝ) + 1 :=
    Nat.ceil_lt_add_one (by linarith)
  have e : (locLen n : ℝ) = 2 * (⌈((n : ℝ) + 1) ^ (9 / 28 : ℝ)⌉₊ : ℝ) + 5 := by
    unfold locLen Hn
    push_cast
    ring
  rw [e]
  linarith

/-- Tick bound for the `loc` stage, in the shape of `localCostM` for the inflated factoring cost
`9 (factorCost N + 1)` (the `9` absorbs the window length `≤ 9 H`, the `+1` the loop overhead). -/
theorem locProg_ticks_le (g : ℕ → ℕ → ℝ) (fc : ℕ → ℕ → ℕ) (n : ℕ)
    (hN : 2 ≤ (n : ℝ) + 1) (factorCost : ℝ → ℝ)
    (hF : ∀ i, i < locLen n → (fc n (locLo n + i) : ℝ) ≤ factorCost ((n : ℝ) + 1)) :
    (((locProg g fc n).2 : ℕ) : ℝ)
      ≤ localCostM (fun N => 9 * (factorCost N + 1)) ((n : ℝ) + 1) := by
  have h0 : 0 ≤ factorCost ((n : ℝ) + 1) :=
    le_trans (Nat.cast_nonneg _) (hF 0 (by unfold locLen; omega))
  have hcost := locLoop_cost_le (g n) (fc n) (locLo n) (factorCost ((n : ℝ) + 1)) (locLen n) hF
  have hlen := locLen_le n hN
  have hH : 0 ≤ ((n : ℝ) + 1) ^ (9 / 28 : ℝ) := Real.rpow_nonneg (by linarith) _
  unfold localCostM
  calc (((locProg g fc n).2 : ℕ) : ℝ)
      ≤ (locLen n : ℝ) * (factorCost ((n : ℝ) + 1) + 1) := hcost
    _ ≤ (9 * ((n : ℝ) + 1) ^ (9 / 28 : ℝ)) * (factorCost ((n : ℝ) + 1) + 1) :=
        mul_le_mul_of_nonneg_right hlen (by linarith)
    _ = ((n : ℝ) + 1) ^ (9 / 28 : ℝ) * (9 * (factorCost ((n : ℝ) + 1) + 1)) := by ring

/-! ## Assembled statement with a concrete `loc` -/

theorem runAlg_correct_and_fast_concrete_loc (P : AlgProgram) (w : ℕ) (A : ℝ) (hA : 0 ≤ A)
    (N0 : ℝ) (hN0 : 2 ≤ N0) (L : LedgerClaims) (hL : L.Ahat = P.Ahat A)
    (factorCost : ℝ → ℝ)
    (hfactor : ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → factorCost N ≤ C * N ^ ε)
    (bo : ℕ → ℕ → ℕ → ℕ → ℝ) (cb : ℕ → ℕ) (tc : ℕ → ℕ → ℕ)
    (hP : ∀ n, P.blk n = blockProg A P.f bo P.c cb tc n)
    (hbo : ∀ n j a B, bo n j a B = ∑ i ∈ range (schedK n j), P.f n (a * (B + i)))
    (hcb : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → (cb n : ℝ) + 1 ≤ Real.log ((n : ℝ) + 1) ^ w)
    (hc : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → ((P.c n : ℕ) : ℝ) + 2 ≤ Real.log ((n : ℝ) + 1) ^ w)
    (htc : ∀ n j : ℕ, N0 ≤ (n : ℝ) + 1 → j < schedJ A n → (tc n j : ℝ)
      ≤ Real.log ((n : ℝ) + 1) ^ w
        * ((schedK n j : ℝ) ^ 6
            * min ((schedK n j : ℝ) ^ 4) (1 + AX ((n : ℝ) + 1) (shellX ((n : ℝ) + 1) j))))
    (g : ℕ → ℕ → ℝ) (fc : ℕ → ℕ → ℕ)
    (hloc : ∀ n, P.loc n = locProg g fc n)
    (hfc : ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 → ∀ i, i < locLen n →
      (fc n (locLo n + i) : ℝ) ≤ factorCost ((n : ℝ) + 1)) :
    (∀ n : ℕ, (2 : ℝ) ^ 65536 ≤ (n : ℝ) + 1 → (hoyingSum n : ℤ) = round (P.Ahat A n)) ∧
    BlkValSpec P A N0 ∧
    (∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 ≤ C ∧ ∀ n : ℕ, N0 ≤ (n : ℝ) + 1 →
      ((P.ticks A n : ℕ) : ℝ) ≤ C * ((n : ℝ) + 1) ^ (9 / 28 + ε)) := by
  have hfactor' : ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N →
      9 * (factorCost N + 1) ≤ C * N ^ ε := by
    intro ε hε
    obtain ⟨C0, hC0, e0⟩ := hfactor ε hε
    refine ⟨9 * (C0 + 1), by positivity, fun N hN => ?_⟩
    have h1 : (1 : ℝ) ≤ N ^ ε := Real.one_le_rpow (by linarith) hε.le
    have h2 := e0 N hN
    have h3 : (C0 + 1) * N ^ ε = C0 * N ^ ε + N ^ ε := by ring
    nlinarith [h1, h2, h3]
  exact runAlg_correct_and_fast_concrete P w A hA N0 hN0 L hL
    (fun N => 9 * (factorCost N + 1)) hfactor' bo cb tc hP hbo hcb hc htc
    (fun n hn => by
      rw [hloc n]
      exact locProg_ticks_le g fc n (hN0.trans hn) factorCost (hfc n hn))

end DirichletDivisor
