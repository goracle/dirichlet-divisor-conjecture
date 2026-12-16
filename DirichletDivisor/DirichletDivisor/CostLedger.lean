module

public import DirichletDivisor.Final

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor

/-! # Abstract operation count and the top-level statement

The algorithm is modelled abstractly by `AlgorithmData`: for each `n`, a real output `Ahat n`,
the three ledger components of §6, and the cost components of the note's "Status of the
exponent" paragraph (full row-blocks, moment tables, terminal rows, diagonal, small shells,
local correction window with per-integer factoring cost).  No machine model is formalized: each
component is a function `ℝ → ℝ` of `N = n + 1` with the bound the note claims.

`algorithm_correct_and_fast` then proves, from those component bounds alone,
* correctness: for `N ≥ 2^65536`, `a(n) = round (Ahat n)` (via `hoyingSum_eq_round_of_ledger`);
* speed: for every `ε > 0` the total cost is at most `C · N^{9/28 + ε}`.

The `ε` is genuinely needed: the local-window factoring cost is only known to be `N^{o(1)}`
(Lenstra–Pomerance), not polylogarithmic, exactly as the note says.
-/

/-! ## Polylog bounds absorbed into `N^ε` -/

/-- `f(N) ≤ C N^a (log N)^k` for all `N ≥ 2`. -/
def CostBound (a : ℝ) (f : ℝ → ℝ) : Prop :=
  ∃ (C : ℝ) (k : ℕ), 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → f N ≤ C * N ^ a * (Real.log N) ^ k

theorem log_pow_le (k : ℕ) (ε N : ℝ) (hε : 0 < ε) (hN : 1 ≤ N) (hk : 0 < k) :
    (Real.log N) ^ k ≤ (1 / (ε / (k : ℝ)) ^ k) * N ^ ε := by
  have hN0 : 0 ≤ N := by linarith
  have hk' : (k : ℝ) ≠ 0 := by exact_mod_cast hk.ne'
  have hδ : 0 < ε / (k : ℝ) := div_pos hε (by exact_mod_cast hk)
  have h := Real.log_le_rpow_div hN0 hδ
  have hL : 0 ≤ Real.log N := Real.log_nonneg hN
  have h2 := pow_le_pow_left₀ hL h k
  have e1 : (N ^ (ε / (k : ℝ))) ^ k = N ^ ε := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hN0]
    congr 1
    field_simp
  have e : (N ^ (ε / (k : ℝ)) / (ε / (k : ℝ))) ^ k = (1 / (ε / (k : ℝ)) ^ k) * N ^ ε := by
    rw [div_pow, e1]
    ring
  rw [e] at h2
  exact h2

theorem log_pow_le_all (k : ℕ) (ε : ℝ) (hε : 0 < ε) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ N : ℝ, 1 ≤ N → (Real.log N) ^ k ≤ K * N ^ ε := by
  rcases Nat.eq_zero_or_pos k with hk | hk
  · subst hk
    exact ⟨1, by norm_num, fun N hN => by
      simpa using Real.one_le_rpow hN hε.le⟩
  · refine ⟨1 / (ε / (k : ℝ)) ^ k, ?_, fun N hN => log_pow_le k ε N hε hN hk⟩
    have : 0 < ε / (k : ℝ) := div_pos hε (by exact_mod_cast hk)
    positivity

/-- A `CostBound a` is at most `C N^{b+ε}` for any `b ≥ a`, `ε > 0`. -/
theorem CostBound.eps {a b : ℝ} {f : ℝ → ℝ} (hf : CostBound a f) (hab : a ≤ b)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → f N ≤ C * N ^ (b + ε) := by
  obtain ⟨C, k, hC, h⟩ := hf
  obtain ⟨K, hK, hlog⟩ := log_pow_le_all k ε hε
  refine ⟨C * K, mul_nonneg hC hK, fun N hN => ?_⟩
  have hN1 : 1 ≤ N := by linarith
  have hNpos : 0 < N := by linarith
  have h1 := h N hN
  have h2 : C * N ^ a * (Real.log N) ^ k ≤ C * N ^ a * (K * N ^ ε) :=
    mul_le_mul_of_nonneg_left (hlog N hN1) (by positivity)
  have h3 : C * N ^ a * (K * N ^ ε) = (C * K) * N ^ (a + ε) := by
    rw [Real.rpow_add hNpos]
    ring
  have h4 : N ^ (a + ε) ≤ N ^ (b + ε) :=
    Real.rpow_le_rpow_of_exponent_le hN1 (by linarith)
  have h5 : (C * K) * N ^ (a + ε) ≤ (C * K) * N ^ (b + ε) :=
    mul_le_mul_of_nonneg_left h4 (mul_nonneg hC hK)
  linarith

/-! ## The algorithm as data -/

/-- Abstract description of the algorithm: output, ledger components, and cost components.
Each field is a claim of the note; nothing here is a machine model. -/
structure AlgorithmData where
  /-- Output `Â(n)`. -/
  Ahat : ℕ → ℝ
  /-- Ledger components of §6 (eq. 33). -/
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
  /-- Cost components, as functions of `N = n + 1`. -/
  blockCost : ℝ → ℝ
  tableCost : ℝ → ℝ
  rowCost : ℝ → ℝ
  diagCost : ℝ → ℝ
  smallCost : ℝ → ℝ
  localCost : ℝ → ℝ
  factorCost : ℝ → ℝ
  /-- `N^{9/28+o(1)}` full row-blocks times polylog work each. -/
  hblock : CostBound (9 / 28) blockCost
  /-- moment tables. -/
  htable : CostBound (9 / 28) tableCost
  /-- terminal incomplete rows (exponent `6/28`). -/
  hrow : CostBound (6 / 28) rowCost
  /-- diagonal (`√M = N^{5/28}`). -/
  hdiag : CostBound (5 / 28) diagCost
  /-- direct small shells `X ≤ N^{9/28}` (cost `Õ(N^{9/28})`, per the note). -/
  hsmall : CostBound (9 / 28) smallCost
  /-- the `H = N^{9/28}` correction-window integers each cost `factorCost`. -/
  hlocal : ∀ N : ℝ, 2 ≤ N → localCost N ≤ N ^ (9 / 28 : ℝ) * factorCost N
  /-- factoring is `N^{o(1)}` (Lenstra–Pomerance, expected time). -/
  hfactor : ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → factorCost N ≤ C * N ^ ε

/-- Total cost. -/
def AlgorithmData.totalCost (alg : AlgorithmData) (N : ℝ) : ℝ :=
  alg.blockCost N + alg.tableCost N + alg.rowCost N + alg.diagCost N + alg.smallCost N
    + alg.localCost N

/-- **Correctness.** For `N = n + 1 ≥ 2^65536`, the nearest integer to `Â(n)` is `a(n)`. -/
theorem AlgorithmData.correct (alg : AlgorithmData) (n : ℕ)
    (hN : (2 : ℝ) ^ 65536 ≤ (n : ℝ) + 1) :
    (hoyingSum n : ℤ) = round (alg.Ahat n) :=
  hoyingSum_eq_round_of_ledger n (alg.Ahat n) (alg.Ehank n) (alg.Ek2 n) (alg.Enon n) hN
    (alg.hsum n hN) (alg.hH n hN) (alg.hK n hN) (alg.hn n hN)

/-- **Speed.** For every `ε > 0` the total cost is `≤ C N^{9/28 + ε}`. -/
theorem AlgorithmData.cost_le (alg : AlgorithmData) (ε : ℝ) (hε : 0 < ε) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → alg.totalCost N ≤ C * N ^ (9 / 28 + ε) := by
  obtain ⟨C1, h1, e1⟩ := alg.hblock.eps (b := 9 / 28) (le_refl _) ε hε
  obtain ⟨C2, h2, e2⟩ := alg.htable.eps (b := 9 / 28) (le_refl _) ε hε
  obtain ⟨C3, h3, e3⟩ := alg.hrow.eps (b := 9 / 28) (by norm_num) ε hε
  obtain ⟨C4, h4, e4⟩ := alg.hdiag.eps (b := 9 / 28) (by norm_num) ε hε
  obtain ⟨C5, h5, e5⟩ := alg.hsmall.eps (b := 9 / 28) (le_refl _) ε hε
  obtain ⟨C6, h6, e6⟩ := alg.hfactor ε hε
  refine ⟨C1 + C2 + C3 + C4 + C5 + C6, by positivity, fun N hN => ?_⟩
  have hNpos : 0 < N := by linarith
  have hloc : alg.localCost N ≤ C6 * N ^ (9 / 28 + ε) := by
    calc alg.localCost N ≤ N ^ (9 / 28 : ℝ) * alg.factorCost N := alg.hlocal N hN
      _ ≤ N ^ (9 / 28 : ℝ) * (C6 * N ^ ε) :=
          mul_le_mul_of_nonneg_left (e6 N hN) (by positivity)
      _ = C6 * N ^ (9 / 28 + ε) := by
          rw [Real.rpow_add hNpos]
          ring
  have := e1 N hN
  have := e2 N hN
  have := e3 N hN
  have := e4 N hN
  have := e5 N hN
  unfold AlgorithmData.totalCost
  nlinarith

/-- **Top-level statement.**  Any `AlgorithmData` computes `a(n)` exactly for `n + 1 ≥ 2^65536`
by rounding, and does so in at most `C_ε N^{9/28+ε}` abstract operations for every `ε > 0`. -/
theorem algorithm_correct_and_fast (alg : AlgorithmData) :
    (∀ n : ℕ, (2 : ℝ) ^ 65536 ≤ (n : ℝ) + 1 → (hoyingSum n : ℤ) = round (alg.Ahat n)) ∧
    (∀ ε : ℝ, 0 < ε →
      ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → alg.totalCost N ≤ C * N ^ (9 / 28 + ε)) :=
  ⟨fun n hN => alg.correct n hN, fun ε hε => alg.cost_le ε hε⟩

end DirichletDivisor
