import DirichletDivisor.CostLedger

set_option linter.style.whitespace false

/-!
# Cost arithmetic at the `3/10` balance

Parameters (`notes/old_notes/3-10_conditional_case.md` (1.1)):
`L = N^{3/10}`, `Q = N^{4/15}`, `M ≤ N^{2/5} · P(N)` with `P` polylogarithmic.

* `shellCost N Q X` is the per-shell high-side cost of §4, eqs. (4.8)–(4.10):
  table `X^{3/4}`, cubic-coordinate term `√N Q^{-3/2} X^{1/2}`, full blocks `X^{3/4}`,
  terminal blocks `X^{3/4} Q^{-1/2}`.
* `shellCost_le` : every shell below the top costs `≤ 4 N^{3/10} P`.
* `shellSum_le`  : a family of `n` shells costs `≤ n · 4 N^{3/10} P`.
* `low_exponent` : `√(N^{1/3}) √(N^{4/15}) = N^{3/10}` (the spine charge, eq. 5.3).
* `Polylog` and the bridge `costBound_of_polylog` into the repo's `CostBound`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Polylogarithmic factors -/

/-- `f(N) ≤ C (log N)^k` for all `N ≥ 2`. -/
def Polylog (f : ℝ → ℝ) : Prop :=
  ∃ (C : ℝ) (k : ℕ), 0 ≤ C ∧ ∀ N : ℝ, 2 ≤ N → f N ≤ C * Real.log N ^ k

theorem log_nonneg_of_two_le {N : ℝ} (hN : 2 ≤ N) : 0 ≤ Real.log N :=
  Real.log_nonneg (by linarith)

theorem Polylog.const (c : ℝ) (hc : 0 ≤ c) : Polylog (fun _ => c) :=
  ⟨c, 0, hc, fun N _ => by simp⟩

theorem Polylog.log : Polylog (fun N => Real.log N) :=
  ⟨1, 1, by norm_num, fun N _ => by simp⟩

theorem Polylog.mono {f g : ℝ → ℝ} (hf : Polylog f) (hgf : ∀ N : ℝ, 2 ≤ N → g N ≤ f N) :
    Polylog g := by
  obtain ⟨C, k, hC, h⟩ := hf
  exact ⟨C, k, hC, fun N hN => (hgf N hN).trans (h N hN)⟩

theorem Polylog.mul {f g : ℝ → ℝ} (hf : Polylog f) (hg : Polylog g)
    (hg0 : ∀ N : ℝ, 2 ≤ N → 0 ≤ g N) :
    Polylog (fun N => f N * g N) := by
  obtain ⟨C1, k1, hC1, h1⟩ := hf
  obtain ⟨C2, k2, hC2, h2⟩ := hg
  refine ⟨C1 * C2, k1 + k2, mul_nonneg hC1 hC2, fun N hN => ?_⟩
  have hL := log_nonneg_of_two_le hN
  have hA : 0 ≤ C1 * Real.log N ^ k1 := mul_nonneg hC1 (pow_nonneg hL k1)
  calc f N * g N ≤ (C1 * Real.log N ^ k1) * g N :=
        mul_le_mul_of_nonneg_right (h1 N hN) (hg0 N hN)
    _ ≤ (C1 * Real.log N ^ k1) * (C2 * Real.log N ^ k2) :=
        mul_le_mul_of_nonneg_left (h2 N hN) hA
    _ = C1 * C2 * Real.log N ^ (k1 + k2) := by rw [pow_add]; ring

/-- `1 + (log N)/2` is polylogarithmic (it is `≤ (1/log 2 + 1/2) log N` for `N ≥ 2`). -/
theorem Polylog.one_add_log_half : Polylog (fun N => 1 + Real.log N / 2) := by
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  refine ⟨1 / Real.log 2 + 1 / 2, 1, by positivity, fun N hN => ?_⟩
  have hle : Real.log 2 ≤ Real.log N := Real.log_le_log (by norm_num) hN
  have h1 : 1 ≤ Real.log N / Real.log 2 := by
    rw [le_div_iff₀ hl2]
    linarith
  have e : (1 / Real.log 2 + 1 / 2) * Real.log N ^ 1
      = Real.log N / Real.log 2 + Real.log N / 2 := by
    rw [pow_one]
    ring
  rw [e]
  linarith

/-- A polylog times `N^a` is a `CostBound a`. -/
theorem costBound_of_polylog (a : ℝ) {f : ℝ → ℝ} (hf : Polylog f) :
    CostBound a (fun N => N ^ a * f N) := by
  obtain ⟨C, k, hC, h⟩ := hf
  refine ⟨C, k, hC, fun N hN => ?_⟩
  have hNa : 0 ≤ N ^ a := Real.rpow_nonneg (by linarith) a
  calc N ^ a * f N ≤ N ^ a * (C * Real.log N ^ k) := mul_le_mul_of_nonneg_left (h N hN) hNa
    _ = C * N ^ a * Real.log N ^ k := by ring

/-- `CostBound` is inherited by pointwise smaller functions. -/
theorem costBound_of_le {a : ℝ} {f g : ℝ → ℝ} (hf : CostBound a f)
    (hgf : ∀ N : ℝ, 2 ≤ N → g N ≤ f N) : CostBound a g := by
  obtain ⟨C, k, hC, h⟩ := hf
  exact ⟨C, k, hC, fun N hN => (hgf N hN).trans (h N hN)⟩

/-! ## Exponent identities -/

/-- `(N^{2/5} P)^{3/4} ≤ N^{3/10} P` for `P ≥ 1`. -/
theorem top_pow34_le (N P : ℝ) (hN : 0 < N) (hP : 1 ≤ P) :
    (N ^ (2 / 5 : ℝ) * P) ^ (3 / 4 : ℝ) ≤ N ^ (3 / 10 : ℝ) * P := by
  have hN2 : 0 ≤ N ^ (2 / 5 : ℝ) := Real.rpow_nonneg hN.le _
  rw [Real.mul_rpow hN2 (show (0 : ℝ) ≤ P by linarith), ← Real.rpow_mul hN.le]
  have e : (2 / 5 : ℝ) * (3 / 4) = 3 / 10 := by norm_num
  rw [e]
  apply mul_le_mul_of_nonneg_left _ (Real.rpow_nonneg hN.le _)
  calc P ^ (3 / 4 : ℝ) ≤ P ^ (1 : ℝ) := Real.rpow_le_rpow_of_exponent_le hP (by norm_num)
    _ = P := Real.rpow_one P

/-- `(N^{2/5} P)^{1/2} ≤ N^{1/5} P` for `P ≥ 1`. -/
theorem top_pow12_le (N P : ℝ) (hN : 0 < N) (hP : 1 ≤ P) :
    (N ^ (2 / 5 : ℝ) * P) ^ (1 / 2 : ℝ) ≤ N ^ (1 / 5 : ℝ) * P := by
  have hN2 : 0 ≤ N ^ (2 / 5 : ℝ) := Real.rpow_nonneg hN.le _
  rw [Real.mul_rpow hN2 (show (0 : ℝ) ≤ P by linarith), ← Real.rpow_mul hN.le]
  have e : (2 / 5 : ℝ) * (1 / 2) = 1 / 5 := by norm_num
  rw [e]
  apply mul_le_mul_of_nonneg_left _ (Real.rpow_nonneg hN.le _)
  calc P ^ (1 / 2 : ℝ) ≤ P ^ (1 : ℝ) := Real.rpow_le_rpow_of_exponent_le hP (by norm_num)
    _ = P := Real.rpow_one P

/-- (4.11): `√N · Q^{-3/2} · N^{1/5} = N^{3/10}` at `Q = N^{4/15}`. -/
theorem cubic_exponent (N : ℝ) (hN : 0 < N) :
    N ^ (1 / 2 : ℝ) * (N ^ (4 / 15 : ℝ)) ^ (-(3 / 2) : ℝ) * N ^ (1 / 5 : ℝ)
      = N ^ (3 / 10 : ℝ) := by
  rw [← Real.rpow_mul hN.le, ← Real.rpow_add hN, ← Real.rpow_add hN]
  congr 1
  norm_num

/-- (5.3): `√(N^{1/3}) · √(N^{4/15}) = N^{3/10}`. -/
theorem low_exponent (N : ℝ) (hN : 0 < N) :
    Real.sqrt (N ^ (1 / 3 : ℝ)) * Real.sqrt (N ^ (4 / 15 : ℝ)) = N ^ (3 / 10 : ℝ) := by
  rw [Real.sqrt_eq_rpow, Real.sqrt_eq_rpow, ← Real.rpow_mul hN.le, ← Real.rpow_mul hN.le,
    ← Real.rpow_add hN]
  congr 1
  norm_num

/-- `N^{1/15} ≤ N^{3/10}` for `N ≥ 1` (active endpoint rows are negligible). -/
theorem endpoint_le (N : ℝ) (hN : 1 ≤ N) : N ^ (1 / 15 : ℝ) ≤ N ^ (3 / 10 : ℝ) :=
  Real.rpow_le_rpow_of_exponent_le hN (by norm_num)

/-! ## The high side -/

/-- Per-shell cost (4.8)–(4.10): `2X^{3/4} + √N Q^{-3/2} X^{1/2} + X^{3/4} Q^{-1/2}`. -/
noncomputable def shellCost (N Q X : ℝ) : ℝ :=
  2 * X ^ (3 / 4 : ℝ) + N ^ (1 / 2 : ℝ) * Q ^ (-(3 / 2) : ℝ) * X ^ (1 / 2 : ℝ)
    + X ^ (3 / 4 : ℝ) * Q ^ (-(1 / 2) : ℝ)

theorem shellCost_nonneg (N Q X : ℝ) (hN : 0 ≤ N) (hQ : 0 ≤ Q) (hX : 0 ≤ X) :
    0 ≤ shellCost N Q X := by
  unfold shellCost
  have h1 := Real.rpow_nonneg hX (3 / 4 : ℝ)
  have h2 := Real.rpow_nonneg hX (1 / 2 : ℝ)
  have h3 := Real.rpow_nonneg hN (1 / 2 : ℝ)
  have h4 := Real.rpow_nonneg hQ (-(3 / 2) : ℝ)
  have h5 := Real.rpow_nonneg hQ (-(1 / 2) : ℝ)
  positivity

/-- **Every shell at or below the top costs `≤ 4 N^{3/10} P`** at `Q = N^{4/15}`. -/
theorem shellCost_le (N P X : ℝ) (hN : 1 ≤ N) (hP : 1 ≤ P) (hX : 0 ≤ X)
    (hXM : X ≤ N ^ (2 / 5 : ℝ) * P) :
    shellCost N (N ^ (4 / 15 : ℝ)) X ≤ 4 * (N ^ (3 / 10 : ℝ) * P) := by
  have hN0 : 0 < N := by linarith
  have h34 : X ^ (3 / 4 : ℝ) ≤ N ^ (3 / 10 : ℝ) * P :=
    (Real.rpow_le_rpow hX hXM (by norm_num)).trans (top_pow34_le N P hN0 hP)
  have h12 : X ^ (1 / 2 : ℝ) ≤ N ^ (1 / 5 : ℝ) * P :=
    (Real.rpow_le_rpow hX hXM (by norm_num)).trans (top_pow12_le N P hN0 hP)
  have hQ1 : 1 ≤ N ^ (4 / 15 : ℝ) := Real.one_le_rpow hN (by norm_num)
  have hQm : (N ^ (4 / 15 : ℝ)) ^ (-(1 / 2) : ℝ) ≤ 1 :=
    Real.rpow_le_one_of_one_le_of_nonpos hQ1 (by norm_num)
  have hc0 : 0 ≤ N ^ (1 / 2 : ℝ) * (N ^ (4 / 15 : ℝ)) ^ (-(3 / 2) : ℝ) := by
    have := Real.rpow_nonneg hN0.le (1 / 2 : ℝ)
    have := Real.rpow_nonneg (Real.rpow_nonneg hN0.le (4 / 15 : ℝ)) (-(3 / 2) : ℝ)
    positivity
  have t2 : N ^ (1 / 2 : ℝ) * (N ^ (4 / 15 : ℝ)) ^ (-(3 / 2) : ℝ) * X ^ (1 / 2 : ℝ)
      ≤ N ^ (3 / 10 : ℝ) * P := by
    calc N ^ (1 / 2 : ℝ) * (N ^ (4 / 15 : ℝ)) ^ (-(3 / 2) : ℝ) * X ^ (1 / 2 : ℝ)
        ≤ N ^ (1 / 2 : ℝ) * (N ^ (4 / 15 : ℝ)) ^ (-(3 / 2) : ℝ) * (N ^ (1 / 5 : ℝ) * P) :=
          mul_le_mul_of_nonneg_left h12 hc0
      _ = (N ^ (1 / 2 : ℝ) * (N ^ (4 / 15 : ℝ)) ^ (-(3 / 2) : ℝ) * N ^ (1 / 5 : ℝ)) * P := by
          ring
      _ = N ^ (3 / 10 : ℝ) * P := by rw [cubic_exponent N hN0]
  have hX34 : 0 ≤ X ^ (3 / 4 : ℝ) := Real.rpow_nonneg hX _
  have t3 : X ^ (3 / 4 : ℝ) * (N ^ (4 / 15 : ℝ)) ^ (-(1 / 2) : ℝ) ≤ N ^ (3 / 10 : ℝ) * P := by
    calc X ^ (3 / 4 : ℝ) * (N ^ (4 / 15 : ℝ)) ^ (-(1 / 2) : ℝ) ≤ X ^ (3 / 4 : ℝ) * 1 :=
          mul_le_mul_of_nonneg_left hQm hX34
      _ ≤ N ^ (3 / 10 : ℝ) * P := by rw [mul_one]; exact h34
  unfold shellCost
  linarith

/-- **High side over `n` shells**: `Σ_{j<n} shellCost(X_j) ≤ n · 4 N^{3/10} P`. -/
theorem shellSum_le (N P : ℝ) (hN : 1 ≤ N) (hP : 1 ≤ P) (n : ℕ) (X : ℕ → ℝ)
    (hX : ∀ j, 0 ≤ X j) (hXM : ∀ j, X j ≤ N ^ (2 / 5 : ℝ) * P) :
    ∑ j ∈ Finset.range n, shellCost N (N ^ (4 / 15 : ℝ)) (X j)
      ≤ (n : ℝ) * (4 * (N ^ (3 / 10 : ℝ) * P)) := by
  have h := Finset.sum_le_card_nsmul (Finset.range n)
    (fun j => shellCost N (N ^ (4 / 15 : ℝ)) (X j)) (4 * (N ^ (3 / 10 : ℝ) * P))
    (fun j _ => shellCost_le N P (X j) hN hP (hX j) (hXM j))
  simpa [Finset.card_range, nsmul_eq_mul] using h

end ThreeTen
end DirichletDivisor
