import DirichletDivisor.FrequencyLocalized.ExpSumEvaluator

/-!
# WP9(c): the `ExpSumEval` instance from the degree-`S` table (ordinary Hiary §4.4 table)

`eval` returns the fixed-point table query at the nearest grid point; `spec` is
`polyTable_evaluator_accuracy` (with `τ = M^l / 2^ε`); the query operation count is the stated cost
model `queryOps D S = D (S D + 1)(S + 2)` (D Taylor terms, each forming `Qⁿ` and a dot product with
`≤ S D + 1` stored moments) at the explicit Taylor order `D = ⌈log₂(4 (M+1)^{l+1}/τ)⌉`, which is
polylogarithmic: `D ≤ 3 + ε + (l+1)(⌊log₂ M⌋ + 2)`.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- Admissible inputs: `M ≥ 1`, `S ≥ 1`, all coefficients in `[-1/2, 1/2]`. -/
def expAdm (M _l S : ℕ) (β : ℕ → ℝ) : Prop :=
  1 ≤ M ∧ 1 ≤ S ∧ ∀ s ∈ Finset.Icc 1 S, |β s| ≤ 1 / 2

/-- Stated per-query operation model (R5 caveat: not yet tied to an operation monad). -/
def queryOps (D S : ℕ) : ℕ := D * (S * D + 1) * (S + 2)

theorem queryOps_mono {D D' : ℕ} (h : D ≤ D') (S : ℕ) : queryOps D S ≤ queryOps D' S := by
  unfold queryOps
  exact Nat.mul_le_mul_right _ (Nat.mul_le_mul h (Nat.add_le_add_right (Nat.mul_le_mul_left S h) 1))

/-- The Taylor order used for target `ε` bits. -/
noncomputable def expD (M l ε : ℕ) : ℕ :=
  Nat.clog 2 ⌈4 * ((M + 1 : ℕ) : ℝ) ^ (l + 1) / ((M : ℝ) ^ l / 2 ^ ε)⌉₊

/-- Explicit polylog bound on the Taylor order. -/
def expDBound (logM l ε : ℕ) : ℕ := 3 + ε + (l + 1) * (logM + 2)

theorem expD_le (M l ε : ℕ) (hM : 1 ≤ M) : expD M l ε ≤ expDBound (Nat.log 2 M) l ε := by
  unfold expD expDBound
  apply Nat.clog_le_of_le_pow
  have hMr : (1 : ℝ) ≤ M := by exact_mod_cast hM
  have hMl : (1 : ℝ) ≤ (M : ℝ) ^ l := one_le_pow₀ hMr
  have h1 : M + 1 ≤ 2 ^ (Nat.log 2 M + 2) := by
    have := Nat.lt_pow_succ_log_self (by norm_num : 1 < 2) M
    calc M + 1 ≤ 2 ^ (Nat.log 2 M + 1) := this
      _ ≤ 2 ^ (Nat.log 2 M + 2) := Nat.pow_le_pow_right (by norm_num) (by omega)
  have h1r : ((M + 1 : ℕ) : ℝ) ≤ 2 ^ (Nat.log 2 M + 2) := by exact_mod_cast h1
  have h2 : ((M + 1 : ℕ) : ℝ) ^ (l + 1) ≤ (2 : ℝ) ^ ((Nat.log 2 M + 2) * (l + 1)) := by
    rw [pow_mul]
    exact pow_le_pow_left₀ (by positivity) h1r _
  have hx : 4 * ((M + 1 : ℕ) : ℝ) ^ (l + 1) / ((M : ℝ) ^ l / 2 ^ ε) ≤
      (2 : ℝ) ^ (3 + ε + (l + 1) * (Nat.log 2 M + 2)) := by
    rw [div_div_eq_mul_div, div_le_iff₀ (by positivity)]
    have : (4 : ℝ) * ((M + 1 : ℕ) : ℝ) ^ (l + 1) * 2 ^ ε ≤ 4 * (2 : ℝ) ^ ((Nat.log 2 M + 2) * (l + 1)) * 2 ^ ε :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h2 (by norm_num)) (by positivity)
    have e : (2 : ℝ) ^ (3 + ε + (l + 1) * (Nat.log 2 M + 2)) =
        8 * (2 : ℝ) ^ ((Nat.log 2 M + 2) * (l + 1)) * 2 ^ ε := by
      rw [pow_add, pow_add, mul_comm (l + 1)]; ring
    rw [e]
    have hp : (0 : ℝ) ≤ (2 : ℝ) ^ ((Nat.log 2 M + 2) * (l + 1)) * 2 ^ ε := by positivity
    nlinarith [hMl, hp, this]
  have : ⌈4 * ((M + 1 : ℕ) : ℝ) ^ (l + 1) / ((M : ℝ) ^ l / 2 ^ ε)⌉₊ ≤ 2 ^ (3 + ε + (l + 1) * (Nat.log 2 M + 2)) := by
    apply Nat.ceil_le.2
    exact_mod_cast hx
  exact this

end ThreeTen
end DirichletDivisor
