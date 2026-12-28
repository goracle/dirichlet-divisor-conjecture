import DirichletDivisor.Defs

set_option linter.style.whitespace false

namespace DirichletDivisor

open Finset

/-- The divisor summatory function `D(N) = ∑_{k ≤ N} d(k)`. -/
def divSum (N : ℕ) : ℕ := ∑ k ∈ Icc 1 N, d k

/-- `D(N) = A_N − A_{N−1}` (two evaluations of the first Riesz mean / Hoying sum give `D(N)`). -/
theorem hoying_eq_add (N : ℕ) (hN : 1 ≤ N) : hoyingSum N = hoyingSum (N - 1) + divSum N := by
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  unfold divSum hoyingSum
  rw [Finset.sum_Icc_succ_top (by omega), Finset.sum_Icc_succ_top (by omega)]
  rw [show n + 1 + 1 - (n + 1) = 1 by omega, one_mul]
  have : ∀ k ∈ Icc 1 n, (n + 1 + 1 - k) * d k = (n + 1 - k) * d k + d k := fun k hk => by
    have := (Finset.mem_Icc.1 hk).2
    rw [show n + 1 + 1 - k = (n + 1 - k) + 1 by omega]; ring
  rw [Finset.sum_congr rfl this, Finset.sum_add_distrib]
  omega

theorem divSum_eq_hoying_sub (N : ℕ) (hN : 1 ≤ N) : divSum N = hoyingSum N - hoyingSum (N - 1) := by
  have := hoying_eq_add N hN
  omega

/-- `D(N)` from two rounded Riesz-mean evaluations (e.g. `program_round_eq_hoyingSum` at `N`
and `N − 1`). -/
theorem divSum_eq_round_sub (N : ℕ) (hN : 1 ≤ N) (A1 A0 : ℝ)
    (h1 : (hoyingSum N : ℤ) = round A1) (h0 : (hoyingSum (N - 1) : ℤ) = round A0) :
    (divSum N : ℤ) = round A1 - round A0 := by
  have h := hoying_eq_add N hN
  have : (divSum N : ℤ) = hoyingSum N - hoyingSum (N - 1) := by
    have : ((hoyingSum N : ℕ) : ℤ) = (hoyingSum (N - 1) : ℕ) + (divSum N : ℕ) := by exact_mod_cast h
    linarith
  rw [this, h1, h0]

end DirichletDivisor
