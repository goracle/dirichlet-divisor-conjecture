import DirichletDivisor.Sladkey.SurvHexLoopConcrete

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- Total work of the canonical root loop `s = 1, …, X(t)` with `t = n^(1/3)`. -/
noncomputable def rootLoopSum (n : ℕ) : ℝ :=
  ∑ s ∈ Finset.Icc 1 (rootLoopCanonicalX ((n : ℝ) ^ ((1 : ℝ) / 3))),
    ((run n 10 (Nat.sqrt n)
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ)

/--
Θ(n^(1/3) · log n) for the canonical root-loop work, for all `n ≥ (1.5625·10^12)^3`.
-/
theorem rootLoopSum_theta :
    ∃ c C : ℝ, 0 < c ∧ 0 < C ∧ ∃ N0 : ℕ, ∀ n : ℕ, N0 ≤ n →
      c * (n : ℝ) ^ ((1 : ℝ) / 3) * Real.log n ≤ rootLoopSum n ∧
      rootLoopSum n ≤ C * (n : ℝ) ^ ((1 : ℝ) / 3) * Real.log n := by
  refine ⟨(3 / 10 : ℝ) * Real.sqrt (1 / 1250000 : ℝ) / 96,
    11 * (1 / 20000 + 1 / 3) + 7 / 6 * (9.6 / ((1 / 10000 : ℝ) * Real.sqrt 7)),
    by positivity, by positivity, 1562500000000 ^ 3, ?_⟩
  intro n hnN
  have hnR : ((1562500000000 : ℝ)) ^ 3 ≤ (n : ℝ) := by exact_mod_cast hnN
  have hn3 : (3 : ℝ) ≤ n := by nlinarith [hnR]
  have hn0 : (0 : ℝ) ≤ n := by linarith
  set t : ℝ := (n : ℝ) ^ ((1 : ℝ) / 3) with htdef
  have ht0 : 0 ≤ t := by rw [htdef]; positivity
  have hcube : t ^ 3 = (n : ℝ) := by
    rw [htdef, ← Real.rpow_natCast, ← Real.rpow_mul hn0]
    norm_num
  have htLarge : (1562500000000 : ℝ) ≤ t := by
    by_contra hlt
    push Not at hlt
    have := pow_lt_pow_left₀ hlt ht0 (by norm_num : (3 : ℕ) ≠ 0)
    linarith
  obtain ⟨hlow, hup⟩ :=
    sladkey_total_theta_root_surv_hex_loop_concrete n t hcube.symm htLarge
  have hlog1 : 1 ≤ Real.log n := by
    rw [Real.le_log_iff_exp_le (by linarith)]
    have := Real.exp_one_lt_d9
    linarith
  have hL : Real.log (1 / 20000 : ℝ) ≤ 1 / 20000 - 1 :=
    Real.log_le_sub_one_of_pos (by norm_num)
  refine ⟨?_, ?_⟩
  · unfold rootLoopSum
    rw [← htdef]
    exact hlow
  · unfold rootLoopSum
    rw [← htdef]
    refine hup.trans ?_
    have h1 : t * (1 + Real.log (1 / 20000 : ℝ) + Real.log n / 3) ≤
        t * ((1 / 20000 + 1 / 3) * Real.log n) := by
      apply mul_le_mul_of_nonneg_left _ ht0
      nlinarith [hL, hlog1]
    nlinarith [h1]

end Sladkey
end DirichletDivisor
