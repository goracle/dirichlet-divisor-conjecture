import DirichletDivisor.Sladkey.SurvHexLoopHeadTailUpper

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
The complete emitted top-level root loop has two-sided
Θ(t * log n) work. Its upper bound derives the fallback determinant
lower bound internally from wide root survival when c ≤ 1/4000.

The lower constant is absolute. The upper constant depends only on the
positive determinant constant c and the explicit fallback-size conditions.
-/
theorem rootLoopFullSum_theta_survival_wide
    (n : ℕ) (t c : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 1235000000000 ≤ t)
    (hc : 0 < c) (hc4000 : c ≤ (1 / 4000 : ℝ))
    (Nn : ℕ) (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn)
    (hNn2 : 400 * Nn ^ 3 ≤ n) :
    ((3 / 10 : ℝ) * Real.sqrt (1 / 1250000 : ℝ) / 96) *
        t * Real.log n ≤ rootLoopFullSum n ∧
      rootLoopFullSum n ≤
        ((77 / 3 : ℝ) +
          (7 / 6 * (9.6 / (c * Real.sqrt 7)))) * t * Real.log n := by
  have ht : 0 < t := by linarith
  have ht20000 : 20000 ≤ t := by linarith
  have hcubeLower : (20000 : ℝ) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by norm_num) ht20000 3
  have hn3R : (3 : ℝ) ≤ (n : ℝ) := by
    rw [hn]
    nlinarith [hcubeLower]
  have hExp : Real.exp 1 ≤ 3 := by
    have hx := Real.exp_one_lt_d9
    linarith
  have hlogn : 1 ≤ Real.log (n : ℝ) := by
    calc
      (1 : ℝ) = Real.log (Real.exp 1) := (Real.log_exp 1).symm
      _ ≤ Real.log (n : ℝ) :=
        Real.log_le_log (Real.exp_pos 1) (hExp.trans hn3R)

  have hlowerRaw :=
    sladkey_total_theta_root_surv_hex_loop_full_lower n t hn htLarge
  have hlower :
      ((3 / 10 : ℝ) * Real.sqrt (1 / 1250000 : ℝ) / 96) *
          t * Real.log n ≤ rootLoopFullSum n := by
    simpa [rootLoopFullSum] using hlowerRaw

  let cHead : ℝ := 1 / 11 + 1 / t
  let K : ℝ := 7 / 6 * (9.6 / (c * Real.sqrt 7))
  have hcHeadPos : 0 < cHead := by
    dsimp [cHead]
    positivity
  have hcHeadLe : cHead ≤ 1 := by
    dsimp [cHead]
    have hfrac : 1 / t ≤ 10 / 11 := by
      apply (div_le_iff₀ ht).2
      nlinarith [ht20000]
    linarith
  have hlogHead : Real.log cHead ≤ 0 := by
    calc
      Real.log cHead ≤ Real.log 1 :=
        Real.log_le_log hcHeadPos hcHeadLe
      _ = 0 := Real.log_one

  have hupper :
      rootLoopFullSum n ≤
        2 * (1 + (10 : ℝ)) *
          ((1 / 2 : ℝ) * t *
            (1 + (Real.log cHead + Real.log n / 3))) +
          K * t * Real.log n + 11 * t := by
    simpa [cHead, K] using
      (rootLoopFullSum_upper n t c hn ht20000 hc hc4000
        Nn hN hNn hNn2)

  have hheadTerm :
      2 * (1 + (10 : ℝ)) *
          ((1 / 2 : ℝ) * t *
            (1 + (Real.log cHead + Real.log n / 3))) ≤
        11 * t * (1 + Real.log n / 3) := by
    have hbracket :
        1 + (Real.log cHead + Real.log n / 3) ≤
          1 + Real.log n / 3 := by
      linarith [hlogHead]
    have hfactor :
        2 * (1 + (10 : ℝ)) *
            ((1 / 2 : ℝ) * t *
              (1 + (Real.log cHead + Real.log n / 3))) =
          11 * t * (1 + (Real.log cHead + Real.log n / 3)) := by
      ring
    rw [hfactor]
    exact mul_le_mul_of_nonneg_left hbracket (by positivity)

  have hcoarse :
      11 * t * (1 + Real.log n / 3) +
          K * t * Real.log n + 11 * t ≤
        ((77 / 3 : ℝ) + K) * t * Real.log n := by
    have hprod : 0 ≤ t * (Real.log n - 1) :=
      mul_nonneg ht.le (by linarith [hlogn])
    dsimp [K]
    nlinarith [hprod]

  refine ⟨hlower, ?_⟩
  calc
    rootLoopFullSum n ≤
        2 * (1 + (10 : ℝ)) *
          ((1 / 2 : ℝ) * t *
            (1 + (Real.log cHead + Real.log n / 3))) +
          K * t * Real.log n + 11 * t := hupper
    _ ≤ 11 * t * (1 + Real.log n / 3) +
          K * t * Real.log n + 11 * t := by
      linarith [hheadTerm]
    _ ≤ ((77 / 3 : ℝ) + K) * t * Real.log n := hcoarse

/-- Fully instantiated two-sided full-loop bound. The auxiliary cutoff is
the canonical predecessor of the first k with 400 k^3 > n, and the
determinant scale is fixed at c = 1/4000. -/
theorem rootLoopFullSum_theta_survival_wide_auto
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 1235000000000 ≤ t) :
    ((3 / 10 : ℝ) * Real.sqrt (1 / 1250000 : ℝ) / 96) *
        t * Real.log n ≤ rootLoopFullSum n ∧
      rootLoopFullSum n ≤
        ((77 / 3 : ℝ) +
          (7 / 6 * (9.6 / ((1 / 4000 : ℝ) * Real.sqrt 7)))) *
          t * Real.log n := by
  have htLargeR : (1235000000000 : ℝ) ≤ t := by exact_mod_cast htLarge
  have hcube : (20000 : ℝ) ^ 3 ≤ t ^ 3 := by
    have hbase : (20000 : ℝ) ≤ t := by linarith
    exact pow_le_pow_left₀ (by norm_num) hbase 3
  have hn400R : (400 : ℝ) ≤ (n : ℝ) := by
    rw [hn]
    nlinarith [hcube]
  have hn400 : 400 ≤ n := by exact_mod_cast hn400R
  have hN := rootLoopNn_bounds n hn400
  exact rootLoopFullSum_theta_survival_wide n t
    (1 / 4000 : ℝ) hn htLarge (by norm_num) (by norm_num)
    (rootLoopNn n) hN.1 hN.2.1 hN.2.2

end Sladkey
end DirichletDivisor
