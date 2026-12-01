import DirichletDivisor.Sladkey.SurvHexLoopHeadTailUpper

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
The complete emitted top-level root loop has two-sided
Θ(t * log n) work under the fallback determinant lower bound (DL).

The lower constant is absolute. The upper constant depends only on the
positive determinant constant c; all remaining hypotheses are the
explicit fallback-size conditions used by the upper bound.
-/
theorem rootLoopFullSum_theta_of_DL
    (n : ℕ) (t c : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 1562500000000 ≤ t)
    (hc : 0 < c)
    (Nn : ℕ) (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn)
    (hNn2 : 400 * Nn ^ 3 ≤ n)
    (hDL : ∀ s ∈ posRoots (rootLoopW n) (rootLoopH n)
        (Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n))),
      ∀ l ∈ fbP n 10 (Nat.sqrt n)
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)),
        c * t < ((nodeF (s, l)).D : ℝ)) :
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
      (rootLoopFullSum_upper n t c hn ht20000 hc Nn hN hNn hNn2 hDL)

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
      exact add_le_add_right
        (add_le_add_right hheadTerm (K * t * Real.log n)) (11 * t)
    _ ≤ ((77 / 3 : ℝ) + K) * t * Real.log n := hcoarse

end Sladkey
end DirichletDivisor
