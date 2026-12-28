import Mathlib

/-!
# WP9(a): the binomial series of `(1 − t)^{3/2}` with explicit tail (Hiary (4.34)–(4.36))

`f_k(y_k)` is `(1/(864 c²α₂³))·((1−t)^{3/2} − 1 + 3t/2 − 3t²/8)` with `t = 24 c α₂ (αk − α₁)`.
Here the coefficients `choose (3/2) n` are bounded by `3/2` (they are the paper's `g_l`, `|g_l| ≤ 1`
for `l ≥ 2`) and the Taylor tail after degree `S` is bounded by `(3/2)|x|^{S+1}/(1−|x|)`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen


theorem choose32_succ (n : ℕ) :
    Ring.choose (3/2 : ℝ) (n + 1) = Ring.choose (3/2 : ℝ) n * ((3/2 : ℝ) - n) / (n + 1) := by
  have h := fun m : ℕ => Ring.descPochhammer_eq_factorial_smul_choose (3/2 : ℝ) m
  have hs : (descPochhammer ℤ (n + 1)).smeval (3/2 : ℝ) =
      (descPochhammer ℤ n).smeval (3/2 : ℝ) * ((3/2 : ℝ) - n) := by
    simp [descPochhammer_succ_right, Polynomial.smeval_mul, Polynomial.smeval_natCast]
  rw [h (n+1), h n, nsmul_eq_mul, nsmul_eq_mul] at hs
  rw [Nat.factorial_succ] at hs
  push_cast at hs
  have hf : (n.factorial : ℝ) ≠ 0 := by positivity
  have : ((n : ℝ) + 1) * (n.factorial * Ring.choose (3/2 : ℝ) (n + 1)) =
      n.factorial * Ring.choose (3/2 : ℝ) n * ((3/2 : ℝ) - n) := by linarith
  have h2 : ((n : ℝ) + 1) * Ring.choose (3/2 : ℝ) (n + 1) = Ring.choose (3/2 : ℝ) n * ((3/2 : ℝ) - n) :=
    mul_left_cancel₀ hf (by linarith)
  rw [eq_div_iff (by positivity)]; linarith

theorem choose32_abs_le (n : ℕ) : |Ring.choose (3/2 : ℝ) n| ≤ 3 / 2 := by
  induction n with
  | zero => simp [Ring.choose_zero_right]; norm_num
  | succ n ih =>
    rw [choose32_succ]
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp [Ring.choose_zero_right]; norm_num
    · rw [abs_div, abs_mul]
      have h1 : |((3/2 : ℝ) - n)| ≤ (n : ℝ) + 1 := by
        have : (1 : ℝ) ≤ n := by exact_mod_cast hn
        rw [abs_le]; constructor <;> linarith
      have h2 : |((n : ℝ) + 1)| = (n : ℝ) + 1 := abs_of_pos (by positivity)
      rw [h2, div_le_iff₀ (by positivity)]
      nlinarith [abs_nonneg (Ring.choose (3/2 : ℝ) n), abs_nonneg ((3/2 : ℝ) - n)]

theorem binom32_hasSum (x : ℝ) (hx : |x| < 1) :
    HasSum (fun n : ℕ => Ring.choose (3/2 : ℝ) n * x ^ n) ((1 + x) ^ (3/2 : ℝ)) := by
  have h := (Real.one_add_rpow_hasFPowerSeriesOnBall_zero (a := 3/2)).hasSum (y := x)
    (by simpa [Metric.mem_eball, edist_dist, Real.dist_eq, ENNReal.ofReal_lt_one] using hx)
  have e : ∀ n : ℕ, (binomialSeries ℝ (3/2 : ℝ)).coeff n = Ring.choose (3/2 : ℝ) n := by
    intro n
    have := binomialSeries_apply ℝ (3/2 : ℝ) (n := n) (fun _ => (1 : ℝ))
    simpa [FormalMultilinearSeries.apply_eq_prod_smul_coeff] using this
  simpa [binomialSeries_apply, List.ofFn_const, List.prod_replicate, mul_comm, zero_add, e] using h

/-- **Binomial Taylor tail.** `|(1+x)^{3/2} − Σ_{i≤S} choose(3/2,i) x^i| ≤ (3/2)|x|^{S+1}/(1−|x|)`. -/
theorem binom32_tail (x : ℝ) (hx : |x| < 1) (S : ℕ) :
    |(1 + x) ^ (3/2 : ℝ) - ∑ i ∈ range (S + 1), Ring.choose (3/2 : ℝ) i * x ^ i| ≤
      (3 / 2) * |x| ^ (S + 1) / (1 - |x|) := by
  have h := binom32_hasSum x hx
  have h2 := (hasSum_nat_add_iff' (S + 1)).2 h
  have hg : HasSum (fun n : ℕ => (3 / 2) * |x| ^ (S + 1) * |x| ^ n)
      ((3 / 2) * |x| ^ (S + 1) / (1 - |x|)) := by
    have := (hasSum_geometric_of_lt_one (abs_nonneg x) hx).mul_left ((3 / 2) * |x| ^ (S + 1))
    simpa [div_eq_mul_inv] using this
  have hb : ∀ n : ℕ, ‖Ring.choose (3/2 : ℝ) (n + (S + 1)) * x ^ (n + (S + 1))‖ ≤
      (3 / 2) * |x| ^ (S + 1) * |x| ^ n := by
    intro n
    rw [Real.norm_eq_abs, abs_mul, abs_pow, pow_add]
    have := choose32_abs_le (n + (S + 1))
    calc |Ring.choose (3/2 : ℝ) (n + (S + 1))| * (|x| ^ n * |x| ^ (S + 1))
        ≤ (3 / 2) * (|x| ^ n * |x| ^ (S + 1)) :=
          mul_le_mul_of_nonneg_right this (by positivity)
      _ = (3 / 2) * |x| ^ (S + 1) * |x| ^ n := by ring
  have := tsum_of_norm_bounded hg hb
  rw [h2.tsum_eq] at this
  simpa [Real.norm_eq_abs] using this

end ThreeTen
end DirichletDivisor
