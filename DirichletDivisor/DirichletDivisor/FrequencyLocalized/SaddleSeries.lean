import DirichletDivisor.FrequencyLocalized.SaddleAlg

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

theorem choose32_zero : Ring.choose (3/2 : ℝ) 0 = 1 := by simp [Ring.choose_zero_right]
theorem choose32_one : Ring.choose (3/2 : ℝ) 1 = 3 / 2 := by
  rw [choose32_succ 0, choose32_zero]; norm_num
theorem choose32_two : Ring.choose (3/2 : ℝ) 2 = 3 / 8 := by
  rw [choose32_succ 1, choose32_one]; norm_num

/-- The affine map `k ↦ t = 24 c α₂ (α k − α₁)` as a polynomial. -/
noncomputable def saddleTPoly (c a2 α α1 : ℝ) : Polynomial ℝ :=
  Polynomial.C (-(24 * c * a2 * α1)) + Polynomial.C (24 * c * a2 * α) * Polynomial.X

/-- The polynomial in `k` of degree `≤ S` approximating `f_k(y_k)` (the paper's `Σ_{s≤S} d_s k^s`). -/
noncomputable def saddlePoly (c a2 α α1 : ℝ) (S : ℕ) : Polynomial ℝ :=
  Polynomial.C (864 * c ^ 2 * a2 ^ 3)⁻¹ * ∑ l ∈ Finset.Ico 3 (S + 1),
    Polynomial.C (Ring.choose (3/2 : ℝ) l) * (-(saddleTPoly c a2 α α1)) ^ l

theorem saddleTPoly_eval (c a2 α α1 k : ℝ) :
    (saddleTPoly c a2 α α1).eval k = 24 * c * a2 * (α * k - α1) := by
  unfold saddleTPoly; simp; ring

/-- **`f_k(y_k)` as a polynomial in `k` with explicit tail** (Hiary (4.34)–(4.36)). -/
theorem saddleF_poly_approx (c a2 α α1 k : ℝ) (S : ℕ) (hS : 2 ≤ S) (hc : c ≠ 0) (ha : a2 ≠ 0)
    (ht : |24 * c * a2 * (α * k - α1)| < 1) :
    |saddleF c a2 (α * k - α1) (saddleY c a2 (α * k - α1)) - (saddlePoly c a2 α α1 S).eval k| ≤
      (864 * c ^ 2 * |a2| ^ 3)⁻¹ * ((3 / 2) * |24 * c * a2 * (α * k - α1)| ^ (S + 1) /
        (1 - |24 * c * a2 * (α * k - α1)|)) := by
  set u := α * k - α1 with hu
  set t := 24 * c * a2 * u with htdef
  have h1 : 0 ≤ 1 - 24 * c * a2 * u := by
    have := abs_lt.1 ht; linarith [this.2]
  rw [saddleF_at_saddle c a2 u hc ha h1]
  have hneg : |(-t)| < 1 := by rwa [abs_neg]
  have htail := binom32_tail (-t) hneg S
  have hD : (0 : ℝ) < 864 * c ^ 2 * |a2| ^ 3 := by positivity
  have hrp : (1 + -t) ^ (3/2 : ℝ) = (1 - t) * Real.sqrt (1 - t) := by
    have h1t : 0 < 1 - t := by have := abs_lt.1 ht; linarith [this.2]
    rw [show (3/2 : ℝ) = 1 + 1/2 by norm_num, Real.rpow_add (by linarith), Real.rpow_one,
      ← Real.sqrt_eq_rpow]; ring_nf
  have hsplit := Finset.sum_range_add_sum_Ico (fun i => Ring.choose (3/2 : ℝ) i * (-t) ^ i)
    (show 3 ≤ S + 1 by omega)
  have h3 : ∑ i ∈ Finset.range 3, Ring.choose (3/2 : ℝ) i * (-t) ^ i = 1 - 3 / 2 * t + 3 / 8 * t ^ 2 := by
    simp [Finset.sum_range_succ, choose32_zero, choose32_one, choose32_two]; ring
  have hev : (saddlePoly c a2 α α1 S).eval k = (864 * c ^ 2 * a2 ^ 3)⁻¹ *
      ∑ l ∈ Finset.Ico 3 (S + 1), Ring.choose (3/2 : ℝ) l * (-t) ^ l := by
    unfold saddlePoly
    simp [Polynomial.eval_finsetSum, saddleTPoly_eval, htdef, hu]
  have e36 : 36 * c * a2 * u = 3 / 2 * t := by rw [htdef]; ring
  have e216 : 216 * c ^ 2 * a2 ^ 2 * u ^ 2 = 3 / 8 * t ^ 2 := by rw [htdef]; ring
  have hDne : (864 * c ^ 2 * a2 ^ 3) ≠ 0 := by positivity
  have hneg2 : (1 - 24 * c * a2 * u) * Real.sqrt (1 - 24 * c * a2 * u) - 1 + 36 * c * a2 * u -
      216 * c ^ 2 * a2 ^ 2 * u ^ 2 = ((1 - t) * Real.sqrt (1 - t) - (1 - 3 / 2 * t + 3 / 8 * t ^ 2)) := by
    rw [e36, e216, ← htdef]; ring
  have hmain : ((1 - 24 * c * a2 * u) * Real.sqrt (1 - 24 * c * a2 * u) - 1 + 36 * c * a2 * u -
      216 * c ^ 2 * a2 ^ 2 * u ^ 2) / (864 * c ^ 2 * a2 ^ 3) -
      (saddlePoly c a2 α α1 S).eval k =
      ((1 + -t) ^ (3/2 : ℝ) - ∑ i ∈ Finset.range (S + 1), Ring.choose (3/2 : ℝ) i * (-t) ^ i) /
        (864 * c ^ 2 * a2 ^ 3) := by
    rw [hev, hneg2, ← hrp]
    have : ∑ i ∈ Finset.range (S + 1), Ring.choose (3/2 : ℝ) i * (-t) ^ i =
        (1 - 3 / 2 * t + 3 / 8 * t ^ 2) + ∑ l ∈ Finset.Ico 3 (S + 1), Ring.choose (3/2 : ℝ) l * (-t) ^ l := by
      rw [← hsplit, h3]
    rw [this]; field_simp; ring
  have hDabs : |864 * c ^ 2 * a2 ^ 3| = 864 * c ^ 2 * |a2| ^ 3 := by
    rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0:ℝ) < 864), abs_of_nonneg (sq_nonneg c), abs_pow]
  rw [hmain, abs_div, hDabs, div_eq_inv_mul]
  rw [abs_neg] at htail
  exact mul_le_mul_of_nonneg_left htail (by positivity)

end ThreeTen
end DirichletDivisor
