import DirichletDivisor.FrequencyLocalized.SaddleSeries
import DirichletDivisor.FrequencyLocalized.CubicSaddleFullMoments
import DirichletDivisor.FrequencyLocalized.CubicSaddleEndpointMoments
import DirichletDivisor.FrequencyLocalized.CubicSaddleTwoSided

/-!
# WP9(i): binomial series of `(1+x)^a` for any real exponent, with explicit tail

The saddle moments scale like `β^{-(i+3m+1)/2}` with `β = √(1−t)/(4α₂)`, so the `k`-dependence of
the saddle part of `I_{k,j}` is a real power of `1 − t_k`.  This file gives, for every real `a`,
`|choose a n| ≤ A^n` (`A = max |a| 1`) and the Taylor tail bound for `(1+x)^a`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem choose_real_succ (a : ℝ) (n : ℕ) :
    Ring.choose a (n + 1) = Ring.choose a n * (a - n) / (n + 1) := by
  have h := fun m : ℕ => Ring.descPochhammer_eq_factorial_smul_choose a m
  have hs : (descPochhammer ℤ (n + 1)).smeval a = (descPochhammer ℤ n).smeval a * (a - n) := by
    simp [descPochhammer_succ_right, Polynomial.smeval_mul, Polynomial.smeval_natCast]
  rw [h (n + 1), h n, nsmul_eq_mul, nsmul_eq_mul, Nat.factorial_succ] at hs
  push_cast at hs
  have hf : (n.factorial : ℝ) ≠ 0 := by positivity
  have h2 : ((n : ℝ) + 1) * Ring.choose a (n + 1) = Ring.choose a n * (a - n) :=
    mul_left_cancel₀ hf (by linarith)
  rw [eq_div_iff (by positivity)]; linarith

theorem choose_real_abs_le (a : ℝ) (n : ℕ) : |Ring.choose a n| ≤ (max |a| 1) ^ n := by
  induction n with
  | zero => simp [Ring.choose_zero_right]
  | succ n ih =>
    rw [choose_real_succ, abs_div, abs_mul, pow_succ]
    have hA : 1 ≤ max |a| 1 := le_max_right _ _
    have hn1 : (0 : ℝ) < (n : ℝ) + 1 := by positivity
    have h1 : |a - n| ≤ max |a| 1 * ((n : ℝ) + 1) := by
      have : |a - n| ≤ |a| + n := by
        calc |a - n| ≤ |a| + |(n : ℝ)| := abs_sub _ _
          _ = |a| + n := by rw [Nat.abs_cast]
      have hA' : |a| ≤ max |a| 1 := le_max_left _ _
      nlinarith [Nat.cast_nonneg (α := ℝ) n]
    rw [abs_of_pos hn1, div_le_iff₀ hn1]
    calc |Ring.choose a n| * |a - n| ≤ (max |a| 1) ^ n * (max |a| 1 * ((n : ℝ) + 1)) :=
          mul_le_mul ih h1 (abs_nonneg _) (by positivity)
      _ = (max |a| 1) ^ n * max |a| 1 * ((n : ℝ) + 1) := by ring

theorem binomReal_hasSum (a x : ℝ) (hx : |x| < 1) :
    HasSum (fun n : ℕ => Ring.choose a n * x ^ n) ((1 + x) ^ a) := by
  have h := (Real.one_add_rpow_hasFPowerSeriesOnBall_zero (a := a)).hasSum (y := x)
    (by simpa [Metric.mem_eball, edist_dist, Real.dist_eq, ENNReal.ofReal_lt_one] using hx)
  have e : ∀ n : ℕ, (binomialSeries ℝ a).coeff n = Ring.choose a n := by
    intro n
    have := binomialSeries_apply ℝ a (n := n) (fun _ => (1 : ℝ))
    simpa [FormalMultilinearSeries.apply_eq_prod_smul_coeff] using this
  simpa [binomialSeries_apply, List.ofFn_const, List.prod_replicate, mul_comm, zero_add, e] using h

/-- **Binomial Taylor tail, any real exponent**: for `A |x| < 1`, `A = max |a| 1`. -/
theorem binomReal_tail (a x : ℝ) (hx : |x| < 1) (hAx : max |a| 1 * |x| < 1) (S : ℕ) :
    |(1 + x) ^ a - ∑ i ∈ range (S + 1), Ring.choose a i * x ^ i| ≤
      (max |a| 1 * |x|) ^ (S + 1) / (1 - max |a| 1 * |x|) := by
  set A := max |a| 1 with hA
  have hA1 : 1 ≤ A := le_max_right _ _
  have h2 := (hasSum_nat_add_iff' (S + 1)).2 (binomReal_hasSum a x hx)
  have hr0 : 0 ≤ A * |x| := by positivity
  have hg : HasSum (fun n : ℕ => (A * |x|) ^ (S + 1) * (A * |x|) ^ n)
      ((A * |x|) ^ (S + 1) / (1 - A * |x|)) := by
    have := (hasSum_geometric_of_lt_one hr0 hAx).mul_left ((A * |x|) ^ (S + 1))
    simpa [div_eq_mul_inv] using this
  have hb : ∀ n : ℕ, ‖Ring.choose a (n + (S + 1)) * x ^ (n + (S + 1))‖ ≤
      (A * |x|) ^ (S + 1) * (A * |x|) ^ n := by
    intro n
    rw [Real.norm_eq_abs, abs_mul, abs_pow]
    have := choose_real_abs_le a (n + (S + 1))
    calc |Ring.choose a (n + (S + 1))| * |x| ^ (n + (S + 1))
        ≤ A ^ (n + (S + 1)) * |x| ^ (n + (S + 1)) :=
          mul_le_mul_of_nonneg_right this (by positivity)
      _ = (A * |x|) ^ (S + 1) * (A * |x|) ^ n := by rw [← mul_pow, pow_add]; ring
  have := tsum_of_norm_bounded hg hb
  rw [h2.tsum_eq] at this
  simpa [Real.norm_eq_abs] using this

/-- Scale-free constants of the full Gaussian moments: `M_p(b) = κ_p b^{-(p+1)/2}`. -/
noncomputable def momKappa : ℕ → ℝ
  | 0 => Real.sqrt Real.pi / 2
  | 1 => 1 / 2
  | (p + 2) => ((p : ℝ) + 1) * momKappa p / 2

theorem saddleFullMoment_eq (b : ℝ) (hb : 0 < b) (p : ℕ) :
    saddleFullMoment b p = momKappa p * b ^ (-(((p : ℝ) + 1) / 2)) := by
  induction p using Nat.strong_induction_on with
  | _ p ih =>
    match p, ih with
    | 0, _ =>
      simp only [saddleFullMoment, momKappa]
      rw [Real.sqrt_div Real.pi_pos.le, show -((((0 : ℕ) : ℝ) + 1) / 2) = -(1 / 2 : ℝ) by norm_num,
        Real.rpow_neg hb.le, ← Real.sqrt_eq_rpow, div_eq_mul_inv, div_eq_mul_inv]
      ring
    | 1, _ =>
      simp only [saddleFullMoment, momKappa]
      rw [show -((((1 : ℕ) : ℝ) + 1) / 2) = -(1 : ℝ) by norm_num, Real.rpow_neg hb.le, Real.rpow_one]
      field_simp
    | (k + 2), ih =>
      simp only [saddleFullMoment, momKappa]
      rw [ih k (by omega)]
      have hexp : b ^ (-((((k + 2 : ℕ) : ℝ) + 1) / 2)) = b ^ (-(((k : ℝ) + 1) / 2)) / b := by
        rw [show -((((k + 2 : ℕ) : ℝ) + 1) / 2) = -(((k : ℝ) + 1) / 2) - 1 by push_cast; ring,
          Real.rpow_sub hb, Real.rpow_one]
      rw [hexp]
      field_simp

/-- The saddle moment at `β = √(1-t)/(4 a2)` is a constant times a real power of `1 - t`. -/
theorem saddleMoment_power (a2 t : ℝ) (ha : 0 < a2) (ht : t < 1) (p : ℕ) :
    saddleFullMoment (2 * Real.pi * (Real.sqrt (1 - t) / (4 * a2))) p =
      momKappa p * (Real.pi / (2 * a2)) ^ (-(((p : ℝ) + 1) / 2)) *
        (1 - t) ^ (-(((p : ℝ) + 1) / 4)) := by
  have h1 : 0 < 1 - t := by linarith
  have hs : 0 < Real.sqrt (1 - t) := Real.sqrt_pos.2 h1
  have hb : 0 < 2 * Real.pi * (Real.sqrt (1 - t) / (4 * a2)) := by positivity
  rw [saddleFullMoment_eq _ hb]
  have : 2 * Real.pi * (Real.sqrt (1 - t) / (4 * a2)) = Real.pi / (2 * a2) * Real.sqrt (1 - t) := by
    field_simp; ring
  rw [this, Real.mul_rpow (by positivity) hs.le, Real.sqrt_eq_rpow, ← Real.rpow_mul h1.le]
  rw [show (1 / 2 : ℝ) * -(((p : ℝ) + 1) / 2) = -(((p : ℝ) + 1) / 4) by ring]
  ring

/-- Saddle moment of index `p` as a polynomial in `t` plus an explicit tail. -/
theorem saddleMoment_poly (a2 t : ℝ) (ha : 0 < a2) (p S : ℕ)
    (ht : |t| < 1) (hA : max |(-(((p : ℝ) + 1) / 4))| 1 * |t| < 1) :
    |saddleFullMoment (2 * Real.pi * (Real.sqrt (1 - t) / (4 * a2))) p -
        momKappa p * (Real.pi / (2 * a2)) ^ (-(((p : ℝ) + 1) / 2)) *
          ∑ i ∈ Finset.range (S + 1), Ring.choose (-(((p : ℝ) + 1) / 4)) i * (-t) ^ i| ≤
      |momKappa p * (Real.pi / (2 * a2)) ^ (-(((p : ℝ) + 1) / 2))| *
        ((max |(-(((p : ℝ) + 1) / 4))| 1 * |t|) ^ (S + 1) /
          (1 - max |(-(((p : ℝ) + 1) / 4))| 1 * |t|)) := by
  have ht1 : t < 1 := (abs_lt.1 ht).2
  rw [saddleMoment_power a2 t ha ht1 p, ← mul_sub, abs_mul]
  have hx : |(-t)| < 1 := by rwa [abs_neg]
  have hA' : max |(-(((p : ℝ) + 1) / 4))| 1 * |(-t)| < 1 := by rw [abs_neg t]; exact hA
  have h := binomReal_tail (-(((p : ℝ) + 1) / 4)) (-t) hx hA' S
  rw [abs_neg t] at h
  rw [show 1 - t = 1 + -t by ring]
  exact mul_le_mul_of_nonneg_left h (abs_nonneg _)

/-- Endpoint moment at a perturbed rate `a = a0 (1+y)`: constant times `(1+y)^{-(p+1)}`. -/
theorem endMomentFull_perturb (a0 y : ℝ) (ha0 : 0 < a0) (hy : -1 < y) (p : ℕ) :
    endMomentFull (a0 * (1 + y)) p = (p.factorial : ℝ) / a0 ^ (p + 1) * (1 + y) ^ (-((p : ℝ) + 1)) := by
  unfold endMomentFull
  have h1 : 0 < 1 + y := by linarith
  rw [mul_pow, div_mul_eq_mul_div, Real.rpow_neg h1.le, show ((p : ℝ) + 1) = ((p + 1 : ℕ) : ℝ) by push_cast; ring,
    Real.rpow_natCast]
  field_simp

/-- Its Taylor polynomial in `y` with explicit tail. -/
theorem endMomentFull_poly (a0 y : ℝ) (ha0 : 0 < a0) (p S : ℕ) (hy : |y| < 1)
    (hA : max |(-((p : ℝ) + 1))| 1 * |y| < 1) :
    |endMomentFull (a0 * (1 + y)) p - (p.factorial : ℝ) / a0 ^ (p + 1) *
        ∑ i ∈ Finset.range (S + 1), Ring.choose (-((p : ℝ) + 1)) i * y ^ i| ≤
      |(p.factorial : ℝ) / a0 ^ (p + 1)| * ((max |(-((p : ℝ) + 1))| 1 * |y|) ^ (S + 1) /
        (1 - max |(-((p : ℝ) + 1))| 1 * |y|)) := by
  rw [endMomentFull_perturb a0 y ha0 (abs_lt.1 hy).1 p, ← mul_sub, abs_mul]
  exact mul_le_mul_of_nonneg_left (binomReal_tail _ y hy hA S) (abs_nonneg _)

theorem abs_sqrt_one_sub_sub_one (t : ℝ) (ht : t ≤ 1) : |Real.sqrt (1 - t) - 1| ≤ |t| := by
  have h0 : 0 ≤ 1 - t := by linarith
  have hs := Real.sq_sqrt h0
  have hn := Real.sqrt_nonneg (1 - t)
  have : (Real.sqrt (1 - t) - 1) * (Real.sqrt (1 - t) + 1) = -t := by nlinarith
  have h1 : 1 ≤ Real.sqrt (1 - t) + 1 := by linarith
  calc |Real.sqrt (1 - t) - 1| ≤ |Real.sqrt (1 - t) - 1| * (Real.sqrt (1 - t) + 1) :=
        le_mul_of_one_le_right (abs_nonneg _) h1
    _ = |t| := by
        rw [← abs_of_pos (show 0 < Real.sqrt (1 - t) + 1 by linarith), ← abs_mul, this, abs_neg]

/-- Endpoint rate at the saddle `β` as `a₀ (1 + y)`, `a₀ = 2πK(1/(2a₂) − 3cK)`. -/
theorem endRate_perturb (c a2 K t : ℝ) (ha0 : 2 * Real.pi * K * (1 / (2 * a2) - 3 * c * K) ≠ 0)
    (ha : a2 ≠ 0) :
    endRate c (Real.sqrt (1 - t) / (4 * a2)) K =
      (2 * Real.pi * K * (1 / (2 * a2) - 3 * c * K)) *
        (1 + (2 * Real.pi * K * ((Real.sqrt (1 - t) - 1) / (2 * a2))) /
          (2 * Real.pi * K * (1 / (2 * a2) - 3 * c * K))) := by
  unfold endRate
  rw [mul_add, mul_one, mul_div_cancel₀ _ ha0]
  field_simp
  ring

/-- Saddle part of `saddleTotalApprox` replaced by the `t`-polynomial forms of its moments. -/
theorem saddleMainSum_poly (i n S : ℕ) (c a2 t : ℝ) (ha : 0 < a2) (ht : |t| < 1)
    (hA : ∀ m ∈ Finset.range n,
      max |(-((((i + 3 * m : ℕ) : ℝ) + 1) / 4))| 1 * |t| < 1) :
    ‖(∑ m ∈ Finset.range n, saddleMomentCoeff i c m *
        ((saddleFullMoment (2 * Real.pi * (Real.sqrt (1 - t) / (4 * a2))) (i + 3 * m) : ℝ) : ℂ)) -
      ∑ m ∈ Finset.range n, saddleMomentCoeff i c m *
        ((momKappa (i + 3 * m) * (Real.pi / (2 * a2)) ^ (-((((i + 3 * m : ℕ) : ℝ) + 1) / 2)) *
          ∑ j ∈ Finset.range (S + 1),
            Ring.choose (-((((i + 3 * m : ℕ) : ℝ) + 1) / 4)) j * (-t) ^ j : ℝ) : ℂ)‖ ≤
      ∑ m ∈ Finset.range n, ‖saddleMomentCoeff i c m‖ *
        (|momKappa (i + 3 * m) * (Real.pi / (2 * a2)) ^ (-((((i + 3 * m : ℕ) : ℝ) + 1) / 2))| *
          ((max |(-((((i + 3 * m : ℕ) : ℝ) + 1) / 4))| 1 * |t|) ^ (S + 1) /
            (1 - max |(-((((i + 3 * m : ℕ) : ℝ) + 1) / 4))| 1 * |t|))) := by
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun m hm => ?_)
  rw [← mul_sub, norm_mul, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_left (saddleMoment_poly a2 t ha (i + 3 * m) S ht (hA m hm)) (norm_nonneg _)

/-- Endpoint sum with rate `a₀(1+y)` replaced by the `y`-polynomial forms of its moments. -/
theorem endSum_poly (q : ℕ → ℂ) (P : Finset ℕ) (a0 y : ℝ) (S : ℕ) (ha0 : 0 < a0) (hy : |y| < 1)
    (hA : ∀ p ∈ P, max |(-((p : ℝ) + 1))| 1 * |y| < 1) :
    ‖(∑ p ∈ P, q p * ((endMomentFull (a0 * (1 + y)) p : ℝ) : ℂ)) -
      ∑ p ∈ P, q p * (((p.factorial : ℝ) / a0 ^ (p + 1) *
        ∑ i ∈ Finset.range (S + 1), Ring.choose (-((p : ℝ) + 1)) i * y ^ i : ℝ) : ℂ)‖ ≤
      ∑ p ∈ P, ‖q p‖ * (|(p.factorial : ℝ) / a0 ^ (p + 1)| *
        ((max |(-((p : ℝ) + 1))| 1 * |y|) ^ (S + 1) / (1 - max |(-((p : ℝ) + 1))| 1 * |y|))) := by
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun p hp => ?_)
  rw [← mul_sub, norm_mul, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_left (endMomentFull_poly a0 y ha0 p S hy (hA p hp)) (norm_nonneg _)

/-- A polynomial in an affine function of `k` is a polynomial in `k` of the same degree. -/
theorem affine_poly_in_k (b : ℕ → ℝ) (S : ℕ) (u v : ℝ) :
    ∃ Q : Polynomial ℝ, Q.natDegree ≤ S ∧ ∀ k : ℝ,
      Q.eval k = ∑ j ∈ Finset.range (S + 1), b j * (u + v * k) ^ j := by
  classical
  let P : Polynomial ℝ := ∑ j ∈ Finset.range (S + 1), Polynomial.C (b j) * Polynomial.X ^ j
  let L : Polynomial ℝ := Polynomial.C u + Polynomial.C v * Polynomial.X
  refine ⟨P.comp L, ?_, fun k => ?_⟩
  · refine (Polynomial.natDegree_comp_le).trans ?_
    have hP : P.natDegree ≤ S := by
      refine Polynomial.natDegree_sum_le_of_forall_le _ _ fun j hj => ?_
      exact (Polynomial.natDegree_C_mul_X_pow_le _ _).trans (by have := Finset.mem_range.1 hj; omega)
    have hL : L.natDegree ≤ 1 := by
      refine (Polynomial.natDegree_add_le _ _).trans (max_le (by simp) ?_)
      simpa using Polynomial.natDegree_C_mul_X_pow_le v 1
    calc P.natDegree * L.natDegree ≤ S * 1 := Nat.mul_le_mul hP hL
      _ = S := mul_one S
  · simp [P, L, Polynomial.eval_finsetSum]

/-- **Taylor in `k`**: `C (1 − (τ0 + τ1 k))^a` agrees on `k ≤ M` with a real polynomial in `k` of degree
`≤ S`, up to `|C| (A r)^{S+1}/(1 − A r)` where `r` bounds `|τ0 + τ1 k|`. -/
theorem power_affine_poly (C a τ0 τ1 r : ℝ) (S M : ℕ) (hr : r < 1) (hA : max |a| 1 * r < 1)
    (ht : ∀ k ∈ Finset.range (M + 1), |τ0 + τ1 * (k : ℝ)| ≤ r) :
    ∃ Q : Polynomial ℝ, Q.natDegree ≤ S ∧ ∀ k ∈ Finset.range (M + 1),
      |C * (1 - (τ0 + τ1 * (k : ℝ))) ^ a - Q.eval (k : ℝ)| ≤
        |C| * ((max |a| 1 * r) ^ (S + 1) / (1 - max |a| 1 * r)) := by
  obtain ⟨Q, hQd, hQe⟩ := affine_poly_in_k (fun j => C * Ring.choose a j) S (-τ0) (-τ1)
  refine ⟨Q, hQd, fun k hk => ?_⟩
  rw [hQe k]
  have hx : |(-(τ0 + τ1 * (k : ℝ)))| ≤ r := by rw [abs_neg]; exact ht k hk
  have hx1 : |(-(τ0 + τ1 * (k : ℝ)))| < 1 := lt_of_le_of_lt hx hr
  have hAx : max |a| 1 * |(-(τ0 + τ1 * (k : ℝ)))| < 1 :=
    lt_of_le_of_lt (mul_le_mul_of_nonneg_left hx (le_trans zero_le_one (le_max_right _ _))) hA
  have h := binomReal_tail a _ hx1 hAx S
  have hmono : (max |a| 1 * |(-(τ0 + τ1 * (k : ℝ)))|) ^ (S + 1) /
      (1 - max |a| 1 * |(-(τ0 + τ1 * (k : ℝ)))|) ≤
      (max |a| 1 * r) ^ (S + 1) / (1 - max |a| 1 * r) := by
    have hm0 : 0 ≤ max |a| 1 := le_trans zero_le_one (le_max_right _ _)
    have h0 : 0 ≤ max |a| 1 * |(-(τ0 + τ1 * (k : ℝ)))| := by positivity
    have hle : max |a| 1 * |(-(τ0 + τ1 * (k : ℝ)))| ≤ max |a| 1 * r := mul_le_mul_of_nonneg_left hx hm0
    have hr0 : 0 ≤ r := (abs_nonneg _).trans hx
    exact div_le_div₀ (pow_nonneg (by positivity) _) (pow_le_pow_left₀ h0 hle _) (by linarith) (by linarith)
  have e1 : ∑ j ∈ Finset.range (S + 1), C * Ring.choose a j * (-τ0 + -τ1 * (k : ℝ)) ^ j =
      C * ∑ j ∈ Finset.range (S + 1), Ring.choose a j * (-(τ0 + τ1 * (k : ℝ))) ^ j := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [show (-τ0 + -τ1 * (k : ℝ)) = -(τ0 + τ1 * (k : ℝ)) by ring]; ring
  rw [e1, show 1 - (τ0 + τ1 * (k : ℝ)) = 1 + -(τ0 + τ1 * (k : ℝ)) by ring, ← mul_sub, abs_mul]
  exact mul_le_mul_of_nonneg_left (h.trans hmono) (abs_nonneg _)

end ThreeTen
end DirichletDivisor
