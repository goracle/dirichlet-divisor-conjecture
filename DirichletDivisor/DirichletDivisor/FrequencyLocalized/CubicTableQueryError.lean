module

public import DirichletDivisor.FrequencyLocalized.CubicTableQuery

@[expose] public section

set_option linter.style.whitespace false

/-!
# Query error with stored (inexact) table entries (Hiary §4.4, WP C8)

`CubicTableInterp`/`CubicTableGrid` bound the error of the Taylor interpolation when the table
entries `S_r = ∑_{k<N} k^{l+r} e(P₀(k))` are exact.  A real table stores approximations `T r`
(e.g. the fixed-point FFT rows of `CubicTableRowFx`).  This file proves that a stored-entry error `η`
costs at most `2 η` in the query, because the Taylor weights have total mass

  `∑_n (2π)^n/n! · (|δ₁|+|δ₂|+|δ₃|)^n ≤ exp(2π · 3s/2) ≤ 2`

on the grid cell (`3π s ≤ 1/2`).  The ingredient is a coefficientwise domination calculus for
polynomials, which bounds `∑_r ‖coeff_r (Qⁿ)‖ ≤ (|δ₁|+|δ₂|+|δ₃|)ⁿ`.

Main result: `cubicQuery_total_error`.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- Coefficientwise domination `‖P_m‖ ≤ R_m`. -/
def RealCoeffDom (P R : ℝ[X]) : Prop := ∀ m, ‖P.coeff m‖ ≤ R.coeff m

theorem RealCoeffDom.nonneg {P R : ℝ[X]} (h : RealCoeffDom P R) (m : ℕ) : 0 ≤ R.coeff m :=
  le_trans (norm_nonneg _) (h m)

theorem RealCoeffDom.mul {P P' R R' : ℝ[X]} (h : RealCoeffDom P R) (h' : RealCoeffDom P' R') :
    RealCoeffDom (P * P') (R * R') := by
  intro m
  rw [Polynomial.coeff_mul, Polynomial.coeff_mul]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun x _ => ?_)
  rw [norm_mul]
  exact mul_le_mul (h x.1) (h' x.2) (norm_nonneg _) (h.nonneg _)

theorem RealCoeffDom.add {P P' R R' : ℝ[X]} (h : RealCoeffDom P R) (h' : RealCoeffDom P' R') :
    RealCoeffDom (P + P') (R + R') := by
  intro m
  rw [Polynomial.coeff_add, Polynomial.coeff_add]
  exact (norm_add_le _ _).trans (add_le_add (h m) (h' m))

theorem RealCoeffDom.pow {P R : ℝ[X]} (h : RealCoeffDom P R) (n : ℕ) : RealCoeffDom (P ^ n) (R ^ n) := by
  induction n with
  | zero =>
    intro m
    rw [pow_zero, pow_zero, Polynomial.coeff_one]
    split_ifs <;> simp
  | succ n ih =>
    rw [pow_succ, pow_succ]
    exact ih.mul h

theorem realCoeffDom_monomial (a : ℝ) (k : ℕ) : RealCoeffDom (C a * X ^ k) (C |a| * X ^ k) := by
  intro m
  rw [Polynomial.coeff_C_mul_X_pow, Polynomial.coeff_C_mul_X_pow]
  split_ifs <;> simp

theorem realCoeffDom_cubicOffset (a b c : ℝ) :
    RealCoeffDom (cubicOffsetPoly a b c) (cubicOffsetPoly |a| |b| |c|) := by
  have h1 := realCoeffDom_monomial a 1
  rw [pow_one] at h1
  unfold cubicOffsetPoly
  exact (h1.add (realCoeffDom_monomial b 2)).add (realCoeffDom_monomial c 3)

/-- The `ℓ¹` mass of the first `3n+1` coefficients of `Qⁿ`. -/
theorem cubicOffset_pow_l1_le (a b c : ℝ) (n : ℕ) :
    ∑ r ∈ Finset.range (3 * n + 1), ‖((cubicOffsetPoly a b c) ^ n).coeff r‖ ≤
      (|a| + |b| + |c|) ^ n := by
  have hd := (realCoeffDom_cubicOffset a b c).pow n
  have h1 : ∑ r ∈ Finset.range (3 * n + 1), ‖((cubicOffsetPoly a b c) ^ n).coeff r‖ ≤
      ∑ r ∈ Finset.range (3 * n + 1), ((cubicOffsetPoly |a| |b| |c|) ^ n).coeff r :=
    Finset.sum_le_sum fun r _ => hd r
  have hdeg := cubicOffsetPoly_pow_natDegree_le |a| |b| |c| n
  have hev := Polynomial.eval_eq_sum_range' (p := (cubicOffsetPoly |a| |b| |c|) ^ n)
    (n := 3 * n + 1) (by omega) (1 : ℝ)
  simp only [one_pow, mul_one] at hev
  have hev' : ((cubicOffsetPoly |a| |b| |c|) ^ n).eval 1 = (|a| + |b| + |c|) ^ n := by
    rw [Polynomial.eval_pow, cubicOffsetPoly_eval]
    congr 1
    ring
  linarith [hev, hev', h1]

/-- The query value computed from stored entries `T r` (the moment of index `l + r` at the grid
polynomial). -/
noncomputable def cubicQueryApprox (D : ℕ) (δ₁ δ₂ δ₃ : ℝ) (T : ℕ → ℂ) : ℂ :=
  ∑ n ∈ Finset.range D,
    ((2 * (Real.pi : ℂ) * Complex.I) ^ n / (n.factorial : ℂ)) *
      ∑ r ∈ Finset.range (3 * n + 1),
        ((((cubicOffsetPoly δ₁ δ₂ δ₃) ^ n).coeff r : ℝ) : ℂ) * T r

theorem polyInterpApprox_eq_query (N l D : ℕ) (P₀ : ℝ[X]) (δ₁ δ₂ δ₃ : ℝ) :
    polyInterpApprox N l D P₀ (cubicOffsetPoly δ₁ δ₂ δ₃) =
      cubicQueryApprox D δ₁ δ₂ δ₃ (fun r => polyExpSum N (l + r) P₀) := by
  rw [polyInterpApprox_cubic_range]
  rfl

theorem cubicQueryApprox_sub_le (D : ℕ) (δ₁ δ₂ δ₃ : ℝ) (T S : ℕ → ℂ) (η : ℝ)
    (h : ∀ r < 3 * D, ‖T r - S r‖ ≤ η) :
    ‖cubicQueryApprox D δ₁ δ₂ δ₃ T - cubicQueryApprox D δ₁ δ₂ δ₃ S‖ ≤
      η * ∑ n ∈ Finset.range D,
        (2 * Real.pi) ^ n / (n.factorial : ℝ) * (|δ₁| + |δ₂| + |δ₃|) ^ n := by
  unfold cubicQueryApprox
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun n hn => ?_)
  have hnD : n < D := Finset.mem_range.mp hn
  rw [← mul_sub, norm_mul]
  have h2pi : ‖2 * (Real.pi : ℂ) * Complex.I‖ = 2 * Real.pi := by
    first
      | simp
      | (have h := norm_twoPiI_real 1; simpa using h)
      | (simp [norm_mul, abs_of_pos Real.pi_pos])
      | (simp [norm_mul, abs_of_pos Real.pi_pos]; ring)
  have hc : ‖(2 * (Real.pi : ℂ) * Complex.I) ^ n / (n.factorial : ℂ)‖ =
      (2 * Real.pi) ^ n / (n.factorial : ℝ) := by
    rw [norm_div, norm_pow, h2pi, Complex.norm_natCast]
  have hη : 0 ≤ η := le_trans (norm_nonneg _) (h 0 (by omega))
  have hin : ‖∑ r ∈ Finset.range (3 * n + 1),
        ((((cubicOffsetPoly δ₁ δ₂ δ₃) ^ n).coeff r : ℝ) : ℂ) * T r -
      ∑ r ∈ Finset.range (3 * n + 1),
        ((((cubicOffsetPoly δ₁ δ₂ δ₃) ^ n).coeff r : ℝ) : ℂ) * S r‖ ≤
      η * (|δ₁| + |δ₂| + |δ₃|) ^ n := by
    rw [← Finset.sum_sub_distrib]
    refine (norm_sum_le _ _).trans ?_
    calc ∑ r ∈ Finset.range (3 * n + 1),
          ‖((((cubicOffsetPoly δ₁ δ₂ δ₃) ^ n).coeff r : ℝ) : ℂ) * T r -
            ((((cubicOffsetPoly δ₁ δ₂ δ₃) ^ n).coeff r : ℝ) : ℂ) * S r‖
        ≤ ∑ r ∈ Finset.range (3 * n + 1),
            η * ‖((cubicOffsetPoly δ₁ δ₂ δ₃) ^ n).coeff r‖ := by
          refine Finset.sum_le_sum fun r hr => ?_
          have hr' := Finset.mem_range.mp hr
          rw [← mul_sub, norm_mul, Complex.norm_real]
          exact (mul_le_mul_of_nonneg_left (h r (by omega)) (norm_nonneg _)).trans
            (le_of_eq (mul_comm _ _))
      _ = η * ∑ r ∈ Finset.range (3 * n + 1),
            ‖((cubicOffsetPoly δ₁ δ₂ δ₃) ^ n).coeff r‖ := by rw [Finset.mul_sum]
      _ ≤ η * (|δ₁| + |δ₂| + |δ₃|) ^ n :=
          mul_le_mul_of_nonneg_left (cubicOffset_pow_l1_le δ₁ δ₂ δ₃ n) hη
  rw [hc]
  exact (mul_le_mul_of_nonneg_left hin (by positivity)).trans (le_of_eq (by ring))

/-- The Taylor weights have total mass at most `2` on a grid cell. -/
theorem cubicQuery_series_le (D : ℕ) (L : ℝ) (hL0 : 0 ≤ L) (hL : 2 * Real.pi * L ≤ 1 / 2) :
    ∑ n ∈ Finset.range D, (2 * Real.pi) ^ n / (n.factorial : ℝ) * L ^ n ≤ 2 := by
  have hx : 0 ≤ 2 * Real.pi * L := mul_nonneg (by positivity) hL0
  have h := Real.sum_le_exp_of_nonneg hx D
  have e : ∀ n ∈ Finset.range D,
      (2 * Real.pi) ^ n / (n.factorial : ℝ) * L ^ n = (2 * Real.pi * L) ^ n / (n.factorial : ℝ) := by
    intro n _
    rw [mul_pow]
    ring
  rw [Finset.sum_congr rfl e]
  refine h.trans ?_
  have h1 : Real.exp (2 * Real.pi * L) ≤ Real.exp (1 / 2) := Real.exp_le_exp.2 hL
  have h2 : Real.exp (1 / 2) ≤ 2 := by
    have hsq : Real.exp (1 / 2) ^ 2 = Real.exp 1 := by
      rw [sq, ← Real.exp_add]
      norm_num
    have he := Real.exp_one_lt_d9
    have hp := Real.exp_pos (1 / 2)
    nlinarith
  linarith

/-- **Query error with stored entries.**  If every stored moment `T r`, `r < 3D`, is within `η` of
the exact grid moment `∑_{k<N} k^{l+r} e(P₀(k))`, and the offset lies in its grid cell
(`|δ_i| N^i ≤ s/2`, `3π s ≤ 1/2`), then the interpolated query is within `2η` plus the
interpolation error `2 N^{l+1} 2^{-D}` of the true sum at the off-grid polynomial. -/
theorem cubicQuery_total_error (N l D : ℕ) (hN : 1 ≤ N) (P₀ : ℝ[X]) (s δ₁ δ₂ δ₃ : ℝ)
    (hs : 3 * Real.pi * s ≤ 1 / 2)
    (h1 : |δ₁| * (N : ℝ) ≤ s / 2) (h2 : |δ₂| * (N : ℝ) ^ 2 ≤ s / 2)
    (h3 : |δ₃| * (N : ℝ) ^ 3 ≤ s / 2)
    (T : ℕ → ℂ) (η : ℝ) (hη : 0 ≤ η)
    (hT : ∀ r < 3 * D, ‖T r - polyExpSum N (l + r) P₀‖ ≤ η) :
    ‖cubicQueryApprox D δ₁ δ₂ δ₃ T - polyExpSum N l (P₀ + cubicOffsetPoly δ₁ δ₂ δ₃)‖ ≤
      2 * η + 2 * (N : ℝ) ^ (l + 1) * (1 / 2) ^ D := by
  have hN' : (1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  have hN2 : (1 : ℝ) ≤ (N : ℝ) ^ 2 := by nlinarith
  have hN3 : (1 : ℝ) ≤ (N : ℝ) ^ 3 := by nlinarith
  have a1 : |δ₁| ≤ s / 2 :=
    (le_mul_of_one_le_right (abs_nonneg _) hN').trans h1
  have a2 : |δ₂| ≤ s / 2 :=
    (le_mul_of_one_le_right (abs_nonneg _) hN2).trans h2
  have a3 : |δ₃| ≤ s / 2 :=
    (le_mul_of_one_le_right (abs_nonneg _) hN3).trans h3
  have hL0 : 0 ≤ |δ₁| + |δ₂| + |δ₃| := by positivity
  have hLle : |δ₁| + |δ₂| + |δ₃| ≤ 3 * s / 2 := by linarith
  have hL : 2 * Real.pi * (|δ₁| + |δ₂| + |δ₃|) ≤ 1 / 2 := by
    have : 2 * Real.pi * (|δ₁| + |δ₂| + |δ₃|) ≤ 2 * Real.pi * (3 * s / 2) :=
      mul_le_mul_of_nonneg_left hLle (by positivity)
    calc 2 * Real.pi * (|δ₁| + |δ₂| + |δ₃|) ≤ 2 * Real.pi * (3 * s / 2) := this
      _ = 3 * Real.pi * s := by ring
      _ ≤ 1 / 2 := hs
  have hser := cubicQuery_series_le D _ hL0 hL
  have hpert := cubicQueryApprox_sub_le D δ₁ δ₂ δ₃ T (fun r => polyExpSum N (l + r) P₀) η hT
  have e1 := polyInterpApprox_eq_query N l D P₀ δ₁ δ₂ δ₃
  have hgrid := polyExpSum_grid_interp_error N l D P₀ s δ₁ δ₂ δ₃ hs h1 h2 h3
  have hq : ‖cubicQueryApprox D δ₁ δ₂ δ₃ (fun r => polyExpSum N (l + r) P₀) -
      polyExpSum N l (P₀ + cubicOffsetPoly δ₁ δ₂ δ₃)‖ ≤ 2 * (N : ℝ) ^ (l + 1) * (1 / 2) ^ D := by
    rw [← e1, norm_sub_rev]
    exact hgrid
  have step := norm_sub_le_norm_sub_add_norm_sub (cubicQueryApprox D δ₁ δ₂ δ₃ T)
    (cubicQueryApprox D δ₁ δ₂ δ₃ (fun r => polyExpSum N (l + r) P₀))
    (polyExpSum N l (P₀ + cubicOffsetPoly δ₁ δ₂ δ₃))
  have hmul : η * ∑ n ∈ Finset.range D,
      (2 * Real.pi) ^ n / (n.factorial : ℝ) * (|δ₁| + |δ₂| + |δ₃|) ^ n ≤ η * 2 :=
    mul_le_mul_of_nonneg_left hser hη
  linarith

end ThreeTen
end DirichletDivisor
