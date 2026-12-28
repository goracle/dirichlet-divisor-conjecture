module

public import DirichletDivisor.FrequencyLocalized.EdgeChebCoeff
public import DirichletDivisor.FrequencyLocalized.MordellEdgeDyadicFixed
public import DirichletDivisor.FrequencyLocalized.MordellCentralCheb

@[expose] public section

set_option linter.style.whitespace false

open MeasureTheory Set Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

theorem edgeConst_MP : 8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * (31 / 100))) ≤ 30 := by
  have hpi : (3.14 : ℝ) < Real.pi := Real.pi_gt_d2
  have hs2 : (1.414 : ℝ) < Real.sqrt 2 := by rw [Real.lt_sqrt (by norm_num)]; norm_num
  have hsq0 : 0 < Real.sqrt 2 / 2 - 2 * (31 / 100) := by linarith
  rw [div_le_iff₀ (mul_pos Real.pi_pos hsq0)]
  nlinarith

theorem edgeConst_ME (c : ℝ) (hc : 0 < c) : 2 * (1 / (2 * Real.pi * (7 * c / 32))) ≤ 2 / c := by
  have hpi := Real.pi_gt_three
  have : 2 * (1 / (2 * Real.pi * (7 * c / 32))) = (32 / (7 * Real.pi)) / c := by
    field_simp
  rw [this]
  have h2 : 32 / (7 * Real.pi) ≤ 2 := by
    rw [div_le_iff₀ (by positivity)]; nlinarith
  calc (32 / (7 * Real.pi)) / c ≤ 2 / c := div_le_div_of_nonneg_right h2 hc.le

theorem edgeConst_Mq (τ c : ℝ) (hc : 0 < c) (hσc : 2 * τ ≤ 256 * c ^ 2) (hτ : 0 < τ) :
    Real.exp (Real.pi * (2 * τ) * ((1 / c) ^ 2 * (81 / 64)) + 2 * Real.pi * (5 * c / 4) * ((1 / c) * (9 / 8)))
      ≤ Real.exp 1030 := by
  have hpi2 : Real.pi < 3.15 := Real.pi_lt_d2
  have hpi := Real.pi_gt_three
  apply Real.exp_le_exp.2
  have h1 : 2 * τ * (1 / c) ^ 2 ≤ 256 := by
    rw [one_div, inv_pow, ← div_eq_mul_inv, div_le_iff₀ (by positivity)]
    nlinarith
  have h2 : 2 * Real.pi * (5 * c / 4) * ((1 / c) * (9 / 8)) = Real.pi * (45 / 16) := by
    field_simp; ring
  have h3 : Real.pi * (2 * τ) * ((1 / c) ^ 2 * (81 / 64)) = Real.pi * (2 * τ * (1 / c) ^ 2) * (81 / 64) := by ring
  rw [h2, h3]
  have : Real.pi * (2 * τ * (1 / c) ^ 2) ≤ Real.pi * 256 := mul_le_mul_of_nonneg_left h1 Real.pi_pos.le
  nlinarith

theorem edgeFinal_arith (MP ME Mq A B T Y n δ c e5 P2 : ℝ) (hA : 0 ≤ A) (hB : 0 ≤ B) (hY : 0 ≤ Y) (hn : 0 ≤ n)
    (hMP : MP ≤ 30) (hME : ME ≤ 2 / c) (hMq : Mq ≤ e5)
    (c1 : 12 * (30 + 2 / c) * A ≤ δ / 4) (c2 : 2 * n * P2 ≤ δ / 4)
    (c3 : 8 * n * T ≤ δ / 4) (c4 : 96 * n * (e5 * B * Y) ≤ δ / 4) :
    12 * MP * A + 2 * n * (P2 + (2 * T + 2 * (12 * Mq * B * Y))) +
      (12 * ME * A + 2 * n * (2 * T + 2 * (12 * Mq * B * Y))) ≤ δ := by
  have e1 : 12 * MP * A + 12 * ME * A ≤ δ / 4 := by
    have := mul_le_mul_of_nonneg_right (add_le_add hMP hME) hA
    nlinarith
  have e2 : Mq * B * Y ≤ e5 * B * Y := by
    have := mul_le_mul_of_nonneg_right hMq (mul_nonneg hB hY)
    nlinarith
  have e3 : n * (Mq * B * Y) ≤ n * (e5 * B * Y) := mul_le_mul_of_nonneg_left e2 hn
  nlinarith [e1, e3, c2, c3, c4]

/-- **Dyadic edge window, polylog route, parameters abstract.** In the dyadic cell
(`c = u0 + 1/2 ∈ (0,1/4]`, `|β| w ≤ min(1/20, c/4)`, `σ = 2τ ≤ 1/2`) the explicit coefficients
`edgeChebCoeff` approximate `M₀` within `δ` once four elementary inequalities hold. -/
theorem mordellMoment_edge_dyadic_cheb (τ u0 β w δ : ℝ) (p L n nq Pn : ℕ) (Y : ℝ)
    (hn : 0 < n) (hnq : 0 < nq) (hPn : 0 < Pn) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (hw : 0 < w)
    (hL : 1 ≤ 2 ^ L * (2 * τ)) (hc : 0 < u0 + 1 / 2) (hc4 : u0 + 1 / 2 ≤ 1 / 4)
    (hs : |β| * w ≤ 1 / 20) (hcell : |β| * w ≤ (u0 + 1 / 2) / 4)
    (hσc : 2 * τ ≤ 256 * (u0 + 1 / 2) ^ 2) (hY : 0 < Y) (hYP : Y / Pn ≤ 1 / (u0 + 1 / 2))
    (c1 : 12 * (30 + 2 / (u0 + 1 / 2)) * (1 / 2 : ℝ) ^ n ≤ δ / 4)
    (c2 : 2 * n * (1 / 2 : ℝ) ^ p ≤ δ / 4)
    (c3 : 8 * n * (Real.exp (-(Real.pi * Real.sqrt 2 * (3 * (u0 + 1 / 2) / 4) * Y)) /
        (Real.pi * Real.sqrt 2 * (3 * (u0 + 1 / 2) / 4))) ≤ δ / 4)
    (c4 : 96 * n * (Real.exp 1030 * (1 / 2 : ℝ) ^ nq * Y) ≤ δ / 4) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC (2 * τ) ((u0 + β * x : ℝ) : ℂ) -
        ∑ q ∈ range n, edgeChebCoeff τ u0 β w p L n nq Pn Y q * (x : ℂ) ^ q‖ ≤ δ := by
  intro x hx0 hxw
  set c : ℝ := u0 + 1 / 2 with hcdef
  have hpi := Real.pi_gt_three
  have hpi2 : Real.pi < 3.15 := Real.pi_lt_d2
  have hs2 : (1.414 : ℝ) < Real.sqrt 2 := by rw [Real.lt_sqrt (by norm_num)]; norm_num
  have hs3 : Real.sqrt 2 < 1.415 := by rw [Real.sqrt_lt' (by norm_num)]; norm_num
  have hc0 := mordellC_pos
  have hcge : 1 / 2 ≤ mordellC := mordellC_ge_half
  set r : ℝ := 31 / 100 with hr
  have hr2 : 2 * r < Real.sqrt 2 / 2 := by rw [hr]; linarith
  have hβw : |β| * w ≤ c / 4 := hcell
  have hrc : |u0 + 1 / 2| + 9 / 8 * (|β| * w) ≤ r := by
    rw [abs_of_pos hc]; rw [hr]; nlinarith
  have hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → 3 * c / 4 ≤ u0 + β * w * t + 1 / 2 := by
    intro t h0 h1
    have : |β * w * t| ≤ |β| * w := by
      rw [abs_mul, abs_mul, abs_of_pos hw, abs_of_nonneg h0]
      nlinarith [mul_nonneg (abs_nonneg β) hw.le]
    have := neg_abs_le (β * w * t)
    have e : u0 + β * w * t + 1 / 2 = c + β * w * t := by rw [hcdef]; ring
    rw [e]; linarith
  have hhi : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → u0 + β * w * t + 1 / 2 ≤ 5 * c / 4 := by
    intro t h0 h1
    have : |β * w * t| ≤ |β| * w := by
      rw [abs_mul, abs_mul, abs_of_pos hw, abs_of_nonneg h0]
      nlinarith [mul_nonneg (abs_nonneg β) hw.le]
    have := le_abs_self (β * w * t)
    have e : u0 + β * w * t + 1 / 2 = c + β * w * t := by rw [hcdef]; ring
    rw [e]; linarith
  -- singular-part bound on the ellipse
  have hκ : 0 < 7 * c / 32 := by positivity
  have hMbd : ∀ t : ℂ, ‖t‖ ≤ 9 / 8 → ‖edgeEZ (2 * τ) (((u0 + 1 / 2 : ℝ) : ℂ) + ((β * w : ℝ) : ℂ) * t)‖ ≤
      2 * (1 / (2 * Real.pi * (7 * c / 32))) := by
    intro t ht
    refine norm_edgeEZ_le_re (2 * τ) (by linarith) _ (7 * c / 32) hκ ?_
    have hre : ((((u0 + 1 / 2 : ℝ) : ℂ) + ((β * w : ℝ) : ℂ) * t) * mordellTheta).re =
        mordellC * ((c + β * w * t.re) - (β * w * t.im)) := by
      rw [Complex.mul_re, Complex.add_re, Complex.add_im, Complex.mul_re, Complex.mul_im]
      simp [mordellTheta_re, mordellTheta_im, hcdef]
      ring
    rw [hre]
    have h1 : |t.re| ≤ 9 / 8 := (Complex.abs_re_le_norm t).trans ht
    have h2 : |t.im| ≤ 9 / 8 := (Complex.abs_im_le_norm t).trans ht
    have h3 : |β * w * t.re - β * w * t.im| ≤ c / 4 * (9 / 4) := by
      have : |β * w * t.re - β * w * t.im| = |β| * w * |t.re - t.im| := by
        rw [← mul_sub, abs_mul, abs_mul, abs_of_pos hw]
      rw [this]
      have : |t.re - t.im| ≤ 9 / 4 := by
        have := abs_sub t.re t.im; linarith
      calc |β| * w * |t.re - t.im| ≤ (c / 4) * (9 / 4) :=
            mul_le_mul hβw this (abs_nonneg _) (by positivity)
        _ = _ := by ring
    have h4 : c - c / 4 * (9 / 4) ≤ (c + β * w * t.re) - (β * w * t.im) := by
      have := neg_abs_le (β * w * t.re - β * w * t.im)
      linarith
    have h5 : 0 ≤ c - c / 4 * (9 / 4) := by nlinarith
    calc 7 * c / 32 ≤ (1 / 2) * (c - c / 4 * (9 / 4)) := by nlinarith
      _ ≤ mordellC * (c - c / 4 * (9 / 4)) := mul_le_mul_of_nonneg_right hcge h5
      _ ≤ _ := mul_le_mul_of_nonneg_left h4 hc0.le
  have hM0 : 0 ≤ 2 * (1 / (2 * Real.pi * (7 * c / 32))) := by positivity
  have hmain := mordellMoment_edgeCheb_gen τ u0 β w p L n nq Pn _ hM0 hMbd hn hnq hPn hτ hτ4 hw hL Y
    (3 * c / 4) (5 * c / 4) r hY (1 / c) (by positivity) hYP (by positivity) hr2 hrc hlo hhi x ⟨hx0, hxw⟩
  have hθ : ‖mordellTheta⁻¹‖ = 1 := by rw [norm_inv, norm_mordellTheta_one]; simp
  rw [hθ] at hmain
  refine hmain.trans ?_
  have := edgeFinal_arith (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r)))
    (2 * (1 / (2 * Real.pi * (7 * c / 32))))
    (Real.exp (Real.pi * (2 * τ) * ((1 / c) ^ 2 * (81 / 64)) + 2 * Real.pi * (5 * c / 4) * ((1 / c) * (9 / 8))))
    ((1 / 2 : ℝ) ^ n) ((1 / 2 : ℝ) ^ nq)
    (Real.exp (-(Real.pi * Real.sqrt 2 * (3 * c / 4) * Y)) / (Real.pi * Real.sqrt 2 * (3 * c / 4)))
    Y n δ c (Real.exp 1030) ((1 / 2 : ℝ) ^ p) (by positivity) (by positivity) hY.le (Nat.cast_nonneg n)
    (by rw [hr]; exact edgeConst_MP) (edgeConst_ME c hc) (edgeConst_Mq τ c hc hσc hτ) c1 c2 c3 c4
  linarith

theorem edgeSum_arith (MP ME E T Y n δ c e5 B P2 Ln L2 : ℝ) (hδ : 0 < δ) (hn : 0 < n) (hY : 0 ≤ Y)
    (hB : 0 ≤ B) (hT : 0 ≤ T) (hE : 0 ≤ E) (hLn : 0 ≤ Ln) (hL2 : 0 ≤ L2) (hP : 0 ≤ P2) (he5 : 0 ≤ e5)
    (hMP : MP ≤ 30) (hME : ME ≤ 2 / c) (hMq : E ≤ e5)
    (c2 : 2 * n * P2 ≤ δ / 4) (c3 : 8 * n * T ≤ δ / 4) (c4 : 96 * n * (e5 * B * Y) ≤ δ / 4)
    (hn1 : 1 ≤ n) :
    (15 * MP * L2 + 3 * (P2 + 1 * (2 * T + 2 * (12 * E * B * Y))) * Ln) +
      (15 * ME * L2 + 3 * (2 * T + 2 * (12 * E * B * Y)) * Ln) ≤
    15 * (30 + 2 / c) * L2 + 2 * δ * Ln := by
  have hT1 : T ≤ δ / (32 * n) := by
    rw [le_div_iff₀ (by positivity)]; nlinarith
  have hEY : 12 * E * B * Y ≤ δ / (32 * n) := by
    have h1 : E * B * Y ≤ e5 * B * Y := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hMq hB) hY
    rw [le_div_iff₀ (by positivity)]; nlinarith
  have hP1 : P2 ≤ δ / (8 * n) := by
    rw [le_div_iff₀ (by positivity)]; nlinarith
  have h8 : δ / (8 * n) ≤ δ / 8 := by
    apply div_le_div_of_nonneg_left hδ.le (by norm_num); nlinarith
  have e32 : δ / (32 * n) = δ / (8 * n) / 4 := by field_simp; ring
  have hQ : 2 * T + 2 * (12 * E * B * Y) ≤ δ / 8 := by nlinarith
  have hfac : 3 * (P2 + 1 * (2 * T + 2 * (12 * E * B * Y))) + 3 * (2 * T + 2 * (12 * E * B * Y)) ≤ 2 * δ := by
    nlinarith
  have hMs : 15 * MP * L2 + 15 * ME * L2 ≤ 15 * (30 + 2 / c) * L2 := by
    have := mul_le_mul_of_nonneg_right (add_le_add hMP hME) hL2
    nlinarith
  nlinarith [mul_le_mul_of_nonneg_right hfac hLn]

/-- **Size of the dyadic-cell Chebyshev edge coefficients**: `∑ ‖coef q‖ x^q ≤ 15(30+2/c)(λ/2)^n + 2δ λ^n`. -/
theorem sum_edgeChebCoeff_dyadic (τ u0 β w δ : ℝ) (p L n nq Pn : ℕ) (Y : ℝ)
    (hn : 0 < n) (hnq : 0 < nq) (hPn : 0 < Pn) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (hw : 0 < w)
    (hL : 1 ≤ 2 ^ L * (2 * τ)) (hc : 0 < u0 + 1 / 2) (hc4 : u0 + 1 / 2 ≤ 1 / 4)
    (hs : |β| * w ≤ 1 / 20) (hcell : |β| * w ≤ (u0 + 1 / 2) / 4)
    (hσc : 2 * τ ≤ 256 * (u0 + 1 / 2) ^ 2) (hY : 0 < Y) (hYP : Y / Pn ≤ 1 / (u0 + 1 / 2)) (hδ : 0 < δ)
    (c2 : 2 * n * (1 / 2 : ℝ) ^ p ≤ δ / 4)
    (c3 : 8 * n * (Real.exp (-(Real.pi * Real.sqrt 2 * (3 * (u0 + 1 / 2) / 4) * Y)) /
        (Real.pi * Real.sqrt 2 * (3 * (u0 + 1 / 2) / 4))) ≤ δ / 4)
    (c4 : 96 * n * (Real.exp 1030 * (1 / 2 : ℝ) ^ nq * Y) ≤ δ / 4)
    (x : ℝ) (hx0 : 0 ≤ x) (hxw : x ≤ w) :
    ∑ q ∈ range n, ‖edgeChebCoeff τ u0 β w p L n nq Pn Y q‖ * x ^ q ≤
      15 * (30 + 2 / (u0 + 1 / 2)) * (lam / 2) ^ n + 2 * δ * lam ^ n := by
  set c : ℝ := u0 + 1 / 2 with hcdef
  have hpi := Real.pi_gt_three
  have hpi2 : Real.pi < 3.15 := Real.pi_lt_d2
  have hs2 : (1.414 : ℝ) < Real.sqrt 2 := by rw [Real.lt_sqrt (by norm_num)]; norm_num
  have hs3 : Real.sqrt 2 < 1.415 := by rw [Real.sqrt_lt' (by norm_num)]; norm_num
  have hc0 := mordellC_pos
  have hcge : 1 / 2 ≤ mordellC := mordellC_ge_half
  set r : ℝ := 31 / 100 with hr
  have hr2 : 2 * r < Real.sqrt 2 / 2 := by rw [hr]; linarith
  have hβw : |β| * w ≤ c / 4 := hcell
  have hrc : |u0 + 1 / 2| + 9 / 8 * (|β| * w) ≤ r := by
    rw [abs_of_pos hc]; rw [hr]; nlinarith
  have hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → 3 * c / 4 ≤ u0 + β * w * t + 1 / 2 := by
    intro t h0 h1
    have : |β * w * t| ≤ |β| * w := by
      rw [abs_mul, abs_mul, abs_of_pos hw, abs_of_nonneg h0]
      nlinarith [mul_nonneg (abs_nonneg β) hw.le]
    have := neg_abs_le (β * w * t)
    have e : u0 + β * w * t + 1 / 2 = c + β * w * t := by rw [hcdef]; ring
    rw [e]; linarith
  have hhi : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → u0 + β * w * t + 1 / 2 ≤ 5 * c / 4 := by
    intro t h0 h1
    have : |β * w * t| ≤ |β| * w := by
      rw [abs_mul, abs_mul, abs_of_pos hw, abs_of_nonneg h0]
      nlinarith [mul_nonneg (abs_nonneg β) hw.le]
    have := le_abs_self (β * w * t)
    have e : u0 + β * w * t + 1 / 2 = c + β * w * t := by rw [hcdef]; ring
    rw [e]; linarith
  -- singular-part bound on the ellipse
  have hκ : 0 < 7 * c / 32 := by positivity
  have hMbd : ∀ t : ℂ, ‖t‖ ≤ 9 / 8 → ‖edgeEZ (2 * τ) (((u0 + 1 / 2 : ℝ) : ℂ) + ((β * w : ℝ) : ℂ) * t)‖ ≤
      2 * (1 / (2 * Real.pi * (7 * c / 32))) := by
    intro t ht
    refine norm_edgeEZ_le_re (2 * τ) (by linarith) _ (7 * c / 32) hκ ?_
    have hre : ((((u0 + 1 / 2 : ℝ) : ℂ) + ((β * w : ℝ) : ℂ) * t) * mordellTheta).re =
        mordellC * ((c + β * w * t.re) - (β * w * t.im)) := by
      rw [Complex.mul_re, Complex.add_re, Complex.add_im, Complex.mul_re, Complex.mul_im]
      simp [mordellTheta_re, mordellTheta_im, hcdef]
      ring
    rw [hre]
    have h1 : |t.re| ≤ 9 / 8 := (Complex.abs_re_le_norm t).trans ht
    have h2 : |t.im| ≤ 9 / 8 := (Complex.abs_im_le_norm t).trans ht
    have h3 : |β * w * t.re - β * w * t.im| ≤ c / 4 * (9 / 4) := by
      have : |β * w * t.re - β * w * t.im| = |β| * w * |t.re - t.im| := by
        rw [← mul_sub, abs_mul, abs_mul, abs_of_pos hw]
      rw [this]
      have : |t.re - t.im| ≤ 9 / 4 := by
        have := abs_sub t.re t.im; linarith
      calc |β| * w * |t.re - t.im| ≤ (c / 4) * (9 / 4) :=
            mul_le_mul hβw this (abs_nonneg _) (by positivity)
        _ = _ := by ring
    have h4 : c - c / 4 * (9 / 4) ≤ (c + β * w * t.re) - (β * w * t.im) := by
      have := neg_abs_le (β * w * t.re - β * w * t.im)
      linarith
    have h5 : 0 ≤ c - c / 4 * (9 / 4) := by nlinarith
    calc 7 * c / 32 ≤ (1 / 2) * (c - c / 4 * (9 / 4)) := by nlinarith
      _ ≤ mordellC * (c - c / 4 * (9 / 4)) := mul_le_mul_of_nonneg_right hcge h5
      _ ≤ _ := mul_le_mul_of_nonneg_left h4 hc0.le
  have hM0 : 0 ≤ 2 * (1 / (2 * Real.pi * (7 * c / 32))) := by positivity
  have hmain := sum_edgeChebCoeff_le_gen τ u0 β w p L n nq Pn _ hM0 hMbd hn hnq hPn hτ hτ4 hw hL Y
    (3 * c / 4) (5 * c / 4) r hY (1 / c) (by positivity) hYP (by positivity) hr2 hrc hlo hhi x hx0 hxw
  have hθ : ‖mordellTheta⁻¹‖ = 1 := by rw [norm_inv, norm_mordellTheta_one]; simp
  rw [hθ] at hmain
  refine hmain.trans ?_
  exact edgeSum_arith (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) (2 * (1 / (2 * Real.pi * (7 * c / 32))))
    (Real.exp (Real.pi * (2 * τ) * ((1 / c) ^ 2 * (81 / 64)) + 2 * Real.pi * (5 * c / 4) * ((1 / c) * (9 / 8))))
    (Real.exp (-(Real.pi * Real.sqrt 2 * (3 * c / 4) * Y)) / (Real.pi * Real.sqrt 2 * (3 * c / 4)))
    Y n δ c (Real.exp 1030) ((1 / 2 : ℝ) ^ nq) ((1 / 2 : ℝ) ^ p) (lam ^ n) ((lam / 2) ^ n)
    hδ (by exact_mod_cast hn) hY.le (by positivity) (by positivity) (by positivity)
    (pow_nonneg lam_pos.le n) (pow_nonneg (by have := lam_pos; positivity) n) (by positivity) (Real.exp_pos 1030).le
    (by rw [hr]; exact edgeConst_MP) (edgeConst_ME c hc) (edgeConst_Mq τ c hc hσc hτ) c2 c3 c4
    (by exact_mod_cast hn)

/-- Number of bits `k` with `(1/2)^k ≤ ε`. -/
noncomputable def bitsFor (ε : ℝ) : ℕ := ⌈Real.logb 2 (1 / ε)⌉₊

theorem half_pow_bitsFor_le (ε : ℝ) (hε : 0 < ε) : (1 / 2 : ℝ) ^ bitsFor ε ≤ ε := by
  unfold bitsFor
  have hpos : 0 < 1 / ε := by positivity
  have h2 := Nat.le_ceil (Real.logb 2 (1 / ε))
  have h3 : 1 / ε ≤ 2 ^ (⌈Real.logb 2 (1 / ε)⌉₊) := by
    calc 1 / ε = 2 ^ (Real.logb 2 (1 / ε)) := (Real.rpow_logb (by norm_num) (by norm_num) hpos).symm
      _ ≤ 2 ^ ((⌈Real.logb 2 (1 / ε)⌉₊ : ℕ) : ℝ) := Real.rpow_le_rpow_of_exponent_le (by norm_num) h2
      _ = _ := by rw [Real.rpow_natCast]
  rw [one_div_pow, one_div]
  have h4 : (0 : ℝ) < 2 ^ ⌈Real.logb 2 (1 / ε)⌉₊ := by positivity
  rw [inv_le_comm₀ h4 hε]
  rw [one_div] at h3
  simpa only [one_div] using h3

/-- Parameters of the dyadic edge window (`c = u0 + 1/2`). -/
noncomputable def edgeCn (c δ : ℝ) : ℕ := bitsFor (δ / (48 * (30 + 2 / c))) + 1
noncomputable def edgeCp (c δ : ℝ) : ℕ := bitsFor (δ / (8 * (edgeCn c δ : ℝ)))
noncomputable def edgeCkap (c : ℝ) : ℝ := Real.pi * Real.sqrt 2 * (3 * c / 4)
noncomputable def edgeCY (c δ : ℝ) : ℝ :=
  max 1 (Real.log (32 * (edgeCn c δ : ℝ) / (edgeCkap c * δ)) / edgeCkap c)
noncomputable def edgeCPn (c δ : ℝ) : ℕ := ⌈edgeCY c δ * c⌉₊
noncomputable def edgeCnq (c δ : ℝ) : ℕ :=
  bitsFor (δ / (384 * (edgeCn c δ : ℝ) * Real.exp 1030 * edgeCY c δ)) + 1

theorem edgeCn_pos (c δ : ℝ) : 0 < edgeCn c δ := by unfold edgeCn; omega
theorem edgeCnq_pos (c δ : ℝ) : 0 < edgeCnq c δ := by unfold edgeCnq; omega
theorem one_le_edgeCY (c δ : ℝ) : 1 ≤ edgeCY c δ := le_max_left _ _
theorem edgeCPn_pos (c δ : ℝ) (hc : 0 < c) : 0 < edgeCPn c δ := by
  unfold edgeCPn
  exact Nat.ceil_pos.2 (mul_pos (lt_of_lt_of_le one_pos (one_le_edgeCY c δ)) hc)
theorem edgeCY_div_le (c δ : ℝ) (hc : 0 < c) : edgeCY c δ / (edgeCPn c δ : ℝ) ≤ 1 / c := by
  have hp : (0 : ℝ) < edgeCPn c δ := by exact_mod_cast edgeCPn_pos c δ hc
  rw [div_le_iff₀ hp, one_div, inv_mul_eq_div, le_div_iff₀ hc]
  have := Nat.le_ceil (edgeCY c δ * c)
  unfold edgeCPn at hp ⊢
  linarith

/-- **Dyadic edge window with concrete polylog parameters.** -/
theorem edgeC_spec (c δ : ℝ) (hc : 0 < c) (hδ : 0 < δ) :
    12 * (30 + 2 / c) * (1 / 2 : ℝ) ^ edgeCn c δ ≤ δ / 4 ∧
    2 * (edgeCn c δ : ℝ) * (1 / 2 : ℝ) ^ edgeCp c δ ≤ δ / 4 ∧
    8 * (edgeCn c δ : ℝ) * (Real.exp (-(Real.pi * Real.sqrt 2 * (3 * c / 4) * edgeCY c δ)) /
        (Real.pi * Real.sqrt 2 * (3 * c / 4))) ≤ δ / 4 ∧
    96 * (edgeCn c δ : ℝ) * (Real.exp 1030 * (1 / 2 : ℝ) ^ edgeCnq c δ * edgeCY c δ) ≤ δ / 4 := by
  have hn := edgeCn_pos c δ
  have hnr : (0 : ℝ) < edgeCn c δ := by exact_mod_cast hn
  have hY1 := one_le_edgeCY c δ
  have hYpos : 0 < edgeCY c δ := lt_of_lt_of_le one_pos hY1
  have hK : 0 < 30 + 2 / c := by positivity
  have hpi := Real.pi_gt_three
  have hs2 : (1.414 : ℝ) < Real.sqrt 2 := by rw [Real.lt_sqrt (by norm_num)]; norm_num
  have hκ : 0 < edgeCkap c := by unfold edgeCkap; positivity
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- c1
    have h1 := half_pow_bitsFor_le (δ / (48 * (30 + 2 / c))) (by positivity)
    have h2 : (1 / 2 : ℝ) ^ edgeCn c δ ≤ (1 / 2 : ℝ) ^ bitsFor (δ / (48 * (30 + 2 / c))) :=
      pow_le_pow_of_le_one (by norm_num) (by norm_num) (Nat.le_succ _)
    have h3 := h2.trans h1
    calc 12 * (30 + 2 / c) * (1 / 2 : ℝ) ^ edgeCn c δ ≤ 12 * (30 + 2 / c) * (δ / (48 * (30 + 2 / c))) :=
          mul_le_mul_of_nonneg_left h3 (by positivity)
      _ = δ / 4 := by field_simp; ring
  · -- c2
    have h1 := half_pow_bitsFor_le (δ / (8 * (edgeCn c δ : ℝ))) (by positivity)
    calc 2 * (edgeCn c δ : ℝ) * (1 / 2 : ℝ) ^ edgeCp c δ ≤ 2 * (edgeCn c δ : ℝ) * (δ / (8 * (edgeCn c δ : ℝ))) :=
          mul_le_mul_of_nonneg_left h1 (by positivity)
      _ = δ / 4 := by field_simp; ring
  · -- c3
    have hY : Real.log (32 * (edgeCn c δ : ℝ) / (edgeCkap c * δ)) / edgeCkap c ≤ edgeCY c δ := le_max_right _ _
    have hlog : Real.log (32 * (edgeCn c δ : ℝ) / (edgeCkap c * δ)) ≤ edgeCkap c * edgeCY c δ := by
      rw [div_le_iff₀ hκ] at hY; linarith
    have hexp : Real.exp (-(edgeCkap c * edgeCY c δ)) ≤ edgeCkap c * δ / (32 * (edgeCn c δ : ℝ)) := by
      have harg : 0 < 32 * (edgeCn c δ : ℝ) / (edgeCkap c * δ) := by positivity
      calc Real.exp (-(edgeCkap c * edgeCY c δ)) ≤ Real.exp (-Real.log (32 * (edgeCn c δ : ℝ) / (edgeCkap c * δ))) :=
            Real.exp_le_exp.2 (by linarith)
        _ = edgeCkap c * δ / (32 * (edgeCn c δ : ℝ)) := by
            rw [Real.exp_neg, Real.exp_log harg]; field_simp
    have e : Real.pi * Real.sqrt 2 * (3 * c / 4) = edgeCkap c := rfl
    rw [e]
    have e2 : -(edgeCkap c * edgeCY c δ) = -(Real.pi * Real.sqrt 2 * (3 * c / 4) * edgeCY c δ) := rfl
    rw [e2] at hexp
    calc 8 * (edgeCn c δ : ℝ) * (Real.exp (-(edgeCkap c * edgeCY c δ)) / edgeCkap c) ≤
        8 * (edgeCn c δ : ℝ) * ((edgeCkap c * δ / (32 * (edgeCn c δ : ℝ))) / edgeCkap c) := by
          rw [e2]
          exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right hexp hκ.le) (by positivity)
      _ = δ / 4 := by field_simp; ring
  · -- c4
    have h1 := half_pow_bitsFor_le (δ / (384 * (edgeCn c δ : ℝ) * Real.exp 1030 * edgeCY c δ)) (by positivity)
    have h2 : (1 / 2 : ℝ) ^ edgeCnq c δ ≤ (1 / 2 : ℝ) ^ bitsFor (δ / (384 * (edgeCn c δ : ℝ) * Real.exp 1030 * edgeCY c δ)) :=
      pow_le_pow_of_le_one (by norm_num) (by norm_num) (Nat.le_succ _)
    have h3 := h2.trans h1
    have hE : 0 < Real.exp 1030 := Real.exp_pos 1030
    calc 96 * (edgeCn c δ : ℝ) * (Real.exp 1030 * (1 / 2 : ℝ) ^ edgeCnq c δ * edgeCY c δ)
        ≤ 96 * (edgeCn c δ : ℝ) * (Real.exp 1030 * (δ / (384 * (edgeCn c δ : ℝ) * Real.exp 1030 * edgeCY c δ)) * edgeCY c δ) := by
          apply mul_le_mul_of_nonneg_left _ (by positivity)
          exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h3 hE.le) hYpos.le
      _ = δ / 4 := by field_simp; ring


theorem mordellMoment_edge_dyadic_cheb_fixed (τ u0 β w δ : ℝ) (hδ : 0 < δ)
    (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (hw : 0 < w) (hc : 0 < u0 + 1 / 2) (hc4 : u0 + 1 / 2 ≤ 1 / 4)
    (hs : |β| * w ≤ 1 / 20) (hcell : |β| * w ≤ (u0 + 1 / 2) / 4)
    (hσc : 2 * τ ≤ 256 * (u0 + 1 / 2) ^ 2) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC (2 * τ) ((u0 + β * x : ℝ) : ℂ) -
        ∑ q ∈ range (edgeCn (u0 + 1 / 2) δ),
          edgeChebCoeff τ u0 β w (edgeCp (u0 + 1 / 2) δ) (chebL τ) (edgeCn (u0 + 1 / 2) δ)
            (edgeCnq (u0 + 1 / 2) δ) (edgeCPn (u0 + 1 / 2) δ) (edgeCY (u0 + 1 / 2) δ) q * (x : ℂ) ^ q‖ ≤ δ := by
  set c : ℝ := u0 + 1 / 2 with hcdef
  have hn := edgeCn_pos c δ
  have hnr : (0 : ℝ) < edgeCn c δ := by exact_mod_cast hn
  have hY1 := one_le_edgeCY c δ
  have hYpos : 0 < edgeCY c δ := lt_of_lt_of_le one_pos hY1
  have hK : 0 < 30 + 2 / c := by positivity
  have hpi := Real.pi_gt_three
  have hs2 : (1.414 : ℝ) < Real.sqrt 2 := by rw [Real.lt_sqrt (by norm_num)]; norm_num
  have hκ : 0 < edgeCkap c := by unfold edgeCkap; positivity
  refine mordellMoment_edge_dyadic_cheb τ u0 β w δ (edgeCp c δ) (chebL τ) (edgeCn c δ) (edgeCnq c δ)
    (edgeCPn c δ) (edgeCY c δ) hn (edgeCnq_pos c δ) (edgeCPn_pos c δ hc) hτ hτ4 hw (chebL_spec τ hτ) hc hc4 hs hcell hσc
    hYpos (edgeCY_div_le c δ hc) (edgeC_spec c δ hc hδ).1 (edgeC_spec c δ hc hδ).2.1
    (edgeC_spec c δ hc hδ).2.2.1 (edgeC_spec c δ hc hδ).2.2.2

/-- Size of the dyadic-cell Chebyshev coefficients with the concrete parameters. -/
theorem sum_edgeChebCoeff_dyadic_fixed (τ u0 β w δ : ℝ) (hδ : 0 < δ)
    (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (hw : 0 < w) (hc : 0 < u0 + 1 / 2) (hc4 : u0 + 1 / 2 ≤ 1 / 4)
    (hs : |β| * w ≤ 1 / 20) (hcell : |β| * w ≤ (u0 + 1 / 2) / 4)
    (hσc : 2 * τ ≤ 256 * (u0 + 1 / 2) ^ 2) (x : ℝ) (hx0 : 0 ≤ x) (hxw : x ≤ w) :
    ∑ q ∈ range (edgeCn (u0 + 1 / 2) δ),
      ‖edgeChebCoeff τ u0 β w (edgeCp (u0 + 1 / 2) δ) (chebL τ) (edgeCn (u0 + 1 / 2) δ)
        (edgeCnq (u0 + 1 / 2) δ) (edgeCPn (u0 + 1 / 2) δ) (edgeCY (u0 + 1 / 2) δ) q‖ * x ^ q ≤
      15 * (30 + 2 / (u0 + 1 / 2)) * (lam / 2) ^ edgeCn (u0 + 1 / 2) δ + 2 * δ * lam ^ edgeCn (u0 + 1 / 2) δ := by
  have hspec := edgeC_spec (u0 + 1 / 2) δ hc hδ
  exact sum_edgeChebCoeff_dyadic τ u0 β w δ _ _ _ _ _ _ (edgeCn_pos _ δ) (edgeCnq_pos _ δ) (edgeCPn_pos _ δ hc) hτ hτ4 hw
    (chebL_spec τ hτ) hc hc4 hs hcell hσc (lt_of_lt_of_le one_pos (one_le_edgeCY _ δ)) (edgeCY_div_le _ δ hc) hδ
    hspec.2.1 hspec.2.2.1 hspec.2.2.2 x hx0 hxw

end ThreeTen
end DirichletDivisor
