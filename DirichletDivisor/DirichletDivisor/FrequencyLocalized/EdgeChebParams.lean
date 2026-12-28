import DirichletDivisor.FrequencyLocalized.EdgeChebCoeff
import DirichletDivisor.FrequencyLocalized.MordellEdgeDyadicFixed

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

theorem edgeConst_Mq (τ c : ℝ) (hτ4 : τ ≤ 1 / 4) (hc : 0 < c) (hc4 : c ≤ 1 / 4) :
    Real.exp (Real.pi * (2 * τ) * (81 / 64) + 2 * Real.pi * (5 * c / 4) * (9 / 8)) ≤ Real.exp 5 := by
  have hpi2 : Real.pi < 3.15 := Real.pi_lt_d2
  have hpi := Real.pi_gt_three
  apply Real.exp_le_exp.2
  have h1 : Real.pi * (2 * τ) * (81 / 64) ≤ Real.pi * (1 / 2) * (81 / 64) := by
    have := mul_le_mul_of_nonneg_left (by linarith : 2 * τ ≤ 1 / 2) Real.pi_pos.le
    nlinarith
  have h2 : 2 * Real.pi * (5 * c / 4) * (9 / 8) ≤ 2 * Real.pi * (5 * (1 / 4) / 4) * (9 / 8) := by
    have := mul_le_mul_of_nonneg_left hc4 (by positivity : (0 : ℝ) ≤ 2 * Real.pi * (5 / 4) * (9 / 8))
    nlinarith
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
    (hY : 0 < Y) (hYP : Y / Pn ≤ 1)
    (c1 : 12 * (30 + 2 / (u0 + 1 / 2)) * (1 / 2 : ℝ) ^ n ≤ δ / 4)
    (c2 : 2 * n * (1 / 2 : ℝ) ^ p ≤ δ / 4)
    (c3 : 8 * n * (Real.exp (-(Real.pi * Real.sqrt 2 * (3 * (u0 + 1 / 2) / 4) * Y)) /
        (Real.pi * Real.sqrt 2 * (3 * (u0 + 1 / 2) / 4))) ≤ δ / 4)
    (c4 : 96 * n * (Real.exp 5 * (1 / 2 : ℝ) ^ nq * Y) ≤ δ / 4) :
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
    (3 * c / 4) (5 * c / 4) r hY hYP (by positivity) hr2 hrc hlo hhi x ⟨hx0, hxw⟩
  have hθ : ‖mordellTheta⁻¹‖ = 1 := by rw [norm_inv, norm_mordellTheta_one]; simp
  rw [hθ] at hmain
  refine hmain.trans ?_
  have := edgeFinal_arith (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r)))
    (2 * (1 / (2 * Real.pi * (7 * c / 32))))
    (Real.exp (Real.pi * (2 * τ) * (81 / 64) + 2 * Real.pi * (5 * c / 4) * (9 / 8)))
    ((1 / 2 : ℝ) ^ n) ((1 / 2 : ℝ) ^ nq)
    (Real.exp (-(Real.pi * Real.sqrt 2 * (3 * c / 4) * Y)) / (Real.pi * Real.sqrt 2 * (3 * c / 4)))
    Y n δ c (Real.exp 5) ((1 / 2 : ℝ) ^ p) (by positivity) (by positivity) hY.le (Nat.cast_nonneg n)
    (by rw [hr]; exact edgeConst_MP) (edgeConst_ME c hc) (edgeConst_Mq τ c hτ4 hc hc4) c1 c2 c3 c4
  linarith

end ThreeTen
end DirichletDivisor
