module

public import DirichletDivisor.FrequencyLocalized.MordellEdgeCoefSum
public import DirichletDivisor.FrequencyLocalized.GaussHalfMoment
public import DirichletDivisor.FrequencyLocalized.RiemannSumError

@[expose] public section

set_option linter.style.whitespace false

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem pole_int_sum_le (σ s : ℝ) (n : ℕ) (hσ : 0 < σ) (hs : 0 ≤ s) (hsa : s ≤ Real.sqrt σ / 8) :
    ∑ k ∈ range n, ∫ y in Set.Ioi (0 : ℝ), ((2 * Real.pi * s) ^ k / (k.factorial : ℝ)) *
        (y ^ k * Real.exp (-(Real.pi * σ * y ^ 2))) ≤ 3 / (2 * Real.sqrt σ) := by
  have hsq : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hb : 0 < Real.pi * σ := by positivity
  set c0 : ℝ := 2 * Real.pi * s ^ 2 / σ with hc0
  have hc0le : c0 ≤ 1 / 2 := by
    have : s ^ 2 ≤ σ / 64 := by
      have h1 : s ^ 2 ≤ (Real.sqrt σ / 8) ^ 2 := pow_le_pow_left₀ hs hsa 2
      rw [div_pow, Real.sq_sqrt hσ.le] at h1; linarith
    rw [hc0, div_le_iff₀ hσ]
    nlinarith [Real.pi_lt_four, Real.pi_pos]
  have hint : ∀ k ∈ range n, MeasureTheory.IntegrableOn (fun y : ℝ => ((2 * Real.pi * s) ^ k / (k.factorial : ℝ)) *
        (y ^ k * Real.exp (-(Real.pi * σ * y ^ 2)))) (Set.Ioi 0) := fun k _ =>
    (integrableOn_pow_gauss (Real.pi * σ) hb k).const_mul _
  rw [← MeasureTheory.integral_finsetSum _ hint]
  have hg : MeasureTheory.IntegrableOn (fun y : ℝ => Real.exp c0 * Real.exp (-(Real.pi * σ / 2 * y ^ 2)))
      (Set.Ioi 0) := by
    have := (integrableOn_pow_gauss (Real.pi * σ / 2) (by positivity) 0).const_mul (Real.exp c0)
    simpa [MeasureTheory.IntegrableOn] using this
  have hmono : ∫ y in Set.Ioi (0 : ℝ), ∑ k ∈ range n, ((2 * Real.pi * s) ^ k / (k.factorial : ℝ)) *
        (y ^ k * Real.exp (-(Real.pi * σ * y ^ 2))) ≤
      ∫ y in Set.Ioi (0 : ℝ), Real.exp c0 * Real.exp (-(Real.pi * σ / 2 * y ^ 2)) := by
    refine MeasureTheory.setIntegral_mono_on (MeasureTheory.integrable_finsetSum _ hint) hg
      measurableSet_Ioi (fun y hy => ?_)
    have hy0 : 0 ≤ y := le_of_lt hy
    have h1 : ∑ k ∈ range n, ((2 * Real.pi * s) ^ k / (k.factorial : ℝ)) *
        (y ^ k * Real.exp (-(Real.pi * σ * y ^ 2))) =
        (∑ k ∈ range n, (2 * Real.pi * s * y) ^ k / (k.factorial : ℝ)) * Real.exp (-(Real.pi * σ * y ^ 2)) := by
      rw [Finset.sum_mul]; refine Finset.sum_congr rfl (fun k _ => ?_)
      rw [mul_pow]; ring
    rw [h1]
    have h2 := Real.sum_le_exp_of_nonneg (x := 2 * Real.pi * s * y) (by positivity) n
    have h3 : Real.exp (2 * Real.pi * s * y) * Real.exp (-(Real.pi * σ * y ^ 2)) ≤
        Real.exp c0 * Real.exp (-(Real.pi * σ / 2 * y ^ 2)) := by
      rw [← Real.exp_add, ← Real.exp_add]
      apply Real.exp_le_exp.2
      have : 0 ≤ Real.pi / (2 * σ) * (2 * s - σ * y) ^ 2 := by positivity
      have e : Real.pi / (2 * σ) * (2 * s - σ * y) ^ 2 = c0 - 2 * Real.pi * s * y + Real.pi * σ / 2 * y ^ 2 := by
        rw [hc0]; field_simp; ring
      linarith
    exact (mul_le_mul_of_nonneg_right h2 (Real.exp_pos _).le).trans h3
  have hG : ∫ y in Set.Ioi (0 : ℝ), Real.exp c0 * Real.exp (-(Real.pi * σ / 2 * y ^ 2)) =
      Real.exp c0 * (Real.sqrt (Real.pi / (Real.pi * σ / 2)) / 2) := by
    rw [MeasureTheory.integral_const_mul]
    simp only [← neg_mul]
    rw [integral_gaussian_Ioi]
  have hr : Real.sqrt (Real.pi / (Real.pi * σ / 2)) = Real.sqrt 2 / Real.sqrt σ := by
    rw [show Real.pi / (Real.pi * σ / 2) = 2 / σ by field_simp, Real.sqrt_div (by norm_num)]
  have he : Real.exp c0 ≤ 2 := by
    have h1 : Real.exp c0 ≤ Real.exp (1 / 2) := Real.exp_le_exp.2 hc0le
    have h2 : Real.exp (1 / 2) ^ 2 = Real.exp 1 := by rw [← Real.exp_nat_mul]; norm_num
    have h3 := Real.exp_one_lt_d9
    have : Real.exp (1 / 2) ≤ 2 := by nlinarith [Real.exp_pos (1 / 2)]
    linarith
  have h2 : Real.sqrt 2 ≤ 3 / 2 := by
    rw [Real.sqrt_le_left (by norm_num)]; norm_num
  rw [hG, hr] at hmono
  have hfin : Real.exp c0 * (Real.sqrt 2 / Real.sqrt σ / 2) ≤ 3 / (2 * Real.sqrt σ) := by
    have h3 : Real.exp c0 * Real.sqrt 2 ≤ 3 := by nlinarith [Real.exp_pos c0, Real.sqrt_nonneg 2]
    calc Real.exp c0 * (Real.sqrt 2 / Real.sqrt σ / 2) = (Real.exp c0 * Real.sqrt 2) / (2 * Real.sqrt σ) := by
          field_simp
      _ ≤ 3 / (2 * Real.sqrt σ) := div_le_div_of_nonneg_right h3 (by positivity)
  exact hmono.trans hfin

/-- **Pole-cell Taylor series of `e_0`** (`e_0(σ,s) = ∑ E_m(σ,0) s^m`). -/
theorem edgeE0_hasSum (σ s : ℝ) (hσ : 0 < σ) (hs : 0 ≤ s) (hsa : s ≤ Real.sqrt σ / 8) :
    HasSum (fun m : ℕ => edgeEcoef σ 0 m * ((s : ℂ) ^ m)) (edgeEcoef σ s 0) := by
  set F : ℕ → ℝ → ℂ := fun m y => ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ m /
    (m.factorial : ℂ)) * mordellNum σ 0 y * ((s : ℂ) ^ m) with hF
  have hb : 0 < Real.pi * σ := by positivity
  have hnorm : ∀ m : ℕ, ∀ y ∈ Set.Ioi (0 : ℝ), ‖F m y‖ ≤ ((2 * Real.pi * s) ^ m / (m.factorial : ℝ)) *
      (y ^ m * Real.exp (-(Real.pi * σ * y ^ 2))) := by
    intro m y hy
    have hy0 : 0 < y := hy
    rw [hF]; simp only []
    rw [norm_mul, norm_mul, norm_div, norm_pow, norm_neg, norm_mul, norm_mul, norm_mordellTheta_one, norm_pow]
    simp only [mul_one, Complex.norm_natCast, Complex.norm_real, Real.norm_eq_abs]
    have h2 : ‖(2 : ℂ) * (Real.pi : ℂ)‖ = 2 * Real.pi := by
      rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos Real.pi_pos]; simp
    have hg := norm_mordellNum_le_gauss σ 0 y hσ.le le_rfl hy0.le
    rw [h2, abs_of_pos hy0, abs_of_nonneg hs]
    calc (2 * Real.pi * y) ^ m / (m.factorial : ℝ) * ‖mordellNum σ 0 y‖ * s ^ m
        ≤ (2 * Real.pi * y) ^ m / (m.factorial : ℝ) * Real.exp (-(Real.pi * σ * y ^ 2)) * s ^ m := by
          gcongr
      _ = _ := by rw [mul_pow, mul_pow]; ring
  have hint : ∀ m : ℕ, MeasureTheory.Integrable (F m) (MeasureTheory.volume.restrict (Set.Ioi 0)) := by
    intro m
    have hi := (integrableOn_pow_gauss (Real.pi * σ) hb m).const_mul ((2 * Real.pi * s) ^ m / (m.factorial : ℝ))
    refine hi.mono' ?_ ((MeasureTheory.ae_restrict_iff' measurableSet_Ioi).2
      (Filter.Eventually.of_forall (hnorm m)))
    have : Measurable (F m) := by
      rw [hF]; simp only []
      apply Measurable.mul (Measurable.mul _ _) measurable_const
      · fun_prop
      · unfold mordellNum; fun_prop
    exact this.aestronglyMeasurable
  have hsum : Summable (fun m : ℕ => ∫ y in Set.Ioi (0 : ℝ), ‖F m y‖) := by
    have hnn : ∀ m : ℕ, 0 ≤ ∫ y in Set.Ioi (0 : ℝ), ‖F m y‖ := fun m => by positivity
    refine summable_of_sum_range_le (c := 3 / (2 * Real.sqrt σ)) hnn (fun n => ?_)
    refine le_trans (Finset.sum_le_sum (fun m _ => ?_)) (pole_int_sum_le σ s n hσ hs hsa)
    exact MeasureTheory.setIntegral_mono_on (hint m).norm
      ((integrableOn_pow_gauss (Real.pi * σ) hb m).const_mul _) measurableSet_Ioi (hnorm m)
  have hHS := MeasureTheory.hasSum_integral_of_summable_integral_norm hint hsum
  have hpt : ∀ y : ℝ, ∑' m, F m y = mordellNum σ s y := by
    intro y
    have hx := (NormedSpace.expSeries_div_hasSum_exp (𝔸 := ℂ)
      (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ)) * (s : ℂ))).mul_right (mordellNum σ 0 y)
    have h1 : HasSum (fun m : ℕ => F m y) (mordellNum σ s y) := by
      have e1 : (fun m : ℕ => F m y) = fun m : ℕ =>
          ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ)) * (s : ℂ)) ^ m / (m.factorial : ℂ)) *
            mordellNum σ 0 y := by
        funext m; rw [hF]; simp only [mul_pow]; ring
      have e2 : NormedSpace.exp (-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ)) * (s : ℂ)) *
          mordellNum σ 0 y = mordellNum σ s y := by
        rw [← Complex.exp_eq_exp_ℂ]
        unfold mordellNum
        rw [← Complex.exp_add]
        congr 1
        push_cast; ring
      rw [e1, ← e2]; exact hx
    exact h1.tsum_eq
  have hmul := hHS.mul_left (2 * mordellTheta)
  have hrhs : 2 * mordellTheta * ∫ y in Set.Ioi (0 : ℝ), ∑' m, F m y = edgeEcoef σ s 0 := by
    unfold edgeEcoef
    congr 1
    refine MeasureTheory.integral_congr_ae (Filter.Eventually.of_forall (fun y => ?_))
    simp only [hpt]; simp
  have hlhs : ∀ m : ℕ, 2 * mordellTheta * ∫ y in Set.Ioi (0 : ℝ), F m y = edgeEcoef σ 0 m * ((s : ℂ) ^ m) := by
    intro m
    unfold edgeEcoef
    rw [hF]
    simp only []
    rw [MeasureTheory.integral_mul_const]
    ring
  rw [hrhs] at hmul
  simpa only [hlhs] using hmul

/-- **Closed form** of the zero-shift coefficients: `E_m(σ,0) = θ (−2πθ)^m / m! · (πσ)^{-(m+1)/2} Γ((m+1)/2)`. -/
theorem edgeEcoef_zero_closed (σ : ℝ) (hσ : 0 < σ) (m : ℕ) :
    edgeEcoef σ 0 m = mordellTheta * ((-(2 * (Real.pi : ℂ) * mordellTheta)) ^ m / (m.factorial : ℂ)) *
      (((Real.pi * σ) ^ (-((m : ℝ) + 1) / 2) * Real.Gamma (((m : ℝ) + 1) / 2) : ℝ) : ℂ) := by
  have hb : 0 < Real.pi * σ := by positivity
  unfold edgeEcoef
  have hint : ∀ y : ℝ, ((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ m / (m.factorial : ℂ)) *
      mordellNum σ 0 y = ((-(2 * (Real.pi : ℂ) * mordellTheta)) ^ m / (m.factorial : ℂ)) *
        (((y ^ m * Real.exp (-(Real.pi * σ) * y ^ 2) : ℝ)) : ℂ) := by
    intro y
    unfold mordellNum
    have : Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 + (-(((2 * Real.pi * 0 : ℝ) : ℂ) * mordellTheta)) * (y : ℂ) + 0) =
        ((Real.exp (-(Real.pi * σ) * y ^ 2) : ℝ) : ℂ) := by
      rw [Complex.ofReal_exp]; congr 1; push_cast; ring
    rw [this]; push_cast
    rw [show -(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ)) = (-(2 * (Real.pi : ℂ) * mordellTheta)) * (y : ℂ) by ring, mul_pow]
    ring
  simp_rw [hint]
  rw [MeasureTheory.integral_const_mul]
  rw [integral_complex_ofReal, gauss_half_moment _ hb m]
  push_cast; ring

/-- Norm of the closed form. -/
theorem norm_edgeEcoef_zero_closed (σ : ℝ) (hσ : 0 < σ) (m : ℕ) :
    ‖edgeEcoef σ 0 m‖ = (2 * Real.pi) ^ m / (m.factorial : ℝ) *
      ((Real.pi * σ) ^ (-((m : ℝ) + 1) / 2) * Real.Gamma (((m : ℝ) + 1) / 2)) := by
  have hb : 0 < Real.pi * σ := by positivity
  rw [edgeEcoef_zero_closed σ hσ m, norm_mul, norm_mul, norm_mordellTheta_one, one_mul, norm_div, norm_pow,
    norm_neg, norm_mul, norm_mul, norm_mordellTheta_one, Complex.norm_real, Real.norm_eq_abs,
    ]
  simp only [mul_one, Complex.norm_natCast, Complex.norm_real, Real.norm_eq_abs]
  have h2 : ‖(2 : ℂ)‖ = 2 := by simp
  have hG := Real.Gamma_pos_of_pos (show (0 : ℝ) < ((m : ℝ) + 1) / 2 by positivity)
  rw [h2, abs_of_pos Real.pi_pos, abs_of_nonneg (by positivity)]

theorem rpow_neg_half_succ (x : ℝ) (hx : 0 < x) (m : ℕ) :
    x ^ (-((m : ℝ) + 1) / 2) = (Real.sqrt x ^ (m + 1))⁻¹ := by
  have : x ^ (-((m : ℝ) + 1) / 2) = (Real.sqrt x) ^ (-((m : ℝ) + 1)) := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_mul hx.le]; congr 1; ring
  rw [this, Real.rpow_neg (Real.sqrt_nonneg _), show ((m : ℝ) + 1) = ((m + 1 : ℕ) : ℝ) by push_cast; ring,
    Real.rpow_natCast]

/-- **Geometric tail of the pole-cell series**: for `3 ≤ m` and `0 ≤ s ≤ √σ/8`,
`‖E_m(σ,0)‖ s^m ≤ π^{1/4} (πσ)^{-1/2} (1/2)^m`. -/
theorem norm_edgeEcoef_zero_tail (σ s : ℝ) (hσ : 0 < σ) (hs : 0 ≤ s) (hsa : s ≤ Real.sqrt σ / 8)
    (m : ℕ) (hm : 3 ≤ m) :
    ‖edgeEcoef σ 0 m‖ * s ^ m ≤ Real.pi ^ ((1 : ℝ) / 4) / Real.sqrt (Real.pi * σ) * (1 / 2) ^ m := by
  have hb : 0 < Real.pi * σ := by positivity
  have hr : 0 < Real.sqrt (Real.pi * σ) := Real.sqrt_pos.2 hb
  set r := Real.sqrt (Real.pi * σ) with hrd
  have hr2 : r ^ 2 = Real.pi * σ := Real.sq_sqrt hb.le
  have hF : (1 : ℝ) ≤ m.factorial := by exact_mod_cast Nat.one_le_iff_ne_zero.2 (Nat.factorial_ne_zero m)
  have hG0 : 0 < Real.Gamma (((m : ℝ) + 1) / 2) := Real.Gamma_pos_of_pos (by positivity)
  have hGsq := gamma_half_sq_le m hm
  have hp14 : 0 < Real.pi ^ ((1 : ℝ) / 4) := Real.rpow_pos_of_pos Real.pi_pos _
  have hp14sq : (Real.pi ^ ((1 : ℝ) / 4)) ^ 2 = Real.sqrt Real.pi := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul Real.pi_pos.le, Real.sqrt_eq_rpow]; norm_num
  have hG : Real.Gamma (((m : ℝ) + 1) / 2) ≤ Real.pi ^ ((1 : ℝ) / 4) * m.factorial := by
    refine le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, hp14sq]
    have h2m : (1 : ℝ) ≤ 2 ^ m := one_le_pow₀ (by norm_num)
    calc Real.Gamma (((m : ℝ) + 1) / 2) ^ 2 ≤ Real.sqrt Real.pi * m.factorial / 2 ^ m := hGsq
      _ ≤ Real.sqrt Real.pi * m.factorial := div_le_self (by positivity) h2m
      _ ≤ Real.sqrt Real.pi * (m.factorial : ℝ) ^ 2 := by
          apply mul_le_mul_of_nonneg_left _ (Real.sqrt_nonneg _); nlinarith
  have hq : 2 * Real.pi * s / r ≤ 1 / 2 := by
    rw [div_le_iff₀ hr]
    have hs2 : s * 8 ≤ Real.sqrt σ := by linarith
    have h1 : r = Real.sqrt Real.pi * Real.sqrt σ := by rw [hrd, Real.sqrt_mul Real.pi_pos.le]
    have hsp : Real.sqrt Real.pi ≤ 2 := by
      rw [Real.sqrt_le_left (by norm_num)]; nlinarith [Real.pi_lt_four]
    have hpp : Real.pi = Real.sqrt Real.pi * Real.sqrt Real.pi := (Real.mul_self_sqrt Real.pi_pos.le).symm
    rw [h1]
    have hsq0 := Real.sqrt_nonneg Real.pi
    have hs0 := Real.sqrt_nonneg σ
    nlinarith [mul_nonneg hsq0 hs0, mul_nonneg hsq0 hs, mul_le_mul_of_nonneg_left hs2 (mul_nonneg hsq0 hsq0)]
  have hq0 : 0 ≤ 2 * Real.pi * s / r := by positivity
  rw [norm_edgeEcoef_zero_closed σ hσ m, rpow_neg_half_succ _ hb m]
  have e : (2 * Real.pi) ^ m / (m.factorial : ℝ) * ((r ^ (m + 1))⁻¹ * Real.Gamma (((m : ℝ) + 1) / 2)) * s ^ m =
      r⁻¹ * (2 * Real.pi * s / r) ^ m * (Real.Gamma (((m : ℝ) + 1) / 2) / m.factorial) := by
    rw [div_pow, mul_pow, pow_succ]; field_simp; rw [mul_pow, mul_pow]
  rw [e]
  have h3 : Real.Gamma (((m : ℝ) + 1) / 2) / m.factorial ≤ Real.pi ^ ((1 : ℝ) / 4) := by
    rw [div_le_iff₀ (by positivity)]; exact hG
  calc r⁻¹ * (2 * Real.pi * s / r) ^ m * (Real.Gamma (((m : ℝ) + 1) / 2) / m.factorial)
      ≤ r⁻¹ * (1 / 2) ^ m * Real.pi ^ ((1 : ℝ) / 4) := by
        gcongr
    _ = _ := by field_simp
/-- **Truncation error of the pole-cell `e_0` series**: for `n ≥ 3`,
`‖e_0 − ∑_{m<n} E_m(σ,0) s^m‖ ≤ 2 π^{1/4} (πσ)^{-1/2} (1/2)^n`. -/
theorem edgeE0_trunc_err (σ s : ℝ) (hσ : 0 < σ) (hs : 0 ≤ s) (hsa : s ≤ Real.sqrt σ / 8) (n : ℕ)
    (hn : 3 ≤ n) :
    ‖edgeEcoef σ s 0 - ∑ m ∈ range n, edgeEcoef σ 0 m * ((s : ℂ) ^ m)‖ ≤
      2 * (Real.pi ^ ((1 : ℝ) / 4) / Real.sqrt (Real.pi * σ)) * (1 / 2) ^ n := by
  have hHS := edgeE0_hasSum σ s hσ hs hsa
  set C := Real.pi ^ ((1 : ℝ) / 4) / Real.sqrt (Real.pi * σ) with hC
  have hC0 : 0 ≤ C := by positivity
  have hbd : ∀ m : ℕ, ‖edgeEcoef σ 0 (m + n) * ((s : ℂ) ^ (m + n))‖ ≤ C * (1 / 2) ^ n * (1 / 2) ^ m := by
    intro m
    have h := norm_edgeEcoef_zero_tail σ s hσ hs hsa (m + n) (by omega)
    rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hs]
    calc _ ≤ C * (1 / 2) ^ (m + n) := h
      _ = _ := by rw [pow_add]; ring
  have hsumm : Summable (fun m : ℕ => C * (1 / 2) ^ n * (1 / 2) ^ m) :=
    (summable_geometric_two.mul_left (C * (1 / 2) ^ n)) |>.congr (fun m => by simp [one_div, inv_pow])
  have hres := (hasSum_nat_add_iff' n).2 hHS
  have hnorm := norm_tsum_le_tsum_norm (hres.summable.norm)
  rw [hres.tsum_eq] at hnorm
  have hsum2 : ∑' m : ℕ, C * (1 / 2) ^ n * (1 / 2) ^ m = 2 * C * (1 / 2) ^ n := by
    rw [tsum_mul_left, tsum_geometric_two]; ring
  have hle := (Summable.tsum_le_tsum hbd hres.summable.norm hsumm)
  rw [hsum2] at hle
  have : ‖edgeEcoef σ s 0 - ∑ m ∈ range n, edgeEcoef σ 0 m * ((s : ℂ) ^ m)‖ ≤ 2 * C * (1 / 2) ^ n :=
    hnorm.trans hle
  simpa [hC] using this

/-- **Dyadic-cell cutoff**: for `s > 0`, the tail of the `e_0` integral beyond `Y` is at most
`2 e^{-π √2 s Y} / (π √2 s)`. -/
theorem edgeE0_tail_le (σ s Y : ℝ) (hσ : 0 ≤ σ) (hs : 0 < s) (hY : 0 ≤ Y) :
    ‖2 * mordellTheta * ∫ y in Set.Ioi Y, mordellNum σ s y‖ ≤
      2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s * Y)) / (Real.pi * Real.sqrt 2 * s)) := by
  have hc : 0 < Real.pi * Real.sqrt 2 * s := by positivity
  have hb : ∀ y ∈ Set.Ioi Y, ‖mordellNum σ s y‖ ≤ Real.exp (-(Real.pi * Real.sqrt 2 * s) * y) := by
    intro y hy
    have hy0 : 0 ≤ y := le_trans hY (le_of_lt hy)
    have := norm_mordellNum_le_pos σ s y hσ hs.le hy0
    calc _ ≤ _ := this
      _ = _ := by congr 1; ring
  have hint : MeasureTheory.IntegrableOn (fun y : ℝ => Real.exp (-(Real.pi * Real.sqrt 2 * s) * y)) (Set.Ioi Y) :=
    integrableOn_exp_mul_Ioi (by linarith [neg_neg_of_pos hc] : -(Real.pi * Real.sqrt 2 * s) < 0) Y
  rw [norm_mul, norm_mul, norm_mordellTheta_one, mul_one]
  have h2 : ‖(2 : ℂ)‖ = 2 := by simp
  rw [h2]
  have hI := MeasureTheory.norm_integral_le_of_norm_le hint
    (MeasureTheory.ae_restrict_of_forall_mem measurableSet_Ioi hb)
  have hv := integral_exp_mul_Ioi (a := -(Real.pi * Real.sqrt 2 * s)) (by linarith [neg_neg_of_pos hc]) Y
  rw [hv] at hI
  have e : -Real.exp (-(Real.pi * Real.sqrt 2 * s) * Y) / -(Real.pi * Real.sqrt 2 * s) =
      Real.exp (-(Real.pi * Real.sqrt 2 * s * Y)) / (Real.pi * Real.sqrt 2 * s) := by
    rw [neg_div_neg_eq]; congr 2; ring
  rw [e] at hI
  exact mul_le_mul_of_nonneg_left hI (by norm_num)

theorem lipschitz_mordellNum (σ s Y : ℝ) (hσ : 0 ≤ σ) (hs : 0 ≤ s) (hY : 0 ≤ Y) (y1 y2 : ℝ)
    (h1 : y1 ∈ Set.Icc 0 Y) (h2 : y2 ∈ Set.Icc 0 Y) :
    ‖mordellNum σ s y2 - mordellNum σ s y1‖ ≤ (2 * Real.pi * σ * Y + 2 * Real.pi * s) * ‖y2 - y1‖ := by
  refine Convex.norm_image_sub_le_of_norm_deriv_le (f := fun y : ℝ => mordellNum σ s y)
    (s := Set.Icc 0 Y) (fun y _ => (hasDerivAt_mordellNum_y σ s y).differentiableAt)
    (fun y hy => ?_) (convex_Icc _ _) h1 h2
  rw [(hasDerivAt_mordellNum_y σ s y).deriv, norm_mul]
  have hy0 : 0 ≤ y := hy.1
  have hn := norm_mordellNum_le_gauss σ s y hσ hs hy0
  have hn1 : ‖mordellNum σ s y‖ ≤ 1 := hn.trans (by
    rw [Real.exp_le_one_iff]; have : 0 ≤ Real.pi * σ * y ^ 2 := by positivity
    linarith)
  have hcoef : ‖(-(2 * ((Real.pi * σ : ℝ) : ℂ)) * (y : ℂ) - ((2 * Real.pi * s : ℝ) : ℂ) * mordellTheta)‖ ≤
      2 * Real.pi * σ * Y + 2 * Real.pi * s := by
    refine (norm_sub_le _ _).trans ?_
    rw [norm_mul, norm_mul, norm_neg, norm_mul, norm_mordellTheta_one, mul_one]
    simp only [Complex.norm_real, Real.norm_eq_abs, Complex.norm_ofNat]
    rw [abs_of_nonneg (by positivity : 0 ≤ Real.pi * σ), abs_of_nonneg hy0,
      abs_of_nonneg (by positivity : 0 ≤ 2 * Real.pi * s)]
    have h5 : 2 * (Real.pi * σ) * y ≤ 2 * Real.pi * σ * Y := by
      have := hy.2
      have h6 : 0 ≤ 2 * (Real.pi * σ) := by positivity
      nlinarith
    linarith
  calc _ ≤ 1 * (2 * Real.pi * σ * Y + 2 * Real.pi * s) :=
        mul_le_mul hn1 hcoef (norm_nonneg _) (by norm_num)
    _ = _ := one_mul _

/-- **Quadrature for the truncated `e_0` integral** (left Riemann sum on `[0,Y]`, `N` nodes). -/
theorem edgeE0_riemann_err (σ s Y : ℝ) (hσ : 0 ≤ σ) (hs : 0 ≤ s) (hY : 0 ≤ Y) (N : ℕ) (hN : 0 < N) :
    ‖(∫ y in (0 : ℝ)..Y, mordellNum σ s y) -
        (((Y - 0) / N : ℝ) : ℂ) * ∑ i ∈ range N, mordellNum σ s (0 + i * ((Y - 0) / N))‖ ≤
      (2 * Real.pi * σ * Y + 2 * Real.pi * s) * (Y - 0) ^ 2 / (2 * N) := by
  refine riemann_sum_error (fun y : ℝ => mordellNum σ s y) (Set.Icc 0 Y)
    (2 * Real.pi * σ * Y + 2 * Real.pi * s) 0 Y hY N hN
    (fun x hx y hy => lipschitz_mordellNum σ s Y hσ hs hY x y hx hy) subset_rfl ?_
  exact (Continuous.continuousOn (by unfold mordellNum; fun_prop))

/-- Splitting the half-line integral at `Y`. -/
theorem edgeE0_split (σ s Y : ℝ) (hσ : 0 < σ) (hs : 0 < s) (hY : 0 ≤ Y) :
    edgeEcoef σ s 0 = 2 * mordellTheta * (∫ y in (0 : ℝ)..Y, mordellNum σ s y) +
      2 * mordellTheta * ∫ y in Set.Ioi Y, mordellNum σ s y := by
  have hc : 0 < Real.pi * Real.sqrt 2 * s := by positivity
  have hint : MeasureTheory.IntegrableOn (fun y : ℝ => mordellNum σ s y) (Set.Ioi 0) := by
    have hb := integrableOn_exp_mul_Ioi (by linarith [neg_neg_of_pos hc] : -(Real.pi * Real.sqrt 2 * s) < 0) (0 : ℝ)
    refine hb.mono' ?_ ((MeasureTheory.ae_restrict_iff' measurableSet_Ioi).2
      (Filter.Eventually.of_forall (fun y hy => ?_)))
    · exact (by unfold mordellNum; fun_prop : Continuous (fun y : ℝ => mordellNum σ s y)).aestronglyMeasurable
    · have := norm_mordellNum_le_pos σ s y hσ.le hs.le (le_of_lt hy)
      calc _ ≤ _ := this
        _ = _ := by congr 1; ring
  have hsplit : ∫ y in Set.Ioi (0 : ℝ), mordellNum σ s y =
      (∫ y in (0 : ℝ)..Y, mordellNum σ s y) + ∫ y in Set.Ioi Y, mordellNum σ s y := by
    rw [intervalIntegral.integral_of_le hY]
    have h := MeasureTheory.setIntegral_union (μ := MeasureTheory.volume) (f := fun y : ℝ => mordellNum σ s y)
      (Set.Ioc_disjoint_Ioi_same (a := (0 : ℝ)) (b := Y)) measurableSet_Ioi
      (hint.mono_set (by intro y hy; exact lt_of_lt_of_le (by simpa using hy.1) le_rfl))
      (hint.mono_set (Set.Ioi_subset_Ioi hY))
    rw [Set.Ioc_union_Ioi_eq_Ioi hY] at h
    exact h
  unfold edgeEcoef
  simp only [pow_zero, Nat.factorial_zero, Nat.cast_one, div_one, one_mul]
  rw [hsplit]; ring

/-- **Dyadic-cell `e_0` evaluator, error bound**: `2θ h ∑_{i<N} N_s(i h)`, `h = Y/N`, approximates
`e_0(σ,s)` within the tail plus the Riemann error. -/
theorem edgeE0_dyadic_err (σ s Y : ℝ) (hσ : 0 < σ) (hs : 0 < s) (hY : 0 ≤ Y) (N : ℕ) (hN : 0 < N) :
    ‖edgeEcoef σ s 0 - 2 * mordellTheta * ((((Y - 0) / N : ℝ) : ℂ) *
        ∑ i ∈ range N, mordellNum σ s (0 + i * ((Y - 0) / N)))‖ ≤
      2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s * Y)) / (Real.pi * Real.sqrt 2 * s)) +
        2 * ((2 * Real.pi * σ * Y + 2 * Real.pi * s) * (Y - 0) ^ 2 / (2 * N)) := by
  rw [edgeE0_split σ s Y hσ hs hY]
  have h1 := edgeE0_tail_le σ s Y hσ.le hs hY
  have h2 := edgeE0_riemann_err σ s Y hσ.le hs.le hY N hN
  set A := ∫ y in (0 : ℝ)..Y, mordellNum σ s y
  set T := ∫ y in Set.Ioi Y, mordellNum σ s y
  set Q := (((Y - 0) / N : ℝ) : ℂ) * ∑ i ∈ range N, mordellNum σ s (0 + i * ((Y - 0) / N))
  have e : (2 * mordellTheta * A + 2 * mordellTheta * T) - 2 * mordellTheta * Q =
      2 * mordellTheta * (A - Q) + 2 * mordellTheta * T := by ring
  rw [e]
  have hth : ‖2 * mordellTheta‖ = 2 := by rw [norm_mul, norm_mordellTheta_one]; simp
  have h3 : ‖2 * mordellTheta * (A - Q)‖ ≤ 2 * ((2 * Real.pi * σ * Y + 2 * Real.pi * s) * (Y - 0) ^ 2 / (2 * N)) := by
    rw [norm_mul, hth]; exact mul_le_mul_of_nonneg_left h2 (by norm_num)
  exact (norm_add_le _ _).trans (by linarith)

end ThreeTen
end DirichletDivisor
