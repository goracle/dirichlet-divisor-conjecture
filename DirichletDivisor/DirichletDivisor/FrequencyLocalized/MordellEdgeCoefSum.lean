module

public import DirichletDivisor.FrequencyLocalized.MordellEdgeDyadicFixed

@[expose] public section

set_option linter.style.whitespace false

/-!
# Magnitude of the recentered `E_σ` window polynomial

`∑_j ‖edgeEwinCoef σ c d β n j‖ w^j ≤ ∑_{k<n} ‖edgeEcoef σ c k‖ (|d| + |β| w)^k`, and explicit
bounds of the right side for a dyadic cell (`d = 0`) and for the pole cell (`c = 0`).
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem ewin_sum_le (σ c d β w : ℝ) (n : ℕ) (hw : 0 ≤ w) :
    ∑ j ∈ range n, ‖edgeEwinCoef σ c d β n j‖ * w ^ j ≤
      ∑ k ∈ range n, ‖edgeEcoef σ c k‖ * (|d| + |β| * w) ^ k := by
  have h1 : ∀ j ∈ range n, ‖edgeEwinCoef σ c d β n j‖ * w ^ j ≤
      ∑ k ∈ Ico j n, ‖edgeEcoef σ c k‖ * ((k.choose j : ℝ) * |d| ^ (k - j) * (|β| * w) ^ j) := by
    intro j _
    unfold edgeEwinCoef
    rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs]
    have : ‖∑ k ∈ Ico j n, edgeEcoef σ c k * (k.choose j : ℂ) * (d : ℂ) ^ (k - j)‖ ≤
        ∑ k ∈ Ico j n, ‖edgeEcoef σ c k‖ * ((k.choose j : ℝ) * |d| ^ (k - j)) := by
      refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun k _ => le_of_eq ?_))
      rw [norm_mul, norm_mul, norm_pow, Complex.norm_natCast, Complex.norm_real, Real.norm_eq_abs]
      ring
    calc _ = ‖∑ k ∈ Ico j n, edgeEcoef σ c k * (k.choose j : ℂ) * (d : ℂ) ^ (k - j)‖ * (|β| * w) ^ j := by
          rw [mul_pow]; ring
      _ ≤ (∑ k ∈ Ico j n, ‖edgeEcoef σ c k‖ * ((k.choose j : ℝ) * |d| ^ (k - j))) * (|β| * w) ^ j :=
          mul_le_mul_of_nonneg_right this (by positivity)
      _ = _ := by rw [Finset.sum_mul]; exact Finset.sum_congr rfl (fun k _ => by ring)
  refine (Finset.sum_le_sum h1).trans (le_of_eq ?_)
  rw [Finset.sum_comm' (t' := range n) (s' := fun k => range (k + 1))]
  · refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [← Finset.mul_sum, add_comm |d|, add_pow]
    congr 1
    refine Finset.sum_congr rfl (fun j _ => ?_)
    ring
  · intro j k
    simp only [Finset.mem_range, Finset.mem_Ico]
    omega

/-- **Dyadic cell**: `∑_k ‖E_k‖ s^k ≤ 4 / (π √2 c)` for `4 s ≤ c`. -/
theorem E_sum_dyadic (σ c s : ℝ) (n : ℕ) (hσ : 0 ≤ σ) (hc : 0 < c) (hs : 0 ≤ s) (hsc : 4 * s ≤ c) :
    ∑ k ∈ range n, ‖edgeEcoef σ c k‖ * s ^ k ≤ 4 / (Real.pi * Real.sqrt 2 * c) := by
  have hq : 0 < Real.pi * Real.sqrt 2 * c := by positivity
  set q := Real.pi * Real.sqrt 2 * c with hqd
  set r : ℝ := 2 * Real.pi * s / q with hr
  have hr0 : 0 ≤ r := by positivity
  have hr1 : r ≤ 1 / 2 := by
    rw [hr, div_le_iff₀ hq, hqd]
    have h2 : (1 : ℝ) ≤ Real.sqrt 2 := by
      rw [show (1 : ℝ) = Real.sqrt 1 by simp]; exact Real.sqrt_le_sqrt (by norm_num)
    nlinarith [Real.pi_pos, mul_nonneg Real.pi_pos.le hs, mul_nonneg Real.pi_pos.le (sub_nonneg.2 hsc)]
  have h1 : ∀ k ∈ range n, ‖edgeEcoef σ c k‖ * s ^ k ≤ (2 / q) * r ^ k := by
    intro k _
    have := norm_edgeEcoef_le σ c k hσ hc
    calc _ ≤ 2 * (2 * Real.pi) ^ k / q ^ (k + 1) * s ^ k :=
          mul_le_mul_of_nonneg_right this (by positivity)
      _ = _ := by
          rw [hr, div_pow, pow_succ]; field_simp; ring
  refine (Finset.sum_le_sum h1).trans ?_
  rw [← Finset.mul_sum]
  have hg := mul_neg_geom_sum r n
  have hsum : ∑ k ∈ range n, r ^ k ≤ 2 := by
    have : (1 - r) * ∑ k ∈ range n, r ^ k ≤ 1 := by
      rw [hg]; have := pow_nonneg hr0 n; linarith
    nlinarith [Finset.sum_nonneg (fun k (_ : k ∈ range n) => pow_nonneg hr0 k)]
  calc 2 / q * ∑ k ∈ range n, r ^ k ≤ 2 / q * 2 :=
        mul_le_mul_of_nonneg_left hsum (by positivity)
    _ = _ := by ring

/-- Gaussian-moment bound for the pole-centred coefficients. -/
theorem norm_edgeEcoef_zero_le (σ : ℝ) (k : ℕ) (hσ : 0 < σ) :
    ‖edgeEcoef σ 0 k‖ ≤ 2 * ∫ y in Set.Ioi (0 : ℝ), ((2 * Real.pi) ^ k / (k.factorial : ℝ)) *
      (y ^ k * Real.exp (-(Real.pi * σ * y ^ 2))) := by
  have hF : (0 : ℝ) < k.factorial := by exact_mod_cast Nat.factorial_pos k
  unfold edgeEcoef
  rw [norm_mul, norm_mul, norm_mordellTheta_one, mul_one]
  have hb : ∀ y ∈ Set.Ioi (0 : ℝ), ‖((-(2 * (Real.pi : ℂ) * mordellTheta * (y : ℂ))) ^ k /
      (k.factorial : ℂ)) * mordellNum σ 0 y‖ ≤ ((2 * Real.pi) ^ k / (k.factorial : ℝ)) *
        (y ^ k * Real.exp (-(Real.pi * σ * y ^ 2))) := by
    intro y hy
    have hy0 : 0 < y := hy
    rw [norm_mul, norm_div, norm_pow, norm_neg, norm_mul, norm_mul, norm_mordellTheta_one]
    simp only [mul_one, Complex.norm_natCast, Complex.norm_real, Real.norm_eq_abs]
    have h2 : ‖(2 : ℂ) * (Real.pi : ℂ)‖ = 2 * Real.pi := by
      rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos Real.pi_pos]; simp
    have := norm_mordellNum_le_gauss σ 0 y hσ.le le_rfl hy0.le
    rw [h2, abs_of_pos hy0]
    calc (2 * Real.pi * y) ^ k / (k.factorial : ℝ) * ‖mordellNum σ 0 y‖
        ≤ (2 * Real.pi * y) ^ k / (k.factorial : ℝ) * Real.exp (-(Real.pi * σ * y ^ 2)) :=
          mul_le_mul_of_nonneg_left this (by positivity)
      _ = _ := by rw [mul_pow]; ring
  have hint := (integrableOn_pow_gauss (Real.pi * σ) (by positivity) k).const_mul
    ((2 * Real.pi) ^ k / (k.factorial : ℝ))
  have hI := MeasureTheory.norm_integral_le_of_norm_le hint
    (MeasureTheory.ae_restrict_of_forall_mem measurableSet_Ioi hb)
  have h2 : ‖(2 : ℂ)‖ = 2 := by simp
  rw [h2]
  exact mul_le_mul_of_nonneg_left hI (by norm_num)

/-- **Pole cell**: `∑_k ‖E_k(0)‖ s^k ≤ 3/√σ` for `0 ≤ s ≤ √σ/8`. -/
theorem E_sum_pole (σ s : ℝ) (n : ℕ) (hσ : 0 < σ) (hs : 0 ≤ s) (hsa : s ≤ Real.sqrt σ / 8) :
    ∑ k ∈ range n, ‖edgeEcoef σ 0 k‖ * s ^ k ≤ 3 / Real.sqrt σ := by
  have hsq : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hb : 0 < Real.pi * σ := by positivity
  set c0 : ℝ := 2 * Real.pi * s ^ 2 / σ with hc0
  have hc0le : c0 ≤ 1 / 2 := by
    have : s ^ 2 ≤ σ / 64 := by
      have h1 : s ^ 2 ≤ (Real.sqrt σ / 8) ^ 2 := pow_le_pow_left₀ hs hsa 2
      rw [div_pow, Real.sq_sqrt hσ.le] at h1; linarith
    rw [hc0, div_le_iff₀ hσ]
    nlinarith [Real.pi_lt_four, Real.pi_pos]
  have hterm : ∀ k ∈ range n, ‖edgeEcoef σ 0 k‖ * s ^ k ≤
      2 * ∫ y in Set.Ioi (0 : ℝ), ((2 * Real.pi * s) ^ k / (k.factorial : ℝ)) *
        (y ^ k * Real.exp (-(Real.pi * σ * y ^ 2))) := by
    intro k _
    have h := norm_edgeEcoef_zero_le σ k hσ
    have hs' : 0 ≤ s ^ k := pow_nonneg hs k
    calc _ ≤ (2 * ∫ y in Set.Ioi (0 : ℝ), ((2 * Real.pi) ^ k / (k.factorial : ℝ)) *
          (y ^ k * Real.exp (-(Real.pi * σ * y ^ 2)))) * s ^ k := mul_le_mul_of_nonneg_right h hs'
      _ = _ := by
          have e : (∫ y in Set.Ioi (0 : ℝ), ((2 * Real.pi) ^ k / (k.factorial : ℝ)) *
              (y ^ k * Real.exp (-(Real.pi * σ * y ^ 2)))) * s ^ k =
              ∫ y in Set.Ioi (0 : ℝ), ((2 * Real.pi * s) ^ k / (k.factorial : ℝ)) *
                (y ^ k * Real.exp (-(Real.pi * σ * y ^ 2))) := by
            rw [← MeasureTheory.integral_mul_const]
            refine MeasureTheory.integral_congr_ae (Filter.Eventually.of_forall (fun y => ?_))
            simp only [mul_pow]; ring
          rw [mul_assoc, e]
  refine (Finset.sum_le_sum hterm).trans ?_
  rw [← Finset.mul_sum]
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
  calc _ ≤ 2 * (Real.exp c0 * (Real.sqrt 2 / Real.sqrt σ / 2)) := by linarith
    _ = Real.exp c0 * Real.sqrt 2 / Real.sqrt σ := by ring
    _ ≤ 2 * (3 / 2) / Real.sqrt σ := by
        apply div_le_div_of_nonneg_right _ hsq.le
        exact mul_le_mul he h2 (by positivity) (by norm_num)
    _ = _ := by ring

end ThreeTen
end DirichletDivisor
