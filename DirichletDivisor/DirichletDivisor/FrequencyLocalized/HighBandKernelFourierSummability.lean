module

public import DirichletDivisor.FrequencyLocalized.HighBandKernelFourierCoefficients
public import DirichletDivisor.FrequencyLocalized.HighBandKernelAliasTail
public import Mathlib.Analysis.PSeries

@[expose] public section

/-!
# Absolute summability of the high-band periodic Fourier coefficients

The exact coefficients are shifted values of the complex high-band kernel.
Their stretched-exponential decay implies absolute summability over Z,
which supplies the hypothesis needed by the AddCircle Fourier-series
reconstruction and the finite trapezoidal sampling identity.
-/

namespace DirichletDivisor
namespace ThreeTen

private noncomputable def highBandFourierCoefficientDecayConstant : ℝ :=
  highBandAliasDecayConstant * Real.sqrt ((3 / 4 : ℝ) / 2)

private noncomputable def highBandFourierCoefficientLeadingConstant : ℝ :=
  (3 / 4 : ℝ) * highBandAliasFourierConstant

private theorem highBandFourierCoefficientDecayConstant_pos :
    0 < highBandFourierCoefficientDecayConstant := by
  unfold highBandFourierCoefficientDecayConstant
  exact mul_pos highBandAliasDecayConstant_pos (Real.sqrt_pos.mpr (by norm_num))

private theorem highBandFourierCoefficientLeadingConstant_nonneg :
    0 ≤ highBandFourierCoefficientLeadingConstant := by
  unfold highBandFourierCoefficientLeadingConstant
  exact mul_nonneg (by norm_num) highBandAliasFourierConstant_pos.le

private theorem highBand_aux_neg (ξ A : ℝ) (h : 2 * |ξ| ≤ A) :
    ξ - A ≤ 0 ∧ A / 2 ≤ |ξ - A| := by
  have h0 := abs_nonneg ξ
  have h1 := le_abs_self ξ
  have h2 := neg_abs_le ξ
  have hn : ξ - A ≤ 0 := by linarith
  refine ⟨hn, ?_⟩
  rw [abs_of_nonpos hn]
  linarith

private theorem highBand_aux_pos (ξ A B : ℝ) (h : 2 * |ξ| ≤ A) (hAB : A ≤ B) :
    0 ≤ ξ + B ∧ A / 2 ≤ |ξ + B| := by
  have h0 := abs_nonneg ξ
  have h2 := neg_abs_le ξ
  have hn : 0 ≤ ξ + B := by linarith
  refine ⟨hn, ?_⟩
  rw [abs_of_nonneg hn]
  linarith

private theorem highBand_nat_pow_inv_summable :
    Summable (fun n : ℕ => ((n : ℝ) ^ 2)⁻¹) := by
  exact Real.summable_nat_pow_inv.mpr (by norm_num : 1 < 2)

/-- Positive-index shifted complex kernel values are absolutely summable. -/
private theorem highBandKernelComplexFourier_sub_nat_summable
    (ξ : ℝ) :
    Summable (fun n : ℕ =>
      ‖highBandKernelComplexFourier (ξ - (3 / 4 : ℝ) * (n : ℝ))‖) := by
  let α : ℝ := 3 / 4
  let c : ℝ := highBandFourierCoefficientDecayConstant
  let C : ℝ := highBandAliasFourierConstant
  have hα : 0 < α := by norm_num [α]
  have hc : 0 < c := highBandFourierCoefficientDecayConstant_pos
  obtain ⟨N, hN⟩ := exists_nat_gt (2 * |ξ| / α)
  have hfrequency : ∀ᶠ n : ℕ in Filter.atTop,
      2 * |ξ| ≤ α * (n : ℝ) := by
    filter_upwards [Filter.eventually_ge_atTop N] with n hn
    have hnR : (N : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    have h := (div_le_iff₀ hα).mp (le_trans (le_of_lt hN) hnR)
    linarith
  have hexp := highBand_exp_neg_sqrt_nat_le_inv_sq_eventually c hc
  have hbound : ∀ᶠ n : ℕ in Filter.atTop,
      ‖highBandKernelComplexFourier (ξ - α * (n : ℝ))‖ ≤
        C * ((n : ℝ) ^ 2)⁻¹ := by
    have hnposEvent : ∀ᶠ n : ℕ in Filter.atTop, 0 < (n : ℝ) := by
      filter_upwards [Filter.eventually_gt_atTop (0 : ℕ)] with n hn
      exact_mod_cast hn
    filter_upwards [hfrequency, hexp, hnposEvent] with n hfreq hexp hnpos

    have hξlo : -|ξ| ≤ ξ := neg_abs_le ξ
    have hξhi : ξ ≤ |ξ| := le_abs_self ξ
    obtain ⟨hnonpos, hfreqAbs⟩ := highBand_aux_neg ξ (α * (n : ℝ)) hfreq
    have hsqrtFreq :
        Real.sqrt (α / 2) * Real.sqrt (n : ℝ) ≤
          Real.sqrt |ξ - α * (n : ℝ)| := by
      have hsqrt := Real.sqrt_le_sqrt hfreqAbs
      have hprod :
          Real.sqrt (α * (n : ℝ) / 2) =
            Real.sqrt (α / 2) * Real.sqrt (n : ℝ) := by
        have heq : α * (n : ℝ) / 2 = (α / 2) * (n : ℝ) := by ring
        rw [heq, Real.sqrt_mul (le_of_lt (by positivity : 0 < α / 2))]
      simpa [hprod] using hsqrt
    have hscaled :
        c * Real.sqrt (n : ℝ) ≤
          highBandAliasDecayConstant *
            Real.sqrt |ξ - α * (n : ℝ)| := by
      dsimp [c, highBandFourierCoefficientDecayConstant]
      calc
        highBandAliasDecayConstant * Real.sqrt (α / 2) *
            Real.sqrt (n : ℝ) =
          highBandAliasDecayConstant *
            (Real.sqrt (α / 2) * Real.sqrt (n : ℝ)) := by ring
        _ ≤ highBandAliasDecayConstant *
              Real.sqrt |ξ - α * (n : ℝ)| :=
          mul_le_mul_of_nonneg_left hsqrtFreq
            (le_of_lt highBandAliasDecayConstant_pos)
    have hexpFreq :
        Real.exp (-(highBandAliasDecayConstant *
          Real.sqrt |ξ - α * (n : ℝ)|)) ≤
          Real.exp (-c * Real.sqrt (n : ℝ)) :=
      Real.exp_le_exp.mpr (by rw [neg_mul]; exact neg_le_neg hscaled)
    have hfourier :=
      highBandKernelComplexFourier_norm_le_exp
        (ξ - α * (n : ℝ))
    have hconst : 0 ≤ C := highBandAliasFourierConstant_pos.le
    calc
      ‖highBandKernelComplexFourier (ξ - α * (n : ℝ))‖
          ≤ C * Real.exp (-(highBandAliasDecayConstant *
              Real.sqrt |ξ - α * (n : ℝ)|)) := by
                simpa [C, highBandAliasFourierConstant,
                  highBandAliasDecayConstant] using hfourier
      _ ≤ C * Real.exp (-c * Real.sqrt (n : ℝ)) :=
        mul_le_mul_of_nonneg_left hexpFreq hconst
      _ ≤ C * ((n : ℝ) ^ 2)⁻¹ :=
        mul_le_mul_of_nonneg_left hexp hconst
  have hboundNorm : ∀ᶠ n : ℕ in Filter.atTop,
      ‖‖highBandKernelComplexFourier (ξ - α * (n : ℝ))‖‖ ≤
        C * ((n : ℝ) ^ 2)⁻¹ := by
    filter_upwards [hbound] with n hn
    simpa using hn
  exact Summable.of_norm_bounded_eventually_nat
    (highBand_nat_pow_inv_summable.mul_left C) hboundNorm

/-- Negative-index shifted complex kernel values are absolutely summable. -/
private theorem highBandKernelComplexFourier_add_succ_nat_summable
    (ξ : ℝ) :
    Summable (fun n : ℕ =>
      ‖highBandKernelComplexFourier
        (ξ + (3 / 4 : ℝ) * ((n + 1 : ℕ) : ℝ))‖) := by
  let α : ℝ := 3 / 4
  let c : ℝ := highBandFourierCoefficientDecayConstant
  let C : ℝ := highBandAliasFourierConstant
  have hα : 0 < α := by norm_num [α]
  have hc : 0 < c := highBandFourierCoefficientDecayConstant_pos
  obtain ⟨N, hN⟩ := exists_nat_gt (2 * |ξ| / α)
  have hfrequency : ∀ᶠ n : ℕ in Filter.atTop,
      2 * |ξ| ≤ α * (n : ℝ) := by
    filter_upwards [Filter.eventually_ge_atTop N] with n hn
    have hnR : (N : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    have h := (div_le_iff₀ hα).mp (le_trans (le_of_lt hN) hnR)
    linarith
  have hexp := highBand_exp_neg_sqrt_nat_le_inv_sq_eventually c hc
  have hbound : ∀ᶠ n : ℕ in Filter.atTop,
      ‖highBandKernelComplexFourier
          (ξ + α * ((n + 1 : ℕ) : ℝ))‖ ≤
        C * ((n : ℝ) ^ 2)⁻¹ := by
    have hnposEvent : ∀ᶠ n : ℕ in Filter.atTop, 0 < (n : ℝ) := by
      filter_upwards [Filter.eventually_gt_atTop (0 : ℕ)] with n hn
      exact_mod_cast hn
    filter_upwards [hfrequency, hexp, hnposEvent] with n hfreq hexp hnpos

    have hξlo : -|ξ| ≤ ξ := neg_abs_le ξ
    have hξhi : ξ ≤ |ξ| := le_abs_self ξ
    have hnplus : (n : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by
      exact_mod_cast Nat.le_succ n
    obtain ⟨hnonneg, hfreqAbs⟩ := highBand_aux_pos ξ (α * (n : ℝ))
      (α * ((n + 1 : ℕ) : ℝ)) hfreq (mul_le_mul_of_nonneg_left hnplus hα.le)
    have hsqrtFreq :
        Real.sqrt (α / 2) * Real.sqrt (n : ℝ) ≤
          Real.sqrt |ξ + α * ((n + 1 : ℕ) : ℝ)| := by
      have hsqrt := Real.sqrt_le_sqrt hfreqAbs
      have heq : α * (n : ℝ) / 2 = (α / 2) * (n : ℝ) := by ring
      rw [heq, Real.sqrt_mul (le_of_lt (by positivity : 0 < α / 2))] at hsqrt
      exact hsqrt
    have hscaled :
        c * Real.sqrt (n : ℝ) ≤
          highBandAliasDecayConstant *
            Real.sqrt |ξ + α * ((n + 1 : ℕ) : ℝ)| := by
      dsimp [c, highBandFourierCoefficientDecayConstant]
      calc
        highBandAliasDecayConstant * Real.sqrt (α / 2) *
            Real.sqrt (n : ℝ) =
          highBandAliasDecayConstant *
            (Real.sqrt (α / 2) * Real.sqrt (n : ℝ)) := by ring
        _ ≤ highBandAliasDecayConstant *
              Real.sqrt |ξ + α * ((n + 1 : ℕ) : ℝ)| :=
          mul_le_mul_of_nonneg_left hsqrtFreq
            (le_of_lt highBandAliasDecayConstant_pos)
    have hexpFreq :
        Real.exp (-(highBandAliasDecayConstant *
          Real.sqrt |ξ + α * ((n + 1 : ℕ) : ℝ)|)) ≤
          Real.exp (-c * Real.sqrt (n : ℝ)) :=
      Real.exp_le_exp.mpr (by rw [neg_mul]; exact neg_le_neg hscaled)
    have hfourier :=
      highBandKernelComplexFourier_norm_le_exp
        (ξ + α * ((n + 1 : ℕ) : ℝ))
    have hconst : 0 ≤ C := highBandAliasFourierConstant_pos.le
    calc
      ‖highBandKernelComplexFourier
          (ξ + α * ((n + 1 : ℕ) : ℝ))‖
          ≤ C * Real.exp (-(highBandAliasDecayConstant *
              Real.sqrt |ξ + α * ((n + 1 : ℕ) : ℝ)|)) := by
                simpa [C, highBandAliasFourierConstant,
                  highBandAliasDecayConstant] using hfourier
      _ ≤ C * Real.exp (-c * Real.sqrt (n : ℝ)) :=
        mul_le_mul_of_nonneg_left hexpFreq hconst
      _ ≤ C * ((n : ℝ) ^ 2)⁻¹ :=
        mul_le_mul_of_nonneg_left hexp hconst
  have hboundNorm : ∀ᶠ n : ℕ in Filter.atTop,
      ‖‖highBandKernelComplexFourier
        (ξ + α * ((n + 1 : ℕ) : ℝ))‖‖ ≤
        C * ((n : ℝ) ^ 2)⁻¹ := by
    filter_upwards [hbound] with n hn
    simpa using hn
  exact Summable.of_norm_bounded_eventually_nat
    (highBand_nat_pow_inv_summable.mul_left C) hboundNorm

/-- The full shifted coefficient sequence is absolutely summable over Z.
This closes the only analytic hypothesis in the Fourier-series reconstruction
of the periodized high-band integrand. -/
theorem highBandKernelPeriodicFourierCoeff_summable
    (ξ : ℝ) : Summable (highBandKernelPeriodicFourierCoeff ξ) := by
  rw [summable_int_iff_summable_nat_and_neg]
  constructor
  · have h := highBandKernelComplexFourier_sub_nat_summable ξ
    have hcoeff : ∀ n : ℕ,
        ‖highBandKernelPeriodicFourierCoeff ξ (n : ℤ)‖ ≤
          (3 / 4 : ℝ) * ‖highBandKernelComplexFourier (ξ - (3 / 4 : ℝ) * (n : ℝ))‖ := by
      intro n
      rw [highBandKernelPeriodicFourierCoeff_eq]
      rw [norm_mul, Complex.norm_real, Real.norm_eq_abs,
        abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 3 / 4)]
      ring_nf
      exact le_rfl
    exact Summable.of_norm_bounded
      (h.mul_left (3 / 4 : ℝ)) hcoeff
  · have h := highBandKernelComplexFourier_add_succ_nat_summable ξ
    have h' : Summable (fun n : ℕ =>
        ‖highBandKernelComplexFourier (ξ + (3 / 4 : ℝ) * (n : ℝ))‖) :=
      (summable_nat_add_iff 1).mp h
    have hcoeff : ∀ n : ℕ,
        ‖highBandKernelPeriodicFourierCoeff ξ (-(n : ℤ))‖ ≤
          (3 / 4 : ℝ) *
            ‖highBandKernelComplexFourier (ξ + (3 / 4 : ℝ) * (n : ℝ))‖ := by
      intro n
      have e : ξ - (3 / 4 : ℝ) * ((-(n : ℤ) : ℤ) : ℝ) = ξ + (3 / 4 : ℝ) * (n : ℝ) := by
        push_cast; ring
      rw [highBandKernelPeriodicFourierCoeff_eq, e]
      rw [norm_mul, Complex.norm_real, Real.norm_eq_abs,
        abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 3 / 4)]
    exact Summable.of_norm_bounded
      (h'.mul_left (3 / 4 : ℝ)) hcoeff

end ThreeTen
end DirichletDivisor
