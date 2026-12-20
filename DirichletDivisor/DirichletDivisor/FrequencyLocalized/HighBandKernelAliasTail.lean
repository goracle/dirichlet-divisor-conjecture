module

public import DirichletDivisor.FrequencyLocalized.HighBandKernelComplexDecay
public import Mathlib.Analysis.PSeries

@[expose] public section

/-!
# Summable Fourier-alias tail for the high-band kernel

The complex Fourier transform of the active Gevrey weight decays like
exp(-c sqrt |xi|). Away from the central Fourier mode, aliases of a
period-M trapezoidal rule therefore have a summable tail. This module
proves a quantitative majorant with an exponentially small factor in
sqrt M; the exact trapezoidal/Poisson identity is a separate step.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The stretched-exponential decay constant in the complex kernel bound. -/
noncomputable def highBandAliasDecayConstant : ℝ :=
  2 / Real.sqrt 6

theorem highBandAliasDecayConstant_pos :
    0 < highBandAliasDecayConstant := by
  unfold highBandAliasDecayConstant
  positivity

/-- The fixed leading constant in the complex Fourier decay estimate. -/
noncomputable def highBandAliasFourierConstant : ℝ :=
  (3 / 5 : ℝ) * 2 ^ 20

theorem highBandAliasFourierConstant_pos :
    0 < highBandAliasFourierConstant := by
  unfold highBandAliasFourierConstant
  positivity

/-- The exponent gained at the first noncentral alias when the frequency
period is M and the interior cutoff is at most M/2. -/
noncomputable def highBandAliasScale (M : ℝ) : ℝ :=
  highBandAliasDecayConstant * Real.sqrt (M / 2)

/-- One pair of positive/negative noncentral Fourier aliases. -/
noncomputable def highBandKernelAliasPair (M ξ : ℝ) (n : ℕ) : ℝ :=
  ‖highBandKernelComplexFourier (ξ - ((n + 1 : ℕ) : ℝ) * M)‖ +
    ‖highBandKernelComplexFourier (ξ + ((n + 1 : ℕ) : ℝ) * M)‖

/-- For M >= 2U, every positive or negative noncentral alias is at least
(n+1)*M/2 away from a frequency in [-U,U]. -/
theorem highBand_alias_frequency_abs_lower
    (M U ξ : ℝ) (n : ℕ)
    (hM : 0 < M) (hU : 0 ≤ U) (hMU : 2 * U ≤ M)
    (hξ : |ξ| ≤ U) :
    ((n + 1 : ℕ) : ℝ) * M / 2 ≤
      |ξ - ((n + 1 : ℕ) : ℝ) * M| ∧
    ((n + 1 : ℕ) : ℝ) * M / 2 ≤
      |ξ + ((n + 1 : ℕ) : ℝ) * M| := by
  have hn1 : 1 ≤ ((n + 1 : ℕ) : ℝ) := by
    exact_mod_cast (show 1 ≤ n + 1 by omega)
  have hξlo : -U ≤ ξ := (abs_le.mp hξ).1
  have hξhi : ξ ≤ U := (abs_le.mp hξ).2
  have hprod : 0 ≤ ((n + 1 : ℕ) : ℝ) * M := by positivity
  have hprodU : 2 * U ≤ ((n + 1 : ℕ) : ℝ) * M := by
    calc
      2 * U ≤ M := hMU
      _ = 1 * M := by ring
      _ ≤ ((n + 1 : ℕ) : ℝ) * M :=
        mul_le_mul_of_nonneg_right hn1 hM.le
  constructor
  · have hnonpos :
        ξ - ((n + 1 : ℕ) : ℝ) * M ≤ 0 := by
      linarith [hξhi, hprodU]
    rw [abs_of_nonpos hnonpos]
    linarith [hprodU]
  · have hnonneg :
        0 ≤ ξ + ((n + 1 : ℕ) : ℝ) * M := by
      linarith [hξlo, hprodU]
    rw [abs_of_nonneg hnonneg]
    linarith [hprodU]

/-- The exponential of a square-root sequence is dominated by an
exponentially small constant times the reciprocal square. The threshold
A >= 8 is chosen so the remaining power is at least two. -/
theorem highBand_alias_exp_sqrt_le_inv_sq
    (A x : ℝ) (hA : 8 ≤ A) (hx : 1 ≤ x) :
    Real.exp (-A * Real.sqrt x) ≤
      Real.exp (-A / 2) * (x ^ 2)⁻¹ := by
  have hxpos : 0 < x := lt_of_lt_of_le zero_lt_one hx
  have hsqrt1 : 1 ≤ Real.sqrt x := by
    rw [Real.one_le_sqrt]
    exact hx
  have hlog : Real.log x ≤ 2 * Real.sqrt x := by
    have h := Real.log_le_rpow_div (le_of_lt hxpos)
      (by norm_num : (0 : ℝ) < 1 / 2)
    simp only [Real.sqrt_eq_rpow] at h ⊢
    norm_num at h ⊢
    linarith
  have hlog0 : 0 ≤ Real.log x := Real.log_nonneg hx
  have hcombined : 1 / 2 + Real.log x / 4 ≤ Real.sqrt x := by
    nlinarith
  have hexp :
      -A * Real.sqrt x ≤ -A / 2 - 2 * Real.log x := by
    have hA0 : 0 ≤ A := by linarith
    nlinarith [mul_le_mul_of_nonneg_left hcombined hA0]
  calc
    Real.exp (-A * Real.sqrt x)
        ≤ Real.exp (-A / 2 - 2 * Real.log x) :=
          Real.exp_le_exp.mpr hexp
    _ = Real.exp (-A / 2) * (x ^ 2)⁻¹ := by
      rw [Real.exp_sub]
      have hlog : Real.exp (Real.log x) = x := Real.exp_log hxpos
      rw [show 2 * Real.log x = Real.log x + Real.log x by ring,
        Real.exp_add, hlog]
      field_simp


/-- Stretched-exponential decay in sqrt(n) is eventually dominated by
the reciprocal-square sequence. The threshold depends explicitly on c. -/
theorem highBand_exp_neg_sqrt_nat_le_inv_sq_eventually
    (c : ℝ) (hc : 0 < c) :
    ∀ᶠ n : ℕ in Filter.atTop,
      Real.exp (-c * Real.sqrt (n : ℝ)) ≤
        (((n : ℝ) ^ 2)⁻¹) := by
  obtain ⟨N, hN⟩ := exists_nat_gt ((8 / c) ^ 4)
  have hquarter_eq :
      ((8 / c) ^ 4) ^ (1 / 4 : ℝ) = 8 / c := by
    rw [← Real.rpow_natCast]
    rw [← Real.rpow_mul (le_of_lt (by positivity : 0 < 8 / c))]
    norm_num
  filter_upwards [Filter.eventually_ge_atTop N] with n hn
  have hnN : (N : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
  have hnlarge : (8 / c) ^ 4 ≤ (n : ℝ) := le_trans (le_of_lt hN) hnN
  have hquarter :
      8 / c ≤ (n : ℝ) ^ (1 / 4 : ℝ) := by
    have h := Real.rpow_le_rpow (by positivity) hnlarge
      (by norm_num : (0 : ℝ) ≤ (1 / 4 : ℝ))
    rw [hquarter_eq] at h
    exact h
  have hnpos : 0 < (n : ℝ) := by
    have hposN : 0 < (N : ℝ) := by
      have htmp : 0 < (8 / c) ^ 4 := by positivity
      exact lt_trans htmp hN
    exact lt_of_lt_of_le hposN hnN
  have hnroot : 0 ≤ (n : ℝ) ^ (1 / 4 : ℝ) := by positivity
  have hroot :
      Real.sqrt (n : ℝ) =
        (n : ℝ) ^ (1 / 4 : ℝ) * (n : ℝ) ^ (1 / 4 : ℝ) := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_add hnpos]
    congr 1
    norm_num
  have hcquarter : 8 ≤ c * (n : ℝ) ^ (1 / 4 : ℝ) := by
    calc
      8 = (8 / c) * c := by field_simp
      _ ≤ (n : ℝ) ^ (1 / 4 : ℝ) * c :=
        mul_le_mul_of_nonneg_right hquarter (le_of_lt hc)
      _ = c * (n : ℝ) ^ (1 / 4 : ℝ) := by ring
  have hmain :
      8 * (n : ℝ) ^ (1 / 4 : ℝ) ≤
        c * Real.sqrt (n : ℝ) := by
    rw [hroot]
    have hmul := mul_le_mul_of_nonneg_right hcquarter hnroot
    nlinarith
  have hlog :=
    Real.log_le_rpow_div (Nat.cast_nonneg n)
      (by norm_num : (0 : ℝ) < (1 / 4 : ℝ))
  have hlog' :
      Real.log (n : ℝ) ≤ 4 * (n : ℝ) ^ (1 / 4 : ℝ) := by
    have h := hlog
    norm_num at h ⊢
    linarith
  have hexp : -c * Real.sqrt (n : ℝ) ≤
      -2 * Real.log (n : ℝ) := by
    linarith
  calc
    Real.exp (-c * Real.sqrt (n : ℝ))
        ≤ Real.exp (-2 * Real.log (n : ℝ)) :=
          Real.exp_le_exp.mpr hexp
    _ = ((n : ℝ) ^ 2)⁻¹ := by
      rw [show -2 * Real.log (n : ℝ) =
        -Real.log ((n : ℝ) ^ 2) by rw [Real.log_pow]; ring]
      rw [Real.exp_neg, Real.exp_log (by positivity)]


/-- Entrywise majorant for both signs of the noncentral alias. -/
theorem highBandKernelAliasPair_le_inv_sq
    (M U ξ : ℝ) (n : ℕ)
    (hM : 0 < M) (hU : 0 ≤ U) (hMU : 2 * U ≤ M)
    (hξ : |ξ| ≤ U)
    (hA : 8 ≤ highBandAliasScale M) :
    highBandKernelAliasPair M ξ n ≤
      2 * highBandAliasFourierConstant *
        Real.exp (-highBandAliasScale M / 2) *
        ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹) := by
  let m : ℝ := (n + 1 : ℕ)
  have hm1 : 1 ≤ m := by dsimp [m]; exact_mod_cast (show 1 ≤ n + 1 by omega)
  have hfreq := highBand_alias_frequency_abs_lower M U ξ n hM hU hMU hξ
  have hfreqLeft : m * (M / 2) ≤ |ξ - m * M| := by
    nlinarith [hfreq.1]
  have hfreqRight : m * (M / 2) ≤ |ξ + m * M| := by
    nlinarith [hfreq.2]
  have hsqrtLeft :
      Real.sqrt (m * (M / 2)) ≤
        Real.sqrt |ξ - m * M| :=
    Real.sqrt_le_sqrt hfreqLeft
  have hsqrtRight :
      Real.sqrt (m * (M / 2)) ≤
        Real.sqrt |ξ + m * M| :=
    Real.sqrt_le_sqrt hfreqRight
  have hsqrtMul :
      Real.sqrt (m * (M / 2)) =
        Real.sqrt m * Real.sqrt (M / 2) := by
    rw [Real.sqrt_mul (le_of_lt (by positivity : 0 < m))]
  have hscale : highBandAliasScale M =
      highBandAliasDecayConstant * Real.sqrt (M / 2) := rfl
  have hA0 : 0 ≤ highBandAliasDecayConstant :=
    le_of_lt highBandAliasDecayConstant_pos
  have hscaledLeft :
      highBandAliasScale M * Real.sqrt m ≤
        highBandAliasDecayConstant * Real.sqrt |ξ - m * M| := by
    calc
      highBandAliasScale M * Real.sqrt m =
          highBandAliasDecayConstant *
            Real.sqrt (m * (M / 2)) := by
              rw [hscale, hsqrtMul]
              ring
      _ ≤ highBandAliasDecayConstant * Real.sqrt |ξ - m * M| :=
        mul_le_mul_of_nonneg_left hsqrtLeft hA0
  have hscaledRight :
      highBandAliasScale M * Real.sqrt m ≤
        highBandAliasDecayConstant * Real.sqrt |ξ + m * M| := by
    calc
      highBandAliasScale M * Real.sqrt m =
          highBandAliasDecayConstant *
            Real.sqrt (m * (M / 2)) := by
              rw [hscale, hsqrtMul]
              ring
      _ ≤ highBandAliasDecayConstant * Real.sqrt |ξ + m * M| :=
        mul_le_mul_of_nonneg_left hsqrtRight hA0
  have hleftExp :
      Real.exp (-(highBandAliasDecayConstant *
        Real.sqrt |ξ - m * M|)) ≤
        Real.exp (-highBandAliasScale M * Real.sqrt m) :=
    Real.exp_le_exp.mpr (by rw [neg_mul]; exact neg_le_neg hscaledLeft)
  have hrightExp :
      Real.exp (-(highBandAliasDecayConstant *
        Real.sqrt |ξ + m * M|)) ≤
        Real.exp (-highBandAliasScale M * Real.sqrt m) :=
    Real.exp_le_exp.mpr (by rw [neg_mul]; exact neg_le_neg hscaledRight)
  have hpow :
      Real.exp (-highBandAliasScale M * Real.sqrt m) ≤
        Real.exp (-highBandAliasScale M / 2) * (m ^ 2)⁻¹ :=
    highBand_alias_exp_sqrt_le_inv_sq
      (highBandAliasScale M) m hA hm1
  have hFourierLeft :=
    highBandKernelComplexFourier_norm_le_exp (ξ - m * M)
  have hFourierRight :=
    highBandKernelComplexFourier_norm_le_exp (ξ + m * M)
  have hC0 : 0 ≤ highBandAliasFourierConstant :=
    le_of_lt highBandAliasFourierConstant_pos
  have hLeft :
      ‖highBandKernelComplexFourier (ξ - m * M)‖ ≤
        highBandAliasFourierConstant *
          (Real.exp (-highBandAliasScale M / 2) * (m ^ 2)⁻¹) := by
    calc
      ‖highBandKernelComplexFourier (ξ - m * M)‖
          ≤ highBandAliasFourierConstant *
              Real.exp (-(highBandAliasDecayConstant *
                Real.sqrt |ξ - m * M|)) := by
                simpa [highBandAliasFourierConstant,
                  highBandAliasDecayConstant] using hFourierLeft
      _ ≤ highBandAliasFourierConstant *
            Real.exp (-highBandAliasScale M * Real.sqrt m) :=
          mul_le_mul_of_nonneg_left hleftExp hC0
      _ ≤ highBandAliasFourierConstant *
            (Real.exp (-highBandAliasScale M / 2) * (m ^ 2)⁻¹) :=
          mul_le_mul_of_nonneg_left hpow hC0
  have hRight :
      ‖highBandKernelComplexFourier (ξ + m * M)‖ ≤
        highBandAliasFourierConstant *
          (Real.exp (-highBandAliasScale M / 2) * (m ^ 2)⁻¹) := by
    calc
      ‖highBandKernelComplexFourier (ξ + m * M)‖
          ≤ highBandAliasFourierConstant *
              Real.exp (-(highBandAliasDecayConstant *
                Real.sqrt |ξ + m * M|)) := by
                simpa [highBandAliasFourierConstant,
                  highBandAliasDecayConstant] using hFourierRight
      _ ≤ highBandAliasFourierConstant *
            Real.exp (-highBandAliasScale M * Real.sqrt m) :=
          mul_le_mul_of_nonneg_left hrightExp hC0
      _ ≤ highBandAliasFourierConstant *
            (Real.exp (-highBandAliasScale M / 2) * (m ^ 2)⁻¹) :=
          mul_le_mul_of_nonneg_left hpow hC0
  dsimp [highBandKernelAliasPair, m]
  linarith

/-- The reciprocal-square majorant on positive integers is summable. -/
theorem highBand_alias_reciprocal_sq_summable :
    Summable (fun n : ℕ => ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) := by
  have hbase : Summable (fun n : ℕ => ((n : ℝ) ^ 2)⁻¹) := by
    exact Real.summable_nat_pow_inv.mpr (by norm_num : 1 < 2)
  exact (summable_nat_add_iff 1).mpr hbase

/-- Positive/negative noncentral Fourier aliases, paired symmetrically. -/
noncomputable def highBandKernelAliasPairSeries (M ξ : ℝ) : ℝ :=
  ∑' n : ℕ, highBandKernelAliasPair M ξ n



/-- Absolute summability of the paired noncentral aliases. -/
theorem highBandKernelAliasPair_summable
    (M U ξ : ℝ)
    (hM : 0 < M) (hU : 0 ≤ U) (hMU : 2 * U ≤ M)
    (hξ : |ξ| ≤ U)
    (hA : 8 ≤ highBandAliasScale M) :
    Summable (fun n : ℕ => highBandKernelAliasPair M ξ n) := by
  let C : ℝ := 2 * highBandAliasFourierConstant *
    Real.exp (-highBandAliasScale M / 2)
  have hC : 0 ≤ C :=
    mul_nonneg (mul_nonneg (by norm_num) highBandAliasFourierConstant_pos.le)
      (Real.exp_pos _).le
  have hterm :
      ∀ n : ℕ, highBandKernelAliasPair M ξ n ≤
        C * ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹) := by
    intro n
    have h := highBandKernelAliasPair_le_inv_sq
      M U ξ n hM hU hMU hξ hA
    simpa [C, mul_assoc] using h
  exact Summable.of_norm_bounded
    (highBand_alias_reciprocal_sq_summable.mul_left C)
    (fun n => by
      have hn : 0 ≤ highBandKernelAliasPair M ξ n := by
        dsimp [highBandKernelAliasPair]
        positivity
      rw [Real.norm_eq_abs, abs_of_nonneg hn]
      exact hterm n)

/-- The two-sided high-band Fourier-alias series is summable and has an
explicit exponentially small majorant. This is the tail estimate to be
inserted once the exact trapezoidal/Poisson identity is proved. -/
theorem highBandKernelAliasPairSeries_le
    (M U ξ : ℝ)
    (hM : 0 < M) (hU : 0 ≤ U) (hMU : 2 * U ≤ M)
    (hξ : |ξ| ≤ U)
    (hA : 8 ≤ highBandAliasScale M) :
    highBandKernelAliasPairSeries M ξ ≤
      2 * highBandAliasFourierConstant *
        Real.exp (-highBandAliasScale M / 2) *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) := by
  let C : ℝ := 2 * highBandAliasFourierConstant *
    Real.exp (-highBandAliasScale M / 2)
  have hC : 0 ≤ C :=
    mul_nonneg (mul_nonneg (by norm_num) highBandAliasFourierConstant_pos.le)
      (Real.exp_pos _).le
  have hterm :
      ∀ n : ℕ, highBandKernelAliasPair M ξ n ≤
        C * ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹) := by
    intro n
    have h := highBandKernelAliasPair_le_inv_sq
      M U ξ n hM hU hMU hξ hA
    simpa [C, mul_assoc] using h
  have hdom := (highBand_alias_reciprocal_sq_summable).mul_left C
  have hsum :
      Summable (fun n : ℕ => highBandKernelAliasPair M ξ n) :=
    Summable.of_norm_bounded hdom (fun n => by
      have hn : 0 ≤ highBandKernelAliasPair M ξ n := by
        unfold highBandKernelAliasPair
        exact add_nonneg (norm_nonneg _) (norm_nonneg _)
      rw [Real.norm_eq_abs, abs_of_nonneg hn]
      exact hterm n)
  have hle := hsum.tsum_le_tsum hterm hdom
  dsimp [highBandKernelAliasPairSeries]
  calc
    (∑' n : ℕ, highBandKernelAliasPair M ξ n)
        ≤ ∑' n : ℕ, C * ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹) := hle
    _ = C * (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) := by
      rw [← tsum_mul_left]
    _ = 2 * highBandAliasFourierConstant *
        Real.exp (-highBandAliasScale M / 2) *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) := by
      rfl

/-- Explicit uniform alias bound once the frequency period dominates the
interior window. -/
theorem highBandKernelAliasPairSeries_le_explicit
    (M U ξ : ℝ)
    (hM : 0 < M) (hU : 0 ≤ U) (hMU : 2 * U ≤ M)
    (hξ : |ξ| ≤ U)
    (hA : 8 ≤ highBandAliasScale M) :
    highBandKernelAliasPairSeries M ξ ≤
      2 * highBandAliasFourierConstant *
        Real.exp (-highBandAliasScale M / 2) *
          (∑' n : ℕ, ((((n + 1 : ℕ) : ℝ) ^ 2)⁻¹)) := by
  exact highBandKernelAliasPairSeries_le
    M U ξ hM hU hMU hξ hA

end ThreeTen
end DirichletDivisor
