module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralFixedPoint
public import DirichletDivisor.FrequencyLocalized.FixedPointRecipSqrt
public import DirichletDivisor.FrequencyLocalized.FixedPointPi

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open GFx

/-- A real fixed-point denominator for the integrated Fourier-mode factor
1/(πm). At precision q, piFx q represents an approximation to π·2^q. -/
def highBandEtaSpectralPiModeDenominator (q m : ℕ) : GFx :=
  ⟨(m : ℤ) * piFx q, 0⟩

/-- The fixed-point denominator represents m*piFx(q)/2^q exactly. -/
theorem val_highBandEtaSpectralPiModeDenominator
    (q m : ℕ) :
    val q (highBandEtaSpectralPiModeDenominator q m) =
      (((m : ℝ) * (piFx q : ℝ) / (2 : ℝ) ^ q : ℝ) : ℂ) := by
  apply Complex.ext
  · simp [val, highBandEtaSpectralPiModeDenominator]
    ring
  · simp [val, highBandEtaSpectralPiModeDenominator]

/-- The Machin approximation to pi is above 2 at every precision q >= 8.
The crude bound 20(q+1) <= 2^q is sufficient. -/
theorem piFx_scaled_gt_two
    (q : ℕ) (hq : 8 ≤ q) :
    2 < (piFx q : ℝ) / (2 : ℝ) ^ q := by
  have hnat : 20 * (q + 1) ≤ 2 ^ q := by
    induction q, hq using Nat.le_induction with
    | base =>
        norm_num
    | succ q hq ih =>
        have hstep : 20 * (q + 1 + 1) ≤ 2 * (20 * (q + 1)) := by omega
        calc
          20 * (q + 1 + 1) ≤ 2 * (20 * (q + 1)) := hstep
          _ ≤ 2 * 2 ^ q := Nat.mul_le_mul_left 2 ih
          _ = 2 ^ (q + 1) := by rw [pow_succ]; ring
  have hnum : 20 * ((q : ℝ) + 1) ≤ (2 : ℝ) ^ q := by
    exact_mod_cast hnat
  have hden : 0 < (2 : ℝ) ^ q := by positivity
  have hsmall :
      20 * ((q : ℝ) + 1) / (2 : ℝ) ^ q ≤ 1 := by
    apply (div_le_iff₀ hden).2
    simpa using hnum
  have hpiErr := piFx_error q
  have hpiLower := (abs_le.mp hpiErr).1
  have hpi3 : 3 < Real.pi := Real.pi_gt_three
  linarith

/-- In particular, the integer denominator used by the fixed-point
reciprocal is strictly positive. -/
theorem piFx_pos_of_eight_le
    (q : ℕ) (hq : 8 ≤ q) : 0 < piFx q := by
  have hden : 0 < (2 : ℝ) ^ q := by positivity
  have hscaled := piFx_scaled_gt_two q hq
  have hreal : 0 < (piFx q : ℝ) :=
    (lt_div_iff₀ hden).1 (by linarith)
  exact_mod_cast hreal

/-- The rounded reciprocal of πm, represented at scale 2^-q. It uses the
generic fixed-point complex reciprocal, not an external inverse oracle. -/
noncomputable def highBandEtaSpectralInversePiMode
    (q m : ℕ) : GFx :=
  GFx.recip q (highBandEtaSpectralPiModeDenominator q m)

/-- Fixed-point construction of the integrated-mode scalar 1/(πm).
The error consists of one reciprocal rounding and the certified Machin-π
error, amplified by the mode number m. -/
theorem highBandEtaSpectralInversePiMode_error
    (q m : ℕ) (hq : 8 ≤ q) (hm : 0 < m) :
    ‖val q (highBandEtaSpectralInversePiMode q m) -
      (((Real.pi * (m : ℝ))⁻¹ : ℝ) : ℂ)‖ ≤
      1 / 2 ^ q +
        (m : ℝ) * (20 * ((q : ℝ) + 1) / 2 ^ q) := by
  let d : GFx := highBandEtaSpectralPiModeDenominator q m
  let A : ℝ := (m : ℝ) * (piFx q : ℝ) / (2 : ℝ) ^ q
  let B : ℝ := Real.pi * (m : ℝ)
  let ε : ℝ := 20 * ((q : ℝ) + 1) / (2 : ℝ) ^ q
  have hmR : 0 < (m : ℝ) := by exact_mod_cast hm
  have hmOne : 1 ≤ (m : ℝ) := by exact_mod_cast (show 1 ≤ m by omega)
  have hpiApprox := piFx_scaled_gt_two q hq
  have hpiReal : 0 < (piFx q : ℝ) :=
    (lt_div_iff₀ (by positivity : (0 : ℝ) < (2 : ℝ) ^ q)).1 (by linarith)
  have hmInt : 0 < (m : ℤ) := by exact_mod_cast hm
  have hpiInt : 0 < piFx q := piFx_pos_of_eight_le q hq
  have hdenInt : 0 < d.re * d.re + d.im * d.im := by
    dsimp [d, highBandEtaSpectralPiModeDenominator]
    simp
    positivity
  have hvalD :
      val q d = (A : ℂ) := by
    dsimp [d, A]
    exact val_highBandEtaSpectralPiModeDenominator q m
  have hApos : 0 < A := by
    dsimp [A]
    exact div_pos (mul_pos hmR hpiReal) (by positivity)
  have hBpos : 0 < B := by
    dsimp [B]
    exact mul_pos Real.pi_pos hmR
  have hAlo : 2 * (m : ℝ) ≤ A := by
    have h := mul_le_mul_of_nonneg_left
      (le_of_lt hpiApprox) hmR.le
    have heq :
        (m : ℝ) * ((piFx q : ℝ) / (2 : ℝ) ^ q) = A := by
      dsimp [A]
      ring
    rw [← heq]
    exact h
  have hBlo : 3 * (m : ℝ) ≤ B := by
    dsimp [B]
    exact mul_le_mul_of_nonneg_right
      (le_of_lt Real.pi_gt_three) hmR.le
  have hprodMul :
      (2 * (m : ℝ)) * (3 * (m : ℝ)) ≤ A * B :=
    mul_le_mul hAlo hBlo (by positivity) hApos.le
  have hprod : 1 ≤ A * B := by
    calc
      1 ≤ (2 * (m : ℝ)) * (3 * (m : ℝ)) := by nlinarith
      _ ≤ A * B := hprodMul
  have hpiError : |(piFx q : ℝ) / (2 : ℝ) ^ q - Real.pi| ≤ ε := by
    simpa [ε] using piFx_error q
  have hAdiff : A - B =
      (m : ℝ) * ((piFx q : ℝ) / (2 : ℝ) ^ q - Real.pi) := by
    dsimp [A, B]
    ring
  have hAerr : |A - B| ≤ (m : ℝ) * ε := by
    rw [hAdiff, abs_mul, abs_of_pos hmR]
    exact mul_le_mul_of_nonneg_left hpiError hmR.le
  have hInvEq : A⁻¹ - B⁻¹ = (B - A) / (A * B) := by
    field_simp [ne_of_gt hApos, ne_of_gt hBpos]
  have hInvErr : |A⁻¹ - B⁻¹| ≤ (m : ℝ) * ε := by
    rw [hInvEq, abs_div, abs_of_pos (mul_pos hApos hBpos)]
    apply (div_le_iff₀ (mul_pos hApos hBpos)).2
    have hnum : |B - A| ≤ (m : ℝ) * ε := by
      simpa [abs_sub_comm] using hAerr
    have hnonneg : 0 ≤ (m : ℝ) * ε := by
      dsimp [ε]
      positivity
    have hden :
        (m : ℝ) * ε ≤ (m : ℝ) * ε * (A * B) := by
      calc
        (m : ℝ) * ε = (m : ℝ) * ε * 1 := by ring
        _ ≤ (m : ℝ) * ε * (A * B) :=
          mul_le_mul_of_nonneg_left hprod hnonneg
    exact le_trans hnum hden
  have hrecip := GFx.recip_error q d hdenInt
  have hrecip' :
      ‖val q (GFx.recip q d) - ((A⁻¹ : ℝ) : ℂ)‖ ≤
        1 / 2 ^ q := by
    simpa only [hvalD, Complex.ofReal_inv] using hrecip
  have hscalar :
      ‖((A⁻¹ : ℝ) : ℂ) - ((B⁻¹ : ℝ) : ℂ)‖ ≤
        (m : ℝ) * ε := by
    rw [← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
    exact hInvErr
  calc
    ‖val q (highBandEtaSpectralInversePiMode q m) -
        (((B⁻¹ : ℝ) : ℂ))‖
      ≤ ‖val q (GFx.recip q d) - ((A⁻¹ : ℝ) : ℂ)‖ +
          ‖((A⁻¹ : ℝ) : ℂ) - ((B⁻¹ : ℝ) : ℂ)‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ q + (m : ℝ) * ε :=
      add_le_add hrecip' hscalar
    _ = 1 / 2 ^ q +
        (m : ℝ) * (20 * ((q : ℝ) + 1) / 2 ^ q) := by
      rfl

end ThreeTen
end DirichletDivisor
