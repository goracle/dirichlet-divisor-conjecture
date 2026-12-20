module

public import DirichletDivisor.FrequencyLocalized.FixedPointWatson
public import DirichletDivisor.FrequencyLocalized.FixedPointPi
public import DirichletDivisor.FrequencyLocalized.FixedPointRecipSqrt

@[expose] public section

set_option linter.style.whitespace false

/-!
# Inputs of the fixed-point Watson program from exact rational data

For rational `σ = sn/sd` and `v = vn/vd` (positive), `ρ = σ/(2πv²)` and `rate⁻¹ = (1-i)·√2/(4πv)`
are produced by a *single* rounded integer division each, using `π̂ = piFx P / 2^P` and
`√2 ≈ sqrt2Fx Q / 2^Q`.  The errors are explicit:

* `|ρre/2^p - ρ| ≤ 2^{-(p+1)} + σ·eπ/(12 v²)`, with `eπ = 20(P+1)/2^P`;
* `rate⁻¹` likewise (`ratInvRe`), and `‖rate⁻¹‖ ≤ 1/(6v)`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem pow_ge_aux (P : ℕ) (hP : 10 ≤ P) : 20 * (P + 1) ≤ 2 ^ P ∧ 20 ≤ 2 ^ P := by
  induction P, hP using Nat.le_induction with
  | base => norm_num
  | succ P hP ih =>
    obtain ⟨h1, h2⟩ := ih
    rw [pow_succ]
    constructor <;> omega

theorem piErr_le_one (P : ℕ) (hP : 10 ≤ P) : 20 * ((P : ℝ) + 1) / 2 ^ P ≤ 1 := by
  have h : (20 : ℝ) * ((P : ℝ) + 1) ≤ 2 ^ P := by exact_mod_cast (pow_ge_aux P hP).1
  rw [div_le_one (by positivity)]
  exact h

theorem piHat_ge_two (P : ℕ) (hP : 10 ≤ P) : 2 ≤ (piFx P : ℝ) / 2 ^ P := by
  have h := piFx_error P
  have h1 := piErr_le_one P hP
  have h3 := Real.pi_gt_three
  rw [abs_le] at h
  linarith [h.1]

/-- `ρre`: `2^p σ / (2 π̂ v²)` rounded, `σ = sn/sd`, `v = vn/vd`, `π̂ = piFx P / 2^P`. -/
def rhoRe (p P : ℕ) (sn vn : ℤ) (sd vd : ℕ) : ℤ :=
  GFx.rdivG (2 ^ p * sn * 2 ^ P * (vd : ℤ) ^ 2) (2 * (sd : ℤ) * piFx P * vn ^ 2)

theorem rhoRe_error (p P : ℕ) (hP : 10 ≤ P) (sn vn : ℤ) (sd vd : ℕ)
    (hsn : 0 < sn) (hvn : 0 < vn) (hsd : 0 < sd) (hvd : 0 < vd) (σ v : ℝ)
    (hσ : σ = (sn : ℝ) / sd) (hv : v = (vn : ℝ) / vd) :
    |(rhoRe p P sn vn sd vd : ℝ) / 2 ^ p - σ / (2 * Real.pi * v ^ 2)| ≤
      1 / 2 ^ (p + 1) + σ * (20 * ((P : ℝ) + 1) / 2 ^ P) / (12 * v ^ 2) := by
  have hD2 : (0 : ℝ) < 2 ^ P := by positivity
  have hDp : (0 : ℝ) < 2 ^ p := by positivity
  have hsn' : (0 : ℝ) < sn := by exact_mod_cast hsn
  have hvn' : (0 : ℝ) < vn := by exact_mod_cast hvn
  have hsd' : (0 : ℝ) < sd := by exact_mod_cast hsd
  have hvd' : (0 : ℝ) < vd := by exact_mod_cast hvd
  have hge := piHat_ge_two P hP
  have hPipos : (0 : ℝ) < (piFx P : ℝ) := by
    have : (2 : ℝ) * 2 ^ P ≤ (piFx P : ℝ) := by rwa [le_div_iff₀ hD2] at hge
    linarith
  have hPiZ : 0 < piFx P := by exact_mod_cast hPipos
  have hDz : (0 : ℤ) < 2 * (sd : ℤ) * piFx P * vn ^ 2 := by positivity
  have h1 := GFx.rdivG_error (2 ^ p * sn * 2 ^ P * (vd : ℤ) ^ 2)
    (2 * (sd : ℤ) * piFx P * vn ^ 2) hDz
  push_cast at h1
  have hσpos : 0 < σ := by rw [hσ]; positivity
  have hvpos : 0 < v := by rw [hv]; positivity
  set eπ : ℝ := 20 * ((P : ℝ) + 1) / 2 ^ P with heπ
  have heπ0 : 0 ≤ eπ := by positivity
  have hpi3 : (3 : ℝ) < Real.pi := Real.pi_gt_three
  have hpierr : |(piFx P : ℝ) / 2 ^ P - Real.pi| ≤ eπ := piFx_error P
  obtain ⟨πh, hπh⟩ : ∃ πh : ℝ, πh = (piFx P : ℝ) / 2 ^ P := ⟨_, rfl⟩
  rw [← hπh] at hge hpierr
  have hπh0 : 0 < πh := by linarith
  have hπ0 : 0 < Real.pi := by linarith
  -- the unrounded value
  have hhat : (2 ^ p * (sn : ℝ) * 2 ^ P * (vd : ℝ) ^ 2) /
      (2 * (sd : ℝ) * (piFx P : ℝ) * (vn : ℝ) ^ 2) / 2 ^ p =
      σ / (2 * πh * v ^ 2) := by
    rw [hσ, hv, hπh]
    have := hPipos.ne'
    field_simp
  have hA : |(rhoRe p P sn vn sd vd : ℝ) / 2 ^ p - σ / (2 * πh * v ^ 2)| ≤ 1 / 2 ^ (p + 1) := by
    rw [← hhat]
    have e : (rhoRe p P sn vn sd vd : ℝ) / 2 ^ p -
        (2 ^ p * (sn : ℝ) * 2 ^ P * (vd : ℝ) ^ 2) /
          (2 * (sd : ℝ) * (piFx P : ℝ) * (vn : ℝ) ^ 2) / 2 ^ p =
        ((rhoRe p P sn vn sd vd : ℝ) - (2 ^ p * (sn : ℝ) * 2 ^ P * (vd : ℝ) ^ 2) /
          (2 * (sd : ℝ) * (piFx P : ℝ) * (vn : ℝ) ^ 2)) / 2 ^ p := by ring
    rw [e, abs_div, abs_of_pos hDp, div_le_iff₀ hDp]
    have hh : 1 / (2 : ℝ) ^ (p + 1) * 2 ^ p = 1 / 2 := by
      rw [pow_succ]; field_simp
    unfold rhoRe
    linarith
  -- π̂ versus π
  obtain ⟨a, ha⟩ : ∃ a : ℝ, a = σ / (2 * v ^ 2) := ⟨_, rfl⟩
  have ha0 : 0 ≤ a := by rw [ha]; positivity
  have e1 : σ / (2 * πh * v ^ 2) = a / πh := by rw [ha]; field_simp
  have e2 : σ / (2 * Real.pi * v ^ 2) = a / Real.pi := by rw [ha]; field_simp
  have hprod : 6 ≤ πh * Real.pi := by nlinarith
  have hB : |σ / (2 * πh * v ^ 2) - σ / (2 * Real.pi * v ^ 2)| ≤
      σ * eπ / (12 * v ^ 2) := by
    rw [e1, e2]
    have key : a / πh - a / Real.pi = a * (Real.pi - πh) / (πh * Real.pi) := by
      field_simp
    rw [key, abs_div, abs_mul, abs_of_nonneg ha0, abs_of_pos (by positivity : 0 < πh * Real.pi),
      div_le_iff₀ (by positivity)]
    have hpe : |Real.pi - πh| ≤ eπ := by rw [abs_sub_comm]; exact hpierr
    have s1 : a * |Real.pi - πh| ≤ a * eπ := mul_le_mul_of_nonneg_left hpe ha0
    have s2 : a * eπ ≤ a * eπ / 6 * (πh * Real.pi) := by
      have : a * eπ / 6 * 6 ≤ a * eπ / 6 * (πh * Real.pi) :=
        mul_le_mul_of_nonneg_left hprod (by positivity)
      linarith
    have s3 : a * eπ / 6 = σ * eπ / (12 * v ^ 2) := by rw [ha]; field_simp; ring
    rw [← s3]
    linarith
  calc |(rhoRe p P sn vn sd vd : ℝ) / 2 ^ p - σ / (2 * Real.pi * v ^ 2)|
      ≤ |(rhoRe p P sn vn sd vd : ℝ) / 2 ^ p - σ / (2 * πh * v ^ 2)| +
        |σ / (2 * πh * v ^ 2) - σ / (2 * Real.pi * v ^ 2)| := abs_sub_le _ _ _
    _ ≤ _ := add_le_add hA hB

/-- `‖rate⁻¹‖ = 1/(2πv)` for `v > 0`. -/
theorem norm_rate_inv (v : ℝ) (hv : 0 < v) : ‖(mordellRate v)⁻¹‖ = 1 / (2 * Real.pi * v) := by
  rw [norm_inv]
  unfold mordellRate
  rw [norm_mul, mordellTheta_norm_eq_one, mul_one, Complex.norm_real, Real.norm_eq_abs,
    abs_of_pos (by positivity [Real.pi_pos])]
  ring

theorem norm_rate_inv_le (v : ℝ) (hv : 0 < v) : ‖(mordellRate v)⁻¹‖ ≤ 1 / (6 * v) := by
  rw [norm_rate_inv v hv]
  have h3 : (3 : ℝ) < Real.pi := Real.pi_gt_three
  rw [div_le_div_iff₀ (by positivity [Real.pi_pos]) (by positivity)]
  nlinarith

end ThreeTen
end DirichletDivisor
