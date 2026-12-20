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

/-- `rate⁻¹ = c·(1 - i)` with `c = √2/(4πv)`. -/
theorem rate_inv_eq (v : ℝ) (hv : 0 < v) :
    (mordellRate v)⁻¹ =
      ((Real.sqrt 2 / (4 * Real.pi * v) : ℝ) : ℂ) * (1 - Complex.I) := by
  have hpi := Real.pi_pos
  have h2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have hK : 2 * Real.pi * v * Real.sqrt 2 * (Real.sqrt 2 / (4 * Real.pi * v)) = 1 := by
    calc 2 * Real.pi * v * Real.sqrt 2 * (Real.sqrt 2 / (4 * Real.pi * v))
        = (2 * Real.pi * v) * (Real.sqrt 2 * Real.sqrt 2) / (4 * Real.pi * v) := by ring
      _ = (2 * Real.pi * v * 2) / (4 * Real.pi * v) := by rw [h2]
      _ = 1 := by
        have : 2 * Real.pi * v * 2 = 4 * Real.pi * v := by ring
        rw [this]
        exact div_self (by positivity)
  apply inv_eq_of_mul_eq_one_right
  have hI : (1 + Complex.I) * (1 - Complex.I) = 2 := by
    linear_combination (-1 : ℂ) * Complex.I_sq
  have e : mordellRate v * (((Real.sqrt 2 / (4 * Real.pi * v) : ℝ) : ℂ) * (1 - Complex.I)) =
      ((2 * Real.pi * v * Real.sqrt 2 * (Real.sqrt 2 / (4 * Real.pi * v)) : ℝ) : ℂ) *
        (((1 + Complex.I) * (1 - Complex.I)) / 2) := by
    unfold mordellRate
    rw [mordellTheta_eq]
    push_cast
    ring
  rw [e, hK, hI]
  norm_num

/-- Fixed-point `rate⁻¹`: `⟨r, -r⟩` with `r ≈ 2^p √2/(4πv)`. -/
def ratInvRe (p P Q : ℕ) (vn : ℤ) (vd : ℕ) : ℤ :=
  GFx.rdivG (2 ^ p * (sqrt2Fx Q : ℤ) * 2 ^ P * (vd : ℤ)) (4 * 2 ^ Q * piFx P * vn)

def ratInvFx (p P Q : ℕ) (vn : ℤ) (vd : ℕ) : GFx :=
  ⟨ratInvRe p P Q vn vd, -ratInvRe p P Q vn vd⟩

theorem ratInvRe_error (p P Q : ℕ) (hP : 10 ≤ P) (vn : ℤ) (vd : ℕ) (hvn : 0 < vn)
    (hvd : 0 < vd) (v : ℝ) (hv : v = (vn : ℝ) / vd) :
    |(ratInvRe p P Q vn vd : ℝ) / 2 ^ p - Real.sqrt 2 / (4 * Real.pi * v)| ≤
      1 / 2 ^ (p + 1) +
        (4 * (1 / 2 ^ Q) + 3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P)) / (24 * v) := by
  have hD2 : (0 : ℝ) < 2 ^ P := by positivity
  have hDp : (0 : ℝ) < 2 ^ p := by positivity
  have hDQ : (0 : ℝ) < 2 ^ Q := by positivity
  have hvn' : (0 : ℝ) < vn := by exact_mod_cast hvn
  have hvd' : (0 : ℝ) < vd := by exact_mod_cast hvd
  have hvpos : 0 < v := by rw [hv]; positivity
  have hge := piHat_ge_two P hP
  have hPipos : (0 : ℝ) < (piFx P : ℝ) := by
    have : (2 : ℝ) * 2 ^ P ≤ (piFx P : ℝ) := by rwa [le_div_iff₀ hD2] at hge
    linarith
  have hPiZ : 0 < piFx P := by exact_mod_cast hPipos
  have hDz : (0 : ℤ) < 4 * 2 ^ Q * piFx P * vn := by positivity
  have h1 := GFx.rdivG_error (2 ^ p * (sqrt2Fx Q : ℤ) * 2 ^ P * (vd : ℤ))
    (4 * 2 ^ Q * piFx P * vn) hDz
  push_cast at h1
  set eπ : ℝ := 20 * ((P : ℝ) + 1) / 2 ^ P with heπ
  have heπ0 : 0 ≤ eπ := by positivity
  have hpi3 : (3 : ℝ) < Real.pi := Real.pi_gt_three
  have hpi4 : Real.pi ≤ 4 := Real.pi_le_four
  have hpierr : |(piFx P : ℝ) / 2 ^ P - Real.pi| ≤ eπ := piFx_error P
  obtain ⟨πh, hπh⟩ : ∃ πh : ℝ, πh = (piFx P : ℝ) / 2 ^ P := ⟨_, rfl⟩
  rw [← hπh] at hge hpierr
  have hπh0 : 0 < πh := by linarith
  have hπ0 : 0 < Real.pi := by linarith
  obtain ⟨hsl, hsu⟩ := sqrt2Fx_bounds Q
  obtain ⟨sh, hsh⟩ : ∃ sh : ℝ, sh = (sqrt2Fx Q : ℝ) / 2 ^ Q := ⟨_, rfl⟩
  rw [← hsh] at hsl
  have hsu' : Real.sqrt 2 < sh + 1 / 2 ^ Q := by
    have : ((sqrt2Fx Q : ℝ) + 1) / 2 ^ Q = sh + 1 / 2 ^ Q := by rw [hsh]; ring
    rw [this] at hsu; exact hsu
  have h2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have hs0 := Real.sqrt_nonneg 2
  have hs32 : Real.sqrt 2 ≤ 3 / 2 := by nlinarith
  have hsherr : |sh - Real.sqrt 2| ≤ 1 / 2 ^ Q := by
    rw [abs_le]; constructor <;> linarith
  have hshpos : 0 ≤ sh := by rw [hsh]; positivity
  have hhat : (2 ^ p * (sqrt2Fx Q : ℝ) * 2 ^ P * (vd : ℝ)) /
      (4 * 2 ^ Q * (piFx P : ℝ) * (vn : ℝ)) / 2 ^ p = sh / (4 * πh * v) := by
    rw [hsh, hπh, hv]
    have := hPipos.ne'
    field_simp
  have hA : |(ratInvRe p P Q vn vd : ℝ) / 2 ^ p - sh / (4 * πh * v)| ≤ 1 / 2 ^ (p + 1) := by
    rw [← hhat]
    have e : (ratInvRe p P Q vn vd : ℝ) / 2 ^ p -
        (2 ^ p * (sqrt2Fx Q : ℝ) * 2 ^ P * (vd : ℝ)) /
          (4 * 2 ^ Q * (piFx P : ℝ) * (vn : ℝ)) / 2 ^ p =
        ((ratInvRe p P Q vn vd : ℝ) - (2 ^ p * (sqrt2Fx Q : ℝ) * 2 ^ P * (vd : ℝ)) /
          (4 * 2 ^ Q * (piFx P : ℝ) * (vn : ℝ))) / 2 ^ p := by ring
    rw [e, abs_div, abs_of_pos hDp, div_le_iff₀ hDp]
    have hh : 1 / (2 : ℝ) ^ (p + 1) * 2 ^ p = 1 / 2 := by
      rw [pow_succ]; field_simp
    unfold ratInvRe
    linarith
  -- second error: sh/(4 πh v) versus √2/(4 π v)
  obtain ⟨Z, hZ⟩ : ∃ Z : ℝ, Z = sh * Real.pi - Real.sqrt 2 * πh := ⟨_, rfl⟩
  have hZb : |Z| ≤ 4 * (1 / 2 ^ Q) + 3 / 2 * eπ := by
    have e : Z = (sh - Real.sqrt 2) * Real.pi + Real.sqrt 2 * (Real.pi - πh) := by
      rw [hZ]; ring
    have hpe : |Real.pi - πh| ≤ eπ := by rw [abs_sub_comm]; exact hpierr
    rw [e]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_of_pos hπ0, abs_of_nonneg hs0]
    have t1 : |sh - Real.sqrt 2| * Real.pi ≤ (1 / 2 ^ Q) * 4 :=
      mul_le_mul hsherr hpi4 hπ0.le (by positivity)
    have t2 : Real.sqrt 2 * |Real.pi - πh| ≤ 3 / 2 * eπ :=
      mul_le_mul hs32 hpe (abs_nonneg _) (by norm_num)
    linarith
  have hprod : 6 ≤ πh * Real.pi := by nlinarith
  have hB : |sh / (4 * πh * v) - Real.sqrt 2 / (4 * Real.pi * v)| ≤
      (4 * (1 / 2 ^ Q) + 3 / 2 * eπ) / (24 * v) := by
    have key : sh / (4 * πh * v) - Real.sqrt 2 / (4 * Real.pi * v) =
        Z / (4 * v * (πh * Real.pi)) := by
      rw [hZ]; field_simp
    rw [key, abs_div, abs_of_pos (by positivity : 0 < 4 * v * (πh * Real.pi)),
      div_le_iff₀ (by positivity)]
    have hW : 0 ≤ (4 * (1 / 2 ^ Q) + 3 / 2 * eπ) := by positivity
    have : (4 * (1 / 2 ^ Q) + 3 / 2 * eπ) / (24 * v) * (24 * v) ≤
        (4 * (1 / 2 ^ Q) + 3 / 2 * eπ) / (24 * v) * (4 * v * (πh * Real.pi)) :=
      mul_le_mul_of_nonneg_left (by nlinarith) (by positivity)
    have e : (4 * (1 / 2 ^ Q) + 3 / 2 * eπ) / (24 * v) * (24 * v) =
        4 * (1 / 2 ^ Q) + 3 / 2 * eπ := by field_simp
    linarith
  calc |(ratInvRe p P Q vn vd : ℝ) / 2 ^ p - Real.sqrt 2 / (4 * Real.pi * v)|
      ≤ |(ratInvRe p P Q vn vd : ℝ) / 2 ^ p - sh / (4 * πh * v)| +
        |sh / (4 * πh * v) - Real.sqrt 2 / (4 * Real.pi * v)| := abs_sub_le _ _ _
    _ ≤ _ := add_le_add hA hB

theorem ratInvFx_error (p P Q : ℕ) (hP : 10 ≤ P) (vn : ℤ) (vd : ℕ) (hvn : 0 < vn)
    (hvd : 0 < vd) (v : ℝ) (hv : v = (vn : ℝ) / vd) :
    ‖GFx.val p (ratInvFx p P Q vn vd) - (mordellRate v)⁻¹‖ ≤
      2 * (1 / 2 ^ (p + 1) +
        (4 * (1 / 2 ^ Q) + 3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P)) / (24 * v)) := by
  have hvn' : (0 : ℝ) < vn := by exact_mod_cast hvn
  have hvd' : (0 : ℝ) < vd := by exact_mod_cast hvd
  have hvpos : 0 < v := by rw [hv]; positivity
  have h := ratInvRe_error p P Q hP vn vd hvn hvd v hv
  set γ : ℝ := 1 / 2 ^ (p + 1) +
    (4 * (1 / 2 ^ Q) + 3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P)) / (24 * v) with hγ
  have hγ0 : 0 ≤ γ := by rw [hγ]; positivity
  rw [rate_inv_eq v hvpos]
  generalize Real.sqrt 2 / (4 * Real.pi * v) = c at h ⊢
  apply GFx.norm_le_of_parts _ _ (by linarith)
  · have e : (GFx.val p (ratInvFx p P Q vn vd) -
        (c : ℂ) * (1 - Complex.I)).re =
        (ratInvRe p P Q vn vd : ℝ) / 2 ^ p - c := by
      simp [GFx.val, ratInvFx] <;> ring
    rw [e]
    linarith [(abs_le.1 h).1, (abs_le.1 h).2, abs_le.1 h]
  · have e : (GFx.val p (ratInvFx p P Q vn vd) -
        (c : ℂ) * (1 - Complex.I)).im =
        -((ratInvRe p P Q vn vd : ℝ) / 2 ^ p - c) := by
      simp [GFx.val, ratInvFx] <;> ring
    rw [e, abs_neg]
    linarith [(abs_le.1 h).1, (abs_le.1 h).2, abs_le.1 h]

/-- **Fixed-point Watson evaluator from rational data.**  For `σ = sn/sd`, `v = vn/vd`, the integer
program `watsonFx p N (rhoRe …) (ratInvFx …)` approximates `watsonApprox σ v N`, with every error
term explicit.  The two side conditions are the regime hypotheses (`2Nρ ≤ 1/2` follows from
`4N+2 ≤ w`; the second is an accuracy requirement on the chosen `p, P`). -/
theorem watsonEval_error (p P Q N : ℕ) (hP : 10 ≤ P) (sn vn : ℤ) (sd vd : ℕ)
    (hsn : 0 < sn) (hvn : 0 < vn) (hsd : 0 < sd) (hvd : 0 < vd) (σ v : ℝ)
    (hσ : σ = (sn : ℝ) / sd) (hv : v = (vn : ℝ) / vd)
    (hρ : 2 * (N : ℝ) * (σ / (2 * Real.pi * v ^ 2)) ≤ 1 / 2)
    (hγ : 2 * (N : ℝ) *
      (1 / 2 ^ (p + 1) + σ * (20 * ((P : ℝ) + 1) / 2 ^ P) / (12 * v ^ 2)) ≤ 1 / 4) :
    ‖GFx.val p (GFx.watsonFx p N (rhoRe p P sn vn sd vd) (ratInvFx p P Q vn vd)) -
        watsonApprox σ v N‖ ≤
      1 / 2 ^ p +
        (1 / (6 * v) + 2 * (1 / 2 ^ (p + 1) +
            (4 * (1 / 2 ^ Q) + 3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P)) / (24 * v))) *
          ((N : ℝ) * (4 * (2 * (N : ℝ) *
            (1 / 2 ^ (p + 1) + σ * (20 * ((P : ℝ) + 1) / 2 ^ P) / (12 * v ^ 2)) +
              1 / 2 ^ p))) +
        2 * (1 / 2 ^ (p + 1) +
            (4 * (1 / 2 ^ Q) + 3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P)) / (24 * v)) * (N : ℝ) := by
  have hsn' : (0 : ℝ) < sn := by exact_mod_cast hsn
  have hvn' : (0 : ℝ) < vn := by exact_mod_cast hvn
  have hsd' : (0 : ℝ) < sd := by exact_mod_cast hsd
  have hvd' : (0 : ℝ) < vd := by exact_mod_cast hvd
  have hσ0 : 0 < σ := by rw [hσ]; positivity
  have hv0 : 0 < v := by rw [hv]; positivity
  exact watsonFx_error σ v hv0 hσ0 p N (rhoRe p P sn vn sd vd) (ratInvFx p P Q vn vd)
    (1 / 2 ^ (p + 1) + σ * (20 * ((P : ℝ) + 1) / 2 ^ P) / (12 * v ^ 2))
    (2 * (1 / 2 ^ (p + 1) +
      (4 * (1 / 2 ^ Q) + 3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P)) / (24 * v)))
    (1 / (6 * v)) hρ (rhoRe_error p P hP sn vn sd vd hsn hvn hsd hvd σ v hσ hv) hγ
    (by positivity) (ratInvFx_error p P Q hP vn vd hvn hvd v hv) (by positivity)
    (norm_rate_inv_le v hv0)

end ThreeTen
end DirichletDivisor
