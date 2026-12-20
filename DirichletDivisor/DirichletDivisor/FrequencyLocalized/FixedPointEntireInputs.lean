module

public import DirichletDivisor.FrequencyLocalized.FixedPointEntire
public import DirichletDivisor.FrequencyLocalized.FixedPointPi
public import DirichletDivisor.FrequencyLocalized.FixedPointRecipSqrt

@[expose] public section

set_option linter.style.whitespace false

/-!
# Inputs for the entire-series program

Integer square roots of rationals, the starting values `E0 ≈ term 0 = 1/(2√σ)` and
`O0 ≈ term 1 = -(v/σ) θ`, and the fixed-point approximation of `w = π v²/σ`,
for rational `σ = sn/sd`, `v = vn/vd`.  Combined with `entireFx_error` this gives a complete
integer program for `entireApprox` with an explicit error bound.
-/

namespace DirichletDivisor
namespace ThreeTen

open GFx

/-- `⌊√(n/d) · 2^p⌋` by integer arithmetic. -/
def sqrtRatFx (p n d : ℕ) : ℕ := Nat.sqrt (n * 4 ^ p / d)

theorem sqrtRatFx_bounds (p n d : ℕ) (hd : 0 < d) :
    (sqrtRatFx p n d : ℝ) / 2 ^ p ≤ Real.sqrt ((n : ℝ) / d) ∧
      Real.sqrt ((n : ℝ) / d) < ((sqrtRatFx p n d : ℝ) + 1) / 2 ^ p := by
  have hD : (0 : ℝ) < 2 ^ p := by positivity
  have hdR : (0 : ℝ) < d := by exact_mod_cast hd
  have h4 : (4 : ℝ) ^ p = (2 ^ p) ^ 2 := by
    rw [← pow_mul, mul_comm, pow_mul]; norm_num
  obtain ⟨q, hq⟩ : ∃ q, q = n * 4 ^ p / d := ⟨_, rfl⟩
  unfold sqrtRatFx
  rw [← hq]
  have hle : q * d ≤ n * 4 ^ p := by rw [hq]; exact Nat.div_mul_le_self _ _
  have hlt : n * 4 ^ p < (q + 1) * d := by
    have h1 := Nat.div_add_mod (n * 4 ^ p) d
    have h2 := Nat.mod_lt (n * 4 ^ p) hd
    rw [← hq] at h1
    nlinarith
  have hss : Nat.sqrt q * Nat.sqrt q ≤ q := Nat.sqrt_le q
  have hqlt : q < (Nat.sqrt q + 1) * (Nat.sqrt q + 1) := Nat.lt_succ_sqrt q
  have hlow : Nat.sqrt q * Nat.sqrt q * d ≤ n * 4 ^ p :=
    le_trans (Nat.mul_le_mul_right d hss) hle
  have hup : n * 4 ^ p < (Nat.sqrt q + 1) * (Nat.sqrt q + 1) * d :=
    lt_of_lt_of_le hlt (Nat.mul_le_mul_right d (Nat.succ_le_of_lt hqlt))
  have hlowR : ((Nat.sqrt q : ℕ) : ℝ) ^ 2 * d ≤ (n : ℝ) * (2 ^ p) ^ 2 := by
    have h' : ((Nat.sqrt q * Nat.sqrt q * d : ℕ) : ℝ) ≤ ((n * 4 ^ p : ℕ) : ℝ) := by
      exact_mod_cast hlow
    push_cast at h'
    rw [h4] at h'
    nlinarith [h']
  have hupR : (n : ℝ) * (2 ^ p) ^ 2 < (((Nat.sqrt q : ℕ) : ℝ) + 1) ^ 2 * d := by
    have h' : ((n * 4 ^ p : ℕ) : ℝ) <
        (((Nat.sqrt q + 1) * (Nat.sqrt q + 1) * d : ℕ) : ℝ) := by
      exact_mod_cast hup
    push_cast at h'
    rw [h4] at h'
    nlinarith [h']
  constructor
  · have ha : 0 ≤ ((Nat.sqrt q : ℕ) : ℝ) / 2 ^ p := by positivity
    have hsq : (((Nat.sqrt q : ℕ) : ℝ) / 2 ^ p) ^ 2 ≤ (n : ℝ) / d := by
      rw [div_pow, div_le_div_iff₀ (by positivity) hdR]
      nlinarith [hlowR]
    calc ((Nat.sqrt q : ℕ) : ℝ) / 2 ^ p
        = Real.sqrt ((((Nat.sqrt q : ℕ) : ℝ) / 2 ^ p) ^ 2) := (Real.sqrt_sq ha).symm
      _ ≤ Real.sqrt ((n : ℝ) / d) := Real.sqrt_le_sqrt hsq
  · have hb : 0 ≤ (((Nat.sqrt q : ℕ) : ℝ) + 1) / 2 ^ p := by positivity
    have hsq : (n : ℝ) / d < ((((Nat.sqrt q : ℕ) : ℝ) + 1) / 2 ^ p) ^ 2 := by
      rw [div_pow, div_lt_div_iff₀ hdR (by positivity)]
      nlinarith [hupR]
    calc Real.sqrt ((n : ℝ) / d)
        < Real.sqrt (((((Nat.sqrt q : ℕ) : ℝ) + 1) / 2 ^ p) ^ 2) :=
          Real.sqrt_lt_sqrt (by positivity) hsq
      _ = (((Nat.sqrt q : ℕ) : ℝ) + 1) / 2 ^ p := Real.sqrt_sq hb

/-- Error of the integer square root against any nonnegative `c` with `c² = n/d`. -/
theorem sqrtRatFx_error (p n d : ℕ) (hd : 0 < d) (c : ℝ) (hc0 : 0 ≤ c)
    (hc : c ^ 2 = (n : ℝ) / d) :
    |(sqrtRatFx p n d : ℝ) / 2 ^ p - c| ≤ 1 / 2 ^ p := by
  have hcs : c = Real.sqrt ((n : ℝ) / d) := by rw [← hc, Real.sqrt_sq hc0]
  obtain ⟨hlo, hhi⟩ := sqrtRatFx_bounds p n d hd
  rw [← hcs] at hlo hhi
  have hsum : (((sqrtRatFx p n d : ℕ) : ℝ) + 1) / 2 ^ p =
      (sqrtRatFx p n d : ℝ) / 2 ^ p + 1 / 2 ^ p := by ring
  rw [abs_le]
  constructor <;> linarith

/-- A real number `a/2^p` as a Gaussian fixed-point value, minus a real. -/
theorem val_real_sub (p : ℕ) (a : ℤ) (t : ℝ) :
    ‖val p ⟨a, 0⟩ - (t : ℂ)‖ = |(a : ℝ) / 2 ^ p - t| := by
  have e : val p ⟨a, 0⟩ - (t : ℂ) = (((a : ℝ) / 2 ^ p - t : ℝ) : ℂ) := by
    show Complex.mk ((a : ℝ) / 2 ^ p) (((0 : ℤ) : ℝ) / 2 ^ p) - (t : ℂ) = _
    generalize (a : ℝ) / 2 ^ p = x
    apply Complex.ext <;> simp
  rw [e, Complex.norm_real, Real.norm_eq_abs]

/-- Diagonal Gaussian fixed-point value `(a + a i)/2^p` against `c + c i`. -/
theorem val_diag_error (p : ℕ) (a : ℤ) (c : ℝ)
    (h : |(a : ℝ) / 2 ^ p - c| ≤ 1 / 2 ^ p) :
    ‖val p ⟨a, a⟩ - ((c : ℂ) + (c : ℂ) * Complex.I)‖ ≤ 2 / 2 ^ p := by
  have e : val p ⟨a, a⟩ - ((c : ℂ) + (c : ℂ) * Complex.I) =
      Complex.mk ((a : ℝ) / 2 ^ p - c) ((a : ℝ) / 2 ^ p - c) := by
    show Complex.mk ((a : ℝ) / 2 ^ p) ((a : ℝ) / 2 ^ p) -
      ((c : ℂ) + (c : ℂ) * Complex.I) = _
    generalize (a : ℝ) / 2 ^ p = x
    apply Complex.ext <;> simp
  rw [e]
  have hB : (0 : ℝ) ≤ 2 / 2 ^ p := by positivity
  have h2 : (2 : ℝ) / 2 ^ p / 2 = 1 / 2 ^ p := by ring
  apply norm_le_of_parts _ _ hB
  · show |(a : ℝ) / 2 ^ p - c| ≤ 2 / 2 ^ p / 2
    rw [h2]; exact h
  · show |(a : ℝ) / 2 ^ p - c| ≤ 2 / 2 ^ p / 2
    rw [h2]; exact h

/-- Starting value of the even chain: `term 0 = 1/(2√σ) = √(sd/(4 sn))`. -/
theorem entireE0_error (p : ℕ) (v : ℝ) (sn sd : ℕ) (hsn : 0 < sn) (hsd : 0 < sd) :
    ‖val p ⟨(sqrtRatFx p sd (4 * sn) : ℤ), 0⟩ -
        entireTerm ((sn : ℝ) / sd) v 0‖ ≤ 1 / 2 ^ p := by
  have hσ : (0 : ℝ) < (sn : ℝ) / sd := by positivity
  rw [entireTerm_zero, gaussMoment_zero _ hσ, val_real_sub]
  have hc0 : (0 : ℝ) ≤ 1 / (2 * Real.sqrt ((sn : ℝ) / sd)) := by positivity
  have hc : (1 / (2 * Real.sqrt ((sn : ℝ) / sd))) ^ 2 = (sd : ℝ) / ((4 * sn : ℕ) : ℝ) := by
    rw [div_pow, mul_pow, Real.sq_sqrt hσ.le]
    push_cast
    have : (sn : ℝ) ≠ 0 := by positivity
    have : (sd : ℝ) ≠ 0 := by positivity
    field_simp
    norm_num
  have h := sqrtRatFx_error p sd (4 * sn) (by omega) _ hc0 hc
  simpa using h

/-- `term 1 = -(v/σ)θ = -c - c i` with `c = (v/σ)(√2/2)`. -/
theorem entireTerm_one_eq (σ v : ℝ) (hσ : 0 < σ) :
    entireTerm σ v 1 =
      ((-(v / σ * (Real.sqrt 2 / 2)) : ℝ) : ℂ) +
        ((-(v / σ * (Real.sqrt 2 / 2)) : ℝ) : ℂ) * Complex.I := by
  rw [entireTerm_one, gaussMoment_one σ hσ, mordellLin, mordellTheta_eq]
  have hπ : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
  have hσc : (σ : ℂ) ≠ 0 := by exact_mod_cast hσ.ne'
  push_cast
  field_simp
  ring

/-- Starting value of the odd chain. -/
theorem entireO0_error (p : ℕ) (vn vd sn sd : ℕ)
    (hvn : 0 < vn) (hvd : 0 < vd) (hsn : 0 < sn) (hsd : 0 < sd) :
    ‖val p ⟨-(sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℤ),
        -(sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℤ)⟩ -
        entireTerm ((sn : ℝ) / sd) ((vn : ℝ) / vd) 1‖ ≤ 2 / 2 ^ p := by
  have hσ : (0 : ℝ) < (sn : ℝ) / sd := by positivity
  rw [entireTerm_one_eq _ _ hσ]
  have hvR : (0 : ℝ) < vn := by exact_mod_cast hvn
  set c : ℝ := (vn : ℝ) / vd / ((sn : ℝ) / sd) * (Real.sqrt 2 / 2) with hcdef
  have hc0 : 0 ≤ c := by positivity
  have hc : c ^ 2 = (((vn * sd) ^ 2 : ℕ) : ℝ) / ((2 * (vd * sn) ^ 2 : ℕ) : ℝ) := by
    rw [hcdef, mul_pow, div_pow (Real.sqrt 2), Real.sq_sqrt (by norm_num)]
    push_cast
    have : (sn : ℝ) ≠ 0 := by positivity
    have : (sd : ℝ) ≠ 0 := by positivity
    have : (vd : ℝ) ≠ 0 := by positivity
    field_simp
  have h := sqrtRatFx_error p _ _ (by positivity) c hc0 hc
  apply val_diag_error
  have e : (((-(sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℤ) : ℤ)) : ℝ) / 2 ^ p -
      (-c) = -((sqrtRatFx p ((vn * sd) ^ 2) (2 * (vd * sn) ^ 2) : ℝ) / 2 ^ p - c) := by
    push_cast; ring
  rw [e, abs_neg]
  exact h

/-- Fixed-point `w = π v²/σ` for `σ = sn/sd`, `v = vn/vd`. -/
def wFxRat (p P : ℕ) (vn vd sn sd : ℕ) : ℤ :=
  rdivG (piFx P * ((vn : ℤ) ^ 2 * sd * 2 ^ p)) (2 ^ P * ((vd : ℤ) ^ 2 * sn))

theorem wFxRat_error (p P : ℕ) (vn vd sn sd : ℕ)
    (hvd : 0 < vd) (hsn : 0 < sn) (hsd : 0 < sd) :
    |(wFxRat p P vn vd sn sd : ℝ) / 2 ^ p -
        mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd)| ≤
      1 / 2 ^ (p + 1) +
        20 * ((P : ℝ) + 1) / 2 ^ P * (((vn : ℝ) / vd) ^ 2 / ((sn : ℝ) / sd)) := by
  have hD : (0 : ℝ) < 2 ^ p := by positivity
  have hP : (0 : ℝ) < 2 ^ P := by positivity
  have hvdR : (0 : ℝ) < vd := by exact_mod_cast hvd
  have hsnR : (0 : ℝ) < sn := by exact_mod_cast hsn
  have hsdR : (0 : ℝ) < sd := by exact_mod_cast hsd
  have hd : (0 : ℤ) < 2 ^ P * ((vd : ℤ) ^ 2 * sn) := by positivity
  have h1 := rdivG_error (piFx P * ((vn : ℤ) ^ 2 * sd * 2 ^ p)) _ hd
  have hpi := piFx_error P
  obtain ⟨q, hq⟩ : ∃ q : ℝ, q = ((vn : ℝ) / vd) ^ 2 / ((sn : ℝ) / sd) := ⟨_, rfl⟩
  have hq0 : 0 ≤ q := by rw [hq]; positivity
  have hXd : ((piFx P * ((vn : ℤ) ^ 2 * sd * 2 ^ p) : ℤ) : ℝ) /
      ((2 ^ P * ((vd : ℤ) ^ 2 * sn) : ℤ) : ℝ) =
      (piFx P : ℝ) / 2 ^ P * q * 2 ^ p := by
    rw [hq]
    push_cast
    field_simp
  rw [hXd] at h1
  have h1' : |(wFxRat p P vn vd sn sd : ℝ) - (piFx P : ℝ) / 2 ^ P * q * 2 ^ p| ≤ 1 / 2 := h1
  have hw : mordellW ((sn : ℝ) / sd) ((vn : ℝ) / vd) = Real.pi * q := by
    unfold mordellW
    rw [hq, mul_div_assoc]
  rw [hw, ← hq]
  generalize (wFxRat p P vn vd sn sd : ℝ) = r at h1' ⊢
  have key : r / 2 ^ p - Real.pi * q =
      (r - (piFx P : ℝ) / 2 ^ P * q * 2 ^ p) / 2 ^ p +
        ((piFx P : ℝ) / 2 ^ P - Real.pi) * q := by
    field_simp
    ring
  rw [key]
  refine (abs_add_le _ _).trans ?_
  have a1 : |(r - (piFx P : ℝ) / 2 ^ P * q * 2 ^ p) / 2 ^ p| ≤ 1 / 2 ^ (p + 1) := by
    rw [abs_div, abs_of_pos hD]
    calc |r - (piFx P : ℝ) / 2 ^ P * q * 2 ^ p| / 2 ^ p ≤ (1 / 2) / 2 ^ p := by gcongr
      _ = 1 / 2 ^ (p + 1) := by rw [pow_succ]; field_simp
  have a2 : |((piFx P : ℝ) / 2 ^ P - Real.pi) * q| ≤
      20 * ((P : ℝ) + 1) / 2 ^ P * q := by
    rw [abs_mul, abs_of_nonneg hq0]
    exact mul_le_mul_of_nonneg_right hpi hq0
  linarith

end ThreeTen
end DirichletDivisor
