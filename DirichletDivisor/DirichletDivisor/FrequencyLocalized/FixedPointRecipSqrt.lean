module

public import DirichletDivisor.FrequencyLocalized.FixedPointHorner
public import DirichletDivisor.FrequencyLocalized.MordellKernel

@[expose] public section

set_option linter.style.whitespace false

/-!
# Fixed-point `√2`, `θ = e^{iπ/4}`, reciprocal and division

Integer-only primitives for the low-band evaluator:

* `sqrt2Fx p = ⌊√2 · 2^p⌋` by `Nat.sqrt`; `θ` is `(1+i)·√2/2`, stored at scale `p+1`.
* `GFx.recip p a` approximates `1 / val p a` by `conj(a) · 4^p / |a|²` with rounded integer
  division; error `≤ 2^{-p}` (each part `≤ 2^{-p}/2`).
* `GFx.divR p a b = mulR a (recip b)`, with the combined error.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `⌊√2 · 2^p⌋`. -/
def sqrt2Fx (p : ℕ) : ℕ := Nat.sqrt (2 * 4 ^ p)

theorem sqrt2Fx_bounds (p : ℕ) :
    (sqrt2Fx p : ℝ) / 2 ^ p ≤ Real.sqrt 2 ∧ Real.sqrt 2 < ((sqrt2Fx p : ℝ) + 1) / 2 ^ p := by
  have hD : (0 : ℝ) < 2 ^ p := by positivity
  have h4 : (4 : ℝ) ^ p = (2 ^ p) ^ 2 := by
    rw [← pow_mul, mul_comm, pow_mul]; norm_num
  have h1 : sqrt2Fx p * sqrt2Fx p ≤ 2 * 4 ^ p := Nat.sqrt_le (2 * 4 ^ p)
  have h2 : 2 * 4 ^ p < (sqrt2Fx p + 1) * (sqrt2Fx p + 1) := Nat.lt_succ_sqrt (2 * 4 ^ p)
  have h1' : ((sqrt2Fx p : ℝ)) * (sqrt2Fx p : ℝ) ≤ 2 * 4 ^ p := by exact_mod_cast h1
  have h2' : 2 * (4 : ℝ) ^ p < ((sqrt2Fx p : ℝ) + 1) * ((sqrt2Fx p : ℝ) + 1) := by
    exact_mod_cast h2
  rw [h4] at h1' h2'
  constructor
  · have ha : 0 ≤ (sqrt2Fx p : ℝ) / 2 ^ p := by positivity
    have hsq : ((sqrt2Fx p : ℝ) / 2 ^ p) ^ 2 ≤ 2 := by
      rw [div_pow, div_le_iff₀ (by positivity)]
      nlinarith
    calc (sqrt2Fx p : ℝ) / 2 ^ p = Real.sqrt (((sqrt2Fx p : ℝ) / 2 ^ p) ^ 2) :=
          (Real.sqrt_sq ha).symm
      _ ≤ Real.sqrt 2 := Real.sqrt_le_sqrt hsq
  · have hb : 0 ≤ ((sqrt2Fx p : ℝ) + 1) / 2 ^ p := by positivity
    have hsq : 2 < (((sqrt2Fx p : ℝ) + 1) / 2 ^ p) ^ 2 := by
      rw [div_pow, lt_div_iff₀ (by positivity)]
      nlinarith
    calc Real.sqrt 2 < Real.sqrt ((((sqrt2Fx p : ℝ) + 1) / 2 ^ p) ^ 2) :=
          Real.sqrt_lt_sqrt (by norm_num) hsq
      _ = ((sqrt2Fx p : ℝ) + 1) / 2 ^ p := Real.sqrt_sq hb

/-- `θ = (1+i)√2/2` at scale `p+1`. -/
def thetaFx (p : ℕ) : GFx := ⟨(sqrt2Fx p : ℤ), (sqrt2Fx p : ℤ)⟩

theorem thetaFx_error (p : ℕ) :
    ‖GFx.val (p + 1) (thetaFx p) - mordellTheta‖ ≤ 1 / 2 ^ p := by
  obtain ⟨hlo, hhi⟩ := sqrt2Fx_bounds p
  have hB : (0 : ℝ) ≤ 1 / 2 ^ p := by positivity
  have hsum : ((sqrt2Fx p : ℝ) + 1) / 2 ^ p = (sqrt2Fx p : ℝ) / 2 ^ p + 1 / 2 ^ p := by ring
  have hs : (sqrt2Fx p : ℝ) / 2 ^ (p + 1) = ((sqrt2Fx p : ℝ) / 2 ^ p) / 2 := by
    rw [pow_succ]; field_simp
  have hc : (1 : ℝ) / 2 ^ p / 2 = (1 / 2 ^ p) / 2 := rfl
  have hpart : |(sqrt2Fx p : ℝ) / 2 ^ (p + 1) - Real.sqrt 2 / 2| ≤ 1 / 2 ^ p / 2 := by
    rw [hs, abs_le]
    rw [hsum] at hhi
    constructor <;> linarith
  apply GFx.norm_le_of_parts _ _ hB
  · rw [mordellTheta_eq]
    simpa [GFx.val, thetaFx] using hpart
  · rw [mordellTheta_eq]
    simpa [GFx.val, thetaFx] using hpart

namespace GFx

/-- Fixed-point reciprocal: `conj(a) · 4^p / |a|²` with rounded integer division. -/
def recip (p : ℕ) (a : GFx) : GFx :=
  ⟨rdivG (a.re * ((2 : ℤ) ^ p * 2 ^ p)) (a.re * a.re + a.im * a.im),
   rdivG (-(a.im * ((2 : ℤ) ^ p * 2 ^ p))) (a.re * a.re + a.im * a.im)⟩

theorem recip_error (p : ℕ) (a : GFx) (hN : 0 < a.re * a.re + a.im * a.im) :
    ‖val p (recip p a) - (val p a)⁻¹‖ ≤ 1 / 2 ^ p := by
  have hD : (0 : ℝ) < 2 ^ p := by positivity
  have hB : (0 : ℝ) ≤ 1 / 2 ^ p := by positivity
  have hNR : (0 : ℝ) < (a.re : ℝ) * a.re + (a.im : ℝ) * a.im := by exact_mod_cast hN
  have hre := rdivG_error (a.re * ((2 : ℤ) ^ p * 2 ^ p)) (a.re * a.re + a.im * a.im) hN
  have him := rdivG_error (-(a.im * ((2 : ℤ) ^ p * 2 ^ p))) (a.re * a.re + a.im * a.im) hN
  push_cast at hre him
  have e1 : ((val p a)⁻¹).re =
      ((a.re : ℝ) * (2 ^ p * 2 ^ p) / ((a.re : ℝ) * a.re + (a.im : ℝ) * a.im)) / 2 ^ p := by
    rw [Complex.inv_re, Complex.normSq_apply]
    simp only [val]
    field_simp
  have e2 : ((val p a)⁻¹).im =
      (-((a.im : ℝ) * (2 ^ p * 2 ^ p)) / ((a.re : ℝ) * a.re + (a.im : ℝ) * a.im)) / 2 ^ p := by
    rw [Complex.inv_im, Complex.normSq_apply]
    simp only [val]
    field_simp
  apply norm_le_of_parts _ _ hB
  · have e : (val p (recip p a) - (val p a)⁻¹).re =
        (((rdivG (a.re * ((2 : ℤ) ^ p * 2 ^ p)) (a.re * a.re + a.im * a.im) : ℤ) : ℝ) -
          (a.re : ℝ) * (2 ^ p * 2 ^ p) / ((a.re : ℝ) * a.re + (a.im : ℝ) * a.im)) / 2 ^ p := by
      rw [Complex.sub_re, e1]
      simp only [val, recip]
      ring
    rw [e, abs_div, abs_of_pos hD, div_le_iff₀ hD]
    have hh : 1 / (2 : ℝ) ^ p / 2 * 2 ^ p = 1 / 2 := by field_simp
    linarith
  · have e : (val p (recip p a) - (val p a)⁻¹).im =
        (((rdivG (-(a.im * ((2 : ℤ) ^ p * 2 ^ p))) (a.re * a.re + a.im * a.im) : ℤ) : ℝ) -
          (-((a.im : ℝ) * (2 ^ p * 2 ^ p))) /
            ((a.re : ℝ) * a.re + (a.im : ℝ) * a.im)) / 2 ^ p := by
      rw [Complex.sub_im, e2]
      simp only [val, recip]
      ring
    rw [e, abs_div, abs_of_pos hD, div_le_iff₀ hD]
    have hh : 1 / (2 : ℝ) ^ p / 2 * 2 ^ p = 1 / 2 := by field_simp
    linarith

/-- Fixed-point division `a / b`. -/
def divR (p : ℕ) (a b : GFx) : GFx := mulR p a (recip p b)

theorem divR_error (p : ℕ) (a b : GFx) (hN : 0 < b.re * b.re + b.im * b.im) :
    ‖val p (divR p a b) - val p a / val p b‖ ≤ 1 / 2 ^ p + ‖val p a‖ * (1 / 2 ^ p) := by
  have h1 := mulR_error p a (recip p b)
  have h2 := recip_error p b hN
  have h3 : ‖val p a * val p (recip p b) - val p a / val p b‖ ≤ ‖val p a‖ * (1 / 2 ^ p) := by
    rw [div_eq_mul_inv, ← mul_sub, norm_mul]
    exact mul_le_mul_of_nonneg_left h2 (norm_nonneg _)
  calc ‖val p (divR p a b) - val p a / val p b‖
      ≤ ‖val p (divR p a b) - val p a * val p (recip p b)‖ +
        ‖val p a * val p (recip p b) - val p a / val p b‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ p + ‖val p a‖ * (1 / 2 ^ p) := add_le_add h1 h3

end GFx

end ThreeTen
end DirichletDivisor
