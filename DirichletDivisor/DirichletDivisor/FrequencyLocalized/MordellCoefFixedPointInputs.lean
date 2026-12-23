module

public import DirichletDivisor.FrequencyLocalized.MordellCoefFixedPointTable
public import DirichletDivisor.FrequencyLocalized.FixedPointPi
public import DirichletDivisor.FrequencyLocalized.ThetaTauRational

@[expose] public section

set_option linter.style.whitespace false

/-!
# Integer constructors for the Mordell coefficient inputs

The fixed-point coefficient table needs two input streams:

* h_j, the Taylor coefficients of cosh(π θ z);
* g_j, the Taylor coefficients of exp(-π σ z²).

For rational σ = sn/sd, every nonzero coefficient is a rational expression in π.
This module constructs those inputs directly with one rounded integer division per
coefficient.  The imaginary phase of h_(2k) is the four-cycle i^k.

The scalar conversion theorem records the half-unit rounding error before the
remaining analytic π-word perturbation is accounted for.  In particular, these are
actual integer words suitable for direct insertion into mordellCoefFxTable.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Convert a rational number num/den into a scale-p fixed-point real word. -/
def mordellRealRatFx (p : ℕ) (num den : ℤ) : GFx :=
  ⟨GFx.rdivG (num * (2 : ℤ) ^ p) den, 0⟩

/-- A single rounded rational conversion costs at most half a scale-p ulp. -/
theorem mordellRealRatFx_error (p : ℕ) (num den : ℤ) (hden : 0 < den) :
    ‖GFx.val p (mordellRealRatFx p num den) -
        (((num : ℝ) / (den : ℝ) : ℝ) : ℂ)‖ ≤ 1 / 2 ^ (p + 1) := by
  let R : ℤ := GFx.rdivG (num * (2 : ℤ) ^ p) den
  have hround := GFx.rdivG_error (num * (2 : ℤ) ^ p) den hden
  have hp : (0 : ℝ) < 2 ^ p := by positivity
  have hdenR : (0 : ℝ) < (den : ℝ) := by exact_mod_cast hden
  have hscale :
      (R : ℝ) / 2 ^ p - (num : ℝ) / den =
        ((R : ℝ) - ((num * (2 : ℤ) ^ p : ℤ) : ℝ) / den) / 2 ^ p := by
    dsimp [R]
    push_cast
    field_simp
  have hreal : |(R : ℝ) / 2 ^ p - (num : ℝ) / den| ≤ 1 / 2 ^ (p + 1) := by
    rw [hscale, abs_div, abs_of_pos hp]
    calc
      |(R : ℝ) - ((num * (2 : ℤ) ^ p : ℤ) : ℝ) / den| / 2 ^ p
          ≤ (1 / 2) / 2 ^ p := by
            apply div_le_div_of_nonneg_right hround
            positivity
      _ = 1 / 2 ^ (p + 1) := by rw [pow_succ]; ring
  have hval :
      GFx.val p (mordellRealRatFx p num den) =
        (((R : ℝ) / 2 ^ p : ℝ) : ℂ) := by
    simp [GFx.val, mordellRealRatFx, R, Complex.ofReal]
  calc
    ‖GFx.val p (mordellRealRatFx p num den) -
        (((num : ℝ) / (den : ℝ) : ℝ) : ℂ)‖ =
        |(R : ℝ) / 2 ^ p - (num : ℝ) / den| := by
          rw [hval, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
    _ ≤ 1 / 2 ^ (p + 1) := hreal

/-- The rational Machin word at the requested working precision. -/
noncomputable def mordellPiWord (p P : ℕ) : GFx :=
  mordellRealRatFx p (piFx P) ((2 : ℤ) ^ P)

/-- Error of the working-precision π word, separating its conversion and Machin errors. -/
theorem mordellPiWord_error (p P : ℕ) :
    ‖GFx.val p (mordellPiWord p P) - (Real.pi : ℂ)‖ ≤
      1 / 2 ^ (p + 1) + 20 * ((P : ℝ) + 1) / 2 ^ P := by
  have hround := mordellRealRatFx_error p (piFx P) ((2 : ℤ) ^ P) (by positivity)
  have hpi := piFx_error P
  have hsplit :
      GFx.val p (mordellPiWord p P) - (Real.pi : ℂ) =
        (GFx.val p (mordellPiWord p P) -
          (((piFx P : ℝ) / 2 ^ P : ℝ) : ℂ)) +
        ((((piFx P : ℝ) / 2 ^ P : ℝ) : ℂ) - (Real.pi : ℂ)) := by
    ring
  have h1 :
      ‖GFx.val p (mordellPiWord p P) -
          (((piFx P : ℝ) / 2 ^ P : ℝ) : ℂ)‖ ≤ 1 / 2 ^ (p + 1) := by
    simpa [mordellPiWord] using hround
  have h2 :
      ‖(((piFx P : ℝ) / 2 ^ P : ℝ) : ℂ) - (Real.pi : ℂ)‖ ≤
        20 * ((P : ℝ) + 1) / 2 ^ P := by
    rw [← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
    exact hpi
  rw [hsplit]
  calc
    ‖(GFx.val p (mordellPiWord p P) -
        (((piFx P : ℝ) / 2 ^ P : ℝ) : ℂ)) +
        ((((piFx P : ℝ) / 2 ^ P : ℝ) : ℂ) - (Real.pi : ℂ))‖
        ≤ ‖GFx.val p (mordellPiWord p P) -
            (((piFx P : ℝ) / 2 ^ P : ℝ) : ℂ)‖ +
          ‖(((piFx P : ℝ) / 2 ^ P : ℝ) : ℂ) - (Real.pi : ℂ)‖ :=
          norm_add_le _ _
    _ ≤ 1 / 2 ^ (p + 1) + 20 * ((P : ℝ) + 1) / 2 ^ P :=
      add_le_add h1 h2

/-- The scale-p numerator for the even cosh coefficient before its i^k phase. -/
def mordellHInputNumerator (P j : ℕ) : ℤ :=
  (piFx P) ^ j

/-- The positive denominator for the even cosh coefficient before its i^k phase. -/
def mordellHInputDenominator (P j : ℕ) : ℤ :=
  (2 : ℤ) ^ (P * j) * (j.factorial : ℤ)

/-- The real scale-p input word piHat^j/j! used for h_j. -/
noncomputable def mordellHRealInputFx (p P j : ℕ) : GFx :=
  mordellRealRatFx p (mordellHInputNumerator P j)
    (mordellHInputDenominator P j)

/-- The real value represented before the exact four-cycle i^k is applied. -/
theorem mordellHRealInputFx_error (p P j : ℕ) :
    ‖GFx.val p (mordellHRealInputFx p P j) -
        ((((piFx P : ℝ) / 2 ^ P) ^ j / (j.factorial : ℝ) : ℝ) : ℂ)‖
      ≤ 1 / 2 ^ (p + 1) := by
  have hden : 0 < mordellHInputDenominator P j := by
    unfold mordellHInputDenominator
    positivity
  have h := mordellRealRatFx_error p
    (mordellHInputNumerator P j) (mordellHInputDenominator P j) hden
  have hfrac :
      ((mordellHInputNumerator P j : ℤ) : ℝ) /
          (mordellHInputDenominator P j : ℝ) =
        ((piFx P : ℝ) / 2 ^ P) ^ j / (j.factorial : ℝ) := by
    unfold mordellHInputNumerator mordellHInputDenominator
    push_cast
    rw [div_pow, pow_mul, ← div_div]
  rw [hfrac] at h
  simpa [mordellHRealInputFx] using h

/-- The scale-p numerator for g_(2k), with σ = sn/sd rational. -/
def mordellGInputNumerator (P sn k : ℕ) : ℤ :=
  (-1 : ℤ) ^ k * (piFx P) ^ k * (sn : ℤ) ^ k

/-- The positive denominator for g_(2k), with σ = sn/sd rational. -/
def mordellGInputDenominator (P sd k : ℕ) : ℤ :=
  (2 : ℤ) ^ (P * k) * (sd : ℤ) ^ k * (k.factorial : ℤ)

/-- The real scale-p input word (-piHat*sn/sd)^k/k! for the Gaussian coefficient. -/
noncomputable def mordellGRealInputFx (p P sn sd k : ℕ) : GFx :=
  mordellRealRatFx p (mordellGInputNumerator P sn k)
    (mordellGInputDenominator P sd k)

/-- The real value represented before comparing piHat with π. -/
theorem mordellGRealInputFx_error (p P sn sd k : ℕ) (hsd : 0 < sd) :
    ‖GFx.val p (mordellGRealInputFx p P sn sd k) -
        (((-((piFx P : ℝ) / 2 ^ P) * ((sn : ℝ) / sd)) ^ k /
          (k.factorial : ℝ) : ℝ) : ℂ)‖ ≤ 1 / 2 ^ (p + 1) := by
  have hden : 0 < mordellGInputDenominator P sd k := by
    unfold mordellGInputDenominator
    positivity
  have h := mordellRealRatFx_error p
    (mordellGInputNumerator P sn k) (mordellGInputDenominator P sd k) hden
  have hsdR : (0 : ℝ) < sd := by exact_mod_cast hsd
  have hfrac :
      ((mordellGInputNumerator P sn k : ℤ) : ℝ) /
          (mordellGInputDenominator P sd k : ℝ) =
        (-((piFx P : ℝ) / 2 ^ P) * ((sn : ℝ) / sd)) ^ k /
          (k.factorial : ℝ) := by
    unfold mordellGInputNumerator mordellGInputDenominator
    push_cast
    have hneg : (-1 : ℝ) ^ k * (piFx P : ℝ) ^ k =
        (-(piFx P : ℝ)) ^ k := by
      rw [← mul_pow]
      congr 1
      ring
    rw [hneg, mul_pow, div_pow, ← neg_div, div_pow, ← pow_mul]
    field_simp [ne_of_gt hsdR]
    <;> ring
  rw [hfrac] at h
  simpa [mordellGRealInputFx] using h

/-- Exact integer phase rotation i^k on a fixed-point real word. -/
def mordellIPhaseFx (p k : ℕ) (a : GFx) : GFx :=
  if k % 4 = 0 then a
  else if k % 4 = 1 then ⟨-a.im, a.re⟩
  else if k % 4 = 2 then ⟨-a.re, -a.im⟩
  else ⟨a.im, -a.re⟩

/-- Integer word for h_j. Odd coefficients are exactly zero; even coefficients use
one rational division and the exact i^k component rotation. -/
noncomputable def mordellHCoefInputFx (p P j : ℕ) : GFx :=
  if hj : Even j then
    mordellIPhaseFx p (j / 2) (mordellHRealInputFx p P j)
  else GFx.gzero

/-- Integer word for g_j. Odd coefficients are exactly zero; even coefficients use
one rational division from the exact rational σ input. -/
noncomputable def mordellGaussCoefInputFx (p P sn sd j : ℕ) : GFx :=
  if hj : Even j then mordellGRealInputFx p P sn sd (j / 2) else GFx.gzero

/-- The actual function inputs expected by the persistent Mordell coefficient table. -/
noncomputable def mordellCoefFixedPointInputs (p P sn sd : ℕ) :
    (ℕ → GFx) × (ℕ → GFx) :=
  (mordellGaussCoefInputFx p P sn sd, mordellHCoefInputFx p P)

end ThreeTen
end DirichletDivisor
