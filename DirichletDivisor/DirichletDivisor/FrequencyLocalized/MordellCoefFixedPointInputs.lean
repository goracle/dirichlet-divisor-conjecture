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


/-- The four-cycle phase word is exactly multiplication by i^k after decoding. -/
theorem mordellIPhaseFx_val (p k : ℕ) (a : GFx) :
    GFx.val p (mordellIPhaseFx p k a) = Complex.I ^ k * GFx.val p a := by
  have hI4 : Complex.I ^ 4 = (1 : ℂ) := by
    norm_num [Complex.I_sq]
  have hk : k = k % 4 + 4 * (k / 4) := by omega
  have hpow : Complex.I ^ k = Complex.I ^ (k % 4) := by
    calc
      Complex.I ^ k = Complex.I ^ (k % 4 + 4 * (k / 4)) :=
        congrArg (fun n : ℕ => Complex.I ^ n) hk
      _ = Complex.I ^ (k % 4) * Complex.I ^ (4 * (k / 4)) := by rw [pow_add]
      _ = Complex.I ^ (k % 4) * (Complex.I ^ 4) ^ (k / 4) := by rw [← pow_mul]
      _ = Complex.I ^ (k % 4) := by rw [hI4]; simp
  have hrot1 :
      GFx.val p ⟨-a.im, a.re⟩ = Complex.I * GFx.val p a := by
    apply Complex.ext <;>
      simp [GFx.val, Complex.mul_re, Complex.mul_im, neg_div]
  have hrot2 :
      GFx.val p ⟨-a.re, -a.im⟩ = -GFx.val p a := by
    apply Complex.ext <;> simp [GFx.val, neg_div]
  have hrot3 :
      GFx.val p ⟨a.im, -a.re⟩ = -Complex.I * GFx.val p a := by
    apply Complex.ext <;>
      simp [GFx.val, Complex.mul_re, Complex.mul_im, neg_div]
  have hcases :
      k % 4 = 0 ∨ k % 4 = 1 ∨ k % 4 = 2 ∨ k % 4 = 3 := by omega
  rcases hcases with h0 | h1 | h2 | h3
  · simp [mordellIPhaseFx, h0, hpow]
  · simpa [mordellIPhaseFx, h1, hpow] using hrot1
  · simpa [mordellIPhaseFx, h2, hpow, Complex.I_sq] using hrot2
  · have hI3 : Complex.I ^ 3 = -Complex.I := by
      rw [show 3 = 2 + 1 by omega, pow_succ, Complex.I_sq]
      ring
    simpa [mordellIPhaseFx, h3, hpow, hI3] using hrot3

/-- Since theta squared is i, the even cosh coefficients have precisely the i^k phase
used by the integer constructor. -/
theorem mordellHcoef_even (k : ℕ) :
    mordellHcoef (2 * k) =
      Complex.I ^ k *
        ((Real.pi : ℂ) ^ (2 * k) / ((2 * k).factorial : ℂ)) := by
  have he : Even (2 * k) := even_two_mul k
  unfold mordellHcoef
  rw [if_pos he, mordellA]
  have htheta : mordellTheta ^ (2 * k) = Complex.I ^ k := by
    calc
      mordellTheta ^ (2 * k) = (mordellTheta ^ 2) ^ k := by rw [← pow_mul]
      _ = Complex.I ^ k := by rw [mordellTheta_sq]
  rw [mul_pow, htheta]
  ring


/-- Absolute power perturbation bound, with a common base bound M ≥ 1. -/
theorem mordell_abs_pow_sub_le
    (x y M ε : ℝ) (hM : 1 ≤ M) (hε : 0 ≤ ε)
    (hx : |x| ≤ M) (hy : |y| ≤ M) (hxy : |x - y| ≤ ε) :
    ∀ k : ℕ, |x ^ k - y ^ k| ≤ (k : ℝ) * M ^ k * ε := by
  intro k
  induction k with
  | zero =>
      simp
  | succ k ih =>
      have hsplit : x ^ (k + 1) - y ^ (k + 1) =
          x ^ k * (x - y) + (x ^ k - y ^ k) * y := by ring
      have hxk : |x ^ k| ≤ M ^ k := by
        rw [abs_pow]
        exact pow_le_pow_left₀ (abs_nonneg x) hx k
      have hfirst : |x ^ k| * |x - y| ≤ M ^ k * ε :=
        mul_le_mul hxk hxy (abs_nonneg _) (pow_nonneg (by linarith) k)
      have hsecond :
          |x ^ k - y ^ k| * |y| ≤ (k : ℝ) * M ^ k * ε * M :=
        mul_le_mul ih hy (abs_nonneg _)
          (mul_nonneg (mul_nonneg (Nat.cast_nonneg k) (pow_nonneg (by linarith) k)) hε)
      have hfactor : 1 + (k : ℝ) * M ≤ ((k + 1 : ℕ) : ℝ) * M := by
        have hk0 : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
        push_cast
        nlinarith [mul_nonneg (sub_nonneg.mpr hM) hk0]
      rw [hsplit]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_mul]
      calc
        |x ^ k| * |x - y| + |x ^ k - y ^ k| * |y|
            ≤ M ^ k * ε + (k : ℝ) * M ^ k * ε * M :=
              add_le_add hfirst hsecond
        _ = M ^ k * ε * (1 + (k : ℝ) * M) := by ring
        _ ≤ M ^ k * ε * (((k + 1 : ℕ) : ℝ) * M) :=
              mul_le_mul_of_nonneg_left hfactor
                (mul_nonneg (pow_nonneg (by linarith) k) hε)
        _ = ((k + 1 : ℕ) : ℝ) * M ^ (k + 1) * ε := by
              rw [pow_succ]
              push_cast
              ring

/-- The certified absolute error of the Machin approximation before the final scale-p rounding. -/
noncomputable def mordellPiApproxError (P : ℕ) : ℝ :=
  20 * ((P : ℝ) + 1) / 2 ^ P

/-- A common ≥1 bound for both π and the rational Machin approximation. -/
noncomputable def mordellPiApproxBound (P : ℕ) : ℝ :=
  1 + Real.pi + mordellPiApproxError P

theorem mordellPiApproxError_nonneg (P : ℕ) :
    0 ≤ mordellPiApproxError P := by
  unfold mordellPiApproxError
  positivity

theorem mordellPiApproxBound_ge_one (P : ℕ) :
    1 ≤ mordellPiApproxBound P := by
  unfold mordellPiApproxBound
  have := mordellPiApproxError_nonneg P
  linarith [Real.pi_pos]

theorem mordellPiHat_abs_le (P : ℕ) :
    |(piFx P : ℝ) / 2 ^ P| ≤ mordellPiApproxBound P := by
  have hpi := piFx_error P
  have he : 0 ≤ mordellPiApproxError P := mordellPiApproxError_nonneg P
  have hdecomp :
      (piFx P : ℝ) / 2 ^ P =
        ((piFx P : ℝ) / 2 ^ P - Real.pi) + Real.pi := by ring
  rw [hdecomp]
  calc
    |((piFx P : ℝ) / 2 ^ P - Real.pi) + Real.pi|
        ≤ |(piFx P : ℝ) / 2 ^ P - Real.pi| + |Real.pi| := abs_add_le _ _
    _ ≤ mordellPiApproxError P + Real.pi := by
          rw [abs_of_pos Real.pi_pos]
          exact add_le_add hpi le_rfl
    _ ≤ mordellPiApproxBound P := by
          unfold mordellPiApproxBound
          linarith

/-- The finite-cutoff perturbation of π^j/j! caused by the rational Machin word. -/
theorem mordellPiFactorialPower_error
    (P N j : ℕ) (hj : j ≤ N) :
    |((piFx P : ℝ) / 2 ^ P) ^ j / (j.factorial : ℝ) -
        (Real.pi ^ j) / (j.factorial : ℝ)| ≤
      (N : ℝ) * mordellPiApproxBound P ^ N * mordellPiApproxError P := by
  let x : ℝ := (piFx P : ℝ) / 2 ^ P
  let M : ℝ := mordellPiApproxBound P
  let ε : ℝ := mordellPiApproxError P
  have hM : 1 ≤ M := by exact mordellPiApproxBound_ge_one P
  have hε : 0 ≤ ε := by exact mordellPiApproxError_nonneg P
  have hx : |x| ≤ M := by simpa [x, M, mordellPiApproxBound] using mordellPiHat_abs_le P
  have hy : |Real.pi| ≤ M := by
    rw [abs_of_pos Real.pi_pos]
    unfold M mordellPiApproxBound
    linarith [mordellPiApproxError_nonneg P]
  have hxy : |x - Real.pi| ≤ ε := by
    simpa [x, ε, mordellPiApproxError] using piFx_error P
  have hpow := mordell_abs_pow_sub_le x Real.pi M ε hM hε hx hy hxy j
  have hfact : (1 : ℝ) ≤ (j.factorial : ℝ) := by
    exact_mod_cast Nat.succ_le_of_lt (Nat.factorial_pos j)
  have hfactpos : (0 : ℝ) < (j.factorial : ℝ) := lt_of_lt_of_le zero_lt_one hfact
  have hjR : (j : ℝ) ≤ N := by exact_mod_cast hj
  have hpowM : M ^ j ≤ M ^ N := by
    exact pow_le_pow_right₀ hM hj
  have hprod : (j : ℝ) * M ^ j ≤ (N : ℝ) * M ^ N := by
    exact mul_le_mul hjR hpowM (by positivity) (by positivity)
  have hprodε :
      (j : ℝ) * M ^ j * ε ≤ (N : ℝ) * M ^ N * ε :=
    mul_le_mul_of_nonneg_right hprod hε
  calc
    |x ^ j / (j.factorial : ℝ) - Real.pi ^ j / (j.factorial : ℝ)|
        = |x ^ j - Real.pi ^ j| / (j.factorial : ℝ) := by
            rw [← sub_div, abs_div, abs_of_pos hfactpos]
    _ ≤ ((j : ℝ) * M ^ j * ε) / (j.factorial : ℝ) :=
          div_le_div_of_nonneg_right hpow hfactpos.le
    _ ≤ (j : ℝ) * M ^ j * ε :=
          div_le_self (by positivity) hfact
    _ ≤ (N : ℝ) * M ^ N * ε := hprodε
    _ = (N : ℝ) * mordellPiApproxBound P ^ N * mordellPiApproxError P := by
          rfl


/-- Machin-π perturbation error after scaling by a nonnegative rational σ=sn/sd. -/
noncomputable def mordellGaussianPiApproxError (P sn sd : ℕ) : ℝ :=
  ((sn : ℝ) / sd) * mordellPiApproxError P

/-- Common ≥1 bound for the scaled Machin word and its exact limit. -/
noncomputable def mordellGaussianPiApproxBound (P sn sd : ℕ) : ℝ :=
  1 + ((sn : ℝ) / sd) * mordellPiApproxBound P

theorem mordellGaussianPiApproxError_nonneg (P sn sd : ℕ) :
    0 ≤ mordellGaussianPiApproxError P sn sd := by
  unfold mordellGaussianPiApproxError
  exact mul_nonneg (by positivity) (mordellPiApproxError_nonneg P)

theorem mordellGaussianPiApproxBound_ge_one (P sn sd : ℕ) :
    1 ≤ mordellGaussianPiApproxBound P sn sd := by
  unfold mordellGaussianPiApproxBound
  have h1 := mordellPiApproxBound_ge_one P
  have h2 : 0 ≤ ((sn : ℝ) / sd) * mordellPiApproxBound P :=
    mul_nonneg (by positivity) (by linarith)
  linarith

/-- Finite-range perturbation bound for the rational Gaussian coefficient. -/
theorem mordellScaledPiFactorialPower_error
    (P N sn sd k : ℕ) (hsd : 0 < sd) (hk : k ≤ N) :
    |((-((piFx P : ℝ) / 2 ^ P) * ((sn : ℝ) / sd)) ^ k /
          (k.factorial : ℝ)) -
      (-(Real.pi * ((sn : ℝ) / sd))) ^ k /
          (k.factorial : ℝ)| ≤
      (N : ℝ) * mordellGaussianPiApproxBound P sn sd ^ N *
        mordellGaussianPiApproxError P sn sd := by
  let c : ℝ := (sn : ℝ) / sd
  let x : ℝ := -((piFx P : ℝ) / 2 ^ P * c)
  let y : ℝ := -(Real.pi * c)
  let M : ℝ := mordellGaussianPiApproxBound P sn sd
  let ε : ℝ := mordellGaussianPiApproxError P sn sd
  have hsdR : (0 : ℝ) < sd := by exact_mod_cast hsd
  have hc : 0 ≤ c := by
    dsimp [c]
    positivity
  have hMpi : Real.pi ≤ mordellPiApproxBound P := by
    unfold mordellPiApproxBound
    have he := mordellPiApproxError_nonneg P
    linarith [Real.pi_pos]
  have hpiHat := mordellPiHat_abs_le P
  have hpiErr : |(piFx P : ℝ) / 2 ^ P - Real.pi| ≤
      mordellPiApproxError P := by
    simpa [mordellPiApproxError] using piFx_error P
  have hM : 1 ≤ M := by
    exact mordellGaussianPiApproxBound_ge_one P sn sd
  have hε : 0 ≤ ε := by
    exact mordellGaussianPiApproxError_nonneg P sn sd
  have hx : |x| ≤ M := by
    calc
      |x| = |(piFx P : ℝ) / 2 ^ P| * c := by
        dsimp [x]
        rw [abs_neg, abs_mul, abs_of_nonneg hc]
      _ ≤ mordellPiApproxBound P * c :=
        mul_le_mul_of_nonneg_right hpiHat hc
      _ ≤ M := by
        dsimp [M, c, mordellGaussianPiApproxBound]
        nlinarith
  have hy : |y| ≤ M := by
    calc
      |y| = Real.pi * c := by
        dsimp [y]
        rw [abs_neg, abs_of_nonneg (mul_nonneg Real.pi_pos.le hc)]
      _ ≤ mordellPiApproxBound P * c :=
        mul_le_mul_of_nonneg_right hMpi hc
      _ ≤ M := by
        dsimp [M, c, mordellGaussianPiApproxBound]
        nlinarith
  have hxy : |x - y| ≤ ε := by
    have heq : x - y =
        -(((piFx P : ℝ) / 2 ^ P - Real.pi) * c) := by
      dsimp [x, y]
      ring
    rw [heq, abs_neg, abs_mul, abs_of_nonneg hc]
    dsimp [ε, c, mordellGaussianPiApproxError]
    calc
      |(piFx P : ℝ) / 2 ^ P - Real.pi| * ((sn : ℝ) / sd)
          ≤ mordellPiApproxError P * ((sn : ℝ) / sd) :=
            mul_le_mul_of_nonneg_right hpiErr hc
      _ = ((sn : ℝ) / sd) * mordellPiApproxError P := by ring
  have hpow := mordell_abs_pow_sub_le x y M ε hM hε hx hy hxy k
  have hfact : (1 : ℝ) ≤ (k.factorial : ℝ) := by
    exact_mod_cast Nat.succ_le_of_lt (Nat.factorial_pos k)
  have hfactpos : (0 : ℝ) < (k.factorial : ℝ) :=
    lt_of_lt_of_le zero_lt_one hfact
  have hkR : (k : ℝ) ≤ N := by exact_mod_cast hk
  have hpowM : M ^ k ≤ M ^ N := by
    exact pow_le_pow_right₀ hM hk
  have hprod : (k : ℝ) * M ^ k ≤ (N : ℝ) * M ^ N := by
    exact mul_le_mul hkR hpowM (by positivity) (by positivity)
  have hprodε :
      (k : ℝ) * M ^ k * ε ≤ (N : ℝ) * M ^ N * ε :=
    mul_le_mul_of_nonneg_right hprod hε
  have hfinal :
      |x ^ k / (k.factorial : ℝ) - y ^ k / (k.factorial : ℝ)| ≤
        (N : ℝ) * M ^ N * ε := by
    calc
      |x ^ k / (k.factorial : ℝ) - y ^ k / (k.factorial : ℝ)|
          = |x ^ k - y ^ k| / (k.factorial : ℝ) := by
              rw [← sub_div, abs_div, abs_of_pos hfactpos]
      _ ≤ ((k : ℝ) * M ^ k * ε) / (k.factorial : ℝ) :=
            div_le_div_of_nonneg_right hpow hfactpos.le
      _ ≤ (k : ℝ) * M ^ k * ε :=
            div_le_self (by positivity) hfact
      _ ≤ (N : ℝ) * M ^ N * ε := hprodε
  have hx' : (-((piFx P : ℝ) / 2 ^ P) * ((sn : ℝ) / sd)) = x := by
    dsimp [x, c]
    ring
  have hy' : (-(Real.pi * ((sn : ℝ) / sd))) = y := by
    dsimp [y, c]
  rw [hx', hy']
  exact hfinal.trans (le_of_eq rfl)

/-- The actual fixed-point cosh input approximates the analytic coefficient
uniformly through a finite cutoff. -/
theorem mordellHCoefInputFx_error_finite
    (p P N j : ℕ) (hj : Even j) (hjN : j ≤ N) :
    ‖GFx.val p (mordellHCoefInputFx p P j) - mordellHcoef j‖ ≤
      1 / 2 ^ (p + 1) +
        (N : ℝ) * mordellPiApproxBound P ^ N * mordellPiApproxError P := by
  obtain ⟨k, hkj⟩ := hj
  have hjEq : j = 2 * k := by omega
  have hreal := mordellHRealInputFx_error p P (2 * k)
  have hphase :=
    mordellIPhaseFx_val p k (mordellHRealInputFx p P (2 * k))
  have hword :
      GFx.val p (mordellHCoefInputFx p P (2 * k)) =
        Complex.I ^ k *
          GFx.val p (mordellHRealInputFx p P (2 * k)) := by
    simp [mordellHCoefInputFx, even_two_mul]
    exact hphase
  have hanalytic := mordellHcoef_even k
  have hpow := mordellPiFactorialPower_error P N (2 * k) (by omega)
  have hpowC :
      ‖((((piFx P : ℝ) / 2 ^ P) ^ (2 * k) /
            ((2 * k).factorial : ℝ) : ℝ) : ℂ) -
        (((Real.pi ^ (2 * k) / ((2 * k).factorial : ℝ) : ℝ) : ℂ)‖ ≤
        (N : ℝ) * mordellPiApproxBound P ^ N * mordellPiApproxError P := by
    rw [← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
    exact hpow
  have hunit : ‖Complex.I ^ k‖ = 1 := by simp
  have hsplit :
      Complex.I ^ k *
          GFx.val p (mordellHRealInputFx p P (2 * k)) -
        Complex.I ^ k *
          (((Real.pi : ℝ) ^ (2 * k) /
            ((2 * k).factorial : ℝ) : ℝ) : ℂ) =
        (Complex.I ^ k *
          (GFx.val p (mordellHRealInputFx p P (2 * k)) -
            ((((piFx P : ℝ) / 2 ^ P) ^ (2 * k) /
              ((2 * k).factorial : ℝ) : ℝ) : ℂ))) +
        (Complex.I ^ k *
          (((((piFx P : ℝ) / 2 ^ P) ^ (2 * k) /
            ((2 * k).factorial : ℝ) : ℝ) : ℂ) -
            (((Real.pi : ℝ) ^ (2 * k) /
              ((2 * k).factorial : ℝ) : ℝ) : ℂ))) := by
    ring
  rw [hjEq, hword, hanalytic]
  rw [hsplit]
  calc
    ‖(Complex.I ^ k *
          (GFx.val p (mordellHRealInputFx p P (2 * k)) -
            ((((piFx P : ℝ) / 2 ^ P) ^ (2 * k) /
              ((2 * k).factorial : ℝ) : ℝ) : ℂ))) +
        (Complex.I ^ k *
          (((((piFx P : ℝ) / 2 ^ P) ^ (2 * k) /
            ((2 * k).factorial : ℝ) : ℝ) : ℂ) -
            (((Real.pi : ℝ) ^ (2 * k) /
              ((2 * k).factorial : ℝ) : ℝ) : ℂ)))‖
        ≤
        ‖Complex.I ^ k *
            (GFx.val p (mordellHRealInputFx p P (2 * k)) -
              ((((piFx P : ℝ) / 2 ^ P) ^ (2 * k) /
                ((2 * k).factorial : ℝ) : ℝ) : ℂ))‖ +
        ‖Complex.I ^ k *
            (((((piFx P : ℝ) / 2 ^ P) ^ (2 * k) /
              ((2 * k).factorial : ℝ) : ℝ) : ℂ) -
              (((Real.pi : ℝ) ^ (2 * k) /
                ((2 * k).factorial : ℝ) : ℝ) : ℂ))‖ := norm_add_le _ _
    _ ≤ 1 / 2 ^ (p + 1) +
        (N : ℝ) * mordellPiApproxBound P ^ N * mordellPiApproxError P := by
          rw [norm_mul, norm_mul, hunit, one_mul, one_mul]
          exact add_le_add hreal hpowC

/-- The actual fixed-point Gaussian input approximates the analytic Gaussian coefficient
uniformly through a finite cutoff, for rational σ=sn/sd. -/
theorem mordellGaussCoefInputFx_error_finite
    (σ : ℝ) (p P N sn sd j : ℕ) (hsd : 0 < sd)
    (hσ : σ = (sn : ℝ) / sd) (hj : Even j) (hjN : j / 2 ≤ N) :
    ‖GFx.val p (mordellGaussCoefInputFx p P sn sd j) -
        mordellGaussCoef σ j‖ ≤
      1 / 2 ^ (p + 1) +
        (N : ℝ) * mordellGaussianPiApproxBound P sn sd ^ N *
          mordellGaussianPiApproxError P sn sd := by
  obtain ⟨k, hkj⟩ := hj
  have hjEq : j = 2 * k := by omega
  have hreal := mordellGRealInputFx_error p P sn sd k hsd
  have hpow := mordellScaledPiFactorialPower_error P N sn sd k hsd (by omega)
  have hpowC :
      ‖(((-((piFx P : ℝ) / 2 ^ P * ((sn : ℝ) / sd)) ^ k /
            (k.factorial : ℝ) : ℝ) : ℂ) -
        (((-(Real.pi * ((sn : ℝ) / sd))) ^ k /
            (k.factorial : ℝ) : ℝ) : ℂ))‖ ≤
        (N : ℝ) * mordellGaussianPiApproxBound P sn sd ^ N *
          mordellGaussianPiApproxError P sn sd := by
    rw [← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
    exact hpow
  have hanalytic :
      mordellGaussCoef σ (2 * k) =
        (((-(Real.pi * ((sn : ℝ) / sd)) : ℝ) ^ k /
            (k.factorial : ℝ) : ℝ) : ℂ) := by
    unfold mordellGaussCoef
    rw [if_pos (even_two_mul k)]
    unfold mordellGt
    rw [show (2 * k) / 2 = k by omega, hσ]
    norm_cast
    <;> push_cast
    <;> ring
  have hword :
      GFx.val p (mordellGaussCoefInputFx p P sn sd (2 * k)) =
        GFx.val p (mordellGRealInputFx p P sn sd k) := by
    simp [mordellGaussCoefInputFx, even_two_mul]
  rw [hjEq, hword, hanalytic]
  have hsplit :
      GFx.val p (mordellGRealInputFx p P sn sd k) -
          (((-(Real.pi * ((sn : ℝ) / sd)) : ℝ) ^ k /
              (k.factorial : ℝ) : ℝ) : ℂ) =
        (GFx.val p (mordellGRealInputFx p P sn sd k) -
          (((-((piFx P : ℝ) / 2 ^ P * ((sn : ℝ) / sd)) ^ k /
              (k.factorial : ℝ) : ℝ) : ℂ)) +
        (((-((piFx P : ℝ) / 2 ^ P * ((sn : ℝ) / sd)) ^ k /
              (k.factorial : ℝ) : ℝ) : ℂ) -
          (((-(Real.pi * ((sn : ℝ) / sd)) : ℝ) ^ k /
              (k.factorial : ℝ) : ℝ) : ℂ)) := by
      ring
  rw [hsplit]
  exact (norm_add_le _ _).trans (add_le_add hreal hpowC)

/-- A single explicit finite-cutoff error envelope for every cosh input index.
Odd indices are exactly zero; even indices use the Machin perturbation estimate above. -/
noncomputable def mordellHCoefInputErrorBound (p P N : ℕ) : ℝ :=
  1 / 2 ^ (p + 1) +
    (N : ℝ) * mordellPiApproxBound P ^ N * mordellPiApproxError P

/-- A single explicit finite-cutoff error envelope for every Gaussian input index. -/
noncomputable def mordellGaussCoefInputErrorBound
    (p P N sn sd : ℕ) : ℝ :=
  1 / 2 ^ (p + 1) +
    (N : ℝ) * mordellGaussianPiApproxBound P sn sd ^ N *
      mordellGaussianPiApproxError P sn sd

/-- Concrete norm envelope for the exact cosh coefficients through index N. -/
noncomputable def mordellHCoefFiniteNormBound (N : ℕ) : ℝ :=
  2 * (Real.pi + 1) ^ N

/-- Concrete Cauchy norm envelope for the exact recursive coefficients through index N. -/
noncomputable def mordellCoefRecFiniteNormBound (σ : ℝ) (N : ℕ) : ℝ :=
  2 * Real.exp (Real.pi * σ / 16) * 4 ^ N

/-- Every fixed-point cosh input through N has the stated error, including odd zero entries. -/
theorem mordellHCoefInputFx_error_finite_all
    (p P N j : ℕ) (hjN : j ≤ N) :
    ‖GFx.val p (mordellHCoefInputFx p P j) - mordellHcoef j‖ ≤
      mordellHCoefInputErrorBound p P N := by
  by_cases hj : Even j
  · exact mordellHCoefInputFx_error_finite p P N j hj hjN
  · have hword : mordellHCoefInputFx p P j = GFx.gzero := by
      simp [mordellHCoefInputFx, hj]
    have hcoef : mordellHcoef j = 0 := by
      simp [mordellHcoef, hj]
    rw [hword, hcoef]
    simp [mordellHCoefInputErrorBound, GFx.val_gzero]
    positivity

/-- Every fixed-point Gaussian input through N has the stated error, including odd zero entries. -/
theorem mordellGaussCoefInputFx_error_finite_all
    (σ : ℝ) (p P N sn sd j : ℕ) (hsd : 0 < sd)
    (hσ : σ = (sn : ℝ) / sd) (hjN : j / 2 ≤ N) :
    ‖GFx.val p (mordellGaussCoefInputFx p P sn sd j) -
        mordellGaussCoef σ j‖ ≤
      mordellGaussCoefInputErrorBound p P N sn sd := by
  by_cases hj : Even j
  · exact mordellGaussCoefInputFx_error_finite
      σ p P N sn sd j hsd hσ hj hjN
  · have hword : mordellGaussCoefInputFx p P sn sd j = GFx.gzero := by
      simp [mordellGaussCoefInputFx, hj]
    have hcoef : mordellGaussCoef σ j = 0 := by
      simp [mordellGaussCoef, hj]
    rw [hword, hcoef]
    simp [mordellGaussCoefInputErrorBound, GFx.val_gzero]
    positivity

/-- A finite-index absolute bound for the exact cosh Taylor coefficients. -/
theorem mordellHcoef_norm_le_finite
    (N j : ℕ) (hjN : j ≤ N) :
    ‖mordellHcoef j‖ ≤ mordellHCoefFiniteNormBound N := by
  by_cases hj : Even j
  · simp only [mordellHcoef, if_pos hj]
    have hA : ‖mordellA‖ = Real.pi := by
      rw [mordellA, norm_mul, Complex.norm_real, Real.norm_eq_abs,
        abs_of_pos Real.pi_pos, mordellTheta_norm_eq_one, mul_one]
    have hfact : (1 : ℝ) ≤ (j.factorial : ℝ) := by
      exact_mod_cast Nat.succ_le_of_lt (Nat.factorial_pos j)
    have hpowPi :
        Real.pi ^ j ≤ (Real.pi + 1) ^ j := by
      exact pow_le_pow_left₀ (le_of_lt Real.pi_pos) (by linarith) j
    have hpowN : (Real.pi + 1) ^ j ≤ (Real.pi + 1) ^ N := by
      exact pow_le_pow_right₀ (by linarith [Real.pi_pos]) hjN
    have hnorm :
        ‖mordellA ^ j / (j.factorial : ℂ)‖ =
          Real.pi ^ j / (j.factorial : ℝ) := by
      rw [norm_div, norm_pow, hA]
      simp
    rw [hnorm]
    calc
      Real.pi ^ j / (j.factorial : ℝ) ≤ Real.pi ^ j :=
        div_le_self (by positivity) hfact
      _ ≤ (Real.pi + 1) ^ j := hpowPi
      _ ≤ (Real.pi + 1) ^ N := hpowN
      _ ≤ 2 * (Real.pi + 1) ^ N := by
        have hbase : 0 ≤ (Real.pi + 1) ^ N := by positivity
        linarith
  · have hzero : mordellHcoef j = 0 := by simp [mordellHcoef, hj]
    rw [hzero, mordellHCoefFiniteNormBound]
    simp
    positivity

/-- The recursive Mordell coefficients inherit the existing Cauchy bound on every finite range. -/
theorem mordellCoefRec_norm_le_finite
    (σ : ℝ) (hσ : 0 ≤ σ) (N k : ℕ) (hkN : k ≤ N) :
    ‖mordellCoefRec σ k‖ ≤ mordellCoefRecFiniteNormBound σ N := by
  rw [mordellCoefRec_eq]
  have h := norm_mordellCoef_le σ hσ k
  have hpow : (4 : ℝ) ^ k ≤ 4 ^ N := by
    exact pow_le_pow_right₀ (by norm_num) hkN
  calc
    ‖mordellCoef σ k‖ ≤
        2 * Real.exp (Real.pi * σ / 16) * 4 ^ k := h
    _ ≤ 2 * Real.exp (Real.pi * σ / 16) * 4 ^ N :=
      mul_le_mul_of_nonneg_left hpow (by positivity)
    _ = mordellCoefRecFiniteNormBound σ N := rfl

/-- The finite-cutoff fixed-point Mordell table, instantiated with the actual integer
constructors. This is the coefficient-generation certificate used by the low-mode evaluator:
all hypotheses are discharged from the Machin π bound, the rational σ input, and the existing
Cauchy coefficient estimate. -/
theorem mordellCoefFxTable_error_concrete
    (σ : ℝ) (p P N sn sd : ℕ) (hsd : 0 < sd)
    (hσ : σ = (sn : ℝ) / sd) :
    ∀ n ≤ N, ∀ k, k ≤ n →
      ‖GFx.val p
          (mordellCoefFxTable p
            (mordellGaussCoefInputFx p P sn sd)
            (mordellHCoefInputFx p P) n k) -
        mordellCoefRec σ k‖ ≤
          mordellCoefFxErrorBudget p
            (mordellGaussCoefInputErrorBound p P N sn sd)
            (mordellGaussCoefInputErrorBound p P N sn sd)
            (mordellHCoefInputErrorBound p P N)
            (mordellHCoefFiniteNormBound N)
            (mordellCoefRecFiniteNormBound σ N) n := by
  let δg := mordellGaussCoefInputErrorBound p P N sn sd
  let δh := mordellHCoefInputErrorBound p P N
  let Bh := mordellHCoefFiniteNormBound N
  let Bc := mordellCoefRecFiniteNormBound σ N
  have hσ_nonneg : 0 ≤ σ := by
    rw [hσ]
    positivity
  have hδg : 0 ≤ δg := by
    dsimp [δg, mordellGaussCoefInputErrorBound,
      mordellGaussianPiApproxBound, mordellGaussianPiApproxError,
      mordellPiApproxBound, mordellPiApproxError]
    positivity
  have hδh : 0 ≤ δh := by
    dsimp [δh, mordellHCoefInputErrorBound,
      mordellPiApproxBound, mordellPiApproxError]
    positivity
  have hBh : 0 ≤ Bh := by
    dsimp [Bh, mordellHCoefFiniteNormBound]
    positivity
  have hBc : 0 ≤ Bc := by
    dsimp [Bc, mordellCoefRecFiniteNormBound]
    positivity
  have hc0 : mordellCoefRec σ 0 = 1 := by
    rw [mordellCoefRec_eq]
    have hrec := mordellCoef_recursion σ 0
    simpa [mordellHcoef_zero, mordellGaussCoef, mordellGt] using hrec
  have hinit :
      ‖GFx.val p (mordellGaussCoefInputFx p P sn sd 0) -
        mordellCoefRec σ 0‖ ≤ δg := by
    have hzero := mordellGaussCoefInputFx_error_finite_all
      σ p P N sn sd 0 hsd hσ (by omega)
    simpa [δg, hc0, mordellGaussCoef, mordellGt] using hzero
  have hg : ∀ n, n < N →
      ‖GFx.val p (mordellGaussCoefInputFx p P sn sd (n + 1)) -
        mordellGaussCoef σ (n + 1)‖ ≤ δg := by
    intro n hn
    exact mordellGaussCoefInputFx_error_finite_all
      σ p P N sn sd (n + 1) hsd hσ (by omega)
  have hh : ∀ i, i < N →
      ‖GFx.val p (mordellHCoefInputFx p P (i + 1)) -
        mordellHcoef (i + 1)‖ ≤ δh := by
    intro i hi
    exact mordellHCoefInputFx_error_finite_all
      p P N (i + 1) (by omega)
  have hhnorm : ∀ i, i < N → ‖mordellHcoef (i + 1)‖ ≤ Bh := by
    intro i hi
    exact mordellHcoef_norm_le_finite N (i + 1) (by omega)
  have hcnorm : ∀ k, k ≤ N → ‖mordellCoefRec σ k‖ ≤ Bc := by
    intro k hk
    exact mordellCoefRec_norm_le_finite σ hσ_nonneg N k hk
  simpa [δg, δh, Bh, Bc] using
    (mordellCoefFxTable_error_finite σ p N
      (mordellGaussCoefInputFx p P sn sd)
      (mordellHCoefInputFx p P)
      δg δg δh Bh Bc
      hδg hδg hδh hBh hBc
      hinit hg hh hhnorm hcnorm)

end ThreeTen
end DirichletDivisor
