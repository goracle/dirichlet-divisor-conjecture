module

public import DirichletDivisor.FrequencyLocalized.FixedPointExpWide
public import DirichletDivisor.FrequencyLocalized.FixedPointWatsonInputs

@[expose] public section

set_option linter.style.whitespace false

/-!
# Rational unit phases by exact modular reduction and fixed-point exponentiation

A rational phase only depends on its numerator modulo the denominator.  We choose the centered
residue r with |r/b| ≤ 1/2, so its angle 2πr/b lies in [-π,π].  The angle is converted to a
fixed-point integer using the Machin π word and rounded integer division, then evaluated by
the already-certified wide exponential.  This gives a concrete GFx word for every rational
unit phase, with its range-reduction and numerical errors separated.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The centered representative of a numerator modulo a positive denominator. -/
def centeredResidue (a b : ℤ) : ℤ :=
  if 2 * (a % b) ≤ b then a % b else a % b - b

/-- The centered residue lies in the interval [-b/2,b/2]. -/
theorem centeredResidue_abs_le (a b : ℤ) (hb : 0 < b) :
    2 * |centeredResidue a b| ≤ b := by
  have hr0 : 0 ≤ a % b := Int.emod_nonneg _ hb.ne'
  have hrb : a % b < b := Int.emod_lt_of_pos _ hb
  by_cases h : 2 * (a % b) ≤ b
  · rw [centeredResidue, if_pos h, abs_of_nonneg hr0]
    omega
  · have hrneg : a % b - b ≤ 0 := by omega
    rw [centeredResidue, if_neg h, abs_of_nonpos hrneg]
    omega

/-- The centered rational residue has absolute value at most one half. -/
theorem centeredResidue_ratio_abs_le (a b : ℤ) (hb : 0 < b) :
    |(centeredResidue a b : ℝ) / (b : ℝ)| ≤ 1 / 2 := by
  have hbR : (0 : ℝ) < b := by exact_mod_cast hb
  have hr : 2 * |(centeredResidue a b : ℝ)| ≤ (b : ℝ) := by
    exact_mod_cast centeredResidue_abs_le a b hb
  rw [abs_div, abs_of_pos hbR, div_le_iff₀ hbR]
  nlinarith

/-- Exact periodic reduction of a rational phase to its centered residue. -/
theorem unitPhase_rat_centered (a b : ℤ) (hb : 0 < b) :
    unitPhase ((a : ℝ) / (b : ℝ)) =
      unitPhase ((centeredResidue a b : ℝ) / (b : ℝ)) := by
  have hbR : (b : ℝ) ≠ 0 := by exact_mod_cast hb.ne'
  have hdiv : a = b * (a / b) + a % b := by
    have h := Int.mul_ediv_add_emod a b
    first | linarith | omega
  have hdivR : (a : ℝ) = (b : ℝ) * (a / b : ℤ) + (a % b : ℤ) := by
    exact_mod_cast hdiv
  have hquot :
      (a : ℝ) / (b : ℝ) =
        ((a % b : ℤ) : ℝ) / (b : ℝ) + (a / b : ℤ) := by
    rw [hdivR]
    field_simp
    ring
  by_cases h : 2 * (a % b) ≤ b
  · have hphase :
        (a : ℝ) / (b : ℝ) =
          (centeredResidue a b : ℝ) / (b : ℝ) + (a / b : ℤ) := by
      rw [hquot, centeredResidue, if_pos h]
    rw [hphase, unitPhase_add_int]
  · have hshift :
        ((a % b : ℤ) : ℝ) / (b : ℝ) =
          ((a % b - b : ℤ) : ℝ) / (b : ℝ) + 1 := by
      push_cast
      field_simp
      ring
    have hphase :
        (a : ℝ) / (b : ℝ) =
          (centeredResidue a b : ℝ) / (b : ℝ) + (a / b + 1 : ℤ) := by
      rw [hquot, hshift, centeredResidue, if_neg h]
      push_cast
      ring
    rw [hphase, unitPhase_add_int]

/-- Integer angle T approximating 2^q times the reduced angle 2πr/b.
The fixed-point π approximation is taken at the independent precision P. -/
def ratUnitPhaseAngle (q P : ℕ) (a b : ℤ) : ℤ :=
  GFx.rdivG
    (piFx P * (2 : ℤ) ^ (q + 1) * centeredResidue a b)
    ((2 : ℤ) ^ P * b)

/-- The fixed-point word for the rational phase exp(2π i a/b), returned at scale q+2
because the wide exponential internally performs two squarings. -/
def ratUnitPhaseFx (q P : ℕ) (a b : ℤ) : GFx :=
  GFx.expIwide q (ratUnitPhaseAngle q P a b)

/-- Error in the represented real angle, before exponentiation. -/
theorem ratUnitPhaseAngle_error (q P : ℕ) (a b : ℤ) (hb : 0 < b) :
    |(ratUnitPhaseAngle q P a b : ℝ) / 2 ^ q -
        2 * Real.pi * ((centeredResidue a b : ℝ) / b)|
      ≤ 1 / 2 ^ (q + 1) + 20 * ((P : ℝ) + 1) / 2 ^ P := by
  let r : ℤ := centeredResidue a b
  let num : ℤ := piFx P * (2 : ℤ) ^ (q + 1) * r
  let den : ℤ := (2 : ℤ) ^ P * b
  have hbR : (0 : ℝ) < b := by exact_mod_cast hb
  have hden : 0 < den := by
    dsimp [den]
    positivity
  have hround := GFx.rdivG_error num den hden
  have hround' :
      |(ratUnitPhaseAngle q P a b : ℝ) - (num : ℝ) / (den : ℝ)| ≤ 1 / 2 := by
    simpa [ratUnitPhaseAngle, num, den, r] using hround
  have hscale :
      (num : ℝ) / (den : ℝ) / 2 ^ q =
        2 * ((piFx P : ℝ) / 2 ^ P) * ((r : ℝ) / (b : ℝ)) := by
    dsimp [num, den]
    push_cast
    rw [pow_succ]
    field_simp
  have hratio : |(r : ℝ) / (b : ℝ)| ≤ 1 / 2 := by
    rw [abs_div, abs_of_pos hbR]
    have hr : 2 * |(r : ℝ)| ≤ (b : ℝ) := by
      dsimp [r]
      exact_mod_cast centeredResidue_abs_le a b hb
    rw [div_le_iff₀ hbR]
    nlinarith
  have hroundScaled :
      |(ratUnitPhaseAngle q P a b : ℝ) / 2 ^ q -
          2 * ((piFx P : ℝ) / 2 ^ P) * ((r : ℝ) / (b : ℝ))| ≤
        1 / 2 ^ (q + 1) := by
    have hdiff :
        (ratUnitPhaseAngle q P a b : ℝ) / 2 ^ q -
            2 * ((piFx P : ℝ) / 2 ^ P) * ((r : ℝ) / (b : ℝ)) =
          ((ratUnitPhaseAngle q P a b : ℝ) - (num : ℝ) / (den : ℝ)) / 2 ^ q := by
      rw [sub_div, hscale]
    rw [hdiff, abs_div, abs_of_pos (by positivity : (0 : ℝ) < 2 ^ q)]
    calc
      |(ratUnitPhaseAngle q P a b : ℝ) - (num : ℝ) / (den : ℝ)| / 2 ^ q
          ≤ (1 / 2) / 2 ^ q := by
            gcongr
      _ = 1 / 2 ^ (q + 1) := by rw [pow_succ]; ring
  have hπ := piFx_error P
  have hπpart :
      |2 * ((piFx P : ℝ) / 2 ^ P) * ((r : ℝ) / (b : ℝ)) -
          2 * Real.pi * ((r : ℝ) / (b : ℝ))| ≤
        20 * ((P : ℝ) + 1) / 2 ^ P := by
    have heq :
        2 * ((piFx P : ℝ) / 2 ^ P) * ((r : ℝ) / (b : ℝ)) -
            2 * Real.pi * ((r : ℝ) / (b : ℝ)) =
          2 * (((piFx P : ℝ) / 2 ^ P - Real.pi) * ((r : ℝ) / (b : ℝ))) := by ring
    rw [heq]
    simp only [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    calc
      2 * (|((piFx P : ℝ) / 2 ^ P) - Real.pi| * |(r : ℝ) / (b : ℝ)|)
          ≤ 2 * ((20 * ((P : ℝ) + 1) / 2 ^ P) * (1 / 2)) := by
            gcongr
      _ = 20 * ((P : ℝ) + 1) / 2 ^ P := by ring
  exact (abs_sub_le _ _ _).trans (add_le_add hroundScaled hπpart)

/-- The Machin approximation to π has error at most one quarter once P≥10. -/
theorem piFx_error_le_quarter (P : ℕ) (hP : 10 ≤ P) :
    20 * ((P : ℝ) + 1) / 2 ^ P ≤ 1 / 4 := by
  have hNat : 80 * (P + 1) ≤ 2 ^ P := by
    induction P, hP using Nat.le_induction with
    | base => norm_num
    | succ P hP ih =>
        calc
          80 * (P + 1 + 1) ≤ 2 * (80 * (P + 1)) := by omega
          _ ≤ 2 * 2 ^ P := Nat.mul_le_mul_left 2 ih
          _ = 2 ^ P * 2 := by ring
          _ = 2 ^ (P + 1) := by rw [pow_succ]
  have hReal : 80 * ((P : ℝ) + 1) ≤ (2 : ℝ) ^ P := by
    exact_mod_cast hNat
  rw [div_le_iff₀ (by positivity : (0 : ℝ) < 2 ^ P)]
  nlinarith

/-- With q≥1 and P≥10, the centered angle is guaranteed to lie in the
[-4,4] input interval of the wide exponential. -/
theorem ratUnitPhaseAngle_abs_le_four
    (q P : ℕ) (a b : ℤ) (hb : 0 < b) (hq : 1 ≤ q) (hP : 10 ≤ P) :
    |(ratUnitPhaseAngle q P a b : ℝ)| ≤ 4 * 2 ^ q := by
  let r : ℝ := (centeredResidue a b : ℝ) / (b : ℝ)
  have hr : |r| ≤ 1 / 2 := by
    simpa [r] using centeredResidue_ratio_abs_le a b hb
  have hπquarter := piFx_error_le_quarter P hP
  have hroundQuarter : 1 / 2 ^ (q + 1 : ℕ) ≤ (1 / 4 : ℝ) := by
    have hpow : (4 : ℝ) ≤ (2 : ℝ) ^ (q + 1) := by
      calc
        (4 : ℝ) = 2 ^ 2 := by norm_num
        _ ≤ 2 ^ (q + 1) :=
          pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2) (by omega)
    exact one_div_le_one_div_of_le (by norm_num) hpow
  have herr : 1 / 2 ^ (q + 1 : ℕ) +
      20 * ((P : ℝ) + 1) / 2 ^ P ≤ 1 / 2 := by
    linarith
  have htrue : |2 * Real.pi * r| ≤ Real.pi := by
    calc
      |2 * Real.pi * r| = 2 * Real.pi * |r| := by
        rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2),
          abs_of_pos Real.pi_pos]
      _ ≤ 2 * Real.pi * (1 / 2) := by
        exact mul_le_mul_of_nonneg_left hr (by positivity)
      _ = Real.pi := by ring
  have hang : |(ratUnitPhaseAngle q P a b : ℝ) / 2 ^ q - 2 * Real.pi * r| ≤ 1 / 2 := by
    refine le_trans ?_ herr
    simpa [r] using ratUnitPhaseAngle_error q P a b hb
  have hscaled :
      |(ratUnitPhaseAngle q P a b : ℝ) / 2 ^ q| ≤ 1 / 2 + Real.pi := by
    calc
      |(ratUnitPhaseAngle q P a b : ℝ) / 2 ^ q|
          ≤ |(ratUnitPhaseAngle q P a b : ℝ) / 2 ^ q - 2 * Real.pi * r| +
              |2 * Real.pi * r| := by
                simpa using abs_sub_le
                  ((ratUnitPhaseAngle q P a b : ℝ) / 2 ^ q) (2 * Real.pi * r) 0
      _ ≤ 1 / 2 + Real.pi := add_le_add hang htrue
  have hscaled' :
      |(ratUnitPhaseAngle q P a b : ℝ) / 2 ^ q| ≤ 4 :=
    hscaled.trans (le_of_lt (by nlinarith [Real.pi_lt_d4]))
  have hpowpos : (0 : ℝ) < 2 ^ q := by positivity
  have hmul :
      |(ratUnitPhaseAngle q P a b : ℝ)| =
        |(ratUnitPhaseAngle q P a b : ℝ) / 2 ^ q| * 2 ^ q := by
    rw [abs_div, abs_of_pos hpowpos]
    field_simp
  calc
    |(ratUnitPhaseAngle q P a b : ℝ)| =
        |(ratUnitPhaseAngle q P a b : ℝ) / 2 ^ q| * 2 ^ q := hmul
    _ ≤ 4 * 2 ^ q :=
      mul_le_mul_of_nonneg_right hscaled' (by positivity)

/-- Certified fixed-point rational unit phase.  The π precision and exponential precision
hypotheses alone imply the wide-exponential range condition. -/
theorem ratUnitPhaseFx_error
    (q P : ℕ) (a b : ℤ) (hb : 0 < b) (hq : 5 ≤ q) (hP : 10 ≤ P) :
    ‖GFx.val (q + 2) (ratUnitPhaseFx q P a b) -
        unitPhase ((a : ℝ) / (b : ℝ))‖ ≤
      (18 * (((q + 2 : ℕ) : ℝ) + 4) + 4) / 2 ^ (q + 2) +
        (1 / 2 ^ (q + 1) + 20 * ((P : ℝ) + 1) / 2 ^ P) *
          Real.exp (1 / 2 ^ (q + 1) + 20 * ((P : ℝ) + 1) / 2 ^ P) := by
  let T : ℤ := ratUnitPhaseAngle q P a b
  let r : ℝ := (centeredResidue a b : ℝ) / b
  let s : ℝ := (T : ℝ) / 2 ^ q
  let ε : ℝ := 1 / 2 ^ (q + 1) + 20 * ((P : ℝ) + 1) / 2 ^ P
  have hT' : |(T : ℝ)| ≤ 4 * 2 ^ q := by
    simpa [T] using ratUnitPhaseAngle_abs_le_four q P a b hb (by omega) hP
  have hwide := GFx.expIwide_error q hq T hT'
  have hangle : |s - 2 * Real.pi * r| ≤ ε := by
    simpa [s, r, ε, T] using ratUnitPhaseAngle_error q P a b hb
  have hε : 0 ≤ ε := by positivity
  have hphaseCentered :
      unitPhase ((a : ℝ) / (b : ℝ)) =
        unitPhase r := by
    simpa [r] using unitPhase_rat_centered a b hb
  have hphaseExp :
      unitPhase r = Complex.exp (Complex.I * ((2 * Real.pi * r : ℝ) : ℂ)) := by
    unfold unitPhase
    congr 1
    push_cast
    ring
  let z : ℂ := Complex.I * ((s - 2 * Real.pi * r : ℝ) : ℂ)
  have hzNorm : ‖z‖ = |s - 2 * Real.pi * r| := by
    dsimp [z]
    rw [norm_mul, Complex.norm_I, one_mul, Complex.norm_real, Real.norm_eq_abs]
  have hsum :
      (∑ m ∈ Finset.range 1, z ^ m / (m.factorial : ℂ)) = 1 := by
    simp
  have hexpBound := Complex.norm_exp_sub_sum_le_norm_mul_exp z 1
  rw [hsum, pow_one] at hexpBound
  have hExpDiff :
      ‖Complex.exp (Complex.I * (s : ℂ)) -
          unitPhase ((a : ℝ) / (b : ℝ))‖ ≤ ε * Real.exp ε := by
    have hdiff :
        Complex.exp (Complex.I * (s : ℂ)) -
            Complex.exp (Complex.I * ((2 * Real.pi * r : ℝ) : ℂ)) =
          Complex.exp (Complex.I * ((2 * Real.pi * r : ℝ) : ℂ)) *
            (Complex.exp z - 1) := by
      calc
        Complex.exp (Complex.I * (s : ℂ)) -
            Complex.exp (Complex.I * ((2 * Real.pi * r : ℝ) : ℂ)) =
          Complex.exp (Complex.I * ((2 * Real.pi * r : ℝ) : ℂ) + z) -
            Complex.exp (Complex.I * ((2 * Real.pi * r : ℝ) : ℂ)) := by
              rw [show Complex.I * (s : ℂ) =
                  Complex.I * ((2 * Real.pi * r : ℝ) : ℂ) + z by
                dsimp [z]
                push_cast
                ring]
        _ = Complex.exp (Complex.I * ((2 * Real.pi * r : ℝ) : ℂ)) *
              (Complex.exp z - 1) := by
              rw [Complex.exp_add]
              ring
    rw [hphaseCentered, hphaseExp, hdiff, norm_mul, GFx.norm_exp_I_mul, one_mul]
    have hnormle : ‖z‖ ≤ ε := by
      rw [hzNorm]
      exact hangle
    have hexpmono : Real.exp ‖z‖ ≤ Real.exp ε := Real.exp_monotone hnormle
    have hm := mul_le_mul hnormle hexpmono (Real.exp_nonneg _) hε
    exact hexpBound.trans hm
  have hwide' :
      ‖GFx.val (q + 2) (ratUnitPhaseFx q P a b) -
          Complex.exp (Complex.I * (s : ℂ))‖ ≤
        (18 * (((q + 2 : ℕ) : ℝ) + 4) + 4) / 2 ^ (q + 2) := by
    simpa [ratUnitPhaseFx, T, s] using hwide
  calc
    ‖GFx.val (q + 2) (ratUnitPhaseFx q P a b) -
        unitPhase ((a : ℝ) / (b : ℝ))‖
        ≤ ‖GFx.val (q + 2) (ratUnitPhaseFx q P a b) -
            Complex.exp (Complex.I * (s : ℂ))‖ +
          ‖Complex.exp (Complex.I * (s : ℂ)) -
            unitPhase ((a : ℝ) / (b : ℝ))‖ := norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ (18 * (((q + 2 : ℕ) : ℝ) + 4) + 4) / 2 ^ (q + 2) +
        ε * Real.exp ε := add_le_add hwide' hExpDiff
    _ = _ := by rfl

end ThreeTen
end DirichletDivisor
