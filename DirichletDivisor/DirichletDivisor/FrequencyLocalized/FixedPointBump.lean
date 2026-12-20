module

public import DirichletDivisor.FrequencyLocalized.FixedPointRealExp
public import DirichletDivisor.FsDecay

@[expose] public section

set_option linter.style.whitespace false

/-!
# Certified dyadic samples of the Gevrey bump

For u = U/2^p, the bump exponent is exactly
  -1/(1-u^2) = -2^(2p)/(2^(2p)-U^2).
A single rounded integer division produces the range-reduced exponential
numerator. The error ledger separates that division rounding from the
fixed-point exponential error.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace GFx

/-- Positive denominator in the exact rational expression for the bump
at a dyadic point U/2^p. -/
def bumpDyadicDenominator (p : ℕ) (U : ℤ) : ℤ :=
  (2 : ℤ) ^ (2 * p) - U * U

/-- Rounded numerator for the exponent after reducing the exponential
argument by 2^(2p). -/
def bumpDyadicExponentNumerator (p q : ℕ) (U : ℤ) : ℤ :=
  rdivG (-((2 : ℤ) ^ q)) (bumpDyadicDenominator p U)

/-- Fixed-point approximation to the unnormalized bump at U/2^p.
The precision q is retained through all 2p rounded squarings. -/
def bumpDyadicFixed (p q : ℕ) (U : ℤ) : GFx :=
  expRealWide q (2 * p) (bumpDyadicExponentNumerator p q U)

/-- Exponential is 1-Lipschitz on the nonpositive real axis (ordered case). -/
theorem exp_abs_sub_exp_le_of_nonpos_aux
    (a b : ℝ) (ha : a ≤ 0) (hb : b ≤ 0) (hab : a ≤ b) :
    |Real.exp a - Real.exp b| ≤ |a - b| := by
  let d : ℝ := b - a
  have hd : 0 ≤ d := by dsimp [d]; linarith
  have hexpA : Real.exp a = Real.exp b * Real.exp (-d) := by
    have hdecomp : a = b + -d := by dsimp [d]; ring
    rw [hdecomp, Real.exp_add]
  have hfactor0 : 0 ≤ 1 - Real.exp (-d) := by
    have h := Real.exp_le_one_iff.mpr (show -d ≤ 0 by linarith)
    linarith
  have hfactor : 1 - Real.exp (-d) ≤ d := by
    have h := Real.add_one_le_exp (-d)
    linarith
  have hexpB : 0 ≤ Real.exp b := (Real.exp_pos b).le
  have hexpBle : Real.exp b ≤ 1 := Real.exp_le_one_iff.mpr hb
  have hdiff : Real.exp b - Real.exp a =
      Real.exp b * (1 - Real.exp (-d)) := by
    rw [hexpA]
    ring
  rw [abs_of_nonpos (sub_nonpos.mpr (Real.exp_le_exp.mpr hab)), neg_sub, hdiff]
  calc
    Real.exp b * (1 - Real.exp (-d))
        ≤ 1 * d :=
          mul_le_mul hexpBle hfactor hfactor0 zero_le_one
    _ = d := one_mul _
    _ = |a - b| := by
      rw [abs_of_nonpos (by dsimp [d]; linarith)]
      dsimp [d]
      ring

/-- Exponential is 1-Lipschitz on the nonpositive real axis. -/
theorem exp_abs_sub_exp_le_of_nonpos
    (a b : ℝ) (ha : a ≤ 0) (hb : b ≤ 0) :
    |Real.exp a - Real.exp b| ≤ |a - b| := by
  rcases le_total a b with hab | hba
  · exact exp_abs_sub_exp_le_of_nonpos_aux a b ha hb hab
  · have h := exp_abs_sub_exp_le_of_nonpos_aux b a hb ha hba
    simpa only [abs_sub_comm] using h

/-- Exact algebraic identity for the denominator. -/
theorem bumpDyadicDenominator_pos
    (p : ℕ) (U : ℤ) (hU : U * U < (2 : ℤ) ^ (2 * p)) :
    0 < bumpDyadicDenominator p U := by
  exact sub_pos.mpr hU

/-- The rounded exponent numerator lies in [-2^q,0]. The positive
denominator is at most 2^q when q≥2p, and Euclidean division preserves
this interval under nearest-integer rounding. -/
theorem bumpDyadicExponentNumerator_bounds
    (p q : ℕ) (U : ℤ)
    (hqp : 2 * p ≤ q)
    (hU : U * U < (2 : ℤ) ^ (2 * p)) :
    |(bumpDyadicExponentNumerator p q U : ℝ)| ≤ 2 ^ q ∧
      bumpDyadicExponentNumerator p q U ≤ 0 := by
  let D : ℤ := bumpDyadicDenominator p U
  let A : ℤ := (2 : ℤ) ^ q
  have hDpos : 0 < D := by
    dsimp [D, bumpDyadicDenominator]
    exact sub_pos.mpr hU
  have hApos : 0 < A := by
    dsimp [A]
    positivity
  have hpowNat : 2 ^ (2 * p) ≤ 2 ^ q :=
    Nat.pow_le_pow_right (by decide : 0 < 2) hqp
  have hpow : (2 : ℤ) ^ (2 * p) ≤ (2 : ℤ) ^ q := by
    exact_mod_cast hpowNat
  have hUsq : 0 ≤ U * U := mul_self_nonneg U
  have hDle : D ≤ A := by
    dsimp [D, A, bumpDyadicDenominator]
    omega
  have hDen : 0 < 2 * D := by omega
  have hNum : 2 * (-A) + D ≤ 0 := by omega
  have hTnonpos : rdivG (-A) D ≤ 0 := by
    unfold rdivG
    exact Int.ediv_nonpos_of_nonpos_of_neg hNum hDen
  have hDone : 1 ≤ D := by omega
  have hA0 : 0 ≤ A := hApos.le
  have hTlower : -A ≤ rdivG (-A) D := by
    unfold rdivG
    apply (Int.le_ediv_iff_mul_le hDen).2
    have hprod := mul_nonneg hA0 (sub_nonneg.mpr hDone)
    nlinarith
  have hTupper : rdivG (-A) D ≤ A := by omega
  have hcast : (A : ℝ) = (2 : ℝ) ^ q := by
    dsimp [A]
    norm_cast
  have hTlower' : -(2 : ℝ) ^ q ≤
      ((rdivG (-A) D : ℤ) : ℝ) := by
    have h : -(A : ℝ) ≤ ((rdivG (-A) D : ℤ) : ℝ) := by
      exact_mod_cast hTlower
    rw [hcast] at h
    exact h
  have hTupper' : ((rdivG (-A) D : ℤ) : ℝ) ≤ (2 : ℝ) ^ q := by
    have h : ((rdivG (-A) D : ℤ) : ℝ) ≤ (A : ℝ) := by
      exact_mod_cast hTupper
    rw [hcast] at h
    exact h
  constructor
  · rw [abs_le]
    constructor
    · exact hTlower'
    · exact hTupper'
  · simpa [bumpDyadicExponentNumerator, D, A] using hTnonpos

/-- The fixed-point bump sample approximates the exact unnormalized Gevrey
bump. The division error contributes 2^(2p-q-1); the range-reduced
exponential contributes the requested 2^-p. The precision budget for
repeated squaring is explicit. -/
theorem bumpDyadicFixed_error
    (p q : ℕ) (U : ℤ)
    (hD : 0 < bumpDyadicDenominator p U)
    (hTbound :
      |(bumpDyadicExponentNumerator p q U : ℝ)| ≤ 2 ^ q)
    (hTnonpos : bumpDyadicExponentNumerator p q U ≤ 0)
    (hbudget :
      (4 : ℝ) ^ (2 * p) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ p) :
    ‖val q (bumpDyadicFixed p q U) -
        (Real.exp
          (-((2 : ℝ) ^ (2 * p) /
            ((bumpDyadicDenominator p U : ℤ) : ℝ))) : ℂ)‖ ≤
      1 / 2 ^ p +
        (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q) := by
  let D : ℤ := bumpDyadicDenominator p U
  let T : ℤ := bumpDyadicExponentNumerator p q U
  let A : ℝ := (2 : ℝ) ^ (2 * p)
  let B : ℝ := (2 : ℝ) ^ q
  let x : ℝ := (T : ℝ) / B * A
  have hDpos : 0 < D := by
    simpa [D] using hD
  have hTabs : |(T : ℝ)| ≤ 2 ^ q := by
    simpa [T] using hTbound
  have hTneg : T ≤ 0 := by
    simpa [T] using hTnonpos
  have hwide :
      ‖val q (expRealWide q (2 * p) T) -
          (Real.exp x : ℂ)‖ ≤ 1 / 2 ^ p := by
    have h := expRealWide_error_le p q (2 * p) T hTabs hTneg hbudget
    have hexp :
        Complex.exp ((((T : ℝ) / B : ℝ) : ℂ)) ^ (2 ^ (2 * p)) =
          Complex.exp (x : ℂ) := by
      rw [← Complex.exp_nat_mul]
      congr 1
      dsimp [x, A, B]
      push_cast
      ring
    rw [hexp] at h
    rw [Complex.ofReal_exp]
    exact h
  have hround := rdivG_error (-((2 : ℤ) ^ q)) D hDpos
  have hroundReal :
      |(T : ℝ) - (-(B / (D : ℝ)))| ≤ 1 / 2 := by
    have e : ((-((2 : ℤ) ^ q) : ℤ) : ℝ) / (D : ℝ) = -(B / (D : ℝ)) := by
      dsimp [B]
      push_cast
      ring
    rw [← e]
    exact hround
  have hformula :
      x - (-A / (D : ℝ)) =
        ((T : ℝ) - (-(B / (D : ℝ)))) * (A / B) := by
    have hBne : B ≠ 0 := by dsimp [B]; positivity
    have hDne : (D : ℝ) ≠ 0 := by exact_mod_cast hDpos.ne'
    dsimp [x]
    field_simp
    try ring
  have hshift :
      |x - (-A / (D : ℝ))| ≤ A / (2 * B) := by
    have hApos : 0 < A := by dsimp [A]; positivity
    have hBpos : 0 < B := by dsimp [B]; positivity
    rw [hformula, abs_mul, abs_of_pos (div_pos hApos hBpos)]
    calc
      |(T : ℝ) - (-(B / (D : ℝ)))| * (A / B)
          ≤ (1 / 2) * (A / B) :=
            mul_le_mul_of_nonneg_right hroundReal (div_pos hApos hBpos).le
      _ = A / (2 * B) := by ring
  have hx : x ≤ 0 := by
    dsimp [x]
    have hTreal : (T : ℝ) ≤ 0 := by exact_mod_cast hTnonpos
    have hdiv : (T : ℝ) / B ≤ 0 :=
      div_nonpos_of_nonpos_of_nonneg hTreal (by positivity)
    exact mul_nonpos_of_nonpos_of_nonneg hdiv (by positivity)
  have hy : -A / (D : ℝ) ≤ 0 := by
    apply div_nonpos_of_nonpos_of_nonneg
    · have hApos : 0 < A := by dsimp [A]; positivity
      linarith
    · exact_mod_cast hDpos.le
  have hexpLip :=
    exp_abs_sub_exp_le_of_nonpos x (-A / (D : ℝ)) hx hy
  have hcomplex :
      ‖(Real.exp x : ℂ) -
          (Real.exp (-A / (D : ℝ)) : ℂ)‖ ≤ A / (2 * B) := by
    rw [← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
    exact hexpLip.trans hshift
  have htri := norm_sub_le_norm_sub_add_norm_sub
    (val q (expRealWide q (2 * p) T))
    (Real.exp x : ℂ)
    (Real.exp (-A / (D : ℝ) : ℝ) : ℂ)
  have hgoal : -((2 : ℝ) ^ (2 * p) / ((bumpDyadicDenominator p U : ℤ) : ℝ)) =
      -A / (D : ℝ) := by
    dsimp [A, D]
    ring
  rw [hgoal]
  calc
    ‖val q (bumpDyadicFixed p q U) -
        (Real.exp (-A / (D : ℝ)) : ℂ)‖
      = ‖val q (expRealWide q (2 * p) T) -
          (Real.exp (-A / (D : ℝ)) : ℂ)‖ := by rfl
    _ ≤ ‖val q (expRealWide q (2 * p) T) - (Real.exp x : ℂ)‖ +
          ‖(Real.exp x : ℂ) -
            (Real.exp (-A / (D : ℝ)) : ℂ)‖ := htri
    _ ≤ 1 / 2 ^ p + A / (2 * B) :=
      add_le_add hwide hcomplex
    _ = 1 / 2 ^ p +
        (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q) := by
          dsimp [A, B]

          ring

/-- The dyadic fixed-point evaluator approximates the actual Gevrey bump
at an interior dyadic argument. -/
theorem bumpDyadicFixed_error_to_bump
    (p q : ℕ) (U : ℤ)
    (hqp : 2 * p ≤ q)
    (hU : U * U < (2 : ℤ) ^ (2 * p))
    (hbudget :
      (4 : ℝ) ^ (2 * p) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ p) :
    ‖val q (bumpDyadicFixed p q U) -
        (bump ((U : ℝ) / 2 ^ p) : ℂ)‖ ≤
      1 / 2 ^ p +
        (2 : ℝ) ^ (2 * p) / (2 * (2 : ℝ) ^ q) := by
  have hUreal : (U : ℝ) ^ 2 < (2 : ℝ) ^ (2 * p) := by
    rw [sq]
    exact_mod_cast hU
  have hTbounds := bumpDyadicExponentNumerator_bounds p q U hqp hU
  have hpow : (2 : ℝ) ^ (2 * p) = ((2 : ℝ) ^ p) ^ 2 := by
    rw [show 2 * p = p * 2 by omega, pow_mul]
  have harg : ((U : ℝ) / 2 ^ p) ^ 2 < 1 := by
    rw [div_pow]
    exact (div_lt_one (by positivity)).2 (by rw [← hpow]; exact hUreal)
  have hdenom :
      1 - ((U : ℝ) / 2 ^ p) ^ 2 =
        ((bumpDyadicDenominator p U : ℤ) : ℝ) /
          (2 : ℝ) ^ (2 * p) := by
    rw [div_pow, hpow]
    dsimp [bumpDyadicDenominator]
    push_cast
    field_simp
    try ring
  have hD : (bumpDyadicDenominator p U : ℝ) ≠ 0 := by
    exact_mod_cast (ne_of_gt (bumpDyadicDenominator_pos p U hU))
  have hexponent :
      -(1 / (1 - ((U : ℝ) / 2 ^ p) ^ 2)) =
        -((2 : ℝ) ^ (2 * p) /
          ((bumpDyadicDenominator p U : ℤ) : ℝ)) := by
    rw [hdenom]
    field_simp
    try ring
  rw [bump_eq_exp _ harg, hexponent]
  exact bumpDyadicFixed_error p q U
    (bumpDyadicDenominator_pos p U hU)
    hTbounds.1 hTbounds.2 hbudget

end GFx
end ThreeTen
end DirichletDivisor
