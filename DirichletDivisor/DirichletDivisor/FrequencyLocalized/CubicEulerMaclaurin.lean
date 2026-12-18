module

public import DirichletDivisor.FrequencyLocalized.CubicParitySplit
public import TauCeti.Analysis.Asymptotics.Sum.EulerMaclaurin

@[expose] public section

set_option linter.style.whitespace false

/-!
# Euler–Maclaurin for the weighted cubic phase (Hiary Lemma 5.1, WP C3, part 1)

For `f(y) = (y/K)^j · e(c y³ + x y)` (Hiary's `f_{K,j,x,c}`), this file applies Tau Ceti's
Euler–Maclaurin formula (`TauCeti.sum_Icc_eq_eulerMaclaurin`, even order `2M`) to the interval
`[0, K]`:

`∑_{n=0}^K f n = ∫₀^K f + ½(f 0 + f K) + ∑_{s=1}^{M-1} B_{2s}/(2s)! (f^{(2s-1)}(K) - f^{(2s-1)}(0))`
`    + ∫₀^K ((B_{2M} - B_{2M}({y}))/(2M)!) f^{(2M)}(y) dy`.

Only the identity and a sup-norm style remainder inequality are proved here.  Hiary's
printed range of Bernoulli terms is `m = 1..M`; Tau Ceti's DLMF form sums `s = 1..M-1` and puts the
`B_{2M}` term into the remainder, which is the same statement after moving one term.

Status: the derivative bound (Hiary Lemma 5.2, `|f^{(m)}| ≤ (6π c K² + 3π/2 + (2m+j)/K)^m`) is
the next file (`CubicDerivativeBound`); nothing here depends on it.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset intervalIntegral
open scoped Nat

/-- Hiary's `f_{K,j,x,c}(y) = (y/K)^j e(c y³ + x y)`, as a function of a real variable. -/
noncomputable def cubicIntegrand (K : ℕ) (j : ℕ) (x c : ℝ) (y : ℝ) : ℂ :=
  (((y / (K : ℝ) : ℝ)) : ℂ) ^ j * unitPhase (c * y ^ 3 + x * y)

theorem cubicIntegrand_contDiff (K j : ℕ) (x c : ℝ) (n : ℕ) :
    ContDiff ℝ n (cubicIntegrand K j x c) := by
  unfold cubicIntegrand unitPhase
  have hr : ContDiff ℝ n (fun y : ℝ => (((y / (K : ℝ) : ℝ)) : ℂ)) :=
    Complex.ofRealCLM.contDiff.comp (contDiff_id.div_const _)
  have hq : ContDiff ℝ n (fun y : ℝ => c * y ^ 3 + x * y) := by
    exact (contDiff_const.mul (contDiff_id.pow 3)).add (contDiff_const.mul contDiff_id)
  have hp : ContDiff ℝ n
      (fun y : ℝ => 2 * (Real.pi : ℂ) * Complex.I * ((c * y ^ 3 + x * y : ℝ) : ℂ)) :=
    contDiff_const.mul (Complex.ofRealCLM.contDiff.comp hq)
  exact (hr.pow j).mul (Complex.contDiff_exp.comp hp)

/-- **Euler–Maclaurin for the cubic phase** (Hiary Lemma 5.1 in Tau Ceti's even-order form). -/
theorem cubicIntegrand_eulerMaclaurin (K j : ℕ) (x c : ℝ) {M : ℕ} (hM : 1 ≤ M) :
    ∑ n ∈ Icc (0 : ℤ) (K : ℤ), cubicIntegrand K j x c (n : ℝ) =
      (∫ y in ((0 : ℤ) : ℝ)..((K : ℤ) : ℝ), cubicIntegrand K j x c y) +
        (2 : ℝ)⁻¹ • cubicIntegrand K j x c ((0 : ℤ) : ℝ) +
        (2 : ℝ)⁻¹ • cubicIntegrand K j x c ((K : ℤ) : ℝ) +
      ∑ s ∈ Ico 1 M, (bernoulli (2 * s) / (2 * s)! : ℝ) •
        (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
            (Set.Icc ((0 : ℤ) : ℝ) ((K : ℤ) : ℝ)) ((K : ℤ) : ℝ) -
          iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c)
            (Set.Icc ((0 : ℤ) : ℝ) ((K : ℤ) : ℝ)) ((0 : ℤ) : ℝ)) +
      ∫ y in ((0 : ℤ) : ℝ)..((K : ℤ) : ℝ),
        ((bernoulli (2 * M) - bernoulliFun (2 * M) (Int.fract y)) / (2 * M)! : ℝ) •
          iteratedDerivWithin (2 * M) (cubicIntegrand K j x c)
            (Set.Icc ((0 : ℤ) : ℝ) ((K : ℤ) : ℝ)) y :=
  TauCeti.sum_Icc_eq_eulerMaclaurin (a := 0) (n := (K : ℤ)) (by positivity) hM
    ((cubicIntegrand_contDiff K j x c (2 * M)).contDiffOn)

/-- Generic norm bound for the Euler–Maclaurin remainder: if the periodic-Bernoulli kernel is
bounded by `C` and `v` is continuous on `[0, b]`, the remainder integral is at most
`C/(2M)! · ∫₀^b ‖v‖`. -/
theorem em_remainder_norm_le {b : ℝ} (hb : 0 ≤ b) {v : ℝ → ℂ}
    (hv : ContinuousOn v (Set.Icc 0 b)) (M : ℕ) {C : ℝ}
    (hC : ∀ t : ℝ, |bernoulli (2 * M) - bernoulliFun (2 * M) (Int.fract t)| ≤ C) :
    ‖∫ y in (0 : ℝ)..b,
        ((bernoulli (2 * M) - bernoulliFun (2 * M) (Int.fract y)) / (2 * M)! : ℝ) • v y‖ ≤
      C / (2 * M)! * ∫ y in (0 : ℝ)..b, ‖v y‖ := by
  have hfac : (0 : ℝ) < ((2 * M)! : ℝ) := by exact_mod_cast Nat.factorial_pos _
  have hint : IntervalIntegrable (fun y => C / (2 * M)! * ‖v y‖) MeasureTheory.volume 0 b := by
    apply ContinuousOn.intervalIntegrable
    rw [Set.uIcc_of_le hb]
    exact continuousOn_const.mul hv.norm
  calc ‖∫ y in (0 : ℝ)..b,
          ((bernoulli (2 * M) - bernoulliFun (2 * M) (Int.fract y)) / (2 * M)! : ℝ) • v y‖
      ≤ ∫ y in (0 : ℝ)..b, C / (2 * M)! * ‖v y‖ := by
        apply intervalIntegral.norm_integral_le_of_norm_le hb _ hint
        refine Filter.Eventually.of_forall fun y _ => ?_
        rw [norm_smul, Real.norm_eq_abs, abs_div, abs_of_pos hfac]
        have := hC y
        have h2 : |bernoulli (2 * M) - bernoulliFun (2 * M) (Int.fract y)| / (2 * M)! ≤
            C / (2 * M)! := div_le_div_of_nonneg_right this hfac.le
        exact mul_le_mul_of_nonneg_right h2 (norm_nonneg _)
    _ = C / (2 * M)! * ∫ y in (0 : ℝ)..b, ‖v y‖ := by
        rw [intervalIntegral.integral_const_mul]

end ThreeTen
end DirichletDivisor
