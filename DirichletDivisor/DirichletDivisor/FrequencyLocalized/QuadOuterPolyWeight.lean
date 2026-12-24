module

public import DirichletDivisor.FrequencyLocalized.QuadOuterXPowStep

@[expose] public section

set_option linter.style.whitespace false

/-!
# Polynomial-weighted inner integrals and Taylor-remainder control

For a coefficient family `p : ℕ → ℂ` and degree `d`, the polynomial weight `∑_{r<d} p r x^r` in the
inner `x`-integral reduces, by linearity, to the `quadPowInt` values.  A weight `F` which is only
*approximately* such a polynomial (e.g. a Taylor polynomial of the Mordell kernel `K(u₀+αx)` on a
short `x`-interval) is controlled by the sup-norm of the difference times the length of the interval,
since `quadPhase` is unimodular on the reals.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem quadPhase_real_norm (a β x : ℝ) : ‖quadPhase a β (x : ℂ)‖ = 1 := by
  unfold quadPhase
  have : 2 * (Real.pi : ℂ) * Complex.I * ((a : ℂ) * (x : ℂ) - (β : ℂ) * (x : ℂ) ^ 2) =
      ((2 * Real.pi * (a * x - β * x ^ 2) : ℝ) : ℂ) * Complex.I := by
    push_cast; ring
  rw [this]
  exact Complex.norm_exp_ofReal_mul_I _

/-- Polynomial-weighted inner integral. -/
noncomputable def quadPolyInner (a β w : ℝ) (p : ℕ → ℂ) (d : ℕ) : ℂ :=
  ∫ x in (0 : ℝ)..w, (∑ r ∈ Finset.range d, p r * (x : ℂ) ^ r) * quadPhase a β (x : ℂ)

theorem quadPolyInner_eq (a β w : ℝ) (p : ℕ → ℂ) (d : ℕ) :
    quadPolyInner a β w p d =
      ∑ r ∈ Finset.range d, p r * ∫ x in (0 : ℝ)..w, (x : ℂ) ^ r * quadPhase a β (x : ℂ) := by
  unfold quadPolyInner
  have hc : ∀ r : ℕ, Continuous fun x : ℝ => (x : ℂ) ^ r * quadPhase a β (x : ℂ) := fun r =>
    (by fun_prop : Continuous fun x : ℝ => (x : ℂ) ^ r).mul (quadPhase_real_continuous a β)
  have : (fun x : ℝ => (∑ r ∈ Finset.range d, p r * (x : ℂ) ^ r) * quadPhase a β (x : ℂ)) =
      fun x : ℝ => ∑ r ∈ Finset.range d, p r * ((x : ℂ) ^ r * quadPhase a β (x : ℂ)) := by
    funext x
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl (fun r _ => by ring)
  rw [this]
  clear this
  induction d with
  | zero => simp
  | succ d ih =>
    simp only [Finset.sum_range_succ]
    have hs : Continuous fun x : ℝ => ∑ r ∈ Finset.range d, p r * ((x : ℂ) ^ r * quadPhase a β (x : ℂ)) :=
      continuous_finsetSum _ (fun r _ => continuous_const.mul (hc r))
    have hd : Continuous fun x : ℝ => p d * ((x : ℂ) ^ d * quadPhase a β (x : ℂ)) :=
      continuous_const.mul (hc d)
    rw [intervalIntegral.integral_add (f := fun x : ℝ =>
        ∑ r ∈ Finset.range d, p r * ((x : ℂ) ^ r * quadPhase a β (x : ℂ)))
      (g := fun x : ℝ => p d * ((x : ℂ) ^ d * quadPhase a β (x : ℂ)))
      (hs.intervalIntegrable _ _) (hd.intervalIntegrable _ _), ih,
      intervalIntegral.integral_const_mul]

/-- **Taylor-remainder control.** If `F` is within `ε` of the polynomial on `[0, w]`, the inner
integrals differ by at most `ε w`. -/
theorem quadPoly_approx_err (a β w ε : ℝ) (hw : 0 ≤ w) (p : ℕ → ℂ) (d : ℕ) (F : ℝ → ℂ)
    (hF : Continuous F)
    (hε : ∀ x ∈ Set.Icc (0 : ℝ) w, ‖F x - ∑ r ∈ Finset.range d, p r * (x : ℂ) ^ r‖ ≤ ε) :
    ‖(∫ x in (0 : ℝ)..w, F x * quadPhase a β (x : ℂ)) - quadPolyInner a β w p d‖ ≤ ε * w := by
  unfold quadPolyInner
  have hpc : Continuous fun x : ℝ => (∑ r ∈ Finset.range d, p r * (x : ℂ) ^ r) := by fun_prop
  have h1 : IntervalIntegrable (fun x : ℝ => F x * quadPhase a β (x : ℂ)) volume 0 w :=
    (hF.mul (quadPhase_real_continuous a β)).intervalIntegrable _ _
  have h2 : IntervalIntegrable (fun x : ℝ =>
      (∑ r ∈ Finset.range d, p r * (x : ℂ) ^ r) * quadPhase a β (x : ℂ)) volume 0 w :=
    (hpc.mul (quadPhase_real_continuous a β)).intervalIntegrable _ _
  rw [← intervalIntegral.integral_sub h1 h2]
  have := intervalIntegral.norm_integral_le_of_norm_le_const (a := 0) (b := w) (C := ε)
    (f := fun x : ℝ => F x * quadPhase a β (x : ℂ) -
      (∑ r ∈ Finset.range d, p r * (x : ℂ) ^ r) * quadPhase a β (x : ℂ))
    (fun x hx => by
      rw [Set.uIoc_of_le hw] at hx
      rw [← sub_mul, norm_mul, quadPhase_real_norm, mul_one]
      exact hε x ⟨hx.1.le, hx.2⟩)
  simpa [abs_of_nonneg hw, mul_comm] using this

end ThreeTen
end DirichletDivisor
