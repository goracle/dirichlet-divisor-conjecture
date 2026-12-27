module

public import DirichletDivisor.FrequencyLocalized.QuadI1FullLocal
public import DirichletDivisor.FrequencyLocalized.InvPowerMass
public import DirichletDivisor.FrequencyLocalized.InvPowerRecentre

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `I₁` chain with explicit Taylor coefficients
Each layer of the existential `I₁` chain only uses the Taylor weights through the polynomial
identity `(Σ c_u yᵘ)^r = Σ coef'_u yᵘ`; here the layers take `m'`, `coef'` and that identity as
hypotheses, and `invPowC` supplies the explicit coefficients `((Σ c_u Xᵘ)^r).coeff u`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The truncated geometric polynomial `Σ_{u<m} θ^u/α^{u+1} Xᵘ`. -/
noncomputable def invPowPoly (α' θ : ℝ) (m : ℕ) : Polynomial ℂ :=
  ∑ u ∈ Finset.range m, Polynomial.C ((θ : ℂ) ^ u / (α' : ℂ) ^ (u + 1)) * Polynomial.X ^ u

/-- Explicit coefficient count. -/
noncomputable def invPowM (α' θ : ℝ) (m r : ℕ) : ℕ := (invPowPoly α' θ m ^ r).natDegree + 1

/-- Explicit Taylor coefficients of `(1/(α'-θ·))^r`. -/
noncomputable def invPowC (α' θ : ℝ) (m r : ℕ) (u : ℕ) : ℂ := ((invPowPoly α' θ m) ^ r).coeff u

theorem invPow_hcoef (α' θ : ℝ) (m r : ℕ) (y : ℂ) :
    (∑ u ∈ Finset.range m, ((θ : ℂ) ^ u / (α' : ℂ) ^ (u + 1)) * y ^ u) ^ r =
      ∑ u ∈ Finset.range (invPowM α' θ m r), invPowC α' θ m r u * y ^ u := by
  have h1 := Polynomial.eval_eq_sum_range (p := invPowPoly α' θ m ^ r) y
  rw [Polynomial.eval_pow] at h1
  have h2 : (invPowPoly α' θ m).eval y =
      ∑ u ∈ Finset.range m, ((θ : ℂ) ^ u / (α' : ℂ) ^ (u + 1)) * y ^ u := by
    unfold invPowPoly
    rw [Polynomial.eval_finsetSum]
    simp
  rw [h2] at h1
  exact h1

theorem inv_power_centre_coef (a b α θ t0 Y : ℝ) (hθ : |θ| = 1)
    (hα : α - θ * t0 ≠ 0)
    (hy : ∀ y ∈ Set.Icc a b, |y - t0| ≤ Y) (hY0 : 0 ≤ Y) (hY : Y ≤ |α - θ * t0| / 2) (r m m' : ℕ)
    (coef' : ℕ → ℂ)
    (hcoef : ∀ y : ℂ, (∑ u ∈ Finset.range m, ((θ : ℂ) ^ u / ((α - θ * t0 : ℝ) : ℂ) ^ (u + 1)) * y ^ u) ^ r =
      ∑ u ∈ Finset.range m', coef' u * y ^ u) :
    ∀ y ∈ Set.Icc a b,
        ‖(1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r -
            ∑ u ∈ Finset.range m', coef' u * ((y - t0 : ℝ) : ℂ) ^ u‖ ≤
          r * (4 / |α - θ * t0|) ^ (r - 1) * (2 * (Y / |α - θ * t0|) ^ m / |α - θ * t0|) := by
  have hab' : ∀ u ∈ Set.Icc (a - t0) (b - t0), |u| ≤ Y := by
    intro u hu
    obtain ⟨h1, h2⟩ := hu
    have hmem : u + t0 ∈ Set.Icc a b := ⟨by linarith, by linarith⟩
    have := hy (u + t0) hmem
    simpa using this
  have hp := inv_power_poly_pointwise (a - t0) (b - t0) (α - θ * t0) θ Y hα hθ hab' hY0 hY r m m'
    coef' hcoef
  intro y hyI
  have hmem : y - t0 ∈ Set.Icc (a - t0) (b - t0) := ⟨by linarith [hyI.1], by linarith [hyI.2]⟩
  have h := hp (y - t0) hmem
  rw [inv_sub_theta_recentre α θ t0 y]
  exact h

theorem airy_pow_inv_power_eval_coef_centre (c η4 η3 η0 a b α θ t0 Y Y0 : ℝ) (hab : a ≤ b)
    (hθ : |θ| = 1) (hαc : α - θ * t0 ≠ 0) (hα1 : 1 ≤ |α - θ * t0|)
    (hy : ∀ y ∈ Set.Icc a b, |y - t0| ≤ Y) (hY0 : 0 ≤ Y) (hY : Y ≤ |α - θ * t0| / 2)
    (hyabs : ∀ y ∈ Set.Icc a b, |y| ≤ Y0) (hY00 : 0 ≤ Y0) (r m j : ℕ)
    (m' : ℕ) (coef' : ℕ → ℂ)
    (hcoef : ∀ y : ℂ, (∑ u ∈ Finset.range m, ((θ : ℂ) ^ u / ((α - θ * t0 : ℝ) : ℂ) ^ (u + 1)) * y ^ u) ^ (r) =
      ∑ u ∈ Finset.range m', coef' u * y ^ u) :
      ‖(∫ y in a..b, (y : ℂ) ^ j * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r *
            airyPhase c η4 η3 η0 y) -
          ∑ u ∈ Finset.range m', coef' u * ∑ k ∈ Finset.range (j + 1),
            ((j.choose k : ℂ) * ((t0 : ℝ) : ℂ) ^ (j - k)) *
              ∫ v in (a - t0)..(b - t0), airyPhaseTerm c (3 * c * t0 + η4)
                (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3) (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0)
                (k + u) v‖ ≤
        (Y0 ^ j * (r * (4 / |α - θ * t0|) ^ (r - 1) *
          (2 * (Y / |α - θ * t0|) ^ m / |α - θ * t0|))) * (b - a) := by
  have hbd := inv_power_centre_coef a b α θ t0 Y hθ hαc hy hY0 hY r m m' coef' hcoef
  rw [← shift_poly_integral c η4 η3 η0 t0 a b j m' coef']
  have hap : (0 : ℝ) < |α - θ * t0| := by linarith
  have hlow := recentre_denom_lower α θ t0 Y a b hθ hy hY
  have hcne : ∀ y ∈ Set.Icc a b, (α : ℂ) - (θ : ℂ) * (y : ℂ) ≠ 0 := by
    intro y hyI h
    have h2 := hlow y hyI
    have h3 : α - θ * y = 0 := by exact_mod_cast h
    rw [h3, abs_zero] at h2
    linarith
  have hgc : ContinuousOn (fun y : ℝ => (y : ℂ) ^ j *
      (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r * airyPhase c η4 η3 η0 y) (Set.Icc a b) := by
    have h1 : ContinuousOn (fun y : ℝ => (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r)
        (Set.Icc a b) :=
      ContinuousOn.pow (ContinuousOn.div continuousOn_const (by fun_prop) hcne) r
    exact (((by fun_prop : Continuous fun y : ℝ => (y : ℂ) ^ j).continuousOn).mul h1).mul
      (airyPhase_continuous c η4 η3 η0).continuousOn
  have hpc : ContinuousOn (fun y : ℝ => (y : ℂ) ^ j *
      (∑ u ∈ Finset.range m', coef' u * ((y - t0 : ℝ) : ℂ) ^ u) *
        airyPhase c η4 η3 η0 y) (Set.Icc a b) := by
    have h1 : Continuous fun y : ℝ => ∑ u ∈ Finset.range m', coef' u * ((y - t0 : ℝ) : ℂ) ^ u :=
      continuous_finsetSum _ (fun u _ => continuous_const.mul
        ((Complex.continuous_ofReal.comp (continuous_id.sub continuous_const)).pow u))
    exact (((by fun_prop : Continuous fun y : ℝ => (y : ℂ) ^ j).mul h1).continuousOn).mul
      (airyPhase_continuous c η4 η3 η0).continuousOn
  refine norm_integral_sub_le_of_pointwise hab hgc hpc (fun y hyI => ?_)
  have hA : ‖airyPhase c η4 η3 η0 y‖ = 1 := airyPhase_norm c η4 η3 η0 y
  have hdiff : (y : ℂ) ^ j * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r * airyPhase c η4 η3 η0 y -
      (y : ℂ) ^ j * (∑ u ∈ Finset.range m', coef' u * ((y - t0 : ℝ) : ℂ) ^ u) *
        airyPhase c η4 η3 η0 y =
      ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ((1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r -
          ∑ u ∈ Finset.range m', coef' u * ((y - t0 : ℝ) : ℂ) ^ u) := by ring
  rw [hdiff, norm_mul, norm_mul, hA, mul_one, norm_pow, Complex.norm_real, Real.norm_eq_abs]
  exact mul_le_mul (pow_le_pow_left₀ (abs_nonneg y) (hyabs y hyI) j) (hbd y hyI)
    (norm_nonneg _) (pow_nonneg hY00 j)

theorem airy_boundary_y_eval_coef_centre (c η4 η3 η0 lam mu a b α θ t0 Y Y0 : ℝ) (C0 : ℂ)
    (hab : a ≤ b) (hθ : |θ| = 1) (hαc : α - θ * t0 ≠ 0) (hα1 : 1 ≤ |α - θ * t0|)
    (hy : ∀ y ∈ Set.Icc a b, |y - t0| ≤ Y) (hY0 : 0 ≤ Y) (hY : Y ≤ |α - θ * t0| / 2)
    (hyabs : ∀ y ∈ Set.Icc a b, |y| ≤ Y0) (hY00 : 0 ≤ Y0) (r m j : ℕ)
    (m' : ℕ) (coef' : ℕ → ℂ)
    (hcoef : ∀ y : ℂ, (∑ u ∈ Finset.range m, ((θ : ℂ) ^ u / ((α - θ * t0 : ℝ) : ℂ) ^ (u + 1)) * y ^ u) ^ (r) =
      ∑ u ∈ Finset.range m', coef' u * y ^ u) :
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            (C0 * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r *
              Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((lam : ℂ) * (y : ℂ) + (mu : ℂ))))) -
          C0 * ∑ u ∈ Finset.range m', coef' u * ∑ k ∈ Finset.range (j + 1),
            ((j.choose k : ℂ) * ((t0 : ℝ) : ℂ) ^ (j - k)) *
              ∫ v in (a - t0)..(b - t0), airyPhaseTerm c (3 * c * t0 + η4)
                (3 * c * t0 ^ 2 + 2 * η4 * t0 + (η3 + lam))
                (c * t0 ^ 3 + η4 * t0 ^ 2 + (η3 + lam) * t0 + (η0 + mu)) (k + u) v‖ ≤
        (‖C0‖ * (Y0 ^ j * (r * (4 / |α - θ * t0|) ^ (r - 1) *
          (2 * (Y / |α - θ * t0|) ^ m / |α - θ * t0|)))) * (b - a) := by
  have h := airy_pow_inv_power_eval_coef_centre c η4 (η3 + lam)
    (η0 + mu) a b α θ t0 Y Y0 hab hθ hαc hα1 hy hY0 hY hyabs hY00 r m j m' coef' hcoef
  have hpt : ∀ y : ℝ, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
      (C0 * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((lam : ℂ) * (y : ℂ) + (mu : ℂ)))) =
      C0 * ((y : ℂ) ^ j * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r *
        airyPhase c η4 (η3 + lam) (η0 + mu) y) := by
    intro y
    rw [← airyPhase_mul_linear c η4 η3 η0 lam mu y]
    ring
  simp_rw [hpt]
  rw [intervalIntegral.integral_const_mul, ← mul_sub, norm_mul]
  calc ‖C0‖ * _ ≤ ‖C0‖ * ((Y0 ^ j * (r * (4 / |α - θ * t0|) ^ (r - 1) *
        (2 * (Y / |α - θ * t0|) ^ m / |α - θ * t0|))) * (b - a)) :=
        mul_le_mul_of_nonneg_left h (norm_nonneg _)
    _ = _ := by ring


theorem quad_bdy_y_eval_coef_centre (c η4 η3 η0 α1 θ β x0 t0 a b Y Y0 : ℝ) (hab : a ≤ b)
    (hθ : |θ| = 1) (hαc : α1 - 2 * β * x0 - θ * t0 ≠ 0)
    (hα1 : 1 ≤ |α1 - 2 * β * x0 - θ * t0|)
    (hy : ∀ y ∈ Set.Icc a b, |y - t0| ≤ Y) (hY0 : 0 ≤ Y)
    (hY : Y ≤ |α1 - 2 * β * x0 - θ * t0| / 2)
    (hyabs : ∀ y ∈ Set.Icc a b, |y| ≤ Y0) (hY00 : 0 ≤ Y0) (r m j : ℕ)
    (m' : ℕ) (coef' : ℕ → ℂ)
    (hcoef : ∀ y : ℂ, (∑ u ∈ Finset.range m, ((θ : ℂ) ^ u / ((α1 - 2 * β * x0 - θ * t0 : ℝ) : ℂ) ^ (u + 1)) * y ^ u) ^ (2 * r + 1) =
      ∑ u ∈ Finset.range m', coef' u * y ^ u) :
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β x0 r y) -
          quadI1ApproxC c η4 η3 η0 α1 θ β x0 t0 a b j r m' coef'‖ ≤
        (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
          (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
            (4 / |α1 - 2 * β * x0 - θ * t0|) ^ (2 * r + 1 - 1) *
            (2 * (Y / |α1 - 2 * β * x0 - θ * t0|) ^ m /
              |α1 - 2 * β * x0 - θ * t0|)))) * (b - a) := by
  have hαeq : α1 - 2 * β * x0 - θ * t0 = (α1 - 2 * β * x0) - θ * t0 := by ring
  have h := airy_boundary_y_eval_coef_centre c η4 η3 η0
    (-(θ * x0)) (α1 * x0 - β * x0 ^ 2) a b (α1 - 2 * β * x0) θ t0 Y Y0
    (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)) hab hθ (by rw [← hαeq]; exact hαc)
    (by rw [← hαeq]; exact hα1) hy hY0 (by rw [← hαeq]; exact hY) hyabs hY00 (2 * r + 1) m j m' coef' hcoef
  · have hpt : ∀ y : ℝ, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β x0 r y =
        ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I) *
            (1 / (((α1 - 2 * β * x0 : ℝ) : ℂ) - (θ : ℂ) * (y : ℂ))) ^ (2 * r + 1) *
            Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
              ((((-(θ * x0) : ℝ)) : ℂ) * (y : ℂ) + (((α1 * x0 - β * x0 ^ 2 : ℝ)) : ℂ)))) := by
      intro y
      unfold quadBdy
      rw [quad_boundary_term_eq]
    simp_rw [hpt]
    unfold quadI1ApproxC
    rw [hαeq]
    exact h

theorem quad_I1_full_local_coef (c η4 η3 η0 α1 θ β w t0 Y Y0 δ a b : ℝ) (j R m : ℕ)
    (hθ : |θ| = 1) (hab : a ≤ b) (hw : 0 ≤ w) (hδ : 0 < δ)
    (hloc : ∀ y ∈ Set.Icc a b, δ + 2 * |β| * w ≤ |α1 - θ * y|)
    (hαcw : α1 - 2 * β * w - θ * t0 ≠ 0) (hα1w : 1 ≤ |α1 - 2 * β * w - θ * t0|)
    (hαc0 : α1 - 2 * β * 0 - θ * t0 ≠ 0) (hα10 : 1 ≤ |α1 - 2 * β * 0 - θ * t0|)
    (hy : ∀ y ∈ Set.Icc a b, |y - t0| ≤ Y) (hY0 : 0 ≤ Y)
    (hYw : Y ≤ |α1 - 2 * β * w - θ * t0| / 2) (hY0' : Y ≤ |α1 - 2 * β * 0 - θ * t0| / 2)
    (hyabs : ∀ y ∈ Set.Icc a b, |y| ≤ Y0) (hY00 : 0 ≤ Y0)
    (hi1 : IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) MeasureTheory.volume a b)
    (hi2 : IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r w *
              quadPhase (α1 - θ * y) β (w : ℂ) -
            quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r 0 *
              quadPhase (α1 - θ * y) β ((0 : ℝ) : ℂ)))
      MeasureTheory.volume a b)
    (hiw : ∀ r ∈ Finset.range R, IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y)
      MeasureTheory.volume a b)
    (hi0 : ∀ r ∈ Finset.range R, IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y)
      MeasureTheory.volume a b)
    (mw m0 : ℕ → ℕ) (cw c0 : ℕ → ℕ → ℂ)
    (hcw : ∀ (r : ℕ) (y : ℂ), (∑ u ∈ Finset.range m, ((θ : ℂ) ^ u /
        ((α1 - 2 * β * w - θ * t0 : ℝ) : ℂ) ^ (u + 1)) * y ^ u) ^ (2 * r + 1) =
      ∑ u ∈ Finset.range (mw r), cw r u * y ^ u)
    (hc0 : ∀ (r : ℕ) (y : ℂ), (∑ u ∈ Finset.range m, ((θ : ℂ) ^ u /
        ((α1 - 2 * β * 0 - θ * t0 : ℝ) : ℂ) ^ (u + 1)) * y ^ u) ^ (2 * r + 1) =
      ∑ u ∈ Finset.range (m0 r), c0 r u * y ^ u) :
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
          ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
            (quadI1ApproxC c η4 η3 η0 α1 θ β w t0 a b j r (mw r) (cw r) -
              quadI1ApproxC c η4 η3 η0 α1 θ β 0 t0 a b j r (m0 r) (c0 r))‖ ≤
        Y0 ^ j * (‖quadIbpC β R‖ / δ ^ (2 * R) * w) * (b - a) +
          ∑ r ∈ Finset.range R,
            ((‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
                (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
                  (4 / |α1 - 2 * β * w - θ * t0|) ^ (2 * r + 1 - 1) *
                  (2 * (Y / |α1 - 2 * β * w - θ * t0|) ^ m /
                    |α1 - 2 * β * w - θ * t0|)))) +
              (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
                (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
                  (4 / |α1 - 2 * β * 0 - θ * t0|) ^ (2 * r + 1 - 1) *
                  (2 * (Y / |α1 - 2 * β * 0 - θ * t0|) ^ m /
                    |α1 - 2 * β * 0 - θ * t0|))))) * (b - a) := by
  have hW : ∀ r : ℕ,
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y) -
          quadI1ApproxC c η4 η3 η0 α1 θ β w t0 a b j r (mw r) (cw r)‖ ≤
        (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
          (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
            (4 / |α1 - 2 * β * w - θ * t0|) ^ (2 * r + 1 - 1) *
            (2 * (Y / |α1 - 2 * β * w - θ * t0|) ^ m /
              |α1 - 2 * β * w - θ * t0|)))) * (b - a) :=
    fun r => quad_bdy_y_eval_coef_centre c η4 η3 η0 α1 θ β w t0 a b Y Y0 hab hθ hαcw hα1w
      hy hY0 hYw hyabs hY00 r m j (mw r) (cw r) (hcw r)
  have hZ : ∀ r : ℕ,
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) -
          quadI1ApproxC c η4 η3 η0 α1 θ β 0 t0 a b j r (m0 r) (c0 r)‖ ≤
        (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
          (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
            (4 / |α1 - 2 * β * 0 - θ * t0|) ^ (2 * r + 1 - 1) *
            (2 * (Y / |α1 - 2 * β * 0 - θ * t0|) ^ m /
              |α1 - 2 * β * 0 - θ * t0|)))) * (b - a) :=
    fun r => quad_bdy_y_eval_coef_centre c η4 η3 η0 α1 θ β 0 t0 a b Y Y0 hab hθ hαc0 hα10
      hy hY0 hY0' hyabs hY00 r m j (m0 r) (c0 r) (hc0 r)
  have hwt : ∀ y ∈ Set.Icc a b, ‖(y : ℂ) ^ j * airyPhase c η4 η3 η0 y‖ ≤ Y0 ^ j := by
    intro y hyI
    rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs, airyPhase_norm, mul_one]
    exact pow_le_pow_left₀ (abs_nonneg y) (hyabs y hyI) j
  have h1 := quad_I1_expansion_local α1 θ β w δ (Y0 ^ j) a b
    (fun y => (y : ℂ) ^ j * airyPhase c η4 η3 η0 y) hab hw hδ hloc R hwt hi1 hi2
  rw [quad_S_integral_split α1 θ β w a b _ R hiw hi0] at h1
  set Sx : ℂ := ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
      ((∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y) -
        ∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) with hSx
  have h2 : ‖Sx - ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
      (quadI1ApproxC c η4 η3 η0 α1 θ β w t0 a b j r (mw r) (cw r) -
        quadI1ApproxC c η4 η3 η0 α1 θ β 0 t0 a b j r (m0 r) (c0 r))‖ ≤
      ∑ r ∈ Finset.range R,
        ((‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
            (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
              (4 / |α1 - 2 * β * w - θ * t0|) ^ (2 * r + 1 - 1) *
              (2 * (Y / |α1 - 2 * β * w - θ * t0|) ^ m /
                |α1 - 2 * β * w - θ * t0|)))) +
          (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
            (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
              (4 / |α1 - 2 * β * 0 - θ * t0|) ^ (2 * r + 1 - 1) *
              (2 * (Y / |α1 - 2 * β * 0 - θ * t0|) ^ m /
                |α1 - 2 * β * 0 - θ * t0|))))) * (b - a) := by
    rw [hSx, ← Finset.sum_sub_distrib]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum ?_)
    intro r _
    have e : (-1 : ℂ) ^ r * ((∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          quadBdy α1 θ β w r y) -
        ∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) -
        (-1 : ℂ) ^ r * (quadI1ApproxC c η4 η3 η0 α1 θ β w t0 a b j r (mw r) (cw r) -
          quadI1ApproxC c η4 η3 η0 α1 θ β 0 t0 a b j r (m0 r) (c0 r)) =
        (-1 : ℂ) ^ r *
          (((∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y) -
              quadI1ApproxC c η4 η3 η0 α1 θ β w t0 a b j r (mw r) (cw r)) -
            ((∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) -
              quadI1ApproxC c η4 η3 η0 α1 θ β 0 t0 a b j r (m0 r) (c0 r))) := by ring
    rw [e, norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul]
    calc _ ≤ _ := norm_sub_le _ _
      _ ≤ _ := add_le_add (hW r) (hZ r)
      _ = _ := by ring
  have h3 : ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
          ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
            (quadI1ApproxC c η4 η3 η0 α1 θ β w t0 a b j r (mw r) (cw r) -
              quadI1ApproxC c η4 η3 η0 α1 θ β 0 t0 a b j r (m0 r) (c0 r))‖ ≤
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) - Sx‖ +
        ‖Sx - ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadI1ApproxC c η4 η3 η0 α1 θ β w t0 a b j r (mw r) (cw r) -
            quadI1ApproxC c η4 η3 η0 α1 θ β 0 t0 a b j r (m0 r) (c0 r))‖ := by
    refine le_trans (le_of_eq ?_) (norm_add_le _ _)
    congr 1
    ring
  linarith


end ThreeTen
end DirichletDivisor
