module

public import DirichletDivisor.FrequencyLocalized.QuadAiryDoubleRoot

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

/-- The pure phase factor `e(c y³ + η4 y² + η3 y + η0)`. -/
noncomputable def airyPhase (c η4 η3 η0 : ℝ) (y : ℝ) : ℂ :=
  Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
    ((c : ℂ) * (y : ℂ) ^ 3 + (η4 : ℂ) * (y : ℂ) ^ 2 + (η3 : ℂ) * (y : ℂ) + (η0 : ℂ)))

theorem airyPhase_norm (c η4 η3 η0 y : ℝ) : ‖airyPhase c η4 η3 η0 y‖ = 1 := by
  unfold airyPhase
  have h : 2 * (Real.pi : ℂ) * Complex.I *
      ((c : ℂ) * (y : ℂ) ^ 3 + (η4 : ℂ) * (y : ℂ) ^ 2 + (η3 : ℂ) * (y : ℂ) + (η0 : ℂ)) =
      ((2 * Real.pi * (c * y ^ 3 + η4 * y ^ 2 + η3 * y + η0) : ℝ) : ℂ) * Complex.I := by
    push_cast; ring
  rw [h, Complex.norm_exp_ofReal_mul_I]

theorem airyPhaseTerm_eq_pow_mul_phase (c η4 η3 η0 : ℝ) (j : ℕ) (y : ℝ) :
    airyPhaseTerm c η4 η3 η0 j y = (y : ℂ) ^ j * airyPhase c η4 η3 η0 y := rfl

theorem airyPhase_continuous (c η4 η3 η0 : ℝ) : Continuous (airyPhase c η4 η3 η0) := by
  unfold airyPhase; fun_prop

/-- **Polynomial weight.** Integrating a polynomial weight `Σ_{u<m} coef_u y^u` against the phase is the
corresponding combination of (5.27) integrals. This is the Taylor-reduction step of the `I1` branch. -/
theorem airy_poly_weight_integral (c η4 η3 η0 a b : ℝ) (m : ℕ) (coef : ℕ → ℂ) :
    (∫ y in a..b, (∑ u ∈ Finset.range m, coef u * (y : ℂ) ^ u) * airyPhase c η4 η3 η0 y) =
      ∑ u ∈ Finset.range m, coef u * ∫ y in a..b, airyPhaseTerm c η4 η3 η0 u y := by
  have hc : ∀ u, Continuous (airyPhaseTerm c η4 η3 η0 u) := airyPhaseTerm_continuous c η4 η3 η0
  have h1 : ∀ y : ℝ, (∑ u ∈ Finset.range m, coef u * (y : ℂ) ^ u) * airyPhase c η4 η3 η0 y =
      ∑ u ∈ Finset.range m, coef u * airyPhaseTerm c η4 η3 η0 u y := by
    intro y
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl (fun u _ => ?_)
    rw [airyPhaseTerm_eq_pow_mul_phase]; ring
  simp_rw [h1]
  rw [intervalIntegral.integral_finsetSum]
  · refine Finset.sum_congr rfl (fun u _ => ?_)
    rw [intervalIntegral.integral_const_mul]
  · intro u _
    exact ((hc u).const_mul (coef u)).intervalIntegrable _ _

/-- **Remainder.** A weight bounded by `B` on `[a,b]` contributes at most `B (b-a)` against the phase. -/
theorem airy_weight_remainder_bound (c η4 η3 η0 a b B : ℝ) (hab : a ≤ b) (R : ℝ → ℂ)
    (hR : ∀ y ∈ Set.Icc a b, ‖R y‖ ≤ B) :
    ‖∫ y in a..b, R y * airyPhase c η4 η3 η0 y‖ ≤ B * (b - a) := by
  have h := intervalIntegral.norm_integral_le_of_norm_le_const (a := a) (b := b)
    (f := fun y => R y * airyPhase c η4 η3 η0 y) (C := B) (by
      intro y hy
      rw [Set.uIoc_of_le hab] at hy
      rw [norm_mul, airyPhase_norm, mul_one]
      exact hR y ⟨hy.1.le, hy.2⟩)
  rwa [abs_of_nonneg (sub_nonneg.2 hab)] at h

/-- **Exact geometric Taylor expansion** of `1/(a - z)` about `z = 0` with explicit remainder:
`1/(a-z) = Σ_{u<m} z^u / a^(u+1) + z^m / (a^m (a-z))`. -/
theorem inv_sub_geom_remainder {K : Type*} [Field K] (a z : K) (ha : a ≠ 0) (haz : a - z ≠ 0)
    (m : ℕ) :
    1 / (a - z) = (∑ u ∈ Finset.range m, z ^ u / a ^ (u + 1)) + z ^ m / (a ^ m * (a - z)) := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [Finset.sum_range_succ]
    have e : z ^ m / (a ^ m * (a - z)) =
        z ^ m / a ^ (m + 1) + z ^ (m + 1) / (a ^ (m + 1) * (a - z)) := by
      field_simp
      ring
    calc 1 / (a - z) = (∑ u ∈ Finset.range m, z ^ u / a ^ (u + 1)) + z ^ m / (a ^ m * (a - z)) := ih
      _ = _ := by rw [e]; ring

/-- Taylor weight for `(α - θ y)^{-1}`, `θ = ±1` handled by `z = θ y`: the polynomial part has
coefficients `θ^u / α^(u+1)` and the remainder is `(θ y)^m / (α^m (α - θ y))`. -/
theorem inv_sub_theta_poly_remainder (α θ y : ℝ) (hα : α ≠ 0) (hay : α - θ * y ≠ 0) (m : ℕ) :
    (1 : ℂ) / ((α : ℂ) - (θ : ℂ) * (y : ℂ)) =
      (∑ u ∈ Finset.range m, ((θ : ℂ) ^ u / (α : ℂ) ^ (u + 1)) * (y : ℂ) ^ u) +
        ((θ : ℂ) * (y : ℂ)) ^ m / ((α : ℂ) ^ m * ((α : ℂ) - (θ : ℂ) * (y : ℂ))) := by
  have ha : (α : ℂ) ≠ 0 := by exact_mod_cast hα
  have haz : (α : ℂ) - (θ : ℂ) * (y : ℂ) ≠ 0 := by exact_mod_cast hay
  rw [inv_sub_geom_remainder (α : ℂ) ((θ : ℂ) * (y : ℂ)) ha haz m]
  congr 1
  refine Finset.sum_congr rfl (fun u _ => ?_)
  rw [mul_pow]
  ring

/-- **Remainder norm.** For `|θ| = 1` and `|y| ≤ |α|/2`, the geometric remainder is at most
`2 (|y|/|α|)^m / |α|`. -/
theorem inv_sub_theta_remainder_norm (α θ y : ℝ) (hα : α ≠ 0) (hθ : |θ| = 1)
    (hy : |y| ≤ |α| / 2) (m : ℕ) :
    ‖((θ : ℂ) * (y : ℂ)) ^ m / ((α : ℂ) ^ m * ((α : ℂ) - (θ : ℂ) * (y : ℂ)))‖ ≤
      2 * (|y| / |α|) ^ m / |α| := by
  have hap : 0 < |α| := abs_pos.2 hα
  have hty : |θ * y| = |y| := by rw [abs_mul, hθ, one_mul]
  have hlow : |α| / 2 ≤ |α - θ * y| := by
    have h1 : |α| - |θ * y| ≤ |α - θ * y| := abs_sub_abs_le_abs_sub α (θ * y)
    rw [hty] at h1
    linarith
  have hnum : ‖((θ : ℂ) * (y : ℂ)) ^ m‖ = |y| ^ m := by
    rw [norm_pow, ← Complex.ofReal_mul, Complex.norm_real, Real.norm_eq_abs, hty]
  have hden1 : ‖(α : ℂ) ^ m‖ = |α| ^ m := by
    rw [norm_pow, Complex.norm_real, Real.norm_eq_abs]
  have hden2 : ‖(α : ℂ) - (θ : ℂ) * (y : ℂ)‖ = |α - θ * y| := by
    rw [← Complex.ofReal_mul, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
  rw [norm_div, norm_mul, hnum, hden1, hden2]
  have hpow : 0 < |α| ^ m := pow_pos hap m
  have hkey : |y| ^ m / (|α| ^ m * |α - θ * y|) ≤ |y| ^ m / (|α| ^ m * (|α| / 2)) :=
    div_le_div_of_nonneg_left (pow_nonneg (abs_nonneg y) m) (by positivity)
      (mul_le_mul_of_nonneg_left hlow hpow.le)
  refine hkey.trans (le_of_eq ?_)
  rw [div_pow]
  field_simp

/-- **Generic Taylor-weight evaluation.** If a continuous weight `g` is within `B` of the polynomial
`Σ_{u<m} coef_u y^u` on `[a,b]`, then `∫ g·e(φ)` equals `Σ coef_u ∫ airyPhaseTerm u` up to `B (b-a)`.
Any Taylor expansion of the weight (any power `(α-θy)^{-r}`, via Mathlib's Taylor remainder) feeds this. -/
theorem airy_taylor_weight_eval (c η4 η3 η0 a b B : ℝ) (hab : a ≤ b) (m : ℕ) (coef : ℕ → ℂ)
    (g : ℝ → ℂ) (hg : ContinuousOn g (Set.Icc a b))
    (hB : ∀ y ∈ Set.Icc a b, ‖g y - ∑ u ∈ Finset.range m, coef u * (y : ℂ) ^ u‖ ≤ B) :
    ‖(∫ y in a..b, g y * airyPhase c η4 η3 η0 y) -
        ∑ u ∈ Finset.range m, coef u * ∫ y in a..b, airyPhaseTerm c η4 η3 η0 u y‖ ≤
      B * (b - a) := by
  set P : ℝ → ℂ := fun y => ∑ u ∈ Finset.range m, coef u * (y : ℂ) ^ u with hP
  have hPc : Continuous P := by
    rw [hP]; fun_prop
  have hphase := airyPhase_continuous c η4 η3 η0
  have hgi : IntervalIntegrable (fun y => g y * airyPhase c η4 η3 η0 y) MeasureTheory.volume a b := by
    refine ContinuousOn.intervalIntegrable ?_
    rw [Set.uIcc_of_le hab]
    exact hg.mul hphase.continuousOn
  have hPi : IntervalIntegrable (fun y => P y * airyPhase c η4 η3 η0 y) MeasureTheory.volume a b :=
    (hPc.mul hphase).intervalIntegrable _ _
  have hsplit : (∫ y in a..b, g y * airyPhase c η4 η3 η0 y) =
      (∫ y in a..b, P y * airyPhase c η4 η3 η0 y) +
        ∫ y in a..b, (g y - P y) * airyPhase c η4 η3 η0 y := by
    have hdiff : (∫ y in a..b, (g y - P y) * airyPhase c η4 η3 η0 y) =
        (∫ y in a..b, g y * airyPhase c η4 η3 η0 y) -
          ∫ y in a..b, P y * airyPhase c η4 η3 η0 y := by
      rw [← intervalIntegral.integral_sub hgi hPi]
      refine intervalIntegral.integral_congr (fun y _ => ?_)
      simp only [sub_mul]
    rw [hdiff]
    ring
  have hpoly := airy_poly_weight_integral c η4 η3 η0 a b m coef
  rw [hsplit]
  have hrem := airy_weight_remainder_bound c η4 η3 η0 a b B hab (fun y => g y - P y) hB
  have : (∫ y in a..b, P y * airyPhase c η4 η3 η0 y) =
      ∑ u ∈ Finset.range m, coef u * ∫ y in a..b, airyPhaseTerm c η4 η3 η0 u y := hpoly
  rw [this]
  simpa using hrem

/-- Power difference estimate: `‖x^r − y^r‖ ≤ r M^(r-1) ‖x − y‖` when `‖x‖, ‖y‖ ≤ M`. -/
theorem norm_pow_sub_pow_le' (x y : ℂ) (M : ℝ) (hx : ‖x‖ ≤ M) (hy : ‖y‖ ≤ M) (r : ℕ) :
    ‖x ^ r - y ^ r‖ ≤ r * M ^ (r - 1) * ‖x - y‖ := by
  have hM : 0 ≤ M := (norm_nonneg x).trans hx
  have h := geom_sum₂_mul x y r
  rw [← h, norm_mul]
  have hs : ‖∑ i ∈ Finset.range r, x ^ i * y ^ (r - 1 - i)‖ ≤ r * M ^ (r - 1) := by
    calc ‖∑ i ∈ Finset.range r, x ^ i * y ^ (r - 1 - i)‖
        ≤ ∑ i ∈ Finset.range r, ‖x ^ i * y ^ (r - 1 - i)‖ := norm_sum_le _ _
      _ ≤ ∑ i ∈ Finset.range r, M ^ (r - 1) := by
          refine Finset.sum_le_sum (fun i hi => ?_)
          have hir : i ≤ r - 1 := by have := Finset.mem_range.1 hi; omega
          rw [norm_mul, norm_pow, norm_pow]
          calc ‖x‖ ^ i * ‖y‖ ^ (r - 1 - i) ≤ M ^ i * M ^ (r - 1 - i) :=
                mul_le_mul (pow_le_pow_left₀ (norm_nonneg x) hx i)
                  (pow_le_pow_left₀ (norm_nonneg y) hy _) (by positivity) (by positivity)
            _ = M ^ (r - 1) := by rw [← pow_add]; congr 1; omega
      _ = r * M ^ (r - 1) := by simp
  exact mul_le_mul_of_nonneg_right hs (norm_nonneg _)

/-- A power of a polynomial weight is again a polynomial weight. -/
theorem poly_weight_pow (m : ℕ) (coef : ℕ → ℂ) (r : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ), ∀ y : ℂ,
      (∑ u ∈ Finset.range m, coef u * y ^ u) ^ r = ∑ u ∈ Finset.range m', coef' u * y ^ u := by
  set p : Polynomial ℂ := ∑ u ∈ Finset.range m, Polynomial.C (coef u) * Polynomial.X ^ u with hp
  refine ⟨(p ^ r).natDegree + 1, fun u => (p ^ r).coeff u, fun y => ?_⟩
  have h1 := Polynomial.eval_eq_sum_range (p := p ^ r) y
  rw [Polynomial.eval_pow] at h1
  have h2 : p.eval y = ∑ u ∈ Finset.range m, coef u * y ^ u := by
    rw [hp, Polynomial.eval_finsetSum]
    simp
  rw [h2] at h1
  exact h1

/-- Pointwise polynomial (Taylor) approximation of `(1/(α-θy))^r` on `|y| ≤ Y ≤ |α|/2`. -/
theorem inv_power_poly_approx (a b α θ Y : ℝ) (hα : α ≠ 0) (hθ : |θ| = 1)
    (hy : ∀ y ∈ Set.Icc a b, |y| ≤ Y) (hY0 : 0 ≤ Y) (hY : Y ≤ |α| / 2) (r m : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ), ∀ y ∈ Set.Icc a b,
      ‖(1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r - ∑ u ∈ Finset.range m', coef' u * (y : ℂ) ^ u‖ ≤
        r * (4 / |α|) ^ (r - 1) * (2 * (Y / |α|) ^ m / |α|) := by
  have hap : 0 < |α| := abs_pos.2 hα
  obtain ⟨m', coef', hcoef⟩ := poly_weight_pow m (fun u => (θ : ℂ) ^ u / (α : ℂ) ^ (u + 1)) r
  refine ⟨m', coef', ?_⟩
  have hlow : ∀ y ∈ Set.Icc a b, |α| / 2 ≤ |α - θ * y| := by
    intro y hyI
    have hty : |θ * y| = |y| := by rw [abs_mul, hθ, one_mul]
    have h1 : |α| - |θ * y| ≤ |α - θ * y| := abs_sub_abs_le_abs_sub α (θ * y)
    have := hy y hyI
    rw [hty] at h1
    linarith
  have hne : ∀ y ∈ Set.Icc a b, α - θ * y ≠ 0 := by
    intro y hyI h
    have := hlow y hyI
    rw [h, abs_zero] at this
    linarith
  intro y hyI
  have hyY := hy y hyI
  have hyα : |y| ≤ |α| / 2 := hyY.trans hY
  have hexp := inv_sub_theta_poly_remainder α θ y hα (hne y hyI) m
  have hrem := inv_sub_theta_remainder_norm α θ y hα hθ hyα m
  have hpw : (∑ u ∈ Finset.range m, ((θ : ℂ) ^ u / (α : ℂ) ^ (u + 1)) * (y : ℂ) ^ u) ^ r =
      ∑ u ∈ Finset.range m', coef' u * (y : ℂ) ^ u := hcoef (y : ℂ)
  set P1 : ℂ := ∑ u ∈ Finset.range m, ((θ : ℂ) ^ u / (α : ℂ) ^ (u + 1)) * (y : ℂ) ^ u with hP1
  set R1 : ℂ := ((θ : ℂ) * (y : ℂ)) ^ m / ((α : ℂ) ^ m * ((α : ℂ) - (θ : ℂ) * (y : ℂ))) with hR1
  set g1 : ℂ := 1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ)) with hg1def
  have hratio : Y / |α| ≤ 1 / 2 := by
    rw [div_le_iff₀ hap]; linarith
  have hpowle : (Y / |α|) ^ m ≤ 1 :=
    pow_le_one₀ (by positivity) (by linarith)
  have hrem' : ‖R1‖ ≤ 2 * (Y / |α|) ^ m / |α| := by
    refine hrem.trans ?_
    have h1 : (|y| / |α|) ^ m ≤ (Y / |α|) ^ m :=
      pow_le_pow_left₀ (by positivity) (div_le_div_of_nonneg_right hyY hap.le) m
    have h2 : 2 * (|y| / |α|) ^ m ≤ 2 * (Y / |α|) ^ m := by linarith
    exact div_le_div_of_nonneg_right h2 hap.le
  have hR1le : ‖R1‖ ≤ 2 / |α| := by
    refine hrem'.trans ?_
    exact div_le_div_of_nonneg_right (by linarith) hap.le
  have hg1le : ‖g1‖ ≤ 2 / |α| := by
    have hden : |α| / 2 ≤ ‖(α : ℂ) - (θ : ℂ) * (y : ℂ)‖ := by
      rw [← Complex.ofReal_mul, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
      exact hlow y hyI
    rw [hg1def, norm_div, norm_one, div_le_div_iff₀ (by linarith) hap]
    nlinarith
  have hP1eq : g1 = P1 + R1 := hexp
  have hP1le : ‖P1‖ ≤ 4 / |α| := by
    have : P1 = g1 - R1 := by rw [hP1eq]; ring
    calc ‖P1‖ = ‖g1 - R1‖ := by rw [this]
      _ ≤ ‖g1‖ + ‖R1‖ := norm_sub_le _ _
      _ ≤ 2 / |α| + 2 / |α| := add_le_add hg1le hR1le
      _ = 4 / |α| := by ring
  have hg1le' : ‖g1‖ ≤ 4 / |α| :=
    hg1le.trans (div_le_div_of_nonneg_right (by norm_num) hap.le)
  have hdiff : ‖g1 ^ r - P1 ^ r‖ ≤ r * (4 / |α|) ^ (r - 1) * ‖g1 - P1‖ :=
    norm_pow_sub_pow_le' g1 P1 (4 / |α|) hg1le' hP1le r
  have hg1P1 : g1 - P1 = R1 := by rw [hP1eq]; ring
  rw [hg1P1] at hdiff
  show ‖g1 ^ r - ∑ u ∈ Finset.range m', coef' u * (y : ℂ) ^ u‖ ≤ _
  rw [← hpw]
  refine hdiff.trans ?_
  exact mul_le_mul_of_nonneg_left hrem' (by positivity)

/-- **I1 Taylor reduction** of the `(α-θy)^{-r}` weight to (5.27) integrals. -/
theorem airy_inv_power_eval (c η4 η3 η0 a b α θ Y : ℝ) (hab : a ≤ b) (hα : α ≠ 0) (hθ : |θ| = 1)
    (hy : ∀ y ∈ Set.Icc a b, |y| ≤ Y) (hY0 : 0 ≤ Y) (hY : Y ≤ |α| / 2) (r m : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ),
      ‖(∫ y in a..b, (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r * airyPhase c η4 η3 η0 y) -
          ∑ u ∈ Finset.range m', coef' u * ∫ y in a..b, airyPhaseTerm c η4 η3 η0 u y‖ ≤
        (r * (4 / |α|) ^ (r - 1) * (2 * (Y / |α|) ^ m / |α|)) * (b - a) := by
  obtain ⟨m', coef', hbd⟩ := inv_power_poly_approx a b α θ Y hα hθ hy hY0 hY r m
  refine ⟨m', coef', ?_⟩
  have hlow : ∀ y ∈ Set.Icc a b, |α| / 2 ≤ |α - θ * y| := by
    intro y hyI
    have hty : |θ * y| = |y| := by rw [abs_mul, hθ, one_mul]
    have h1 : |α| - |θ * y| ≤ |α - θ * y| := abs_sub_abs_le_abs_sub α (θ * y)
    have := hy y hyI
    rw [hty] at h1
    linarith
  have hcne : ∀ y ∈ Set.Icc a b, (α : ℂ) - (θ : ℂ) * (y : ℂ) ≠ 0 := by
    intro y hyI h
    have h2 := hlow y hyI
    have h3 : α - θ * y = 0 := by exact_mod_cast h
    rw [h3, abs_zero] at h2
    have hap : 0 < |α| := abs_pos.2 hα
    linarith
  exact airy_taylor_weight_eval c η4 η3 η0 a b _ hab m' coef'
    (fun y => (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r)
    (ContinuousOn.pow (ContinuousOn.div continuousOn_const (by fun_prop) hcne) r) hbd

/-- **I1 Taylor reduction with the `y^j` weight**: `∫ y^j (α-θy)^{-r} e(φ)` is a finite
combination of the (5.27) integrals `∫ airyPhaseTerm (u+j)`. -/
theorem airy_pow_inv_power_eval (c η4 η3 η0 a b α θ Y : ℝ) (hab : a ≤ b) (hα : α ≠ 0)
    (hθ : |θ| = 1) (hy : ∀ y ∈ Set.Icc a b, |y| ≤ Y) (hY0 : 0 ≤ Y) (hY : Y ≤ |α| / 2)
    (r m j : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ),
      ‖(∫ y in a..b, (y : ℂ) ^ j * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r *
            airyPhase c η4 η3 η0 y) -
          ∑ u ∈ Finset.range m', coef' u * ∫ y in a..b, airyPhaseTerm c η4 η3 η0 (u + j) y‖ ≤
        (Y ^ j * (r * (4 / |α|) ^ (r - 1) * (2 * (Y / |α|) ^ m / |α|))) * (b - a) := by
  obtain ⟨m', coef', hbd⟩ := inv_power_poly_approx a b α θ Y hα hθ hy hY0 hY r m
  refine ⟨m', coef', ?_⟩
  have hlow : ∀ y ∈ Set.Icc a b, |α| / 2 ≤ |α - θ * y| := by
    intro y hyI
    have hty : |θ * y| = |y| := by rw [abs_mul, hθ, one_mul]
    have h1 : |α| - |θ * y| ≤ |α - θ * y| := abs_sub_abs_le_abs_sub α (θ * y)
    have := hy y hyI
    rw [hty] at h1
    linarith
  have hcne : ∀ y ∈ Set.Icc a b, (α : ℂ) - (θ : ℂ) * (y : ℂ) ≠ 0 := by
    intro y hyI h
    have h2 := hlow y hyI
    have h3 : α - θ * y = 0 := by exact_mod_cast h
    rw [h3, abs_zero] at h2
    have hap : 0 < |α| := abs_pos.2 hα
    linarith
  let coef'' : ℕ → ℂ := fun u => if j ≤ u then coef' (u - j) else 0
  have hshiftgen : ∀ F : ℕ → ℂ, ∑ u ∈ Finset.range (j + m'), coef'' u * F u =
      ∑ x ∈ Finset.range m', coef' x * F (x + j) := by
    intro F
    rw [Finset.sum_range_add]
    have h0 : ∑ x ∈ Finset.range j, coef'' x * F x = 0 := by
      apply Finset.sum_eq_zero
      intro x hx
      have : ¬ j ≤ x := by have := Finset.mem_range.mp hx; omega
      simp [coef'', this]
    rw [h0, zero_add]
    apply Finset.sum_congr rfl
    intro x _
    have : j ≤ j + x := by omega
    simp [coef'', this, add_comm]
  have hshift : ∀ y : ℂ, ∑ u ∈ Finset.range (j + m'), coef'' u * y ^ u =
      y ^ j * ∑ u ∈ Finset.range m', coef' u * y ^ u := by
    intro y
    rw [hshiftgen (fun u => y ^ u), Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro x _
    ring
  have hmain := airy_taylor_weight_eval c η4 η3 η0 a b
    (Y ^ j * (r * (4 / |α|) ^ (r - 1) * (2 * (Y / |α|) ^ m / |α|))) hab (j + m') coef''
    (fun y => (y : ℂ) ^ j * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r)
    (by
      have h1 : ContinuousOn (fun y : ℝ => (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r)
          (Set.Icc a b) :=
        ContinuousOn.pow (ContinuousOn.div continuousOn_const (by fun_prop) hcne) r
      exact (by fun_prop : Continuous fun y : ℝ => (y : ℂ) ^ j).continuousOn.mul h1)
    (by
      intro y hyI
      show ‖(y : ℂ) ^ j * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r -
        ∑ u ∈ Finset.range (j + m'), coef'' u * (y : ℂ) ^ u‖ ≤ _
      rw [hshift, ← mul_sub, norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs]
      exact mul_le_mul (pow_le_pow_left₀ (abs_nonneg y) (hy y hyI) j) (hbd y hyI)
        (norm_nonneg _) (pow_nonneg hY0 j))
  rw [hshiftgen (fun u => ∫ y in a..b, airyPhaseTerm c η4 η3 η0 u y)] at hmain
  exact hmain


/-- Absorbing a further linear phase `e(λ y + μ)` into the Airy phase. -/
theorem airyPhase_mul_linear (c η4 η3 η0 lam mu y : ℝ) :
    airyPhase c η4 η3 η0 y *
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((lam : ℂ) * (y : ℂ) + (mu : ℂ))) =
      airyPhase c η4 (η3 + lam) (η0 + mu) y := by
  unfold airyPhase
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

/-- Integrating a uniform pointwise approximation: if `‖f y - g y‖ ≤ E` on `[a,b]` and both are
continuous there, then `‖∫ f - ∫ g‖ ≤ E (b - a)`. -/
theorem norm_integral_sub_le_of_pointwise {f g : ℝ → ℂ} {a b E : ℝ} (hab : a ≤ b)
    (hf : ContinuousOn f (Set.Icc a b)) (hg : ContinuousOn g (Set.Icc a b))
    (h : ∀ y ∈ Set.Icc a b, ‖f y - g y‖ ≤ E) :
    ‖(∫ y in a..b, f y) - ∫ y in a..b, g y‖ ≤ E * (b - a) := by
  have hfi : IntervalIntegrable f MeasureTheory.volume a b := hf.intervalIntegrable_of_Icc hab
  have hgi : IntervalIntegrable g MeasureTheory.volume a b := hg.intervalIntegrable_of_Icc hab
  rw [← intervalIntegral.integral_sub hfi hgi]
  have := intervalIntegral.norm_integral_le_of_norm_le_const (a := a) (b := b)
    (f := fun y => f y - g y) (C := E) (by
      intro y hy
      rw [Set.uIoc_of_le hab] at hy
      exact h y ⟨hy.1.le, hy.2⟩)
  rwa [abs_of_nonneg (sub_nonneg.mpr hab)] at this

/-- **One boundary term of the I1 expansion, integrated in `y`.**  The integrand
`y^j e(φ(y)) · C0 · (1/(α-θy))^r · e(λ y + μ)` integrates to `C0 · Σ coef' u ∫ airyPhaseTerm (u+j)`
for the shifted phase `(η3+λ, η0+μ)`, up to `‖C0‖ · Y^j · (Taylor error) · (b-a)`. -/
theorem airy_boundary_y_eval (c η4 η3 η0 lam mu a b α θ Y : ℝ) (C0 : ℂ) (hab : a ≤ b)
    (hα : α ≠ 0) (hθ : |θ| = 1) (hy : ∀ y ∈ Set.Icc a b, |y| ≤ Y) (hY0 : 0 ≤ Y)
    (hY : Y ≤ |α| / 2) (r m j : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ),
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            (C0 * (1 / ((α : ℂ) - (θ : ℂ) * (y : ℂ))) ^ r *
              Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((lam : ℂ) * (y : ℂ) + (mu : ℂ))))) -
          C0 * ∑ u ∈ Finset.range m',
            coef' u * ∫ y in a..b, airyPhaseTerm c η4 (η3 + lam) (η0 + mu) (u + j) y‖ ≤
        (‖C0‖ * (Y ^ j * (r * (4 / |α|) ^ (r - 1) * (2 * (Y / |α|) ^ m / |α|)))) * (b - a) := by
  obtain ⟨m', coef', h⟩ := airy_pow_inv_power_eval c η4 (η3 + lam) (η0 + mu) a b α θ Y hab hα hθ
    hy hY0 hY r m j
  refine ⟨m', coef', ?_⟩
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
  calc ‖C0‖ * _ ≤ ‖C0‖ * ((Y ^ j * (r * (4 / |α|) ^ (r - 1) * (2 * (Y / |α|) ^ m / |α|))) *
        (b - a)) := mul_le_mul_of_nonneg_left h (norm_nonneg _)
    _ = _ := by ring

end ThreeTen
end DirichletDivisor
