module
public import DirichletDivisor.ThreeTen.Hyperbola

@[expose] public section
set_option linter.style.whitespace false

/-!
# The smoothed partial Riesz mean: elementary part + oscillatory part
(`3-10_conditional_case.md` (3.1)–(3.2), `3-10_analytic_pipeline_checks.md` §1)

For real `T ≥ 0` and `X ≥ T` (all `b` that matter are present), with `B₂(u) = u² - u + 1/6`
and `{x} = x - ⌊x⌋₊`:

* `row_sum`        : `Σ_{0<b≤⌊x⌋} (x - b) = x²/2 - x/2 + 1/12 - B₂({x})/2`;
* `row_ramp`       : `Σ_{0<b≤X} (T - ab)₊ = a · [(T/a)²/2 - (T/a)/2 + 1/12 - B₂({T/a})/2]`;
* `rect_bernoulli` : the Bernoulli identity (3.1) for real `T`,
  `𝓡_Y(T) = (T²/2) H_Y - TY/2 + Y(Y+1)/24 - ½ Σ_{a≤Y} a B₂({T/a})`;
* `smoothS_split`  : after smoothing with a compact mean-zero `ψ` (radius `L ≤ N`,
  `X ≥ N + L`),

  `S = (N² + m₂)/2 · H_Y - NY/2 + Y(Y+1)/24 + Osc`,

  `m₂ = ∫ t² dψ`, `Osc = ∫ -½ Σ_{a≤Y} a B₂({(N+t)/a}) dψ(t)`.

So the elementary part of `S` is exact (harmonic number, second moment of `ψ`), and `Osc`
is precisely the object of the finite-interval B-process (its Fourier expansion is (3.2)).
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset MeasureTheory

/-- The second Bernoulli polynomial `B₂(u) = u² - u + 1/6`. -/
noncomputable def B2 (u : ℝ) : ℝ := u ^ 2 - u + 1 / 6

/-- Fractional part for `x ≥ 0`: `{x} = x - ⌊x⌋₊`. -/
noncomputable def fr (x : ℝ) : ℝ := x - (⌊x⌋₊ : ℝ)

/-- Harmonic number `H_Y = Σ_{0<a≤Y} 1/a`. -/
noncomputable def harm (Y : ℕ) : ℝ := ∑ a ∈ Ioc 0 Y, 1 / (a : ℝ)

/-- One row: `Σ_{0<b≤⌊x⌋} (x - b) = x²/2 - x/2 + 1/12 - B₂({x})/2`. -/
theorem row_sum (x : ℝ) :
    ∑ b ∈ Ioc 0 ⌊x⌋₊, (x - (b : ℝ)) = x ^ 2 / 2 - x / 2 + 1 / 12 - B2 (fr x) / 2 := by
  have h := sum_Ioc_lin ⌊x⌋₊ x 1
  simp only [mul_one, one_mul] at h
  rw [h]
  unfold B2 fr
  ring

/-- One column of ramps: for `a ≥ 1`, `0 ≤ T ≤ X`,
`Σ_{0<b≤X} (T - ab)₊ = a · [(T/a)²/2 - (T/a)/2 + 1/12 - B₂({T/a})/2]`. -/
theorem row_ramp (T : ℝ) (hT : 0 ≤ T) (a X : ℕ) (ha : 0 < a) (hX : T ≤ (X : ℝ)) :
    ∑ b ∈ Ioc 0 X, max (T - (a : ℝ) * (b : ℝ)) 0
      = (a : ℝ) * ((T / a) ^ 2 / 2 - (T / a) / 2 + 1 / 12 - B2 (fr (T / a)) / 2) := by
  have ha' : (0 : ℝ) < a := by exact_mod_cast ha
  have ha0 : (a : ℝ) ≠ 0 := ha'.ne'
  have ha1 : (1 : ℝ) ≤ a := by exact_mod_cast ha
  have hx0 : 0 ≤ T / a := div_nonneg hT ha'.le
  have hxT : T / a ≤ T := div_le_self hT ha1
  have hax : (a : ℝ) * (T / a) = T := by field_simp
  have hKx : ((⌊T / a⌋₊ : ℕ) : ℝ) ≤ T / a := Nat.floor_le hx0
  have hKX : ⌊T / a⌋₊ ≤ X := by
    have : ((⌊T / a⌋₊ : ℕ) : ℝ) ≤ (X : ℝ) := by linarith
    exact_mod_cast this
  rw [← Finset.sum_Ioc_consecutive _ (Nat.zero_le ⌊T / a⌋₊) hKX]
  have hz : ∑ b ∈ Ioc ⌊T / a⌋₊ X, max (T - (a : ℝ) * (b : ℝ)) 0 = 0 := by
    apply Finset.sum_eq_zero
    intro b hb
    have hb1 : ((⌊T / a⌋₊ : ℕ) : ℝ) + 1 ≤ (b : ℝ) := by
      have : ⌊T / a⌋₊ + 1 ≤ b := (mem_Ioc.mp hb).1
      exact_mod_cast this
    have hlt : T / a < (b : ℝ) := by
      have := Nat.lt_floor_add_one (T / a)
      linarith
    have hab : T < (a : ℝ) * b := by
      calc T = (a : ℝ) * (T / a) := hax.symm
        _ < (a : ℝ) * b := mul_lt_mul_of_pos_left hlt ha'
    exact max_eq_right (by linarith)
  rw [hz, add_zero]
  have hterm : ∀ b ∈ Ioc 0 ⌊T / a⌋₊,
      max (T - (a : ℝ) * (b : ℝ)) 0 = (a : ℝ) * (T / a - (b : ℝ)) := by
    intro b hb
    have hbK : (b : ℝ) ≤ ((⌊T / a⌋₊ : ℕ) : ℝ) := by exact_mod_cast (mem_Ioc.mp hb).2
    have hbx : (b : ℝ) ≤ T / a := le_trans hbK hKx
    have hab : (a : ℝ) * b ≤ T := by
      calc (a : ℝ) * b ≤ (a : ℝ) * (T / a) := mul_le_mul_of_nonneg_left hbx ha'.le
        _ = T := hax
    rw [max_eq_left (show (0 : ℝ) ≤ T - (a : ℝ) * (b : ℝ) by linarith), mul_sub, hax]
  rw [Finset.sum_congr rfl hterm, ← Finset.mul_sum, row_sum (T / a)]

/-- **Bernoulli identity (3.1), real `T`.**  For `0 ≤ T ≤ X`:
`𝓡_Y(T) = (T²/2) H_Y - TY/2 + Y(Y+1)/24 - ½ Σ_{a≤Y} a B₂({T/a})`. -/
theorem rect_bernoulli (T : ℝ) (hT : 0 ≤ T) (Y X : ℕ) (hX : T ≤ (X : ℝ)) :
    rect T 0 Y 0 X = T ^ 2 / 2 * harm Y - T * (Y : ℝ) / 2 + (Y : ℝ) * ((Y : ℝ) + 1) / 24
      - 1 / 2 * ∑ a ∈ Ioc 0 Y, (a : ℝ) * B2 (fr (T / a)) := by
  induction Y with
  | zero => simp [rect, harm]
  | succ Y ih =>
    rw [rect_split_a T 0 Y (Y + 1) 0 X (Nat.zero_le Y) (Nat.le_succ Y), ih]
    have hrow : rect T Y (Y + 1) 0 X
        = ((Y + 1 : ℕ) : ℝ) * ((T / ((Y + 1 : ℕ) : ℝ)) ^ 2 / 2 - (T / ((Y + 1 : ℕ) : ℝ)) / 2
          + 1 / 12 - B2 (fr (T / ((Y + 1 : ℕ) : ℝ))) / 2) := by
      unfold rect
      rw [Nat.Ioc_succ_singleton, Finset.sum_singleton]
      exact row_ramp T hT (Y + 1) X (Nat.succ_pos Y) hX
    rw [hrow]
    unfold harm
    rw [Finset.sum_Ioc_succ_top (Nat.zero_le Y), Finset.sum_Ioc_succ_top (Nat.zero_le Y)]
    push_cast
    have hY0 : (Y : ℝ) + 1 ≠ 0 := by positivity
    generalize B2 (fr (T / ((Y : ℝ) + 1))) = B
    field_simp
    ring

/-! ## Smoothing -/

/-- `𝓡_Y` is nonnegative. -/
theorem rect_nonneg (T : ℝ) (a0 a1 b0 b1 : ℕ) : 0 ≤ rect T a0 a1 b0 b1 := by
  unfold rect
  exact Finset.sum_nonneg (fun a _ => Finset.sum_nonneg (fun b _ => le_max_right _ _))

/-- `𝓡_Y` is monotone in `T`. -/
theorem rect_mono {T T' : ℝ} (hTT : T ≤ T') (a0 a1 b0 b1 : ℕ) :
    rect T a0 a1 b0 b1 ≤ rect T' a0 a1 b0 b1 := by
  unfold rect
  apply Finset.sum_le_sum
  intro a _
  apply Finset.sum_le_sum
  intro b _
  exact max_le_max (by linarith) le_rfl

/-- The oscillatory part `Osc = ∫ -½ Σ_{a≤Y} a B₂({(N+t)/a}) dψ(t)`. -/
noncomputable def oscS (ψ : Measure ℝ) (N : ℝ) (Y : ℕ) : ℝ :=
  ∫ t, (-(1 / 2) * ∑ a ∈ Ioc 0 Y, (a : ℝ) * B2 (fr ((N + t) / a))) ∂ψ

/-- The elementary polynomial part of `𝓡_Y(T)`. -/
noncomputable def polyY (Y : ℕ) (T : ℝ) : ℝ :=
  T ^ 2 / 2 * harm Y - T * (Y : ℝ) / 2 + (Y : ℝ) * ((Y : ℝ) + 1) / 24

theorem CompactMeanZero.integrable_sq {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L) :
    Integrable (fun t : ℝ => t ^ 2) ψ := by
  have := h.prob
  refine Integrable.of_bound (continuous_pow 2).aestronglyMeasurable (L ^ 2) ?_
  filter_upwards [h.supp] with t ht
  rw [Real.norm_eq_abs, abs_pow]
  exact pow_le_pow_left₀ (abs_nonneg t) ht 2

/-- `∫ polyY(N + t) dψ = (N² + m₂)/2 · H_Y - NY/2 + Y(Y+1)/24`. -/
theorem integral_polyY {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L) (N : ℝ) (Y : ℕ) :
    ∫ t, polyY Y (N + t) ∂ψ
      = (N ^ 2 + ∫ t, t ^ 2 ∂ψ) / 2 * harm Y - N * (Y : ℝ) / 2
        + (Y : ℝ) * ((Y : ℝ) + 1) / 24 := by
  have := h.prob
  set H := harm Y with hH
  set c0 := N ^ 2 / 2 * H - N * (Y : ℝ) / 2 + (Y : ℝ) * ((Y : ℝ) + 1) / 24 with hc0
  set c1 := N * H - (Y : ℝ) / 2 with hc1
  have hfun : (fun t => polyY Y (N + t)) = fun t => c0 + (c1 * t + H / 2 * t ^ 2) := by
    funext t
    unfold polyY
    rw [hc0, hc1, ← hH]
    ring
  have I1 : Integrable (fun t : ℝ => c1 * t) ψ := h.integ.const_mul c1
  have I2 : Integrable (fun t : ℝ => H / 2 * t ^ 2) ψ := h.integrable_sq.const_mul (H / 2)
  have e1 : ∫ t, (c0 + (c1 * t + H / 2 * t ^ 2)) ∂ψ
      = ∫ _t, c0 ∂ψ + ∫ t, (c1 * t + H / 2 * t ^ 2) ∂ψ :=
    integral_add (integrable_const c0) (I1.add I2)
  have e2 : ∫ t, (c1 * t + H / 2 * t ^ 2) ∂ψ = ∫ t, c1 * t ∂ψ + ∫ t, H / 2 * t ^ 2 ∂ψ :=
    integral_add I1 I2
  have e3 : ∫ t, c1 * t ∂ψ = c1 * ∫ t, t ∂ψ := integral_const_mul c1 (fun t : ℝ => t)
  have e4 : ∫ t, H / 2 * t ^ 2 ∂ψ = H / 2 * ∫ t, t ^ 2 ∂ψ :=
    integral_const_mul (H / 2) (fun t : ℝ => t ^ 2)
  have e5 : ∫ _t, c0 ∂ψ = c0 := by simp
  rw [hfun, e1, e2, e3, e4, e5, h.mean, hc0, hc1]
  ring

/-- **Smoothed split.**  For `L ≤ N`, `N + L ≤ X`:
`S = (N² + m₂)/2 · H_Y - NY/2 + Y(Y+1)/24 + Osc`. -/
theorem smoothS_split {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L) (N : ℝ)
    (hNL : L ≤ N) (Y X : ℕ) (hX : N + L ≤ (X : ℝ)) :
    smoothS ψ N Y X = (N ^ 2 + ∫ t, t ^ 2 ∂ψ) / 2 * harm Y - N * (Y : ℝ) / 2
      + (Y : ℝ) * ((Y : ℝ) + 1) / 24 + oscS ψ N Y := by
  have := h.prob
  -- `S` as an integral of `rect`
  have hS : smoothS ψ N Y X = ∫ t, rect (N + t) 0 Y 0 X ∂ψ := by
    unfold smoothS
    congr 1
    funext t
    exact (rect_eq_partialRieszBox (N + t) Y X).symm
  -- integrability of `t ↦ rect (N + t)`
  have hcont : Continuous (fun t : ℝ => rect (N + t) 0 Y 0 X) := by
    unfold rect
    fun_prop
  have hRint : Integrable (fun t : ℝ => rect (N + t) 0 Y 0 X) ψ := by
    refine Integrable.of_bound hcont.aestronglyMeasurable (rect (N + L) 0 Y 0 X) ?_
    filter_upwards [h.supp] with t ht
    rw [Real.norm_eq_abs, abs_of_nonneg (rect_nonneg _ _ _ _ _)]
    exact rect_mono (by linarith [(abs_le.mp ht).2]) _ _ _ _
  have hPint : Integrable (fun t : ℝ => polyY Y (N + t)) ψ := by
    have hfun : (fun t => polyY Y (N + t))
        = fun t => (N ^ 2 / 2 * harm Y - N * (Y : ℝ) / 2 + (Y : ℝ) * ((Y : ℝ) + 1) / 24)
          + ((N * harm Y - (Y : ℝ) / 2) * t + harm Y / 2 * t ^ 2) := by
      funext t
      unfold polyY
      ring
    rw [hfun]
    exact (integrable_const _).add
      ((h.integ.const_mul _).add (h.integrable_sq.const_mul _))
  -- pointwise Bernoulli identity on the support
  have hae : (fun t => rect (N + t) 0 Y 0 X - polyY Y (N + t))
      =ᵐ[ψ] fun t => -(1 / 2) * ∑ a ∈ Ioc 0 Y, (a : ℝ) * B2 (fr ((N + t) / a)) := by
    filter_upwards [h.supp] with t ht
    have ht1 := (abs_le.mp ht).1
    have ht2 := (abs_le.mp ht).2
    have hb := rect_bernoulli (N + t) (by linarith) Y X (by linarith)
    show rect (N + t) 0 Y 0 X - polyY Y (N + t)
      = -(1 / 2) * ∑ a ∈ Ioc 0 Y, (a : ℝ) * B2 (fr ((N + t) / a))
    rw [hb]
    unfold polyY
    ring
  have hsplit : ∫ t, rect (N + t) 0 Y 0 X ∂ψ
      = ∫ t, polyY Y (N + t) ∂ψ + ∫ t, (rect (N + t) 0 Y 0 X - polyY Y (N + t)) ∂ψ := by
    rw [integral_sub hRint hPint]
    ring
  rw [hS, hsplit, integral_polyY h N Y, integral_congr_ae hae]
  unfold oscS
  ring

end ThreeTen
end DirichletDivisor
