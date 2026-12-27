module

public import DirichletDivisor.FrequencyLocalized.MordellHalfEPoly
public import DirichletDivisor.FrequencyLocalized.RiemannSumError
public import DirichletDivisor.FrequencyLocalized.MordellKernelDeriv

@[expose] public section

set_option linter.style.whitespace false

/-!
# Quadrature evaluation of the edge coefficients `edgeCoef`

The `E` part of the edge window has coefficients `∫_0^Y edgeG(y) (-2πθβy)^k/k! dy`; here they are
replaced by left Riemann sums (explicit finite sums) with a Lipschitz-based error bound.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- The edge integrand with the Taylor weight. -/
noncomputable def edgeInt (σ u0 β : ℝ) (k : ℕ) (y : ℝ) : ℂ :=
  edgeG σ u0 y * ((-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (y : ℂ))) ^ k / (k.factorial : ℂ))

theorem hasDerivAt_edgeG (σ u0 y : ℝ) :
    HasDerivAt (fun y : ℝ => edgeG σ u0 y)
      ((-(2 * Real.pi * σ * y : ℝ) - ((Real.pi * (2 * u0 + 1) : ℝ) : ℂ) * mordellTheta) *
        edgeG σ u0 y) y := by
  unfold edgeG
  have h1 : HasDerivAt (fun y : ℝ => -((Real.pi * σ * y ^ 2 : ℝ) : ℂ) -
      ((Real.pi * (2 * u0 + 1) * y : ℝ) : ℂ) * mordellTheta)
      (-(2 * Real.pi * σ * y : ℝ) - ((Real.pi * (2 * u0 + 1) : ℝ) : ℂ) * mordellTheta) y := by
    have a : HasDerivAt (fun y : ℝ => ((Real.pi * σ * y ^ 2 : ℝ) : ℂ))
        ((2 * Real.pi * σ * y : ℝ) : ℂ) y := by
      have := ((hasDerivAt_pow 2 y).const_mul (Real.pi * σ)).ofReal_comp
      convert this using 1; push_cast; ring
    have b : HasDerivAt (fun y : ℝ => ((Real.pi * (2 * u0 + 1) * y : ℝ) : ℂ))
        ((Real.pi * (2 * u0 + 1) : ℝ) : ℂ) y := by
      have := ((hasDerivAt_id y).const_mul (Real.pi * (2 * u0 + 1))).ofReal_comp
      simpa using this
    exact a.neg.sub (b.mul_const _)
  have := h1.cexp
  convert this using 1
  ring

/-- Derivative of the Taylor weight. -/
theorem hasDerivAt_edgeW (β : ℝ) (k : ℕ) (y : ℝ) :
    HasDerivAt (fun y : ℝ => (-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (y : ℂ))) ^ k /
        (k.factorial : ℂ))
      ((k : ℂ) * (-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (y : ℂ))) ^ (k - 1) *
        (-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ))) / (k.factorial : ℂ)) y := by
  have hl : HasDerivAt (fun y : ℝ => -(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (y : ℂ)))
      (-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ))) y := by
    have := ((hasDerivAt_id y).ofReal_comp).const_mul (2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ))
    convert this.neg using 1
    · funext z; simp
    · simp
  have := (hl.pow k).div_const (k.factorial : ℂ)
  convert this using 1

theorem norm_edgeW_le (β Y y : ℝ) (k : ℕ) (hy : 0 ≤ y) (hyY : y ≤ Y) :
    ‖(-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (y : ℂ))) ^ k / (k.factorial : ℂ)‖ ≤
      (2 * Real.pi * |β| * Y) ^ k / k.factorial := by
  have hθ := norm_mordellTheta_one
  rw [norm_div, norm_pow, Complex.norm_natCast]
  have : ‖-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (y : ℂ))‖ = 2 * Real.pi * |β| * y := by
    rw [norm_neg, norm_mul, norm_mul, norm_mul, hθ]
    simp [Complex.norm_real, abs_of_nonneg hy, abs_of_nonneg Real.pi_pos.le]
  rw [this]
  gcongr

theorem norm_edgeW'_le (β Y y : ℝ) (k : ℕ) (hy : 0 ≤ y) (hyY : y ≤ Y) :
    ‖(k : ℂ) * (-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (y : ℂ))) ^ (k - 1) *
        (-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ))) / (k.factorial : ℂ)‖ ≤
      2 * Real.pi * |β| * ((2 * Real.pi * |β| * Y) ^ (k - 1) / (k - 1).factorial) := by
  have hθ := norm_mordellTheta_one
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp; positivity
  have hfac : (k.factorial : ℝ) = k * (k - 1).factorial := by
    conv_lhs => rw [show k = (k - 1) + 1 by omega]
    rw [Nat.factorial_succ]; push_cast
    have : ((k - 1 : ℕ) : ℝ) + 1 = k := by exact_mod_cast Nat.sub_add_cancel hk
    rw [this]
  have hkne : (k : ℝ) ≠ 0 := by positivity
  have hn : ‖(-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (y : ℂ))) ^ (k - 1)‖ ≤
      (2 * Real.pi * |β| * Y) ^ (k - 1) := by
    rw [norm_pow]
    have : ‖-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (y : ℂ))‖ = 2 * Real.pi * |β| * y := by
      rw [norm_neg, norm_mul, norm_mul, norm_mul, hθ]
      simp [Complex.norm_real, abs_of_nonneg hy, abs_of_nonneg Real.pi_pos.le]
    rw [this]; gcongr
  have hc : ‖-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ))‖ = 2 * Real.pi * |β| := by
    rw [norm_neg, norm_mul, norm_mul, hθ]
    simp [Complex.norm_real, abs_of_nonneg Real.pi_pos.le]
  rw [norm_div, norm_mul, norm_mul, hc, Complex.norm_natCast, Complex.norm_natCast, hfac]
  have hfpos : (0 : ℝ) < (k - 1).factorial := by exact_mod_cast Nat.factorial_pos _
  rw [div_le_iff₀ (by positivity)]
  have h2 : (0:ℝ) ≤ 2 * Real.pi * |β| := by positivity
  calc (k : ℝ) * ‖(-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (y : ℂ))) ^ (k - 1)‖ *
        (2 * Real.pi * |β|)
      ≤ (k : ℝ) * (2 * Real.pi * |β| * Y) ^ (k - 1) * (2 * Real.pi * |β|) := by gcongr
    _ = 2 * Real.pi * |β| * ((2 * Real.pi * |β| * Y) ^ (k - 1) / (k - 1).factorial) *
        (k * (k - 1).factorial) := by field_simp

/-- Lipschitz constant of the edge integrand on `[0, Y]`. -/
noncomputable def edgeLip (σ β Y : ℝ) (k : ℕ) : ℝ :=
  (2 * Real.pi * σ * Y + 2 * Real.pi) * ((2 * Real.pi * |β| * Y) ^ k / k.factorial) +
    2 * Real.pi * |β| * ((2 * Real.pi * |β| * Y) ^ (k - 1) / (k - 1).factorial)

theorem edgeInt_riemann_error (σ u0 β Y : ℝ) (k : ℕ) (hσ : 0 < σ) (hY : 0 ≤ Y)
    (hu : 0 ≤ 2 * u0 + 1) (hu2 : 2 * u0 + 1 ≤ 2) (N : ℕ) (hN : 0 < N) :
    ‖(∫ y in (0 : ℝ)..Y, edgeInt σ u0 β k y) -
        (((Y - 0) / N : ℝ) : ℂ) * ∑ i ∈ range N, edgeInt σ u0 β k (0 + i * ((Y - 0) / N))‖ ≤
      edgeLip σ β Y k * (Y - 0) ^ 2 / (2 * N) := by
  have hθ := norm_mordellTheta_one
  refine riemann_sum_error (edgeInt σ u0 β k) (Set.Icc 0 Y) _ 0 Y hY N hN ?_ subset_rfl ?_
  · intro x hx y hy
    have hd : ∀ t ∈ Set.Icc (0 : ℝ) Y, HasDerivAt (edgeInt σ u0 β k)
        (((-(2 * Real.pi * σ * t : ℝ) - ((Real.pi * (2 * u0 + 1) : ℝ) : ℂ) * mordellTheta) *
          edgeG σ u0 t) * ((-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (t : ℂ))) ^ k /
            (k.factorial : ℂ)) + edgeG σ u0 t *
          ((k : ℂ) * (-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (t : ℂ))) ^ (k - 1) *
            (-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ))) / (k.factorial : ℂ))) t :=
      fun t _ => (hasDerivAt_edgeG σ u0 t).mul (hasDerivAt_edgeW β k t)
    refine Convex.norm_image_sub_le_of_norm_deriv_le (f := edgeInt σ u0 β k) (s := Set.Icc 0 Y)
      (fun t ht => (hd t ht).differentiableAt) (fun t ht => ?_) (convex_Icc _ _) hx hy
    rw [(hd t ht).deriv]
    have hG : ‖edgeG σ u0 t‖ ≤ 1 := by
      refine (norm_edgeG_le σ u0 t ht.1 hu).trans ?_
      rw [Real.exp_le_one_iff]
      have := mul_nonneg (mul_pos Real.pi_pos hσ).le (sq_nonneg t)
      linarith
    have hf : ‖-(2 * Real.pi * σ * t : ℝ) - ((Real.pi * (2 * u0 + 1) : ℝ) : ℂ) * mordellTheta‖ ≤
        2 * Real.pi * σ * Y + 2 * Real.pi := by
      refine (norm_sub_le _ _).trans ?_
      have n1 : ‖-((2 * Real.pi * σ * t : ℝ) : ℂ)‖ = 2 * Real.pi * σ * t := by
        rw [norm_neg, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (by have := ht.1; positivity)]
      have n2 : ‖((Real.pi * (2 * u0 + 1) : ℝ) : ℂ) * mordellTheta‖ = Real.pi * (2 * u0 + 1) := by
        rw [norm_mul, hθ, mul_one, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      rw [n1, n2]
      have : 2 * Real.pi * σ * t ≤ 2 * Real.pi * σ * Y := by
        have := ht.2; gcongr
      nlinarith [Real.pi_pos]
    have hw := norm_edgeW_le β Y t k ht.1 ht.2
    have hw' := norm_edgeW'_le β Y t k ht.1 ht.2
    refine (norm_add_le _ _).trans ?_
    unfold edgeLip
    have h1 : ‖(-(2 * Real.pi * σ * t : ℝ) - ((Real.pi * (2 * u0 + 1) : ℝ) : ℂ) * mordellTheta) *
        edgeG σ u0 t * ((-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (t : ℂ))) ^ k /
          (k.factorial : ℂ))‖ ≤ (2 * Real.pi * σ * Y + 2 * Real.pi) *
            ((2 * Real.pi * |β| * Y) ^ k / k.factorial) := by
      rw [norm_mul, norm_mul]
      have hp : 0 ≤ 2 * Real.pi * σ * Y + 2 * Real.pi := by positivity
      calc _ ≤ (2 * Real.pi * σ * Y + 2 * Real.pi) * 1 * ((2 * Real.pi * |β| * Y) ^ k / k.factorial) := by
            gcongr
        _ = _ := by ring
    have h2 : ‖edgeG σ u0 t * ((k : ℂ) * (-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) *
        (t : ℂ))) ^ (k - 1) * (-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ))) /
          (k.factorial : ℂ))‖ ≤ 2 * Real.pi * |β| *
            ((2 * Real.pi * |β| * Y) ^ (k - 1) / (k - 1).factorial) := by
      rw [norm_mul]
      calc _ ≤ 1 * (2 * Real.pi * |β| * ((2 * Real.pi * |β| * Y) ^ (k - 1) / (k - 1).factorial)) := by
            gcongr
        _ = _ := one_mul _
    have e : (-(2 * Real.pi * σ * t : ℝ) - ((Real.pi * (2 * u0 + 1) : ℝ) : ℂ) * mordellTheta) *
        edgeG σ u0 t * ((-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (t : ℂ))) ^ k /
          (k.factorial : ℂ)) =
        ((-(2 * Real.pi * σ * t : ℝ) - ((Real.pi * (2 * u0 + 1) : ℝ) : ℂ) * mordellTheta) *
          edgeG σ u0 t) * ((-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (t : ℂ))) ^ k /
            (k.factorial : ℂ)) := rfl
    linarith
  · refine ContinuousOn.mul ?_ ?_
    · unfold edgeG
      exact (by fun_prop : Continuous fun y : ℝ => Complex.exp (-((Real.pi * σ * y ^ 2 : ℝ) : ℂ) -
        ((Real.pi * (2 * u0 + 1) * y : ℝ) : ℂ) * mordellTheta)).continuousOn
    · exact (by fun_prop : Continuous fun y : ℝ =>
        (-(2 * (Real.pi : ℂ) * mordellTheta * (β : ℂ) * (y : ℂ))) ^ k / (k.factorial : ℂ)).continuousOn

/-- The Riemann-sum coefficient. -/
noncomputable def edgeCoefQ (σ u0 β Y : ℝ) (N k : ℕ) : ℂ :=
  (((Y - 0) / N : ℝ) : ℂ) * ∑ i ∈ range N, edgeInt σ u0 β k (0 + i * ((Y - 0) / N))

theorem edgeLip_sum_le (σ β Y w : ℝ) (hσ : 0 < σ) (hY : 0 ≤ Y) (hw : 0 ≤ w) (n : ℕ) :
    ∑ k ∈ range n, edgeLip σ β Y k * w ^ k ≤
      (2 * Real.pi * σ * Y + 2 * Real.pi + 2 * Real.pi * |β| * w) *
          Real.exp (2 * Real.pi * |β| * Y * w) + 2 * Real.pi * |β| := by
  set a : ℝ := 2 * Real.pi * |β| * Y * w with ha
  have ha0 : 0 ≤ a := by positivity
  have hp : ∀ k : ℕ, (2 * Real.pi * |β| * Y) ^ k * w ^ k / k.factorial = a ^ k / k.factorial := by
    intro k; rw [ha, ← mul_pow]
  have h1 : ∑ k ∈ range n, (2 * Real.pi * σ * Y + 2 * Real.pi) *
      ((2 * Real.pi * |β| * Y) ^ k / k.factorial) * w ^ k ≤
      (2 * Real.pi * σ * Y + 2 * Real.pi) * Real.exp a := by
    have : ∀ k ∈ range n, (2 * Real.pi * σ * Y + 2 * Real.pi) *
        ((2 * Real.pi * |β| * Y) ^ k / k.factorial) * w ^ k =
        (2 * Real.pi * σ * Y + 2 * Real.pi) * (a ^ k / k.factorial) := by
      intro k _; rw [← hp k]; ring
    rw [Finset.sum_congr rfl this, ← Finset.mul_sum]
    exact mul_le_mul_of_nonneg_left (Real.sum_le_exp_of_nonneg ha0 n) (by positivity)
  have h2 : ∑ k ∈ range n, 2 * Real.pi * |β| *
      ((2 * Real.pi * |β| * Y) ^ (k - 1) / (k - 1).factorial) * w ^ k ≤
      2 * Real.pi * |β| * w * Real.exp a + 2 * Real.pi * |β| := by
    have hterm : ∀ k : ℕ, 2 * Real.pi * |β| *
        ((2 * Real.pi * |β| * Y) ^ (k - 1) / (k - 1).factorial) * w ^ k ≤
        (if k = 0 then 2 * Real.pi * |β| else 0) +
          2 * Real.pi * |β| * w * (if k = 0 then 0 else a ^ (k - 1) / (k - 1).factorial) := by
      intro k
      rcases Nat.eq_zero_or_pos k with rfl | hk
      · simp
      · have hk1 : w ^ k = w * w ^ (k - 1) := by
          rw [← pow_succ']; congr 1; omega
        rw [if_neg (by omega), if_neg (by omega), hk1, ← hp (k - 1)]
        simp only [zero_add]
        apply le_of_eq; ring
    calc _ ≤ ∑ k ∈ range n, ((if k = 0 then 2 * Real.pi * |β| else 0) +
          2 * Real.pi * |β| * w * (if k = 0 then 0 else a ^ (k - 1) / (k - 1).factorial)) :=
          Finset.sum_le_sum fun k _ => hterm k
      _ = (∑ k ∈ range n, (if k = 0 then 2 * Real.pi * |β| else 0)) +
          2 * Real.pi * |β| * w * ∑ k ∈ range n, (if k = 0 then 0 else a ^ (k - 1) / (k - 1).factorial) := by
          rw [Finset.sum_add_distrib, Finset.mul_sum]
      _ ≤ 2 * Real.pi * |β| + 2 * Real.pi * |β| * w * Real.exp a := by
          have e1 : (∑ k ∈ range n, (if k = 0 then 2 * Real.pi * |β| else 0)) ≤ 2 * Real.pi * |β| := by
            rw [Finset.sum_ite_eq' (range n) 0]
            split_ifs <;> first | exact le_rfl | positivity
          have e2 : (∑ k ∈ range n, (if k = 0 then (0:ℝ) else a ^ (k - 1) / (k - 1).factorial)) ≤
              Real.exp a := by
            rcases n with _ | n
            · simp; exact (Real.exp_pos _).le
            · rw [Finset.sum_range_succ']
              simp only [if_true, add_zero, Nat.succ_ne_zero, if_false, Nat.add_sub_cancel]
              exact Real.sum_le_exp_of_nonneg ha0 n
          have hc : 0 ≤ 2 * Real.pi * |β| * w := by positivity
          nlinarith [mul_le_mul_of_nonneg_left e2 hc]
      _ = _ := by ring
  have hsplit : ∑ k ∈ range n, edgeLip σ β Y k * w ^ k =
      ∑ k ∈ range n, (2 * Real.pi * σ * Y + 2 * Real.pi) *
        ((2 * Real.pi * |β| * Y) ^ k / k.factorial) * w ^ k +
      ∑ k ∈ range n, 2 * Real.pi * |β| *
        ((2 * Real.pi * |β| * Y) ^ (k - 1) / (k - 1).factorial) * w ^ k := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    unfold edgeLip; ring
  have hrhs : (2 * Real.pi * σ * Y + 2 * Real.pi + 2 * Real.pi * |β| * w) *
      Real.exp (2 * Real.pi * |β| * Y * w) + 2 * Real.pi * |β| =
      (2 * Real.pi * σ * Y + 2 * Real.pi) * Real.exp a +
        (2 * Real.pi * |β| * w * Real.exp a + 2 * Real.pi * |β|) := by rw [ha]; ring
  rw [hsplit, hrhs]
  exact add_le_add h1 h2

/-- **Quadrature error of the whole `E` polynomial** on `x ∈ [0, w]`. -/
theorem edgePoly_quad_error (σ u0 β Y w : ℝ) (n N : ℕ) (hσ : 0 < σ) (hY : 0 ≤ Y) (hw : 0 ≤ w)
    (hu : 0 ≤ 2 * u0 + 1) (hu2 : 2 * u0 + 1 ≤ 2) (hN : 0 < N) (x : ℝ) (hx0 : 0 ≤ x) (hxw : x ≤ w) :
    ‖∑ k ∈ range n, (edgeCoef σ u0 β Y k - edgeCoefQ σ u0 β Y N k) * (x : ℂ) ^ k‖ ≤
      ((2 * Real.pi * σ * Y + 2 * Real.pi + 2 * Real.pi * |β| * w) *
          Real.exp (2 * Real.pi * |β| * Y * w) + 2 * Real.pi * |β|) * (Y - 0) ^ 2 / (2 * N) := by
  have hk : ∀ k ∈ range n, ‖(edgeCoef σ u0 β Y k - edgeCoefQ σ u0 β Y N k) * (x : ℂ) ^ k‖ ≤
      edgeLip σ β Y k * w ^ k * ((Y - 0) ^ 2 / (2 * N)) := by
    intro k _
    have hq := edgeInt_riemann_error σ u0 β Y k hσ hY hu hu2 N hN
    have hx : ‖(x : ℂ) ^ k‖ ≤ w ^ k := by
      rw [norm_pow, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hx0]
      exact pow_le_pow_left₀ hx0 hxw k
    rw [norm_mul]
    have hL : 0 ≤ edgeLip σ β Y k := by
      unfold edgeLip; positivity
    calc _ ≤ (edgeLip σ β Y k * (Y - 0) ^ 2 / (2 * N)) * w ^ k := by
          refine mul_le_mul hq hx (norm_nonneg _) (by positivity)
      _ = _ := by ring
  calc _ ≤ ∑ k ∈ range n, ‖(edgeCoef σ u0 β Y k - edgeCoefQ σ u0 β Y N k) * (x : ℂ) ^ k‖ :=
        norm_sum_le _ _
    _ ≤ ∑ k ∈ range n, edgeLip σ β Y k * w ^ k * ((Y - 0) ^ 2 / (2 * N)) := Finset.sum_le_sum hk
    _ = (∑ k ∈ range n, edgeLip σ β Y k * w ^ k) * ((Y - 0) ^ 2 / (2 * N)) := by
        rw [Finset.sum_mul]
    _ ≤ _ := by
        rw [mul_div_assoc]
        exact mul_le_mul_of_nonneg_right (edgeLip_sum_le σ β Y w hσ hY hw n) (by positivity)

end ThreeTen
end DirichletDivisor

namespace DirichletDivisor
namespace ThreeTen

/-- **Explicit Gaussian tail bound**: `∫_Y^∞ e^{-πσy²} ≤ e^{-πσY²}/(πσY)` for `Y > 0`. -/
theorem gaussTail_le (σ Y : ℝ) (hσ : 0 < σ) (hY : 0 < Y) :
    gaussTail σ Y ≤ Real.exp (-(Real.pi * σ) * Y ^ 2) / (Real.pi * σ * Y) := by
  have ha : -(Real.pi * σ * Y) < 0 := by
    have := Real.pi_pos; nlinarith [mul_pos (mul_pos this hσ) hY]
  have hint := integrableOn_exp_mul_Ioi ha Y
  have hI := integral_exp_mul_Ioi ha Y
  unfold gaussTail
  calc ∫ y in Set.Ioi Y, Real.exp (-(Real.pi * σ) * y ^ 2)
      ≤ ∫ y in Set.Ioi Y, Real.exp (-(Real.pi * σ * Y) * y) := by
        refine MeasureTheory.setIntegral_mono_on (integrable_gauss_Ioi σ hσ).integrableOn hint measurableSet_Ioi
          (fun y hy => ?_)
        apply Real.exp_le_exp.2
        have hy' : Y < y := hy
        nlinarith [mul_nonneg (mul_pos Real.pi_pos hσ).le (mul_nonneg (by linarith : (0:ℝ) ≤ y) (by linarith : (0:ℝ) ≤ y - Y))]
    _ = _ := by
        rw [hI]
        have : -(Real.pi * σ * Y) * Y = -(Real.pi * σ) * Y ^ 2 := by ring
        rw [this]
        field_simp

end ThreeTen
end DirichletDivisor
