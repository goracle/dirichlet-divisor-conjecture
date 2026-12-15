module

public import DirichletDivisor.ThreeTen.GlobalSymbolRowSum
public import DirichletDivisor.ThreeTen.RowSplit
public import DirichletDivisor.ThreeTen.WindowNormalForm

set_option linter.style.whitespace false

@[expose] public section

/-!
# The actual stationary-row amplitude is the global symbol

For the Poisson-row amplitude
  A(t) = t * sinc(2π n h / t)^R,
the exact Morse coordinate t = X(x₀,v) gives
  A(X(v)) X'(v) = x₀² symGV(α,R,v),
  α = 2π n h / x₀.
Thus the order-16 global-symbol estimate applies to the true, uncut
transformed amplitude. The finite-interval chirp remainder can be bounded
without differentiating a compact window or discarding the incomplete
Fresnel endpoint.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory

/-- The sinc scale of a stationary row in Morse coordinates. -/
noncomputable def stationaryRowAlpha (h x0 : ℝ) (n : ℕ) : ℝ :=
  2 * Real.pi * (n : ℝ) * h / x0

/-- The square-root denominator in the inverse Morse-coordinate Jacobian. -/
theorem sqrt_v_sq_add_four (v : ℝ) :
    Real.sqrt (v ^ 2 + 4) = r v + (r v)⁻¹ := by
  have hr : 0 < r v := r_pos v
  have hrne : r v ≠ 0 := hr.ne'
  have hvEq : r v - v = (r v)⁻¹ := by
    field_simp [hrne]
    nlinarith [r_quadratic v]
  have hv : v = r v - (r v)⁻¹ := by linarith
  have hsum : 0 < r v + (r v)⁻¹ :=
    add_pos hr (inv_pos.mpr hr)
  have hsq : v ^ 2 + 4 = (r v + (r v)⁻¹) ^ 2 := by
    rw [hv]
    ring
  rw [hsq, Real.sqrt_sq hsum.le]

/-- The Jacobian product is the geometric prefactor times x₀². -/
theorem X_mul_X'_eq_symP (x0 v : ℝ) :
    X x0 v * X' x0 v = x0 ^ 2 * symP (r v) := by
  have hr : 0 < r v := r_pos v
  have hrne : r v ≠ 0 := hr.ne'
  have hden : r v + (r v)⁻¹ ≠ 0 :=
    (add_pos hr (inv_pos.mpr hr)).ne'
  unfold X X' symP
  rw [sqrt_v_sq_add_four]
  field_simp [hrne, hden]
  <;> ring

/-- The original sinc argument equals α ρ⁻² in the Morse coordinate. -/
theorem stationaryRow_sinc_arg (h x0 : ℝ) (n : ℕ) (v : ℝ)
    (hx0 : x0 ≠ 0) :
    2 * Real.pi * ((n : ℝ) / X x0 v) * h =
      stationaryRowAlpha h x0 n * (r v)⁻¹ ^ 2 := by
  unfold stationaryRowAlpha X
  have hrne : r v ≠ 0 := (r_pos v).ne'
  field_simp [hx0, hrne]
  <;> ring

/-- Exact identification of the transformed row amplitude with the global
symbol. This is the key bridge: no compactly supported cutoff appears. -/
theorem ampR_morse_identity (h x0 : ℝ) (R n : ℕ) (v : ℝ)
    (hh : 0 < h) (hx0 : 0 < x0) (hn : 1 ≤ n) :
    ampR h R n (X x0 v) * X' x0 v =
      x0 ^ 2 * symGV (stationaryRowAlpha h x0 n) R v := by
  have hn0 : 0 < (n : ℝ) := by
    have hnat : 0 < n := by omega
    exact_mod_cast hnat
  have hX : 0 < X x0 v := X_pos x0 v hx0
  have hargPos : 0 < 2 * Real.pi * ((n : ℝ) / X x0 v) * h := by
    positivity
  have harg := stationaryRow_sinc_arg h x0 n v hx0.ne'
  have hsinc :
      Real.sin (2 * Real.pi * ((n : ℝ) / X x0 v) * h) /
          (2 * Real.pi * ((n : ℝ) / X x0 v) * h) =
        Real.sinc (stationaryRowAlpha h x0 n * (r v)⁻¹ ^ 2) := by
    rw [← Real.sinc_of_ne_zero hargPos.ne', harg]
  calc
    ampR h R n (X x0 v) * X' x0 v
        = (X x0 v * (Real.sinc
            (stationaryRowAlpha h x0 n * (r v)⁻¹ ^ 2)) ^ R) *
              X' x0 v := by
            simp only [ampR]
            rw [hsinc]
    _ = (X x0 v * X' x0 v) *
          (Real.sinc (stationaryRowAlpha h x0 n * (r v)⁻¹ ^ 2)) ^ R := by
          ring
    _ = x0 ^ 2 *
          (symP (r v) *
            (Real.sinc (stationaryRowAlpha h x0 n * (r v)⁻¹ ^ 2)) ^ R) := by
          rw [X_mul_X'_eq_symP]
    _ = x0 ^ 2 * symGV (stationaryRowAlpha h x0 n) R v := by
          rfl

/-- Complex-valued version of the transformed-amplitude identity. -/
theorem windowG_ampR_eq_symGV (h x0 : ℝ) (R n : ℕ) (v : ℝ)
    (hh : 0 < h) (hx0 : 0 < x0) (hn : 1 ≤ n) :
    windowG (fun t => (ampR h R n t : ℂ)) x0 v =
      (x0 ^ 2 : ℂ) * (symGV (stationaryRowAlpha h x0 n) R v : ℂ) := by
  change ((ampR h R n (X x0 v) : ℝ) : ℂ) *
      ((X' x0 v : ℝ) : ℂ) =
    ((x0 ^ 2 : ℝ) : ℂ) * ((symGV (stationaryRowAlpha h x0 n) R v : ℝ) : ℂ)
  simpa only [Complex.ofReal_mul] using
    congrArg Complex.ofReal (ampR_morse_identity h x0 R n v hh hx0 hn)

/-- The scaled global-symbol derivative tower for one stationary row. -/
noncomputable def stationaryRowTower (h x0 : ℝ) (R n : ℕ) :
    ℕ → ℝ → ℂ :=
  fun j v => (x0 ^ 2 : ℂ) *
    symGVComplexTower (stationaryRowAlpha h x0 n) R j v

theorem isTower_stationaryRowTower (h x0 : ℝ) (R n : ℕ) :
    IsTower (stationaryRowTower h x0 R n) := by
  intro j v
  change HasDerivAt
    (fun w => (x0 ^ 2 : ℂ) *
      symGVComplexTower (stationaryRowAlpha h x0 n) R j w)
    ((x0 ^ 2 : ℂ) *
      symGVComplexTower (stationaryRowAlpha h x0 n) R (j + 1) v) v
  exact (isTower_symGVComplex (stationaryRowAlpha h x0 n) R j v).const_mul
    (x0 ^ 2 : ℂ)

/-- The zeroth level of the row tower is exactly the transformed Poisson-row
amplitude. -/
theorem stationaryRowTower_zero_eq_windowG (h x0 : ℝ) (R n : ℕ) (v : ℝ)
    (hh : 0 < h) (hx0 : 0 < x0) (hn : 1 ≤ n) :
    stationaryRowTower h x0 R n 0 v =
      windowG (fun t => (ampR h R n t : ℂ)) x0 v := by
  change (x0 ^ 2 : ℂ) *
      symGVComplexTower (stationaryRowAlpha h x0 n) R 0 v = _
  rw [show symGVComplexTower (stationaryRowAlpha h x0 n) R 0 v =
      (symGV (stationaryRowAlpha h x0 n) R v : ℂ) by
        simp [symGVComplexTower]]
  rw [← windowG_ampR_eq_symGV h x0 R n v hh hx0 hn]

/-- K=8 finite-interval remainder for the actual transformed row amplitude.
Only the 16th derivative is required to be integrable; no compact cutoff or
lower-derivative L¹ hypotheses are introduced. -/
theorem exists_finite_chirp_stationaryRow_remainder
    (h x0 lam : ℝ) (R n : ℕ)
    (hR : 16 ≤ R) (hα : 0 ≤ stationaryRowAlpha h x0 n)
    (hx0 : 0 < x0)
    {a b : ℝ} (hab : a ≤ b) :
    ∃ C : ℝ, 0 ≤ C ∧
      ‖stepFactor lam ^ 8 *
        ∫ v in a..b,
          chainF (stationaryRowTower h x0 R n) 8 0 v * chirp lam v‖
        ≤ (1 / (4 * Real.pi * |lam|)) ^ 8 *
          (hadNorm 8 0 *
            (x0 ^ 2 * (C * (R : ℝ) ^ 16 *
              ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12))) := by
  obtain ⟨C, hC, hL1⟩ :=
    exists_integral_norm_iteratedDeriv_symGV_16_le R
      (stationaryRowAlpha h x0 n) hR hα
  have hx02 : 0 < x0 ^ 2 := sq_pos_of_pos hx0
  have htop : Integrable (stationaryRowTower h x0 R n 16) := by
    change Integrable (fun v : ℝ =>
      (x0 ^ 2 : ℂ) *
        symGVComplexTower (stationaryRowAlpha h x0 n) R 16 v)
    exact (integrable_iteratedDeriv_symGV_16 R
      (stationaryRowAlpha h x0 n) hR hα).const_mul
      (x0 ^ 2 : ℂ)
  have hscale :
      (∫ v : ℝ, ‖stationaryRowTower h x0 R n 16 v‖) =
        x0 ^ 2 *
          (∫ v : ℝ, ‖symGVComplexTower (stationaryRowAlpha h x0 n) R 16 v‖) := by
    rw [show (fun v : ℝ => ‖stationaryRowTower h x0 R n 16 v‖) =
        (fun v : ℝ => x0 ^ 2 *
          ‖symGVComplexTower (stationaryRowAlpha h x0 n) R 16 v‖) by
          funext v
          simp [stationaryRowTower, norm_mul, Complex.norm_real,
            Real.norm_eq_abs, abs_of_pos hx02],
      integral_const_mul]
  have hscaleLe :
      (∫ v : ℝ, ‖stationaryRowTower h x0 R n 16 v‖) ≤
        x0 ^ 2 * (C * (R : ℝ) ^ 16 *
          ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12) := by
    rw [hscale]
    exact mul_le_mul_of_nonneg_left hL1 hx02.le
  have hrem := finite_chirp_remainder_G_top_le lam
    (stationaryRowTower h x0 R n) (isTower_stationaryRowTower h x0 R n)
    8 htop hab
  refine ⟨C, hC, ?_⟩
  calc
    ‖stepFactor lam ^ 8 *
        ∫ v in a..b,
          chainF (stationaryRowTower h x0 R n) 8 0 v * chirp lam v‖
        ≤ (1 / (4 * Real.pi * |lam|)) ^ 8 *
            (hadNorm 8 0 *
              ∫ v : ℝ, ‖stationaryRowTower h x0 R n 16 v‖) := hrem
    _ ≤ (1 / (4 * Real.pi * |lam|)) ^ 8 *
          (hadNorm 8 0 *
            (x0 ^ 2 * (C * (R : ℝ) ^ 16 *
              ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12))) :=
      mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left hscaleLe (hadNorm_nonneg 8 0))
        (by positivity)

end ThreeTen
end DirichletDivisor
