module

public import DirichletDivisor.FrequencyLocalized.ApproxProduct
public import DirichletDivisor.FrequencyLocalized.CubicIntervalAssembly

@[expose] public section

set_option linter.style.whitespace false

/-!
# Quadrature from pointwise evaluation

`integral_partition_eval_error` adds up per-piece approximations of `∫ f`; what it needs per piece
is `‖∫_{xᵢ}^{xᵢ₊₁} f - Eᵢ‖ ≤ Bᵢ`.  This file supplies those from two ingredients a caller can
actually produce:

* a *modulus* on the piece — `‖f y - f tᵢ‖ ≤ Dᵢ` for `y` in it, which for the decoupled integrand
  comes from a derivative bound on either factor;
* a *pointwise* evaluation at the sample point — `‖f tᵢ - vᵢ‖ ≤ eᵢ`, which is
  `decoupled_integrand_approx`.

The rectangle rule then gives `Dᵢ·lenᵢ + lenᵢ·eᵢ` per piece: the modulus pays for replacing the
integral by a sample, and the pointwise error is amplified by the piece length.  Summing with
`integral_partition_eval_error` gives the whole `x`-integral.

No smoothness beyond continuity is assumed — a derivative bound enters only through `D`, so a
caller with a sharper quadrature rule can replace this file's per-piece lemma without touching the
assembly.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- **Rectangle rule.**  Replacing the integral by `(b-a)·f t` costs the modulus times the length. -/
theorem interval_rect_error (f : ℝ → ℂ) (a b t D : ℝ) (hab : a ≤ b)
    (hf : IntervalIntegrable f MeasureTheory.volume a b)
    (hD : ∀ y ∈ Set.uIoc a b, ‖f y - f t‖ ≤ D) :
    ‖(∫ y in a..b, f y) - ((b - a : ℝ) : ℂ) * f t‖ ≤ D * (b - a) := by
  have hconst : (∫ _y in a..b, f t) = ((b - a : ℝ) : ℂ) * f t := by
    rw [intervalIntegral.integral_const]
    first
    | exact Complex.real_smul _ _
    | simp [Complex.real_smul]
  have hsub : (∫ y in a..b, f y) - ((b - a : ℝ) : ℂ) * f t = ∫ y in a..b, (f y - f t) := by
    rw [← hconst, ← intervalIntegral.integral_sub hf intervalIntegrable_const]
  rw [hsub]
  have hbound := intervalIntegral.norm_integral_le_of_norm_le_const hD
  rwa [abs_of_nonneg (by linarith : (0:ℝ) ≤ b - a)] at hbound

/-- **One piece, from a modulus and a pointwise evaluation.** -/
theorem interval_rect_approx (f : ℝ → ℂ) (a b t D e : ℝ) (hab : a ≤ b)
    (hf : IntervalIntegrable f MeasureTheory.volume a b)
    (hD : ∀ y ∈ Set.uIoc a b, ‖f y - f t‖ ≤ D)
    (hpt : ∃ v : ℂ, ‖f t - v‖ ≤ e) :
    ∃ v : ℂ, ‖(∫ y in a..b, f y) - v‖ ≤ D * (b - a) + (b - a) * e := by
  obtain ⟨w, hw⟩ := hpt
  refine ⟨((b - a : ℝ) : ℂ) * w, ?_⟩
  have hsplit : (∫ y in a..b, f y) - ((b - a : ℝ) : ℂ) * w =
      ((∫ y in a..b, f y) - ((b - a : ℝ) : ℂ) * f t) +
        ((b - a : ℝ) : ℂ) * (f t - w) := by ring
  rw [hsplit]
  have h1 := interval_rect_error f a b t D hab hf hD
  have h2 : ‖((b - a : ℝ) : ℂ) * (f t - w)‖ ≤ (b - a) * e := by
    rw [norm_mul, Complex.norm_real, Real.norm_eq_abs,
      abs_of_nonneg (by linarith : (0:ℝ) ≤ b - a)]
    exact mul_le_mul_of_nonneg_left hw (by linarith)
  exact le_trans (norm_add_le _ _) (add_le_add h1 h2)

/-- **The whole partition.**  Per-piece moduli and pointwise evaluations give the integral over
`[x 0, x N]`. -/
theorem partition_rect_approx (f : ℝ → ℂ) (hf : Continuous f) (x t : ℕ → ℝ) (N : ℕ)
    (D e : ℕ → ℝ)
    (hmono : ∀ i, i < N → x i ≤ x (i + 1))
    (hD : ∀ i, i < N → ∀ y ∈ Set.uIoc (x i) (x (i + 1)), ‖f y - f (t i)‖ ≤ D i)
    (hpt : ∀ i, i < N → ∃ v : ℂ, ‖f (t i) - v‖ ≤ e i) :
    ∃ v : ℂ, ‖(∫ y in x 0..x N, f y) - v‖ ≤
      ∑ i ∈ range N, (D i * (x (i + 1) - x i) + (x (i + 1) - x i) * e i) := by
  classical
  have hpiece : ∀ i, i < N → ∃ v : ℂ,
      ‖(∫ y in x i..x (i + 1), f y) - v‖ ≤
        D i * (x (i + 1) - x i) + (x (i + 1) - x i) * e i := by
    intro i hi
    exact interval_rect_approx f (x i) (x (i + 1)) (t i) (D i) (e i) (hmono i hi)
      (hf.intervalIntegrable _ _) (hD i hi) (hpt i hi)
  refine ⟨∑ i ∈ range N, (if hi : i < N then Classical.choose (hpiece i hi) else 0), ?_⟩
  refine integral_partition_eval_error f hf x N
    (fun i => if hi : i < N then Classical.choose (hpiece i hi) else 0)
    (fun i => D i * (x (i + 1) - x i) + (x (i + 1) - x i) * e i) ?_
  intro i hi
  rw [dif_pos hi]
  exact Classical.choose_spec (hpiece i hi)

end ThreeTen
end DirichletDivisor
