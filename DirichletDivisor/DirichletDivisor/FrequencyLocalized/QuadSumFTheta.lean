module

public import DirichletDivisor.FrequencyLocalized.TruncatedThetaReduction
public import DirichletDivisor.FrequencyLocalized.CubicXSplit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 2 of Hiary's cubic algorithm: the shortening step with `x` kept as a variable

In §4.2 of arXiv 0711.5005 the quadratic sum `F(K; a₀ + α₀x, b₀)` is shortened by Hiary's
van der Corput iteration (4.13), valid for every `x ∈ [-1/4, 1/4]`, and the result is
(4.14): a Gaussian prefactor `D e(-α₁x - α₂x²)`, a shorter sum `F(K₁; a₁ + α₁'x, b₁)`, and a
remainder `R`.  `TruncatedThetaReduction.thetaSum_reduction` already proves the *exact* form of
that step for every real linear coefficient `z`, so it holds pointwise in `x` with `z = a + αx`.

This file only instantiates it and makes the `x`-dependence explicit, which is what the
`x`-integral (Lemma 5.5) will consume:

* `quadSumF_eq_thetaSum`: `quadSumF n a b x = thetaSum n (a - x) b`;
* `quadSumF_reduction`: the exact shortening of `quadSumF` at every `x`;
* `thetaPrefactor_affine`: for `z = a + αx` the prefactor is
  `e(1/8 - a²/(4τ)) · e(-(aα/(2τ)) x) · e(-(α²/(4τ)) x²) / √(2τ)` — the `e(-α₁x - α₂x²)` of (4.14);
* `thetaBoundaryR_affine`: the boundary term is a constant times `e((n - 1/2) α x)` times the Mordell
  kernel at the affine argument `u₀ + αx`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `quadSumF` is the truncated theta sum with linear coefficient `a - x`. -/
theorem quadSumF_eq_thetaSum (n : ℕ) (a b x : ℝ) :
    quadSumF n a b x = thetaSum n (a - x) b := by
  unfold quadSumF thetaSum
  rfl

/-- **Exact shortening of `quadSumF`, at every `x`.** -/
theorem quadSumF_reduction (K : ℝ → ℂ) (b : ℝ) (hb : 0 < b)
    (hD1 : MordellDiff1 K b) (hD2 : MordellDiff2 K b) (a x : ℝ) (m n : ℕ) :
    quadSumF n a b x =
      thetaPrefactor (a - x) b * thetaSum m ((a - x) / (2 * b)) (-1 / (4 * b)) +
        (thetaBoundary K (a - x) b m n - thetaBoundary K (a - x) b 0 0) := by
  rw [quadSumF_eq_thetaSum]
  exact thetaSum_reduction K b hb hD1 hD2 (a - x) m n

/-- The same, with a general slope: the coefficient is `a + α x`. -/
theorem thetaSum_affine_reduction (K : ℝ → ℂ) (b : ℝ) (hb : 0 < b)
    (hD1 : MordellDiff1 K b) (hD2 : MordellDiff2 K b) (a α x : ℝ) (m n : ℕ) :
    thetaSum n (a + α * x) b =
      thetaPrefactor (a + α * x) b * thetaSum m ((a + α * x) / (2 * b)) (-1 / (4 * b)) +
        (thetaBoundary K (a + α * x) b m n - thetaBoundary K (a + α * x) b 0 0) :=
  thetaSum_reduction K b hb hD1 hD2 (a + α * x) m n

/-- **The Gaussian prefactor, split by powers of `x`.**  This is the `e(-α₁x - α₂x²)` of (4.14). -/
theorem thetaPrefactor_affine (a α x τ : ℝ) (hτ : τ ≠ 0) :
    thetaPrefactor (a + α * x) τ =
      unitPhase (1 / 8 - a ^ 2 / (4 * τ)) * unitPhase (-(a * α / (2 * τ)) * x) *
        unitPhase (-(α ^ 2 / (4 * τ)) * x ^ 2) / (Real.sqrt (2 * τ) : ℂ) := by
  unfold thetaPrefactor
  have h : 1 / 8 - (a + α * x) ^ 2 / (4 * τ) =
      (1 / 8 - a ^ 2 / (4 * τ)) + (-(a * α / (2 * τ)) * x) + (-(α ^ 2 / (4 * τ)) * x ^ 2) := by
    field_simp
    ring
  rw [h, unitPhase_add, unitPhase_add]

/-- **The boundary term, split by `x`.**  A constant, a linear phase `e((n - 1/2) α x)`, and the
Mordell kernel at the affine argument `u₀ + α x`. -/
theorem thetaBoundaryR_affine (K : ℝ → ℂ) (a α x τ m n : ℝ) :
    thetaBoundaryR K (a + α * x) τ m n =
      (Complex.I / 2) * unitPhase (m / 2 + (n - 1 / 2) * (a + τ * (n - 1 / 2))) *
        unitPhase ((n - 1 / 2) * α * x) *
        K ((a + (2 * n - 1) * τ - m + 1 / 2) + α * x) := by
  unfold thetaBoundaryR
  have h1 : m / 2 + (n - 1 / 2) * ((a + α * x) + τ * (n - 1 / 2)) =
      (m / 2 + (n - 1 / 2) * (a + τ * (n - 1 / 2))) + (n - 1 / 2) * α * x := by ring
  have h2 : (a + α * x) + (2 * n - 1) * τ - m + 1 / 2 =
      (a + (2 * n - 1) * τ - m + 1 / 2) + α * x := by ring
  rw [h1, h2, unitPhase_add]
  ring

end ThreeTen
end DirichletDivisor
