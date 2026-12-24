module

public import DirichletDivisor.FrequencyLocalized.CubicXSplit
public import DirichletDivisor.FrequencyLocalized.Lemma55LargeBand

@[expose] public section

set_option linter.style.whitespace false

/-!
# Hiary's cubic integrand is an Airy integral

This is the join between the `(5.27)` evaluator and the mid-band algorithm proper.

`cubicEMMain K j M x c`, the Euler–Maclaurin main term of the cubic weight, is

    ∫₀^K (y/K)^j e(cy³ + xy) dy  +  endpoint terms  +  Bernoulli derivative terms,

and its integral is exactly an `airyPhaseTerm` integral scaled by `K^{-j}`:

    (y/K)^j e(cy³ + xy) = airyPhaseTerm c 0 x 0 j y / K^j,

i.e. the `(5.27)` parameters are `η₄ = 0`, `η₃ = x`, `η₀ = 0`, on the window `[0, K]`.  Since
`airyApprox_bounded_sel` needs only `|η₄| ≤ H` and `B ≤ Δ`, taking `H = 0` and `Δ = K` evaluates it
at any accuracy, so the main term of `cubicEMMain` is computable to any `ε > 0` — the accuracy is
paid for in Taylor degrees, which is the ledger's business.

What this does *not* yet cover, and what the rest of the mid band still needs:

* the `2M` Bernoulli terms and the two endpoint terms of `cubicEMMain`.  These are closed-form
  derivatives of `(y/K)^j e(cy³ + xy)` at `0` and `K`, so they need an operation count and a
  rounding treatment, but no further analysis;
* `quadSumF`, the quadratic exponential sum in the decoupled integrand, which is the other band's
  evaluator (`PaperQuadAccuracy`);
* the assembly of the `x`-integral over `[u, v]`, for which `CubicIntervalAssembly` already has the
  partition error machinery.

Those three plus this bridge are what stand between `paperCubicSum` and `PaperCubicAccuracy`, which
is the last hypothesis of `midEvaluatorFamily_of_paper`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- **Hiary's cubic integrand as a scaled Airy integrand.** -/
theorem cubicIntegrand_eq_airy (K j : ℕ) (x c y : ℝ) :
    cubicIntegrand K j x c y = airyPhaseTerm c 0 x 0 j y / ((K : ℂ) ^ j) := by
  unfold cubicIntegrand airyPhaseTerm unitPhase
  have hz : (c : ℂ) * (y : ℂ) ^ 3 + ((0 : ℝ) : ℂ) * (y : ℂ) ^ 2 + (x : ℂ) * (y : ℂ) +
      ((0 : ℝ) : ℂ) = ((c * y ^ 3 + x * y : ℝ) : ℂ) := by
    push_cast
    ring
  rw [hz]
  have hy : (((y / (K : ℝ) : ℝ)) : ℂ) ^ j = (y : ℂ) ^ j / ((K : ℂ) ^ j) := by
    push_cast
    rw [div_pow]
  rw [hy]
  ring

/-- The integral of the cubic integrand over `[0, K]`, as a scaled Airy integral. -/
theorem cubicIntegrand_integral_eq_airy (K j : ℕ) (x c : ℝ) :
    (∫ y in (0:ℝ)..(K:ℝ), cubicIntegrand K j x c y) =
      (∫ y in (0:ℝ)..(K:ℝ), airyPhaseTerm c 0 x 0 j y) / ((K : ℂ) ^ j) := by
  have hcongr : (∫ y in (0:ℝ)..(K:ℝ), cubicIntegrand K j x c y) =
      ∫ y in (0:ℝ)..(K:ℝ), airyPhaseTerm c 0 x 0 j y / ((K : ℂ) ^ j) :=
    intervalIntegral.integral_congr (fun y _ => cubicIntegrand_eq_airy K j x c y)
  rw [hcongr]
  first
  | exact intervalIntegral.integral_div _
  | simp [intervalIntegral.integral_div]

/-- **The Euler–Maclaurin main integral is computable to any accuracy.**

The `(5.27)` evaluator at `η₄ = 0`, `η₃ = x`, `η₀ = 0` on `[0, K]`, rescaled by `K^{-j}`. -/
theorem cubicIntegrand_integral_approx (K j : ℕ) (x c ε : ℝ) (hK : 0 < K) (hε : 0 < ε) :
    ∃ v : ℂ, ‖(∫ y in (0:ℝ)..(K:ℝ), cubicIntegrand K j x c y) - v‖ ≤ ε := by
  have hKR : (0:ℝ) < (K:ℝ) := by exact_mod_cast hK
  have hKpow : (0:ℝ) < (K:ℝ) ^ j := pow_pos hKR j
  obtain ⟨w, hw⟩ := airyContract_of_bounded c 0 x 0 (ε * (K:ℝ) ^ j) j (by positivity)
    0 (K:ℝ) le_rfl hKR.le
  refine ⟨w / ((K : ℂ) ^ j), ?_⟩
  rw [cubicIntegrand_integral_eq_airy K j x c, div_sub_div_same]
  have hnorm : ‖((K : ℂ) ^ j)‖ = (K : ℝ) ^ j := by
    rw [norm_pow]
    congr 1
    first
    | exact Complex.norm_natCast K
    | exact Complex.norm_nat K
    | simp
  rw [norm_div, hnorm]
  first
  | rw [div_le_iff hKpow]
  | rw [div_le_iff₀ hKpow]
  exact hw

end ThreeTen
end DirichletDivisor
