module

public import DirichletDivisor.FrequencyLocalized.QuadWindowEvaluate
public import DirichletDivisor.FrequencyLocalized.QuadFresnel

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma 5.5 for `β ≥ L`: windows and the stationary range

`quadWindow_pos_approx` evaluates a window `[a, d]` that contains *both* transition points
`α/θ` and `(α - 2βw)/θ` with margin `g`.  The margin is produced by the reduction itself, so the
window hypotheses are conditions on `α` relative to `[0, θK]`, not a tiling to be chosen: taking
`a = 0`, `d = K` works exactly when `2βw + g ≤ α` and `α + g ≤ θK`, which is the stationary range.

This file sets up the pieces the range analysis needs:

* `approx_of_norm_le` — a bound *is* an approximation, with `v = 0`;
* `quadOuterLin_window_le` — the uniform `4/√β` bound on an arbitrary window, which is what covers
  a short window where a transition point sits too close to an endpoint for the reduction to apply;
* `lemma55_large_beta_pos` — the stationary range, `a = 0` and `d = K` discharged.

The uniform bound is only useful on a *short* window: over all of `[0, K]` it is `K^{j+1}·4/√β`,
which is no better than trivial.  That is why the edge cases have to be cut out as windows of length
`O(g/θ)` rather than absorbed into one bound.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- A bound is an approximation: take `v = 0`. -/
theorem approx_of_norm_le (f : ℝ → ℂ) (a b e : ℝ) (h : ‖∫ y in a..b, f y‖ ≤ e) :
    ∃ v : ℂ, ‖(∫ y in a..b, f y) - v‖ ≤ e := by
  refine ⟨0, ?_⟩
  simpa using h

/-- `|y| ≤ max |a| |b|` on `[a, b]`. -/
theorem abs_le_max_abs_endpoints (a b y : ℝ) (h1 : a ≤ y) (h2 : y ≤ b) :
    |y| ≤ max |a| |b| := by
  rcases lt_or_ge y 0 with h | h
  · have hane : a ≤ 0 := by linarith
    have hstep : -y ≤ |a| := by
      rw [abs_of_nonpos hane]
      linarith
    rw [abs_of_neg h]
    exact le_trans hstep (le_max_left _ _)
  · have hstep : y ≤ |b| := le_trans h2 (le_abs_self b)
    rw [abs_of_nonneg h]
    exact le_trans hstep (le_max_right _ _)

/-- The large-`β` integrand, pointwise: the cubic phase has modulus one and the inner Fresnel
integral is `4/√β` on any interval. -/
theorem quadOuterTermLin_zero_norm_le (η : ℝ) (α β θ c w Y y : ℝ) (j : ℕ) (hβ : 0 < β)
    (hy0 : 0 ≤ y) (hy : y ≤ Y) :
    ‖quadOuterTermLin η α β θ c w j y‖ ≤ Y ^ j * (4 / Real.sqrt β) := by
  unfold quadOuterTermLin
  have hz : (c : ℂ) * (y : ℂ) ^ 3 + ((η : ℝ) : ℂ) * (y : ℂ) = ((c * y ^ 3 + η * y : ℝ) : ℂ) := by
    push_cast
    ring
  rw [hz]
  have hexp : ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c * y ^ 3 + η * y : ℝ) : ℂ))‖ = 1 :=
    phase_norm_one (c * y ^ 3 + η * y)
  have hinner : ‖∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)‖ ≤ 4 / Real.sqrt β :=
    quad_uniform_interval_le (α - θ * y) β 0 w hβ
  rw [norm_mul, norm_mul, hexp, mul_one, norm_pow, Complex.norm_real, Real.norm_eq_abs,
    abs_of_nonneg hy0]
  exact mul_le_mul (pow_le_pow_left₀ hy0 hy j) hinner (norm_nonneg _)
    (pow_nonneg (le_trans hy0 hy) j)

/-- **Uniform bound on one window.**  Short windows only: the factor `(b - a)` is what makes this
useful, so it covers an endpoint-adjacent window of length `O(g/θ)` and nothing wider. -/
theorem quadOuterLin_window_le (η : ℝ) (α β θ c w a b : ℝ) (j : ℕ) (hβ : 0 < β)
    (ha : 0 ≤ a) (hab : a ≤ b) :
    ‖∫ y in a..b, quadOuterTermLin η α β θ c w j y‖ ≤
      b ^ j * (4 / Real.sqrt β) * (b - a) := by
  have hB : ∀ y ∈ Set.uIoc a b,
      ‖quadOuterTermLin η α β θ c w j y‖ ≤ b ^ j * (4 / Real.sqrt β) := by
    intro y hy
    rw [Set.uIoc_of_le hab] at hy
    obtain ⟨hy1, hy2⟩ := hy
    exact quadOuterTermLin_zero_norm_le η α β θ c w b y j hβ (by linarith) hy2
  have hmain := intervalIntegral.norm_integral_le_of_norm_le_const hB
  rw [abs_of_nonneg (by linarith : (0 : ℝ) ≤ b - a)] at hmain
  exact hmain

/-- Approximation form of the window bound. -/
theorem quadOuterLin_window_approx (η : ℝ) (α β θ c w a b : ℝ) (j : ℕ) (hβ : 0 < β)
    (ha : 0 ≤ a) (hab : a ≤ b) :
    ∃ v : ℂ, ‖(∫ y in a..b, quadOuterTermLin η α β θ c w j y) - v‖ ≤
      b ^ j * (4 / Real.sqrt β) * (b - a) :=
  approx_of_norm_le _ a b _ (quadOuterLin_window_le η α β θ c w a b j hβ ha hab)

/-! ## The stationary range -/

/-- **Lemma 5.5 for `β ≥ L` on the whole range, when both transition points are interior.**

`2βw + g ≤ α` and `α + g ≤ θK` are exactly what the window reduction needs at `a = 0`, `d = K`:
the first puts both transition points at distance `≥ g/θ` above `0`, the second puts both at
distance `≥ g/θ` below `K`.  Note the second condition is stated for the larger transition point
`α/θ` and the first for the smaller `(α - 2βw)/θ`, so each implies its counterpart for the other
point. -/
theorem lemma55_large_beta_pos (η : ℝ) (α β θ c K w ε εA : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hw : 0 ≤ w) (hε : 0 < ε) (hθ : 0 < θ) (h4 : 4 * Real.sqrt β ≤ K * |θ|)
    (hcond : 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β * |θ|))
    (hεA : 0 ≤ εA)
    (hA1 : ∀ a b : ℝ, 0 ≤ a → a ≤ b → b ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      ((η + -(α * θ) / (2 * β))) (α ^ 2 / (4 * β)) j a b εA)
    (hA2 : ∀ a b : ℝ, 0 ≤ a → a ≤ b → b ≤ K → AiryApprox c (θ ^ 2 / (4 * β))
      (((η - θ * w) + -((α - 2 * β * w) * θ) / (2 * β)))
      ((α - 2 * β * w) ^ 2 / (4 * β)) j a b εA) :
    ∃ g : ℝ, 0 < g ∧
      (2 * β * w + g ≤ α → α + g ≤ θ * K →
        ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K, quadOuterTermLin η α β θ c w j y) - v‖ ≤
          2 * (ε / K ^ 2) + 4 * ‖fresnelInf β‖ * εA) := by
  obtain ⟨g, hg, _, hmain⟩ := quadWindow_pos_approx η α β θ c K w ε εA j hβ hK hε hθ h4 hcond
    hεA hA1 hA2
  refine ⟨g, hg, ?_⟩
  intro hlow hhigh
  have hβw : 0 ≤ 2 * β * w := mul_nonneg (mul_nonneg (by norm_num) hβ.le) hw
  -- `0 ≤ (α - g)/θ`
  have h2 : (0:ℝ) ≤ (α - g) / θ := div_nonneg (by linarith) hθ.le
  -- `(α + g)/θ ≤ K`
  have h3 : (α + g) / θ ≤ K := by
    first
    | rw [div_le_iff hθ]
    | rw [div_le_iff₀ hθ]
    linarith
  -- `0 ≤ ((α - 2βw) - g)/θ`
  have h4' : (0:ℝ) ≤ ((α - 2 * β * w) - g) / θ := div_nonneg (by linarith) hθ.le
  -- `((α - 2βw) + g)/θ ≤ K`
  have h5 : ((α - 2 * β * w) + g) / θ ≤ K := by
    first
    | rw [div_le_iff hθ]
    | rw [div_le_iff₀ hθ]
    linarith
  exact hmain 0 K le_rfl h2 h3 h4' h5 le_rfl

end ThreeTen
end DirichletDivisor
