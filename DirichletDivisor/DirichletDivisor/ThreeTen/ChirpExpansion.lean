module

public import DirichletDivisor.ThreeTen.ChirpModel

set_option linter.style.whitespace false

@[expose] public section

/-!
# The elementary stationary-phase expansion of the model chirp integral

This file replaces the Hörmander input (`StationaryPhaseInput.lean`) by an elementary,
fully proved expansion of `∫ G(v) e(−λv²) dv` on `ℝ` (`notes/3-10_stationary_phase_plan.md` §4).

**Peeling.**  Split `g = g(0) ψ₀ + v · q` with `ψ₀ = e^{−πv²}`.  The Gaussian part integrates
exactly (`integral_gauss_chirp`) and the `v · q` part integrates by parts
(`chirp_ibp`): `∫ v q e(−λv²) = (4πiλ)^{-1} ∫ q' e(−λv²)`.  Feeding `q'` back in and
iterating `K` times (`chirp_expansion`) gives

  `∫ g₀ e(−λv²) = (∑_{k<K} (4πiλ)^{-k} g_k(0)) · γ(λ) + (4πiλ)^{-K} ∫ g_K e(−λv²)`,

with `γ(λ) = (π/(π+2πλi))^{1/2}` and the remainder bounded by
`(4π|λ|)^{-K} ∫ |g_K|` (`chirp_remainder_le`).

**Hadamard division.**  `hadamard_sub` gives the explicit quotient used for `q`:
`φ(v) − φ(0) = v ∫₀¹ φ'(sv) ds`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory Filter Topology

/-- The exact Gaussian chirp value `γ(λ) = ∫ ψ₀ e(−λv²)`. -/
noncomputable def gammaChirp (lam : ℝ) : ℂ := ∫ v : ℝ, psi0 v * chirp lam v

/-- The step factor `(4πiλ)^{-1}`. -/
noncomputable def stepFactor (lam : ℝ) : ℂ := 1 / (4 * Real.pi * I * lam)

theorem norm_stepFactor (lam : ℝ) :
    ‖stepFactor lam‖ = 1 / (4 * Real.pi * |lam|) := by
  unfold stepFactor
  rw [norm_div, norm_one]
  congr 1
  rw [norm_mul, norm_mul, norm_mul, Complex.norm_I, mul_one, Complex.norm_real,
    Complex.norm_real, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos Real.pi_pos]
  norm_num

theorem norm_mul_chirp (f : ℝ → ℂ) (lam v : ℝ) : ‖f v * chirp lam v‖ = ‖f v‖ := by
  rw [norm_mul, norm_chirp, mul_one]

theorem integrable_mul_chirp {f : ℝ → ℂ} (hf : Integrable f) (lam : ℝ) :
    Integrable (fun v => f v * chirp lam v) := by
  refine Integrable.mono' hf.norm
    (hf.aestronglyMeasurable.mul (continuous_chirp lam).aestronglyMeasurable)
    (ae_of_all _ (fun v => ?_))
  rw [norm_mul_chirp]

/-- **One peeling step.**  If `g = g(0) ψ₀ + v q` with `q → 0` at `±∞`, then
`∫ g e(−λv²) = g(0) γ(λ) + (4πiλ)^{-1} ∫ q' e(−λv²)`. -/
theorem chirp_peel (lam : ℝ) (hlam : lam ≠ 0) (g q q' : ℝ → ℂ)
    (hsplit : ∀ v, g v = g 0 * psi0 v + (v : ℂ) * q v)
    (hq : ∀ v, HasDerivAt q (q' v) v)
    (hvq : Integrable (fun v : ℝ => (v : ℂ) * q v))
    (hq' : Integrable q')
    (htop : Tendsto q atTop (𝓝 0)) (hbot : Tendsto q atBot (𝓝 0)) :
    ∫ v : ℝ, g v * chirp lam v
      = g 0 * gammaChirp lam + stepFactor lam * ∫ v : ℝ, q' v * chirp lam v := by
  have hfun : (fun v : ℝ => g v * chirp lam v)
      = fun v : ℝ => g 0 * (psi0 v * chirp lam v) + (v : ℂ) * q v * chirp lam v := by
    funext v
    rw [hsplit v]
    ring
  have hA : Integrable (fun v : ℝ => g 0 * (psi0 v * chirp lam v)) :=
    (integrable_psi0_mul_chirp lam).const_mul (g 0)
  have hB : Integrable (fun v : ℝ => (v : ℂ) * q v * chirp lam v) :=
    integrable_mul_chirp hvq lam
  rw [hfun, integral_add hA hB, integral_const_mul,
    chirp_ibp lam hlam q q' hq hvq hq' htop hbot]
  rfl

/-- **The `K`-fold expansion.**  Given a peeling chain `g_{k} = g_k(0) ψ₀ + v q_k`,
`g_{k+1} = q_k'`, for every `K`
`∫ g₀ e(−λv²) = (∑_{k<K} s^k g_k(0)) γ(λ) + s^K ∫ g_K e(−λv²)` with `s = (4πiλ)^{-1}`. -/
theorem chirp_expansion (lam : ℝ) (hlam : lam ≠ 0) (g q q' : ℕ → ℝ → ℂ)
    (hsplit : ∀ k v, g k v = g k 0 * psi0 v + (v : ℂ) * q k v)
    (hq : ∀ k v, HasDerivAt (q k) (q' k v) v)
    (hnext : ∀ k, g (k + 1) = q' k)
    (hint : ∀ k, Integrable (g k))
    (hvq : ∀ k, Integrable (fun v : ℝ => (v : ℂ) * q k v))
    (htop : ∀ k, Tendsto (q k) atTop (𝓝 0)) (hbot : ∀ k, Tendsto (q k) atBot (𝓝 0))
    (K : ℕ) :
    ∫ v : ℝ, g 0 v * chirp lam v
      = (∑ k ∈ Finset.range K, stepFactor lam ^ k * g k 0) * gammaChirp lam
        + stepFactor lam ^ K * ∫ v : ℝ, g K v * chirp lam v := by
  induction K with
  | zero => simp
  | succ K ih =>
    have hstep := chirp_peel lam hlam (g K) (q K) (q' K) (hsplit K) (hq K) (hvq K)
      (by rw [← hnext K]; exact hint (K + 1)) (htop K) (hbot K)
    rw [← hnext K] at hstep
    rw [ih, hstep, Finset.sum_range_succ, pow_succ]
    ring

/-- **Remainder bound.**  `‖s^K ∫ g_K e(−λv²)‖ ≤ (4π|λ|)^{-K} ∫ ‖g_K‖`. -/
theorem chirp_remainder_le (lam : ℝ) (gK : ℝ → ℂ) (K : ℕ) :
    ‖stepFactor lam ^ K * ∫ v : ℝ, gK v * chirp lam v‖
      ≤ (1 / (4 * Real.pi * |lam|)) ^ K * ∫ v : ℝ, ‖gK v‖ := by
  rw [norm_mul, norm_pow, norm_stepFactor lam]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  calc ‖∫ v : ℝ, gK v * chirp lam v‖ ≤ ∫ v : ℝ, ‖gK v * chirp lam v‖ :=
        norm_integral_le_integral_norm _
    _ = ∫ v : ℝ, ‖gK v‖ := by
        congr 1
        funext v
        exact norm_mul_chirp gK lam v

/-- **Expansion with explicit error.**  The model chirp integral differs from its first `K`
stationary-phase terms by at most `(4π|λ|)^{-K} ∫ ‖g_K‖`. -/
theorem chirp_expansion_error (lam : ℝ) (hlam : lam ≠ 0) (g q q' : ℕ → ℝ → ℂ)
    (hsplit : ∀ k v, g k v = g k 0 * psi0 v + (v : ℂ) * q k v)
    (hq : ∀ k v, HasDerivAt (q k) (q' k v) v)
    (hnext : ∀ k, g (k + 1) = q' k)
    (hint : ∀ k, Integrable (g k))
    (hvq : ∀ k, Integrable (fun v : ℝ => (v : ℂ) * q k v))
    (htop : ∀ k, Tendsto (q k) atTop (𝓝 0)) (hbot : ∀ k, Tendsto (q k) atBot (𝓝 0))
    (K : ℕ) :
    ‖(∫ v : ℝ, g 0 v * chirp lam v)
        - (∑ k ∈ Finset.range K, stepFactor lam ^ k * g k 0) * gammaChirp lam‖
      ≤ (1 / (4 * Real.pi * |lam|)) ^ K * ∫ v : ℝ, ‖g K v‖ := by
  rw [chirp_expansion lam hlam g q q' hsplit hq hnext hint hvq htop hbot K, add_sub_cancel_left]
  exact chirp_remainder_le lam (g K) K

/-- **Hadamard division.**  `φ(v) − φ(0) = v ∫₀¹ φ'(sv) ds` for `C¹` `φ`. -/
theorem hadamard_sub (φ φ' : ℝ → ℂ) (hφ : ∀ v, HasDerivAt φ (φ' v) v)
    (hφ' : Continuous φ') (v : ℝ) :
    φ v - φ 0 = (v : ℂ) * ∫ s in (0 : ℝ)..1, φ' (s * v) := by
  have h1 := intervalIntegral.smul_integral_comp_mul_right (f := φ') (c := v) (a := 0) (b := 1)
  rw [zero_mul, one_mul] at h1
  rw [← Complex.real_smul, h1,
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hφ x) (hφ'.intervalIntegrable _ _)]

end ThreeTen
end DirichletDivisor
