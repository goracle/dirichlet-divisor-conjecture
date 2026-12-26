module

public import DirichletDivisor.ThreeTen.HadamardChain

set_option linter.style.whitespace false

@[expose] public section

/-!
# Finite-interval chirp expansion (WP-B4, steps 1–2)

Formalizes `notes/old_notes/3-10_incomplete_chirp_expansion.md` §1–§2.  No compact cutoff, no Gaussian
reference: for a derivative tower `G` (amplitude and its derivatives) and `E = chirp lam`,

* `qF G = hadQ 0 (G 1)` is the divided difference `(f − f(0))/v`, with
  `G 0 v = G 0 0 + v · qF G v` (`tower_split_F`) and `(qF G)' = nextF G 0` (`hasDerivAt_qF`);
* **one step** (`finite_chirp_peel`), exact on every `[a, b]`:
  `∫_a^b f E = f(0) Φ(a,b) − s [q E]_a^b + s ∫_a^b q' E`,  `s = (4πiλ)⁻¹`,
  `Φ(a,b) = finitePhi lam a b = ∫_a^b E`;
* **`K` steps** (`finite_chirp_expansion`), with `chainF G j` the `j`-th peeled tower
  (`chainF G (j+1) = nextF (chainF G j)`): equation (2.1) of the note;
* **remainder** (`norm_finite_remainder_le`, `norm_finite_remainder_le_L1`):
  `‖s^K ∫_a^b g_K E‖ ≤ (4π|λ|)^{-K} ∫ ‖g_K‖`.

The `L¹` control of `g_K = chainF G K 0` via `G^{(2K)}` is in `FiniteChirpL1.lean`; the closed
form of the saddle coefficients `g_j(0) = G^{(2j)}(0)/(2^j j!)` is in `FiniteChirpCoeff.lean`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory Filter Topology

/-! ## Definitions -/

/-- The incomplete Fresnel factor `Φ_λ(a,b) = ∫_a^b e(−λv²) dv`. -/
noncomputable def finitePhi (lam a b : ℝ) : ℂ := ∫ v in a..b, chirp lam v

/-- The divided difference `q = (f − f(0))/v` of the tower `G`, as `hadQ 0 (G 1)`. -/
noncomputable def qF (G : ℕ → ℝ → ℂ) : ℝ → ℂ := hadQ 0 (G 1)

/-- The tower of `(qF G)'`: `k ↦ hadQ (1+k) (G (2+k))`. -/
noncomputable def nextF (G : ℕ → ℝ → ℂ) (k : ℕ) : ℝ → ℂ := hadQ (1 + k) (G (2 + k))

/-- `chainF G n` is the `n`-th peeled tower (no Gaussian reference subtracted). -/
noncomputable def chainF (G : ℕ → ℝ → ℂ) : ℕ → ℕ → ℝ → ℂ
  | 0 => G
  | n + 1 => nextF (chainF G n)

/-- The derivative of `v ↦ qF G v · chirp lam v`. -/
noncomputable def dQE (lam : ℝ) (G : ℕ → ℝ → ℂ) (v : ℝ) : ℂ :=
  nextF G 0 v * chirp lam v
    + qF G v * (chirp lam v * (-4 * Real.pi * I * lam * (v : ℂ)))

/-! ## The peeled towers -/

theorem isTower_nextF {G : ℕ → ℝ → ℂ} (hG : IsTower G) : IsTower (nextF G) :=
  (hG.shift 2).hadQ 1

theorem isTower_chainF {G : ℕ → ℝ → ℂ} (hG : IsTower G) (n : ℕ) : IsTower (chainF G n) := by
  induction n with
  | zero => exact hG
  | succ n ih => exact isTower_nextF ih

/-- `(qF G)' = nextF G 0`. -/
theorem hasDerivAt_qF {G : ℕ → ℝ → ℂ} (hG : IsTower G) (v : ℝ) :
    HasDerivAt (qF G) (nextF G 0 v) v :=
  hasDerivAt_hadQ 0 (G 1) (G 2) (hG 1) (hG.continuous 2) v

theorem continuous_qF {G : ℕ → ℝ → ℂ} (hG : IsTower G) : Continuous (qF G) :=
  continuous_iff_continuousAt.mpr fun v => (hasDerivAt_qF hG v).continuousAt

/-- **Peeling identity (no reference function).**  `G 0 v = G 0 0 + v · qF G v`. -/
theorem tower_split_F {G : ℕ → ℝ → ℂ} (hG : IsTower G) (v : ℝ) :
    G 0 v = G 0 0 + (v : ℂ) * qF G v := by
  have h := hadamard_hadQ (G 0) (G 1) (hG 0) (hG.continuous 1) v
  unfold qF
  linear_combination h

theorem continuous_dQE (lam : ℝ) {G : ℕ → ℝ → ℂ} (hG : IsTower G) :
    Continuous (dQE lam G) := by
  have h1 : Continuous (nextF G 0) := (isTower_nextF hG).continuous 0
  have h2 : Continuous (qF G) := continuous_qF hG
  have h3 : Continuous (chirp lam) := continuous_chirp lam
  first
    | exact (h1.mul h3).add (h2.mul (h3.mul (continuous_const.mul Complex.continuous_ofReal)))
    | (unfold dQE; fun_prop)

theorem hasDerivAt_qE (lam : ℝ) {G : ℕ → ℝ → ℂ} (hG : IsTower G) (v : ℝ) :
    HasDerivAt (fun w : ℝ => qF G w * chirp lam w) (dQE lam G v) v :=
  (hasDerivAt_qF hG v).mul (hasDerivAt_chirp lam v)

/-! ## One step on a finite interval -/

/-- **One exact peeling step on `[a, b]`** (equation (1.1) of the note), valid for every
`a, b : ℝ` — the saddle may lie anywhere relative to the interval:
`∫_a^b f E = f(0) Φ(a,b) − s [q E]_a^b + s ∫_a^b q' E`. -/
theorem finite_chirp_peel (lam : ℝ) (hlam : lam ≠ 0) (G : ℕ → ℝ → ℂ) (hG : IsTower G)
    (a b : ℝ) :
    ∫ v in a..b, G 0 v * chirp lam v
      = G 0 0 * finitePhi lam a b
        - stepFactor lam * (qF G b * chirp lam b - qF G a * chirp lam a)
        + stepFactor lam * ∫ v in a..b, nextF G 0 v * chirp lam v := by
  have hπ : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
  have hlamc : (lam : ℂ) ≠ 0 := by exact_mod_cast hlam
  have hne : (4 * (Real.pi : ℂ) * I * (lam : ℂ)) ≠ 0 := by
    simp [hπ, hlamc, Complex.I_ne_zero]
  have hs : stepFactor lam * (4 * (Real.pi : ℂ) * I * (lam : ℂ)) = 1 := by
    unfold stepFactor
    exact one_div_mul_cancel hne
  have hEc : Continuous (chirp lam) := continuous_chirp lam
  have hNc : Continuous (nextF G 0) := (isTower_nextF hG).continuous 0
  have hDc : Continuous (dQE lam G) := continuous_dQE lam hG
  -- pointwise identity: `f E = f(0) E + s q' E − s (qE)'`
  have hpt : ∀ v : ℝ, G 0 v * chirp lam v
      = G 0 0 * chirp lam v + stepFactor lam * (nextF G 0 v * chirp lam v)
        - stepFactor lam * dQE lam G v := by
    intro v
    rw [tower_split_F hG v]
    unfold dQE
    linear_combination (-(qF G v * chirp lam v * (v : ℂ))) * hs
  have h1 : IntervalIntegrable (fun v : ℝ => G 0 0 * chirp lam v) volume a b :=
    Continuous.intervalIntegrable (by fun_prop) a b
  have h2 : IntervalIntegrable (fun v : ℝ => stepFactor lam * (nextF G 0 v * chirp lam v))
      volume a b :=
    Continuous.intervalIntegrable (by fun_prop) a b
  have h3 : IntervalIntegrable (fun v : ℝ => stepFactor lam * dQE lam G v) volume a b :=
    Continuous.intervalIntegrable (by fun_prop) a b
  have h12 : IntervalIntegrable
      (fun v : ℝ => G 0 0 * chirp lam v + stepFactor lam * (nextF G 0 v * chirp lam v))
      volume a b :=
    Continuous.intervalIntegrable (by fun_prop) a b
  have hFTC : ∫ v in a..b, dQE lam G v = qF G b * chirp lam b - qF G a * chirp lam a :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun v _ => hasDerivAt_qE lam hG v)
      (hDc.intervalIntegrable a b)
  calc ∫ v in a..b, G 0 v * chirp lam v
      = ∫ v in a..b, (G 0 0 * chirp lam v + stepFactor lam * (nextF G 0 v * chirp lam v)
          - stepFactor lam * dQE lam G v) :=
        intervalIntegral.integral_congr (fun v _ => hpt v)
    _ = (∫ v in a..b, (G 0 0 * chirp lam v
          + stepFactor lam * (nextF G 0 v * chirp lam v)))
          - ∫ v in a..b, stepFactor lam * dQE lam G v :=
        intervalIntegral.integral_sub h12 h3
    _ = ((∫ v in a..b, G 0 0 * chirp lam v)
          + ∫ v in a..b, stepFactor lam * (nextF G 0 v * chirp lam v))
          - ∫ v in a..b, stepFactor lam * dQE lam G v := by
        rw [intervalIntegral.integral_add h1 h2]
    _ = G 0 0 * finitePhi lam a b
        - stepFactor lam * (qF G b * chirp lam b - qF G a * chirp lam a)
        + stepFactor lam * ∫ v in a..b, nextF G 0 v * chirp lam v := by
        rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
          intervalIntegral.integral_const_mul, hFTC]
        unfold finitePhi
        ring

/-! ## The `K`-fold expansion -/

/-- **The `K`-fold finite-interval expansion** (equation (2.1) of the note), exact for every
`a, b`.  With `s = stepFactor lam`, `g_j = chainF G j 0`, `q_j = qF (chainF G j)`:

`∫_a^b g₀ E = Φ(a,b) ∑_{j<K} s^j g_j(0) − ∑_{j<K} s^{j+1} (q_j E |_a^b) + s^K ∫_a^b g_K E`. -/
theorem finite_chirp_expansion (lam : ℝ) (hlam : lam ≠ 0) (G : ℕ → ℝ → ℂ) (hG : IsTower G)
    (a b : ℝ) (K : ℕ) :
    ∫ v in a..b, G 0 v * chirp lam v
      = finitePhi lam a b * (∑ j ∈ Finset.range K, stepFactor lam ^ j * chainF G j 0 0)
        - ∑ j ∈ Finset.range K, stepFactor lam ^ (j + 1) *
            (qF (chainF G j) b * chirp lam b - qF (chainF G j) a * chirp lam a)
        + stepFactor lam ^ K * ∫ v in a..b, chainF G K 0 v * chirp lam v := by
  induction K with
  | zero =>
    first
      | (simp [chainF]; done)
      | (simp; rfl)
  | succ K ih =>
    have hpeel := finite_chirp_peel lam hlam (chainF G K) (isTower_chainF hG K) a b
    have hc : chainF G (K + 1) = nextF (chainF G K) := rfl
    rw [ih, hpeel, hc]
    simp only [Finset.sum_range_succ]
    ring

/-! ## Remainder -/

/-- `‖s^K ∫_a^b g_K E‖ ≤ (4π|λ|)^{-K} ∫_a^b ‖g_K‖`. -/
theorem norm_finite_remainder_le (lam : ℝ) (G : ℕ → ℝ → ℂ) (K : ℕ) {a b : ℝ} (hab : a ≤ b) :
    ‖stepFactor lam ^ K * ∫ v in a..b, chainF G K 0 v * chirp lam v‖
      ≤ (1 / (4 * Real.pi * |lam|)) ^ K * ∫ v in a..b, ‖chainF G K 0 v‖ := by
  rw [norm_mul, norm_pow, norm_stepFactor lam]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  calc ‖∫ v in a..b, chainF G K 0 v * chirp lam v‖
      ≤ ∫ v in a..b, ‖chainF G K 0 v * chirp lam v‖ :=
        intervalIntegral.norm_integral_le_integral_norm hab
    _ = ∫ v in a..b, ‖chainF G K 0 v‖ := by
        congr 1
        funext v
        exact norm_mul_chirp (chainF G K 0) lam v

/-- Whole-line version: if `g_K` is integrable, the remainder on any `[a, b]` is at most
`(4π|λ|)^{-K} ∫_ℝ ‖g_K‖`. -/
theorem norm_finite_remainder_le_L1 (lam : ℝ) (G : ℕ → ℝ → ℂ) (K : ℕ)
    (hi : Integrable (chainF G K 0)) {a b : ℝ} (hab : a ≤ b) :
    ‖stepFactor lam ^ K * ∫ v in a..b, chainF G K 0 v * chirp lam v‖
      ≤ (1 / (4 * Real.pi * |lam|)) ^ K * ∫ v : ℝ, ‖chainF G K 0 v‖ := by
  refine (norm_finite_remainder_le lam G K hab).trans
    (mul_le_mul_of_nonneg_left ?_ (by positivity))
  rw [intervalIntegral.integral_of_le hab]
  exact setIntegral_le_integral hi.norm (Filter.Eventually.of_forall fun v => norm_nonneg _)

end ThreeTen
end DirichletDivisor
