module

public import DirichletDivisor.ThreeTen.HadamardChain

set_option linter.style.whitespace false

@[expose] public section

/-!
# `L¹` control of Hadamard quotients; the unconditional model chirp expansion

* `integrable_hadQ`, `integral_norm_hadQ_le` : for `j = i + 1 ≥ 1`,
  `∫_ℝ |hadQ j f| ≤ j⁻¹ ∫_ℝ |f|`  (Fubini on `ℝ × (0,1]` and the substitution `u = s v`).
* `psiT_eq_gaussT`, `integrable_psiT` : `ψ₀^{(k)} = P_k(v) e^{−πv²}` with explicit real
  polynomials `P_{k+1} = P_k' − 2π X P_k`, so every derivative of the Gaussian is integrable.
* `vq_eq`, `qOf_tendsto_atTop/atBot` : `v · q = φ` and `q = φ / v → 0`.
* `chain_expansion_L1` : for a smooth amplitude whose derivatives are all integrable, the
  `K`-term expansion of `∫ G e(−λv²)` holds with **no further hypotheses**, and
  `chain_expansion_L1_error` bounds the error by `(4π|λ|)^{-K} ∫ |g_K|`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory Filter Topology

/-! ## The `L¹` bound for `hadQ` -/

theorem integral_norm_scaled (i : ℕ) (f : ℝ → ℂ) {s : ℝ} (hs : 0 < s) :
    ∫ v : ℝ, ‖(s : ℂ) ^ (i + 1) * f (s * v)‖ = s ^ i * ∫ y : ℝ, ‖f y‖ := by
  have h1 : (fun v : ℝ => ‖(s : ℂ) ^ (i + 1) * f (s * v)‖)
      = fun v : ℝ => s ^ (i + 1) * ‖f (s * v)‖ := by
    funext v
    rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hs]
  rw [h1, integral_const_mul,
    show (∫ v : ℝ, ‖f (s * v)‖) = |s⁻¹| • ∫ y : ℝ, ‖f y‖ from
      Measure.integral_comp_mul_left (fun y => ‖f y‖) s,
    smul_eq_mul, abs_of_pos (inv_pos.mpr hs), pow_succ, mul_assoc, ← mul_assoc s,
    mul_inv_cancel₀ hs.ne', one_mul]

/-- The Fubini kernel `(v, s) ↦ s^{i+1} f(sv)` on `ℝ × (0, 1]`. -/
theorem integrable_hadQ_kernel (i : ℕ) {f : ℝ → ℂ} (hf : Continuous f) (hfi : Integrable f) :
    Integrable (fun p : ℝ × ℝ => (p.2 : ℂ) ^ (i + 1) * f (p.2 * p.1))
      ((volume : Measure ℝ).prod ((volume : Measure ℝ).restrict (Set.Ioc (0 : ℝ) 1))) := by
  have hcont : Continuous (fun p : ℝ × ℝ => (p.2 : ℂ) ^ (i + 1) * f (p.2 * p.1)) :=
    ((Complex.continuous_ofReal.comp continuous_snd).pow (i + 1)).mul
      (hf.comp (continuous_snd.mul continuous_fst))
  rw [integrable_prod_iff' hcont.aestronglyMeasurable]
  refine ⟨?_, ?_⟩
  · filter_upwards [ae_restrict_mem measurableSet_Ioc] with s hs
    exact (hfi.comp_mul_left' hs.1.ne').const_mul ((s : ℂ) ^ (i + 1))
  · refine Integrable.congr (f := fun s : ℝ => s ^ i * ∫ y : ℝ, ‖f y‖) ?_ ?_
    · exact ((continuous_pow i).mul continuous_const).integrableOn_Ioc
    · filter_upwards [ae_restrict_mem measurableSet_Ioc] with s hs
      exact (integral_norm_scaled i f hs.1).symm

theorem hadQ_eq_kernel (i : ℕ) (f : ℝ → ℂ) (v : ℝ) :
    hadQ (i + 1) f v
      = ∫ s, (s : ℂ) ^ (i + 1) * f (s * v)
          ∂((volume : Measure ℝ).restrict (Set.Ioc (0 : ℝ) 1)) := by
  unfold hadQ
  exact intervalIntegral.integral_of_le zero_le_one

theorem integrable_hadQ (i : ℕ) {f : ℝ → ℂ} (hf : Continuous f) (hfi : Integrable f) :
    Integrable (hadQ (i + 1) f) := by
  have h := (integrable_hadQ_kernel i hf hfi).integral_prod_left
  refine h.congr (ae_of_all _ (fun v => ?_))
  exact (hadQ_eq_kernel i f v).symm

/-- **`L¹` bound.**  `∫ |hadQ (i+1) f| ≤ (i+1)⁻¹ ∫ |f|`. -/
theorem integral_norm_hadQ_le (i : ℕ) {f : ℝ → ℂ} (hf : Continuous f) (hfi : Integrable f) :
    ∫ v : ℝ, ‖hadQ (i + 1) f v‖ ≤ (1 / ((i : ℝ) + 1)) * ∫ y : ℝ, ‖f y‖ := by
  have hkn := (integrable_hadQ_kernel i hf hfi).norm
  calc ∫ v : ℝ, ‖hadQ (i + 1) f v‖
      ≤ ∫ v : ℝ, ∫ s, ‖(s : ℂ) ^ (i + 1) * f (s * v)‖
          ∂((volume : Measure ℝ).restrict (Set.Ioc (0 : ℝ) 1)) := by
        refine integral_mono (integrable_hadQ i hf hfi).norm hkn.integral_prod_left (fun v => ?_)
        show ‖hadQ (i + 1) f v‖ ≤ ∫ s, ‖(s : ℂ) ^ (i + 1) * f (s * v)‖
          ∂((volume : Measure ℝ).restrict (Set.Ioc (0 : ℝ) 1))
        rw [hadQ_eq_kernel]
        exact norm_integral_le_integral_norm _
    _ = ∫ s, ∫ v : ℝ, ‖(s : ℂ) ^ (i + 1) * f (s * v)‖
          ∂((volume : Measure ℝ).restrict (Set.Ioc (0 : ℝ) 1)) :=
        integral_integral_swap (f := fun v s => ‖(s : ℂ) ^ (i + 1) * f (s * v)‖) hkn
    _ = ∫ s, s ^ i * ∫ y : ℝ, ‖f y‖
          ∂((volume : Measure ℝ).restrict (Set.Ioc (0 : ℝ) 1)) := by
        refine integral_congr_ae ?_
        filter_upwards [ae_restrict_mem measurableSet_Ioc] with s hs
        exact integral_norm_scaled i f hs.1
    _ = (1 / ((i : ℝ) + 1)) * ∫ y : ℝ, ‖f y‖ := by
        rw [integral_mul_const, ← intervalIntegral.integral_of_le (zero_le_one : (0 : ℝ) ≤ 1),
          integral_pow]
        simp

/-! ## Derivatives of the Gaussian are integrable -/

theorem integrable_pow_mul_gauss (n : ℕ) :
    Integrable fun x : ℝ => x ^ n * Real.exp (-Real.pi * x ^ 2) := by
  have h := integrable_rpow_mul_exp_neg_mul_sq Real.pi_pos (s := (n : ℝ))
    (by linarith [(n.cast_nonneg : (0 : ℝ) ≤ n)])
  simpa only [Real.rpow_natCast] using h

theorem integrable_poly_gauss (p : Polynomial ℝ) :
    Integrable fun v : ℝ => p.eval v * Real.exp (-Real.pi * v ^ 2) := by
  have h : (fun v : ℝ => p.eval v * Real.exp (-Real.pi * v ^ 2))
      = fun v : ℝ => ∑ i ∈ Finset.range (p.natDegree + 1),
          p.coeff i * (v ^ i * Real.exp (-Real.pi * v ^ 2)) := by
    funext v
    rw [Polynomial.eval_eq_sum_range, Finset.sum_mul]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  rw [h]
  exact integrable_finsetSum _
    (f := fun i v => p.coeff i * (v ^ i * Real.exp (-Real.pi * v ^ 2)))
    (fun i _ => (integrable_pow_mul_gauss i).const_mul _)

/-- `P_0 = 1`, `P_{k+1} = P_k' − 2π X P_k`. -/
noncomputable def gaussPoly : ℕ → Polynomial ℝ
  | 0 => 1
  | k + 1 => Polynomial.derivative (gaussPoly k)
      - Polynomial.C (2 * Real.pi) * Polynomial.X * gaussPoly k

/-- Real form `P_k(v) e^{−πv²}`. -/
noncomputable def gaussR (k : ℕ) (v : ℝ) : ℝ := (gaussPoly k).eval v * Real.exp (-Real.pi * v ^ 2)

/-- Complex form. -/
noncomputable def gaussT (k : ℕ) (v : ℝ) : ℂ := (gaussR k v : ℂ)

theorem hasDerivAt_gaussR (k : ℕ) (v : ℝ) : HasDerivAt (gaussR k) (gaussR (k + 1) v) v := by
  have hp := (gaussPoly k).hasDerivAt v
  have he : HasDerivAt (fun x : ℝ => Real.exp (-Real.pi * x ^ 2))
      (Real.exp (-Real.pi * v ^ 2) * (-Real.pi * ((2 : ℕ) * v ^ (2 - 1)))) v :=
    ((hasDerivAt_pow 2 v).const_mul (-Real.pi)).exp
  have h := hp.mul he
  show HasDerivAt (fun x : ℝ => (gaussPoly k).eval x * Real.exp (-Real.pi * x ^ 2))
    ((gaussPoly (k + 1)).eval v * Real.exp (-Real.pi * v ^ 2)) v
  convert h using 1
  simp only [gaussPoly, Polynomial.eval_sub, Polynomial.eval_mul, Polynomial.eval_C,
    Polynomial.eval_X]
  all_goals first
    | ring
    | (norm_num; ring)
    | (push_cast; ring)
    | norm_num

theorem isTower_gaussT : IsTower gaussT := fun k v => (hasDerivAt_gaussR k v).ofReal_comp

theorem gaussT_zero : gaussT 0 = psi0 := by
  funext v
  simp only [gaussT, gaussR, gaussPoly, Polynomial.eval_one, one_mul, psi0]
  rw [Complex.ofReal_exp]
  congr 1
  first
    | (push_cast; ring)
    | push_cast
    | norm_num

/-- Two towers with the same bottom level coincide. -/
theorem IsTower.eq_of_zero {d e : ℕ → ℝ → ℂ} (hd : IsTower d) (he : IsTower e)
    (h0 : d 0 = e 0) (k : ℕ) : d k = e k := by
  induction k with
  | zero => exact h0
  | succ k ih =>
    funext y
    rw [← (hd k y).deriv, ← (he k y).deriv, ih]

theorem psiT_eq_gaussT (k : ℕ) : psiT k = gaussT k :=
  isTower_psiT.eq_of_zero isTower_gaussT (by rw [psiT_zero, gaussT_zero]) k

theorem integrable_psiT (k : ℕ) : Integrable (psiT k) := by
  rw [psiT_eq_gaussT]
  exact (integrable_poly_gauss (gaussPoly k)).ofReal

/-! ## The chain stays integrable -/

theorem integrable_phiT {G : ℕ → ℝ → ℂ} (hi : ∀ k, Integrable (G k)) (k : ℕ) :
    Integrable (phiT G k) := by
  have h := (hi k).sub ((integrable_psiT k).const_mul (G 0 0))
  exact h

theorem integrable_nextT {G : ℕ → ℝ → ℂ} (hG : IsTower G) (hi : ∀ k, Integrable (G k))
    (k : ℕ) : Integrable (nextT G k) := by
  unfold nextT
  rw [Nat.add_comm 1 k]
  exact integrable_hadQ k ((isTower_phiT hG).continuous (2 + k)) (integrable_phiT hi (2 + k))

theorem integrable_chainT {G : ℕ → ℝ → ℂ} (hG : IsTower G) (hi : ∀ k, Integrable (G k))
    (n : ℕ) : ∀ k, Integrable (chainT G n k) := by
  induction n with
  | zero => exact hi
  | succ n ih => exact integrable_nextT (isTower_chainT hG n) ih

/-! ## Decay of the quotients -/

/-- `v · q(v) = φ(v)`. -/
theorem vq_eq {G : ℕ → ℝ → ℂ} (hG : IsTower G) (v : ℝ) : (v : ℂ) * qOf G v = phiT G 0 v := by
  have h := tower_split hG v
  simp only [phiT, psiT_zero]
  linear_combination -h

theorem IsTower.tendsto_atTop {d : ℕ → ℝ → ℂ} (hd : IsTower d) (hi : ∀ k, Integrable (d k))
    (k : ℕ) : Tendsto (d k) atTop (𝓝 0) :=
  tendsto_zero_of_hasDerivAt_of_integrableOn_Ioi (a := 0) (fun x _ => hd k x)
    (hi (k + 1)).integrableOn (hi k).integrableOn

theorem IsTower.tendsto_atBot {d : ℕ → ℝ → ℂ} (hd : IsTower d) (hi : ∀ k, Integrable (d k))
    (k : ℕ) : Tendsto (d k) atBot (𝓝 0) :=
  tendsto_zero_of_hasDerivAt_of_integrableOn_Iic (a := 0) (fun x _ => hd k x)
    (hi (k + 1)).integrableOn (hi k).integrableOn

theorem qOf_eq_div {G : ℕ → ℝ → ℂ} (hG : IsTower G) {v : ℝ} (hv : v ≠ 0) :
    phiT G 0 v * (v : ℂ)⁻¹ = qOf G v := by
  have hv0 : (v : ℂ) ≠ 0 := by exact_mod_cast hv
  rw [← vq_eq hG v, mul_comm ((v : ℂ) * qOf G v), ← mul_assoc, inv_mul_cancel₀ hv0, one_mul]

theorem qOf_tendsto_atTop {G : ℕ → ℝ → ℂ} (hG : IsTower G) (hi : ∀ k, Integrable (G k)) :
    Tendsto (qOf G) atTop (𝓝 0) := by
  have hinv : Tendsto (fun v : ℝ => (v : ℂ)⁻¹) atTop (𝓝 0) := by
    have h1 := (Complex.continuous_ofReal.tendsto 0).comp (tendsto_inv_atTop_zero (𝕜 := ℝ))
    rw [Complex.ofReal_zero] at h1
    refine h1.congr (fun v => ?_)
    simp [Complex.ofReal_inv]
  have hprod := ((isTower_phiT hG).tendsto_atTop (integrable_phiT hi) 0).mul hinv
  rw [mul_zero] at hprod
  refine hprod.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with v hv
  exact qOf_eq_div hG hv.ne'

theorem qOf_tendsto_atBot {G : ℕ → ℝ → ℂ} (hG : IsTower G) (hi : ∀ k, Integrable (G k)) :
    Tendsto (qOf G) atBot (𝓝 0) := by
  have hinv : Tendsto (fun v : ℝ => (v : ℂ)⁻¹) atBot (𝓝 0) := by
    have h1 := (Complex.continuous_ofReal.tendsto 0).comp (tendsto_inv_atBot_zero (𝕜 := ℝ))
    rw [Complex.ofReal_zero] at h1
    refine h1.congr (fun v => ?_)
    simp [Complex.ofReal_inv]
  have hprod := ((isTower_phiT hG).tendsto_atBot (integrable_phiT hi) 0).mul hinv
  rw [mul_zero] at hprod
  refine hprod.congr' ?_
  filter_upwards [eventually_lt_atBot (0 : ℝ)] with v hv
  exact qOf_eq_div hG hv.ne

/-! ## The unconditional model expansion -/

/-- **Model chirp expansion.**  For a smooth amplitude tower `G` with every derivative
integrable, and `g_k = chainT G k 0`:
`∫ G₀ e(−λv²) = (∑_{k<K} s^k g_k(0)) γ(λ) + s^K ∫ g_K e(−λv²)`, `s = (4πiλ)^{-1}`. -/
theorem chain_expansion_L1 (lam : ℝ) (hlam : lam ≠ 0) (G : ℕ → ℝ → ℂ) (hG : IsTower G)
    (hi : ∀ k, Integrable (G k)) (K : ℕ) :
    ∫ v : ℝ, G 0 v * chirp lam v
      = (∑ k ∈ Finset.range K, stepFactor lam ^ k * chainT G k 0 0) * gammaChirp lam
        + stepFactor lam ^ K * ∫ v : ℝ, chainT G K 0 v * chirp lam v :=
  chain_expansion lam hlam G hG
    (fun n => integrable_chainT hG hi n 0)
    (fun n => (integrable_phiT (integrable_chainT hG hi n) 0).congr
      (ae_of_all _ (fun v => (vq_eq (isTower_chainT hG n) v).symm)))
    (fun n => qOf_tendsto_atTop (isTower_chainT hG n) (integrable_chainT hG hi n))
    (fun n => qOf_tendsto_atBot (isTower_chainT hG n) (integrable_chainT hG hi n))
    K

/-- **Model chirp expansion with explicit error** `≤ (4π|λ|)^{-K} ∫ |g_K|`. -/
theorem chain_expansion_L1_error (lam : ℝ) (hlam : lam ≠ 0) (G : ℕ → ℝ → ℂ) (hG : IsTower G)
    (hi : ∀ k, Integrable (G k)) (K : ℕ) :
    ‖(∫ v : ℝ, G 0 v * chirp lam v)
        - (∑ k ∈ Finset.range K, stepFactor lam ^ k * chainT G k 0 0) * gammaChirp lam‖
      ≤ (1 / (4 * Real.pi * |lam|)) ^ K * ∫ v : ℝ, ‖chainT G K 0 v‖ := by
  rw [chain_expansion_L1 lam hlam G hG hi K, add_sub_cancel_left]
  exact chirp_remainder_le lam (chainT G K 0) K

/-! ## Explicit majorants -/

/-- `|d_k(0)| ≤ ∫ |d_{k+1}|` for a tower with integrable levels. -/
theorem IsTower.norm_zero_le {d : ℕ → ℝ → ℂ} (hd : IsTower d) (hi : ∀ k, Integrable (d k))
    (k : ℕ) : ‖d k 0‖ ≤ ∫ v : ℝ, ‖d (k + 1) v‖ := by
  have h := integral_Ioi_of_hasDerivAt_of_tendsto' (a := 0) (fun x _ => hd k x)
    (hi (k + 1)).integrableOn (hd.tendsto_atTop hi k)
  have h' : d k 0 = -∫ x in Set.Ioi (0 : ℝ), d (k + 1) x := by
    rw [h]
    ring
  rw [h', norm_neg]
  calc ‖∫ x in Set.Ioi (0 : ℝ), d (k + 1) x‖ ≤ ∫ x in Set.Ioi (0 : ℝ), ‖d (k + 1) x‖ :=
        norm_integral_le_integral_norm _
    _ ≤ ∫ x : ℝ, ‖d (k + 1) x‖ :=
        setIntegral_le_integral (hi (k + 1)).norm (ae_of_all _ (fun x => norm_nonneg _))

/-- `L¹` mass of `ψ₀^{(j)}`. -/
noncomputable def psiL1 (j : ℕ) : ℝ := ∫ v : ℝ, ‖psiT j v‖

theorem psiL1_nonneg (j : ℕ) : 0 ≤ psiL1 j := integral_nonneg (fun _ => norm_nonneg _)

/-- One step of the majorant: `∫ |q'^{(k)}| ≤ ∫ |G^{(k+2)}| + |G(0)| ∫ |ψ₀^{(k+2)}|`. -/
theorem integral_norm_nextT_le {G : ℕ → ℝ → ℂ} (hG : IsTower G) (hi : ∀ k, Integrable (G k))
    (k : ℕ) :
    ∫ v : ℝ, ‖nextT G k v‖ ≤ (∫ v : ℝ, ‖G (2 + k) v‖) + ‖G 0 0‖ * psiL1 (2 + k) := by
  show ∫ v : ℝ, ‖hadQ (1 + k) (phiT G (2 + k)) v‖ ≤ _
  rw [Nat.add_comm 1 k]
  have hk : 1 / ((k : ℝ) + 1) ≤ 1 := by
    rw [div_le_one (by positivity)]
    linarith [(k.cast_nonneg : (0 : ℝ) ≤ k)]
  have hφ : ∫ v : ℝ, ‖phiT G (2 + k) v‖
      ≤ (∫ v : ℝ, ‖G (2 + k) v‖) + ‖G 0 0‖ * psiL1 (2 + k) := by
    calc ∫ v : ℝ, ‖phiT G (2 + k) v‖
        ≤ ∫ v : ℝ, (‖G (2 + k) v‖ + ‖G 0 0‖ * ‖psiT (2 + k) v‖) := by
          refine integral_mono (integrable_phiT hi (2 + k)).norm
            ((hi (2 + k)).norm.add ((integrable_psiT (2 + k)).norm.const_mul _)) (fun v => ?_)
          show ‖G (2 + k) v - G 0 0 * psiT (2 + k) v‖ ≤ ‖G (2 + k) v‖ + ‖G 0 0‖ * ‖psiT (2 + k) v‖
          exact (norm_sub_le _ _).trans_eq (by rw [norm_mul])
      _ = (∫ v : ℝ, ‖G (2 + k) v‖) + ‖G 0 0‖ * psiL1 (2 + k) := by
          rw [integral_add (hi (2 + k)).norm ((integrable_psiT (2 + k)).norm.const_mul _),
            integral_const_mul]
          rfl
  calc ∫ v : ℝ, ‖hadQ (k + 1) (phiT G (2 + k)) v‖
      ≤ (1 / ((k : ℝ) + 1)) * ∫ v : ℝ, ‖phiT G (2 + k) v‖ :=
        integral_norm_hadQ_le k ((isTower_phiT hG).continuous (2 + k)) (integrable_phiT hi (2 + k))
    _ ≤ 1 * ∫ v : ℝ, ‖phiT G (2 + k) v‖ :=
        mul_le_mul_of_nonneg_right hk (integral_nonneg (fun _ => norm_nonneg _))
    _ ≤ (∫ v : ℝ, ‖G (2 + k) v‖) + ‖G 0 0‖ * psiL1 (2 + k) := by
        rw [one_mul]
        exact hφ

/-- The explicit majorant `M n k ≥ ∫ |g_n^{(k)}|`:
`M 0 k = ∫ |G^{(k)}|`, `M (n+1) k = M n (k+2) + M n 1 · ∫ |ψ₀^{(k+2)}|`. -/
noncomputable def chainMaj (G : ℕ → ℝ → ℂ) : ℕ → ℕ → ℝ
  | 0, k => ∫ v : ℝ, ‖G k v‖
  | n + 1, k => chainMaj G n (2 + k) + chainMaj G n 1 * psiL1 (2 + k)

theorem integral_norm_chainT_le {G : ℕ → ℝ → ℂ} (hG : IsTower G) (hi : ∀ k, Integrable (G k))
    (n : ℕ) : ∀ k, ∫ v : ℝ, ‖chainT G n k v‖ ≤ chainMaj G n k := by
  induction n with
  | zero => exact fun k => le_rfl
  | succ n ih =>
    intro k
    have hT := isTower_chainT hG n
    have hI := integrable_chainT hG hi n
    calc ∫ v : ℝ, ‖nextT (chainT G n) k v‖
        ≤ (∫ v : ℝ, ‖chainT G n (2 + k) v‖) + ‖chainT G n 0 0‖ * psiL1 (2 + k) :=
          integral_norm_nextT_le hT hI k
      _ ≤ chainMaj G n (2 + k) + chainMaj G n 1 * psiL1 (2 + k) :=
          add_le_add (ih (2 + k))
            (mul_le_mul_of_nonneg_right ((hT.norm_zero_le hI 0).trans (ih 1)) (psiL1_nonneg _))

/-- The main-term coefficients are bounded too: `|g_n(0)| ≤ M n 1`. -/
theorem norm_chainT_zero_le {G : ℕ → ℝ → ℂ} (hG : IsTower G) (hi : ∀ k, Integrable (G k))
    (n : ℕ) : ‖chainT G n 0 0‖ ≤ chainMaj G n 1 :=
  ((isTower_chainT hG n).norm_zero_le (integrable_chainT hG hi n) 0).trans
    (integral_norm_chainT_le hG hi n 1)

/-- **Model chirp lemma, explicit form.**  For a smooth amplitude tower `G` with integrable
derivatives,
`|∫ G e(−λv²) − (∑_{k<K} (4πiλ)^{-k} g_k(0)) γ(λ)| ≤ (4π|λ|)^{-K} M_K`,
where `M_K = chainMaj G K 0` is an explicit combination of `∫|G^{(j)}|` and Gaussian
constants. -/
theorem chain_expansion_explicit (lam : ℝ) (hlam : lam ≠ 0) (G : ℕ → ℝ → ℂ) (hG : IsTower G)
    (hi : ∀ k, Integrable (G k)) (K : ℕ) :
    ‖(∫ v : ℝ, G 0 v * chirp lam v)
        - (∑ k ∈ Finset.range K, stepFactor lam ^ k * chainT G k 0 0) * gammaChirp lam‖
      ≤ (1 / (4 * Real.pi * |lam|)) ^ K * chainMaj G K 0 :=
  (chain_expansion_L1_error lam hlam G hG hi K).trans
    (mul_le_mul_of_nonneg_left (integral_norm_chainT_le hG hi K 0) (by positivity))

end ThreeTen
end DirichletDivisor
