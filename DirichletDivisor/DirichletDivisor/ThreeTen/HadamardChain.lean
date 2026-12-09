module

public import DirichletDivisor.ThreeTen.ChirpExpansion

set_option linter.style.whitespace false

@[expose] public section

/-!
# Building the peeling chain of the model chirp expansion (Hadamard quotients)

`chirp_expansion` (`ChirpExpansion.lean`) takes an abstract peeling chain
`g_k = g_k(0) ψ₀ + v q_k`, `g_{k+1} = q_k'`.  This file builds that chain from a given smooth
amplitude, using only weighted Hadamard quotients

  `hadQ j f v = ∫₀¹ s^j f(sv) ds`,

whose calculus is exact: `(hadQ j f)' = hadQ (j+1) f'` (`hasDerivAt_hadQ`) and
`φ(v) − φ(0) = v · hadQ 0 φ' v` (`hadamard_hadQ`).

Smoothness is carried by a **derivative tower** `d : ℕ → ℝ → ℂ` with `(d k)' = d (k+1)`
(`IsTower`), so no `iteratedDeriv` bookkeeping is needed.  For a tower `G` (the amplitude and
its derivatives) put

* `phiT G k = G k − G 0 0 · ψ₀^{(k)}`  (subtract the Gaussian reference, `φ(0) = 0`),
* `qOf G = hadQ 0 (phiT G 1)`  (so `G 0 = G 0 0 · ψ₀ + v · qOf G`),
* `nextT G k = hadQ (1+k) (phiT G (2+k))`  (the tower of `(qOf G)'`),

and `chainT G n` is the `n`-th iterate.  `chain_split`, `chain_hasDerivAt`, and the definitional
`g_{n+1} = q_n'` are exactly the algebraic hypotheses of `chirp_expansion`;
`chain_expansion` records the result.  The remaining analytic hypotheses (integrability of
`g_n` and `v q_n`, and `q_n → 0` at `±∞`) are the next step.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory Filter Topology

/-! ## Weighted Hadamard quotients -/

/-- `hadQ j f v = ∫₀¹ s^j f(sv) ds`. -/
noncomputable def hadQ (j : ℕ) (f : ℝ → ℂ) (v : ℝ) : ℂ :=
  ∫ s in (0 : ℝ)..1, (s : ℂ) ^ j * f (s * v)

theorem continuous_hadInt (j : ℕ) {f : ℝ → ℂ} (hf : Continuous f) (x : ℝ) :
    Continuous fun s : ℝ => (s : ℂ) ^ j * f (s * x) :=
  (Complex.continuous_ofReal.pow j).mul (hf.comp (continuous_id.mul continuous_const))

theorem continuous_hadInt' (j : ℕ) {f : ℝ → ℂ} (hf : Continuous f) (x : ℝ) :
    Continuous fun s : ℝ => (s : ℂ) ^ j * ((s : ℂ) * f (s * x)) :=
  (Complex.continuous_ofReal.pow j).mul
    (Complex.continuous_ofReal.mul (hf.comp (continuous_id.mul continuous_const)))

/-- Chain rule for `s ↦ f(s x)` in `x`. -/
theorem hasDerivAt_scale (f f' : ℝ → ℂ) (hf : ∀ y, HasDerivAt f (f' y) y) (t x : ℝ) :
    HasDerivAt (fun x : ℝ => f (t * x)) ((t : ℂ) * f' (t * x)) x := by
  have hin : HasDerivAt (fun x : ℝ => t * x) t x := by
    simpa using (hasDerivAt_id' x).const_mul t
  have hc := (hf (t * x)).scomp x hin
  rw [Complex.real_smul] at hc
  exact hc

/-- **Differentiation of a Hadamard quotient.**  `(hadQ j f)' = hadQ (j+1) f'`. -/
theorem hasDerivAt_hadQ (j : ℕ) (f f' : ℝ → ℂ) (hf : ∀ y, HasDerivAt f (f' y) y)
    (hf' : Continuous f') (v0 : ℝ) :
    HasDerivAt (hadQ j f) (hadQ (j + 1) f' v0) v0 := by
  have hfc : Continuous f := continuous_iff_continuousAt.mpr fun y => (hf y).continuousAt
  obtain ⟨C, hC⟩ := (isCompact_closedBall (0 : ℝ) (|v0| + 1)).exists_bound_of_continuousOn
    hf'.continuousOn
  have key := intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le
    (μ := volume) (a := 0) (b := 1)
    (F := fun x s => (s : ℂ) ^ j * f (s * x))
    (F' := fun x s => (s : ℂ) ^ j * ((s : ℂ) * f' (s * x)))
    (x₀ := v0) (s := Metric.ball v0 1) (bound := fun _ => C)
    (Metric.ball_mem_nhds v0 one_pos)
    (Filter.Eventually.of_forall fun x => (continuous_hadInt j hfc x).aestronglyMeasurable)
    ((continuous_hadInt j hfc v0).intervalIntegrable 0 1)
    (continuous_hadInt' j hf' v0).aestronglyMeasurable
    (ae_of_all _ (fun t ht x hx => by
      show ‖(t : ℂ) ^ j * ((t : ℂ) * f' (t * x))‖ ≤ C
      rw [Set.uIoc_of_le zero_le_one] at ht
      have hx' : |x - v0| < 1 := by
        rw [← Real.dist_eq]
        exact hx
      have hax : |x| ≤ |v0| + 1 := by
        have := abs_sub_abs_le_abs_sub x v0
        linarith
      have htx : ‖t * x‖ ≤ |v0| + 1 := by
        rw [Real.norm_eq_abs, abs_mul, abs_of_pos ht.1]
        nlinarith [abs_nonneg x, ht.2]
      have h2 : ‖f' (t * x)‖ ≤ C := hC (t * x) (mem_closedBall_zero_iff.mpr htx)
      have h1 : t ^ j ≤ 1 := pow_le_one₀ ht.1.le ht.2
      have h3 : 0 ≤ ‖f' (t * x)‖ := norm_nonneg _
      calc ‖(t : ℂ) ^ j * ((t : ℂ) * f' (t * x))‖ = t ^ j * (t * ‖f' (t * x)‖) := by
            simp only [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs,
              abs_of_pos ht.1]
        _ ≤ 1 * (1 * C) :=
            mul_le_mul h1 (mul_le_mul ht.2 h2 h3 zero_le_one) (mul_nonneg ht.1.le h3)
              zero_le_one
        _ = C := by ring))
    (continuous_const.intervalIntegrable 0 1)
    (ae_of_all _ (fun t _ x _ => (hasDerivAt_scale f f' hf t x).const_mul ((t : ℂ) ^ j)))
  have e : hadQ (j + 1) f' v0 = ∫ s in (0 : ℝ)..1, (s : ℂ) ^ j * ((s : ℂ) * f' (s * v0)) := by
    unfold hadQ
    congr 1
    funext s
    ring
  rw [e]
  exact key.2

/-- **Hadamard division.**  `φ(v) − φ(0) = v · hadQ 0 φ' v`. -/
theorem hadamard_hadQ (φ φ' : ℝ → ℂ) (hφ : ∀ v, HasDerivAt φ (φ' v) v)
    (hφ' : Continuous φ') (v : ℝ) :
    φ v - φ 0 = (v : ℂ) * hadQ 0 φ' v := by
  rw [hadamard_sub φ φ' hφ hφ' v]
  simp only [hadQ, pow_zero, one_mul]

/-! ## Derivative towers -/

/-- `d` is a derivative tower: `(d k)' = d (k+1)` everywhere. -/
def IsTower (d : ℕ → ℝ → ℂ) : Prop := ∀ k y, HasDerivAt (d k) (d (k + 1) y) y

theorem IsTower.continuous {d : ℕ → ℝ → ℂ} (hd : IsTower d) (k : ℕ) : Continuous (d k) :=
  continuous_iff_continuousAt.mpr fun y => (hd k y).continuousAt

theorem IsTower.shift {d : ℕ → ℝ → ℂ} (hd : IsTower d) (m : ℕ) :
    IsTower (fun k => d (m + k)) := fun k y => hd (m + k) y

theorem IsTower.sub_const_mul {d e : ℕ → ℝ → ℂ} (hd : IsTower d) (he : IsTower e) (c : ℂ) :
    IsTower (fun k v => d k v - c * e k v) := fun k y =>
  (hd k y).sub ((he k y).const_mul c)

/-- Hadamard quotients of a tower form a tower: `k ↦ hadQ (j+k) (d k)`. -/
theorem IsTower.hadQ {d : ℕ → ℝ → ℂ} (hd : IsTower d) (j : ℕ) :
    IsTower (fun k => hadQ (j + k) (d k)) := fun k y =>
  hasDerivAt_hadQ (j + k) (d k) (d (k + 1)) (hd k) (hd.continuous (k + 1)) y

/-- The iterated derivatives of a smooth function form a tower. -/
theorem isTower_iteratedDeriv {f : ℝ → ℂ} (hf : ContDiff ℝ ⊤ f) :
    IsTower (fun k => iteratedDeriv k f) := by
  intro k y
  show HasDerivAt (iteratedDeriv k f) (iteratedDeriv (k + 1) f y) y
  rw [iteratedDeriv_succ]
  exact ((hf.differentiable_iteratedDeriv k (by first | simp | exact WithTop.coe_lt_top _)) y).hasDerivAt

/-! ## The Gaussian reference tower -/

theorem contDiff_psi0 : ContDiff ℝ ⊤ psi0 := by
  have h1 : ContDiff ℝ ⊤ (fun v : ℝ => (v : ℂ)) := by
    first
      | exact Complex.ofRealCLM.contDiff
      | fun_prop
  exact (contDiff_const.mul (h1.pow 2)).cexp

theorem psi0_zero : psi0 0 = 1 := by
  simp [psi0]

/-- `ψ₀^{(k)}`. -/
noncomputable def psiT (k : ℕ) : ℝ → ℂ := iteratedDeriv k psi0

theorem isTower_psiT : IsTower psiT := isTower_iteratedDeriv contDiff_psi0

theorem psiT_zero : psiT 0 = psi0 := iteratedDeriv_zero

/-! ## One peeling step on towers -/

/-- `phiT G k = G k − G 0 0 · ψ₀^{(k)}`. -/
noncomputable def phiT (G : ℕ → ℝ → ℂ) (k : ℕ) (v : ℝ) : ℂ := G k v - G 0 0 * psiT k v

/-- The Hadamard quotient `q = (G 0 − G 0 0 · ψ₀)/v`. -/
noncomputable def qOf (G : ℕ → ℝ → ℂ) : ℝ → ℂ := hadQ 0 (phiT G 1)

/-- The tower of `q'`. -/
noncomputable def nextT (G : ℕ → ℝ → ℂ) (k : ℕ) : ℝ → ℂ := hadQ (1 + k) (phiT G (2 + k))

theorem isTower_phiT {G : ℕ → ℝ → ℂ} (hG : IsTower G) : IsTower (phiT G) :=
  hG.sub_const_mul isTower_psiT (G 0 0)

theorem isTower_nextT {G : ℕ → ℝ → ℂ} (hG : IsTower G) : IsTower (nextT G) :=
  ((isTower_phiT hG).shift 2).hadQ 1

/-- **Peeling identity.**  `G 0 v = G 0 0 · ψ₀(v) + v · qOf G v`. -/
theorem tower_split {G : ℕ → ℝ → ℂ} (hG : IsTower G) (v : ℝ) :
    G 0 v = G 0 0 * psi0 v + (v : ℂ) * qOf G v := by
  have hP := isTower_phiT hG
  have h := hadamard_hadQ (phiT G 0) (phiT G 1) (hP 0) (hP.continuous 1) v
  have h0 : phiT G 0 0 = 0 := by
    simp only [phiT, psiT_zero, psi0_zero, mul_one, sub_self]
  rw [h0, sub_zero] at h
  unfold qOf
  rw [← h]
  simp only [phiT, psiT_zero]
  ring

/-- `(qOf G)' = nextT G 0`. -/
theorem tower_hasDerivAt {G : ℕ → ℝ → ℂ} (hG : IsTower G) (v : ℝ) :
    HasDerivAt (qOf G) (nextT G 0 v) v := by
  have hP := isTower_phiT hG
  exact hasDerivAt_hadQ 0 (phiT G 1) (phiT G 2) (hP 1) (hP.continuous 2) v

/-! ## The chain -/

/-- `chainT G n` is the `n`-th peeled tower. -/
noncomputable def chainT (G : ℕ → ℝ → ℂ) : ℕ → ℕ → ℝ → ℂ
  | 0 => G
  | n + 1 => nextT (chainT G n)

theorem isTower_chainT {G : ℕ → ℝ → ℂ} (hG : IsTower G) (n : ℕ) : IsTower (chainT G n) := by
  induction n with
  | zero => exact hG
  | succ n ih => exact isTower_nextT ih

/-- **The model chirp expansion along the Hadamard chain.**  For a smooth amplitude tower `G`,
with `g_n = chainT G n 0` and `q_n = qOf (chainT G n)`, and granted integrability of `g_n`,
`v q_n` and decay of `q_n`:
`∫ G₀ e(−λv²) = (∑_{k<K} s^k g_k(0)) γ(λ) + s^K ∫ g_K e(−λv²)`. -/
theorem chain_expansion (lam : ℝ) (hlam : lam ≠ 0) (G : ℕ → ℝ → ℂ) (hG : IsTower G)
    (hint : ∀ n, Integrable (chainT G n 0))
    (hvq : ∀ n, Integrable (fun v : ℝ => (v : ℂ) * qOf (chainT G n) v))
    (htop : ∀ n, Tendsto (qOf (chainT G n)) atTop (𝓝 0))
    (hbot : ∀ n, Tendsto (qOf (chainT G n)) atBot (𝓝 0))
    (K : ℕ) :
    ∫ v : ℝ, G 0 v * chirp lam v
      = (∑ k ∈ Finset.range K, stepFactor lam ^ k * chainT G k 0 0) * gammaChirp lam
        + stepFactor lam ^ K * ∫ v : ℝ, chainT G K 0 v * chirp lam v :=
  chirp_expansion lam hlam (fun n => chainT G n 0) (fun n => qOf (chainT G n))
    (fun n => nextT (chainT G n) 0)
    (fun n v => tower_split (isTower_chainT hG n) v)
    (fun n v => tower_hasDerivAt (isTower_chainT hG n) v)
    (fun _ => rfl) hint hvq htop hbot K

end ThreeTen
end DirichletDivisor
