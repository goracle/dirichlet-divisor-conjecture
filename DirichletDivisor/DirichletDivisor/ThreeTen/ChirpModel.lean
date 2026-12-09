module

public import Mathlib

set_option linter.style.whitespace false

@[expose] public section

/-!
# The model chirp integral `∫ G(v) e(−λv²) dv` — first two building blocks

After the exact normal form (`QuadraticNormalForm.lean`) every B-process integral is
`e(−2λ) ∫ G(v) e(−λv²) dv`.  The elementary stationary-phase expansion of this model integral
(`notes/3-10_stationary_phase_plan.md` §4) uses two facts, proved here:

* `integral_gauss_chirp` : the Gaussian reference `ψ₀(v) = e^{−πv²}` has the exact chirp
  integral `∫ ψ₀ e(−λv²) = (π/(π + 2πλ i))^{1/2}`  (Mathlib's `integral_gaussian_complex`);
* `chirp_ibp` : for `H` with `vH, H'` integrable and `H → 0` at `±∞`,
  `∫ v H(v) e(−λv²) dv = (4πiλ)^{-1} ∫ H'(v) e(−λv²) dv`  (one integration by parts on `ℝ`).

Writing `G = G(0)ψ₀ + vH` and iterating the second identity gives the expansion in powers of
`λ^{-1}` with an explicit remainder.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory Filter Topology

/-- The chirp `e(−λv²) = exp(−2πiλv²)`. -/
noncomputable def chirp (lam v : ℝ) : ℂ :=
  Complex.exp (-2 * Real.pi * I * lam * (v : ℂ) ^ 2)

/-- The Gaussian reference `ψ₀(v) = e^{−πv²}`. -/
noncomputable def psi0 (v : ℝ) : ℂ := Complex.exp (-(Real.pi : ℂ) * (v : ℂ) ^ 2)

theorem norm_chirp (lam v : ℝ) : ‖chirp lam v‖ = 1 := by
  unfold chirp
  have e : -2 * (Real.pi : ℂ) * I * (lam : ℂ) * (v : ℂ) ^ 2
      = ((-2 * Real.pi * lam * v ^ 2 : ℝ) : ℂ) * I := by
    push_cast
    ring
  rw [e]
  exact Complex.norm_exp_ofReal_mul_I _

theorem continuous_chirp (lam : ℝ) : Continuous (chirp lam) := by
  unfold chirp
  fun_prop

theorem hasDerivAt_chirp (lam v : ℝ) :
    HasDerivAt (chirp lam) (chirp lam v * (-4 * Real.pi * I * lam * (v : ℂ))) v := by
  have hsq : HasDerivAt (fun w : ℝ => ((w : ℂ)) ^ 2) (2 * (v : ℂ)) v := by
    have h := (hasDerivAt_id' v).ofReal_comp.pow 2
    convert h using 1
    all_goals first
      | rfl
      | (push_cast; ring)
      | (norm_num; ring)
      | norm_num
  have h := (hsq.const_mul (-2 * (Real.pi : ℂ) * I * (lam : ℂ))).cexp
  unfold chirp
  convert h using 1
  all_goals first
    | rfl
    | ring
    | (funext w; ring_nf)

/-- **Gaussian reference.**  `∫ e^{−πv²} e(−λv²) dv = (π/(π + 2πλi))^{1/2}`. -/
theorem integral_gauss_chirp (lam : ℝ) :
    ∫ v : ℝ, psi0 v * chirp lam v
      = ((Real.pi : ℂ) / ((Real.pi : ℂ) + 2 * Real.pi * lam * I)) ^ (1 / 2 : ℂ) := by
  have hb : 0 < ((Real.pi : ℂ) + 2 * Real.pi * lam * I).re := by
    simp [Real.pi_pos]
  have hfun : (fun v : ℝ => psi0 v * chirp lam v)
      = fun v : ℝ => Complex.exp (-((Real.pi : ℂ) + 2 * Real.pi * lam * I) * (v : ℂ) ^ 2) := by
    funext v
    unfold psi0 chirp
    rw [← Complex.exp_add]
    congr 1
    ring
  rw [hfun]
  exact integral_gaussian_complex hb

/-- **One integration by parts against the chirp on `ℝ`.** -/
theorem chirp_ibp (lam : ℝ) (hlam : lam ≠ 0) (H H' : ℝ → ℂ)
    (hH : ∀ v, HasDerivAt H (H' v) v)
    (hint1 : Integrable (fun v : ℝ => (v : ℂ) * H v))
    (hint2 : Integrable H')
    (htop : Tendsto H atTop (𝓝 0)) (hbot : Tendsto H atBot (𝓝 0)) :
    ∫ v : ℝ, (v : ℂ) * H v * chirp lam v
      = (1 / (4 * Real.pi * I * lam)) * ∫ v : ℝ, H' v * chirp lam v := by
  have hπ : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
  have hlamc : (lam : ℂ) ≠ 0 := by exact_mod_cast hlam
  have hHc : Continuous H := continuous_iff_continuousAt.mpr (fun v => (hH v).continuousAt)
  set c : ℂ := -4 * Real.pi * I * lam with hc
  have hc0 : c ≠ 0 := by
    rw [hc]
    simp [hπ, hlamc, Complex.I_ne_zero]
  -- integrability of `u * v'` and `u' * v`
  have huv' : Integrable (H * fun v => chirp lam v * (c * (v : ℂ))) := by
    refine Integrable.mono' (hint1.norm.const_mul ‖c‖) ?_ (ae_of_all _ (fun v => ?_))
    · exact (hHc.mul ((continuous_chirp lam).mul
        (continuous_const.mul Complex.continuous_ofReal))).aestronglyMeasurable
    · show ‖H v * (chirp lam v * (c * (v : ℂ)))‖ ≤ ‖c‖ * ‖(v : ℂ) * H v‖
      simp only [norm_mul, norm_chirp, one_mul]
      exact le_of_eq (by ring)
  have hu'v : Integrable (H' * chirp lam) := by
    refine Integrable.mono' hint2.norm ?_ (ae_of_all _ (fun v => ?_))
    · exact hint2.aestronglyMeasurable.mul (continuous_chirp lam).aestronglyMeasurable
    · show ‖H' v * chirp lam v‖ ≤ ‖H' v‖
      rw [norm_mul, norm_chirp, mul_one]
  have hlim : ∀ l : Filter ℝ, Tendsto H l (𝓝 0) → Tendsto (H * chirp lam) l (𝓝 0) := by
    intro l hl
    rw [tendsto_zero_iff_norm_tendsto_zero] at hl ⊢
    have : (fun v => ‖(H * chirp lam) v‖) = fun v => ‖H v‖ := by
      funext v
      show ‖H v * chirp lam v‖ = ‖H v‖
      rw [norm_mul, norm_chirp, mul_one]
    rw [this]
    exact hl
  have hibp := integral_mul_deriv_eq_deriv_mul (u := H) (v := chirp lam) (u' := H')
    (v' := fun v => chirp lam v * (c * (v : ℂ)))
    (fun v _ => hH v)
    (fun v _ => by
      have := hasDerivAt_chirp lam v
      exact this)
    huv' hu'v (hlim atBot hbot) (hlim atTop htop)
  -- `hibp : ∫ H · chirp · (c v) = 0 − 0 − ∫ H' · chirp`
  have hL : ∫ v : ℝ, H v * (chirp lam v * (c * (v : ℂ)))
      = c * ∫ v : ℝ, (v : ℂ) * H v * chirp lam v := by
    rw [← integral_const_mul]
    congr 1
    funext v
    ring
  rw [hL, sub_zero, zero_sub] at hibp
  -- solve for the target
  have key : ∫ v : ℝ, (v : ℂ) * H v * chirp lam v = -(1 / c) * ∫ v : ℝ, H' v * chirp lam v := by
    rw [show -(1 / c) * ∫ v : ℝ, H' v * chirp lam v = 1 / c * -∫ v : ℝ, H' v * chirp lam v by
      ring, ← hibp, ← mul_assoc, one_div_mul_cancel hc0, one_mul]
  rw [key, hc]
  ring

end ThreeTen
end DirichletDivisor
