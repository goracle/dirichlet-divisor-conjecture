module
public import DirichletDivisor.FsDecay

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor

/-! # Endpoint truncation of the bump (§4, "Endpoint truncation and panel geometry")

For `η(u) = C_η exp(-1/(1-u²)) 1_{|u|<1}`, if `|u| ≥ 1 - ε` then `1 - u² ≤ 2ε`, hence
`η(u) ≤ C_η e^{-1/(2ε)}`.  With `ε = 1/(2 T log N)` this is `C_η N^{-T}`.  Consequently the
two deleted caps `[-1, -1+ε]`, `[1-ε, 1]` contribute at most `A ε C_η N^{-T}` to any integral
whose integrand is dominated by `A · η`.
-/

/-- Unnormalised bump near the endpoints: `|u| ≥ 1 - ε ⟹ bump u ≤ e^{-1/(2ε)}`. -/
theorem bump_le_endpoint (ε u : ℝ) (hε0 : 0 < ε) (hε1 : ε ≤ 1) (hu : 1 - ε ≤ |u|) :
    bump u ≤ Real.exp (-(1 / (2 * ε))) := by
  by_cases h : u ^ 2 < 1
  · rw [bump_eq_exp u h]
    have habs : |u| < 1 := by
      first
        | exact (sq_lt_one_iff_abs_lt_one u).1 h
        | nlinarith [sq_abs u, abs_nonneg u]
    have h1 : 1 - |u| ≤ ε := by linarith
    have h2 : 1 + |u| ≤ 2 := by linarith
    have h3 : (1 - |u|) * (1 + |u|) ≤ ε * 2 :=
      mul_le_mul h1 h2 (by linarith [abs_nonneg u]) hε0.le
    have e : 1 - u ^ 2 = (1 - |u|) * (1 + |u|) := by
      rw [← sq_abs u]
      ring
    have hw : 1 - u ^ 2 ≤ 2 * ε := by linarith
    have hpos : 0 < 1 - u ^ 2 := by linarith
    have hdiv : 1 / (2 * ε) ≤ 1 / (1 - u ^ 2) := one_div_le_one_div_of_le hpos hw
    exact Real.exp_le_exp.2 (neg_le_neg hdiv)
  · have h2 : 1 - u ^ 2 ≤ 0 := by linarith [not_lt.mp h]
    have h0 : bump u = 0 := by
      unfold bump expNegInvGlue
      rw [if_pos h2]
    rw [h0]
    exact (Real.exp_pos _).le

/-- Normalised bump near the endpoints. -/
theorem eta_le_endpoint (ε u : ℝ) (hε0 : 0 < ε) (hε1 : ε ≤ 1) (hu : 1 - ε ≤ |u|) :
    eta u ≤ Real.exp (-(1 / (2 * ε))) / bumpMass := by
  have h := bump_le_endpoint ε u hε0 hε1 hu
  have hm := bumpMass_pos
  unfold eta
  first
    | exact div_le_div_of_nonneg_right h hm.le
    | exact (div_le_div_iff_of_pos_right hm).2 h
    | gcongr

/-- The choice `ε = 1/(2 T log N)` turns `e^{-1/(2ε)}` into `N^{-T}`. -/
theorem exp_endpoint_eq (N T : ℝ) (hN : 1 < N) (hT : 0 < T) :
    Real.exp (-(1 / (2 * (1 / (2 * T * Real.log N))))) = N ^ (-T) := by
  have hL : 0 < Real.log N := Real.log_pos hN
  have hT' : T ≠ 0 := hT.ne'
  have hL' : Real.log N ≠ 0 := hL.ne'
  have h1 : 1 / (2 * (1 / (2 * T * Real.log N))) = T * Real.log N := by
    first
      | (field_simp; done)
      | (field_simp; ring)
  rw [h1, Real.rpow_def_of_pos (by linarith : (0 : ℝ) < N)]
  congr 1
  ring

/-- **Endpoint bump bound.** For `N > 1`, `T > 0`, `2 T log N ≥ 1` and
`|u| ≥ 1 - 1/(2 T log N)`: `η(u) ≤ N^{-T} / I₀`. -/
theorem eta_le_Npow (N T u : ℝ) (hN : 1 < N) (hT : 0 < T)
    (hTL : 1 ≤ 2 * T * Real.log N)
    (hu : 1 - 1 / (2 * T * Real.log N) ≤ |u|) :
    eta u ≤ N ^ (-T) / bumpMass := by
  have hL : 0 < Real.log N := Real.log_pos hN
  have h2TL : 0 < 2 * T * Real.log N := mul_pos (mul_pos two_pos hT) hL
  have hε0 : 0 < 1 / (2 * T * Real.log N) := one_div_pos.2 h2TL
  have hε1 : 1 / (2 * T * Real.log N) ≤ 1 := by
    rw [div_le_one h2TL]
    exact hTL
  have h := eta_le_endpoint (1 / (2 * T * Real.log N)) u hε0 hε1 hu
  rw [exp_endpoint_eq N T hN hT] at h
  exact h

/-- **Deleted cap.** If `g` is dominated by `A · η` on an interval `[a,b]` of length at most `ε`
lying in `{|u| ≥ 1 - ε}`, then `‖∫_a^b g‖ ≤ A ε e^{-1/(2ε)} / I₀`. -/
theorem cap_integral_le (g : ℝ → ℂ) (a b ε A : ℝ) (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (hA : 0 ≤ A) (hab : a ≤ b) (hlen : b - a ≤ ε)
    (hcap : ∀ u ∈ Set.Icc a b, 1 - ε ≤ |u|)
    (hg : ∀ u ∈ Set.Icc a b, ‖g u‖ ≤ A * eta u) :
    ‖∫ u in a..b, g u‖ ≤ A * ε * (Real.exp (-(1 / (2 * ε))) / bumpMass) := by
  have hC : 0 ≤ A * (Real.exp (-(1 / (2 * ε))) / bumpMass) :=
    mul_nonneg hA (div_nonneg (Real.exp_pos _).le bumpMass_pos.le)
  have hbd : ∀ u ∈ Set.uIoc a b,
      ‖g u‖ ≤ A * (Real.exp (-(1 / (2 * ε))) / bumpMass) := by
    intro u hu
    have hu' : u ∈ Set.Icc a b := by
      rw [Set.uIoc_of_le hab] at hu
      exact ⟨hu.1.le, hu.2⟩
    exact (hg u hu').trans
      (mul_le_mul_of_nonneg_left (eta_le_endpoint ε u hε0 hε1 (hcap u hu')) hA)
  have h := intervalIntegral.norm_integral_le_of_norm_le_const hbd
  calc ‖∫ u in a..b, g u‖
      ≤ A * (Real.exp (-(1 / (2 * ε))) / bumpMass) * |b - a| := h
    _ ≤ A * (Real.exp (-(1 / (2 * ε))) / bumpMass) * ε := by
        rw [abs_of_nonneg (sub_nonneg.2 hab)]
        exact mul_le_mul_of_nonneg_left hlen hC
    _ = A * ε * (Real.exp (-(1 / (2 * ε))) / bumpMass) := by ring

end DirichletDivisor
