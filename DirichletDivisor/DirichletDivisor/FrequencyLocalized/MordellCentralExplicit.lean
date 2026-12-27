module

public import DirichletDivisor.FrequencyLocalized.MordellKernelPoly

@[expose] public section

set_option linter.style.whitespace false

/-!
# Central window of the Mordell moment with explicit parameters

`mordellMoment_central_explicit`: the polynomial approximation of `M₀(σ, u0 + βx)` on `[0,w]`
(`|u0| ≤ 1/4`, `|β| w ≤ 1/20`) with the Taylor degree `n`, the Gaussian cut `Y` and the quadrature size `Nr`
as *explicit parameters* meeting three numerical inequalities (no existential choice), and with
explicit coefficients (`mordellCentralCoeff`).
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Explicit Taylor coefficient: `(k!)⁻¹ β^k · h Σ_i (-2πθ y_i)^k g(σ,u0,y_i)`. -/
noncomputable def mordellCentralCoeff (σ Y : ℝ) (Nr : ℕ) (u0 β : ℝ) (k : ℕ) : ℂ :=
  (k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
    iteratedDeriv k (mordellRiemannSum σ Y Nr) (((u0 : ℝ)) : ℂ))

theorem mordellMoment_central_explicit (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w)
    (hu0 : |u0| ≤ 1 / 4) (hs : |β| * w ≤ 1 / 20) (hδ : 0 < δ) (n : ℕ) (Y : ℝ) (Nr : ℕ)
    (hY0 : 0 ≤ Y) (hNr0 : 0 < Nr)
    (hn : 8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * (|u0 + β * 0| + 1 / 16))) * (4 / 5 : ℝ) ^ n < δ / 15)
    (hYY : 8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * (|u0 + β * 0| + 1 / 16))) * Y) /
      (Real.pi * (Real.sqrt 2 / 2 - 2 * (|u0 + β * 0| + 1 / 16))) < δ / 15)
    (hNr' : (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * (|u0 + β * 0| + 1 / 16) +
      Real.pi * Real.sqrt 2)) * (Y - -Y) ^ 2 / (2 * Nr) < δ / 15) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range n, mordellCentralCoeff σ Y Nr u0 β k * (x : ℂ) ^ k‖ ≤ δ := by
  have hg : 0 < Real.sqrt 2 / 2 - 2 * (|u0 + β * 0| + 1 / 16) := by
    have := sqrt_two_div_two_gt
    rw [mul_zero, add_zero]; linarith
  set g : ℝ := Real.sqrt 2 / 2 - 2 * (|u0 + β * 0| + 1 / 16) with hgdef
  set C : ℝ := 8 / (Real.pi * g) with hC
  have hC0 : 0 < C := by positivity
  set q : ℝ := |β| * w / (1 / 16) with hq
  have hq0 : 0 ≤ q := by positivity
  have hq4 : q ≤ 4 / 5 := by
    rw [hq, div_le_iff₀ (by norm_num)]; linarith
  have hq1 : q < 1 := by linarith
  have h1q : 1 / 5 ≤ 1 - q := by linarith
  set ε : ℝ := δ / 15 with hε
  have hε0 : 0 < ε := by positivity
  set A : ℝ := (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * (|u0 + β * 0| + 1 / 16) +
    Real.pi * Real.sqrt 2)) * (Y - -Y) ^ 2 with hA
  intro x hx0 hxw
  have hU : 2 * (|u0 + β * 0| + 1 / 16) < Real.sqrt 2 / 2 := by
    have := sqrt_two_div_two_gt
    rw [mul_zero, add_zero]; linarith [abs_le.mp hu0]
  have hT := mordellMoment_taylor_x σ Y u0 β 0 w (1 / 16) Nr n hσ hY0 (by norm_num) hU hw
    (by linarith [mul_nonneg (abs_nonneg β) hw]) hNr0 x (by rw [sub_zero, abs_of_nonneg hx0]; exact hxw)
  have hsum : ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (((β * (x - 0) : ℝ)) : ℂ) ^ k •
        iteratedDeriv k (mordellRiemannSum σ Y Nr) (((u0 + β * 0 : ℝ)) : ℂ) =
      ∑ k ∈ range n, ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellRiemannSum σ Y Nr) (((u0 + β * 0 : ℝ)) : ℂ))) * (x : ℂ) ^ k := by
    refine Finset.sum_congr rfl (fun k _ => ?_)
    simp only [smul_eq_mul, sub_zero]
    push_cast
    ring
  rw [hsum] at hT
  unfold mordellCentralCoeff
  have e0 : (((u0 + β * 0 : ℝ)) : ℂ) = (u0 : ℂ) := by simp
  rw [e0] at hT
  refine hT.trans ?_
  rw [div_le_iff₀ (by linarith)]
  have hpow : (|β| * w / (1 / 16)) ^ n ≤ (4 / 5) ^ n := pow_le_pow_left₀ hq0 hq4 n
  have : C * q ^ n ≤ C * (4 / 5) ^ n := mul_le_mul_of_nonneg_left hpow hC0.le
  have hsub : (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * (|u0 + β * 0| + 1 / 16) +
      Real.pi * Real.sqrt 2)) * (Y - -Y) ^ 2 / (2 * Nr) < ε := by
    rw [← hA]; exact hNr'
  have hh : C * q ^ n + (8 * Real.exp (-(Real.pi * g) * Y) / (Real.pi * g) +
      A / (2 * Nr)) ≤ 3 * ε := by
    have := hn.le
    linarith [hYY]
  nlinarith [hh, h1q]


end ThreeTen
end DirichletDivisor
