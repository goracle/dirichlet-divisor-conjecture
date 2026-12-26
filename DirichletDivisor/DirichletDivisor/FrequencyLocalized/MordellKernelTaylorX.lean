module

public import DirichletDivisor.FrequencyLocalized.MordellPolyApproxUnif
public import DirichletDivisor.FrequencyLocalized.MordellKLink

@[expose] public section

set_option linter.style.whitespace false

/-!
# WP2 (middle modes): Taylor expansion of `K(u₀ + βx)` on an `x`-subinterval

The boundary terms of the scheduled reciprocity iteration query the Mordell kernel at an argument
affine in `x`, `u(x) = u₀ + βx` (`β = ±α_l`).  On a subinterval `|x - x_c| ≤ h` the `σ`-uniform Taylor
theorem `mordell_quadTaylor_unif` (centre `a = u₀ + βx_c`, radius `s = |β|h < r`) gives a polynomial
in `x - x_c` with explicit error, provided `2(|a| + r) < √2/2` (the central range; the edges
`|u| → 1/2` are *not* covered, see the roadmap).
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- **Taylor of the Mordell moment on an `x`-subinterval.** -/
theorem mordellMoment_taylor_x (σ Y u0 β xc h r : ℝ) (N n : ℕ) (hσ : 0 < σ) (hY : 0 ≤ Y)
    (hr : 0 < r) (hU : 2 * (|u0 + β * xc| + r) < Real.sqrt 2 / 2)
    (hh : 0 ≤ h) (hs : |β| * h < r) (hN : 0 < N) (x : ℝ) (hx : |x - xc| ≤ h) :
    ‖mordellMomentC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (((β * (x - xc) : ℝ)) : ℂ) ^ k •
          iteratedDeriv k (mordellRiemannSum σ Y N) (((u0 + β * xc : ℝ)) : ℂ)‖ ≤
      ((8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * (|u0 + β * xc| + r)))) * (|β| * h / r) ^ n +
        (8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * (|u0 + β * xc| + r))) * Y) /
          (Real.pi * (Real.sqrt 2 / 2 - 2 * (|u0 + β * xc| + r))) +
        (4 * (2 * Real.pi * σ * Y + 2 * Real.pi * (|u0 + β * xc| + r) + Real.pi * Real.sqrt 2)) *
          (Y - -Y) ^ 2 / (2 * N))) / (1 - |β| * h / r) := by
  have hz : ‖(((u0 + β * x : ℝ)) : ℂ) - (((u0 + β * xc : ℝ)) : ℂ)‖ ≤ |β| * h := by
    rw [← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs,
      show u0 + β * x - (u0 + β * xc) = β * (x - xc) by ring, abs_mul]
    exact mul_le_mul_of_nonneg_left hx (abs_nonneg _)
  have := mordell_quadTaylor_unif σ Y (u0 + β * xc) r (|β| * h) hσ hY hr hU
    (mul_nonneg (abs_nonneg _) hh) hs N hN (((u0 + β * x : ℝ)) : ℂ) hz n
  rw [show (((u0 + β * x : ℝ)) : ℂ) - (((u0 + β * xc : ℝ)) : ℂ) = (((β * (x - xc) : ℝ)) : ℂ) by
    rw [← Complex.ofReal_sub]; congr 1; ring] at this
  exact this

/-- The same for the kernel `K`: `K(τ,u) = conj(θ · M₀(2τ,u))`, so the error transfers unchanged. -/
theorem mordellK_taylor_x (τ Y u0 β xc h r : ℝ) (N n : ℕ) (hτ : 0 < τ) (hY : 0 ≤ Y)
    (hr : 0 < r) (hU : 2 * (|u0 + β * xc| + r) < Real.sqrt 2 / 2)
    (hh : 0 ≤ h) (hs : |β| * h < r) (hN : 0 < N) (x : ℝ) (hx : |x - xc| ≤ h) :
    ‖mordellK τ (u0 + β * x) -
        (starRingEnd ℂ) (mordellTheta *
          ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (((β * (x - xc) : ℝ)) : ℂ) ^ k •
            iteratedDeriv k (mordellRiemannSum (2 * τ) Y N) (((u0 + β * xc : ℝ)) : ℂ))‖ ≤
      ((8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * (|u0 + β * xc| + r)))) * (|β| * h / r) ^ n +
        (8 * Real.exp (-(Real.pi * (Real.sqrt 2 / 2 - 2 * (|u0 + β * xc| + r))) * Y) /
          (Real.pi * (Real.sqrt 2 / 2 - 2 * (|u0 + β * xc| + r))) +
        (4 * (2 * Real.pi * (2 * τ) * Y + 2 * Real.pi * (|u0 + β * xc| + r) +
          Real.pi * Real.sqrt 2)) * (Y - -Y) ^ 2 / (2 * N))) / (1 - |β| * h / r) := by
  have h2 := mordellMoment_taylor_x (2 * τ) Y u0 β xc h r N n (by linarith) hY hr hU hh hs hN x hx
  have hK := mordellMomentC_eq_conj_K τ (u0 + β * x)
  have hθ : ‖mordellTheta‖ = 1 := norm_mordellTheta_one
  set P := ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (((β * (x - xc) : ℝ)) : ℂ) ^ k •
          iteratedDeriv k (mordellRiemannSum (2 * τ) Y N) (((u0 + β * xc : ℝ)) : ℂ) with hP
  have e : mordellK τ (u0 + β * x) - (starRingEnd ℂ) (mordellTheta * P) =
      (starRingEnd ℂ) (mordellTheta * (mordellMomentC (2 * τ) (((u0 + β * x : ℝ)) : ℂ) - P)) := by
    have hθθ : mordellTheta * (starRingEnd ℂ) mordellTheta = 1 := by
      rw [Complex.mul_conj, Complex.normSq_eq_norm_sq, hθ]; simp
    have h3 : (starRingEnd ℂ) (mordellTheta * mordellMomentC (2 * τ) (((u0 + β * x : ℝ)) : ℂ)) =
        mordellK τ (u0 + β * x) := by
      rw [hK, ← mul_assoc, hθθ, one_mul, Complex.conj_conj]
    rw [mul_sub, map_sub, h3]
  rw [e, RCLike.norm_conj, norm_mul, hθ, one_mul]
  exact h2

end ThreeTen
end DirichletDivisor
