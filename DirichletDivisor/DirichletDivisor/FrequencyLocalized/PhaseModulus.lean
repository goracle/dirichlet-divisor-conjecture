module

public import DirichletDivisor.FrequencyLocalized.QuadratureRect

@[expose] public section

set_option linter.style.whitespace false

/-!
# Moduli of continuity for the decoupled integrand

`partition_rect_approx` needs, per piece, a bound `‖f y - f t‖ ≤ D`.  For the decoupled `x`-integrand
`quadSumF (K+1) a b x · cubicEMMain K j M x c` that splits into a modulus for each factor plus a
magnitude bound on each, which is `norm_mul_sub_mul_le` here.

The quadratic factor's modulus is elementary: each of its `n` terms is a unit phase whose argument
moves at rate `m ≤ n`, so the whole sum moves at rate `O(n²)`.  That rests on the Lipschitz bound
for `e(·)` itself, which the development did not yet have:

    ‖e(u) - e(v)‖ ≤ 4π|u - v|,

proved by factoring `e(u) - e(v) = e(v)(e(u-v) - 1)` and splitting on whether `2π|u-v| ≤ 1` — below
that, Mathlib's `‖exp z - 1‖ ≤ 2‖z‖`; above it, the trivial bound `2` already suffices.  The
constant `4π` is twice the sharp `2π` (which would need `|e^{iθ} - 1| = 2|sin(θ/2)|`), and nothing
downstream cares.

Still missing for the quadrature: the modulus of `cubicEMMain` in `x`.  That one needs the
`x`-derivative of the Euler–Maclaurin main term, for which `cubicIntegrand_iteratedDeriv_joint`
and `cubicIntegrand_iteratedDeriv_continuous_x` are the available inputs.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- **`e(·)` is Lipschitz.** -/
theorem unitPhase_sub_norm_le (u v : ℝ) :
    ‖unitPhase u - unitPhase v‖ ≤ 4 * Real.pi * |u - v| := by
  have hmul : unitPhase v * unitPhase (u - v) = unitPhase u := by
    unfold unitPhase
    rw [← Complex.exp_add]
    congr 1
    push_cast
    ring
  have hfac : unitPhase u - unitPhase v = unitPhase v * (unitPhase (u - v) - 1) := by
    rw [mul_sub, hmul, mul_one]
  rw [hfac, norm_mul, unitPhase_norm, one_mul]
  have hzeq : (2 * (Real.pi : ℂ) * Complex.I * ((u - v : ℝ) : ℂ)) =
      ((2 * Real.pi * (u - v) : ℝ) : ℂ) * Complex.I := by
    push_cast
    ring
  have hznorm : ‖(2 * (Real.pi : ℂ) * Complex.I * ((u - v : ℝ) : ℂ))‖ =
      2 * Real.pi * |u - v| := by
    rw [hzeq, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs,
      abs_mul, abs_of_nonneg (by positivity : (0:ℝ) ≤ 2 * Real.pi)]
  rcases lt_or_ge 1 (2 * Real.pi * |u - v|) with hbig | hsmall
  · -- the trivial bound already suffices
    have h2 : ‖unitPhase (u - v) - 1‖ ≤ 2 := by
      refine le_trans (norm_sub_le _ _) ?_
      rw [unitPhase_norm, norm_one]
      norm_num
    linarith
  · -- Mathlib's bound near `1`
    have hz1 : ‖(2 * (Real.pi : ℂ) * Complex.I * ((u - v : ℝ) : ℂ))‖ ≤ 1 := by
      rw [hznorm]
      exact hsmall
    have hexp : ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((u - v : ℝ) : ℂ)) - 1‖ ≤
        2 * ‖(2 * (Real.pi : ℂ) * Complex.I * ((u - v : ℝ) : ℂ))‖ := by
      first
      | exact Complex.norm_exp_sub_one_le hz1
      | exact Complex.abs_exp_sub_one_le hz1
    rw [hznorm] at hexp
    unfold unitPhase
    linarith

/-- **Modulus of the quadratic factor.**  Each of the `n` terms moves at rate at most `4πn`. -/
theorem quadSumF_sub_norm_le (n : ℕ) (a b y t : ℝ) :
    ‖quadSumF n a b y - quadSumF n a b t‖ ≤ 4 * Real.pi * (n : ℝ) ^ 2 * |y - t| := by
  have hterm : ∀ m ∈ range n,
      ‖unitPhase ((a - y) * (m : ℝ) + b * (m : ℝ) ^ 2) -
          unitPhase ((a - t) * (m : ℝ) + b * (m : ℝ) ^ 2)‖ ≤
        4 * Real.pi * (n : ℝ) * |y - t| := by
    intro m hm
    have hmn : (m : ℝ) ≤ (n : ℝ) := by
      have : m ≤ n := le_of_lt (Finset.mem_range.mp hm)
      exact_mod_cast this
    have h := unitPhase_sub_norm_le ((a - y) * (m : ℝ) + b * (m : ℝ) ^ 2)
      ((a - t) * (m : ℝ) + b * (m : ℝ) ^ 2)
    have harg : |((a - y) * (m : ℝ) + b * (m : ℝ) ^ 2) -
        ((a - t) * (m : ℝ) + b * (m : ℝ) ^ 2)| = (m : ℝ) * |y - t| := by
      have hre : ((a - y) * (m : ℝ) + b * (m : ℝ) ^ 2) -
          ((a - t) * (m : ℝ) + b * (m : ℝ) ^ 2) = (t - y) * (m : ℝ) := by ring
      rw [hre, abs_mul, abs_sub_comm t y]
      have hcast : |((m : ℕ) : ℝ)| = (m : ℝ) := by
        first
        | exact Nat.abs_cast m
        | exact abs_of_nonneg (by positivity)
      rw [hcast]
      ring
    rw [harg] at h
    have hstep : 4 * Real.pi * ((m : ℝ) * |y - t|) ≤ 4 * Real.pi * ((n : ℝ) * |y - t|) := by
      have habs : (0:ℝ) ≤ |y - t| := abs_nonneg _
      have : (m : ℝ) * |y - t| ≤ (n : ℝ) * |y - t| := mul_le_mul_of_nonneg_right hmn habs
      nlinarith [Real.pi_pos]
    calc ‖unitPhase ((a - y) * (m : ℝ) + b * (m : ℝ) ^ 2) -
          unitPhase ((a - t) * (m : ℝ) + b * (m : ℝ) ^ 2)‖
        ≤ 4 * Real.pi * ((m : ℝ) * |y - t|) := h
      _ ≤ 4 * Real.pi * ((n : ℝ) * |y - t|) := hstep
      _ = 4 * Real.pi * (n : ℝ) * |y - t| := by ring
  unfold quadSumF
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  refine le_trans (Finset.sum_le_sum hterm) ?_
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  have habs : (0:ℝ) ≤ |y - t| := abs_nonneg _
  nlinarith [Real.pi_pos, sq_nonneg ((n : ℝ))]

/-- **Modulus of a product**, from each factor's modulus and magnitude. -/
theorem norm_mul_sub_mul_le (F G F' G' : ℂ) (dF dG BG BF : ℝ)
    (hF : ‖F - F'‖ ≤ dF) (hG : ‖G - G'‖ ≤ dG) (hBG : ‖G‖ ≤ BG) (hBF : ‖F'‖ ≤ BF)
    (hdG : 0 ≤ dG) :
    ‖F * G - F' * G'‖ ≤ BG * dF + BF * dG := by
  have hsplit : F * G - F' * G' = (F - F') * G + F' * (G - G') := by ring
  rw [hsplit]
  have h1 : ‖(F - F') * G‖ ≤ BG * dF := by
    rw [norm_mul]
    have hG0 : (0:ℝ) ≤ ‖G‖ := norm_nonneg _
    have hdF0 : (0:ℝ) ≤ dF := le_trans (norm_nonneg _) hF
    calc ‖F - F'‖ * ‖G‖ ≤ dF * ‖G‖ := mul_le_mul_of_nonneg_right hF hG0
      _ ≤ dF * BG := mul_le_mul_of_nonneg_left hBG hdF0
      _ = BG * dF := by ring
  have h2 : ‖F' * (G - G')‖ ≤ BF * dG := by
    rw [norm_mul]
    have hF0 : (0:ℝ) ≤ ‖F'‖ := norm_nonneg _
    calc ‖F'‖ * ‖G - G'‖ ≤ ‖F'‖ * dG := mul_le_mul_of_nonneg_left hG hF0
      _ ≤ BF * dG := mul_le_mul_of_nonneg_right hBF hdG
  exact le_trans (norm_add_le _ _) (add_le_add h1 h2)

end ThreeTen
end DirichletDivisor
