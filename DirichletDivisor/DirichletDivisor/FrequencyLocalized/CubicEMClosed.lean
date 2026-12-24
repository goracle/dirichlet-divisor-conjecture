module

public import DirichletDivisor.FrequencyLocalized.CubicEMTerms
public import DirichletDivisor.FrequencyLocalized.CubicDerivativeBound

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Euler–Maclaurin main term, with nothing assumed

The endpoint derivatives that `cubicEMMain_approx` took as a hypothesis are not an analytic debt at
all — the repo already has them in closed form.  `iteratedDeriv_cubicIntegrand` gives

    f^(m)(y) = (cubicP K j x c m).eval y · e(cy³ + xy),

with `cubicP` Hiary's polynomial recursion (5.4), and
`iteratedDerivWithin_eq_iteratedDeriv` transfers that to `iteratedDerivWithin … (Icc 0 K)` at the
endpoints, since `UniqueDiffOn ℝ (Icc 0 K)` holds for `K > 0` and the integrand is `ContDiff` on all
of `ℝ`.

So each Bernoulli term is a polynomial evaluation times a unit phase: *exactly* computable, error
zero, and `cubicEMMain_approx_closed` states the whole main term to any accuracy `ε > 0` with no
hypotheses but `0 < K`.

What the ledger still owes for this piece is the *cost*, not the accuracy: evaluating
`cubicP K j x c m` for `m = 2s - 1`, `s < M`, whose degree grows with `m`, and the `M` and `εA`
choices that balance against the Euler–Maclaurin remainder (`cubicIntegrand_em_remainder_lt`).
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset Set intervalIntegral Polynomial
open scoped Nat

/-- On `[0, K]`, including at the endpoints, the within-derivative is the polynomial formula. -/
theorem cubicIntegrand_iteratedDerivWithin_eq (K j : ℕ) (hK : 0 < K) (x c : ℝ) (m : ℕ)
    {y : ℝ} (hy : y ∈ Icc (0 : ℝ) (K : ℝ)) :
    iteratedDerivWithin m (cubicIntegrand K j x c) (Icc (0 : ℝ) (K : ℝ)) y =
      (cubicP K j x c m).eval ((y : ℂ)) * unitPhase (c * y ^ 3 + x * y) := by
  have hU : UniqueDiffOn ℝ (Icc (0 : ℝ) (K : ℝ)) := uniqueDiffOn_Icc (by exact_mod_cast hK)
  rw [iteratedDerivWithin_eq_iteratedDeriv hU
    (cubicIntegrand_contDiff K j x c m).contDiffAt hy]
  rw [iteratedDeriv_cubicIntegrand K j x c m]

/-- The endpoint-derivative difference in closed form. -/
theorem cubicIntegrand_deriv_diff_eq (K j : ℕ) (hK : 0 < K) (x c : ℝ) (m : ℕ) :
    iteratedDerivWithin m (cubicIntegrand K j x c) (Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
        iteratedDerivWithin m (cubicIntegrand K j x c) (Icc (0 : ℝ) (K : ℝ)) 0 =
      (cubicP K j x c m).eval (((K : ℝ) : ℂ)) *
          unitPhase (c * (K : ℝ) ^ 3 + x * (K : ℝ)) -
        (cubicP K j x c m).eval (((0 : ℝ) : ℂ)) * unitPhase (c * (0:ℝ) ^ 3 + x * (0:ℝ)) := by
  have hKR : (0:ℝ) < (K : ℝ) := by exact_mod_cast hK
  have hmemK : (K : ℝ) ∈ Icc (0 : ℝ) (K : ℝ) := ⟨hKR.le, le_rfl⟩
  have hmem0 : (0 : ℝ) ∈ Icc (0 : ℝ) (K : ℝ) := ⟨le_rfl, hKR.le⟩
  rw [cubicIntegrand_iteratedDerivWithin_eq K j hK x c m hmemK,
    cubicIntegrand_iteratedDerivWithin_eq K j hK x c m hmem0]

/-- **The Euler–Maclaurin main term is computable to any accuracy.**

No hypothesis beyond `0 < K` and `0 < ε`: the integral comes from the `(5.27)` evaluator, the two
endpoint values are closed forms, and every Bernoulli term is a polynomial evaluation times a unit
phase. -/
theorem cubicEMMain_approx_closed (K j M : ℕ) (x c ε : ℝ) (hK : 0 < K) (hε : 0 < ε) :
    ∃ v : ℂ, ‖cubicEMMain K j M x c - v‖ ≤ ε := by
  have hD : ∀ s ∈ Finset.Ico 1 M, ∃ v : ℂ,
      ‖(iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Icc (0 : ℝ) (K : ℝ)) (K : ℝ) -
          iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Icc (0 : ℝ) (K : ℝ)) 0) - v‖
        ≤ 0 := fun s _ => approx_exact _
  have h := cubicEMMain_approx K j M x c ε 0 hK hε hD
  refine approx_mono _ _ _ ?_ h
  have hzero : ∑ s ∈ Finset.Ico 1 M,
      ‖(((_root_.bernoulli (2 * s) / (2 * s)! : ℝ)) : ℂ)‖ * (0:ℝ) = 0 := by
    simp
  rw [hzero]
  linarith

end ThreeTen
end DirichletDivisor
