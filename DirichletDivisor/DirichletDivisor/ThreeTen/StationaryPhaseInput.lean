module

public import Mathlib

set_option linter.style.whitespace false

@[expose] public section

/-!
# Classical input: Hörmander's stationary-phase theorem (one variable)

For the interior saddles of the B-process (`notes/3-10_stationary_phase_plan.md`, Lemma C)
we use, as a **classical input** (repo convention: firmly established, not in Mathlib),

> **Hörmander, *The Analysis of Linear Partial Differential Operators I*, Thm 7.7.5.**
> Let `K ⊂ X ⊂ ℝⁿ`, `K` compact, `X` open, `k ≥ 1`.  If `u ∈ C₀^{2k}(K)`, `f ∈ C^{3k+1}(X)`,
> `Im f ≥ 0`, `Im f(x₀) = 0`, `f'(x₀) = 0`, `det f''(x₀) ≠ 0`, `f' ≠ 0` on `K \ {x₀}`, then
> `|∫ u e^{iωf} − e^{iωf(x₀)} (det(ωf''(x₀)/2πi))^{-1/2} Σ_{j<k} ω^{-j} L_j u|
>    ≤ C ω^{-k} Σ_{|α|≤2k} sup |D^α u|`,
> with `C` bounded while `f` stays in a bounded set of `C^{3k+1}(X)` and `|x − x₀|/|f'(x)|`
> stays bounded; here, with `g(x) = f(x) − f(x₀) − f''(x₀)(x−x₀)²/2`,
> `L_j u = Σ_{ν−μ=j, 2ν≥3μ} i^{-j} 2^{-ν} ⟨f''(x₀)^{-1}D, D⟩^ν (g^μ u)(x₀) / (μ! ν!)`.

In one variable `⟨f''^{-1}D, D⟩^ν φ = (−1)^ν f''(x₀)^{-ν} φ^{(2ν)}`, the constraint
`2ν ≥ 3μ` with `ν = j + μ` is `μ ≤ 2j`, and
`(ωf''(x₀)/2πi)^{-1/2} = (2π/(ω|f''(x₀)|))^{1/2} e^{iπ/4·sgn f''(x₀)}`.

We state the special case `K = [α, β]`, `X = (α − 1, β + 1)`: `f` real and `C^{3k+1}` on
`X`, `u` vanishing off `K ∋ x₀`, uniformity through a single bound `B` on `f^{(m)}`
(`m ≤ 3k+1`) over `X` (a bounded set of `C^{3k+1}(X)`) and on `|x − x₀| / |f'(x)|` over `K`.
This is a special case of the theorem as cited, so `HormanderSP` is the cited theorem,
not a new claim.

Nothing in the repo proves `HormanderSP`; theorems that use it take it as a hypothesis.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex

/-- `g(x) = f(x) − f(x₀) − f''(x₀)(x − x₀)²/2`. -/
noncomputable def spRem (f : ℝ → ℝ) (x0 : ℝ) (x : ℝ) : ℝ :=
  f x - f x0 - iteratedDeriv 2 f x0 * (x - x0) ^ 2 / 2

/-- Hörmander's `L_j u` in one variable:
`Σ_{μ ≤ 2j} i^{-j} (−1)^{j+μ} 2^{-(j+μ)} f''(x₀)^{-(j+μ)} (g^μ u)^{(2(j+μ))}(x₀) / (μ! (j+μ)!)`. -/
noncomputable def spCoeff (f : ℝ → ℝ) (u : ℝ → ℂ) (x0 : ℝ) (j : ℕ) : ℂ :=
  ∑ μ ∈ Finset.range (2 * j + 1),
    (-I) ^ j * (-1 : ℂ) ^ (j + μ) * ((2 : ℂ) ^ (j + μ))⁻¹
      * (((iteratedDeriv 2 f x0 : ℝ) : ℂ) ^ (j + μ))⁻¹
      * iteratedDeriv (2 * (j + μ)) (fun x => ((spRem f x0 x : ℝ) : ℂ) ^ μ * u x) x0
      / (((Nat.factorial μ * Nat.factorial (j + μ) : ℕ) : ℂ))

/-- The stationary-phase prefactor `(2π/(ω|f''(x₀)|))^{1/2} e^{iπ/4 · sgn f''(x₀)}`. -/
noncomputable def spPrefactor (f : ℝ → ℝ) (x0 ω : ℝ) : ℂ :=
  ((Real.sqrt (2 * Real.pi / (ω * |iteratedDeriv 2 f x0|)) : ℝ) : ℂ)
    * Complex.exp (I * (Real.pi / 4 * SignType.sign (iteratedDeriv 2 f x0) : ℝ))

/-- **Hörmander, Thm 7.7.5 (one variable, real phase).**  For every order `k`, interval
`[α, β]` and bound `B` there is `C` such that for all admissible `f, u, x₀, ω`:
`‖∫ u e^{iωf} − e^{iωf(x₀)} · prefactor · Σ_{j<k} ω^{-j} L_j u‖ ≤ C ω^{-k} U`, where `U`
bounds `‖u^{(m)}‖`, `m ≤ 2k`. -/
def HormanderSP : Prop :=
  ∀ (k : ℕ), 1 ≤ k → ∀ (α β B : ℝ), ∃ C : ℝ, 0 ≤ C ∧
    ∀ (f : ℝ → ℝ) (u : ℝ → ℂ) (x0 ω U : ℝ),
      0 < ω → x0 ∈ Set.Icc α β →
      ContDiffOn ℝ (3 * k + 1) f (Set.Ioo (α - 1) (β + 1)) →
      (∀ m ≤ 3 * k + 1, ∀ x ∈ Set.Ioo (α - 1) (β + 1), |iteratedDeriv m f x| ≤ B) →
      deriv f x0 = 0 →
      (∀ x ∈ Set.Icc α β, |x - x0| ≤ B * |deriv f x|) →
      ContDiff ℝ (2 * k) u →
      (∀ x, x ∉ Set.Icc α β → u x = 0) →
      (∀ m ≤ 2 * k, ∀ x, ‖iteratedDeriv m u x‖ ≤ U) →
      ‖(∫ x, u x * Complex.exp (I * (ω * f x : ℝ)))
          - Complex.exp (I * (ω * f x0 : ℝ)) * spPrefactor f x0 ω
            * ∑ j ∈ Finset.range k, ((ω ^ j : ℝ) : ℂ)⁻¹ * spCoeff f u x0 j‖
        ≤ C * ω ^ (-(k : ℤ)) * U

/-- Sanity check of the normalisation: the `j = 0` coefficient is `u(x₀)`. -/
theorem spCoeff_zero (f : ℝ → ℝ) (u : ℝ → ℂ) (x0 : ℝ) : spCoeff f u x0 0 = u x0 := by
  simp [spCoeff]

end ThreeTen
end DirichletDivisor
