module

public import DirichletDivisor.FrequencyLocalized.Lemma55LargeBand

@[expose] public section

set_option linter.style.whitespace false

/-!
# A weighted family of Lemma 5.5 integrals

Hiary applies Lemma 5.5 term by term: in §4.2 to the `O(Λ)` terms of the length-cut sum, and in
§4.3 to the tail subsums, `O(Λ²)` terms, each `y`-integral carrying at most one saddle point.  Both
consumers want the *same* shape — a weighted sum over a finite index set, with every parameter
varying by index — so this file packages it once, exactly as `airyApprox_family_sum` does for the
`(5.27)` integrals.

Each term is discharged by `lemma55_large_beta_band_closed`, so the family statement needs no Airy
hypothesis either: only `β > 0`, `θ ≠ 0`, `K > 0`, `w ≥ 0`, and the two parameter conditions
`4√β ≤ K|θ|` and `64K^{2j+6} ≤ ε²·K√β|θ|` per index.

The margins `g i` come out existentially per index and are collected into a function by `choose!`,
which is what lets the error be stated as a single sum.  A caller that needs a *uniform* `g` — a
ledger fixing one margin for the whole family — can take `g := ⨆ i ∈ s, g i` afterwards, since the
band error is monotone in `g` only through `quadFarErr`, whose monotonicity in the margin is not
proved here.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- **A weighted family of `β ≥ L` band integrals, evaluated.** -/
theorem lemma55_large_band_family {ι : Type*} (s : Finset ι)
    (ηf αf βf θf cf Kf wf εf εAf : ι → ℝ) (jf : ι → ℕ) (wt : ι → ℂ)
    (hβ : ∀ i ∈ s, 0 < βf i) (hK : ∀ i ∈ s, 0 < Kf i) (hθ : ∀ i ∈ s, θf i ≠ 0)
    (hw : ∀ i ∈ s, 0 ≤ wf i) (hε : ∀ i ∈ s, 0 < εf i) (hεA : ∀ i ∈ s, 0 < εAf i)
    (h4 : ∀ i ∈ s, 4 * Real.sqrt (βf i) ≤ Kf i * |θf i|)
    (hcond : ∀ i ∈ s, 64 * (Kf i) ^ (2 * jf i + 6) ≤
      (εf i) ^ 2 * (Kf i * Real.sqrt (βf i) * |θf i|)) :
    ∃ g : ι → ℝ, (∀ i ∈ s, 0 < g i) ∧
      (∀ i ∈ s, quadBudgetOK (βf i) (θf i) (Kf i) (g i) (jf i) (εf i)) ∧ ∃ v : ℂ,
      ‖(∑ i ∈ s, wt i * ∫ y in (0:ℝ)..(Kf i),
            quadOuterTermLin (ηf i) (αf i) (βf i) (θf i) (cf i) (wf i) (jf i) y) - v‖ ≤
        ∑ i ∈ s, ‖wt i‖ *
          lemma55LargeErrAbs (βf i) (θf i) (Kf i) (wf i) (g i) (εf i) (εAf i) (jf i) := by
  classical
  have hband : ∀ i ∈ s, ∃ g : ℝ, 0 < g ∧ quadBudgetOK (βf i) (θf i) (Kf i) g (jf i) (εf i) ∧ ∃ v : ℂ,
      ‖(∫ y in (0:ℝ)..(Kf i),
          quadOuterTermLin (ηf i) (αf i) (βf i) (θf i) (cf i) (wf i) (jf i) y) - v‖ ≤
        lemma55LargeErrAbs (βf i) (θf i) (Kf i) (wf i) g (εf i) (εAf i) (jf i) := by
    intro i hi
    exact lemma55_large_beta_band_closed (ηf i) (αf i) (βf i) (θf i) (cf i) (Kf i) (wf i)
      (εf i) (εAf i) (jf i) (hβ i hi) (hK i hi) (hθ i hi) (hw i hi) (hε i hi) (hεA i hi)
      (h4 i hi) (hcond i hi)
  choose! g hg hbud hv using hband
  refine ⟨g, hg, hbud, ?_⟩
  exact approx_weighted_sum s
    (fun i => ∫ y in (0:ℝ)..(Kf i),
      quadOuterTermLin (ηf i) (αf i) (βf i) (θf i) (cf i) (wf i) (jf i) y)
    wt
    (fun i => lemma55LargeErrAbs (βf i) (θf i) (Kf i) (wf i) (g i) (εf i) (εAf i) (jf i))
    hv

end ThreeTen
end DirichletDivisor
