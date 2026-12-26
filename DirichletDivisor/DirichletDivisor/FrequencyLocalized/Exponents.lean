module

public import Mathlib

set_option linter.style.whitespace false

@[expose] public section

/-!
# The `3/10` exponent balance (`notes/old_notes/3-10_conditional_case.md` §6, §8)

Write `L = N^λ` (smoothing half-width) and `Y = N^y` (retained columns), so that
`Q = N/Y² = N^{1-2y}` and `M = N^{1-2λ+o(1)}`.  The four cost exponents of the
architecture are (eq. 6.1)

| component                          | exponent            |
|------------------------------------|---------------------|
| local smoothing correction         | `λ`                 |
| low-side Farey forest              | `2/3 - y`           |
| base table / block queries         | `(3/4)(1 - 2λ)`     |
| restricted cubic-coordinate term   | `3y - λ - 1/2`      |

This file proves, purely in exponent arithmetic:
* `balance`        : at `(λ, y) = (3/10, 11/30)` all four equal `3/10`;
* `max_ge`         : for every `(λ, y)` the largest of them is `≥ 3/10`;
* `balance_unique` : `(3/10, 11/30)` is the only point where all four are `≤ 3/10`;
* `not_four_fifteen` : no choice of `(λ, y)` brings this architecture to `4/15`;
* the side margins used by the block construction (curvature `-1/3`, quartic
  coefficient `-1/6`, block aspect `-1/5`, active endpoint rows `1/15`).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Exponent of the local smoothing correction (`L` integers to factor). -/
noncomputable def eCorr (lam _y : ℝ) : ℝ := lam

/-- Exponent of the low-side forest `N^{1/6} √Q` with `Q = N^{1-2y}`. -/
noncomputable def eLow (_lam y : ℝ) : ℝ := 2 / 3 - y

/-- Exponent of the base table / block-query count `M^{3/4}`, `M = N^{1-2λ}`. -/
noncomputable def eBase (lam _y : ℝ) : ℝ := 3 / 4 * (1 - 2 * lam)

/-- Exponent of the restricted cubic-coordinate term `√N Q^{-3/2} M^{1/2}`. -/
noncomputable def eCubic (lam y : ℝ) : ℝ := 3 * y - lam - 1 / 2

/-- `Q = N^{1-2y}`. -/
noncomputable def eQ (y : ℝ) : ℝ := 1 - 2 * y

/-- `M = N^{1-2λ}` (up to `N^{o(1)}`). -/
noncomputable def eM (lam : ℝ) : ℝ := 1 - 2 * lam

/-- The low-side exponent is `1/6 + (1/2)·eQ`. -/
theorem eLow_eq (lam y : ℝ) : eLow lam y = 1 / 6 + eQ y / 2 := by
  unfold eLow eQ
  ring

/-- The cubic-coordinate exponent is `1/2 - (3/2)·eQ + (1/2)·eM`. -/
theorem eCubic_eq (lam y : ℝ) : eCubic lam y = 1 / 2 - 3 / 2 * eQ y + eM lam / 2 := by
  unfold eCubic eQ eM
  ring

/-- The base exponent is `(3/4)·eM`. -/
theorem eBase_eq (lam y : ℝ) : eBase lam y = 3 / 4 * eM lam := by
  unfold eBase eM
  ring

/-- **Balance (6.2).**  At `λ = 3/10`, `y = 11/30` all four exponents equal `3/10`. -/
theorem balance :
    eCorr (3 / 10) (11 / 30) = 3 / 10 ∧ eLow (3 / 10) (11 / 30) = 3 / 10 ∧
      eBase (3 / 10) (11 / 30) = 3 / 10 ∧ eCubic (3 / 10) (11 / 30) = 3 / 10 := by
  unfold eCorr eLow eBase eCubic
  refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num

/-- At the balance point `Q = N^{4/15}` and `M = N^{2/5}`. -/
theorem balance_QM : eQ (11 / 30) = 4 / 15 ∧ eM (3 / 10) = 2 / 5 := by
  unfold eQ eM
  constructor <;> norm_num

/-- **Lower envelope.**  The correction and base-table exponents alone force `3/10`:
if both are at most `θ` then `θ ≥ 3/10`. -/
theorem corr_base_ge (lam y θ : ℝ) (h1 : eCorr lam y ≤ θ) (h3 : eBase lam y ≤ θ) :
    3 / 10 ≤ θ := by
  unfold eCorr at h1
  unfold eBase at h3
  linarith

/-- For every `(λ, y)` the largest of the four exponents is at least `3/10`. -/
theorem max_ge (lam y : ℝ) :
    3 / 10 ≤ max (max (eCorr lam y) (eLow lam y)) (max (eBase lam y) (eCubic lam y)) := by
  apply corr_base_ge lam y
  · exact le_trans (le_max_left _ _) (le_max_left _ _)
  · exact le_trans (le_max_left _ _) (le_max_right _ _)

/-- **Uniqueness.**  If all four exponents are at most `3/10` then `(λ, y) = (3/10, 11/30)`. -/
theorem balance_unique (lam y : ℝ)
    (h1 : eCorr lam y ≤ 3 / 10) (h2 : eLow lam y ≤ 3 / 10)
    (h3 : eBase lam y ≤ 3 / 10) (h4 : eCubic lam y ≤ 3 / 10) :
    lam = 3 / 10 ∧ y = 11 / 30 := by
  unfold eCorr at h1
  unfold eLow at h2
  unfold eBase at h3
  unfold eCubic at h4
  have hl : lam = 3 / 10 := by linarith
  refine ⟨hl, ?_⟩
  subst hl
  linarith

/-- **`4/15` is out of reach by tuning (§8).**  No `(λ, y)` makes both the correction and
the base table cost at most `N^{4/15}`. -/
theorem not_four_fifteen (lam y : ℝ) :
    ¬ (eCorr lam y ≤ 4 / 15 ∧ eBase lam y ≤ 4 / 15) := by
  rintro ⟨h1, h3⟩
  have := corr_base_ge lam y (4 / 15) h1 h3
  norm_num at this

/-- (8.1): at the `4/15` low-side balance `M = N^{7/15}`, a high evaluator of cost `M^γ`
fits in `N^{4/15}` only if `γ ≤ 4/7`. -/
theorem four_fifteen_gamma (γ : ℝ) (h : γ * (7 / 15) ≤ 4 / 15) : γ ≤ 4 / 7 := by
  linarith

/-! ## Side margins at the balance point (`Q = N^{4/15}`, `M = N^{2/5}`, `L = N^{3/10}`) -/

/-- Curvature (4.13): `N / Q^5 = N^{-1/3}`. -/
theorem curvature_margin : (1 : ℝ) - 5 * eQ (11 / 30) = -(1 / 3) := by
  unfold eQ
  norm_num

/-- Quartic coefficient (4.7): `√N Q^{-5/2} = N^{-1/6}`. -/
theorem quartic_margin : (1 / 2 : ℝ) - 5 / 2 * eQ (11 / 30) = -(1 / 6) := by
  unfold eQ
  norm_num

/-- Block aspect (4.14): `K/B ≤ Q^{-3/4} = N^{-1/5}`. -/
theorem aspect_margin : -(3 / 4 : ℝ) * eQ (11 / 30) = -(1 / 5) := by
  unfold eQ
  norm_num

/-- Active endpoint rows (§3 of the B-process note): `n ≤ Y/h = N^{y-λ} = N^{1/15}`. -/
theorem endpoint_rows : (11 / 30 : ℝ) - 3 / 10 = 1 / 15 := by
  norm_num

/-- Top-shell table terms (4.11): `M^{3/4}` and `√N Q^{-3/2} M^{1/2}` both have exponent
`3/10`. -/
theorem top_shell_terms :
    3 / 4 * eM (3 / 10) = 3 / 10 ∧
      1 / 2 - 3 / 2 * eQ (11 / 30) + eM (3 / 10) / 2 = 3 / 10 := by
  unfold eM eQ
  constructor <;> norm_num

/-- Low side (5.3): `N^{1/6} √Q = N^{3/10}` at `Q = N^{4/15}`. -/
theorem low_side_margin : (1 / 6 : ℝ) + eQ (11 / 30) / 2 = 3 / 10 := by
  unfold eQ
  norm_num


/-! ## Degree-two reciprocal table: multiscale exponent constraints

These are the LP consequences recorded in
`notes/old_notes/3-10_dyadic_frequency_position_bands.md` §3 and §8.
They describe the degree-two reciprocal-column evaluator, not the
balanced-region degree-six block evaluator above.
-/

/-- Column-phase block constraint: curvature, query count, and direct treatment
of columns below the table threshold force `eta + 1/4 ≤ theta`. -/
theorem column_block_ge (eta x k theta : ℝ)
    (hcurv : eta + 1 + 3 * k ≤ 4 * x)
    (hblock : eta + x - k ≤ theta)
    (hdirect : x ≤ theta) :
    eta + 1 / 4 ≤ theta := by
  linarith

/-- Multiscale band balance: the degree-two table, widest position band, and
unchanged low-side forest force the exponent `11/36`. -/
theorem dyadic_band_ge (eta y theta : ℝ)
    (htable : eta + 1 / 4 ≤ theta)
    (hband : y - eta ≤ theta)
    (hlow : 2 / 3 - y ≤ theta) :
    11 / 36 ≤ theta := by
  linarith

end ThreeTen
end DirichletDivisor
