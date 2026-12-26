module

public import Mathlib
public import DirichletDivisor.ThreeTen.Exponents

set_option linter.style.whitespace false

@[expose] public section

/-!
# The missing fifth exponent: the balanced dual region

`Exponents.lean` balances four costs (correction `λ`, low forest `2/3 - y`, base table
`(3/4)(1 - 2λ)`, restricted cubic coordinate `3y - λ - 1/2`) and finds the unique point
`(λ, y) = (3/10, 11/30)`.  That architecture charges the lens `a, b > Y` to the `m ≤ P` low
forest, which is false asymptotically (`notes/old_notes/3-10_lens_partition.md` §8: lens branch nodes
with `m > P`).  The lens high part is the **balanced dual region** (`k/n ∈ [1/Q, Q]`), whose
known evaluators are Li-type tables.

This file adds that region as a fifth exponent and records, in pure exponent arithmetic:

* `eBal β γ λ = β + γ (1 - 2λ)`: a balanced evaluator of cost `N^β M^γ`, `M = N^{1-2λ}`.
* `li_balance`, `li_max_ge`: with Li's shell cost `N^{1/22} M^{17/22}` the five-way optimum
  is exactly `9/28`, attained e.g. at `(λ, y) = (9/28, 5/14)`.
* `threeTen_iff`: the architecture reaches `3/10` **iff** the balanced evaluator satisfies
  `β + (2/5) γ ≤ 3/10` (i.e. it handles `M = N^{2/5}` in `N^{3/10}`).
* `li_misses`: Li's evaluator gives `39/110 > 3/10` at that point.
* `saving_needed`: shaving `N^δ` off Li's balanced cost gives at best `9/28 - 11δ/28`;
  `3/10` needs `δ ≥ 3/55`.
* `ideal_block_ge`: even with **free** (polylog) evaluation of degree-`d` blocks, curvature
  alone forces `θ ≥ (d+3)/(4d+6)`; so `d ≤ 5` cannot reach `3/10` (`low_degree_misses`),
  and `d = 6` is exactly `3/10`.
* `full_key_table_ge`: any table that stores every residue of the first three Taylor keys
  (`K · K² · K³` entries) forces `θ ≥ 6/19 > 3/10`.

These are statements about cost *models* (as in `Exponents.lean`), not about algorithms.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Exponent of a balanced-region evaluator costing `N^β M^γ` with `M = N^{1-2λ}`. -/
noncomputable def eBal (β γ lam : ℝ) : ℝ := β + γ * (1 - 2 * lam)

/-- Li's dominant shell cost `N^{1/22} M^{17/22}`. -/
noncomputable def eLi (lam : ℝ) : ℝ := eBal (1 / 22) (17 / 22) lam

/-! ## Li's evaluator: the five-way optimum is `9/28` -/

/-- **Balance with Li's evaluator.**  At `(λ, y) = (9/28, 5/14)` all five exponents are
`≤ 9/28`, with the correction and Li terms equal to `9/28`. -/
theorem li_balance :
    eLi (9 / 28) = 9 / 28 ∧
      2 / 3 - (5 / 14 : ℝ) ≤ 9 / 28 ∧ 3 / 4 * (1 - 2 * (9 / 28 : ℝ)) ≤ 9 / 28 ∧
      3 * (5 / 14 : ℝ) - 9 / 28 - 1 / 2 ≤ 9 / 28 := by
  unfold eLi eBal
  refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num

/-- **Lower envelope with Li's evaluator.**  The correction and the Li term alone force `9/28`. -/
theorem li_max_ge (lam θ : ℝ) (hcorr : lam ≤ θ) (hli : eLi lam ≤ θ) : 9 / 28 ≤ θ := by
  unfold eLi eBal at hli
  linarith

/-! ## What `3/10` requires of the balanced evaluator -/

/-- The complete five-exponent criterion for reaching 3/10.
Necessity uses balance_unique; sufficiency uses the four equalities in Exponents.balance. -/
theorem threeTen_iff (β γ : ℝ) :
    (∀ lam y : ℝ, eCorr lam y ≤ 3 / 10 → eLow lam y ≤ 3 / 10 →
        eBase lam y ≤ 3 / 10 → eCubic lam y ≤ 3 / 10 →
        eBal β γ lam ≤ 3 / 10 →
        lam = 3 / 10 ∧ y = 11 / 30 ∧ β + 2 / 5 * γ ≤ 3 / 10) ∧
    (β + 2 / 5 * γ ≤ 3 / 10 →
        eCorr (3 / 10) (11 / 30) ≤ 3 / 10 ∧
        eLow (3 / 10) (11 / 30) ≤ 3 / 10 ∧
        eBase (3 / 10) (11 / 30) ≤ 3 / 10 ∧
        eCubic (3 / 10) (11 / 30) ≤ 3 / 10 ∧
        eBal β γ (3 / 10) ≤ 3 / 10) := by
  have e : eBal β γ (3 / 10) = β + 2 / 5 * γ := by
    unfold eBal
    ring
  refine ⟨fun lam y h1 h2 h3 h4 h5 => ?_, fun h => ?_⟩
  · obtain ⟨hl, hy⟩ := balance_unique lam y h1 h2 h3 h4
    subst hl
    refine ⟨rfl, hy, ?_⟩
    rw [e] at h5
    exact h5
  · obtain ⟨b1, b2, b3, b4⟩ := balance
    refine ⟨b1.le, b2.le, b3.le, b4.le, ?_⟩
    rw [e]
    exact h

/-- **Li misses.**  At `M = N^{2/5}` Li's balanced cost has exponent `39/110 > 3/10`. -/
theorem li_misses : eLi (3 / 10) = 39 / 110 ∧ (3 / 10 : ℝ) < 39 / 110 := by
  unfold eLi eBal
  constructor <;> norm_num

/-- **The saving `3/10` needs.**  If the balanced cost is Li's minus `δ` in the exponent,
the correction and balanced terms force `θ ≥ 9/28 - (11/28) δ`. -/
theorem saving_ge (δ lam θ : ℝ) (hcorr : lam ≤ θ) (hbal : eLi lam - δ ≤ θ) :
    9 / 28 - 11 / 28 * δ ≤ θ := by
  unfold eLi eBal at hbal
  linarith

/-- Reaching `θ = 3/10` that way needs `δ ≥ 3/55`. -/
theorem saving_needed (δ lam : ℝ) (hcorr : lam ≤ 3 / 10) (hbal : eLi lam - δ ≤ 3 / 10) :
    3 / 55 ≤ δ := by
  have := saving_ge δ lam (3 / 10) hcorr hbal
  linarith

/-! ## Block-evaluator barriers -/

/-- **Free blocks of degree `d`.**  Top shell `X = M = N^{1-2λ}`, blocks of length `N^k`.
The `(d+1)`-st Taylor coefficient `√N X^{-d/2} K^{d+1}` must be `≤ 1` (curvature,
`hcurv`), the block count `X/K` is at most `N^θ` (`hblock`), and the correction is
`N^λ ≤ N^θ`.  Then `θ ≥ (d+3)/(4d+6)`. -/
theorem ideal_block_ge (d : ℕ) (lam k θ : ℝ)
    (hcurv : 2 * ((d : ℝ) + 1) * k ≤ (d : ℝ) * (1 - 2 * lam) - 1)
    (hblock : (1 - 2 * lam) - k ≤ θ) (hcorr : lam ≤ θ) :
    ((d : ℝ) + 3) / (4 * (d : ℝ) + 6) ≤ θ := by
  have hd : (0 : ℝ) ≤ (d : ℝ) := Nat.cast_nonneg d
  have h1 : 2 * ((d : ℝ) + 1) * ((1 - 2 * lam) - k) ≤ 2 * ((d : ℝ) + 1) * θ :=
    mul_le_mul_of_nonneg_left hblock (by positivity)
  have h2 : 2 * ((d : ℝ) + 2) * lam ≤ 2 * ((d : ℝ) + 2) * θ :=
    mul_le_mul_of_nonneg_left hcorr (by positivity)
  have hpos : (0 : ℝ) < 4 * (d : ℝ) + 6 := by positivity
  rw [div_le_iff₀ hpos]
  nlinarith [h1, h2, hcurv]

/-- Degree `≤ 5` blocks cannot reach `3/10`, even if every block is free. -/
theorem low_degree_misses (d : ℕ) (hd : d ≤ 5) :
    (3 / 10 : ℝ) < ((d : ℝ) + 3) / (4 * (d : ℝ) + 6) := by
  have hd' : (d : ℝ) ≤ 5 := by exact_mod_cast hd
  have hd0 : (0 : ℝ) ≤ (d : ℝ) := Nat.cast_nonneg d
  have hpos : (0 : ℝ) < 4 * (d : ℝ) + 6 := by positivity
  rw [lt_div_iff₀ hpos]
  linarith

/-- Degree `6` free blocks give exactly `3/10`. -/
theorem degree_six : (((6 : ℕ) : ℝ) + 3) / (4 * ((6 : ℕ) : ℝ) + 6) = 3 / 10 := by
  norm_num

/-- **Full-key tables.**  A table storing every residue of the first three Taylor keys has
`K · K² · K³ = N^{6k}` entries; with block count `X/K`, `X = N^{1-2λ}`, and correction
`N^λ`, all `≤ N^θ`: then `θ ≥ 6/19`. -/
theorem full_key_table_ge (lam k θ : ℝ) (htable : 6 * k ≤ θ)
    (hblock : (1 - 2 * lam) - k ≤ θ) (hcorr : lam ≤ θ) : 6 / 19 ≤ θ := by
  linarith

/-- `6/19 > 3/10`: full-key tables cannot reach `3/10`. -/
theorem full_key_table_misses : (3 / 10 : ℝ) < 6 / 19 := by norm_num

/-! ## A cheaper correction instead of a faster balanced evaluator -/

/-- **Correction speed-up needed with Li's table.**  Keep Li's balanced evaluator but suppose the
local correction (`L = N^λ` defect values) costs only `N^{cλ}`.  Reaching `3/10` forces
`c ≤ 17/19`. -/
theorem cheap_corr_needed (c lam : ℝ) (hc : c * lam ≤ 3 / 10) (hli : eLi lam ≤ 3 / 10) :
    c ≤ 17 / 19 := by
  unfold eLi eBal at hli
  have hlam : 57 / 170 ≤ lam := by linarith
  by_contra hcon
  have hcon' : 17 / 19 < c := not_le.mp hcon
  nlinarith [mul_pos (sub_pos.mpr hcon') (by linarith : (0 : ℝ) < lam)]

/-- **And it suffices.**  At `λ = 57/170`, `y = 11/30`, a correction of cost `N^{cλ}` with
`c ≤ 17/19` and Li's table put every exponent at most `3/10`. -/
theorem cheap_corr_suffices (c : ℝ) (hc : c ≤ 17 / 19) :
    eLi (57 / 170) = 3 / 10 ∧ c * (57 / 170) ≤ 3 / 10 ∧
      eLow (57 / 170) (11 / 30) ≤ 3 / 10 ∧ eBase (57 / 170) (11 / 30) ≤ 3 / 10 ∧
      eCubic (57 / 170) (11 / 30) ≤ 3 / 10 := by
  refine ⟨?_, by linarith, ?_, ?_, ?_⟩
  · unfold eLi eBal
    norm_num
  · unfold eLow
    norm_num
  · unfold eBase
    norm_num
  · unfold eCubic
    norm_num

/-- The degree-6 block plan of `BlockPlan.lean` makes `N^{1/14} M^{4/7}` calls; with free calls
that is exactly `3/10` at `M = N^{2/5}`. -/
theorem blockPlan_exponent : eBal (1 / 14) (4 / 7) (3 / 10) = 3 / 10 := by
  unfold eBal
  norm_num

end ThreeTen
end DirichletDivisor
