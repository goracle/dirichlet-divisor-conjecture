module

public import Mathlib

set_option linter.style.whitespace false

@[expose] public section

/-!
# The compact smoothing correction (`notes/old_notes/3-10_conditional_case.md` §2, eq. 2.2)

Let `ψ` be a probability measure on `ℝ`, a.e. supported in `[-L, L]`, with mean zero
(the `r`-fold box spline `ψ_L` is one).  For the ramp `u₊ = max u 0` put
`E(u) = ∫ (u + t)₊ dψ(t) - u₊`.

* `defect_eq_zero_of_ge`, `defect_eq_zero_of_le` : `E(u) = 0` for `u ≥ L` and `u ≤ -L`;
* `defect_nonneg` : `E ≥ 0` (convexity of the ramp, mean zero);
* `smoothing_correction` : for ANY finite family of ramps `w_i (T - p_i)₊`,
  smoothed minus sharp equals `Σ_{|N - p_i| < L} w_i E(N - p_i)` — only the `O(L)`
  positions within `L` of `N` survive;
* `partialRiesz_smoothing_correction` : the instance `p_{(a,b)} = ab`, `a ≤ Y`, which is
  eq. (2.2) written over divisor pairs (grouping pairs with `ab = m` gives the `d_Y(m)`
  form).  The sign is `smoothed - sharp = +Σ E ≥ 0`, i.e. `c_L(v) = -E_L(-v)` as corrected
  in `3-10_analytic_pipeline_checks.md` §1.
-/

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-- A mean-zero probability measure a.e. supported in `[-L, L]`. -/
structure CompactMeanZero (ψ : Measure ℝ) (L : ℝ) : Prop where
  prob : IsProbabilityMeasure ψ
  supp : ∀ᵐ t ∂ψ, |t| ≤ L
  integ : Integrable (fun t : ℝ => t) ψ
  mean : ∫ t, t ∂ψ = 0

/-- Smoothing defect of the ramp: `E(u) = ∫ (u + t)₊ dψ - u₊`. -/
noncomputable def defect (ψ : Measure ℝ) (u : ℝ) : ℝ :=
  ∫ t, max (u + t) 0 ∂ψ - max u 0

theorem CompactMeanZero.integral_add {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L)
    (u : ℝ) : ∫ t, (u + t) ∂ψ = u := by
  have := h.prob
  rw [MeasureTheory.integral_add (integrable_const u) h.integ, h.mean]
  simp

theorem CompactMeanZero.integrable_ramp {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L)
    (u : ℝ) : Integrable (fun t => max (u + t) 0) ψ := by
  have := h.prob
  have hI : Integrable (fun t : ℝ => u + t) ψ := (integrable_const u).add h.integ
  exact hI.pos_part

/-- `E(u) = 0` for `u ≥ L`: the ramp is linear on the support. -/
theorem defect_eq_zero_of_ge {ψ : Measure ℝ} {L u : ℝ} (h : CompactMeanZero ψ L)
    (hL : 0 ≤ L) (hu : L ≤ u) : defect ψ u = 0 := by
  have hcongr : ∫ t, max (u + t) 0 ∂ψ = ∫ t, (u + t) ∂ψ := by
    apply integral_congr_ae
    filter_upwards [h.supp] with t ht
    have ht' : -L ≤ t := (abs_le.mp ht).1
    show max (u + t) 0 = u + t
    exact max_eq_left (by linarith)
  unfold defect
  rw [hcongr, h.integral_add u, max_eq_left (show (0 : ℝ) ≤ u by linarith)]
  ring

/-- `E(u) = 0` for `u ≤ -L`: the ramp vanishes on the support. -/
theorem defect_eq_zero_of_le {ψ : Measure ℝ} {L u : ℝ} (h : CompactMeanZero ψ L)
    (hL : 0 ≤ L) (hu : u ≤ -L) : defect ψ u = 0 := by
  have hcongr : ∫ t, max (u + t) 0 ∂ψ = ∫ _t, (0 : ℝ) ∂ψ := by
    apply integral_congr_ae
    filter_upwards [h.supp] with t ht
    have ht' : t ≤ L := (abs_le.mp ht).2
    show max (u + t) 0 = 0
    exact max_eq_right (by linarith)
  unfold defect
  rw [hcongr, integral_zero, max_eq_right (show u ≤ (0 : ℝ) by linarith)]
  ring

/-- `E(u) = 0` whenever `L ≤ |u|`. -/
theorem defect_eq_zero_of_abs {ψ : Measure ℝ} {L u : ℝ} (h : CompactMeanZero ψ L)
    (hL : 0 ≤ L) (hu : L ≤ |u|) : defect ψ u = 0 := by
  rcases le_or_gt 0 u with h0 | h0
  · rw [abs_of_nonneg h0] at hu
    exact defect_eq_zero_of_ge h hL hu
  · rw [abs_of_neg h0] at hu
    exact defect_eq_zero_of_le h hL (by linarith)

/-- `E ≥ 0`: the ramp is convex and `ψ` has mean zero. -/
theorem defect_nonneg {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L) (u : ℝ) :
    0 ≤ defect ψ u := by
  have hI : Integrable (fun t : ℝ => u + t) ψ := by
    have := h.prob
    exact (integrable_const u).add h.integ
  have h1 : u ≤ ∫ t, max (u + t) 0 ∂ψ := by
    calc u = ∫ t, (u + t) ∂ψ := (h.integral_add u).symm
      _ ≤ ∫ t, max (u + t) 0 ∂ψ :=
          integral_mono hI (h.integrable_ramp u) (fun t => le_max_left _ _)
  have h2 : 0 ≤ ∫ t, max (u + t) 0 ∂ψ :=
    integral_nonneg (fun t => le_max_right _ _)
  unfold defect
  have := max_le h1 h2
  linarith

/-- `E(u) ≤ L`: smoothing moves a ramp by at most the support radius. -/
theorem defect_le {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L) (hL : 0 ≤ L) (u : ℝ) :
    defect ψ u ≤ L := by
  have := h.prob
  have hmono : ∫ t, max (u + t) 0 ∂ψ ≤ ∫ _t, (max u 0 + L) ∂ψ := by
    apply integral_mono_ae (h.integrable_ramp u) (integrable_const _)
    filter_upwards [h.supp] with t ht
    have ht' : t ≤ L := (abs_le.mp ht).2
    show max (u + t) 0 ≤ max u 0 + L
    apply max_le
    · have := le_max_left u 0
      linarith
    · have := le_max_right u 0
      linarith
  have hc : ∫ _t, (max u 0 + L) ∂ψ = max u 0 + L := by simp
  unfold defect
  linarith

/-- **Smoothing correction (2.2), generic form.**  For any finite family of ramps
`w_i (T - p_i)₊`, smoothing in `T` at `T = N` changes the sum exactly by
`Σ_{|N - p_i| < L} w_i E(N - p_i)`. -/
theorem smoothing_correction {ι : Type*} {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L)
    (hL : 0 ≤ L) (F : Finset ι) (w pos : ι → ℝ) (N : ℝ) :
    ∫ t, (∑ i ∈ F, w i * max (N + t - pos i) 0) ∂ψ - ∑ i ∈ F, w i * max (N - pos i) 0
      = ∑ i ∈ F.filter (fun i => |N - pos i| < L), w i * defect ψ (N - pos i) := by
  have hshift : ∀ i, (fun t => w i * max (N + t - pos i) 0)
      = fun t => w i * max ((N - pos i) + t) 0 := by
    intro i
    funext t
    rw [show N + t - pos i = (N - pos i) + t by ring]
  have hint : ∫ t, (∑ i ∈ F, w i * max (N + t - pos i) 0) ∂ψ
      = ∑ i ∈ F, w i * ∫ t, max ((N - pos i) + t) 0 ∂ψ := by
    have hInt : ∀ i ∈ F, Integrable (fun t => w i * max (N + t - pos i) 0) ψ := by
      intro i _
      have hi := (h.integrable_ramp (N - pos i)).const_mul (w i)
      rw [hshift i]
      exact hi
    rw [integral_finsetSum F hInt]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [hshift i, integral_const_mul]
  have hfull : ∫ t, (∑ i ∈ F, w i * max (N + t - pos i) 0) ∂ψ - ∑ i ∈ F, w i * max (N - pos i) 0
      = ∑ i ∈ F, w i * defect ψ (N - pos i) := by
    rw [hint, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    unfold defect
    ring
  rw [hfull]
  symm
  apply Finset.sum_filter_of_ne
  intro i _ hne
  by_contra hfar
  push Not at hfar
  apply hne
  rw [defect_eq_zero_of_abs h hL hfar, mul_zero]

/-- With nonnegative weights, smoothing never decreases the ramp sum. -/
theorem smoothing_ge {ι : Type*} {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L)
    (hL : 0 ≤ L) (F : Finset ι) (w pos : ι → ℝ) (hw : ∀ i ∈ F, 0 ≤ w i) (N : ℝ) :
    ∑ i ∈ F, w i * max (N - pos i) 0 ≤ ∫ t, (∑ i ∈ F, w i * max (N + t - pos i) 0) ∂ψ := by
  have hc := smoothing_correction h hL F w pos N
  have hnn : 0 ≤ ∑ i ∈ F.filter (fun i => |N - pos i| < L), w i * defect ψ (N - pos i) := by
    apply Finset.sum_nonneg
    intro i hi
    exact mul_nonneg (hw i (Finset.mem_filter.mp hi).1) (defect_nonneg h _)
  linarith

/-- The partial first-Riesz mean over a box of pairs, `Σ_{a ≤ Y, b ≤ X} (T - ab)₊`.
For `X ≥ T` this is `𝓡_Y(T) = Σ_{a ≤ Y} Σ_{b ≥ 1} (T - ab)₊`. -/
noncomputable def partialRieszBox (Y X : ℕ) (T : ℝ) : ℝ :=
  ∑ p ∈ Finset.Icc 1 Y ×ˢ Finset.Icc 1 X, max (T - ((p.1 * p.2 : ℕ) : ℝ)) 0

/-- **(2.2) over divisor pairs.**  Smoothed minus sharp partial Riesz mean is the sum of
the defect over the pairs `(a, b)`, `a ≤ Y`, with `|N - ab| < L`; each term is in `[0, L]`. -/
theorem partialRiesz_smoothing_correction {ψ : Measure ℝ} {L : ℝ} (h : CompactMeanZero ψ L)
    (hL : 0 ≤ L) (Y X : ℕ) (N : ℝ) :
    ∫ t, partialRieszBox Y X (N + t) ∂ψ - partialRieszBox Y X N
      = ∑ p ∈ (Finset.Icc 1 Y ×ˢ Finset.Icc 1 X).filter
          (fun p => |N - ((p.1 * p.2 : ℕ) : ℝ)| < L),
          defect ψ (N - ((p.1 * p.2 : ℕ) : ℝ)) := by
  have hc := smoothing_correction h hL (Finset.Icc 1 Y ×ˢ Finset.Icc 1 X) (fun _ => (1 : ℝ))
    (fun p => ((p.1 * p.2 : ℕ) : ℝ)) N
  unfold partialRieszBox
  simpa only [one_mul] using hc

end ThreeTen
end DirichletDivisor
