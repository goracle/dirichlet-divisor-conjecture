module
public import DirichletDivisor.GaussLegendre

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor

open Finset

/-! # Composite panel rule (the "`J` panels of `p`-point Gauss–Legendre" of §4)

One panel `[a, a+h]` is the affine image of `[0,1]`; its Bernstein ellipse is the image of `E₂`
under `z ↦ a + h z`.  We rescale `quad_error_of_posRule` to a panel (`panel_error`: error at most
`h · 4 M 2^{-D}`) and sum over panels (`composite_quad_error`).  The analytic input on each panel
is exactly the one of the note: `f` holomorphic near, and bounded by `M_j` on, the panel ellipse.
-/

/-- Error of the rescaled rule on one panel `[a, a + h]`. -/
theorem panel_error {D : ℕ} (R : PosRule D) (f : ℂ → ℂ) (a h : ℝ) (hh : 0 < h)
    (U : Set ℂ) (hU : IsOpen U) (hsub : filledE2 ⊆ U)
    (hg : DifferentiableOn ℂ (fun z : ℂ => f ((a : ℂ) + (h : ℂ) * z)) U) (M : ℝ)
    (hM : ∀ z ∈ filledE2, ‖f ((a : ℂ) + (h : ℂ) * z)‖ ≤ M) :
    ‖∑ i, ((h * R.w i : ℝ) : ℂ) * f (((a + h * R.x i : ℝ)) : ℂ)
        - ∫ t in a..(a + h), f (t : ℂ)‖ ≤ h * (4 * M * (1 / 2 : ℝ) ^ D) := by
  have hq : ‖∑ i, (R.w i : ℂ) * f ((a : ℂ) + (h : ℂ) * ((R.x i : ℝ) : ℂ))
      - ∫ t in (0 : ℝ)..1, f ((a : ℂ) + (h : ℂ) * (t : ℂ))‖ ≤ 4 * M * (1 / 2 : ℝ) ^ D :=
    quad_error_of_posRule R (fun z : ℂ => f ((a : ℂ) + (h : ℂ) * z)) U hU hg hsub M hM
  have hh0 : (h : ℂ) ≠ 0 := by exact_mod_cast hh.ne'
  have hnode : ∀ i, f (((a + h * R.x i : ℝ)) : ℂ)
      = f ((a : ℂ) + (h : ℂ) * ((R.x i : ℝ) : ℂ)) := by
    intro i
    rw [Complex.ofReal_add, Complex.ofReal_mul]
  have hS : ∑ i, ((h * R.w i : ℝ) : ℂ) * f (((a + h * R.x i : ℝ)) : ℂ)
      = (h : ℂ) * ∑ i, (R.w i : ℂ) * f ((a : ℂ) + (h : ℂ) * ((R.x i : ℝ) : ℂ)) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hnode i, Complex.ofReal_mul]
    ring
  have h1 : ∀ t : ℝ, f ((a : ℂ) + (h : ℂ) * (t : ℂ))
      = (fun x : ℝ => f (x : ℂ)) (h * t + a) := by
    intro t
    show _ = f (((h * t + a : ℝ)) : ℂ)
    rw [Complex.ofReal_add, Complex.ofReal_mul]
    congr 1
    ring
  have hint : ∫ t in (0 : ℝ)..1, f ((a : ℂ) + (h : ℂ) * (t : ℂ))
      = (h : ℂ)⁻¹ * ∫ t in a..(a + h), f (t : ℂ) := by
    rw [intervalIntegral.integral_congr (fun t _ => h1 t),
      intervalIntegral.integral_comp_mul_add (fun x : ℝ => f (x : ℂ)) hh.ne' a]
    rw [show h * 0 + a = a by ring, show h * 1 + a = a + h by ring, Complex.real_smul]
    push_cast
    ring
  have hI : ∫ t in a..(a + h), f (t : ℂ)
      = (h : ℂ) * ∫ t in (0 : ℝ)..1, f ((a : ℂ) + (h : ℂ) * (t : ℂ)) := by
    rw [hint]
    field_simp
  have heq : ∑ i, ((h * R.w i : ℝ) : ℂ) * f (((a + h * R.x i : ℝ)) : ℂ)
        - ∫ t in a..(a + h), f (t : ℂ)
      = (h : ℂ) * (∑ i, (R.w i : ℂ) * f ((a : ℂ) + (h : ℂ) * ((R.x i : ℝ) : ℂ))
        - ∫ t in (0 : ℝ)..1, f ((a : ℂ) + (h : ℂ) * (t : ℂ))) := by
    rw [hS, hI]
    ring
  rw [heq, norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hh]
  exact mul_le_mul_of_nonneg_left hq hh.le

/-- **Composite rule error.** Panels `[a j, a (j+1)]`, `j < J`; on each panel `f` is holomorphic
near, and bounded by `M j` on, the panel's Bernstein ellipse.  The composite rule with nodes
`a j + h_j x_i` and weights `h_j w_i` has error at most `∑_j h_j · 4 M_j 2^{-D}`. -/
theorem composite_quad_error {D : ℕ} (R : PosRule D) (f : ℂ → ℂ) (J : ℕ) (a : ℕ → ℝ)
    (ha : StrictMono a)
    (hcont : ContinuousOn (fun t : ℝ => f (t : ℂ)) (Set.Icc (a 0) (a J)))
    (M : ℕ → ℝ)
    (hpanel : ∀ j, j < J → ∃ U : Set ℂ, IsOpen U ∧ filledE2 ⊆ U ∧
      DifferentiableOn ℂ
        (fun z : ℂ => f ((a j : ℂ) + ((a (j + 1) - a j : ℝ) : ℂ) * z)) U ∧
      ∀ z ∈ filledE2, ‖f ((a j : ℂ) + ((a (j + 1) - a j : ℝ) : ℂ) * z)‖ ≤ M j) :
    ‖∑ j ∈ range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * f (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ)
        - ∫ t in (a 0)..(a J), f (t : ℂ)‖
      ≤ ∑ j ∈ range J, (a (j + 1) - a j) * (4 * M j * (1 / 2 : ℝ) ^ D) := by
  have hint : ∀ k, k < J →
      IntervalIntegrable (fun t : ℝ => f (t : ℂ)) MeasureTheory.volume (a k) (a (k + 1)) := by
    intro k hk
    have hle : a k ≤ a (k + 1) := (ha (Nat.lt_succ_self k)).le
    apply ContinuousOn.intervalIntegrable
    rw [Set.uIcc_of_le hle]
    exact hcont.mono (Set.Icc_subset_Icc (ha.monotone (Nat.zero_le k))
      (ha.monotone (Nat.succ_le_of_lt hk)))
  have hsplit := intervalIntegral.sum_integral_adjacent_intervals
    (f := fun t : ℝ => f (t : ℂ)) (μ := MeasureTheory.volume) (a := a) (n := J) hint
  rw [← hsplit, ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun j hj => ?_)
  obtain ⟨U, hU, hsub, hd, hb⟩ := hpanel j (Finset.mem_range.mp hj)
  have hpos : 0 < a (j + 1) - a j := sub_pos.2 (ha (Nat.lt_succ_self j))
  have h := panel_error R f (a j) (a (j + 1) - a j) hpos U hU hsub hd (M j) hb
  rwa [show a j + (a (j + 1) - a j) = a (j + 1) by ring] at h

end DirichletDivisor
