module

public import DirichletDivisor.FrequencyLocalized.QuadFarAiry

@[expose] public section

set_option linter.style.whitespace false

/-!
# Dyadic piecing of the far region (route (B), brick 6)
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- Orientation-free approximation over adjacent pieces. -/
theorem piece_sum_approx (f : ℝ → ℂ) (hf : Continuous f) (t : ℕ → ℝ) (δ : ℕ → ℝ) (n : ℕ)
    (h : ∀ i ∈ Finset.range n, ∃ V : ℂ, ‖(∫ y in t i..t (i + 1), f y) - V‖ ≤ δ i) :
    ∃ V : ℂ, ‖(∫ y in t 0..t n, f y) - V‖ ≤ ∑ i ∈ Finset.range n, δ i := by
  induction n with
  | zero => exact ⟨0, by simp⟩
  | succ n ih =>
    obtain ⟨V1, hV1⟩ := ih (fun i hi => h i (Finset.mem_range.2
      (lt_trans (Finset.mem_range.1 hi) (Nat.lt_succ_self n))))
    obtain ⟨V2, hV2⟩ := h n (Finset.mem_range.2 (Nat.lt_succ_self n))
    refine ⟨V1 + V2, ?_⟩
    rw [← intervalIntegral.integral_add_adjacent_intervals (b := t n)
      (hf.intervalIntegrable _ _) (hf.intervalIntegrable _ _), Finset.sum_range_succ]
    calc ‖(∫ y in t 0..t n, f y) + (∫ y in t n..t (n + 1), f y) - (V1 + V2)‖
        = ‖((∫ y in t 0..t n, f y) - V1) + ((∫ y in t n..t (n + 1), f y) - V2)‖ := by
          congr 1; ring
      _ ≤ _ := (norm_add_le _ _).trans (add_le_add hV1 hV2)

/-- Flipping the orientation of an interval integral. -/
theorem approx_flip (f : ℝ → ℂ) (p q : ℝ) (V : ℂ) (δ : ℝ)
    (h : ‖(∫ y in q..p, f y) - V‖ ≤ δ) :
    ∃ W : ℂ, ‖(∫ y in p..q, f y) - W‖ ≤ δ := by
  refine ⟨-V, ?_⟩
  rw [intervalIntegral.integral_symm]
  calc ‖-(∫ y in q..p, f y) - -V‖ = ‖(∫ y in q..p, f y) - V‖ := by
        rw [← norm_neg]; congr 1; ring
    _ ≤ δ := h

/-- Level `ℓ0 (3/2)^i` and the corresponding breakpoint `t i` along `m(y) = ℓ0 + s (y - y1)`. -/
noncomputable def dyadicT (ℓ0 s y1 : ℝ) (i : ℕ) : ℝ := y1 + (ℓ0 * (3 / 2 : ℝ) ^ i - ℓ0) / s

theorem dyadic_slope (ℓ0 s y1 : ℝ) (hs : s ≠ 0) (i : ℕ) :
    s * (dyadicT ℓ0 s y1 (i + 1) - dyadicT ℓ0 s y1 i) = ℓ0 * (3 / 2 : ℝ) ^ i / 2 := by
  unfold dyadicT
  field_simp
  ring

theorem dyadic_piece_range (ℓ0 s y1 : ℝ) (hℓ : 0 < ℓ0) (hs : s ≠ 0) (i : ℕ) (y : ℝ)
    (hy : y ∈ Set.Icc (min (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1)))
      (max (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1)))) :
    0 ≤ s * (y - dyadicT ℓ0 s y1 i) ∧ s * (y - dyadicT ℓ0 s y1 i) ≤ ℓ0 * (3 / 2 : ℝ) ^ i / 2 := by
  have hk := dyadic_slope ℓ0 s y1 hs i
  have hpos : 0 < ℓ0 * (3 / 2 : ℝ) ^ i / 2 := by positivity
  set p := dyadicT ℓ0 s y1 i
  set q := dyadicT ℓ0 s y1 (i + 1)
  rcases lt_or_gt_of_ne hs with hs' | hs'
  · have hqp : q < p := by nlinarith
    rw [min_eq_right hqp.le, max_eq_left hqp.le] at hy
    constructor <;> nlinarith [hy.1, hy.2]
  · have hqp : p < q := by nlinarith
    rw [min_eq_left hqp.le, max_eq_right hqp.le] at hy
    constructor <;> nlinarith [hy.1, hy.2]

/-- **Dyadic far-region approximation.**  Along `m(y) = ℓ0 + s(y-y1)`, over the `n` dyadic pieces
`[t_i, t_{i+1}]` (levels `ℓ0 (3/2)^i`), the weighted window integral is approximated with error the sum of the
per-piece `far_airy_window` errors (here `L = ℓ_i/2`). -/
theorem dyadic_far_airy (c η4 η3 η0 : ℝ) (j : ℕ) (β w ℓ0 s y1 B : ℝ) (N n : ℕ)
    (e : ℕ → ℕ → ℕ → ℝ)
    (hℓ : 0 < ℓ0) (hs : s ≠ 0) (hβ : 0 < β) (hw : 0 ≤ w)
    (hB : ∀ i ∈ Finset.range n, ∀ y ∈ Set.Icc (min (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1)))
      (max (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1))), ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ B)
    (h : ∀ i ∈ Finset.range n, ∀ k ∈ Finset.range N, ∀ m ∈ Finset.range (k + 1),
      AiryApprox c η4 η3 η0 (j + m) (min (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1)))
        (max (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1))) (e i k m)) :
    ∃ V : ℂ, ‖(∫ y in dyadicT ℓ0 s y1 0..dyadicT ℓ0 s y1 n, airyPhaseTerm c η4 η3 η0 j y *
        ∫ x in (0 : ℝ)..w, quadPhase (-(ℓ0 + s * (y - y1))) β (x : ℂ)) - V‖ ≤
      ∑ i ∈ Finset.range n,
        (B * |dyadicT ℓ0 s y1 (i + 1) - dyadicT ℓ0 s y1 i| *
          ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i)) +
            1 / (2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i))) +
            (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ N / (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (N + 1))) +
         ∑ k ∈ Finset.range N,
          (∑ m ∈ Finset.range (k + 1),
            ‖((Nat.choose k m : ℕ) : ℂ) *
              ((s ^ k * (-(dyadicT ℓ0 s y1 i)) ^ (k - m) : ℝ) : ℂ)‖ * e i k m) /
              (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (k + 1))) := by
  set F : ℝ → ℂ := fun y => airyPhaseTerm c η4 η3 η0 j y *
        ∫ x in (0 : ℝ)..w, quadPhase (-(ℓ0 + s * (y - y1))) β (x : ℂ) with hF
  have hFc : Continuous F := by
    refine (airyPhaseTerm_continuous c η4 η3 η0 j).mul ?_
    refine intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' ?_ 0 w
    have : Continuous fun p : ℝ × ℝ => quadPhase (-(ℓ0 + s * (p.1 - y1))) β (p.2 : ℂ) :=
      (by unfold quadPhase; fun_prop)
    exact this
  refine piece_sum_approx F hFc (dyadicT ℓ0 s y1) _ n (fun i hi => ?_)
  have hℓi : 0 < ℓ0 * (3 / 2 : ℝ) ^ i := by positivity
  have hmin : min (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1)) ≤
      max (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1)) := (min_le_left _ _).trans (le_max_left _ _)
  have hfar := far_airy_window c η4 η3 η0 j
    (min (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1)))
    (max (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1))) β w (ℓ0 * (3 / 2 : ℝ) ^ i)
    (dyadicT ℓ0 s y1 i) s (ℓ0 * (3 / 2 : ℝ) ^ i / 2) B N (e i) (hB i hi) hmin hβ hw hℓi
    (fun y hy => (dyadic_piece_range ℓ0 s y1 hℓ hs i y hy).1)
    (fun y hy => (dyadic_piece_range ℓ0 s y1 hℓ hs i y hy).2)
    (h i hi)
  obtain ⟨V, hV⟩ := hfar
  have hshift : ∀ y : ℝ, ℓ0 * (3 / 2 : ℝ) ^ i + s * (y - dyadicT ℓ0 s y1 i) =
      ℓ0 + s * (y - y1) := by
    intro y; unfold dyadicT; field_simp; ring
  have hlen : max (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1)) -
      min (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1)) =
      |dyadicT ℓ0 s y1 (i + 1) - dyadicT ℓ0 s y1 i| := by
    rw [max_sub_min_eq_abs, abs_sub_comm]
  have hcongr : (∫ y in min (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1))..
        max (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1)),
        airyPhaseTerm c η4 η3 η0 j y * ∫ x in (0 : ℝ)..w,
          quadPhase (-(ℓ0 * (3 / 2 : ℝ) ^ i + s * (y - dyadicT ℓ0 s y1 i))) β (x : ℂ)) =
      ∫ y in min (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1))..
        max (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1)), F y := by
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    simp only [hF, hshift]
  rw [hcongr, hlen] at hV
  have hδ : B * |dyadicT ℓ0 s y1 (i + 1) - dyadicT ℓ0 s y1 i| *
      ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i)) +
          1 / (2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i))) +
        (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ N / (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (N + 1))) +
      ∑ k ∈ Finset.range N,
        (∑ m ∈ Finset.range (k + 1),
          ‖((Nat.choose k m : ℕ) : ℂ) *
            ((s ^ k * (-(dyadicT ℓ0 s y1 i)) ^ (k - m) : ℝ) : ℂ)‖ * e i k m) /
            (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (k + 1)) =
      B * |dyadicT ℓ0 s y1 (i + 1) - dyadicT ℓ0 s y1 i| *
      ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i)) +
          1 / (2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i))) +
        (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ N / (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (N + 1))) +
      ∑ k ∈ Finset.range N,
        (∑ m ∈ Finset.range (k + 1),
          ‖((Nat.choose k m : ℕ) : ℂ) *
            ((s ^ k * (-(dyadicT ℓ0 s y1 i)) ^ (k - m) : ℝ) : ℂ)‖ * e i k m) /
            (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (k + 1)) := rfl
  rcases le_total (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1)) with hle | hle
  · rw [min_eq_left hle, max_eq_right hle] at hV
    exact ⟨V, hV⟩
  · rw [min_eq_right hle, max_eq_left hle] at hV
    exact approx_flip F _ _ V _ hV

/-- **Dyadic far-region approximation with clipped breakpoints.**  As `dyadic_far_airy`, but the actual pieces
`[t' i, t' (i+1)]` only need to lie inside the dyadic pieces. -/
theorem dyadic_far_airy_clip (c η4 η3 η0 : ℝ) (j : ℕ) (β w ℓ0 s y1 B : ℝ) (N n : ℕ)
    (e : ℕ → ℕ → ℕ → ℝ) (t' : ℕ → ℝ)
    (hℓ : 0 < ℓ0) (hs : s ≠ 0) (hβ : 0 < β) (hw : 0 ≤ w)
    (hsub : ∀ i ∈ Finset.range n,
      min (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1)) ≤ min (t' i) (t' (i + 1)) ∧
      max (t' i) (t' (i + 1)) ≤ max (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1)))
    (hB : ∀ i ∈ Finset.range n, ∀ y ∈ Set.Icc (min (t' i) (t' (i + 1))) (max (t' i) (t' (i + 1))),
      ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ B)
    (h : ∀ i ∈ Finset.range n, ∀ k ∈ Finset.range N, ∀ m ∈ Finset.range (k + 1),
      AiryApprox c η4 η3 η0 (j + m) (min (t' i) (t' (i + 1))) (max (t' i) (t' (i + 1))) (e i k m)) :
    ∃ V : ℂ, ‖(∫ y in t' 0..t' n, airyPhaseTerm c η4 η3 η0 j y *
        ∫ x in (0 : ℝ)..w, quadPhase (-(ℓ0 + s * (y - y1))) β (x : ℂ)) - V‖ ≤
      ∑ i ∈ Finset.range n,
        (B * |t' (i + 1) - t' i| *
          ((1 / (Real.sqrt 2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i)) +
            1 / (2 * Real.pi * (2 * β * w + ℓ0 * (3 / 2 : ℝ) ^ i))) +
            (ℓ0 * (3 / 2 : ℝ) ^ i / 2) ^ N / (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (N + 1))) +
         ∑ k ∈ Finset.range N,
          (∑ m ∈ Finset.range (k + 1),
            ‖((Nat.choose k m : ℕ) : ℂ) *
              ((s ^ k * (-(dyadicT ℓ0 s y1 i)) ^ (k - m) : ℝ) : ℂ)‖ * e i k m) /
              (2 * Real.pi * (ℓ0 * (3 / 2 : ℝ) ^ i) ^ (k + 1))) := by
  set F : ℝ → ℂ := fun y => airyPhaseTerm c η4 η3 η0 j y *
        ∫ x in (0 : ℝ)..w, quadPhase (-(ℓ0 + s * (y - y1))) β (x : ℂ) with hF
  have hFc : Continuous F := by
    refine (airyPhaseTerm_continuous c η4 η3 η0 j).mul ?_
    refine intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' ?_ 0 w
    have : Continuous fun p : ℝ × ℝ => quadPhase (-(ℓ0 + s * (p.1 - y1))) β (p.2 : ℂ) :=
      (by unfold quadPhase; fun_prop)
    exact this
  refine piece_sum_approx F hFc t' _ n (fun i hi => ?_)
  have hℓi : 0 < ℓ0 * (3 / 2 : ℝ) ^ i := by positivity
  have hmin : min (t' i) (t' (i + 1)) ≤ max (t' i) (t' (i + 1)) :=
    (min_le_left _ _).trans (le_max_left _ _)
  have hfar := far_airy_window c η4 η3 η0 j (min (t' i) (t' (i + 1))) (max (t' i) (t' (i + 1)))
    β w (ℓ0 * (3 / 2 : ℝ) ^ i) (dyadicT ℓ0 s y1 i) s (ℓ0 * (3 / 2 : ℝ) ^ i / 2) B N (e i)
    (hB i hi) hmin hβ hw hℓi
    (fun y hy => (dyadic_piece_range ℓ0 s y1 hℓ hs i y
      ⟨(hsub i hi).1.trans hy.1, hy.2.trans (hsub i hi).2⟩).1)
    (fun y hy => (dyadic_piece_range ℓ0 s y1 hℓ hs i y
      ⟨(hsub i hi).1.trans hy.1, hy.2.trans (hsub i hi).2⟩).2)
    (h i hi)
  obtain ⟨V, hV⟩ := hfar
  have hshift : ∀ y : ℝ, ℓ0 * (3 / 2 : ℝ) ^ i + s * (y - dyadicT ℓ0 s y1 i) =
      ℓ0 + s * (y - y1) := by
    intro y; unfold dyadicT; field_simp; ring
  have hlen : max (t' i) (t' (i + 1)) - min (t' i) (t' (i + 1)) = |t' (i + 1) - t' i| := by
    rw [max_sub_min_eq_abs, abs_sub_comm]
  have hcongr : (∫ y in min (t' i) (t' (i + 1))..max (t' i) (t' (i + 1)),
        airyPhaseTerm c η4 η3 η0 j y * ∫ x in (0 : ℝ)..w,
          quadPhase (-(ℓ0 * (3 / 2 : ℝ) ^ i + s * (y - dyadicT ℓ0 s y1 i))) β (x : ℂ)) =
      ∫ y in min (t' i) (t' (i + 1))..max (t' i) (t' (i + 1)), F y := by
    refine intervalIntegral.integral_congr (fun y _ => ?_)
    simp only [hF, hshift]
  rw [hcongr, hlen] at hV
  rcases le_total (t' i) (t' (i + 1)) with hle | hle
  · rw [min_eq_left hle, max_eq_right hle] at hV
    exact ⟨V, hV⟩
  · rw [min_eq_right hle, max_eq_left hle] at hV
    exact approx_flip F _ _ V _ hV

end ThreeTen
end DirichletDivisor
