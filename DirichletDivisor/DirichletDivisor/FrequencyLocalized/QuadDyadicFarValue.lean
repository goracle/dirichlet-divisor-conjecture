module

public import DirichletDivisor.FrequencyLocalized.QuadFarAiryValue
public import DirichletDivisor.FrequencyLocalized.QuadDyadicFar

@[expose] public section

set_option linter.style.whitespace false

/-!
# Dyadic far region with explicit value
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem piece_sum_value (f : ℝ → ℂ) (hf : Continuous f) (t : ℕ → ℝ) (W : ℕ → ℂ) (δ : ℕ → ℝ) (n : ℕ)
    (h : ∀ i ∈ Finset.range n, ‖(∫ y in t i..t (i + 1), f y) - W i‖ ≤ δ i) :
    ‖(∫ y in t 0..t n, f y) - ∑ i ∈ Finset.range n, W i‖ ≤ ∑ i ∈ Finset.range n, δ i := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h1 := ih (fun i hi => h i (Finset.mem_range.2
      (lt_trans (Finset.mem_range.1 hi) (Nat.lt_succ_self n))))
    have h2 := h n (Finset.mem_range.2 (Nat.lt_succ_self n))
    rw [← intervalIntegral.integral_add_adjacent_intervals (b := t n)
      (hf.intervalIntegrable _ _) (hf.intervalIntegrable _ _), Finset.sum_range_succ,
      Finset.sum_range_succ]
    calc ‖(∫ y in t 0..t n, f y) + (∫ y in t n..t (n + 1), f y) -
          (∑ i ∈ Finset.range n, W i + W n)‖
        = ‖((∫ y in t 0..t n, f y) - ∑ i ∈ Finset.range n, W i) +
          ((∫ y in t n..t (n + 1), f y) - W n)‖ := by congr 1; ring
      _ ≤ _ := (norm_add_le _ _).trans (add_le_add h1 h2)

theorem approx_flip_value (f : ℝ → ℂ) (p q : ℝ) (V : ℂ) (δ : ℝ)
    (h : ‖(∫ y in q..p, f y) - V‖ ≤ δ) :
    ‖(∫ y in p..q, f y) - (-V)‖ ≤ δ := by
  rw [intervalIntegral.integral_symm]
  calc ‖-(∫ y in q..p, f y) - -V‖ = ‖(∫ y in q..p, f y) - V‖ := by
        rw [← norm_neg]; congr 1; ring
    _ ≤ δ := h


/-- **Dyadic far-region approximation with an explicit value.** -/
theorem dyadic_far_airy_clip_value (c η4 η3 η0 : ℝ) (j : ℕ) (β w ℓ0 s y1 B : ℝ) (N n : ℕ)
    (e : ℕ → ℕ → ℕ → ℝ) (ov rm : ℕ → ℕ → ℂ) (ρ : ℕ → ℕ → ℝ) (t' : ℕ → ℝ)
    (hℓ : 0 < ℓ0) (hs : s ≠ 0) (hβ : 0 < β) (hw : 0 ≤ w)
    (hsub : ∀ i ∈ Finset.range n,
      min (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1)) ≤ min (t' i) (t' (i + 1)) ∧
      max (t' i) (t' (i + 1)) ≤ max (dyadicT ℓ0 s y1 i) (dyadicT ℓ0 s y1 (i + 1)))
    (hB : ∀ i ∈ Finset.range n, ∀ y ∈ Set.Icc (min (t' i) (t' (i + 1))) (max (t' i) (t' (i + 1))),
      ‖airyPhaseTerm c η4 η3 η0 j y‖ ≤ B)
    (h : ∀ i ∈ Finset.range n, ∀ k ∈ Finset.range N, ∀ m ∈ Finset.range (k + 1),
      ‖(∫ y in min (t' i) (t' (i + 1))..max (t' i) (t' (i + 1)),
        airyPhaseTerm c η4 η3 η0 (j + m) y) - ov i m‖ ≤ e i k m)
    (hrm : ∀ i ∈ Finset.range n, ∀ k ∈ Finset.range N,
      ‖rayMoment β (ℓ0 * (3 / 2 : ℝ) ^ i) k - rm i k‖ ≤ ρ i k) :
    ‖(∫ y in t' 0..t' n, airyPhaseTerm c η4 η3 η0 j y * ∫ x in (0 : ℝ)..w,
        quadPhase (-(ℓ0 + s * (y - y1))) β (x : ℂ)) -
      ∑ i ∈ Finset.range n, (if t' i ≤ t' (i + 1) then
        fawVal N s (dyadicT ℓ0 s y1 i) (ov i) (rm i)
        else -fawVal N s (dyadicT ℓ0 s y1 i) (ov i) (rm i))‖ ≤
      ∑ i ∈ Finset.range n, fawErr N B |t' (i + 1) - t' i| β w (ℓ0 * (3 / 2 : ℝ) ^ i)
        (dyadicT ℓ0 s y1 i) s (ℓ0 * (3 / 2 : ℝ) ^ i / 2) (e i) (ρ i) := by
  set F : ℝ → ℂ := fun y => airyPhaseTerm c η4 η3 η0 j y *
        ∫ x in (0 : ℝ)..w, quadPhase (-(ℓ0 + s * (y - y1))) β (x : ℂ) with hF
  have hFc : Continuous F := by
    refine (airyPhaseTerm_continuous c η4 η3 η0 j).mul ?_
    refine intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' ?_ 0 w
    have : Continuous fun p : ℝ × ℝ => quadPhase (-(ℓ0 + s * (p.1 - y1))) β (p.2 : ℂ) :=
      (by unfold quadPhase; fun_prop)
    exact this
  refine piece_sum_value F hFc t' _ _ n (fun i hi => ?_)
  have hℓi : 0 < ℓ0 * (3 / 2 : ℝ) ^ i := by positivity
  have hmin : min (t' i) (t' (i + 1)) ≤ max (t' i) (t' (i + 1)) :=
    (min_le_left _ _).trans (le_max_left _ _)
  have hfar := far_airy_window_value' c η4 η3 η0 j (min (t' i) (t' (i + 1))) (max (t' i) (t' (i + 1)))
    β w (ℓ0 * (3 / 2 : ℝ) ^ i) (dyadicT ℓ0 s y1 i) s (ℓ0 * (3 / 2 : ℝ) ^ i / 2) B N (e i)
    (ov i) (rm i) (ρ i) (hB i hi) hmin hβ hw hℓi
    (fun y hy => (dyadic_piece_range ℓ0 s y1 hℓ hs i y
      ⟨(hsub i hi).1.trans hy.1, hy.2.trans (hsub i hi).2⟩).1)
    (fun y hy => (dyadic_piece_range ℓ0 s y1 hℓ hs i y
      ⟨(hsub i hi).1.trans hy.1, hy.2.trans (hsub i hi).2⟩).2)
    (fun k hk m hm => h i hi k hk m hm) (fun k hk => hrm i hi k hk)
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
  rw [hcongr, hlen] at hfar
  by_cases hq : t' i ≤ t' (i + 1)
  · rw [min_eq_left hq, max_eq_right hq] at hfar
    simpa [hq] using hfar
  · have hle : t' (i + 1) ≤ t' i := (not_le.1 hq).le
    rw [min_eq_right hle, max_eq_left hle] at hfar
    have := approx_flip_value F (t' i) (t' (i + 1)) _ _ hfar
    simpa [hq] using this

end ThreeTen
end DirichletDivisor
