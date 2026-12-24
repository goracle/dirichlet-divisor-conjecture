module

public import DirichletDivisor.FrequencyLocalized.QuadI1Integrability
public import DirichletDivisor.FrequencyLocalized.QuadI1WindowHyps

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `I₁` region

`quad_I1_region` evaluates the `I₁` integral over a whole region `[A, B]` on which
`δ + 2|β|w ≤ |α₁ - θy|`, by cutting it into `P` windows of length at most `δ` and applying
`quad_I1_full_local` to each.  The error is the sum of the per-window errors `i1WindowErr`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem uniformNode_diff (A B : ℝ) (P : ℕ) (k : ℕ) :
    uniformNode A B P (k + 1) - uniformNode A B P k = (B - A) / (P : ℝ) := by
  unfold uniformNode
  push_cast
  ring

/-- On an `I₁` region the two boundary denominators do not vanish. -/
theorem i1_bdy_ne (α1 θ β w δ A B : ℝ) (hw : 0 ≤ w) (hδ : 0 < δ)
    (hD : ∀ y ∈ Set.Icc A B, δ + 2 * |β| * w ≤ |α1 - θ * y|) (x0 : ℝ) (hx0 : 0 ≤ x0)
    (hx0w : x0 ≤ w) :
    ∀ y ∈ Set.Icc A B, (α1 - 2 * β * x0) - θ * y ≠ 0 := by
  intro y hyI h
  have hy := hD y hyI
  have habs : |2 * β * x0| ≤ 2 * |β| * w := by
    rw [abs_mul, abs_mul, abs_of_nonneg hx0, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    nlinarith [mul_le_mul_of_nonneg_left hx0w (abs_nonneg β)]
  have he : (α1 - 2 * β * x0) - θ * y = (α1 - θ * y) - 2 * β * x0 := by ring
  have hge : |α1 - θ * y| - |2 * β * x0| ≤ |(α1 - θ * y) - 2 * β * x0| :=
    abs_sub_abs_le_abs_sub _ _
  rw [he] at h
  rw [h, abs_zero] at hge
  linarith

/-- The error of one window of the `I₁` partition. -/
noncomputable def i1WindowErr (α1 θ β w δ Y Y0 t0 : ℝ) (j R m : ℕ) (len : ℝ) : ℝ :=
  Y0 ^ j * (‖quadIbpC β R‖ / δ ^ (2 * R) * w) * len +
    ∑ r ∈ Finset.range R,
      ((‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
          (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
            (4 / |α1 - 2 * β * w - θ * t0|) ^ (2 * r + 1 - 1) *
            (2 * (Y / |α1 - 2 * β * w - θ * t0|) ^ m / |α1 - 2 * β * w - θ * t0|)))) +
        (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
          (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
            (4 / |α1 - 2 * β * 0 - θ * t0|) ^ (2 * r + 1 - 1) *
            (2 * (Y / |α1 - 2 * β * 0 - θ * t0|) ^ m / |α1 - 2 * β * 0 - θ * t0|))))) * len

/-- **The `I₁` region, evaluated.** -/
theorem quad_I1_region (c η4 η3 η0 α1 θ β w δ A B : ℝ) (j R m P : ℕ)
    (hθ : |θ| = 1) (hAB : A ≤ B) (hw : 0 ≤ w) (hδ1 : 1 ≤ δ) (hP : 0 < P)
    (hD : ∀ y ∈ Set.Icc A B, δ + 2 * |β| * w ≤ |α1 - θ * y|)
    (hh : (B - A) / (P : ℝ) ≤ δ) :
    ∃ v : ℂ, ‖(∫ y in A..B, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) - v‖ ≤
      ∑ k ∈ Finset.range P,
        i1WindowErr α1 θ β w δ (((B - A) / (P : ℝ)) / 2) (max |A| |B|)
          (uniformCentre A B P k) j R m ((B - A) / (P : ℝ)) := by
  have hδ : (0 : ℝ) < δ := by linarith
  have hPr : (0 : ℝ) < P := by exact_mod_cast hP
  have hhpos : 0 ≤ (B - A) / (P : ℝ) := div_nonneg (by linarith) hPr.le
  have hY00 : (0 : ℝ) ≤ max |A| |B| := le_trans (abs_nonneg A) (le_max_left _ _)
  have hne_w := i1_bdy_ne α1 θ β w δ A B hw hδ hD w (by linarith) (le_refl w)
  have hne_0 := i1_bdy_ne α1 θ β w δ A B hw hδ hD 0 (le_refl 0) hw
  have key : ∃ v : ℂ, ‖(∫ y in (uniformNode A B P 0)..(uniformNode A B P P),
        ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) - v‖ ≤
      ∑ k ∈ Finset.range P,
        i1WindowErr α1 θ β w δ (((B - A) / (P : ℝ)) / 2) (max |A| |B|)
          (uniformCentre A B P k) j R m ((B - A) / (P : ℝ)) := by
    refine approx_partition _ (uniformNode A B P) P _ (fun k _ => quad_I1_hi1 _ _ _ _ _ _ _ _ _ _ j)
      (fun k hk => ?_)
    have hk' := Finset.mem_range.mp hk
    have hsub := uniformWindow_subset A B P hAB k hk'
    have hlocw : ∀ y ∈ Set.Icc (uniformNode A B P k) (uniformNode A B P (k + 1)),
        δ + 2 * |β| * w ≤ |α1 - θ * y| := fun y hyI => hD y (hsub hyI)
    have hnew : ∀ y ∈ Set.Icc (uniformNode A B P k) (uniformNode A B P (k + 1)),
        (α1 - 2 * β * w) - θ * y ≠ 0 := fun y hyI => hne_w y (hsub hyI)
    have hne0 : ∀ y ∈ Set.Icc (uniformNode A B P k) (uniformNode A B P (k + 1)),
        (α1 - 2 * β * 0) - θ * y ≠ 0 := fun y hyI => hne_0 y (hsub hyI)
    obtain ⟨hpw, hp0, hrw, hr0⟩ :=
      i1_window_pole_bounds α1 θ β w δ A B P hP hAB hw hδ1 hD hh k hk'
    have hmono := uniformNode_mono A B P hAB k
    have hiw : ∀ r ∈ Finset.range R, IntervalIntegrable
        (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y)
        MeasureTheory.volume (uniformNode A B P k) (uniformNode A B P (k + 1)) :=
      fun r _ => quad_bdy_integrable c η4 η3 η0 α1 θ β w _ _ j r hmono hnew
    have hi0 : ∀ r ∈ Finset.range R, IntervalIntegrable
        (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y)
        MeasureTheory.volume (uniformNode A B P k) (uniformNode A B P (k + 1)) :=
      fun r _ => quad_bdy_integrable c η4 η3 η0 α1 θ β 0 _ _ j r hmono hne0
    obtain ⟨mw, m0, cw, c0, _, _, hbound⟩ := quad_I1_full_local c η4 η3 η0 α1 θ β w
      (uniformCentre A B P k) (((B - A) / (P : ℝ)) / 2) (max |A| |B|) δ
      (uniformNode A B P k) (uniformNode A B P (k + 1)) j R m hθ hmono hw hδ hlocw
      (by rw [show α1 - 2 * β * w - θ * uniformCentre A B P k =
            (α1 - 2 * β * w) - θ * uniformCentre A B P k by ring] at hpw
          intro h
          rw [h, abs_zero] at hpw
          linarith)
      hpw
      (by intro h
          rw [h, abs_zero] at hp0
          linarith)
      hp0
      (uniformWindow_centre_bound A B P hAB k) (by positivity) hrw hr0
      (uniformWindow_abs_bound A B P hAB k hk') hY00
      (quad_I1_hi1 c η4 η3 η0 α1 θ β w _ _ j)
      (quad_I1_hi2_of_bdy c η4 η3 η0 α1 θ β w _ _ j R hiw hi0) hiw hi0
    refine ⟨_, hbound.trans (le_of_eq ?_)⟩
    unfold i1WindowErr
    rw [uniformNode_diff A B P k]
  rw [uniformNode_zero A B P, uniformNode_last A B P hP] at key
  exact key

end ThreeTen
end DirichletDivisor
