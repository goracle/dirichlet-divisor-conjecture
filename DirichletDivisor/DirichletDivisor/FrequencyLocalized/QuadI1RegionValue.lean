module

public import DirichletDivisor.FrequencyLocalized.QuadI1WindowValue
public import DirichletDivisor.FrequencyLocalized.QuadI1Region

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `I₁` region with explicit value
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem partition_value (f : ℝ → ℂ) (x : ℕ → ℝ) (P : ℕ) (V : ℕ → ℂ) (e : ℕ → ℝ)
    (hf : ∀ k ∈ Finset.range P, IntervalIntegrable f MeasureTheory.volume (x k) (x (k + 1)))
    (h : ∀ k ∈ Finset.range P, ‖(∫ y in (x k)..(x (k + 1)), f y) - V k‖ ≤ e k) :
    ‖(∫ y in (x 0)..(x P), f y) - ∑ k ∈ Finset.range P, V k‖ ≤ ∑ k ∈ Finset.range P, e k := by
  have hsplit := intervalIntegral.sum_integral_adjacent_intervals
    (a := x) (f := f) (μ := MeasureTheory.volume) (n := P)
    (fun k hk => hf k (Finset.mem_range.mpr hk))
  rw [← hsplit, ← Finset.sum_sub_distrib]
  exact (norm_sum_le _ _).trans (Finset.sum_le_sum (fun k hk => h k hk))

/-- **The `I₁` region, explicit value.** -/
theorem quad_I1_region_value (c η4 η3 η0 α1 θ β w δ A B : ℝ) (j R m P : ℕ)
    (hθ : |θ| = 1) (hAB : A ≤ B) (hw : 0 ≤ w) (hδ1 : 1 ≤ δ) (hP : 0 < P)
    (hD : ∀ y ∈ Set.Icc A B, δ + 2 * |β| * w ≤ |α1 - θ * y|)
    (hh : (B - A) / (P : ℝ) ≤ δ) (εA : ℝ) (hεA : 0 < εA) :
    ‖(∫ y in A..B, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
        ∑ k ∈ Finset.range P, quadI1WinVal c η4 η3 η0 α1 θ β w (uniformCentre A B P k) (uniformNode A B P k) (uniformNode A B P (k + 1)) j R m εA‖ ≤
      ∑ k ∈ Finset.range P, (i1WindowErr α1 θ β w δ (((B - A) / (P : ℝ)) / 2) (max |A| |B|) (uniformCentre A B P k) j R m ((B - A) / (P : ℝ)) + quadI1WinValErr β α1 θ w (uniformCentre A B P k) j R m εA) := by
  have hδ : (0 : ℝ) < δ := by linarith
  have hPr : (0 : ℝ) < P := by exact_mod_cast hP
  have hhpos : 0 ≤ (B - A) / (P : ℝ) := div_nonneg (by linarith) hPr.le
  have hY00 : (0 : ℝ) ≤ max |A| |B| := le_trans (abs_nonneg A) (le_max_left _ _)
  have hne_w := i1_bdy_ne α1 θ β w δ A B hw hδ hD w (by linarith) (le_refl w)
  have hne_0 := i1_bdy_ne α1 θ β w δ A B hw hδ hD 0 (le_refl 0) hw
  have key : ‖(∫ y in (uniformNode A B P 0)..(uniformNode A B P P),
        ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
        ∑ k ∈ Finset.range P, quadI1WinVal c η4 η3 η0 α1 θ β w (uniformCentre A B P k) (uniformNode A B P k) (uniformNode A B P (k + 1)) j R m εA‖ ≤
      ∑ k ∈ Finset.range P, (i1WindowErr α1 θ β w δ (((B - A) / (P : ℝ)) / 2) (max |A| |B|) (uniformCentre A B P k) j R m ((B - A) / (P : ℝ)) + quadI1WinValErr β α1 θ w (uniformCentre A B P k) j R m εA) := by
    refine partition_value _ (uniformNode A B P) P (fun k => quadI1WinVal c η4 η3 η0 α1 θ β w (uniformCentre A B P k) (uniformNode A B P k) (uniformNode A B P (k + 1)) j R m εA) (fun k => i1WindowErr α1 θ β w δ (((B - A) / (P : ℝ)) / 2) (max |A| |B|) (uniformCentre A B P k) j R m ((B - A) / (P : ℝ)) + quadI1WinValErr β α1 θ w (uniformCentre A B P k) j R m εA)
      (fun k _ => quad_I1_hi1 _ _ _ _ _ _ _ _ _ _ j) (fun k hk => ?_)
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
    have hbound := quad_I1_window_value c η4 η3 η0 α1 θ β w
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
      (quad_I1_hi2_of_bdy c η4 η3 η0 α1 θ β w _ _ j R hiw hi0) hiw hi0 εA hεA
    refine hbound.trans (le_of_eq ?_)
    unfold i1WindowErr
    rw [uniformNode_diff A B P k]
  rw [uniformNode_zero A B P, uniformNode_last A B P hP] at key
  exact key

end ThreeTen
end DirichletDivisor
