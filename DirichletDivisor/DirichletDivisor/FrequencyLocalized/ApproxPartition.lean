module

public import DirichletDivisor.FrequencyLocalized.AiryApproxAlgebra

@[expose] public section

set_option linter.style.whitespace false

/-!
# Partitioning an interval for a window-local evaluator

`quad_I1_full_local` evaluates an `I₁` integral on one window; an `I₁` region is covered by `P`
windows short enough for the recentred expansion.  `approx_partition` is the generic sum step, and
the `uniformWindow*` lemmas supply the per-window hypotheses of the window-local lemmas: the
distance to the window centre (`≤ h/2`, feeding `Y`) and the size of `|y|` on the window
(`≤ max |A| |B|`, feeding `Y₀`).
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- **Generic partition step.** -/
theorem approx_partition (f : ℝ → ℂ) (x : ℕ → ℝ) (P : ℕ) (e : ℕ → ℝ)
    (hf : ∀ k ∈ Finset.range P, IntervalIntegrable f MeasureTheory.volume (x k) (x (k + 1)))
    (h : ∀ k ∈ Finset.range P, ∃ v : ℂ, ‖(∫ y in (x k)..(x (k + 1)), f y) - v‖ ≤ e k) :
    ∃ v : ℂ, ‖(∫ y in (x 0)..(x P), f y) - v‖ ≤ ∑ k ∈ Finset.range P, e k := by
  classical
  have hsplit := intervalIntegral.sum_integral_adjacent_intervals
    (a := x) (f := f) (μ := MeasureTheory.volume) (n := P)
    (fun k hk => hf k (Finset.mem_range.mpr hk))
  refine ⟨∑ k ∈ Finset.range P,
    (if hk : k ∈ Finset.range P then Classical.choose (h k hk) else 0), ?_⟩
  rw [← hsplit, ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun k hk => ?_))
  rw [dif_pos hk]
  exact Classical.choose_spec (h k hk)

/-- Left endpoints of the uniform partition of `[A, B]` into `P` windows. -/
noncomputable def uniformNode (A B : ℝ) (P : ℕ) (k : ℕ) : ℝ := A + (k : ℝ) * ((B - A) / (P : ℝ))

/-- Midpoint of the `k`-th window. -/
noncomputable def uniformCentre (A B : ℝ) (P : ℕ) (k : ℕ) : ℝ :=
  A + ((k : ℝ) + 1 / 2) * ((B - A) / (P : ℝ))

theorem uniformNode_zero (A B : ℝ) (P : ℕ) : uniformNode A B P 0 = A := by
  unfold uniformNode
  simp

theorem uniformNode_last (A B : ℝ) (P : ℕ) (hP : 0 < P) : uniformNode A B P P = B := by
  unfold uniformNode
  have hPr : (P : ℝ) ≠ 0 := by
    have : (0 : ℝ) < P := by exact_mod_cast hP
    linarith
  field_simp
  ring

theorem uniformNode_mono (A B : ℝ) (P : ℕ) (hAB : A ≤ B) (k : ℕ) :
    uniformNode A B P k ≤ uniformNode A B P (k + 1) := by
  unfold uniformNode
  have hh : 0 ≤ (B - A) / (P : ℝ) := by
    rcases Nat.eq_zero_or_pos P with hP | hP
    · subst hP; simp
    · have : (0 : ℝ) < P := by exact_mod_cast hP
      exact div_nonneg (by linarith) this.le
  push_cast
  nlinarith

/-- On the `k`-th window, the distance to its centre is at most half the window length. -/
theorem uniformWindow_centre_bound (A B : ℝ) (P : ℕ) (hAB : A ≤ B) (k : ℕ) :
    ∀ y ∈ Set.Icc (uniformNode A B P k) (uniformNode A B P (k + 1)),
      |y - uniformCentre A B P k| ≤ ((B - A) / (P : ℝ)) / 2 := by
  intro y hy
  obtain ⟨h1, h2⟩ := hy
  unfold uniformNode uniformCentre at *
  have hh : 0 ≤ (B - A) / (P : ℝ) := by
    rcases Nat.eq_zero_or_pos P with hP | hP
    · subst hP; simp
    · have : (0 : ℝ) < P := by exact_mod_cast hP
      exact div_nonneg (by linarith) this.le
  push_cast at h1 h2 ⊢
  rw [abs_le]
  constructor <;> nlinarith

/-- On any window of the partition the amplitude is bounded by `max |A| |B|`. -/
theorem uniformWindow_abs_bound (A B : ℝ) (P : ℕ) (hAB : A ≤ B) (k : ℕ) (hk : k < P) :
    ∀ y ∈ Set.Icc (uniformNode A B P k) (uniformNode A B P (k + 1)), |y| ≤ max |A| |B| := by
  intro y hy
  obtain ⟨h1, h2⟩ := hy
  have hPnat : 0 < P := Nat.pos_of_ne_zero (by omega)
  have hPr : (0 : ℝ) < P := by exact_mod_cast hPnat
  have hh : 0 ≤ (B - A) / (P : ℝ) := div_nonneg (by linarith) hPr.le
  have hA : A ≤ y := by
    have hk0 : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
    have : 0 ≤ (k : ℝ) * ((B - A) / (P : ℝ)) := mul_nonneg hk0 hh
    unfold uniformNode at h1
    linarith
  have hB : y ≤ B := by
    have hkP : ((k + 1 : ℕ) : ℝ) ≤ (P : ℝ) := by exact_mod_cast hk
    have h3 : ((k + 1 : ℕ) : ℝ) * ((B - A) / (P : ℝ)) ≤ (P : ℝ) * ((B - A) / (P : ℝ)) :=
      mul_le_mul_of_nonneg_right hkP hh
    have h4 : (P : ℝ) * ((B - A) / (P : ℝ)) = B - A := by field_simp
    unfold uniformNode at h2
    linarith
  have h5 : y ≤ max |A| |B| := le_trans hB (le_trans (le_abs_self B) (le_max_right _ _))
  have h6 : -(max |A| |B|) ≤ y := by
    have ha1 : -(max |A| |B|) ≤ -|A| := neg_le_neg (le_max_left _ _)
    have ha2 : -|A| ≤ A := neg_abs_le A
    linarith
  exact abs_le.mpr ⟨h6, h5⟩

end ThreeTen
end DirichletDivisor
