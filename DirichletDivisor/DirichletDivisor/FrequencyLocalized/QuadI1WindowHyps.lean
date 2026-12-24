module

public import DirichletDivisor.FrequencyLocalized.ApproxPartition

@[expose] public section

set_option linter.style.whitespace false

/-!
# Per-window hypotheses on an `I₁` region

Region-level data for an `I₁` region `[A, B]` — `δ + 2|β|w ≤ |α₁ - θy|` throughout, `δ ≥ 1`, and
windows of length at most `δ` — gives every hypothesis `quad_I1_full_local` asks of a single window:
the local lower bound, the two pole distances at the window centre, and the two `Y ≤ …/2` bounds.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem uniformNode_mem (A B : ℝ) (P : ℕ) (hAB : A ≤ B) (k : ℕ) (hk : k ≤ P) :
    uniformNode A B P k ∈ Set.Icc A B := by
  have hPnat : 0 < P ∨ P = 0 := by omega
  rcases hPnat with hP | hP
  · have hPr : (0 : ℝ) < P := by exact_mod_cast hP
    have hh : 0 ≤ (B - A) / (P : ℝ) := div_nonneg (by linarith) hPr.le
    have hk0 : (0 : ℝ) ≤ (k : ℝ) := Nat.cast_nonneg k
    have hkP : (k : ℝ) ≤ (P : ℝ) := by exact_mod_cast hk
    constructor
    · unfold uniformNode
      nlinarith
    · unfold uniformNode
      have h1 : (k : ℝ) * ((B - A) / (P : ℝ)) ≤ (P : ℝ) * ((B - A) / (P : ℝ)) :=
        mul_le_mul_of_nonneg_right hkP hh
      have h2 : (P : ℝ) * ((B - A) / (P : ℝ)) = B - A := by field_simp
      linarith
  · subst hP
    have hk0 : k = 0 := by omega
    subst hk0
    unfold uniformNode
    simp only [Nat.cast_zero, zero_mul, add_zero]
    exact Set.mem_Icc.mpr ⟨le_refl A, hAB⟩

theorem uniformWindow_subset (A B : ℝ) (P : ℕ) (hAB : A ≤ B) (k : ℕ) (hk : k < P) :
    Set.Icc (uniformNode A B P k) (uniformNode A B P (k + 1)) ⊆ Set.Icc A B := by
  have h1 := uniformNode_mem A B P hAB k (by omega)
  have h2 := uniformNode_mem A B P hAB (k + 1) (by omega)
  exact Set.Icc_subset_Icc h1.1 h2.2

theorem uniformCentre_mem (A B : ℝ) (P : ℕ) (hAB : A ≤ B) (k : ℕ) (hk : k < P) :
    uniformCentre A B P k ∈ Set.Icc A B := by
  refine uniformWindow_subset A B P hAB k hk ?_
  have hPr : (0 : ℝ) < P := by
    have : 0 < P := by omega
    exact_mod_cast this
  have hh : 0 ≤ (B - A) / (P : ℝ) := div_nonneg (by linarith) hPr.le
  unfold uniformNode uniformCentre
  constructor <;> push_cast <;> nlinarith

/-- The two pole distances at a window centre, and the window-radius bounds. -/
theorem i1_window_pole_bounds (α1 θ β w δ A B : ℝ) (P : ℕ) (_hP : 0 < P) (hAB : A ≤ B)
    (hw : 0 ≤ w) (hδ1 : 1 ≤ δ)
    (hD : ∀ y ∈ Set.Icc A B, δ + 2 * |β| * w ≤ |α1 - θ * y|)
    (hh : (B - A) / (P : ℝ) ≤ δ) (k : ℕ) (hk : k < P) :
    1 ≤ |α1 - 2 * β * w - θ * uniformCentre A B P k| ∧
      1 ≤ |α1 - 2 * β * 0 - θ * uniformCentre A B P k| ∧
      ((B - A) / (P : ℝ)) / 2 ≤ |α1 - 2 * β * w - θ * uniformCentre A B P k| / 2 ∧
      ((B - A) / (P : ℝ)) / 2 ≤ |α1 - 2 * β * 0 - θ * uniformCentre A B P k| / 2 := by
  set t0 : ℝ := uniformCentre A B P k with ht0
  have hcen := hD t0 (uniformCentre_mem A B P hAB k hk)
  have hbw : 0 ≤ 2 * |β| * w := by positivity
  have h0 : α1 - 2 * β * 0 - θ * t0 = α1 - θ * t0 := by ring
  have hwshift : α1 - 2 * β * w - θ * t0 = (α1 - θ * t0) - 2 * β * w := by ring
  have habs : |2 * β * w| = 2 * |β| * w := by
    rw [abs_mul, abs_mul, abs_of_nonneg hw, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  have hwlow : δ ≤ |α1 - 2 * β * w - θ * t0| := by
    have h1 : |α1 - θ * t0| - |2 * β * w| ≤ |(α1 - θ * t0) - 2 * β * w| :=
      abs_sub_abs_le_abs_sub _ _
    rw [hwshift]
    rw [habs] at h1
    linarith
  have h0low : δ ≤ |α1 - 2 * β * 0 - θ * t0| := by
    rw [h0]
    linarith
  exact ⟨by linarith, by linarith, by linarith, by linarith⟩

end ThreeTen
end DirichletDivisor
