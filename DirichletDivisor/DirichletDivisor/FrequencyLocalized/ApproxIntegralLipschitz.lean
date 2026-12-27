module

public import DirichletDivisor.FrequencyLocalized.AiryI2Mass

@[expose] public section

set_option linter.style.whitespace false

/-!
# Approximating an integral of a Lipschitz family from node values (WP2 edge band, `Y'` layer)

If `F` is continuous and `L`-Lipschitz on `[0,Y]` and each node value `F(iY/N)` is within `ε` of an evaluator
value, then `∫₀^Y F` is within `L Y²/N + Y ε` of an evaluator value.  Used to discretise the Laplace variable
`Y'` of the singular edge piece.
-/

open MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

theorem approx_integral_lipschitz (F : ℝ → ℂ) (hF : Continuous F) (Y L ε : ℝ) (hY : 0 ≤ Y) (hL0 : 0 ≤ L)
    (hL : ∀ s t : ℝ, s ∈ Set.Icc 0 Y → t ∈ Set.Icc 0 Y → ‖F s - F t‖ ≤ L * |s - t|)
    (N : ℕ) (hN : 0 < N)
    (hnode : ∀ i : ℕ, i < N → ∃ v : ℂ, ‖F (i * Y / N) - v‖ ≤ ε) :
    ∃ V : ℂ, ‖(∫ t in (0 : ℝ)..Y, F t) - V‖ ≤ L * Y ^ 2 / N + Y * ε := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  set h : ℝ := Y / N with hh
  have h0 : 0 ≤ h := by positivity
  have hnodeIcc : ∀ i : ℕ, i ≤ N → ((i : ℝ) * Y / N) ∈ Set.Icc 0 Y := by
    intro i hi
    have : (i : ℝ) ≤ N := by exact_mod_cast hi
    constructor
    · positivity
    · rw [mul_div_assoc]
      calc (i : ℝ) * (Y / N) ≤ N * (Y / N) := by gcongr
        _ = Y := by field_simp
  have hint : ∀ k < N, IntervalIntegrable F volume ((k : ℝ) * Y / N) (((k + 1 : ℕ) : ℝ) * Y / N) :=
    fun k _ => hF.intervalIntegrable _ _
  have hsplit : (∫ t in (0 : ℝ)..Y, F t) =
      ∑ k ∈ range N, ∫ t in ((k : ℝ) * Y / N)..(((k + 1 : ℕ) : ℝ) * Y / N), F t := by
    have := intervalIntegral.sum_integral_adjacent_intervals (f := F) (μ := volume)
      (a := fun k : ℕ => (k : ℝ) * Y / N) (n := N) hint
    simp only [Nat.cast_zero, zero_mul, zero_div] at this
    rw [this]
    congr 1
    field_simp
  have hpiece : ∀ k ∈ range N,
      ‖(∫ t in ((k : ℝ) * Y / N)..(((k + 1 : ℕ) : ℝ) * Y / N), F t) - (h : ℂ) * F (k * Y / N)‖ ≤
        L * h * h := by
    intro k hk
    have hkN : k < N := Finset.mem_range.1 hk
    have hk1 : ((k + 1 : ℕ) : ℝ) * Y / N = (k : ℝ) * Y / N + h := by
      rw [hh]; push_cast; ring
    have hconst : (h : ℂ) * F (k * Y / N) = ∫ t in ((k : ℝ) * Y / N)..(((k + 1 : ℕ) : ℝ) * Y / N),
        F (k * Y / N) := by
      rw [intervalIntegral.integral_const, hk1]; simp [Complex.real_smul]
    rw [hconst, ← intervalIntegral.integral_sub (hF.intervalIntegrable _ _)
      (continuous_const.intervalIntegrable _ _)]
    have hle : (k : ℝ) * Y / N ≤ ((k + 1 : ℕ) : ℝ) * Y / N := by rw [hk1]; linarith
    refine (intervalIntegral.norm_integral_le_of_norm_le_const (C := L * h) (fun t ht => ?_)).trans
      (by rw [abs_of_nonneg (by linarith), hk1]; nlinarith)
    rw [Set.uIoc_of_le hle] at ht
    have hk1' : ((k + 1 : ℕ) : ℝ) * Y / N ∈ Set.Icc 0 Y := hnodeIcc (k + 1) hkN
    have hk0 := hnodeIcc k hkN.le
    have htI : t ∈ Set.Icc 0 Y := ⟨le_trans hk0.1 ht.1.le, le_trans ht.2 hk1'.2⟩
    have := hL t _ htI hk0
    have habs : |t - (k : ℝ) * Y / N| ≤ h := by
      rw [abs_of_nonneg (by linarith [ht.1])]
      have := ht.2; rw [hk1] at this; linarith
    refine this.trans ?_
    exact mul_le_mul_of_nonneg_left habs hL0
  obtain ⟨V, hV⟩ := approx_weighted_sum (range N) (fun k : ℕ => F (k * Y / N))
    (fun _ => (h : ℂ)) (fun _ => ε) (fun i hi => hnode i (Finset.mem_range.1 hi))
  refine ⟨V, ?_⟩
  have hsum1 : ‖(∫ t in (0 : ℝ)..Y, F t) - ∑ k ∈ range N, (h : ℂ) * F (k * Y / N)‖ ≤
      L * Y ^ 2 / N := by
    rw [hsplit, ← Finset.sum_sub_distrib]
    refine (norm_sum_le _ _).trans ((Finset.sum_le_sum hpiece).trans ?_)
    rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul, hh]
    apply le_of_eq
    field_simp
  have hsum2 : ‖(∑ k ∈ range N, (h : ℂ) * F (k * Y / N)) - V‖ ≤ Y * ε := by
    refine hV.trans ?_
    simp only [Complex.norm_real, Real.norm_eq_abs, Finset.sum_const,
      Finset.card_range, nsmul_eq_mul, hh]
    rw [abs_of_nonneg (div_nonneg hY hNpos.le)]
    apply le_of_eq
    field_simp
  calc _ = ‖((∫ t in (0 : ℝ)..Y, F t) - ∑ k ∈ range N, (h : ℂ) * F (k * Y / N)) +
        ((∑ k ∈ range N, (h : ℂ) * F (k * Y / N)) - V)‖ := by congr 1; ring
    _ ≤ _ := (norm_add_le _ _).trans (add_le_add hsum1 hsum2)

end ThreeTen
end DirichletDivisor
