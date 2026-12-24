module

public import DirichletDivisor.FrequencyLocalized.MordellYDeriv

@[expose] public section

set_option linter.style.whitespace false

/-!
# Left Riemann sums of a Lipschitz function: explicit error

If `‖f y - f x‖ ≤ L‖y - x‖` on `[a, b]`, then with `h = (b-a)/N`,
`‖∫_a^b f - h Σ_{i<N} f(a + i h)‖ ≤ L (b-a)² / (2N)`.
-/

open MeasureTheory intervalIntegral Set Finset

namespace DirichletDivisor
namespace ThreeTen

/-- One cell: `‖∫_t^{t+h} f - h f(t)‖ ≤ L h² / 2`. -/
theorem riemann_cell (f : ℝ → ℂ) (S : Set ℝ) (L t h : ℝ) (hh : 0 ≤ h)
    (hLip : ∀ x ∈ S, ∀ y ∈ S, ‖f y - f x‖ ≤ L * ‖y - x‖) (hS : Icc t (t + h) ⊆ S)
    (hcont : ContinuousOn f S) :
    ‖(∫ s in t..t + h, f s) - (h : ℂ) * f t‖ ≤ L * h ^ 2 / 2 := by
  have hint : IntervalIntegrable f volume t (t + h) :=
    (hcont.mono (by rw [Set.uIcc_of_le (by linarith)]; exact hS)).intervalIntegrable
  have hc : (h : ℂ) * f t = ∫ s in t..t + h, f t := by
    rw [intervalIntegral.integral_const]; simp
  have hsub : (∫ s in t..t + h, f s) - (h : ℂ) * f t = ∫ s in t..t + h, (f s - f t) := by
    rw [hc, intervalIntegral.integral_sub hint intervalIntegrable_const]
  rw [hsub]
  have hbound : ∀ s ∈ Ioc t (t + h), ‖f s - f t‖ ≤ L * (s - t) := by
    intro s hs
    have hsS : s ∈ S := hS ⟨hs.1.le, hs.2⟩
    have htS : t ∈ S := hS ⟨le_rfl, by linarith⟩
    have := hLip t htS s hsS
    rwa [Real.norm_of_nonneg (by linarith [hs.1])] at this
  refine (intervalIntegral.norm_integral_le_of_norm_le (by linarith) (ae_of_all _ hbound) ?_).trans ?_
  · exact (continuous_const.mul (continuous_id.sub continuous_const)).intervalIntegrable _ _
  · rw [intervalIntegral.integral_const_mul]
    have : ∫ s in t..t + h, (s - t) = h ^ 2 / 2 := by
      rw [intervalIntegral.integral_comp_sub_right (fun x => x) t]
      simp [integral_id]
    rw [this]; ring_nf; exact le_rfl

/-- **Left Riemann sum error.** -/
theorem riemann_sum_error (f : ℝ → ℂ) (S : Set ℝ) (L a b : ℝ) (hab : a ≤ b) (N : ℕ) (hN : 0 < N)
    (hLip : ∀ x ∈ S, ∀ y ∈ S, ‖f y - f x‖ ≤ L * ‖y - x‖) (hS : Icc a b ⊆ S)
    (hcont : ContinuousOn f S) :
    ‖(∫ s in a..b, f s) -
        (((b - a) / N : ℝ) : ℂ) * ∑ i ∈ range N, f (a + i * ((b - a) / N))‖ ≤
      L * (b - a) ^ 2 / (2 * N) := by
  set h : ℝ := (b - a) / N with hh
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hh0 : 0 ≤ h := div_nonneg (by linarith) hNpos.le
  have hNh : (N : ℝ) * h = b - a := by rw [hh]; field_simp
  have hcell : ∀ k : ℕ, k < N → Icc (a + k * h) (a + k * h + h) ⊆ S := by
    intro k hk
    refine subset_trans ?_ hS
    intro x hx
    have hk1 : ((k : ℝ) + 1) ≤ N := by exact_mod_cast Nat.succ_le_of_lt hk
    have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
    constructor
    · nlinarith [hx.1, mul_nonneg hk0 hh0]
    · nlinarith [hx.2, mul_le_mul_of_nonneg_right hk1 hh0]
  have hadj : ∫ s in a..b, f s =
      ∑ i ∈ range N, ∫ s in (a + i * h)..(a + i * h + h), f s := by
    have := intervalIntegral.sum_integral_adjacent_intervals (f := f) (μ := volume)
      (a := fun i : ℕ => a + i * h) (n := N) (fun k hk => ?_)
    · simp only [Nat.cast_zero, zero_mul, add_zero] at this
      have e : a + (N : ℝ) * h = b := by linarith
      rw [e] at this
      rw [← this]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      have e2 : a + ((i + 1 : ℕ) : ℝ) * h = a + i * h + h := by push_cast; ring
      show ∫ s in (a + i * h)..(a + ((i + 1 : ℕ) : ℝ) * h), f s = _
      rw [e2]
    · have hc := hcell k hk
      refine (hcont.mono ?_).intervalIntegrable
      rw [Set.uIcc_of_le (by push_cast; nlinarith [Nat.cast_nonneg (α := ℝ) k])]
      push_cast
      have : a + ((k : ℝ) + 1) * h = a + k * h + h := by ring
      rw [this]; exact hc
  rw [hadj, Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  have hterm : ∀ i ∈ range N, ‖(∫ s in (a + i * h)..(a + i * h + h), f s) - (h : ℂ) * f (a + i * h)‖ ≤
      L * h ^ 2 / 2 := fun i hi =>
    riemann_cell f S L (a + i * h) h hh0 hLip (hcell i (Finset.mem_range.mp hi)) hcont
  refine (Finset.sum_le_sum hterm).trans ?_
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  have : (N : ℝ) * (L * h ^ 2 / 2) = L * (b - a) ^ 2 / (2 * N) := by
    rw [← hNh]; field_simp
  exact this.le

end ThreeTen
end DirichletDivisor
