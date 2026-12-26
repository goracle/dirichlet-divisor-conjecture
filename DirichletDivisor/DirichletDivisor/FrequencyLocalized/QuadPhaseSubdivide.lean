module

public import DirichletDivisor.FrequencyLocalized.QuadPhaseRemInt

@[expose] public section

set_option linter.style.whitespace false

/-!
# x-subinterval partition of a Phase 1 piece

The lead value of a piece `[u, v]` is the sum of the lead values of `m` equal subpieces
(`phase1_lead_eval` applies to each, with width `w = (v-u)/m`).  The window term of Lemma 5.5 scales
with `w`, so `m` is chosen to make it small.
-/

open intervalIntegral MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

theorem phase1_lead_integrand_continuous (G : ℝ → ℂ) (hG : Continuous G) (K j : ℕ) (c : ℝ) :
    Continuous fun x : ℝ => G x * (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y) := by
  refine hG.mul ?_
  exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous'
    ((cubicIntegrand_joint_contDiff K j c 0).continuous) 0 (K : ℝ)

/-- Additivity over `m` equal subpieces. -/
theorem phase1_lead_subdivide (G : ℝ → ℂ) (hG : Continuous G) (K j : ℕ) (c u v : ℝ) (m : ℕ) (hm : 0 < m) :
    (∫ x in u..v, G x * (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y)) =
      ∑ i ∈ Finset.range m,
        ∫ x in (u + i * ((v - u) / m))..(u + (i + 1) * ((v - u) / m)),
          G x * (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y) := by
  have hm0 : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hc := phase1_lead_integrand_continuous G hG K j c
  have := intervalIntegral.sum_integral_adjacent_intervals (a := fun i : ℕ => u + i * ((v - u) / m))
    (n := m) (μ := volume) (f := fun x : ℝ => G x * (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y))
    (fun k _ => hc.intervalIntegrable _ _)
  have h0 : u + ((0 : ℕ) : ℝ) * ((v - u) / m) = u := by simp
  have hm' : u + ((m : ℕ) : ℝ) * ((v - u) / m) = v := by
    field_simp; ring
  rw [h0, hm'] at this
  rw [← this]
  refine Finset.sum_congr rfl fun i _ => ?_
  push_cast; rfl

/-- Errors add over subpieces. -/
theorem approx_sum_pieces {m : ℕ} (X : ℕ → ℂ) (e : ℕ → ℝ)
    (h : ∀ i ∈ Finset.range m, ∃ w : ℂ, ‖X i - w‖ ≤ e i) :
    ∃ w : ℂ, ‖(∑ i ∈ Finset.range m, X i) - w‖ ≤ ∑ i ∈ Finset.range m, e i := by
  have := approx_weighted_sum (Finset.range m) X (fun _ => 1) e h
  simpa using this

end ThreeTen
end DirichletDivisor
