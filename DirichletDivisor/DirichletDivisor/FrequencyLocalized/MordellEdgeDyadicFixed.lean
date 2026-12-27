module

public import DirichletDivisor.FrequencyLocalized.MordellEdgeSplit
public import DirichletDivisor.FrequencyLocalized.MordellEdgeFixed

@[expose] public section

set_option linter.style.whitespace false

/-!
# Edge window with the exact `E` recurrence: closed-form parameters

New edge branch (risk R6): the half-line part `E_σ` is expanded around the dyadic centre
`c = u0 + 1/2` (resp. the pole), so neither degree nor amplitude depends on `1/σ` through a cutoff.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Degree of the dyadic `E`-expansion at centre `c` (ratio `≤ 3/5` per term). -/
noncomputable def dyadicDeg (c δ : ℝ) : ℕ :=
  ⌈Real.log (4 / (Real.pi * c * (Real.sqrt 2 - 1 / 2) * δ)) / Real.log (5 / 3)⌉₊

theorem dyadic_E_ok (c δ : ℝ) (hc : 0 < c) (hδ : 0 < δ) (n : ℕ) (hn : dyadicDeg c δ ≤ n) :
    2 * (Real.pi * c / 2) ^ n / (Real.pi * c * (Real.sqrt 2 - 1 / 2)) ^ (n + 1) ≤ δ / 2 := by
  have hpi := Real.pi_pos
  have hsq : (1 : ℝ) < Real.sqrt 2 := by
    rw [show (1 : ℝ) = Real.sqrt 1 by simp]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
  have hsq2 : (4 / 3 : ℝ) ≤ Real.sqrt 2 := by
    rw [show (4 / 3 : ℝ) = Real.sqrt ((4 / 3) ^ 2) by rw [Real.sqrt_sq (by norm_num)]]
    exact Real.sqrt_le_sqrt (by norm_num)
  set D : ℝ := Real.pi * c * (Real.sqrt 2 - 1 / 2) with hD
  have hD0 : 0 < D := by
    have : 0 < Real.sqrt 2 - 1 / 2 := by linarith
    positivity
  have h1 : Real.pi * c / 2 ≤ 3 / 5 * D := by
    rw [hD]; nlinarith [mul_pos hpi hc]
  have h2 : 2 * (Real.pi * c / 2) ^ n / D ^ (n + 1) ≤ 2 / D * (3 / 5 : ℝ) ^ n := by
    have h : (Real.pi * c / 2) ^ n ≤ (3 / 5 : ℝ) ^ n * D ^ n := by
      rw [← mul_pow]; exact pow_le_pow_left₀ (by positivity) h1 n
    have hDn : 0 < D ^ n := pow_pos hD0 n
    calc 2 * (Real.pi * c / 2) ^ n / D ^ (n + 1) ≤ 2 * ((3 / 5 : ℝ) ^ n * D ^ n) / D ^ (n + 1) := by
          gcongr
      _ = 2 / D * (3 / 5 : ℝ) ^ n := by rw [pow_succ]; field_simp
  have hlog : 0 < Real.log (5 / 3) := Real.log_pos (by norm_num)
  have h3 : (3 / 5 : ℝ) ^ n ≤ D * δ / 4 := by
    have hn' : Real.log (4 / (D * δ)) / Real.log (5 / 3) ≤ n :=
      (Nat.le_ceil _).trans (by exact_mod_cast hn)
    rw [div_le_iff₀ hlog] at hn'
    have hpos : 0 < 4 / (D * δ) := by positivity
    have h5 : 4 / (D * δ) ≤ (5 / 3 : ℝ) ^ n := by
      calc 4 / (D * δ) = Real.exp (Real.log (4 / (D * δ))) := (Real.exp_log hpos).symm
        _ ≤ Real.exp (n * Real.log (5 / 3)) := Real.exp_le_exp.2 hn'
        _ = (5 / 3 : ℝ) ^ n := by
            rw [Real.exp_nat_mul, Real.exp_log (by norm_num)]
    have e : (3 / 5 : ℝ) ^ n = ((5 / 3 : ℝ) ^ n)⁻¹ := by
      rw [← inv_pow]; norm_num
    rw [e]
    have hp5 : 0 < (5 / 3 : ℝ) ^ n := by positivity
    rw [inv_le_comm₀ hp5 (by positivity)]
    calc (D * δ / 4)⁻¹ = 4 / (D * δ) := by field_simp
      _ ≤ _ := h5
  calc _ ≤ 2 / D * (3 / 5 : ℝ) ^ n := h2
    _ ≤ 2 / D * (D * δ / 4) := by gcongr
    _ = δ / 2 := by field_simp; ring

/-- Degree of the new edge window at the dyadic centre `c`. -/
noncomputable def edgeNDy (c δ : ℝ) : ℕ := max (centralN (edgeDeltaP δ)) (dyadicDeg c δ)

/-- **Edge window, dyadic cell** (`c = u0 + 1/2`, `|β| w ≤ c/4`): explicit, no `σ`-dependent cutoff. -/
theorem mordellMoment_edge_dyadic_fixed (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w) (hδ : 0 < δ)
    (hu1 : |u0 + 1 / 2| ≤ 1 / 4) (hc : 0 < u0 + 1 / 2) (hs : |β| * w ≤ 1 / 20)
    (hcell : |β| * w ≤ (u0 + 1 / 2) / 4) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range (edgeNDy (u0 + 1 / 2) δ),
          mordellEdgeCoeffD σ u0 β (edgeYp δ) (u0 + 1 / 2) (edgeNp σ δ) (edgeNDy (u0 + 1 / 2) δ) k *
            (x : ℂ) ^ k‖ ≤ δ := by
  have hq0 : 0 ≤ |β| * w / (1 / 16) := by positivity
  have hq : |β| * w / (1 / 16) ≤ 4 / 5 := by rw [div_le_iff₀ (by norm_num)]; linarith
  have hY0 : 0 ≤ edgeYp δ := by
    unfold edgeYp centralY
    have : 0 ≤ centralLam (edgeDeltaP δ) := le_max_left _ _
    positivity
  have hNp : 0 < edgeNp σ δ := by unfold edgeNp; omega
  have hsq := sqrt_two_div_two_gt
  intro x hx0 hxw
  refine mordellMoment_edge_dyadic σ u0 β w (1 / 16) (5 / 16) δ (u0 + 1 / 2) hσ hw (by norm_num)
    (by linarith) (by have := abs_nonneg (u0 + 1 / 2); linarith) (by linarith) hc
    (by rw [sub_self, abs_zero, zero_add]; linarith) (edgeNDy (u0 + 1 / 2) δ) (edgeYp δ) (edgeNp σ δ)
    hY0 hNp ?_ ?_ x hx0 hxw
  · have := edge_peeled_ok σ δ hσ hδ (edgeNDy (u0 + 1 / 2) δ) (le_max_left _ _) _ hq0 hq
    simpa using this
  · exact dyadic_E_ok _ δ hc hδ _ (le_max_right _ _)

/-- Pole-window half degree `m` (the polynomial has degree `2 m`). -/
noncomputable def poleM (σ δ : ℝ) : ℕ :=
  max (max 8 (centralN (edgeDeltaP δ))) ⌈Real.log (12 / (δ * Real.sqrt σ))⌉₊

theorem pole_E_ok (σ δ : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (m : ℕ) (hm : poleM σ δ ≤ m) :
    6 * ((Real.pi / 4) ^ m / (m.factorial : ℝ)) / Real.sqrt σ ≤ δ / 2 := by
  have hs0 : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hm8 : 8 ≤ m := ((le_max_left _ _).trans (le_max_left _ _)).trans hm
  have hmpos : 0 < m := by omega
  have hmr : (8 : ℝ) ≤ m := by exact_mod_cast hm8
  have hlog : Real.log (12 / (δ * Real.sqrt σ)) ≤ m :=
    (Nat.le_ceil _).trans (by exact_mod_cast (le_max_right _ _).trans hm)
  have h1 := pow_div_factorial_le_pow (Real.pi / 4) (by positivity) m hmpos
  have he : Real.exp 1 * (Real.pi / 4) / m ≤ Real.exp (-1) := by
    rw [div_le_iff₀ (by positivity), Real.exp_neg]
    have h2 : Real.exp 1 < 2.7182818286 := Real.exp_one_lt_d9
    have hE : 0 < Real.exp 1 := Real.exp_pos 1
    have hpi := Real.pi_lt_d2
    have : Real.exp 1 * Real.exp 1 * (Real.pi / 4) ≤ m := by nlinarith [Real.pi_pos]
    have hinv : (Real.exp 1)⁻¹ * (m : ℝ) = (Real.exp 1)⁻¹ * m := rfl
    calc Real.exp 1 * (Real.pi / 4) = (Real.exp 1)⁻¹ * (Real.exp 1 * Real.exp 1 * (Real.pi / 4)) := by
          field_simp
      _ ≤ (Real.exp 1)⁻¹ * m := by gcongr
  have h3 : (Real.exp 1 * (Real.pi / 4) / m) ^ m ≤ Real.exp (-1) ^ m :=
    pow_le_pow_left₀ (by positivity) he m
  have h4 : Real.exp (-1) ^ m ≤ δ * Real.sqrt σ / 12 := by
    rw [← Real.exp_nat_mul]
    calc Real.exp ((m : ℝ) * -1) ≤ Real.exp (-Real.log (12 / (δ * Real.sqrt σ))) :=
          Real.exp_le_exp.2 (by linarith)
      _ = δ * Real.sqrt σ / 12 := by
          rw [Real.exp_neg, Real.exp_log (by positivity)]; field_simp
  have h5 : (Real.pi / 4) ^ m / (m.factorial : ℝ) ≤ δ * Real.sqrt σ / 12 := h1.trans (h3.trans h4)
  rw [← mul_div_assoc, div_le_iff₀ hs0]
  have h6 : 6 * (Real.pi / 4) ^ m / (m.factorial : ℝ) = 6 * ((Real.pi / 4) ^ m / (m.factorial : ℝ)) :=
    mul_div_assoc _ _ _
  rw [h6]
  nlinarith [h5]

/-- **Edge window, pole cell** (`|u0 + 1/2| + |β| w ≤ √σ/8`): degree `2 poleM`. -/
theorem mordellMoment_edge_pole_fixed (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w) (hδ : 0 < δ)
    (hu1 : |u0 + 1 / 2| ≤ 1 / 4) (hs : |β| * w ≤ 1 / 20)
    (hcell : |u0 + 1 / 2| + |β| * w ≤ Real.sqrt σ / 8) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range (2 * poleM σ δ),
          mordellEdgeCoeffD σ u0 β (edgeYp δ) 0 (edgeNp σ δ) (2 * poleM σ δ) k *
            (x : ℂ) ^ k‖ ≤ δ := by
  have hq0 : 0 ≤ |β| * w / (1 / 16) := by positivity
  have hq : |β| * w / (1 / 16) ≤ 4 / 5 := by rw [div_le_iff₀ (by norm_num)]; linarith
  have hY0 : 0 ≤ edgeYp δ := by
    unfold edgeYp centralY
    have : 0 ≤ centralLam (edgeDeltaP δ) := le_max_left _ _
    positivity
  have hNp : 0 < edgeNp σ δ := by unfold edgeNp; omega
  have hsq := sqrt_two_div_two_gt
  intro x hx0 hxw
  refine mordellMoment_edge_pole σ u0 β w (1 / 16) (5 / 16) δ hσ hw (by norm_num)
    (by linarith) (by have := abs_nonneg (u0 + 1 / 2); linarith) (by linarith) hcell (poleM σ δ)
    (edgeYp δ) (edgeNp σ δ) hY0 hNp ?_ ?_ x hx0 hxw
  · have := edge_peeled_ok σ δ hσ hδ (2 * poleM σ δ) ?_ _ hq0 hq
    · simpa using this
    · have : centralN (edgeDeltaP δ) ≤ poleM σ δ :=
        ((le_max_right _ _).trans (le_max_left _ _))
      omega
  · exact pole_E_ok σ δ hσ hδ _ le_rfl

end ThreeTen
end DirichletDivisor
