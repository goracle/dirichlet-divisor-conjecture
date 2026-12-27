module

public import DirichletDivisor.FrequencyLocalized.MordellEdgeEval
public import DirichletDivisor.FrequencyLocalized.MordellPeeledEval
public import DirichletDivisor.FrequencyLocalized.MordellEdgeMoment

@[expose] public section

set_option linter.style.whitespace false

/-!
# Edge window of the Mordell moment with explicit coefficients

`M₀(σ, u0+βx) = peeled + 2E`.  Peeled coefficients: derivatives of the Riemann sum
(`iteratedDeriv_peeledRiemann`); `E` coefficients: Riemann sums `edgeCoefQ`.  All parameters
(`n`, cuts `Yp, Y`, grids `Np, NE`) are explicit, subject to numerical inequalities.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- Explicit coefficient of the edge window. -/
noncomputable def mordellEdgeCoeff (σ u0 β Yp Y : ℝ) (Np NE k : ℕ) : ℂ :=
  (k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k * iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ)) +
    2 * edgeCoefQ σ u0 β Y NE k

theorem mordellMoment_edge_explicit (σ u0 β w ρ r δ : ℝ) (hσ : 0 < σ) (hw : 0 ≤ w)
    (hρ : 0 < ρ) (hr : 2 * r < Real.sqrt 2 / 2) (hu0 : 0 ≤ 2 * u0 + 1) (hu2 : 2 * u0 + 1 ≤ 2)
    (hux : ∀ x : ℝ, 0 ≤ x → x ≤ w → 0 ≤ 2 * (u0 + β * x) + 1)
    (ha : |u0 + 1 / 2| + ρ ≤ r) (hs : |β| * w < ρ)
    (n : ℕ) (Yp Y : ℝ) (Np NE : ℕ) (hYp : 0 ≤ Yp) (hY : 0 ≤ Y) (hNp : 0 < Np) (hNE : 0 < NE)
    (hPe : ((8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) * (|β| * w / ρ) ^ n +
        peeledQuadErr σ r Yp Np) / (1 - |β| * w / ρ) ≤ δ / 2)
    (hE : gaussTail σ Y + Y * (Real.exp (2 * Real.pi * |β| * w * Y) -
        ∑ m ∈ range n, (2 * Real.pi * |β| * w * Y) ^ m / m.factorial) +
        ((2 * Real.pi * σ * Y + 2 * Real.pi + 2 * Real.pi * |β| * w) *
          Real.exp (2 * Real.pi * |β| * Y * w) + 2 * Real.pi * |β|) * (Y - 0) ^ 2 / (2 * NE) ≤ δ / 4) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range n, mordellEdgeCoeff σ u0 β Yp Y Np NE k * (x : ℂ) ^ k‖ ≤ δ := by
  intro x hx0 hxw
  have hmem : ‖(((u0 + β * x : ℝ)) : ℂ) + (1 / 2 : ℂ)‖ ≤ r := by
    have : (((u0 + β * x : ℝ)) : ℂ) + (1 / 2 : ℂ) = (((u0 + 1 / 2 + β * x : ℝ)) : ℂ) := by
      push_cast; ring
    rw [this, Complex.norm_real, Real.norm_eq_abs]
    refine (abs_add_le _ _).trans ?_
    have : |β * x| ≤ |β| * w := by
      rw [abs_mul, abs_of_nonneg hx0]; exact mul_le_mul_of_nonneg_left hxw (abs_nonneg _)
    linarith
  have hsplit := mordellMomentC_eq_peeled_add σ r hσ hr _ hmem
  have hq0 : 0 ≤ |β| * w / ρ := by positivity
  have hq1 : |β| * w / ρ < 1 := by rw [div_lt_one hρ]; exact hs
  have hTay := mordellPeeled_taylorR σ r Yp u0 ρ (|β| * w) hσ hYp hr hρ ha (by positivity) hs Np hNp
    (((u0 + β * x : ℝ)) : ℂ) (by
      rw [← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
      rw [show u0 + β * x - u0 = β * x by ring, abs_mul, abs_of_nonneg hx0]
      exact mul_le_mul_of_nonneg_left hxw (abs_nonneg _)) n
  have hEp := mordellHalfE_poly_approx σ u0 β w Y n hσ hw hY hu0 x hx0 hxw (hux x hx0 hxw)
  have hQ := edgePoly_quad_error σ u0 β Y w n NE hσ hY hw hu0 hu2 hNE x hx0 hxw
  have hpolyP : ∑ k ∈ range n, ((k.factorial : ℂ))⁻¹ • (((((u0 + β * x : ℝ)) : ℂ) - (u0 : ℂ))) ^ k •
        iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ) =
      ∑ k ∈ range n, ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ))) * (x : ℂ) ^ k := by
    refine Finset.sum_congr rfl (fun k _ => ?_)
    have : (((u0 + β * x : ℝ)) : ℂ) - (u0 : ℂ) = (β : ℂ) * (x : ℂ) := by push_cast; ring
    rw [this]; simp only [smul_eq_mul, mul_pow]; ring
  rw [hpolyP] at hTay
  rw [hsplit]
  have hdist : (∑ k ∈ range n, mordellEdgeCoeff σ u0 β Yp Y Np NE k * (x : ℂ) ^ k) =
      (∑ k ∈ range n, ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ))) * (x : ℂ) ^ k) +
      2 * ((∑ k ∈ range n, edgeCoef σ u0 β Y k * (x : ℂ) ^ k) -
        ∑ k ∈ range n, (edgeCoef σ u0 β Y k - edgeCoefQ σ u0 β Y NE k) * (x : ℂ) ^ k) := by
    unfold mordellEdgeCoeff
    rw [← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    ring
  rw [hdist]
  have e : mordellPeeledC σ (((u0 + β * x : ℝ)) : ℂ) + 2 * mordellHalfE σ (((u0 + β * x : ℝ)) : ℂ) -
      ((∑ k ∈ range n, ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
        iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ))) * (x : ℂ) ^ k) +
      2 * ((∑ k ∈ range n, edgeCoef σ u0 β Y k * (x : ℂ) ^ k) -
        ∑ k ∈ range n, (edgeCoef σ u0 β Y k - edgeCoefQ σ u0 β Y NE k) * (x : ℂ) ^ k)) =
      (mordellPeeledC σ (((u0 + β * x : ℝ)) : ℂ) -
        ∑ k ∈ range n, ((k.factorial : ℂ)⁻¹ * ((β : ℂ) ^ k *
          iteratedDeriv k (mordellPeeledRiemann σ Yp Np) (u0 : ℂ))) * (x : ℂ) ^ k) +
      2 * ((mordellHalfE σ (((u0 + β * x : ℝ)) : ℂ) -
          ∑ k ∈ range n, edgeCoef σ u0 β Y k * (x : ℂ) ^ k) +
        ∑ k ∈ range n, (edgeCoef σ u0 β Y k - edgeCoefQ σ u0 β Y NE k) * (x : ℂ) ^ k) := by ring
  rw [e]
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul]
  have h2 : ‖(2 : ℂ)‖ = 2 := by simp
  rw [h2]
  have hb1 := hTay.trans hPe
  have hb2 : ‖(mordellHalfE σ (((u0 + β * x : ℝ)) : ℂ) -
          ∑ k ∈ range n, edgeCoef σ u0 β Y k * (x : ℂ) ^ k) +
        ∑ k ∈ range n, (edgeCoef σ u0 β Y k - edgeCoefQ σ u0 β Y NE k) * (x : ℂ) ^ k‖ ≤ δ / 4 := by
    refine (norm_add_le _ _).trans ?_
    linarith
  linarith

end ThreeTen
end DirichletDivisor
