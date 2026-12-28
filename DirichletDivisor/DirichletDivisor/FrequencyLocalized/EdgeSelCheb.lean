module

public import DirichletDivisor.FrequencyLocalized.EdgePoleCheb
public import DirichletDivisor.FrequencyLocalized.EdgeChebParams
public import DirichletDivisor.FrequencyLocalized.MordellEdgeCuts

@[expose] public section

set_option linter.style.whitespace false

/-!
# Slope-free edge coefficients (polylog route)

The Chebyshev edge windows are built for a width `ω/|β|` depending only on `(σ, u0, β)`;
`β = 0` (and the pole cell with `β < 0`, `u0 = -1/2`) is the constant polynomial.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- Normalized window length `|β| w'` in the pole cell. -/
noncomputable def poleOmega (σ u0 β : ℝ) : ℝ :=
  if β < 0 then min (min (1 / 20) (edgeA σ)) (u0 + 1 / 2) else min (1 / 20) (edgeA σ)

/-- Normalized window length `|β| w'` in the dyadic cell. -/
noncomputable def dyadOmega (u0 : ℝ) : ℝ := min (1 / 20) ((u0 + 1 / 2) / 4)

noncomputable def poleSelN (σ δ : ℝ) : ℕ := max (poleCn δ) (2 * poleCm σ δ)

noncomputable def poleCoefAW (σ u0 δ α w : ℝ) (k : ℕ) : ℂ :=
  edgePoleCoeff (σ / 2) u0 α w (poleCp δ) (chebL (σ / 2)) (poleCn δ) (poleCm σ δ) k

noncomputable def poleSelCoeff (σ u0 β δ : ℝ) (k : ℕ) : ℂ :=
  if poleOmega σ u0 β = 0 ∨ β = 0 then (if k = 0 then poleCoefAW σ u0 δ 0 1 0 else 0)
  else poleCoefAW σ u0 δ β (poleOmega σ u0 β / |β|) k

noncomputable def dyadCoefAW (σ u0 δ α w : ℝ) (k : ℕ) : ℂ :=
  edgeChebCoeff (σ / 2) u0 α w (edgeCp (u0 + 1 / 2) δ) (chebL (σ / 2)) (edgeCn (u0 + 1 / 2) δ)
    (edgeCnq (u0 + 1 / 2) δ) (edgeCPn (u0 + 1 / 2) δ) (edgeCY (u0 + 1 / 2) δ) k

noncomputable def dyadSelCoeff (σ u0 β δ : ℝ) (k : ℕ) : ℂ :=
  if β = 0 then (if k = 0 then dyadCoefAW σ u0 δ 0 1 0 else 0)
  else dyadCoefAW σ u0 δ β (dyadOmega u0 / |β|) k

theorem edgeA_pos (σ : ℝ) (hσ : 0 < σ) : 0 < edgeA σ := by
  unfold edgeA; have := Real.sqrt_pos.2 hσ; positivity

theorem edgeA_le (σ : ℝ) (hσ : 0 < σ) (hσ2 : σ ≤ 1 / 2) : edgeA σ ≤ 1 / 20 := by
  unfold edgeA
  have : Real.sqrt σ ≤ 4 / 5 := by
    rw [Real.sqrt_le_left (by norm_num)]; linarith
  linarith

theorem poleOmega_pos_or (σ u0 β : ℝ) (hσ : 0 < σ) (hc : 0 ≤ u0 + 1 / 2) :
    0 ≤ poleOmega σ u0 β := by
  have := edgeA_pos σ hσ
  unfold poleOmega; split_ifs
  · exact le_min (le_min (by norm_num) this.le) hc
  · exact le_min (by norm_num) this.le

theorem poleOmega_le_edgeA (σ u0 β : ℝ) : poleOmega σ u0 β ≤ edgeA σ := by
  unfold poleOmega; split_ifs
  · exact (min_le_left _ _).trans ((min_le_right _ _))
  · exact min_le_right _ _

theorem poleOmega_le_twentieth (σ u0 β : ℝ) : poleOmega σ u0 β ≤ 1 / 20 := by
  unfold poleOmega; split_ifs
  · exact (min_le_left _ _).trans (min_le_left _ _)
  · exact min_le_left _ _

theorem poleOmega_le_c (σ u0 β : ℝ) (hβ : β < 0) : poleOmega σ u0 β ≤ u0 + 1 / 2 := by
  unfold poleOmega; rw [if_pos hβ]; exact min_le_right _ _

theorem poleSel_fixed (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hσ2 : σ ≤ 1 / 2) (hδ : 0 < δ) (hw : 0 ≤ w)
    (hc0 : 0 ≤ u0 + 1 / 2) (hcp : u0 + 1 / 2 ≤ edgeA σ) (hβw : |β| * w ≤ edgeA σ)
    (hs : |β| * w ≤ 1 / 20) (hseg : -(1 / 2) ≤ u0 + β * w) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ ((u0 + β * x : ℝ) : ℂ) -
        ∑ k ∈ range (poleSelN σ δ), poleSelCoeff σ u0 β δ k * (x : ℂ) ^ k‖ ≤ δ := by
  intro x hx0 hxw
  have hτ : 0 < σ / 2 := by linarith
  have hτ4 : σ / 2 ≤ 1 / 4 := by linarith
  have e2 : 2 * (σ / 2) = σ := by ring
  have hA := edgeA_pos σ hσ
  have hAd : 2 * edgeA σ = Real.sqrt σ / 8 := by unfold edgeA; ring
  have hN : 0 < poleSelN σ δ := by
    unfold poleSelN; exact lt_of_lt_of_le (poleCn_pos δ) (le_max_left _ _)
  by_cases hdeg : poleOmega σ u0 β = 0 ∨ β = 0
  · -- constant polynomial
    have hx : x = 0 ∨ β = 0 := by
      rcases hdeg with h | h
      · by_cases hβ : β < 0
        · have hcz : u0 + 1 / 2 = 0 := by
            have h1 := poleOmega_le_c σ u0 β hβ
            have h2 := poleOmega_pos_or σ u0 β hσ hc0
            have h3 : poleOmega σ u0 β = min (min (1 / 20) (edgeA σ)) (u0 + 1 / 2) := by
              unfold poleOmega; rw [if_pos hβ]
            rw [h3, min_eq_iff] at h
            rcases h with ⟨h4, h5⟩ | ⟨h4, h5⟩
            · have := (min_eq_iff.1 h4)
              rcases this with ⟨h6, _⟩ | ⟨h6, _⟩ <;> linarith
            · exact h4
          left
          have h1 : β * w ≥ 0 := by linarith
          have hw0 : w ≤ 0 := by nlinarith
          linarith
        · exfalso
          have h3 : poleOmega σ u0 β = min (1 / 20) (edgeA σ) := by
            unfold poleOmega; rw [if_neg hβ]
          rw [h3, min_eq_iff] at h
          rcases h with ⟨h2, _⟩ | ⟨h2, _⟩ <;> linarith
      · right; exact h
    have hu : u0 + β * x = u0 := by rcases hx with h | h <;> simp [h]
    have hmain := mordellMoment_edgePole_cheb_fixed (σ / 2) u0 0 1 δ hδ hτ hτ4 one_pos
      (by rw [e2]; simp only [abs_zero, zero_mul, add_zero, abs_of_nonneg hc0]; linarith [hAd, Real.sqrt_nonneg σ])
      (by intro t _ _; simp only [zero_mul, add_zero]; linarith) 0 ⟨le_rfl, zero_le_one⟩
    simp only [e2, mul_zero, add_zero] at hmain
    simp only [poleSelCoeff, if_pos hdeg, poleSelN]
    unfold poleSelN at hN
    rw [Finset.sum_eq_single_of_mem 0 (Finset.mem_range.2 hN)]
    · simp only [if_true, pow_zero, mul_one, poleCoefAW]
      rw [hu]
      rw [Finset.sum_eq_single_of_mem 0 (Finset.mem_range.2 hN)] at hmain
      · simpa using hmain
      · intro b _ hb; simp [hb]
    · intro b _ hb; simp [hb]
  · push_neg at hdeg
    obtain ⟨hω0, hβ0⟩ := hdeg
    have hβpos : 0 < |β| := abs_pos.2 hβ0
    have hωpos : 0 < poleOmega σ u0 β := lt_of_le_of_ne (poleOmega_pos_or σ u0 β hσ hc0) (Ne.symm hω0)
    have hw'pos : 0 < poleOmega σ u0 β / |β| := by positivity
    have hbw' : |β| * (poleOmega σ u0 β / |β|) = poleOmega σ u0 β := by field_simp
    have hxw' : x ≤ poleOmega σ u0 β / |β| := by
      refine hxw.trans ?_
      rw [le_div_iff₀ hβpos, mul_comm]
      by_cases hβ : β < 0
      · have h3 : poleOmega σ u0 β = min (min (1 / 20) (edgeA σ)) (u0 + 1 / 2) := by
          unfold poleOmega; rw [if_pos hβ]
        have : |β| * w ≤ u0 + 1 / 2 := by
          rw [abs_of_neg hβ]; nlinarith
        rw [h3]
        simp only [le_min_iff]
        exact ⟨⟨by linarith, hβw⟩, this⟩
      · have h3 : poleOmega σ u0 β = min (1 / 20) (edgeA σ) := by
          unfold poleOmega; rw [if_neg hβ]
        rw [h3]
        simp only [le_min_iff]
        exact ⟨hs, hβw⟩
    have hdw : |u0 + 1 / 2| + |β| * (poleOmega σ u0 β / |β|) ≤ Real.sqrt (2 * (σ / 2)) / 8 := by
      rw [abs_of_nonneg hc0, hbw', e2]
      have := poleOmega_le_edgeA σ u0 β
      linarith
    have hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → 0 ≤ u0 + β * (poleOmega σ u0 β / |β|) * t + 1 / 2 := by
      intro t h0 h1
      by_cases hβ : 0 ≤ β
      · have : 0 ≤ β * (poleOmega σ u0 β / |β|) * t := by positivity
        linarith
      · rw [not_le] at hβ
        have h3 := poleOmega_le_c σ u0 β hβ
        have : β * (poleOmega σ u0 β / |β|) = -poleOmega σ u0 β := by
          have : β * (poleOmega σ u0 β / |β|) = -(|β| * (poleOmega σ u0 β / |β|)) := by
            rw [abs_of_neg hβ]; ring
          rw [this, hbw']
        rw [this]
        nlinarith
    have hmain := mordellMoment_edgePole_cheb_fixed (σ / 2) u0 β (poleOmega σ u0 β / |β|) δ hδ hτ hτ4 hw'pos hdw hlo x
      ⟨hx0, hxw'⟩
    simp only [e2] at hmain
    simp only [poleSelCoeff, if_neg (not_or.2 ⟨hω0, hβ0⟩), poleCoefAW]
    exact hmain

theorem dyadOmega_pos (u0 : ℝ) (hc : 0 < u0 + 1 / 2) : 0 < dyadOmega u0 := by
  unfold dyadOmega; exact lt_min (by norm_num) (by positivity)

theorem dyadSel_fixed (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hσ2 : σ ≤ 1 / 2) (hδ : 0 < δ) (hw : 0 ≤ w)
    (hc : 0 < u0 + 1 / 2) (hc4 : u0 + 1 / 2 ≤ 1 / 4) (hs : |β| * w ≤ 1 / 20)
    (hcell : |β| * w ≤ (u0 + 1 / 2) / 4) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ ((u0 + β * x : ℝ) : ℂ) -
        ∑ k ∈ range (edgeCn (u0 + 1 / 2) δ), dyadSelCoeff σ u0 β δ k * (x : ℂ) ^ k‖ ≤ δ := by
  intro x hx0 hxw
  have hτ : 0 < σ / 2 := by linarith
  have hτ4 : σ / 2 ≤ 1 / 4 := by linarith
  have e2 : 2 * (σ / 2) = σ := by ring
  have hN := edgeCn_pos (u0 + 1 / 2) δ
  by_cases hβ : β = 0
  · have hmain := mordellMoment_edge_dyadic_cheb_fixed (σ / 2) u0 0 1 δ hδ hτ hτ4 one_pos hc hc4
      (by simp) (by simp only [abs_zero, zero_mul]; positivity) 0 le_rfl zero_le_one
    simp only [e2, mul_zero, add_zero] at hmain
    simp only [dyadSelCoeff, if_pos hβ]
    subst hβ
    rw [Finset.sum_eq_single_of_mem 0 (Finset.mem_range.2 hN)] 
    · rw [Finset.sum_eq_single_of_mem 0 (Finset.mem_range.2 hN)] at hmain
      · simpa [dyadCoefAW] using hmain
      · intro b _ hb; simp [hb]
    · intro b _ hb; simp [hb]
  · have hβpos : 0 < |β| := abs_pos.2 hβ
    have hω := dyadOmega_pos u0 hc
    have hw'pos : 0 < dyadOmega u0 / |β| := by positivity
    have hbw' : |β| * (dyadOmega u0 / |β|) = dyadOmega u0 := by field_simp
    have hxw' : x ≤ dyadOmega u0 / |β| := by
      refine hxw.trans ?_
      rw [le_div_iff₀ hβpos, mul_comm]
      unfold dyadOmega
      exact le_min hs hcell
    have h1 : |β| * (dyadOmega u0 / |β|) ≤ 1 / 20 := by rw [hbw']; exact min_le_left _ _
    have h2 : |β| * (dyadOmega u0 / |β|) ≤ (u0 + 1 / 2) / 4 := by rw [hbw']; exact min_le_right _ _
    have hmain := mordellMoment_edge_dyadic_cheb_fixed (σ / 2) u0 β (dyadOmega u0 / |β|) δ hδ hτ hτ4 hw'pos hc hc4
      h1 h2 x hx0 hxw'
    simp only [e2] at hmain
    simp only [dyadSelCoeff, if_neg hβ, dyadCoefAW]
    exact hmain

end ThreeTen
end DirichletDivisor
