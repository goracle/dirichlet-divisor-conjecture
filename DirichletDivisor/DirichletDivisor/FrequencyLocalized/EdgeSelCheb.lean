module

public import DirichletDivisor.FrequencyLocalized.EdgePoleCheb
public import DirichletDivisor.FrequencyLocalized.EdgeChebParams
public import DirichletDivisor.FrequencyLocalized.MordellEdgeCuts
public import DirichletDivisor.FrequencyLocalized.MordellEdgeSplit
public import DirichletDivisor.FrequencyLocalized.PolyAffineRecentre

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


/-- Normalized window length `|β| w'` in the dyadic cell. -/
noncomputable def dyadOmega (u0 : ℝ) : ℝ := min (1 / 20) ((u0 + 1 / 2) / 4)

noncomputable def poleSelN (σ δ : ℝ) : ℕ := max (poleCn δ) (2 * poleCm σ δ)


/-- Length of the fixed pole window `s ∈ [0, T]`. -/
noncomputable def poleT (σ : ℝ) : ℝ := 2 * edgeA σ

/-- Coefficients of the fixed pole polynomial `G(y) ≈ M₀(-1/2 + y)` on `y ∈ [0, T]`. -/
noncomputable def poleG (σ δ : ℝ) (q : ℕ) : ℂ :=
  edgePoleCoeff (σ / 2) (-1 / 2) 1 (poleT σ) (poleCp δ) (chebL (σ / 2)) (poleCn δ) (poleCm σ δ) q

/-- Pole-cell coefficients: the fixed polynomial `G` recentred at `s0 = u0 + 1/2` with slope `β`. -/
noncomputable def poleSelCoeff (σ u0 β δ : ℝ) (k : ℕ) : ℂ :=
  (∑ q ∈ Ico k (poleSelN σ δ), poleG σ δ q * (q.choose k : ℂ) * ((u0 + 1 / 2 : ℝ) : ℂ) ^ (q - k)) *
    (β : ℂ) ^ k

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

theorem poleT_eq (σ : ℝ) : poleT σ = Real.sqrt σ / 8 := by unfold poleT edgeA; ring

theorem poleT_pos (σ : ℝ) (hσ : 0 < σ) : 0 < poleT σ := by
  unfold poleT; have := edgeA_pos σ hσ; linarith

theorem poleG_fixed (σ δ : ℝ) (hσ : 0 < σ) (hσ2 : σ ≤ 1 / 2) (hδ : 0 < δ) (y : ℝ) (hy0 : 0 ≤ y)
    (hyT : y ≤ poleT σ) :
    ‖mordellMomentC σ ((-1 / 2 + y : ℝ) : ℂ) -
      ∑ q ∈ range (poleSelN σ δ), poleG σ δ q * (y : ℂ) ^ q‖ ≤ δ := by
  have hτ : 0 < σ / 2 := by linarith
  have hτ4 : σ / 2 ≤ 1 / 4 := by linarith
  have e2 : 2 * (σ / 2) = σ := by ring
  have hT := poleT_pos σ hσ
  have h := mordellMoment_edgePole_cheb_fixed (σ / 2) (-1 / 2) 1 (poleT σ) δ hδ hτ hτ4 hT
    (by rw [e2, ← poleT_eq]; norm_num)
    (by intro t h0 h1; have := mul_nonneg hT.le h0; linarith) y ⟨hy0, hyT⟩
  simp only [e2, one_mul] at h
  unfold poleSelN poleG
  simpa [e2] using h

theorem poleG_size (σ δ : ℝ) (hσ : 0 < σ) (hσ2 : σ ≤ 1 / 2) (hδ : 0 < δ) (y : ℝ) (hy0 : 0 ≤ y)
    (hyT : y ≤ poleT σ) :
    ∑ q ∈ range (poleSelN σ δ), ‖poleG σ δ q‖ * y ^ q ≤
      450 * (lam / 2) ^ poleCn δ + 3 * δ * lam ^ poleCn δ + 3 / Real.sqrt σ := by
  have hτ : 0 < σ / 2 := by linarith
  have hτ4 : σ / 2 ≤ 1 / 4 := by linarith
  have e2 : 2 * (σ / 2) = σ := by ring
  have hT := poleT_pos σ hσ
  have h := sum_edgePoleCoeff_fixed (σ / 2) (-1 / 2) 1 (poleT σ) δ hδ hτ hτ4 hT
    (by rw [e2, ← poleT_eq]; norm_num)
    (by intro t h0 h1; have := mul_nonneg hT.le h0; linarith) y hy0 hyT
  simp only [e2] at h
  unfold poleSelN poleG
  exact h

/-- Recentring identity for the pole polynomial. -/
theorem poleSel_recentre (σ u0 β δ x : ℝ) :
    ∑ k ∈ range (poleSelN σ δ), poleSelCoeff σ u0 β δ k * (x : ℂ) ^ k =
      ∑ q ∈ range (poleSelN σ δ), poleG σ δ q * (((u0 + 1 / 2 + β * x : ℝ)) : ℂ) ^ q := by
  have := recenter_poly (fun q => poleG σ δ q) (((u0 + 1 / 2 : ℝ)) : ℂ) ((β : ℂ) * (x : ℂ)) (poleSelN σ δ)
  have e : (((u0 + 1 / 2 + β * x : ℝ)) : ℂ) = ((u0 + 1 / 2 : ℝ) : ℂ) + (β : ℂ) * (x : ℂ) := by push_cast; ring
  rw [e, this]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  unfold poleSelCoeff
  rw [mul_pow]; ring

theorem poleSel_fixed (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hσ2 : σ ≤ 1 / 2) (hδ : 0 < δ) (hw : 0 ≤ w)
    (hc0 : 0 ≤ u0 + 1 / 2) (hlow : 0 ≤ u0 + 1 / 2 + β * w) (hup : u0 + 1 / 2 + |β| * w ≤ poleT σ) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC σ ((u0 + β * x : ℝ) : ℂ) -
        ∑ k ∈ range (poleSelN σ δ), poleSelCoeff σ u0 β δ k * (x : ℂ) ^ k‖ ≤ δ := by
  intro x hx0 hxw
  have hy0 : 0 ≤ u0 + 1 / 2 + β * x := by
    by_cases hβ : 0 ≤ β
    · nlinarith [mul_nonneg hβ hx0]
    · rw [not_le] at hβ; nlinarith
  have hyT : u0 + 1 / 2 + β * x ≤ poleT σ := by
    have h1 : β * x ≤ |β| * w := by
      calc β * x ≤ |β| * x := mul_le_mul_of_nonneg_right (le_abs_self β) hx0
        _ ≤ |β| * w := mul_le_mul_of_nonneg_left hxw (abs_nonneg β)
    linarith
  have h := poleG_fixed σ δ hσ hσ2 hδ _ hy0 hyT
  rw [poleSel_recentre]
  have e : (-1 / 2 + (u0 + 1 / 2 + β * x) : ℝ) = u0 + β * x := by ring
  rw [e] at h
  exact h

/-- General-window size: `∑ ‖d_k‖ y^k ≤ ∑ ‖G_q‖ (s0 + |β| y)^q`. -/
theorem poleSel_size_gen (σ u0 β δ y : ℝ) (hc0 : 0 ≤ u0 + 1 / 2) (hy : 0 ≤ y) :
    ∑ k ∈ range (poleSelN σ δ), ‖poleSelCoeff σ u0 β δ k‖ * y ^ k ≤
      ∑ q ∈ range (poleSelN σ δ), ‖poleG σ δ q‖ * (u0 + 1 / 2 + |β| * y) ^ q := by
  have hre := recenter_poly (fun q => ((‖poleG σ δ q‖ : ℝ) : ℂ)) (((u0 + 1 / 2 : ℝ)) : ℂ)
    ((((|β| * y : ℝ)) : ℂ)) (poleSelN σ δ)
  have hre' : ∑ q ∈ range (poleSelN σ δ), ‖poleG σ δ q‖ * (u0 + 1 / 2 + |β| * y) ^ q =
      ∑ j ∈ range (poleSelN σ δ), (∑ q ∈ Ico j (poleSelN σ δ), ‖poleG σ δ q‖ * (q.choose j : ℝ) *
        (u0 + 1 / 2) ^ (q - j)) * (|β| * y) ^ j := by
    exact_mod_cast hre
  rw [hre']
  refine Finset.sum_le_sum (fun j _ => ?_)
  unfold poleSelCoeff
  rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs, mul_pow]
  have h1 : ‖∑ q ∈ Ico j (poleSelN σ δ), poleG σ δ q * (q.choose j : ℂ) * (((u0 + 1 / 2 : ℝ)) : ℂ) ^ (q - j)‖ ≤
      ∑ q ∈ Ico j (poleSelN σ δ), ‖poleG σ δ q‖ * (q.choose j : ℝ) * (u0 + 1 / 2) ^ (q - j) := by
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun q _ => ?_))
    rw [norm_mul, norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hc0]
    simp
  have h2 : 0 ≤ y ^ j := pow_nonneg hy j
  calc ‖∑ q ∈ Ico j (poleSelN σ δ), poleG σ δ q * (q.choose j : ℂ) * (((u0 + 1 / 2 : ℝ)) : ℂ) ^ (q - j)‖ *
        |β| ^ j * y ^ j ≤ (∑ q ∈ Ico j (poleSelN σ δ), ‖poleG σ δ q‖ * (q.choose j : ℝ) * (u0 + 1 / 2) ^ (q - j)) *
        |β| ^ j * y ^ j := by
        have := mul_le_mul_of_nonneg_right h1 (mul_nonneg (pow_nonneg (abs_nonneg β) j) h2)
        nlinarith
    _ = _ := by ring

theorem poleSel_size (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hσ2 : σ ≤ 1 / 2) (hδ : 0 < δ) (hw : 0 ≤ w)
    (hc0 : 0 ≤ u0 + 1 / 2) (hup : u0 + 1 / 2 + |β| * w ≤ poleT σ) :
    ∑ k ∈ range (poleSelN σ δ), ‖poleSelCoeff σ u0 β δ k‖ * w ^ k ≤
      450 * (lam / 2) ^ poleCn δ + 3 * δ * lam ^ poleCn δ + 3 / Real.sqrt σ :=
  (poleSel_size_gen σ u0 β δ w hc0 hw).trans
    (poleG_size σ δ hσ hσ2 hδ _ (by positivity) hup)

theorem dyadOmega_pos (u0 : ℝ) (hc : 0 < u0 + 1 / 2) : 0 < dyadOmega u0 := by
  unfold dyadOmega; exact lt_min (by norm_num) (by positivity)

theorem dyadSel_fixed (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hσ2 : σ ≤ 1 / 2) (hδ : 0 < δ) (hw : 0 ≤ w)
    (hc : 0 < u0 + 1 / 2) (hc4 : u0 + 1 / 2 ≤ 1 / 4) (hs : |β| * w ≤ 1 / 20)
    (hcell : |β| * w ≤ (u0 + 1 / 2) / 4)
    (hσc : σ ≤ 256 * (u0 + 1 / 2) ^ 2) :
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
      (by simp) (by simp only [abs_zero, zero_mul]; positivity) (by rw [e2]; exact hσc) 0 le_rfl zero_le_one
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
      h1 h2 (by rw [e2]; exact hσc) x hx0 hxw'
    simp only [e2] at hmain
    simp only [dyadSelCoeff, if_neg hβ, dyadCoefAW]
    exact hmain

/-- Dyadic-cell coefficient size, slope-free. -/
theorem dyadSel_size (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hσ2 : σ ≤ 1 / 2) (hδ : 0 < δ) (hw : 0 ≤ w)
    (hc : 0 < u0 + 1 / 2) (hc4 : u0 + 1 / 2 ≤ 1 / 4) (hs : |β| * w ≤ 1 / 20)
    (hcell : |β| * w ≤ (u0 + 1 / 2) / 4)
    (hσc : σ ≤ 256 * (u0 + 1 / 2) ^ 2) :
    ∑ k ∈ range (edgeCn (u0 + 1 / 2) δ), ‖dyadSelCoeff σ u0 β δ k‖ * w ^ k ≤
      15 * (30 + 2 / (u0 + 1 / 2)) * (lam / 2) ^ edgeCn (u0 + 1 / 2) δ +
        2 * δ * lam ^ edgeCn (u0 + 1 / 2) δ := by
  have hτ : 0 < σ / 2 := by linarith
  have hτ4 : σ / 2 ≤ 1 / 4 := by linarith
  have e2 : 2 * (σ / 2) = σ := by ring
  have hN := edgeCn_pos (u0 + 1 / 2) δ
  by_cases hβ : β = 0
  · have hmain := sum_edgeChebCoeff_dyadic_fixed (σ / 2) u0 0 1 δ hδ hτ hτ4 one_pos hc hc4
      (by simp) (by simp only [abs_zero, zero_mul]; positivity) (by rw [e2]; exact hσc) 0 le_rfl zero_le_one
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
    have hxw' : w ≤ dyadOmega u0 / |β| := by
      rw [le_div_iff₀ hβpos, mul_comm]
      unfold dyadOmega
      exact le_min hs hcell
    have h1 : |β| * (dyadOmega u0 / |β|) ≤ 1 / 20 := by rw [hbw']; exact min_le_left _ _
    have h2 : |β| * (dyadOmega u0 / |β|) ≤ (u0 + 1 / 2) / 4 := by rw [hbw']; exact min_le_right _ _
    have hmain := sum_edgeChebCoeff_dyadic_fixed (σ / 2) u0 β (dyadOmega u0 / |β|) δ hδ hτ hτ4 hw'pos hc hc4
      h1 h2 (by rw [e2]; exact hσc) w hw hxw'
    simp only [dyadSelCoeff, if_neg hβ, dyadCoefAW]
    exact hmain

theorem bitsFor_anti {ε ε' : ℝ} (hε : 0 < ε) (h : ε ≤ ε') : bitsFor ε' ≤ bitsFor ε := by
  unfold bitsFor
  apply Nat.ceil_mono
  have hε' : 0 < ε' := lt_of_lt_of_le hε h
  have h1 : 1 / ε' ≤ 1 / ε := one_div_le_one_div_of_le hε h
  exact Real.logb_le_logb_of_le (by norm_num) (by positivity) h1

/-- Uniform degree bound of the dyadic Chebyshev cell (over all `c > edgeA σ`). -/
noncomputable def edgeNstar (σ δ : ℝ) : ℕ := bitsFor (δ / (48 * (30 + 32 / Real.sqrt σ))) + 1

theorem edgeCn_le_star (σ δ c : ℝ) (hσ : 0 < σ) (hδ : 0 < δ) (hc : edgeA σ < c) :
    edgeCn c δ ≤ edgeNstar σ δ := by
  have hA := edgeA_pos σ hσ
  have hsq : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hcpos : 0 < c := lt_trans hA hc
  unfold edgeCn edgeNstar
  have h1 : 2 / c ≤ 32 / Real.sqrt σ := by
    rw [div_le_div_iff₀ hcpos hsq]
    unfold edgeA at hc
    nlinarith
  have hK : 0 < 48 * (30 + 2 / c) := by positivity
  have h2 : δ / (48 * (30 + 32 / Real.sqrt σ)) ≤ δ / (48 * (30 + 2 / c)) := by
    apply div_le_div_of_nonneg_left hδ.le hK
    nlinarith
  have := bitsFor_anti (by positivity) h2
  omega

/-- Amplitude bound for the pole cell. -/
noncomputable def polePoleAmp (σ δ : ℝ) : ℝ :=
  450 * (lam / 2) ^ poleCn δ + 3 * |δ| * lam ^ poleCn δ + 3 / Real.sqrt σ

/-- Amplitude bound for the dyadic cell (uniform in `c > edgeA σ`). -/
noncomputable def dyadAmp (σ δ : ℝ) : ℝ :=
  15 * (30 + 32 / Real.sqrt σ) * (lam / 2) ^ edgeNstar σ δ + 2 * |δ| * lam ^ edgeNstar σ δ

theorem polePoleAmp_nonneg (σ δ : ℝ) : 0 ≤ polePoleAmp σ δ := by
  unfold polePoleAmp
  have := lam_pos
  positivity

theorem dyadAmp_nonneg (σ δ : ℝ) : 0 ≤ dyadAmp σ δ := by
  unfold dyadAmp
  have := lam_pos
  positivity

/-- Dyadic-cell sizes, uniform amplitude. -/
theorem dyadSel_size_star (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hσ2 : σ ≤ 1 / 2) (hδ : 0 < δ) (hw : 0 ≤ w)
    (hc : edgeA σ < u0 + 1 / 2) (hc4 : u0 + 1 / 2 ≤ 1 / 4) (hs : |β| * w ≤ 1 / 20)
    (hcell : |β| * w ≤ (u0 + 1 / 2) / 4) :
    ∑ k ∈ range (edgeCn (u0 + 1 / 2) δ), ‖dyadSelCoeff σ u0 β δ k‖ * w ^ k ≤ dyadAmp σ δ := by
  have hA := edgeA_pos σ hσ
  have hsq : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hcpos : 0 < u0 + 1 / 2 := lt_trans hA hc
  have hσc : σ ≤ 256 * (u0 + 1 / 2) ^ 2 := by
    unfold edgeA at hc
    have h2 := Real.sq_sqrt hσ.le
    nlinarith [Real.sqrt_nonneg σ]
  refine (dyadSel_size σ u0 β w δ hσ hσ2 hδ hw hcpos hc4 hs hcell hσc).trans ?_
  have hn := edgeCn_le_star σ δ _ hσ hδ hc
  have h1 : 2 / (u0 + 1 / 2) ≤ 32 / Real.sqrt σ := by
    rw [div_le_div_iff₀ hcpos hsq]
    unfold edgeA at hc
    nlinarith
  have hl1 : 1 ≤ lam / 2 := by have := lam_gt; linarith
  have hl2 : 1 ≤ lam := by have := lam_gt; linarith
  unfold dyadAmp
  rw [abs_of_pos hδ]
  have e1 : (lam / 2) ^ edgeCn (u0 + 1 / 2) δ ≤ (lam / 2) ^ edgeNstar σ δ := pow_le_pow_right₀ hl1 hn
  have e2 : lam ^ edgeCn (u0 + 1 / 2) δ ≤ lam ^ edgeNstar σ δ := pow_le_pow_right₀ hl2 hn
  have e3 : 15 * (30 + 2 / (u0 + 1 / 2)) ≤ 15 * (30 + 32 / Real.sqrt σ) := by linarith
  have p1 : 0 ≤ (lam / 2) ^ edgeCn (u0 + 1 / 2) δ := by positivity
  have p2 : 0 ≤ 15 * (30 + 2 / (u0 + 1 / 2)) := by positivity
  calc _ ≤ 15 * (30 + 32 / Real.sqrt σ) * (lam / 2) ^ edgeCn (u0 + 1 / 2) δ + 2 * δ * lam ^ edgeCn (u0 + 1 / 2) δ := by
        have := mul_le_mul_of_nonneg_right e3 p1
        linarith
    _ ≤ _ := by
        have h3 : 0 ≤ 15 * (30 + 32 / Real.sqrt σ) := by positivity
        have := mul_le_mul_of_nonneg_left e1 h3
        have := mul_le_mul_of_nonneg_left e2 (by positivity : (0 : ℝ) ≤ 2 * δ)
        linarith

theorem poleSel_size_amp (σ u0 β w δ : ℝ) (hσ : 0 < σ) (hσ2 : σ ≤ 1 / 2) (hδ : 0 < δ) (hw : 0 ≤ w)
    (hc0 : 0 ≤ u0 + 1 / 2) (hup : u0 + 1 / 2 + |β| * w ≤ poleT σ) :
    ∑ k ∈ range (poleSelN σ δ), ‖poleSelCoeff σ u0 β δ k‖ * w ^ k ≤ polePoleAmp σ δ := by
  refine (poleSel_size σ u0 β w δ hσ hσ2 hδ hw hc0 hup).trans (le_of_eq ?_)
  unfold polePoleAmp; rw [abs_of_pos hδ]

theorem edgeNstar_mono (σ σ' δ : ℝ) (h0 : 0 < σ) (h : σ ≤ σ') (hδ : 0 < δ) :
    edgeNstar σ' δ ≤ edgeNstar σ δ := by
  unfold edgeNstar
  have hs : Real.sqrt σ ≤ Real.sqrt σ' := Real.sqrt_le_sqrt h
  have hsp : 0 < Real.sqrt σ := Real.sqrt_pos.2 h0
  have h1 : 32 / Real.sqrt σ' ≤ 32 / Real.sqrt σ := div_le_div_of_nonneg_left (by norm_num) hsp hs
  have h2 : δ / (48 * (30 + 32 / Real.sqrt σ)) ≤ δ / (48 * (30 + 32 / Real.sqrt σ')) := by
    apply div_le_div_of_nonneg_left hδ.le (by positivity)
    nlinarith
  have := bitsFor_anti (by positivity) h2
  omega

theorem dyadAmp_anti (σ σ' δ : ℝ) (h0 : 0 < σ) (h : σ ≤ σ') (hδ : 0 < δ) :
    dyadAmp σ' δ ≤ dyadAmp σ δ := by
  have hs : Real.sqrt σ ≤ Real.sqrt σ' := Real.sqrt_le_sqrt h
  have hsp : 0 < Real.sqrt σ := Real.sqrt_pos.2 h0
  have h1 : 32 / Real.sqrt σ' ≤ 32 / Real.sqrt σ := div_le_div_of_nonneg_left (by norm_num) hsp hs
  have hn := edgeNstar_mono σ σ' δ h0 h hδ
  have hl1 : 1 ≤ lam / 2 := by have := lam_gt; linarith
  have hl2 : 1 ≤ lam := by have := lam_gt; linarith
  have e1 : (lam / 2) ^ edgeNstar σ' δ ≤ (lam / 2) ^ edgeNstar σ δ := pow_le_pow_right₀ hl1 hn
  have e2 : lam ^ edgeNstar σ' δ ≤ lam ^ edgeNstar σ δ := pow_le_pow_right₀ hl2 hn
  have hsp' : 0 < Real.sqrt σ' := lt_of_lt_of_le hsp hs
  unfold dyadAmp
  have p1 : 0 ≤ (lam / 2) ^ edgeNstar σ' δ := by positivity
  have c1 : 15 * (30 + 32 / Real.sqrt σ') ≤ 15 * (30 + 32 / Real.sqrt σ) := by linarith
  have c0 : 0 ≤ 15 * (30 + 32 / Real.sqrt σ) := by positivity
  have t1 := mul_le_mul c1 e1 p1 c0
  have t2 := mul_le_mul_of_nonneg_left e2 (by positivity : (0 : ℝ) ≤ 2 * |δ|)
  linarith

theorem polePoleAmp_anti (σ σ' δ : ℝ) (h0 : 0 < σ) (h : σ ≤ σ') :
    polePoleAmp σ' δ ≤ polePoleAmp σ δ := by
  have hs : Real.sqrt σ ≤ Real.sqrt σ' := Real.sqrt_le_sqrt h
  have hsp : 0 < Real.sqrt σ := Real.sqrt_pos.2 h0
  have h1 : 3 / Real.sqrt σ' ≤ 3 / Real.sqrt σ := div_le_div_of_nonneg_left (by norm_num) hsp hs
  unfold polePoleAmp
  linarith

theorem poleSelN_pos (σ δ : ℝ) : 0 < poleSelN σ δ :=
  lt_of_lt_of_le (poleCn_pos δ) (le_max_left _ _)

/-- Pole cell, arbitrary evaluation point `y ≥ 0` (beyond the fitted window). -/
theorem poleSel_size_wide (σ u0 β y δ : ℝ) (hσ : 0 < σ) (hσ2 : σ ≤ 1 / 2) (hδ : 0 < δ) (hy : 0 ≤ y)
    (hc0 : 0 ≤ u0 + 1 / 2) :
    ∑ k ∈ range (poleSelN σ δ), ‖poleSelCoeff σ u0 β δ k‖ * y ^ k ≤
      polePoleAmp σ δ * (max 1 ((u0 + 1 / 2 + |β| * y) / poleT σ)) ^ poleSelN σ δ := by
  have hT := poleT_pos σ hσ
  refine (poleSel_size_gen σ u0 β δ y hc0 hy).trans ?_
  set Y := u0 + 1 / 2 + |β| * y with hY
  have hY0 : 0 ≤ Y := by positivity
  set m := max 1 (Y / poleT σ) with hm
  have h1 : ∀ q ∈ range (poleSelN σ δ), ‖poleG σ δ q‖ * Y ^ q ≤ ‖poleG σ δ q‖ * poleT σ ^ q * m ^ poleSelN σ δ := by
    intro q hq
    have hq' := Finset.mem_range.1 hq
    have e : Y ^ q = poleT σ ^ q * (Y / poleT σ) ^ q := by
      rw [← mul_pow]; congr 1; field_simp
    have h2 : (Y / poleT σ) ^ q ≤ m ^ poleSelN σ δ :=
      (pow_le_pow_left₀ (by positivity) (le_max_right _ _) q).trans
        (pow_le_pow_right₀ (le_max_left _ _) hq'.le)
    rw [e]
    calc ‖poleG σ δ q‖ * (poleT σ ^ q * (Y / poleT σ) ^ q) = ‖poleG σ δ q‖ * poleT σ ^ q * (Y / poleT σ) ^ q := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left h2 (by positivity)
  refine (Finset.sum_le_sum h1).trans ?_
  rw [← Finset.sum_mul]
  exact mul_le_mul_of_nonneg_right (by have := poleG_size σ δ hσ hσ2 hδ _ hT.le le_rfl; unfold polePoleAmp; rw [abs_of_pos hδ]; exact this) (by positivity)

/-- Dyadic cell, arbitrary evaluation point `y ≥ 0`. -/
theorem dyadSel_size_wide (σ u0 β y δ : ℝ) (hσ : 0 < σ) (hσ2 : σ ≤ 1 / 2) (hδ : 0 < δ) (hy : 0 ≤ y)
    (hc : edgeA σ < u0 + 1 / 2) (hc4 : u0 + 1 / 2 ≤ 1 / 4) :
    ∑ k ∈ range (edgeCn (u0 + 1 / 2) δ), ‖dyadSelCoeff σ u0 β δ k‖ * y ^ k ≤
      dyadAmp σ δ * (max 1 (64 * (|β| * y) / Real.sqrt σ)) ^ edgeCn (u0 + 1 / 2) δ := by
  have hsq : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hA := edgeA_pos σ hσ
  have hcpos : 0 < u0 + 1 / 2 := lt_trans hA hc
  have hDA := dyadAmp_nonneg σ δ
  by_cases hβ : β = 0
  · have h := dyadSel_size_star σ u0 β y δ hσ hσ2 hδ hy hc hc4 (by rw [hβ]; simp) (by rw [hβ]; simp; linarith)
    refine h.trans ?_
    have : (1 : ℝ) ≤ (max 1 (64 * (|β| * y) / Real.sqrt σ)) ^ edgeCn (u0 + 1 / 2) δ :=
      one_le_pow₀ (le_max_left _ _)
    nlinarith
  · have hβp : 0 < |β| := abs_pos.2 hβ
    set ω := dyadOmega u0 with hω
    have hωp : 0 < ω := dyadOmega_pos u0 hcpos
    have hωl : Real.sqrt σ / 64 ≤ ω := by
      rw [hω]; unfold dyadOmega
      apply le_min
      · have : Real.sqrt σ ≤ 1 := by
          rw [show (1 : ℝ) = Real.sqrt 1 by simp]; exact Real.sqrt_le_sqrt (by linarith)
        linarith
      · unfold edgeA at hc; linarith
    set w' := ω / |β| with hw'
    have hw'p : 0 < w' := by positivity
    have hβw : |β| * w' = ω := by rw [hw']; field_simp
    have hbase := dyadSel_size_star σ u0 β w' δ hσ hσ2 hδ hw'p.le hc hc4
      (by rw [hβw]; exact min_le_left _ _) (by rw [hβw]; exact min_le_right _ _)
    have hdef : ∀ k, dyadSelCoeff σ u0 β δ k = dyadCoefAW σ u0 δ β w' k := fun k => by
      simp only [dyadSelCoeff, if_neg hβ]; rfl
    set m := max 1 (64 * (|β| * y) / Real.sqrt σ) with hm
    have hyw : y / w' ≤ m := by
      have e : y / w' = |β| * y / ω := by rw [hw']; field_simp
      rw [e]
      have : |β| * y / ω ≤ 64 * (|β| * y) / Real.sqrt σ := by
        rw [div_le_div_iff₀ hωp hsq]
        have h0 : 0 ≤ |β| * y := by positivity
        nlinarith
      exact this.trans (le_max_right _ _)
    have h1 : ∀ k ∈ range (edgeCn (u0 + 1 / 2) δ), ‖dyadSelCoeff σ u0 β δ k‖ * y ^ k ≤
        ‖dyadSelCoeff σ u0 β δ k‖ * w' ^ k * m ^ edgeCn (u0 + 1 / 2) δ := by
      intro k hk
      have hk' := Finset.mem_range.1 hk
      have e : y ^ k = w' ^ k * (y / w') ^ k := by
        rw [← mul_pow]; congr 1; field_simp
      have h2 : (y / w') ^ k ≤ m ^ edgeCn (u0 + 1 / 2) δ :=
        (pow_le_pow_left₀ (by positivity) hyw k).trans
          (pow_le_pow_right₀ (le_max_left _ _) hk'.le)
      rw [e]
      calc ‖dyadSelCoeff σ u0 β δ k‖ * (w' ^ k * (y / w') ^ k) =
          ‖dyadSelCoeff σ u0 β δ k‖ * w' ^ k * (y / w') ^ k := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left h2 (by positivity)
    refine (Finset.sum_le_sum h1).trans ?_
    rw [← Finset.sum_mul]
    exact mul_le_mul_of_nonneg_right hbase (by positivity)

end ThreeTen
end DirichletDivisor
