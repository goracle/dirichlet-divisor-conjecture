module
public import DirichletDivisor.QuadJH

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor

/-! # The local correction weights `V(k)` (§4)

`V(k) = ∫_{max(-1,t_k)}^{1} η(u) (N'(1+δu)² - k) du`.  Three cases:
* `t_k ≥ 1`: `V(k) = 0` (`hInt_tail_zero`);
* `1 - ε < t_k < 1`: the whole integral lies in the deleted cap; quadrature value `0`
  (`hInt_cap_case`);
* `t_k ≤ 1 - ε`: partition `[max(t_k, -1+ε), 1-ε]` into panels of length `≤ ε/2`
  (`Vk_quad`, from the generic `hInt_partial`).
The amplitude `phiV` has sup bound `(33/8) N' δ + |N' - k|` on the panel ellipses (`phiV_bound`),
which is `O(H)` when `N'δ, |N'-k| = O(H)`.
-/

/-! ## Parameter facts for `ε = 1/(2 (A+6) log N)` -/

theorem eps_facts (N A ε : ℝ) (hN : 1 < N) (hA : 0 ≤ A) (hL1 : 1 ≤ Real.log N)
    (hε : ε = 1 / (2 * (A + 6) * Real.log N)) :
    0 < ε ∧ ε ≤ 1 ∧ Real.exp (-(1 / (2 * ε))) = N ^ (-(A + 6)) := by
  have hL : 0 < Real.log N := by linarith
  have hT : 0 < A + 6 := by linarith
  have h2TL : 0 < 2 * (A + 6) * Real.log N := mul_pos (mul_pos two_pos hT) hL
  have h12 : 1 ≤ 2 * (A + 6) * Real.log N := by
    nlinarith [mul_nonneg hA hL.le]
  refine ⟨?_, ?_, ?_⟩
  · rw [hε]
    exact one_div_pos.2 h2TL
  · rw [hε, div_le_one h2TL]
    exact h12
  · rw [hε]
    exact exp_endpoint_eq N (A + 6) hN hT

/-! ## Lower cap -/

theorem lower_cap_le (Φ : ℂ → ℂ) (δ B ε c0 : ℝ)
    (hΦb : ∀ u : ℂ, ‖u‖ ≤ 3 / 2 → 0 < (1 + (δ : ℂ) * u).re → ‖Φ u‖ ≤ B)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hB : 0 ≤ B) (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (hc0 : -1 ≤ c0) :
    ‖∫ u in c0..(max c0 (-1 + ε)), hInt Φ u‖
      ≤ B * ε * (Real.exp (-(1 / (2 * ε))) / bumpMass) := by
  by_cases h : -1 + ε ≤ c0
  · rw [max_eq_left h, intervalIntegral.integral_same, norm_zero]
    exact mul_nonneg (mul_nonneg hB hε0.le) (div_nonneg (Real.exp_pos _).le bumpMass_pos.le)
  · push_neg at h
    rw [max_eq_right h.le]
    exact cap_integral_le (hInt Φ) c0 (-1 + ε) ε B hε0 hε1 hB h.le (by linarith)
      (fun u hu => by linarith [neg_le_abs u, hu.2])
      (fun u hu => hInt_norm_le δ B Φ hΦb hδ0 hδ1 u ⟨by linarith [hu.1], by linarith [hu.2]⟩)

/-! ## Generic estimate with a free lower limit `c0` -/

theorem hInt_partial {D : ℕ} (R : PosRule D) (δ B m : ℝ) (Φ : ℂ → ℂ) (N A ε c0 : ℝ)
    (hN : 2 ≤ N) (hA : 0 ≤ A) (hL1 : 1 ≤ Real.log N)
    (hε : ε = 1 / (2 * (A + 6) * Real.log N))
    (hΦd : ∀ u : ℂ, 0 < (1 + (δ : ℂ) * u).re → DifferentiableAt ℂ Φ u)
    (hΦb : ∀ u : ℂ, ‖u‖ ≤ 3 / 2 → 0 < (1 + (δ : ℂ) * u).re → ‖Φ u‖ ≤ B)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2)
    (hD : 4 * ((A + 6) + 6) * Real.log N - 1 ≤ D)
    (hm : m ≤ 4) (hK : 8 * (|1 / bumpMass| * B) ≤ N ^ m)
    (hKcap : 2 * B / bumpMass ≤ N)
    (hc0 : -1 ≤ c0) (hc1 : c0 ≤ 1 - ε)
    (J : ℕ) (a : ℕ → ℝ) (ha : StrictMono a)
    (ha0 : a 0 = max c0 (-1 + ε)) (haJ : a J = 1 - ε)
    (hh : ∀ j, j < J → a (j + 1) - a j ≤ ε / 2) :
    ‖(∫ u in c0..1, hInt Φ u)
        - ∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * gInt (1 / bumpMass) Φ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ)‖
      ≤ N ^ (-(A + 1)) := by
  have hN1 : 1 < N := by linarith
  have hT : 0 < A + 6 := by linarith
  obtain ⟨hε0, hε1, hexp⟩ := eps_facts N A ε hN1 hA hL1 hε
  have hB : 0 ≤ B := by
    have h0 : 0 < (1 + (δ : ℂ) * 0).re := by simp
    exact (norm_nonneg _).trans (hΦb 0 (by norm_num) h0)
  have ha0' : -1 + ε ≤ a 0 := by rw [ha0]; exact le_max_right _ _
  have hc0a : c0 ≤ a 0 := by rw [ha0]; exact le_max_left _ _
  have ha0J : a 0 ≤ a J := ha.monotone (Nat.zero_le J)
  have hq := gInt_interior R (1 / bumpMass) δ B m Φ N A hN1 hA hL1 hΦd hΦb hδ0 hδ1 hD hm hK
    J a ha (by rw [← hε]; exact ha0') (by rw [← hε]; exact haJ.le)
    (by intro j hj; rw [← hε]; exact hh j hj)
  have hc := hInt_continuousOn δ Φ hΦd hδ0 hδ1
  have hI : ∀ x y : ℝ, -1 ≤ x → x ≤ y → y ≤ 1 →
      IntervalIntegrable (hInt Φ) MeasureTheory.volume x y :=
    fun x y hx hxy hy => (hc.mono (Set.Icc_subset_Icc hx hy)).intervalIntegrable_of_Icc hxy
  have hsplit : (∫ u in c0..1, hInt Φ u)
      = (∫ u in c0..(a 0), hInt Φ u) + (∫ u in (a 0)..(a J), hInt Φ u)
        + ∫ u in (a J)..1, hInt Φ u := by
    have e1 := intervalIntegral.integral_add_adjacent_intervals
      (hI c0 (a 0) hc0 hc0a (by linarith)) (hI (a 0) (a J) (by linarith) ha0J (by linarith))
    have e2 := intervalIntegral.integral_add_adjacent_intervals
      (hI c0 (a J) hc0 (by linarith) (by linarith)) (hI (a J) 1 (by linarith) (by linarith) le_rfl)
    rw [← e2, ← e1]
  have hmid : (∫ u in (a 0)..(a J), hInt Φ u)
      = ∫ t in (a 0)..(a J), gInt (1 / bumpMass) Φ (t : ℂ) := by
    apply intervalIntegral.integral_congr
    intro u hu
    rw [Set.uIcc_of_le ha0J] at hu
    have hm' := mul_nonneg (sub_nonneg.2 (hu.2.trans haJ.le))
      (show 0 ≤ u + (1 - ε) by linarith [hu.1])
    have hu2 : u ^ 2 < 1 := by
      nlinarith [hm', mul_nonneg hε0.le (sub_nonneg.2 hε1)]
    exact hInt_eq_gInt Φ u hu2
  have cap1 := lower_cap_le Φ δ B ε c0 hΦb hδ0 hδ1 hB hε0 hε1 hc0
  rw [← ha0] at cap1
  have cap3 := cap_integral_le (hInt Φ) (a J) 1 ε B hε0 hε1 hB
    (by linarith) (by linarith)
    (fun u hu => by linarith [le_abs_self u, hu.1])
    (fun u hu => hInt_norm_le δ B Φ hΦb hδ0 hδ1 u ⟨by linarith [hu.1], hu.2⟩)
  rw [hexp] at cap1 cap3
  have hca := cap_arith B ε bumpMass N A hN hε0.le hε1 hKcap
  have hdecomp : (∫ u in c0..1, hInt Φ u)
        - (∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * gInt (1 / bumpMass) Φ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ))
      = (∫ u in c0..(a 0), hInt Φ u) + (∫ u in (a J)..1, hInt Φ u)
        - ((∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * gInt (1 / bumpMass) Φ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ))
          - ∫ t in (a 0)..(a J), gInt (1 / bumpMass) Φ (t : ℂ)) := by
    rw [hsplit, hmid]
    ring
  rw [hdecomp]
  have hfin : ‖(∫ u in c0..(a 0), hInt Φ u) + (∫ u in (a J)..1, hInt Φ u)
        - ((∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * gInt (1 / bumpMass) Φ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ))
          - ∫ t in (a 0)..(a J), gInt (1 / bumpMass) Φ (t : ℂ))‖
      ≤ ‖∫ u in c0..(a 0), hInt Φ u‖ + ‖∫ u in (a J)..1, hInt Φ u‖
        + ‖(∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * gInt (1 / bumpMass) Φ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ))
          - ∫ t in (a 0)..(a J), gInt (1 / bumpMass) Φ (t : ℂ)‖ :=
    (norm_sub_le _ _).trans (add_le_add (norm_add_le _ _) le_rfl)
  have hfin2 := two_rpow_le N A hN
  linarith [hfin, cap1, cap3, hq, hca, hfin2]

/-! ## The two degenerate cases -/

/-- `t ≥ 1`: the weight vanishes. -/
theorem hInt_tail_zero (Φ : ℂ → ℂ) (t : ℝ) (ht : 1 ≤ t) :
    ∫ u in (max (-1) t)..1, hInt Φ u = 0 := by
  rw [max_eq_right (by linarith)]
  have : ∫ u in t..1, hInt Φ u = ∫ u in t..1, (0 : ℂ) := by
    apply intervalIntegral.integral_congr
    intro u hu
    rw [Set.uIcc_of_ge ht] at hu
    have h1 : 1 ≤ |u| := by
      have := le_abs_self u
      linarith [hu.1]
    simp only [hInt, eta_eq_zero u h1]
    simp
  rw [this]
  simp

/-- `1 - ε < t < 1`: the whole integral lies in the deleted upper cap; with quadrature value
`0` the error is at most `N^{-(A+1)}`. -/
theorem hInt_cap_case (Φ : ℂ → ℂ) (δ B : ℝ) (N A ε t : ℝ)
    (hN : 2 ≤ N) (hA : 0 ≤ A) (hL1 : 1 ≤ Real.log N)
    (hε : ε = 1 / (2 * (A + 6) * Real.log N))
    (hΦb : ∀ u : ℂ, ‖u‖ ≤ 3 / 2 → 0 < (1 + (δ : ℂ) * u).re → ‖Φ u‖ ≤ B)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hKcap : 2 * B / bumpMass ≤ N)
    (ht1 : 1 - ε < t) (ht2 : t < 1) :
    ‖∫ u in (max (-1) t)..1, hInt Φ u‖ ≤ N ^ (-(A + 1)) := by
  have hN1 : 1 < N := by linarith
  obtain ⟨hε0, hε1, hexp⟩ := eps_facts N A ε hN1 hA hL1 hε
  have hB : 0 ≤ B := by
    have h0 : 0 < (1 + (δ : ℂ) * 0).re := by simp
    exact (norm_nonneg _).trans (hΦb 0 (by norm_num) h0)
  have ht0 : -1 ≤ t := by linarith
  rw [max_eq_right ht0]
  have cap := cap_integral_le (hInt Φ) t 1 ε B hε0 hε1 hB ht2.le (by linarith)
    (fun u hu => by linarith [le_abs_self u, hu.1])
    (fun u hu => hInt_norm_le δ B Φ hΦb hδ0 hδ1 u ⟨by linarith [hu.1], hu.2⟩)
  rw [hexp] at cap
  have hca := cap_arith B ε bumpMass N A hN hε0.le hε1 hKcap
  have hfin2 := two_rpow_le N A hN
  have hP : 0 ≤ N ^ (-(A + 2)) := Real.rpow_nonneg (by linarith) _
  have hX : 0 ≤ B * ε * (N ^ (-(A + 6)) / bumpMass) :=
    mul_nonneg (mul_nonneg hB hε0.le)
      (div_nonneg (Real.rpow_nonneg (by linarith) _) bumpMass_pos.le)
  linarith

/-! ## The amplitude `N'(1+δu)² - k` -/

noncomputable def phiV (N' δ k : ℝ) (u : ℂ) : ℂ :=
  (N' : ℂ) * (1 + (δ : ℂ) * u) ^ 2 - (k : ℂ)

theorem phiV_diff (N' δ k : ℝ) (u : ℂ) : DifferentiableAt ℂ (phiV N' δ k) u := by
  unfold phiV
  fun_prop

/-- `‖N'(1+δu)² - k‖ ≤ (33/8) N' δ + |N' - k|` for `‖u‖ ≤ 3/2`, `0 ≤ δ ≤ 1/2`. -/
theorem phiV_bound (N' δ k : ℝ) (u : ℂ) (hN' : 0 ≤ N') (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2)
    (hu : ‖u‖ ≤ 3 / 2) :
    ‖phiV N' δ k u‖ ≤ 33 / 8 * N' * δ + |N' - k| := by
  have hwn : ‖(1 + (δ : ℂ) * u)‖ ≤ 7 / 4 := by
    calc ‖(1 + (δ : ℂ) * u)‖ ≤ ‖(1 : ℂ)‖ + ‖(δ : ℂ) * u‖ := norm_add_le _ _
      _ = 1 + δ * ‖u‖ := by
          rw [norm_one, norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hδ0]
      _ ≤ 7 / 4 := by nlinarith [norm_nonneg u]
  have h3 : ‖(1 + (δ : ℂ) * u) + 1‖ ≤ 11 / 4 :=
    (norm_add_le _ _).trans (by rw [norm_one]; linarith)
  have e : phiV N' δ k u
      = (N' : ℂ) * ((δ : ℂ) * u * ((1 + (δ : ℂ) * u) + 1)) + ((N' - k : ℝ) : ℂ) := by
    unfold phiV
    push_cast
    ring
  have h1 : ‖(N' : ℂ) * ((δ : ℂ) * u * ((1 + (δ : ℂ) * u) + 1))‖
      = N' * (δ * ‖u‖ * ‖(1 + (δ : ℂ) * u) + 1‖) := by
    simp only [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hN',
      abs_of_nonneg hδ0]
  have h2 : ‖((N' - k : ℝ) : ℂ)‖ = |N' - k| := by
    rw [Complex.norm_real, Real.norm_eq_abs]
  have h4 : δ * ‖u‖ * ‖(1 + (δ : ℂ) * u) + 1‖ ≤ δ * (3 / 2) * (11 / 4) :=
    mul_le_mul (mul_le_mul_of_nonneg_left hu hδ0) h3 (norm_nonneg _) (by positivity)
  have h5 := mul_le_mul_of_nonneg_left h4 hN'
  have h6 : N' * (δ * (3 / 2) * (11 / 4)) = 33 / 8 * N' * δ := by ring
  rw [e]
  calc _ ≤ ‖(N' : ℂ) * ((δ : ℂ) * u * ((1 + (δ : ℂ) * u) + 1))‖ + ‖((N' - k : ℝ) : ℂ)‖ :=
        norm_add_le _ _
    _ ≤ 33 / 8 * N' * δ + |N' - k| := by rw [h1, h2]; linarith

/-- Real `V(k)`-type integral. -/
noncomputable def Vk (N' δ k t : ℝ) : ℝ :=
  ∫ u in (max (-1) t)..1, eta u * (N' * (1 + δ * u) ^ 2 - k)

theorem Vk_ofReal (N' δ k t : ℝ) :
    ((Vk N' δ k t : ℝ) : ℂ) = ∫ u in (max (-1) t)..1, hInt (phiV N' δ k) u := by
  unfold Vk
  rw [← intervalIntegral.integral_ofReal]
  apply intervalIntegral.integral_congr
  intro u _
  simp only [hInt, phiV]
  push_cast
  ring

/-- **`V(k)` quadrature, case `t_k ≤ 1 - ε`.**  Partition `[max(t_k, -1+ε), 1-ε]`
(`a 0 = max t (-1+ε)`, `a J = 1-ε`, panels `≤ ε/2`); amplitude bound
`B = (33/8) N' δ + |N'-k|`. -/
theorem Vk_quad {D : ℕ} (R : PosRule D) (N' δ k t m : ℝ) (N A ε : ℝ)
    (hN' : 0 ≤ N')
    (hN : 2 ≤ N) (hA : 0 ≤ A) (hL1 : 1 ≤ Real.log N)
    (hε : ε = 1 / (2 * (A + 6) * Real.log N))
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2)
    (hD : 4 * ((A + 6) + 6) * Real.log N - 1 ≤ D)
    (hm : m ≤ 4)
    (hK : 8 * (|1 / bumpMass| * (33 / 8 * N' * δ + |N' - k|)) ≤ N ^ m)
    (hKcap : 2 * (33 / 8 * N' * δ + |N' - k|) / bumpMass ≤ N)
    (ht : t ≤ 1 - ε)
    (J : ℕ) (a : ℕ → ℝ) (ha : StrictMono a)
    (ha0 : a 0 = max t (-1 + ε)) (haJ : a J = 1 - ε)
    (hh : ∀ j, j < J → a (j + 1) - a j ≤ ε / 2) :
    ‖((Vk N' δ k t : ℝ) : ℂ)
        - ∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * gInt (1 / bumpMass) (phiV N' δ k)
            (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ)‖
      ≤ N ^ (-(A + 1)) := by
  have hN1 : 1 < N := by linarith
  obtain ⟨hε0, hε1, -⟩ := eps_facts N A ε hN1 hA hL1 hε
  rw [Vk_ofReal]
  have hmax : max (-1 : ℝ) t ≤ 1 - ε := max_le (by linarith) ht
  have hmax2 : max (max (-1 : ℝ) t) (-1 + ε) = max t (-1 + ε) := by
    rw [max_assoc]
    exact max_eq_right (le_trans (by linarith) (le_max_right _ _))
  exact hInt_partial R δ (33 / 8 * N' * δ + |N' - k|) m (phiV N' δ k) N A ε (max (-1) t)
    hN hA hL1 hε (fun u _ => phiV_diff N' δ k u)
    (fun u hu _ => phiV_bound N' δ k u hN' hδ0 hδ1 hu)
    hδ0 hδ1 hD hm hK hKcap (le_max_left _ _) hmax J a ha (by rw [ha0, hmax2]) haJ hh

end DirichletDivisor
