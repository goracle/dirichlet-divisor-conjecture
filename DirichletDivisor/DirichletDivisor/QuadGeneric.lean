module
public import DirichletDivisor.QuadFull

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor

/-! # Generic analytic amplitude (§4: `J_H` and `V(k)`)

`gInt C Φ u = C · exp(-1/(1-u²)) · Φ u`.  The Fourier integrand is the case
`Φ u = (1+δu)^s e^{2πiξu}`; the main term `J_H` takes `Φ = P(N'(1+δu)²) - 1/144` and the local
weights take `Φ = N'(1+δu)² - k`.

Hypotheses on `Φ` are exactly what the note verifies on the panel ellipses:
* `hΦd`: `Φ` is complex differentiable wherever `Re(1+δu) > 0`;
* `hΦb`: `‖Φ u‖ ≤ B` whenever `‖u‖ ≤ 3/2` and `Re(1+δu) > 0`.

Results:
* `gInt_panel`: panel hypotheses of `composite_quad_error` with `M = |C| B`;
* `gInt_composite_error`: composite error `≤ 8 |C| B 2^{-D}`;
* `half_pow_le`: parameter arithmetic `K 2^{-D} ≤ N^{-(A+2)}`;
* `gInt_eq_of_lt`: `eta u * Φ u` agrees with `gInt` on `(-1,1)`.
-/

noncomputable def gInt (C : ℝ) (Φ : ℂ → ℂ) (u : ℂ) : ℂ :=
  (C : ℂ) * Complex.exp (-(1 / (1 - u ^ 2))) * Φ u

/-- Honest integrand `η(u) Φ(u)` on the real line. -/
noncomputable def hInt (Φ : ℂ → ℂ) (u : ℝ) : ℂ := (eta u : ℂ) * Φ (u : ℂ)

theorem hInt_eq_gInt (Φ : ℂ → ℂ) (u : ℝ) (hu : u ^ 2 < 1) :
    hInt Φ u = gInt (1 / bumpMass) Φ (u : ℂ) := by
  have hη : (eta u : ℂ) = ((1 / bumpMass : ℝ) : ℂ) * Complex.exp (-(1 / (1 - (u : ℂ) ^ 2))) := by
    rw [eta, bump_eq_exp u hu]
    push_cast
    ring
  unfold hInt gInt
  rw [hη]

theorem gInt_differentiableAt (C δ : ℝ) (Φ : ℂ → ℂ) (u : ℂ) (h1 : 0 < (1 - u ^ 2).re)
    (hΦ : DifferentiableAt ℂ Φ u) : DifferentiableAt ℂ (gInt C Φ) u := by
  have hw0 : (1 - u ^ 2) ≠ 0 := by
    intro h0
    rw [h0] at h1
    simp at h1
  have hw : DifferentiableAt ℂ (fun u : ℂ => 1 - u ^ 2) u := by fun_prop
  have h1' : DifferentiableAt ℂ (fun u : ℂ => 1 / (1 - u ^ 2)) u :=
    (differentiableAt_const (1 : ℂ)).div hw hw0
  have h2' : DifferentiableAt ℂ (fun u : ℂ => Complex.exp (-(1 / (1 - u ^ 2)))) u :=
    h1'.neg.cexp
  exact ((differentiableAt_const (C : ℂ)).mul h2').mul hΦ

/-- Panel hypotheses for the generic integrand. -/
theorem gInt_panel (C δ ε α h B : ℝ) (Φ : ℂ → ℂ)
    (hΦd : ∀ u : ℂ, 0 < (1 + (δ : ℂ) * u).re → DifferentiableAt ℂ Φ u)
    (hΦb : ∀ u : ℂ, ‖u‖ ≤ 3 / 2 → 0 < (1 + (δ : ℂ) * u).re → ‖Φ u‖ ≤ B)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (hα : -1 + ε ≤ α) (hαh : α + h ≤ 1 - ε) (hh0 : 0 < h) (hh1 : h ≤ ε / 2) :
    ∃ U : Set ℂ, IsOpen U ∧ filledE2 ⊆ U ∧
      DifferentiableOn ℂ (fun z : ℂ => gInt C Φ ((α : ℂ) + (h : ℂ) * z)) U ∧
      ∀ z ∈ filledE2, ‖gInt C Φ ((α : ℂ) + (h : ℂ) * z)‖ ≤ |C| * B := by
  refine ⟨{z : ℂ | 0 < (1 - ((α : ℂ) + (h : ℂ) * z) ^ 2).re
      ∧ 0 < (1 + (δ : ℂ) * ((α : ℂ) + (h : ℂ) * z)).re}, ?_, ?_, ?_, ?_⟩
  · have c1 : Continuous (fun z : ℂ => (1 - ((α : ℂ) + (h : ℂ) * z) ^ 2).re) := by fun_prop
    have c2 : Continuous
        (fun z : ℂ => (1 + (δ : ℂ) * ((α : ℂ) + (h : ℂ) * z)).re) := by fun_prop
    exact (isOpen_lt (continuous_const (y := (0 : ℝ))) c1).inter
      (isOpen_lt (continuous_const (y := (0 : ℝ))) c2)
  · intro z hz
    obtain ⟨a1, a2, -⟩ := panel_point_facts δ ε α h z hz hδ0 hδ1 hε0 hε1 hα hαh hh0 hh1
    exact ⟨a1, a2⟩
  · intro z hz
    obtain ⟨hz1, hz2⟩ := hz
    have hd : DifferentiableAt ℂ (gInt C Φ) ((α : ℂ) + (h : ℂ) * z) :=
      gInt_differentiableAt C δ Φ _ hz1 (hΦd _ hz2)
    have hl : DifferentiableAt ℂ (fun z : ℂ => (α : ℂ) + (h : ℂ) * z) z := by fun_prop
    exact (DifferentiableAt.comp z hd hl).differentiableWithinAt
  · intro z hz
    obtain ⟨a1, a2, a3, a4, a5⟩ :=
      panel_point_facts δ ε α h z hz hδ0 hδ1 hε0 hε1 hα hαh hh0 hh1
    set u : ℂ := (α : ℂ) + (h : ℂ) * z with hu
    have hu1 : ‖u‖ ≤ |u.re| + |u.im| := by
      first
        | exact Complex.norm_le_abs_re_add_abs_im u
        | exact Complex.abs_le_abs_re_add_abs_im u
    have hu2 : ‖u‖ ≤ 3 / 2 := by
      have : 3 * ε / 16 ≤ 3 / 16 := by linarith
      linarith
    have e1 : ‖Complex.exp (-(1 / (1 - u ^ 2)))‖ ≤ 1 :=
      norm_exp_neg_inv_le _ a1.le
    have e2 : ‖Φ u‖ ≤ B := hΦb u hu2 a2
    unfold gInt
    rw [norm_mul, norm_mul, Complex.norm_real, Real.norm_eq_abs]
    have p1 : 0 ≤ ‖Complex.exp (-(1 / (1 - u ^ 2)))‖ := norm_nonneg _
    have p2 : 0 ≤ ‖Φ u‖ := norm_nonneg _
    have q1 : |C| * ‖Complex.exp (-(1 / (1 - u ^ 2)))‖ ≤ |C| * 1 :=
      mul_le_mul_of_nonneg_left e1 (abs_nonneg _)
    have q2 := mul_le_mul q1 e2 p2 (by positivity)
    calc _ ≤ |C| * 1 * B := q2
      _ = |C| * B := by ring

/-- Continuity of the real restriction of `gInt` on `[-1+ε, 1-ε]`. -/
theorem gInt_continuousOn_real (C δ ε : ℝ) (Φ : ℂ → ℂ)
    (hΦd : ∀ u : ℂ, 0 < (1 + (δ : ℂ) * u).re → DifferentiableAt ℂ Φ u)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hε0 : 0 < ε) (hε1 : ε ≤ 1) :
    ContinuousOn (fun t : ℝ => gInt C Φ (t : ℂ)) (Set.Icc (-1 + ε) (1 - ε)) := by
  intro t ht
  have e1 : (1 - (t : ℂ) ^ 2).re = 1 - t ^ 2 := by
    first
      | simp [pow_two]
      | norm_num [pow_two]
  have e2 : (1 + (δ : ℂ) * (t : ℂ)).re = 1 + δ * t := by simp
  have p1 : 0 < 1 - t ^ 2 := by
    have hm := mul_nonneg (sub_nonneg.2 ht.2) (show 0 ≤ t + (1 - ε) by linarith [ht.1])
    nlinarith [hm, mul_nonneg hε0.le (sub_nonneg.2 hε1)]
  have p2 : 0 < 1 + δ * t := by
    nlinarith [mul_nonneg hδ0 (show 0 ≤ t + 1 by linarith [ht.1])]
  have hd : DifferentiableAt ℂ (gInt C Φ) (t : ℂ) :=
    gInt_differentiableAt C δ Φ (t : ℂ) (by rw [e1]; exact p1) (hΦd _ (by rw [e2]; exact p2))
  exact (hd.continuousAt.comp Complex.continuous_ofReal.continuousAt).continuousWithinAt

/-- **Composite error for a generic amplitude.** -/
theorem gInt_composite_error {D : ℕ} (R : PosRule D) (C δ ε B : ℝ) (Φ : ℂ → ℂ)
    (hΦd : ∀ u : ℂ, 0 < (1 + (δ : ℂ) * u).re → DifferentiableAt ℂ Φ u)
    (hΦb : ∀ u : ℂ, ‖u‖ ≤ 3 / 2 → 0 < (1 + (δ : ℂ) * u).re → ‖Φ u‖ ≤ B)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (J : ℕ) (a : ℕ → ℝ) (ha : StrictMono a) (ha0 : -1 + ε ≤ a 0) (haJ : a J ≤ 1 - ε)
    (hh : ∀ j, j < J → a (j + 1) - a j ≤ ε / 2) :
    ‖∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * gInt C Φ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ)
        - ∫ t in (a 0)..(a J), gInt C Φ (t : ℂ)‖
      ≤ 8 * (|C| * B) * (1 / 2 : ℝ) ^ D := by
  set Mb : ℝ := |C| * B with hMb
  have hB : 0 ≤ B := by
    -- `Φ 0` is bounded by `B`, so `B ≥ 0`
    have h0 : 0 < (1 + (δ : ℂ) * 0).re := by simp
    exact (norm_nonneg _).trans (hΦb 0 (by norm_num) h0)
  have hMb0 : 0 ≤ Mb := mul_nonneg (abs_nonneg _) hB
  have hcont : ContinuousOn (fun t : ℝ => gInt C Φ (t : ℂ)) (Set.Icc (a 0) (a J)) :=
    (gInt_continuousOn_real C δ ε Φ hΦd hδ0 hδ1 hε0 hε1).mono (Set.Icc_subset_Icc ha0 haJ)
  have key := composite_quad_error R (gInt C Φ) J a ha hcont (fun _ => Mb) (by
    intro j hj
    have hlo : a 0 ≤ a j := ha.monotone (Nat.zero_le j)
    have hhi : a (j + 1) ≤ a J := ha.monotone (Nat.succ_le_of_lt hj)
    have hpos : 0 < a (j + 1) - a j := sub_pos.2 (ha (Nat.lt_succ_self j))
    obtain ⟨U, hU, hsub, hd, hb⟩ := gInt_panel C δ ε (a j) (a (j + 1) - a j) B Φ hΦd hΦb
      hδ0 hδ1 hε0 hε1 (by linarith) (by linarith) hpos (hh j hj)
    exact ⟨U, hU, hsub, hd, hb⟩)
  have hsum : ∑ j ∈ Finset.range J, (a (j + 1) - a j) * (4 * Mb * (1 / 2 : ℝ) ^ D)
      = (a J - a 0) * (4 * Mb * (1 / 2 : ℝ) ^ D) := by
    rw [← Finset.sum_mul, Finset.sum_range_sub a J]
  have hK : 0 ≤ 4 * Mb * (1 / 2 : ℝ) ^ D :=
    mul_nonneg (mul_nonneg (by norm_num) hMb0) (by positivity)
  calc _ ≤ ∑ j ∈ Finset.range J, (a (j + 1) - a j) * (4 * Mb * (1 / 2 : ℝ) ^ D) := key
    _ = (a J - a 0) * (4 * Mb * (1 / 2 : ℝ) ^ D) := hsum
    _ ≤ 2 * (4 * Mb * (1 / 2 : ℝ) ^ D) :=
        mul_le_mul_of_nonneg_right (by linarith) hK
    _ = 8 * Mb * (1 / 2 : ℝ) ^ D := by ring

/-! ## Parameter arithmetic: `K 2^{-D} ≤ N^{-(A+2)}` -/

/-- If `K ≤ N^m` and `D log 2 ≥ (A + 2 + m) log N` then `K (1/2)^D ≤ N^{-(A+2)}`. -/
theorem half_pow_le (N A m K : ℝ) (D : ℕ) (hN : 1 < N) (hK : K ≤ N ^ m)
    (hD : (A + 2 + m) * Real.log N ≤ (D : ℝ) * Real.log 2) (hK0 : 0 ≤ K) :
    K * (1 / 2 : ℝ) ^ D ≤ N ^ (-(A + 2)) := by
  have hNpos : 0 < N := by linarith
  have hpow : (1 / 2 : ℝ) ^ D = Real.exp (-((D : ℝ) * Real.log 2)) := by
    rw [← Real.rpow_natCast, Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 1 / 2), one_div,
      Real.log_inv]
    congr 1
    ring
  have hNp : N ^ (-(A + 2)) = Real.exp (Real.log N * (-(A + 2))) :=
    Real.rpow_def_of_pos hNpos _
  have hNm : N ^ m = Real.exp (Real.log N * m) := Real.rpow_def_of_pos hNpos _
  have h1 : K * (1 / 2 : ℝ) ^ D ≤ N ^ m * (1 / 2 : ℝ) ^ D :=
    mul_le_mul_of_nonneg_right hK (by positivity)
  refine h1.trans ?_
  rw [hpow, hNm, hNp, ← Real.exp_add]
  apply Real.exp_le_exp.2
  nlinarith [hD]

/-- Degree condition used throughout: `D ≥ 4(T+6) log N - 1` with `T = A+6`, `log N ≥ 1`
gives `D log 2 ≥ (A + 2 + m) log N` for any `m ≤ 4`. -/
theorem degree_cond (N A m : ℝ) (D : ℕ) (hA : 0 ≤ A) (hL1 : 1 ≤ Real.log N) (hm : m ≤ 4)
    (hD : 4 * ((A + 6) + 6) * Real.log N - 1 ≤ D) :
    (A + 2 + m) * Real.log N ≤ (D : ℝ) * Real.log 2 := by
  have hlog2 : (0.69 : ℝ) < Real.log 2 := by
    have := Real.log_two_gt_d9
    linarith
  have hnn : (0 : ℝ) ≤ (D : ℝ) := Nat.cast_nonneg D
  have hDl : (4 * ((A + 6) + 6) * Real.log N - 1) * 0.69 ≤ (D : ℝ) * Real.log 2 :=
    mul_le_mul hD hlog2.le (by norm_num) hnn
  nlinarith [hDl, mul_nonneg hA (sub_nonneg.2 hL1), mul_nonneg hA (by linarith : (0:ℝ) ≤ Real.log N)]

/-! ## Interior estimate for a generic amplitude -/

/-- **Interior error `≤ N^{-(A+2)}`** for amplitude `Φ` with panel-ellipse bound
`‖Φ‖ ≤ B`, `8 |C| B ≤ N^m`, `m ≤ 4`. -/
theorem gInt_interior {D : ℕ} (R : PosRule D) (C δ B m : ℝ) (Φ : ℂ → ℂ) (N A : ℝ)
    (hN : 1 < N) (hA : 0 ≤ A) (hL1 : 1 ≤ Real.log N)
    (hΦd : ∀ u : ℂ, 0 < (1 + (δ : ℂ) * u).re → DifferentiableAt ℂ Φ u)
    (hΦb : ∀ u : ℂ, ‖u‖ ≤ 3 / 2 → 0 < (1 + (δ : ℂ) * u).re → ‖Φ u‖ ≤ B)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2)
    (hD : 4 * ((A + 6) + 6) * Real.log N - 1 ≤ D)
    (hm : m ≤ 4) (hK : 8 * (|C| * B) ≤ N ^ m)
    (J : ℕ) (a : ℕ → ℝ) (ha : StrictMono a)
    (ha0 : -1 + 1 / (2 * (A + 6) * Real.log N) ≤ a 0)
    (haJ : a J ≤ 1 - 1 / (2 * (A + 6) * Real.log N))
    (hh : ∀ j, j < J → a (j + 1) - a j ≤ 1 / (2 * (A + 6) * Real.log N) / 2) :
    ‖∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * gInt C Φ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ)
        - ∫ t in (a 0)..(a J), gInt C Φ (t : ℂ)‖
      ≤ N ^ (-(A + 2)) := by
  have hL : 0 < Real.log N := by linarith
  have hT : 0 < A + 6 := by linarith
  have h2TL : 0 < 2 * (A + 6) * Real.log N := mul_pos (mul_pos two_pos hT) hL
  have hε0 : 0 < 1 / (2 * (A + 6) * Real.log N) := one_div_pos.2 h2TL
  have h12 : 1 ≤ 2 * (A + 6) * Real.log N := by
    nlinarith [mul_nonneg hA hL.le]
  have hε1 : 1 / (2 * (A + 6) * Real.log N) ≤ 1 := by
    rw [div_le_one h2TL]
    exact h12
  have h1 := gInt_composite_error R C δ (1 / (2 * (A + 6) * Real.log N)) B Φ hΦd hΦb hδ0 hδ1
    hε0 hε1 J a ha ha0 haJ hh
  refine h1.trans ?_
  have hB : 0 ≤ B := by
    have h0 : 0 < (1 + (δ : ℂ) * 0).re := by simp
    exact (norm_nonneg _).trans (hΦb 0 (by norm_num) h0)
  exact half_pow_le N A m (8 * (|C| * B)) D hN hK
    (degree_cond N A m D hA hL1 hm hD) (by positivity)

end DirichletDivisor
