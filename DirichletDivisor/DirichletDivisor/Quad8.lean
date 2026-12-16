module
public import DirichletDivisor.PanelEllipse
public import DirichletDivisor.Endpoint

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor

/-! # Assembly of the quadrature estimate (8) of §4

* `fsInt_composite_error`: for any partition `a 0 < ⋯ < a J` of a subinterval of
  `[-1+ε, 1-ε]` into panels of length `≤ ε/2`, the composite positive rule has error at most
  `8 M 2^{-D}` with `M = |C| (7/4)^s exp(2π(|Re ξ| 3ε/16 + |Im ξ|))`.
* `exp_phase_bound`: with `ε = 1/(2 T L)` and `|Re ξ| ≤ (T L)²/2` (= `2 Ξ_quad`, `Ξ = (T L)²/4`),
  `M ≤ |C| (7/4)^s · e^{3π T L/32} · e^{2π}`.
* `quad_final_bound`: with `T = A + 6`, `D ≥ 4(T+6) L - 1`, the resulting error is `≤ N^{-(A+2)}`.
* `quad_eq8`: the three combined.
-/

/-! ## Differentiability and continuity of the Fourier integrand on the real panel range -/

theorem fsInt_differentiableAt (C δ s : ℝ) (ξ u : ℂ) (h1 : 0 < (1 - u ^ 2).re)
    (h2 : 0 < (1 + (δ : ℂ) * u).re) :
    DifferentiableAt ℂ (fsInt C δ s ξ) u := by
  have hw0 : (1 - u ^ 2) ≠ 0 := by
    intro h0
    rw [h0] at h1
    simp at h1
  have hw : DifferentiableAt ℂ (fun u : ℂ => 1 - u ^ 2) u := by fun_prop
  have hb : DifferentiableAt ℂ (fun u : ℂ => 1 + (δ : ℂ) * u) u := by fun_prop
  have hslit : (1 + (δ : ℂ) * u) ∈ Complex.slitPlane :=
    Complex.mem_slitPlane_iff.2 (Or.inl h2)
  have h1' : DifferentiableAt ℂ (fun u : ℂ => 1 / (1 - u ^ 2)) u :=
    (differentiableAt_const (1 : ℂ)).div hw hw0
  have h2' : DifferentiableAt ℂ (fun u : ℂ => Complex.exp (-(1 / (1 - u ^ 2)))) u :=
    h1'.neg.cexp
  have h3 : DifferentiableAt ℂ (fun u : ℂ => (1 + (δ : ℂ) * u) ^ (s : ℂ)) u := by
    first
      | exact hb.cpow (differentiableAt_const (s : ℂ)) hslit
      | exact hb.cpow_const hslit
  have h4 : DifferentiableAt ℂ
      (fun u : ℂ => Complex.exp (2 * Real.pi * Complex.I * ξ * u)) u := by
    fun_prop
  have hall : DifferentiableAt ℂ (fun u : ℂ => (C : ℂ)
      * Complex.exp (-(1 / (1 - u ^ 2))) * (1 + (δ : ℂ) * u) ^ (s : ℂ)
      * Complex.exp (2 * Real.pi * Complex.I * ξ * u)) u :=
    (((differentiableAt_const (C : ℂ)).mul h2').mul h3).mul h4
  exact hall

theorem fsInt_continuousOn_real (C δ s ε : ℝ) (ξ : ℂ) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2)
    (hε0 : 0 < ε) (hε1 : ε ≤ 1) :
    ContinuousOn (fun t : ℝ => fsInt C δ s ξ (t : ℂ)) (Set.Icc (-1 + ε) (1 - ε)) := by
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
  have hd : DifferentiableAt ℂ (fsInt C δ s ξ) (t : ℂ) :=
    fsInt_differentiableAt C δ s ξ (t : ℂ) (by rw [e1]; exact p1) (by rw [e2]; exact p2)
  exact (hd.continuousAt.comp Complex.continuous_ofReal.continuousAt).continuousWithinAt

/-! ## Composite rule for the Fourier integrand -/

theorem fsInt_composite_error {D : ℕ} (R : PosRule D) (C δ s ε : ℝ) (ξ : ℂ)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s) (hε0 : 0 < ε) (hε1 : ε ≤ 1)
    (J : ℕ) (a : ℕ → ℝ) (ha : StrictMono a) (ha0 : -1 + ε ≤ a 0) (haJ : a J ≤ 1 - ε)
    (hh : ∀ j, j < J → a (j + 1) - a j ≤ ε / 2) :
    ‖∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * fsInt C δ s ξ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ)
        - ∫ t in (a 0)..(a J), fsInt C δ s ξ (t : ℂ)‖
      ≤ 8 * (|C| * (7 / 4 : ℝ) ^ s
          * Real.exp (2 * Real.pi * (|ξ.re| * (3 * ε / 16) + |ξ.im| * 1)))
        * (1 / 2 : ℝ) ^ D := by
  set Mb : ℝ := |C| * (7 / 4 : ℝ) ^ s
      * Real.exp (2 * Real.pi * (|ξ.re| * (3 * ε / 16) + |ξ.im| * 1)) with hMb
  have hMb0 : 0 ≤ Mb := by
    rw [hMb]
    positivity
  have hcont : ContinuousOn (fun t : ℝ => fsInt C δ s ξ (t : ℂ)) (Set.Icc (a 0) (a J)) :=
    (fsInt_continuousOn_real C δ s ε ξ hδ0 hδ1 hε0 hε1).mono (Set.Icc_subset_Icc ha0 haJ)
  have key := composite_quad_error R (fsInt C δ s ξ) J a ha hcont (fun _ => Mb) (by
    intro j hj
    have hlo : a 0 ≤ a j := ha.monotone (Nat.zero_le j)
    have hhi : a (j + 1) ≤ a J := ha.monotone (Nat.succ_le_of_lt hj)
    have hpos : 0 < a (j + 1) - a j := sub_pos.2 (ha (Nat.lt_succ_self j))
    obtain ⟨U, hU, hsub, hd, hb⟩ := fsInt_panel C δ s ε (a j) (a (j + 1) - a j) ξ
      hδ0 hδ1 hs hε0 hε1 (by linarith) (by linarith) hpos (hh j hj)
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

/-! ## Parameter arithmetic -/

theorem exp_phase_bound (T L : ℝ) (hT : 0 < T) (hL : 0 < L) (ξ : ℂ)
    (hre : |ξ.re| ≤ (T * L) ^ 2 / 2) (him : |ξ.im| ≤ 1) :
    Real.exp (2 * Real.pi * (|ξ.re| * (3 * (1 / (2 * T * L)) / 16) + |ξ.im| * 1))
      ≤ Real.exp (3 * Real.pi * (T * L) / 32) * Real.exp (2 * Real.pi) := by
  have hT' : T ≠ 0 := hT.ne'
  have hL' : L ≠ 0 := hL.ne'
  have h2TL : 0 < 2 * T * L := mul_pos (mul_pos two_pos hT) hL
  have hε : 0 ≤ 3 * (1 / (2 * T * L)) / 16 := by
    have : 0 < 1 / (2 * T * L) := one_div_pos.2 h2TL
    positivity
  have h1 : |ξ.re| * (3 * (1 / (2 * T * L)) / 16) ≤ 3 * (T * L) / 64 := by
    calc |ξ.re| * (3 * (1 / (2 * T * L)) / 16)
        ≤ (T * L) ^ 2 / 2 * (3 * (1 / (2 * T * L)) / 16) :=
          mul_le_mul_of_nonneg_right hre hε
      _ = 3 * (T * L) / 64 := by
          first
            | (field_simp; ring)
            | field_simp
  rw [← Real.exp_add]
  apply Real.exp_le_exp.2
  have hπ := Real.pi_pos
  nlinarith [mul_le_mul_of_nonneg_left h1 hπ.le, mul_le_mul_of_nonneg_left him hπ.le]

theorem quad_final_bound (N A T K : ℝ) (D : ℕ) (hN : 1 < N) (hA : 0 ≤ A) (hT : T = A + 6)
    (hL1 : 1 ≤ Real.log N) (hD : 4 * (T + 6) * Real.log N - 1 ≤ D)
    (hK : K ≤ N) :
    K * Real.exp (3 * Real.pi * (T * Real.log N) / 32) * (1 / 2 : ℝ) ^ D
      ≤ N ^ (-(A + 2)) := by
  have hL : 0 < Real.log N := by linarith
  have hlog2 : (0.69 : ℝ) < Real.log 2 := by
    have := Real.log_two_gt_d9
    linarith
  have hpow : (1 / 2 : ℝ) ^ D = Real.exp (-((D : ℝ) * Real.log 2)) := by
    rw [← Real.rpow_natCast, Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 1 / 2), one_div,
      Real.log_inv]
    congr 1
    ring
  have hNp : N ^ (-(A + 2)) = Real.exp (Real.log N * (-(A + 2))) :=
    Real.rpow_def_of_pos (by linarith) _
  have hKe : K ≤ Real.exp (Real.log N) := by
    rw [Real.exp_log (by linarith)]
    exact hK
  have hexp : K * Real.exp (3 * Real.pi * (T * Real.log N) / 32) * (1 / 2 : ℝ) ^ D
      ≤ Real.exp (Real.log N) * Real.exp (3 * Real.pi * (T * Real.log N) / 32)
        * Real.exp (-((D : ℝ) * Real.log 2)) := by
    rw [hpow]
    exact mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_right hKe (Real.exp_pos _).le) (Real.exp_pos _).le
  refine hexp.trans ?_
  rw [hNp, ← Real.exp_add, ← Real.exp_add]
  apply Real.exp_le_exp.2
  have hπ : Real.pi < 3.15 := Real.pi_lt_d2
  have hnn : (0 : ℝ) ≤ (D : ℝ) := Nat.cast_nonneg D
  have hDl : (4 * (T + 6) * Real.log N - 1) * 0.69 ≤ (D : ℝ) * Real.log 2 :=
    mul_le_mul hD hlog2.le (by norm_num) hnn
  subst hT
  have hTL : 0 ≤ (A + 6) * Real.log N := mul_nonneg (by linarith) hL.le
  nlinarith [hDl, mul_le_mul_of_nonneg_right hπ.le hTL, mul_nonneg hA hL.le, hL1]

/-- **Equation (8) of §4, assembled.**  With `T = A + 6`, `ε = 1/(2 T log N)`, frequency
rectangle `|Re ξ| ≤ (T log N)²/2`, `|Im ξ| ≤ 1`, a positive rule exact to degree `D` with
`D ≥ 4(T+6) log N - 1` (e.g. `D = 2p - 1`, `p = ⌈2(T+6) log N⌉`), and
`8 |C| (7/4)^s e^{2π} ≤ N`, the composite error on `[a 0, a J] ⊆ [-1+ε, 1-ε]` is at most
`N^{-(A+2)}`. -/
theorem quad_eq8 {D : ℕ} (R : PosRule D) (C δ s : ℝ) (ξ : ℂ) (N A : ℝ)
    (hN : 1 < N) (hA : 0 ≤ A) (hL1 : 1 ≤ Real.log N)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s)
    (hre : |ξ.re| ≤ ((A + 6) * Real.log N) ^ 2 / 2) (him : |ξ.im| ≤ 1)
    (hD : 4 * ((A + 6) + 6) * Real.log N - 1 ≤ D)
    (hK : 8 * |C| * (7 / 4 : ℝ) ^ s * Real.exp (2 * Real.pi) ≤ N)
    (J : ℕ) (a : ℕ → ℝ) (ha : StrictMono a)
    (ha0 : -1 + 1 / (2 * (A + 6) * Real.log N) ≤ a 0)
    (haJ : a J ≤ 1 - 1 / (2 * (A + 6) * Real.log N))
    (hh : ∀ j, j < J → a (j + 1) - a j ≤ 1 / (2 * (A + 6) * Real.log N) / 2) :
    ‖∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * fsInt C δ s ξ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ)
        - ∫ t in (a 0)..(a J), fsInt C δ s ξ (t : ℂ)‖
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
  have h1 := fsInt_composite_error R C δ s (1 / (2 * (A + 6) * Real.log N)) ξ hδ0 hδ1 hs
    hε0 hε1 J a ha ha0 haJ hh
  refine h1.trans ?_
  have hph := exp_phase_bound (A + 6) (Real.log N) hT hL ξ hre him
  have hfin := quad_final_bound N A (A + 6) (8 * |C| * (7 / 4 : ℝ) ^ s * Real.exp (2 * Real.pi))
    D hN hA rfl hL1 hD hK
  have hc : 0 ≤ |C| * (7 / 4 : ℝ) ^ s := by positivity
  have h3 := mul_le_mul_of_nonneg_left hph hc
  have h4 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h3 (by norm_num : (0 : ℝ) ≤ 8))
    (by positivity : (0 : ℝ) ≤ (1 / 2 : ℝ) ^ D)
  refine h4.trans ?_
  calc 8 * (|C| * (7 / 4 : ℝ) ^ s
          * (Real.exp (3 * Real.pi * ((A + 6) * Real.log N) / 32) * Real.exp (2 * Real.pi)))
        * (1 / 2 : ℝ) ^ D
      = 8 * |C| * (7 / 4 : ℝ) ^ s * Real.exp (2 * Real.pi)
        * Real.exp (3 * Real.pi * ((A + 6) * Real.log N) / 32) * (1 / 2 : ℝ) ^ D := by ring
    _ ≤ N ^ (-(A + 2)) := hfin

end DirichletDivisor
