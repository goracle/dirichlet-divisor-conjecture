module
public import DirichletDivisor.QuadGeneric
public import DirichletDivisor.VoronoiSplit

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor

/-! # The smooth main term `J_H` (§4)

`phiJH N' δ u = P(N'(1+δu)²)` with `P(x) = x²/2 (log x + 2γ - 3/2) + x/4 - 1/144` (same `P` as
`voronoiP`), `log x = log N' + 2 Log(1+δu)` (principal branch, analytic on `Re(1+δu) > 0`).

* `hInt_full`: generic full estimate (interior + both caps) for `∫_{-1}^{1} η Φ`, mirroring `quad_full`.
* `phiJH_diff`, `phiJH_bound`: analyticity and the sup bound `‖Φ‖ ≤ 130 N'² log N'`
  on `‖u‖ ≤ 3/2, Re(1+δu) > 0` (so `x(z)` has `‖x‖ ≤ 4N'`).
* `phiJH_real`: on real `u` it is `voronoiP`.
* `JH_quad`: the final `J_H` quadrature estimate.
-/

/-! ## Generic full estimate -/

theorem hInt_continuousOn (δ : ℝ) (Φ : ℂ → ℂ)
    (hΦd : ∀ u : ℂ, 0 < (1 + (δ : ℂ) * u).re → DifferentiableAt ℂ Φ u)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) :
    ContinuousOn (hInt Φ) (Set.Icc (-1 : ℝ) 1) := by
  intro t ht
  have e2 : (1 + (δ : ℂ) * (t : ℂ)).re = 1 + δ * t := by simp
  have hb : 0 < 1 + δ * t := by
    nlinarith [mul_nonneg hδ0 (show 0 ≤ t + 1 by linarith [ht.1])]
  have hd : DifferentiableAt ℂ Φ (t : ℂ) := hΦd _ (by rw [e2]; exact hb)
  have c1 : ContinuousAt (fun u : ℝ => (eta u : ℂ)) t :=
    (Complex.continuous_ofReal.comp eta_continuous).continuousAt
  have c2 : ContinuousAt (fun u : ℝ => Φ (u : ℂ)) t :=
    hd.continuousAt.comp Complex.continuous_ofReal.continuousAt
  exact (c1.mul c2).continuousWithinAt

theorem hInt_norm_le (δ B : ℝ) (Φ : ℂ → ℂ)
    (hΦb : ∀ u : ℂ, ‖u‖ ≤ 3 / 2 → 0 < (1 + (δ : ℂ) * u).re → ‖Φ u‖ ≤ B)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (u : ℝ) (hu : u ∈ Set.Icc (-1 : ℝ) 1) :
    ‖hInt Φ u‖ ≤ B * eta u := by
  have e2 : (1 + (δ : ℂ) * (u : ℂ)).re = 1 + δ * u := by simp
  have hb : 0 < 1 + δ * u := by
    nlinarith [mul_nonneg hδ0 (show 0 ≤ u + 1 by linarith [hu.1])]
  have hn : ‖(u : ℂ)‖ ≤ 3 / 2 := by
    rw [Complex.norm_real, Real.norm_eq_abs]
    have := abs_le.2 hu
    linarith
  have h := hΦb (u : ℂ) hn (by rw [e2]; exact hb)
  unfold hInt
  rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (eta_nonneg u)]
  nlinarith [eta_nonneg u]

/-- **Full estimate for a generic amplitude** (interior composite rule + both deleted caps). -/
theorem hInt_full {D : ℕ} (R : PosRule D) (δ B m : ℝ) (Φ : ℂ → ℂ) (N A : ℝ)
    (hN : 2 ≤ N) (hA : 0 ≤ A) (hL1 : 1 ≤ Real.log N)
    (hΦd : ∀ u : ℂ, 0 < (1 + (δ : ℂ) * u).re → DifferentiableAt ℂ Φ u)
    (hΦb : ∀ u : ℂ, ‖u‖ ≤ 3 / 2 → 0 < (1 + (δ : ℂ) * u).re → ‖Φ u‖ ≤ B)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2)
    (hD : 4 * ((A + 6) + 6) * Real.log N - 1 ≤ D)
    (hm : m ≤ 4) (hK : 8 * (|1 / bumpMass| * B) ≤ N ^ m)
    (hKcap : 2 * B / bumpMass ≤ N)
    (J : ℕ) (a : ℕ → ℝ) (ha : StrictMono a)
    (ha0 : a 0 = -1 + 1 / (2 * (A + 6) * Real.log N))
    (haJ : a J = 1 - 1 / (2 * (A + 6) * Real.log N))
    (hh : ∀ j, j < J → a (j + 1) - a j ≤ 1 / (2 * (A + 6) * Real.log N) / 2) :
    ‖(∫ u in (-1 : ℝ)..1, hInt Φ u)
        - ∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * gInt (1 / bumpMass) Φ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ)‖
      ≤ N ^ (-(A + 1)) := by
  have hN1 : 1 < N := by linarith
  have hL : 0 < Real.log N := by linarith
  have hT : 0 < A + 6 := by linarith
  have h2TL : 0 < 2 * (A + 6) * Real.log N := mul_pos (mul_pos two_pos hT) hL
  have hε0 : 0 < 1 / (2 * (A + 6) * Real.log N) := one_div_pos.2 h2TL
  have h12 : 1 ≤ 2 * (A + 6) * Real.log N := by
    nlinarith [mul_nonneg hA hL.le]
  have hε1 : 1 / (2 * (A + 6) * Real.log N) ≤ 1 := by
    rw [div_le_one h2TL]
    exact h12
  have hB : 0 ≤ B := by
    have h0 : 0 < (1 + (δ : ℂ) * 0).re := by simp
    exact (norm_nonneg _).trans (hΦb 0 (by norm_num) h0)
  have hq := gInt_interior R (1 / bumpMass) δ B m Φ N A hN1 hA hL1 hΦd hΦb hδ0 hδ1 hD hm hK
    J a ha ha0.symm.le haJ.le hh
  have hc := hInt_continuousOn δ Φ hΦd hδ0 hδ1
  have hI : ∀ x y : ℝ, -1 ≤ x → x ≤ y → y ≤ 1 →
      IntervalIntegrable (hInt Φ) MeasureTheory.volume x y :=
    fun x y hx hxy hy => (hc.mono (Set.Icc_subset_Icc hx hy)).intervalIntegrable_of_Icc hxy
  have hsplit : (∫ u in (-1 : ℝ)..1, hInt Φ u)
      = (∫ u in (-1 : ℝ)..(-1 + 1 / (2 * (A + 6) * Real.log N)), hInt Φ u)
        + (∫ u in (-1 + 1 / (2 * (A + 6) * Real.log N))..(1 - 1 / (2 * (A + 6) * Real.log N)),
            hInt Φ u)
        + ∫ u in (1 - 1 / (2 * (A + 6) * Real.log N))..1, hInt Φ u := by
    have e1 := intervalIntegral.integral_add_adjacent_intervals
      (hI (-1) (-1 + 1 / (2 * (A + 6) * Real.log N)) le_rfl (by linarith) (by linarith))
      (hI (-1 + 1 / (2 * (A + 6) * Real.log N)) (1 - 1 / (2 * (A + 6) * Real.log N))
        (by linarith) (by linarith) (by linarith))
    have e2 := intervalIntegral.integral_add_adjacent_intervals
      (hI (-1) (1 - 1 / (2 * (A + 6) * Real.log N)) le_rfl (by linarith) (by linarith))
      (hI (1 - 1 / (2 * (A + 6) * Real.log N)) 1 (by linarith) (by linarith) le_rfl)
    rw [← e2, ← e1]
  have hmid : (∫ u in (-1 + 1 / (2 * (A + 6) * Real.log N))..(1 - 1 / (2 * (A + 6) * Real.log N)),
        hInt Φ u)
      = ∫ t in (a 0)..(a J), gInt (1 / bumpMass) Φ (t : ℂ) := by
    rw [ha0, haJ]
    apply intervalIntegral.integral_congr
    intro u hu
    rw [Set.uIcc_of_le (by linarith)] at hu
    have hm' := mul_nonneg (sub_nonneg.2 hu.2)
      (show 0 ≤ u + (1 - 1 / (2 * (A + 6) * Real.log N)) by linarith [hu.1])
    have hu2 : u ^ 2 < 1 := by
      nlinarith [hm', mul_nonneg hε0.le (sub_nonneg.2 hε1)]
    exact hInt_eq_gInt Φ u hu2
  have cap1 := cap_integral_le (hInt Φ) (-1) (-1 + 1 / (2 * (A + 6) * Real.log N))
    (1 / (2 * (A + 6) * Real.log N)) B hε0 hε1 hB
    (by linarith) (by linarith)
    (fun u hu => by linarith [neg_le_abs u, hu.2])
    (fun u hu => hInt_norm_le δ B Φ hΦb hδ0 hδ1 u ⟨hu.1, by linarith [hu.2]⟩)
  have cap3 := cap_integral_le (hInt Φ) (1 - 1 / (2 * (A + 6) * Real.log N)) 1
    (1 / (2 * (A + 6) * Real.log N)) B hε0 hε1 hB
    (by linarith) (by linarith)
    (fun u hu => by linarith [le_abs_self u, hu.1])
    (fun u hu => hInt_norm_le δ B Φ hΦb hδ0 hδ1 u ⟨by linarith [hu.1], hu.2⟩)
  rw [exp_endpoint_eq N (A + 6) hN1 hT] at cap1 cap3
  have hca := cap_arith B (1 / (2 * (A + 6) * Real.log N)) bumpMass N A hN hε0.le hε1 hKcap
  have hdecomp : (∫ u in (-1 : ℝ)..1, hInt Φ u)
        - (∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * gInt (1 / bumpMass) Φ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ))
      = (∫ u in (-1 : ℝ)..(-1 + 1 / (2 * (A + 6) * Real.log N)), hInt Φ u)
        + (∫ u in (1 - 1 / (2 * (A + 6) * Real.log N))..1, hInt Φ u)
        - ((∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * gInt (1 / bumpMass) Φ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ))
          - ∫ t in (a 0)..(a J), gInt (1 / bumpMass) Φ (t : ℂ)) := by
    rw [hsplit, hmid]
    ring
  rw [hdecomp]
  have hfin : ‖(∫ u in (-1 : ℝ)..(-1 + 1 / (2 * (A + 6) * Real.log N)), hInt Φ u)
        + (∫ u in (1 - 1 / (2 * (A + 6) * Real.log N))..1, hInt Φ u)
        - ((∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * gInt (1 / bumpMass) Φ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ))
          - ∫ t in (a 0)..(a J), gInt (1 / bumpMass) Φ (t : ℂ))‖
      ≤ ‖∫ u in (-1 : ℝ)..(-1 + 1 / (2 * (A + 6) * Real.log N)), hInt Φ u‖
        + ‖∫ u in (1 - 1 / (2 * (A + 6) * Real.log N))..1, hInt Φ u‖
        + ‖(∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * gInt (1 / bumpMass) Φ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ))
          - ∫ t in (a 0)..(a J), gInt (1 / bumpMass) Φ (t : ℂ)‖ :=
    (norm_sub_le _ _).trans (add_le_add (norm_add_le _ _) le_rfl)
  have hfin2 := two_rpow_le N A hN
  linarith [hfin, cap1, cap3, hq, hca, hfin2]

/-! ## The amplitude `P(N'(1+δu)²)` -/

/-- `Φ_{N',δ}(u) = P(N'(1+δu)²)` with `log x = log N' + 2 Log(1+δu)`. -/
noncomputable def phiJH (N' δ : ℝ) (u : ℂ) : ℂ :=
  ((N' : ℂ) * (1 + (δ : ℂ) * u) ^ 2) ^ 2 / 2
      * ((Real.log N' : ℂ) + 2 * Complex.log (1 + (δ : ℂ) * u)
          + 2 * (Real.eulerMascheroniConstant : ℂ) - 3 / 2)
    + (N' : ℂ) * (1 + (δ : ℂ) * u) ^ 2 / 4 - 1 / 144

theorem phiJH_diff (N' δ : ℝ) (u : ℂ) (hu : 0 < (1 + (δ : ℂ) * u).re) :
    DifferentiableAt ℂ (phiJH N' δ) u := by
  have hslit : (1 + (δ : ℂ) * u) ∈ Complex.slitPlane :=
    Complex.mem_slitPlane_iff.2 (Or.inl hu)
  have hb : DifferentiableAt ℂ (fun u : ℂ => 1 + (δ : ℂ) * u) u := by fun_prop
  have hlog : DifferentiableAt ℂ (fun u : ℂ => Complex.log (1 + (δ : ℂ) * u)) u :=
    hb.clog hslit
  have hx : DifferentiableAt ℂ (fun u : ℂ => (N' : ℂ) * (1 + (δ : ℂ) * u) ^ 2) u := by
    fun_prop
  have hin : DifferentiableAt ℂ
      (fun u : ℂ => (Real.log N' : ℂ) + 2 * Complex.log (1 + (δ : ℂ) * u)
          + 2 * (Real.eulerMascheroniConstant : ℂ) - 3 / 2) u := by
    have h1 := (differentiableAt_const (Real.log N' : ℂ)).add
      ((differentiableAt_const (2 : ℂ)).mul hlog)
    have h2 := h1.add (differentiableAt_const (2 * (Real.eulerMascheroniConstant : ℂ)))
    exact h2.sub (differentiableAt_const (3 / 2 : ℂ))
  have h3 := (((hx.pow 2).div_const 2).mul hin).add (hx.div_const 4)
  have h4 := h3.sub (differentiableAt_const (1 / 144 : ℂ))
  exact h4

/-- `‖Log w‖ ≤ 5` when `1/4 ≤ Re w` and `‖w‖ ≤ 7/4`. -/
theorem norm_clog_le (w : ℂ) (hre : 1 / 4 ≤ w.re) (hn : ‖w‖ ≤ 7 / 4) :
    ‖Complex.log w‖ ≤ 5 := by
  have hwn : 1 / 4 ≤ ‖w‖ := by
    have : w.re ≤ ‖w‖ := by
      first
        | exact Complex.re_le_norm w
        | exact Complex.re_le_abs w
        | exact (le_abs_self _).trans (Complex.abs_re_le_norm w)
    linarith
  have hwpos : 0 < ‖w‖ := by linarith
  have hlog4 : Real.log 4 ≤ 1.4 := by
    have h : Real.log 4 = 2 * Real.log 2 := by
      rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]
      push_cast
      ring
    have := Real.log_two_lt_d9
    linarith
  have hup : Real.log ‖w‖ ≤ 1.4 := by
    have : Real.log ‖w‖ ≤ Real.log 4 := Real.log_le_log hwpos (by linarith)
    linarith
  have hlo : -1.4 ≤ Real.log ‖w‖ := by
    have h1 : Real.log (1 / 4) ≤ Real.log ‖w‖ := Real.log_le_log (by norm_num) hwn
    have h2 : Real.log (1 / 4) = -Real.log 4 := by
      rw [one_div, Real.log_inv]
    linarith
  have hre' : |(Complex.log w).re| ≤ 1.4 := by
    have e : (Complex.log w).re = Real.log ‖w‖ := by
      first
        | exact Complex.log_re w
        | (rw [Complex.log_re]; rfl)
    rw [e, abs_le]
    exact ⟨hlo, hup⟩
  have him' : |(Complex.log w).im| ≤ 3.15 := by
    have e : (Complex.log w).im = Complex.arg w := Complex.log_im w
    rw [e]
    exact (Complex.abs_arg_le_pi w).trans Real.pi_lt_d2.le
  have h1 : ‖Complex.log w‖ ≤ |(Complex.log w).re| + |(Complex.log w).im| := by
    first
      | exact Complex.norm_le_abs_re_add_abs_im _
      | exact Complex.abs_le_abs_re_add_abs_im _
  linarith

/-- **Sup bound on the panel ellipses.**  For `‖u‖ ≤ 3/2`, `Re(1+δu) > 0`, `0 ≤ δ ≤ 1/2`,
`N' ≥ 1`, `log N' ≥ 1`: `‖P(N'(1+δu)²)‖ ≤ 130 N'² log N'` (here `‖x‖ ≤ 4 N'`). -/
theorem phiJH_bound (N' δ : ℝ) (u : ℂ) (hN' : 1 ≤ N') (hL : 1 ≤ Real.log N')
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hu : ‖u‖ ≤ 3 / 2)
    (hre : 0 < (1 + (δ : ℂ) * u).re) :
    ‖phiJH N' δ u‖ ≤ 130 * N' ^ 2 * Real.log N' := by
  set w : ℂ := 1 + (δ : ℂ) * u with hw
  have hure : |u.re| ≤ 3 / 2 := (Complex.abs_re_le_norm u).trans hu
  have hwre : 1 / 4 ≤ w.re := by
    have e : w.re = 1 + δ * u.re := by rw [hw]; simp
    rw [e]
    have := abs_le.1 hure
    nlinarith [mul_nonneg hδ0 (show 0 ≤ u.re + 3 / 2 by linarith [this.1])]
  have hwn : ‖w‖ ≤ 7 / 4 := by
    calc ‖w‖ ≤ ‖(1 : ℂ)‖ + ‖(δ : ℂ) * u‖ := norm_add_le _ _
      _ = 1 + δ * ‖u‖ := by
          rw [norm_one, norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hδ0]
      _ ≤ 7 / 4 := by nlinarith [norm_nonneg u]
  have hlog := norm_clog_le w hwre hwn
  set x : ℂ := (N' : ℂ) * w ^ 2 with hx
  have hN0 : 0 < N' := by linarith
  have hxn : ‖x‖ ≤ 4 * N' := by
    rw [hx, norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hN0]
    have : ‖w‖ ^ 2 ≤ 49 / 16 := by nlinarith [norm_nonneg w]
    nlinarith
  have hx0 : 0 ≤ ‖x‖ := norm_nonneg _
  have hγ0 : 0 < Real.eulerMascheroniConstant := by
    first
      | exact lt_trans (by norm_num) Real.one_half_lt_eulerMascheroniConstant
      | exact Real.eulerMascheroniConstant_pos
  have hγ1 : Real.eulerMascheroniConstant < 1 := by
    first
      | exact Real.eulerMascheroniConstant_lt_two_thirds.trans (by norm_num)
      | exact lt_of_lt_of_le Real.eulerMascheroniConstant_lt_two_thirds (by norm_num)
  -- the bracket
  set br : ℂ := (Real.log N' : ℂ) + 2 * Complex.log w
      + 2 * (Real.eulerMascheroniConstant : ℂ) - 3 / 2 with hbr
  have hbrn : ‖br‖ ≤ 15 * Real.log N' := by
    have a1 : ‖br‖ ≤ ‖(Real.log N' : ℂ) + 2 * Complex.log w
        + 2 * (Real.eulerMascheroniConstant : ℂ)‖ + ‖(3 / 2 : ℂ)‖ := norm_sub_le _ _
    have a2 : ‖(Real.log N' : ℂ) + 2 * Complex.log w
        + 2 * (Real.eulerMascheroniConstant : ℂ)‖
        ≤ ‖(Real.log N' : ℂ) + 2 * Complex.log w‖
          + ‖2 * (Real.eulerMascheroniConstant : ℂ)‖ := norm_add_le _ _
    have a3 : ‖(Real.log N' : ℂ) + 2 * Complex.log w‖
        ≤ ‖(Real.log N' : ℂ)‖ + ‖2 * Complex.log w‖ := norm_add_le _ _
    have b1 : ‖(Real.log N' : ℂ)‖ = Real.log N' := by
      rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (by linarith)]
    have b2 : ‖2 * Complex.log w‖ ≤ 10 := by
      have : ‖(2 : ℂ) * Complex.log w‖ = 2 * ‖Complex.log w‖ := by
        rw [norm_mul]
        simp
      rw [this]
      linarith
    have b3 : ‖2 * (Real.eulerMascheroniConstant : ℂ)‖ ≤ 2 := by
      have : ‖(2 : ℂ) * (Real.eulerMascheroniConstant : ℂ)‖
          = 2 * Real.eulerMascheroniConstant := by
        rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hγ0]
        simp
      rw [this]
      linarith
    have b4 : ‖(3 / 2 : ℂ)‖ = 3 / 2 := by
      have : (3 / 2 : ℂ) = ((3 / 2 : ℝ) : ℂ) := by push_cast; ring
      rw [this, Complex.norm_real, Real.norm_eq_abs, abs_of_pos (by norm_num)]
    linarith
  have hbr0 : 0 ≤ ‖br‖ := norm_nonneg _
  have hx2 : ‖x ^ 2 / 2‖ ≤ 8 * N' ^ 2 := by
    rw [norm_div, norm_pow]
    have h2 : ‖(2 : ℂ)‖ = 2 := by simp
    rw [h2]
    nlinarith [mul_le_mul hxn hxn hx0 (by linarith : (0:ℝ) ≤ 4 * N')]
  have hx4 : ‖x / 4‖ ≤ N' := by
    rw [norm_div]
    have h4 : ‖(4 : ℂ)‖ = 4 := by simp
    rw [h4]
    linarith
  have h144 : ‖(1 / 144 : ℂ)‖ ≤ 1 := by
    have : ‖(1 / 144 : ℂ)‖ = 1 / 144 := by
      have e : (1 / 144 : ℂ) = ((1 / 144 : ℝ) : ℂ) := by push_cast; ring
      rw [e, Complex.norm_real, Real.norm_eq_abs, abs_of_pos (by norm_num)]
    rw [this]
    norm_num
  have hphi : phiJH N' δ u = x ^ 2 / 2 * br + x / 4 - 1 / 144 := by
    simp only [phiJH, hx, hbr, hw]
  rw [hphi]
  have c1 : ‖x ^ 2 / 2 * br + x / 4 - 1 / 144‖
      ≤ ‖x ^ 2 / 2‖ * ‖br‖ + ‖x / 4‖ + ‖(1 / 144 : ℂ)‖ := by
    have := norm_sub_le (x ^ 2 / 2 * br + x / 4) (1 / 144 : ℂ)
    have := norm_add_le (x ^ 2 / 2 * br) (x / 4)
    have := norm_mul_le (x ^ 2 / 2) br
    linarith
  have c2 : ‖x ^ 2 / 2‖ * ‖br‖ ≤ 8 * N' ^ 2 * (15 * Real.log N') :=
    mul_le_mul hx2 hbrn hbr0 (by positivity)
  have hN2 : N' ≤ N' ^ 2 := by nlinarith
  have hN3 : 1 ≤ N' ^ 2 := by nlinarith
  have hLN : N' ^ 2 ≤ N' ^ 2 * Real.log N' := by nlinarith
  nlinarith

/-- On real `u` the amplitude is `voronoiP (N'(1+δu)²)`. -/
theorem phiJH_real (N' δ u : ℝ) (hN' : 0 < N') (hu : 0 < 1 + δ * u) :
    phiJH N' δ (u : ℂ) = ((voronoiP (N' * (1 + δ * u) ^ 2) : ℝ) : ℂ) := by
  have hw : (1 + (δ : ℂ) * (u : ℂ)) = ((1 + δ * u : ℝ) : ℂ) := by push_cast; ring
  have hlogw : Complex.log (1 + (δ : ℂ) * (u : ℂ)) = ((Real.log (1 + δ * u) : ℝ) : ℂ) := by
    rw [hw]
    exact (Complex.ofReal_log hu.le).symm
  have hlogx : Real.log (N' * (1 + δ * u) ^ 2)
      = Real.log N' + 2 * Real.log (1 + δ * u) := by
    rw [Real.log_mul hN'.ne' (by positivity), Real.log_pow]
    push_cast
    ring
  unfold phiJH voronoiP
  rw [hlogw, hlogx]
  push_cast
  ring

/-! ## The `J_H` estimate -/

/-- **`J_H` quadrature (interior + caps).**  With amplitude `P(N'(1+δu)²)`, the composite
`p`-point rule on `[-1+ε, 1-ε]` approximates `∫_{-1}^{1} η(u) P(N'(1+δu)²) du` to within
`N^{-(A+1)}`, provided `8 |1/I₀| · 130 N'² log N' ≤ N^m` (`m ≤ 4`) and
`2 · 130 N'² log N' / I₀ ≤ N`. -/
theorem JH_quad {D : ℕ} (R : PosRule D) (N' δ m : ℝ) (N A : ℝ)
    (hN' : 1 ≤ N') (hL' : 1 ≤ Real.log N')
    (hN : 2 ≤ N) (hA : 0 ≤ A) (hL1 : 1 ≤ Real.log N)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2)
    (hD : 4 * ((A + 6) + 6) * Real.log N - 1 ≤ D)
    (hm : m ≤ 4) (hK : 8 * (|1 / bumpMass| * (130 * N' ^ 2 * Real.log N')) ≤ N ^ m)
    (hKcap : 2 * (130 * N' ^ 2 * Real.log N') / bumpMass ≤ N)
    (J : ℕ) (a : ℕ → ℝ) (ha : StrictMono a)
    (ha0 : a 0 = -1 + 1 / (2 * (A + 6) * Real.log N))
    (haJ : a J = 1 - 1 / (2 * (A + 6) * Real.log N))
    (hh : ∀ j, j < J → a (j + 1) - a j ≤ 1 / (2 * (A + 6) * Real.log N) / 2) :
    ‖(∫ u in (-1 : ℝ)..1, (eta u : ℂ) * phiJH N' δ (u : ℂ))
        - ∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * gInt (1 / bumpMass) (phiJH N' δ)
            (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ)‖
      ≤ N ^ (-(A + 1)) :=
  hInt_full R δ (130 * N' ^ 2 * Real.log N') m (phiJH N' δ) N A hN hA hL1
    (fun u hu => phiJH_diff N' δ u hu)
    (fun u hu1 hu2 => phiJH_bound N' δ u hN' hL' hδ0 hδ1 hu1 hu2)
    hδ0 hδ1 hD hm hK hKcap J a ha ha0 haJ hh

end DirichletDivisor
