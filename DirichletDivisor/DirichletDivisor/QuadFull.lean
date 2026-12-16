module
public import DirichletDivisor.Quad8

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor

/-! # The Fourier-transform quadrature estimate, caps included (§4, "Fourier-transform quadrature")

`FsC δ s ξ = ∫_{-1}^{1} η(u) (1+δu)^s e^{2πiξu} du`.  The composite rule `Q` lives on the interior
`[-1+ε, 1-ε]` (`ε = 1/(2 T log N)`, `T = A + 6`); the two deleted caps are bounded by
`cap_integral_le`.  Result (`quad_full`): `‖Fs - Q‖ ≤ N^{-(A+1)}`.
-/

/-- The honest integrand: `η(u) (1+δu)^s e^{2πiξu}` (zero outside `(-1,1)`). -/
noncomputable def Fint (δ s : ℝ) (ξ : ℂ) (u : ℝ) : ℂ :=
  (eta u : ℂ) * (1 + (δ : ℂ) * (u : ℂ)) ^ (s : ℂ)
    * Complex.exp (2 * Real.pi * Complex.I * ξ * (u : ℂ))

/-- The weighted Fourier transform `F_{s,δ}(ξ)`. -/
noncomputable def FsC (δ s : ℝ) (ξ : ℂ) : ℂ := ∫ u in (-1 : ℝ)..1, Fint δ s ξ u

/-- On `(-1,1)` the honest integrand is the analytic integrand `fsInt` with `C = 1/I₀`. -/
theorem Fint_eq_fsInt (δ s : ℝ) (ξ : ℂ) (u : ℝ) (hu : u ^ 2 < 1) :
    Fint δ s ξ u = fsInt (1 / bumpMass) δ s ξ (u : ℂ) := by
  have hη : (eta u : ℂ) = ((1 / bumpMass : ℝ) : ℂ) * Complex.exp (-(1 / (1 - (u : ℂ) ^ 2))) := by
    rw [eta, bump_eq_exp u hu]
    push_cast
    ring
  unfold Fint fsInt
  first
    | (rw [hη]; done)
    | (rw [hη]; ring)

theorem Fint_continuousOn (δ s : ℝ) (ξ : ℂ) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) :
    ContinuousOn (Fint δ s ξ) (Set.Icc (-1 : ℝ) 1) := by
  intro t ht
  have hb : 0 < 1 + δ * t := by
    nlinarith [mul_nonneg hδ0 (show 0 ≤ t + 1 by linarith [ht.1])]
  have e2 : (1 + (δ : ℂ) * (t : ℂ)).re = 1 + δ * t := by simp
  have hslit : (1 + (δ : ℂ) * (t : ℂ)) ∈ Complex.slitPlane :=
    Complex.mem_slitPlane_iff.2 (Or.inl (by rw [e2]; exact hb))
  have hb' : DifferentiableAt ℂ (fun w : ℂ => 1 + (δ : ℂ) * w) (t : ℂ) := by fun_prop
  have hdiff : DifferentiableAt ℂ (fun w : ℂ => (1 + (δ : ℂ) * w) ^ (s : ℂ)) (t : ℂ) := by
    first
      | exact hb'.cpow (differentiableAt_const (s : ℂ)) hslit
      | exact hb'.cpow_const hslit
  have c1 : ContinuousAt (fun u : ℝ => (eta u : ℂ)) t :=
    (Complex.continuous_ofReal.comp eta_continuous).continuousAt
  have c2 : ContinuousAt (fun u : ℝ => (1 + (δ : ℂ) * (u : ℂ)) ^ (s : ℂ)) t :=
    hdiff.continuousAt.comp Complex.continuous_ofReal.continuousAt
  have c3 : ContinuousAt
      (fun u : ℝ => Complex.exp (2 * Real.pi * Complex.I * ξ * (u : ℂ))) t := by
    fun_prop
  exact ((c1.mul c2).mul c3).continuousWithinAt

/-- Domination by the bump on the support: `‖Fint u‖ ≤ (3/2)^s e^{2π} · η(u)` for `u ∈ [-1,1]`. -/
theorem Fint_norm_le (δ s : ℝ) (ξ : ℂ) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s)
    (him : |ξ.im| ≤ 1) (u : ℝ) (hu : u ∈ Set.Icc (-1 : ℝ) 1) :
    ‖Fint δ s ξ u‖ ≤ ((3 / 2 : ℝ) ^ s * Real.exp (2 * Real.pi)) * eta u := by
  have hb : ‖(1 + (δ : ℂ) * (u : ℂ))‖ ≤ 3 / 2 := by
    have e : (1 + (δ : ℂ) * (u : ℂ)) = ((1 + δ * u : ℝ) : ℂ) := by push_cast; ring
    rw [e, Complex.norm_real, Real.norm_eq_abs, abs_le]
    constructor
    · nlinarith [mul_nonneg hδ0 (show 0 ≤ u + 1 by linarith [hu.1])]
    · nlinarith [mul_nonneg hδ0 (show 0 ≤ 1 - u by linarith [hu.2])]
  have e2 := norm_cpow_real_le (1 + (δ : ℂ) * (u : ℂ)) s (3 / 2) hs hb
  have e3 : ‖Complex.exp (2 * Real.pi * Complex.I * ξ * (u : ℂ))‖ ≤ Real.exp (2 * Real.pi) := by
    have h := norm_phase_le ξ (u : ℂ) 0 1 (by simp)
      (by rw [Complex.ofReal_re]; exact abs_le.2 ⟨hu.1, hu.2⟩)
    refine h.trans (Real.exp_le_exp.2 ?_)
    nlinarith [mul_le_mul_of_nonneg_left him Real.pi_pos.le]
  calc ‖Fint δ s ξ u‖
      = eta u * ‖(1 + (δ : ℂ) * (u : ℂ)) ^ (s : ℂ)‖
        * ‖Complex.exp (2 * Real.pi * Complex.I * ξ * (u : ℂ))‖ := by
        unfold Fint
        rw [norm_mul, norm_mul, Complex.norm_real, Real.norm_eq_abs,
          abs_of_nonneg (eta_nonneg u)]
    _ ≤ eta u * (3 / 2 : ℝ) ^ s * Real.exp (2 * Real.pi) :=
        mul_le_mul (mul_le_mul_of_nonneg_left e2 (eta_nonneg u)) e3 (norm_nonneg _)
          (mul_nonneg (eta_nonneg u) (by positivity))
    _ = ((3 / 2 : ℝ) ^ s * Real.exp (2 * Real.pi)) * eta u := by ring

/-! ## Pure real arithmetic -/

theorem cap_arith (Aph ε m N A : ℝ) (hN : 2 ≤ N) (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1)
    (hAm : 2 * Aph / m ≤ N) :
    2 * (Aph * ε * (N ^ (-(A + 6)) / m)) ≤ N ^ (-(A + 2)) := by
  have hNpos : 0 < N := by linarith
  have hP : 0 ≤ N ^ (-(A + 6)) := Real.rpow_nonneg hNpos.le _
  have h1 : 2 * (Aph * ε * (N ^ (-(A + 6)) / m)) ≤ N * 1 * N ^ (-(A + 6)) := by
    calc 2 * (Aph * ε * (N ^ (-(A + 6)) / m))
        = (2 * Aph / m * ε) * N ^ (-(A + 6)) := by ring
      _ ≤ (N * 1) * N ^ (-(A + 6)) :=
          mul_le_mul_of_nonneg_right (mul_le_mul hAm hε1 hε0 (by linarith)) hP
  have h2 : N * N ^ (-(A + 6)) = N ^ (-(A + 6) + 1) := by
    rw [Real.rpow_add hNpos, Real.rpow_one, mul_comm]
  have h3 : N ^ (-(A + 6) + 1) ≤ N ^ (-(A + 2)) :=
    Real.rpow_le_rpow_of_exponent_le (by linarith) (by linarith)
  have h4 : N * 1 * N ^ (-(A + 6)) = N * N ^ (-(A + 6)) := by ring
  linarith

theorem two_rpow_le (N A : ℝ) (hN : 2 ≤ N) :
    2 * N ^ (-(A + 2)) ≤ N ^ (-(A + 1)) := by
  have hNpos : 0 < N := by linarith
  have hP : 0 ≤ N ^ (-(A + 2)) := Real.rpow_nonneg hNpos.le _
  have e : N ^ (-(A + 1)) = N ^ (-(A + 2)) * N := by
    rw [show -(A + 1) = -(A + 2) + 1 by ring, Real.rpow_add hNpos, Real.rpow_one]
  rw [e]
  nlinarith [mul_nonneg hP (sub_nonneg.2 hN)]

/-! ## Main theorem -/

/-- **Uniform Fourier-transform quadrature (eq. (8) with the endpoint caps).**
`Q` is the composite positive rule on `[-1+ε, 1-ε]` (`ε = 1/(2(A+6) log N)`, panels of length
at most `ε/2`), applied to the analytic integrand `fsInt` (which agrees with `η (1+δu)^s e(ξu)`
on `(-1,1)`).  Then `|F_{s,δ}(ξ) - Q| ≤ N^{-(A+1)}`. -/
theorem quad_full {D : ℕ} (R : PosRule D) (δ s : ℝ) (ξ : ℂ) (N A : ℝ)
    (hN : 2 ≤ N) (hA : 0 ≤ A) (hL1 : 1 ≤ Real.log N)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1 / 2) (hs : 0 ≤ s)
    (hre : |ξ.re| ≤ ((A + 6) * Real.log N) ^ 2 / 2) (him : |ξ.im| ≤ 1)
    (hD : 4 * ((A + 6) + 6) * Real.log N - 1 ≤ D)
    (hK : 8 * |1 / bumpMass| * (7 / 4 : ℝ) ^ s * Real.exp (2 * Real.pi) ≤ N)
    (hKcap : 2 * ((3 / 2 : ℝ) ^ s * Real.exp (2 * Real.pi)) / bumpMass ≤ N)
    (J : ℕ) (a : ℕ → ℝ) (ha : StrictMono a)
    (ha0 : a 0 = -1 + 1 / (2 * (A + 6) * Real.log N))
    (haJ : a J = 1 - 1 / (2 * (A + 6) * Real.log N))
    (hh : ∀ j, j < J → a (j + 1) - a j ≤ 1 / (2 * (A + 6) * Real.log N) / 2) :
    ‖FsC δ s ξ - ∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * fsInt (1 / bumpMass) δ s ξ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ)‖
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
  -- interior error
  have hq := quad_eq8 R (1 / bumpMass) δ s ξ N A hN1 hA hL1 hδ0 hδ1 hs hre him hD hK J a ha
    ha0.symm.le haJ.le hh
  -- integrability
  have hc := Fint_continuousOn δ s ξ hδ0 hδ1
  have hI : ∀ x y : ℝ, -1 ≤ x → x ≤ y → y ≤ 1 →
      IntervalIntegrable (Fint δ s ξ) MeasureTheory.volume x y :=
    fun x y hx hxy hy => (hc.mono (Set.Icc_subset_Icc hx hy)).intervalIntegrable_of_Icc hxy
  have hsplit : FsC δ s ξ
      = (∫ u in (-1 : ℝ)..(-1 + 1 / (2 * (A + 6) * Real.log N)), Fint δ s ξ u)
        + (∫ u in (-1 + 1 / (2 * (A + 6) * Real.log N))..(1 - 1 / (2 * (A + 6) * Real.log N)),
            Fint δ s ξ u)
        + ∫ u in (1 - 1 / (2 * (A + 6) * Real.log N))..1, Fint δ s ξ u := by
    have e1 := intervalIntegral.integral_add_adjacent_intervals
      (hI (-1) (-1 + 1 / (2 * (A + 6) * Real.log N)) le_rfl (by linarith) (by linarith))
      (hI (-1 + 1 / (2 * (A + 6) * Real.log N)) (1 - 1 / (2 * (A + 6) * Real.log N))
        (by linarith) (by linarith) (by linarith))
    have e2 := intervalIntegral.integral_add_adjacent_intervals
      (hI (-1) (1 - 1 / (2 * (A + 6) * Real.log N)) le_rfl (by linarith) (by linarith))
      (hI (1 - 1 / (2 * (A + 6) * Real.log N)) 1 (by linarith) (by linarith) le_rfl)
    unfold FsC
    rw [← e2, ← e1]
  have hmid : (∫ u in (-1 + 1 / (2 * (A + 6) * Real.log N))..(1 - 1 / (2 * (A + 6) * Real.log N)),
        Fint δ s ξ u)
      = ∫ t in (a 0)..(a J), fsInt (1 / bumpMass) δ s ξ (t : ℂ) := by
    rw [ha0, haJ]
    apply intervalIntegral.integral_congr
    intro u hu
    rw [Set.uIcc_of_le (by linarith)] at hu
    have hm := mul_nonneg (sub_nonneg.2 hu.2)
      (show 0 ≤ u + (1 - 1 / (2 * (A + 6) * Real.log N)) by linarith [hu.1])
    have hu2 : u ^ 2 < 1 := by
      nlinarith [hm, mul_nonneg hε0.le (sub_nonneg.2 hε1)]
    exact Fint_eq_fsInt δ s ξ u hu2
  -- the two caps
  have hAph : 0 ≤ (3 / 2 : ℝ) ^ s * Real.exp (2 * Real.pi) := by positivity
  have cap1 := cap_integral_le (Fint δ s ξ) (-1) (-1 + 1 / (2 * (A + 6) * Real.log N))
    (1 / (2 * (A + 6) * Real.log N)) ((3 / 2 : ℝ) ^ s * Real.exp (2 * Real.pi)) hε0 hε1 hAph
    (by linarith) (by linarith)
    (fun u hu => by linarith [neg_le_abs u, hu.2])
    (fun u hu => Fint_norm_le δ s ξ hδ0 hδ1 hs him u ⟨hu.1, by linarith [hu.2]⟩)
  have cap3 := cap_integral_le (Fint δ s ξ) (1 - 1 / (2 * (A + 6) * Real.log N)) 1
    (1 / (2 * (A + 6) * Real.log N)) ((3 / 2 : ℝ) ^ s * Real.exp (2 * Real.pi)) hε0 hε1 hAph
    (by linarith) (by linarith)
    (fun u hu => by linarith [le_abs_self u, hu.1])
    (fun u hu => Fint_norm_le δ s ξ hδ0 hδ1 hs him u ⟨by linarith [hu.1], hu.2⟩)
  rw [exp_endpoint_eq N (A + 6) hN1 hT] at cap1 cap3
  have hca := cap_arith ((3 / 2 : ℝ) ^ s * Real.exp (2 * Real.pi)) (1 / (2 * (A + 6) * Real.log N))
    bumpMass N A hN hε0.le hε1 hKcap
  -- assemble
  have hdecomp : FsC δ s ξ - (∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * fsInt (1 / bumpMass) δ s ξ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ))
      = (∫ u in (-1 : ℝ)..(-1 + 1 / (2 * (A + 6) * Real.log N)), Fint δ s ξ u)
        + (∫ u in (1 - 1 / (2 * (A + 6) * Real.log N))..1, Fint δ s ξ u)
        - ((∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * fsInt (1 / bumpMass) δ s ξ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ))
          - ∫ t in (a 0)..(a J), fsInt (1 / bumpMass) δ s ξ (t : ℂ)) := by
    rw [hsplit, hmid]
    ring
  rw [hdecomp]
  have hfin : ‖(∫ u in (-1 : ℝ)..(-1 + 1 / (2 * (A + 6) * Real.log N)), Fint δ s ξ u)
        + (∫ u in (1 - 1 / (2 * (A + 6) * Real.log N))..1, Fint δ s ξ u)
        - ((∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * fsInt (1 / bumpMass) δ s ξ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ))
          - ∫ t in (a 0)..(a J), fsInt (1 / bumpMass) δ s ξ (t : ℂ))‖
      ≤ ‖∫ u in (-1 : ℝ)..(-1 + 1 / (2 * (A + 6) * Real.log N)), Fint δ s ξ u‖
        + ‖∫ u in (1 - 1 / (2 * (A + 6) * Real.log N))..1, Fint δ s ξ u‖
        + ‖(∑ j ∈ Finset.range J, ∑ i, (((a (j + 1) - a j) * R.w i : ℝ) : ℂ)
          * fsInt (1 / bumpMass) δ s ξ (((a j + (a (j + 1) - a j) * R.x i : ℝ)) : ℂ))
          - ∫ t in (a 0)..(a J), fsInt (1 / bumpMass) δ s ξ (t : ℂ)‖ :=
    (norm_sub_le _ _).trans (add_le_add (norm_add_le _ _) le_rfl)
  have hfin2 := two_rpow_le N A hN
  linarith [hfin, cap1, cap3, hq, hca, hfin2]

end DirichletDivisor
