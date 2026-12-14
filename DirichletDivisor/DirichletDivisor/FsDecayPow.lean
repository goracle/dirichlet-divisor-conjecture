import DirichletDivisor.FsDecayNeg

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor

/-! # Fourier decay of `Fs` for exponents `s ∈ [-2, S]`

Same chain as `FsDecayNeg`, with the sup bound on `‖1+δz‖^s` replaced by `4 (3/2)^S`
(valid for `-2 ≤ s ≤ S`, `δ ≤ 1/2`, `S ≥ 0`).  The Gevrey constant becomes
`gevCS S = bumpMass⁻¹ · 4 · (3/2)^S ≤ 16 (3/2)^S` and the final constant `16 (3/2)^S · 2^16`.
This is what the band kernel needs for the extra monomials `u^m` from the smoothing expansion. -/

/-- The Gevrey constant valid for all `s ∈ [-2, S]`. -/
noncomputable def gevCS (S : ℝ) : ℝ := bumpMass⁻¹ * (4 * (3 / 2 : ℝ) ^ S)

theorem gevCS_nonneg (S : ℝ) (hS0 : 0 ≤ S) : 0 ≤ gevCS S := by
  unfold gevCS
  have := bumpMass_pos
  positivity

theorem gevCS_le (S : ℝ) (hS0 : 0 ≤ S) : gevCS S ≤ 16 * (3 / 2 : ℝ) ^ S := by
  unfold gevCS
  have h1 : bumpMass⁻¹ ≤ 4 := by
    rw [← one_div, div_le_iff₀ bumpMass_pos]
    linarith [bumpMass_ge]
  have hq : 0 ≤ (3 / 2 : ℝ) ^ S := by positivity
  nlinarith [mul_nonneg hq (sub_nonneg.2 h1)]

theorem one_le_three_halves_rpow (S : ℝ) (hS0 : 0 ≤ S) : 1 ≤ (3 / 2 : ℝ) ^ S :=
  Real.one_le_rpow (by norm_num) hS0

/-- Sup bound for the power factor on the unit disc. -/
theorem rpow_one_add_boundP (S s δ : ℝ) (hS0 : 0 ≤ S) (hs0 : -2 ≤ s) (hs : s ≤ S)
    (hδ0 : 0 ≤ δ) (hδ : δ ≤ 1 / 2) (z : ℂ) (hz : ‖z‖ < 1) :
    ‖(1 : ℂ) + (δ : ℂ) * z‖ ^ s ≤ 4 * (3 / 2 : ℝ) ^ S := by
  have hdz : ‖(δ : ℂ) * z‖ = δ * ‖z‖ := by
    rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hδ0]
  have hhi : ‖(1 : ℂ) + (δ : ℂ) * z‖ ≤ 3 / 2 := by
    calc ‖(1 : ℂ) + (δ : ℂ) * z‖ ≤ ‖(1 : ℂ)‖ + ‖(δ : ℂ) * z‖ := norm_add_le _ _
      _ = 1 + δ * ‖z‖ := by rw [norm_one, hdz]
      _ ≤ 3 / 2 := by nlinarith [norm_nonneg z]
  have hlo : 1 / 2 ≤ ‖(1 : ℂ) + (δ : ℂ) * z‖ := by
    have h := norm_sub_norm_le (1 : ℂ) (-((δ : ℂ) * z))
    rw [sub_neg_eq_add, norm_neg, norm_one, hdz] at h
    nlinarith [norm_nonneg z]
  have h1S := one_le_three_halves_rpow S hS0
  rcases le_or_gt 0 s with hs1 | hs1
  · calc ‖(1 : ℂ) + (δ : ℂ) * z‖ ^ s ≤ (3 / 2 : ℝ) ^ s :=
          Real.rpow_le_rpow (norm_nonneg _) hhi hs1
      _ ≤ (3 / 2 : ℝ) ^ S := Real.rpow_le_rpow_of_exponent_le (by norm_num) hs
      _ ≤ 4 * (3 / 2 : ℝ) ^ S := by linarith
  · have h1 : ‖(1 : ℂ) + (δ : ℂ) * z‖ ^ s ≤ (1 / 2 : ℝ) ^ s :=
      Real.rpow_le_rpow_of_nonpos (by norm_num) hlo hs1.le
    have h2 : (1 / 2 : ℝ) ^ s ≤ (1 / 2 : ℝ) ^ (-2 : ℝ) :=
      Real.rpow_le_rpow_of_exponent_ge (by norm_num) (by norm_num) hs0
    have h3 : (1 / 2 : ℝ) ^ (-2 : ℝ) = 4 := by
      rw [Real.rpow_neg (by norm_num), show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num,
        Real.rpow_natCast]
      norm_num
    linarith

theorem Gc_sphere_boundP (S s δ : ℝ) (hS0 : 0 ≤ S) (hs0 : -2 ≤ s) (hs : s ≤ S) (hδ0 : 0 ≤ δ)
    (hδ : δ ≤ 1 / 2) (t d : ℝ) (hd : d = 1 - |t|) (ht : |t| < 1) (z : ℂ)
    (hz : ‖z - (t : ℂ)‖ = 9 / 10 * d) :
    ‖Gc s δ z‖ ≤ gevCS S * Real.exp (-(5 / 19 / d)) := by
  have hz1 : ‖z‖ < 1 := norm_lt_one_of_near t d hd ht z hz.le
  have hre : 5 / 19 / d ≤ (1 / (1 - z ^ 2)).re := by
    subst hd
    exact re_inv_one_sub_sq_ge t ht z hz
  have hpw := rpow_one_add_boundP S s δ hS0 hs0 hs hδ0 hδ z hz1
  have hexp : Real.exp (-(1 / (1 - z ^ 2))).re ≤ Real.exp (-(5 / 19 / d)) := by
    apply Real.exp_le_exp.2
    rw [Complex.neg_re]
    linarith
  unfold Gc gc gevCS
  rw [norm_mul, Complex.norm_real, norm_mul, Real.norm_eq_abs,
    abs_of_pos (inv_pos.mpr bumpMass_pos), Complex.norm_exp, Complex.norm_cpow_real]
  have hm := mul_le_mul hexp hpw (Real.rpow_nonneg (norm_nonneg _) _) (Real.exp_pos _).le
  have := mul_le_mul_of_nonneg_left hm (inv_pos.mpr bumpMass_pos).le
  nlinarith [this]

theorem iteratedDeriv_fc_cauchyP (S s δ : ℝ) (hS0 : 0 ≤ S) (hs0 : -2 ≤ s) (hs : s ≤ S)
    (hδ0 : 0 ≤ δ) (hδ : δ ≤ 1 / 2) (k : ℕ) (t : ℝ) (ht : |t| < 1) :
    ‖iteratedDeriv k (fc s δ) t‖ ≤ (k.factorial : ℝ) * gevCS S *
      (Real.exp (-((9 / 38 : ℝ) / (9 / 10 * (1 - |t|)))) / (9 / 10 * (1 - |t|)) ^ k) := by
  obtain ⟨d, hd⟩ : ∃ d : ℝ, d = 1 - |t| := ⟨_, rfl⟩
  have hdpos : 0 < d := by rw [hd]; linarith
  have hR : 0 < 9 / 10 * d := by linarith
  have hsub : Metric.closedBall (t : ℂ) (9 / 10 * d) ⊆ Metric.ball (0 : ℂ) 1 := by
    intro w hw
    rw [Metric.mem_closedBall, dist_eq_norm] at hw
    rw [mem_ball_zero_iff]
    exact norm_lt_one_of_near t d hd ht w hw
  have hdc : DiffContOnCl ℂ (Gc s δ) (Metric.ball (t : ℂ) (9 / 10 * d)) := by
    apply DifferentiableOn.diffContOnCl
    rw [closure_ball _ hR.ne']
    exact (Gc_diffOn s δ hδ0 hδ).mono hsub
  have hC : ∀ z ∈ Metric.sphere (t : ℂ) (9 / 10 * d),
      ‖Gc s δ z‖ ≤ gevCS S * Real.exp (-(5 / 19 / d)) := fun z hz =>
    Gc_sphere_boundP S s δ hS0 hs0 hs hδ0 hδ t d hd ht z (mem_sphere_iff_norm.mp hz)
  have hcau := Complex.norm_iteratedDeriv_le_of_forall_mem_sphere_norm_le k hR hdc hC
  rw [fc_iteratedDeriv s δ hδ0 hδ k t ht]
  have e7 : (9 / 38 : ℝ) / (9 / 10 * d) = 5 / 19 / d := by
    have : d ≠ 0 := hdpos.ne'
    field_simp <;> ring
  refine hcau.trans (le_of_eq ?_)
  rw [← hd, e7]
  ring

theorem iteratedDeriv_fc_boundP (S s δ : ℝ) (hS0 : 0 ≤ S) (hs0 : -2 ≤ s) (hs : s ≤ S) (hδ0 : 0 ≤ δ)
    (hδ : δ ≤ 1 / 2) (r : ℕ) (hr : 1 ≤ r) (t : ℝ) (ht : |t| < 1) :
    ‖iteratedDeriv r (fc s δ) t‖ ≤ gevCS S * (38 / 9 : ℝ) ^ r * (r.factorial : ℝ) ^ 2 := by
  have hdpos : 0 < 1 - |t| := by linarith
  have hR : 0 < 9 / 10 * (1 - |t|) := by linarith
  have hcau := iteratedDeriv_fc_cauchyP S s δ hS0 hs0 hs hδ0 hδ r t ht
  have he : Real.exp 1 ≠ 0 := (Real.exp_pos 1).ne'
  have e8 : ((r : ℝ) / (Real.exp 1 * (9 / 38))) ^ r
      = (38 / 9 : ℝ) ^ r * ((r : ℝ) / Real.exp 1) ^ r := by
    rw [← mul_pow]
    congr 1
    field_simp <;> ring
  have hnn : 0 ≤ (r.factorial : ℝ) * gevCS S := mul_nonneg (Nat.cast_nonneg _) (gevCS_nonneg S hS0)
  calc ‖iteratedDeriv r (fc s δ) t‖
      ≤ (r.factorial : ℝ) * gevCS S
          * (Real.exp (-((9 / 38 : ℝ) / (9 / 10 * (1 - |t|)))) / (9 / 10 * (1 - |t|)) ^ r) :=
        hcau
    _ ≤ (r.factorial : ℝ) * gevCS S * (((r : ℝ) / (Real.exp 1 * (9 / 38))) ^ r) :=
        mul_le_mul_of_nonneg_left
          (exp_neg_div_pow_le (9 / 38) (9 / 10 * (1 - |t|)) (by norm_num) hR r hr) hnn
    _ = (r.factorial : ℝ) * gevCS S * ((38 / 9 : ℝ) ^ r * ((r : ℝ) / Real.exp 1) ^ r) := by
        rw [e8]
    _ ≤ (r.factorial : ℝ) * gevCS S * ((38 / 9 : ℝ) ^ r * (r.factorial : ℝ)) :=
        mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_left (div_exp_pow_le_factorial r) (pow_nonneg (by norm_num) r))
          hnn
    _ = gevCS S * (38 / 9 : ℝ) ^ r * (r.factorial : ℝ) ^ 2 := by ring

/-- Constant in the linear decay of `hk` near the endpoints (with `gevCS S`). -/
noncomputable def hkMP (S : ℝ) (k : ℕ) : ℝ :=
  (k.factorial : ℝ) * gevCS S * (((k + 1).factorial : ℝ) / (9 / 38 : ℝ) ^ (k + 1)) * (9 / 10)

theorem hk_boundP (S s δ : ℝ) (hS0 : 0 ≤ S) (hs0 : -2 ≤ s) (hs : s ≤ S) (hδ0 : 0 ≤ δ) (hδ : δ ≤ 1 / 2)
    (k : ℕ) (t : ℝ) (ht : |t| ≤ 1) : ‖hk s δ k t‖ ≤ hkMP S k * (1 - |t|) := by
  by_cases hlt : |t| < 1
  · rw [hk_of_lt s δ k t hlt]
    have hdpos : 0 < 1 - |t| := by linarith
    have hR : 0 < 9 / 10 * (1 - |t|) := by linarith
    have hc := iteratedDeriv_fc_cauchyP S s δ hS0 hs0 hs hδ0 hδ k t hlt
    have hlin := exp_neg_div_pow_le_linear (9 / 38) (9 / 10 * (1 - |t|)) (by norm_num) hR k
    have hnn : 0 ≤ (k.factorial : ℝ) * gevCS S := mul_nonneg (Nat.cast_nonneg _) (gevCS_nonneg S hS0)
    calc ‖iteratedDeriv k (fc s δ) t‖
        ≤ (k.factorial : ℝ) * gevCS S
          * (Real.exp (-((9 / 38 : ℝ) / (9 / 10 * (1 - |t|)))) / (9 / 10 * (1 - |t|)) ^ k) := hc
      _ ≤ (k.factorial : ℝ) * gevCS S
          * ((((k + 1).factorial : ℝ) / (9 / 38 : ℝ) ^ (k + 1)) * (9 / 10 * (1 - |t|))) :=
          mul_le_mul_of_nonneg_left hlin hnn
      _ = hkMP S k * (1 - |t|) := by unfold hkMP; ring
  · have h1 : |t| = 1 := le_antisymm ht (not_lt.1 hlt)
    rw [hk_of_not_lt s δ k t hlt, norm_zero, h1]
    simp

/-- Uniform bound on `hk r`, valid for every order `r` (including `0`). -/
theorem hk_const_boundP (S s δ : ℝ) (hS0 : 0 ≤ S) (hs0 : -2 ≤ s) (hs : s ≤ S) (hδ0 : 0 ≤ δ)
    (hδ : δ ≤ 1 / 2) (r : ℕ) (t : ℝ) :
    ‖hk s δ r t‖ ≤ gevCS S * (38 / 9 : ℝ) ^ r * (r.factorial : ℝ) ^ 2 := by
  by_cases hlt : |t| < 1
  · rw [hk_of_lt s δ r t hlt]
    rcases Nat.eq_zero_or_pos r with h0 | hpos
    · subst h0
      have hc := iteratedDeriv_fc_cauchyP S s δ hS0 hs0 hs hδ0 hδ 0 t hlt
      have hex : Real.exp (-((9 / 38 : ℝ) / (9 / 10 * (1 - |t|)))) ≤ 1 := by
        rw [Real.exp_le_one_iff]
        have : 0 < 1 - |t| := by linarith
        have : 0 < (9 / 38 : ℝ) / (9 / 10 * (1 - |t|)) := by positivity
        linarith
      have h2 : ‖iteratedDeriv 0 (fc s δ) t‖ ≤ gevCS S := by
        calc ‖iteratedDeriv 0 (fc s δ) t‖
            ≤ ((Nat.factorial 0 : ℕ) : ℝ) * gevCS S
              * (Real.exp (-((9 / 38 : ℝ) / (9 / 10 * (1 - |t|)))) /
                (9 / 10 * (1 - |t|)) ^ 0) := hc
          _ = gevCS S * Real.exp (-((9 / 38 : ℝ) / (9 / 10 * (1 - |t|)))) := by
              simp
          _ ≤ gevCS S * 1 := mul_le_mul_of_nonneg_left hex (gevCS_nonneg S hS0)
          _ = gevCS S := mul_one _
      simpa using h2
    · exact iteratedDeriv_fc_boundP S s δ hS0 hs0 hs hδ0 hδ r hpos t hlt
  · rw [hk_of_not_lt s δ r t hlt, norm_zero]
    exact mul_nonneg (mul_nonneg (gevCS_nonneg S hS0) (pow_nonneg (by norm_num) _)) (sq_nonneg _)

theorem hk_continuousOnP (S s δ : ℝ) (hS0 : 0 ≤ S) (hs0 : -2 ≤ s) (hs : s ≤ S) (hδ0 : 0 ≤ δ)
    (hδ : δ ≤ 1 / 2) (k : ℕ) : ContinuousOn (hk s δ k) (Set.Icc (-1 : ℝ) 1) := by
  intro t ht
  by_cases hlt : |t| < 1
  · have h1 : ContinuousAt (iteratedDeriv k (fc s δ)) t :=
      (fc_hasDerivAt s δ hδ0 hδ k t hlt).continuousAt
    exact (h1.congr (hk_eventuallyEq s δ k t hlt).symm).continuousWithinAt
  · have habs : |t| = 1 := le_antisymm (abs_le.2 ⟨ht.1, ht.2⟩) (not_lt.1 hlt)
    have hk0 : hk s δ k t = 0 := hk_of_not_lt s δ k t hlt
    have hc : Continuous fun y : ℝ => hkMP S k * (1 - |y|) :=
      continuous_const.mul (continuous_const.sub continuous_abs)
    have h0 : hkMP S k * (1 - |t|) = 0 := by rw [habs]; ring
    have htend : Filter.Tendsto (fun y : ℝ => hkMP S k * (1 - |y|))
        (nhdsWithin t (Set.Icc (-1 : ℝ) 1)) (nhds 0) := by
      have := (hc.tendsto t).mono_left
        (nhdsWithin_le_nhds (s := Set.Icc (-1 : ℝ) 1))
      rwa [h0] at this
    have hev : ∀ᶠ y in nhdsWithin t (Set.Icc (-1 : ℝ) 1),
        ‖hk s δ k y‖ ≤ hkMP S k * (1 - |y|) :=
      eventually_nhdsWithin_of_forall (fun y hy =>
        hk_boundP S s δ hS0 hs0 hs hδ0 hδ k y (abs_le.2 ⟨hy.1, hy.2⟩))
    have hsq := squeeze_zero_norm' hev htend
    show Filter.Tendsto (hk s δ k) (nhdsWithin t (Set.Icc (-1 : ℝ) 1)) (nhds (hk s δ k t))
    rw [hk0]
    exact hsq

theorem hk_ibpP (S s δ : ℝ) (hS0 : 0 ≤ S) (hs0 : -2 ≤ s) (hs : s ≤ S) (hδ0 : 0 ≤ δ) (hδ : δ ≤ 1 / 2)
    (a : ℝ) (k : ℕ) :
    (∫ t in (-1 : ℝ)..1, hk s δ (k + 1) t * Ek a t)
      = -(((a : ℂ) * Complex.I) * ∫ t in (-1 : ℝ)..1, hk s δ k t * Ek a t) := by
  have hck := hk_continuousOnP S s δ hS0 hs0 hs hδ0 hδ k
  have hck1 := hk_continuousOnP S s δ hS0 hs0 hs hδ0 hδ (k + 1)
  have hE : ContinuousOn (Ek a) (Set.Icc (-1 : ℝ) 1) := (continuous_Ek a).continuousOn
  have i1 : IntervalIntegrable (fun t => hk s δ (k + 1) t * Ek a t) volume (-1) 1 :=
    (hck1.mul hE).intervalIntegrable_of_Icc (by norm_num)
  have i2 : IntervalIntegrable
      (fun t => hk s δ k t * (Ek a t * ((a : ℂ) * Complex.I))) volume (-1) 1 :=
    (hck.mul (hE.mul continuousOn_const)).intervalIntegrable_of_Icc (by norm_num)
  have hderiv : ∀ x ∈ Set.Ioo (-1 : ℝ) 1,
      HasDerivAt (fun t => hk s δ k t * Ek a t)
        (hk s δ (k + 1) x * Ek a x + hk s δ k x * (Ek a x * ((a : ℂ) * Complex.I))) x :=
    fun x hx => (hk_hasDerivAt s δ hδ0 hδ k x (abs_lt.2 ⟨hx.1, hx.2⟩)).mul (Ek_hasDerivAt a x)
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le (by norm_num : (-1 : ℝ) ≤ 1)
    (hck.mul hE) hderiv (i1.add i2)
  have h0 : (hk s δ k 1 * Ek a 1 - hk s δ k (-1) * Ek a (-1)) = 0 := by
    rw [hk_one, hk_neg_one]
    ring
  have hsplit : (∫ t in (-1 : ℝ)..1,
        (hk s δ (k + 1) t * Ek a t + hk s δ k t * (Ek a t * ((a : ℂ) * Complex.I))))
      = (∫ t in (-1 : ℝ)..1, hk s δ (k + 1) t * Ek a t)
        + ((a : ℂ) * Complex.I) * ∫ t in (-1 : ℝ)..1, hk s δ k t * Ek a t := by
    rw [intervalIntegral.integral_add i1 i2, ← intervalIntegral.integral_const_mul]
    congr 1
    apply intervalIntegral.integral_congr
    intro t _
    simp only
    ring
  have hzero : (∫ t in (-1 : ℝ)..1, hk s δ (k + 1) t * Ek a t)
      + ((a : ℂ) * Complex.I) * ∫ t in (-1 : ℝ)..1, hk s δ k t * Ek a t = 0 :=
    hsplit.symm.trans (hftc.trans h0)
  exact eq_neg_of_add_eq_zero_left hzero

theorem hk_ibp_normP (S s δ : ℝ) (hS0 : 0 ≤ S) (hs0 : -2 ≤ s) (hs : s ≤ S) (hδ0 : 0 ≤ δ)
    (hδ : δ ≤ 1 / 2) (a : ℝ) (r : ℕ) :
    ‖∫ t in (-1 : ℝ)..1, hk s δ r t * Ek a t‖
      = |a| ^ r * ‖∫ t in (-1 : ℝ)..1, hk s δ 0 t * Ek a t‖ := by
  induction r with
  | zero => simp
  | succ n ih =>
    rw [hk_ibpP S s δ hS0 hs0 hs hδ0 hδ a n, norm_neg, norm_mul, ih]
    have : ‖(a : ℂ) * Complex.I‖ = |a| := by
      rw [norm_mul, Complex.norm_real, Complex.norm_I, mul_one, Real.norm_eq_abs]
    rw [this, pow_succ]
    ring

/-- Trivial bound, any `ξ`: `‖Fs‖ ≤ 2 gevCS S ≤ 32`. -/
theorem Fs_norm_le_trivP (S s δ ξ : ℝ) (hS0 : 0 ≤ S) (hs0 : -2 ≤ s) (hs : s ≤ S) (hδ0 : 0 ≤ δ)
    (hδ : δ ≤ 1 / 2) : ‖Fs s δ ξ‖ ≤ 2 * gevCS S := by
  rw [Fs_eq_hk0]
  have hck := hk_continuousOnP S s δ hS0 hs0 hs hδ0 hδ 0
  have hE : ContinuousOn (Ek (2 * Real.pi * ξ)) (Set.Icc (-1 : ℝ) 1) :=
    (continuous_Ek _).continuousOn
  calc ‖∫ t in (-1 : ℝ)..1, hk s δ 0 t * Ek (2 * Real.pi * ξ) t‖
      ≤ ∫ t in (-1 : ℝ)..1, ‖hk s δ 0 t * Ek (2 * Real.pi * ξ) t‖ :=
        intervalIntegral.norm_integral_le_integral_norm (by norm_num)
    _ ≤ ∫ _t in (-1 : ℝ)..1, gevCS S := by
        apply intervalIntegral.integral_mono_on (by norm_num)
        · exact ((hck.mul hE).norm).intervalIntegrable_of_Icc (by norm_num)
        · exact continuous_const.intervalIntegrable _ _
        · intro t _
          rw [norm_mul, norm_Ek, mul_one]
          have := hk_const_boundP S s δ hS0 hs0 hs hδ0 hδ 0 t
          simpa using this
    _ = 2 * gevCS S := by
        rw [intervalIntegral.integral_const, smul_eq_mul]
        norm_num

theorem Fs_norm_le_polyP (S s δ ξ : ℝ) (hS0 : 0 ≤ S) (hs0 : -2 ≤ s) (hs : s ≤ S) (hδ0 : 0 ≤ δ)
    (hδ : δ ≤ 1 / 2) (hξ : ξ ≠ 0) (r : ℕ) :
    ‖Fs s δ ξ‖ ≤ 2 * (gevCS S * (38 / 9 : ℝ) ^ r * (r.factorial : ℝ) ^ 2)
      / (2 * Real.pi * |ξ|) ^ r := by
  have ha : (2 * Real.pi * ξ) ≠ 0 :=
    mul_ne_zero (mul_ne_zero two_ne_zero Real.pi_ne_zero) hξ
  have habs : |2 * Real.pi * ξ| = 2 * Real.pi * |ξ| := by
    rw [abs_mul, abs_mul, abs_of_pos Real.pi_pos]
    norm_num
  have hchain := hk_ibp_normP S s δ hS0 hs0 hs hδ0 hδ (2 * Real.pi * ξ) r
  rw [← Fs_eq_hk0 s δ ξ] at hchain
  have hck := hk_continuousOnP S s δ hS0 hs0 hs hδ0 hδ r
  have hE : ContinuousOn (Ek (2 * Real.pi * ξ)) (Set.Icc (-1 : ℝ) 1) :=
    (continuous_Ek _).continuousOn
  have hI : ‖∫ t in (-1 : ℝ)..1, hk s δ r t * Ek (2 * Real.pi * ξ) t‖
      ≤ 2 * (gevCS S * (38 / 9 : ℝ) ^ r * (r.factorial : ℝ) ^ 2) := by
    calc ‖∫ t in (-1 : ℝ)..1, hk s δ r t * Ek (2 * Real.pi * ξ) t‖
        ≤ ∫ t in (-1 : ℝ)..1, ‖hk s δ r t * Ek (2 * Real.pi * ξ) t‖ :=
          intervalIntegral.norm_integral_le_integral_norm (by norm_num)
      _ ≤ ∫ _t in (-1 : ℝ)..1, gevCS S * (38 / 9 : ℝ) ^ r * (r.factorial : ℝ) ^ 2 := by
          apply intervalIntegral.integral_mono_on (by norm_num)
          · exact ((hck.mul hE).norm).intervalIntegrable_of_Icc (by norm_num)
          · exact continuous_const.intervalIntegrable _ _
          · intro t _
            rw [norm_mul, norm_Ek, mul_one]
            exact hk_const_boundP S s δ hS0 hs0 hs hδ0 hδ r t
      _ = 2 * (gevCS S * (38 / 9 : ℝ) ^ r * (r.factorial : ℝ) ^ 2) := by
          rw [intervalIntegral.integral_const, smul_eq_mul]
          norm_num
  have hpos : 0 < |2 * Real.pi * ξ| ^ r := pow_pos (abs_pos.2 ha) r
  rw [← habs, le_div_iff₀ hpos]
  rw [hchain] at hI
  linarith [mul_comm (|2 * Real.pi * ξ| ^ r) ‖Fs s δ ξ‖]

/-- Fourier decay of `Fs` for `s ∈ [-2, S]`, `δ ∈ [0, 1/2]`:
`‖Fs s δ ξ‖ ≤ (16 (3/2)^S) 2^16 exp(-2√|ξ|)`. -/
theorem Fs_norm_le_expP (S s δ ξ : ℝ) (hS0 : 0 ≤ S) (hs0 : -2 ≤ s) (hs : s ≤ S)
    (hδ0 : 0 ≤ δ) (hδ : δ ≤ 1 / 2) :
    ‖Fs s δ ξ‖ ≤ (16 * (3 / 2 : ℝ) ^ S) * 2 ^ 16 * Real.exp (-(2 * Real.sqrt |ξ|)) := by
  have hg := gevCS_le S hS0
  have hGb : 0 < 16 * (3 / 2 : ℝ) ^ S := by positivity
  have htriv : ‖Fs s δ ξ‖ ≤ 2 * (16 * (3 / 2 : ℝ) ^ S) := by
    have := Fs_norm_le_trivP S s δ ξ hS0 hs0 hs hδ0 hδ
    linarith
  rcases eq_or_ne ξ 0 with hξ0 | hξ
  · subst hξ0
    have h0 : (16 * (3 / 2 : ℝ) ^ S) * 2 ^ 16 * Real.exp (-(2 * Real.sqrt |(0 : ℝ)|))
        = (16 * (3 / 2 : ℝ) ^ S) * 2 ^ 16 := by simp
    rw [h0]
    nlinarith [hGb]
  · have hξpos : 0 < |ξ| := abs_pos.2 hξ
    have hP : 0 < 2 * Real.pi * |ξ| := by
      have := Real.pi_pos
      positivity
    have hX0 : 0 ≤ 2 * Real.pi * |ξ| / (38 / 9) := by positivity
    have hX : 0 < Real.sqrt (2 * Real.pi * |ξ| / (38 / 9)) :=
      Real.sqrt_pos.2 (by positivity)
    have hy : 2 * Real.sqrt |ξ| ≤ 1.64 * Real.sqrt (2 * Real.pi * |ξ| / (38 / 9)) :=
      sqrt_le_scale |ξ| (abs_nonneg ξ)
    have hr : ∀ r : ℕ, ‖Fs s δ ξ‖ / (16 * (3 / 2 : ℝ) ^ S) ≤
        16 * ((r.factorial : ℝ)) ^ 2 / (Real.sqrt (2 * Real.pi * |ξ| / (38 / 9))) ^ (2 * r) := by
      intro r
      have hb := Fs_norm_le_polyP S s δ ξ hS0 hs0 hs hδ0 hδ hξ r
      have hB : (0 : ℝ) < (38 / 9 : ℝ) ^ r := by positivity
      have hF : (0 : ℝ) ≤ ((r.factorial : ℝ)) ^ 2 := sq_nonneg _
      have hPr : (0 : ℝ) < (2 * Real.pi * |ξ|) ^ r := pow_pos hP r
      have e : (Real.sqrt (2 * Real.pi * |ξ| / (38 / 9))) ^ (2 * r)
          = (2 * Real.pi * |ξ|) ^ r / (38 / 9 : ℝ) ^ r := by
        rw [pow_mul, Real.sq_sqrt hX0, div_pow]
      have hQ : 0 < (Real.sqrt (2 * Real.pi * |ξ| / (38 / 9))) ^ (2 * r) := pow_pos hX _
      have hQB : (Real.sqrt (2 * Real.pi * |ξ| / (38 / 9))) ^ (2 * r) * (38 / 9 : ℝ) ^ r
          = (2 * Real.pi * |ξ|) ^ r := by
        rw [e]
        field_simp
      have key : ‖Fs s δ ξ‖ * (2 * Real.pi * |ξ|) ^ r
          ≤ 2 * (gevCS S * (38 / 9 : ℝ) ^ r * (r.factorial : ℝ) ^ 2) := by
        rwa [le_div_iff₀ hPr] at hb
      have h3 : 0 ≤ (38 / 9 : ℝ) ^ r * ((r.factorial : ℝ)) ^ 2 := mul_nonneg hB.le hF
      have key2 : ‖Fs s δ ξ‖ * (2 * Real.pi * |ξ|) ^ r
          ≤ 2 * (16 * (3 / 2 : ℝ) ^ S) * ((38 / 9 : ℝ) ^ r * ((r.factorial : ℝ)) ^ 2) := by
        nlinarith [mul_nonneg h3 (sub_nonneg.2 hg), key]
      have h4 : ‖Fs s δ ξ‖ / (16 * (3 / 2 : ℝ) ^ S) * (2 * Real.pi * |ξ|) ^ r
          ≤ 2 * ((38 / 9 : ℝ) ^ r * ((r.factorial : ℝ)) ^ 2) := by
        rw [div_mul_eq_mul_div, div_le_iff₀ hGb]
        nlinarith [key2]
      rw [le_div_iff₀ hQ]
      have h1 : (‖Fs s δ ξ‖ / (16 * (3 / 2 : ℝ) ^ S)
            * (Real.sqrt (2 * Real.pi * |ξ| / (38 / 9))) ^ (2 * r)) * (38 / 9 : ℝ) ^ r
          ≤ (16 * ((r.factorial : ℝ)) ^ 2) * (38 / 9 : ℝ) ^ r := by
        have h2 : (‖Fs s δ ξ‖ / (16 * (3 / 2 : ℝ) ^ S)
            * (Real.sqrt (2 * Real.pi * |ξ| / (38 / 9))) ^ (2 * r)) * (38 / 9 : ℝ) ^ r
            = ‖Fs s δ ξ‖ / (16 * (3 / 2 : ℝ) ^ S) * (2 * Real.pi * |ξ|) ^ r := by
          rw [← hQB]
          ring
        rw [h2]
        nlinarith [h4, h3]
      exact le_of_mul_le_mul_right h1 hB
    have h := decay_optimise (‖Fs s δ ξ‖ / (16 * (3 / 2 : ℝ) ^ S))
      (Real.sqrt (2 * Real.pi * |ξ| / (38 / 9))) (2 * Real.sqrt |ξ|) hX (by positivity) hy
      (div_nonneg (norm_nonneg _) hGb.le)
      (by rw [div_le_iff₀ hGb]; linarith) hr
    rw [div_le_iff₀ hGb] at h
    nlinarith [h]

end DirichletDivisor
