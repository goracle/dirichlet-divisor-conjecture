import DirichletDivisor.FsDecayPow
import DirichletDivisor.BandDilateWeight

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor

/-! # Dilated-bump kernels with a power weight `u^s`

`dilKernelP s ζ = ∫_1^2 ρ(u) u^s cos(2π ζ u) du` (`s = -1` is `dilKernel`).  The substitution
`u = 3/2 + τ/2` gives `dilKernelP s ζ = (3/2)^s Re(e(3ζ/2) Fs s (1/3) (ζ/2))`, so `FsDecayPow`
gives the decay for `-2 ≤ s ≤ S`.  `wdP s R t = ρ(t/R) t^s`; its band cosine transform is
`R^{s+1} dilKernelP s (R y)`.  These are the ingredients for monomial weights `n^m` in the
smoothing expansion. -/

/-- The dilated-bump kernel with power `u^s`. -/
noncomputable def dilKernelP (s ζ : ℝ) : ℝ :=
  ∫ u in (1 : ℝ)..2, rhoBump u * u ^ s * Real.cos (2 * Real.pi * ζ * u)

theorem dilKernelP_eq (s ζ : ℝ) :
    dilKernelP s ζ =
      (3 / 2 : ℝ) ^ s * (Complex.exp (((2 * Real.pi * ζ * (3 / 2) : ℝ) : ℂ) * Complex.I)
        * Fs s (1 / 3) (ζ / 2)).re := by
  set F : ℝ → ℝ := fun u => rhoBump u * u ^ s * Real.cos (2 * Real.pi * ζ * u) with hF
  have hcomp := intervalIntegral.integral_comp_mul_add (f := F) (a := (-1 : ℝ)) (b := 1)
    (c := (1 / 2 : ℝ)) (by norm_num) (3 / 2 : ℝ)
  rw [show (1 / 2 : ℝ) * (-1) + 3 / 2 = 1 by norm_num,
    show (1 / 2 : ℝ) * 1 + 3 / 2 = 2 by norm_num, smul_eq_mul,
    show ((1 / 2 : ℝ))⁻¹ = 2 by norm_num] at hcomp
  have hA : dilKernelP s ζ = (1 / 2) * ∫ τ in (-1 : ℝ)..1, F (1 / 2 * τ + 3 / 2) := by
    have hdef : dilKernelP s ζ = ∫ u in (1 : ℝ)..2, F u := rfl
    rw [hdef]
    linarith [hcomp]
  have hB : ∫ τ in (-1 : ℝ)..1, F (1 / 2 * τ + 3 / 2)
      = ∫ τ in (-1 : ℝ)..1, (2 * (3 / 2 : ℝ) ^ s) * (eta τ * (1 + (1 / 3 : ℝ) * τ) ^ s *
          Real.cos (2 * Real.pi * ζ * (1 / 2 * τ + 3 / 2))) := by
    apply intervalIntegral.integral_congr
    intro τ hτ
    rw [Set.uIcc_of_le (by norm_num)] at hτ
    have hpos : 0 ≤ 1 + (1 / 3 : ℝ) * τ := by linarith [hτ.1]
    have hv : 1 / 2 * τ + 3 / 2 = 3 / 2 * (1 + (1 / 3 : ℝ) * τ) := by ring
    have harg : 2 * (1 / 2 * τ + 3 / 2) - 3 = τ := by ring
    have hpow : (3 / 2 * (1 + (1 / 3 : ℝ) * τ)) ^ s
        = (3 / 2 : ℝ) ^ s * (1 + (1 / 3 : ℝ) * τ) ^ s :=
      Real.mul_rpow (by norm_num) hpos
    simp only [hF, rhoBump]
    rw [harg, hv, hpow]
    ring
  have hc1 : ContinuousOn (fun τ : ℝ => eta τ * (1 + (1 / 3 : ℝ) * τ) ^ s)
      (Set.Icc (-1 : ℝ) 1) := by
    refine eta_continuous.continuousOn.mul (ContinuousOn.rpow_const (by fun_prop) ?_)
    intro τ hτ
    exact Or.inl (by linarith [hτ.1] : (0 : ℝ) < 1 + (1 / 3 : ℝ) * τ).ne'
  have hint : IntervalIntegrable (fun τ : ℝ =>
      Complex.exp (((2 * Real.pi * ζ * (3 / 2) : ℝ) : ℂ) * Complex.I) *
        (((eta τ * (1 + (1 / 3 : ℝ) * τ) ^ s : ℝ) : ℂ) *
          Complex.exp (((2 * Real.pi * (ζ / 2) * τ : ℝ) : ℂ) * Complex.I)))
      volume (-1) 1 := by
    apply ContinuousOn.intervalIntegrable_of_Icc (by norm_num)
    apply continuousOn_const.mul
    apply (Complex.continuous_ofReal.comp_continuousOn hc1).mul
    exact (by fun_prop : Continuous fun τ : ℝ =>
      Complex.exp (((2 * Real.pi * (ζ / 2) * τ : ℝ) : ℂ) * Complex.I)).continuousOn
  have hC : (Complex.exp (((2 * Real.pi * ζ * (3 / 2) : ℝ) : ℂ) * Complex.I)
        * Fs s (1 / 3) (ζ / 2)).re
      = ∫ τ in (-1 : ℝ)..1, eta τ * (1 + (1 / 3 : ℝ) * τ) ^ s *
          Real.cos (2 * Real.pi * ζ * (1 / 2 * τ + 3 / 2)) := by
    unfold Fs
    rw [← intervalIntegral.integral_const_mul]
    have hcomm := Complex.reCLM.intervalIntegral_comp_comm hint
    simp only [Complex.reCLM_apply] at hcomm
    rw [← hcomm]
    apply intervalIntegral.integral_congr
    intro τ _
    simp only
    have hmul : Complex.exp (((2 * Real.pi * ζ * (3 / 2) : ℝ) : ℂ) * Complex.I) *
        (((eta τ * (1 + (1 / 3 : ℝ) * τ) ^ s : ℝ) : ℂ) *
          Complex.exp (((2 * Real.pi * (ζ / 2) * τ : ℝ) : ℂ) * Complex.I))
        = ((eta τ * (1 + (1 / 3 : ℝ) * τ) ^ s : ℝ) : ℂ) *
          Complex.exp ((((2 * Real.pi * ζ * (3 / 2) + 2 * Real.pi * (ζ / 2) * τ : ℝ)) : ℂ)
            * Complex.I) := by
      rw [Complex.ofReal_add, add_mul, Complex.exp_add]
      ring
    rw [hmul, Complex.re_ofReal_mul, Complex.exp_ofReal_mul_I_re]
    congr 2
    ring
  rw [hA, hB, hC, intervalIntegral.integral_const_mul]
  ring

/-- Decay constant of `dilKernelP`. -/
noncomputable def dilKP (S s : ℝ) : ℝ := (3 / 2 : ℝ) ^ s * ((16 * (3 / 2 : ℝ) ^ S) * 2 ^ 16)

theorem dilKP_nonneg (S s : ℝ) : 0 ≤ dilKP S s := by
  unfold dilKP; positivity

theorem dilKernelP_abs_le (S s ζ : ℝ) (hS0 : 0 ≤ S) (hs0 : -2 ≤ s) (hs : s ≤ S) :
    |dilKernelP s ζ| ≤ dilKP S s * Real.exp (-(2 * Real.sqrt |ζ / 2|)) := by
  rw [dilKernelP_eq, abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ (3 / 2 : ℝ) ^ s)]
  have hq : (0 : ℝ) ≤ (3 / 2 : ℝ) ^ s := by positivity
  have h1 : |(Complex.exp (((2 * Real.pi * ζ * (3 / 2) : ℝ) : ℂ) * Complex.I)
          * Fs s (1 / 3) (ζ / 2)).re|
      ≤ (16 * (3 / 2 : ℝ) ^ S) * 2 ^ 16 * Real.exp (-(2 * Real.sqrt |ζ / 2|)) := by
    calc |(Complex.exp (((2 * Real.pi * ζ * (3 / 2) : ℝ) : ℂ) * Complex.I)
          * Fs s (1 / 3) (ζ / 2)).re|
        ≤ ‖Complex.exp (((2 * Real.pi * ζ * (3 / 2) : ℝ) : ℂ) * Complex.I)
          * Fs s (1 / 3) (ζ / 2)‖ := Complex.abs_re_le_norm _
      _ = ‖Fs s (1 / 3) (ζ / 2)‖ := by
          rw [norm_mul, Complex.norm_exp_ofReal_mul_I, one_mul]
      _ ≤ _ := Fs_norm_le_expP S s (1 / 3) (ζ / 2) hS0 hs0 hs (by norm_num) (by norm_num)
  unfold dilKP
  calc (3 / 2 : ℝ) ^ s * |(Complex.exp (((2 * Real.pi * ζ * (3 / 2) : ℝ) : ℂ) * Complex.I)
          * Fs s (1 / 3) (ζ / 2)).re|
      ≤ (3 / 2 : ℝ) ^ s * ((16 * (3 / 2 : ℝ) ^ S) * 2 ^ 16 *
          Real.exp (-(2 * Real.sqrt |ζ / 2|))) := mul_le_mul_of_nonneg_left h1 hq
    _ = (3 / 2 : ℝ) ^ s * ((16 * (3 / 2 : ℝ) ^ S) * 2 ^ 16) *
          Real.exp (-(2 * Real.sqrt |ζ / 2|)) := by ring

/-- Decay in the form used by the dual tail lemmas. -/
theorem dilKernelP_decay (S s ξ : ℝ) (hS0 : 0 ≤ S) (hs0 : -2 ≤ s) (hs : s ≤ S) :
    |dilKernelP s ξ| ≤ dilKP S s * Real.exp (-(dilC * Real.sqrt |ξ|)) := by
  have h := dilKernelP_abs_le S s ξ hS0 hs0 hs
  have habs : |ξ / 2| = 1 / 2 * |ξ| := by
    rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    ring
  have hs' : Real.sqrt |ξ / 2| = Real.sqrt (1 / 2) * Real.sqrt |ξ| := by
    rw [habs]
    exact Real.sqrt_mul (by norm_num) _
  have e : -(2 * Real.sqrt |ξ / 2|) = -(dilC * Real.sqrt |ξ|) := by
    rw [hs']
    unfold dilC
    ring
  rw [e] at h
  exact h

namespace ThreeTen

/-- The dilated weight with power `s`. -/
noncomputable def wdP (s R t : ℝ) : ℝ := rhoBump (t / R) * t ^ s

theorem wdP_zero_of_le (s R : ℝ) (hR : 0 < R) (t : ℝ) (ht : t ≤ R) : wdP s R t = 0 := by
  unfold wdP
  rw [rhoBump_zero_of_le _ (by rw [div_le_one hR]; exact ht), zero_mul]

theorem wdP_zero_of_ge (s R : ℝ) (hR : 0 < R) (t : ℝ) (ht : 2 * R ≤ t) : wdP s R t = 0 := by
  unfold wdP
  rw [rhoBump_zero_of_ge _ (by rw [le_div_iff₀ hR]; linarith), zero_mul]

theorem wdP_contDiffOn (s R : ℝ) (hR : 0 < R) : ContDiffOn ℝ 2 (wdP s R) (Set.Ioi 0) := by
  unfold wdP
  have h1 : ContDiff ℝ 2 (fun t : ℝ => rhoBump (t / R)) :=
    rhoBump_contDiff.comp (by fun_prop)
  exact h1.contDiffOn.mul
    (ContDiffOn.rpow_const_of_ne contDiff_id.contDiffOn (fun x hx => hx.ne'))

theorem wdP_continuous (s R : ℝ) (hR : 0 < R) : Continuous (wdP s R) := by
  rw [continuous_iff_continuousAt]
  intro t
  by_cases ht : 0 < t
  · exact (wdP_contDiffOn s R hR).continuousOn.continuousAt (Ioi_mem_nhds ht)
  · have hlt : t < R := by
      have := not_lt.mp ht
      linarith
    have hev : wdP s R =ᶠ[nhds t] fun _ => (0 : ℝ) := by
      filter_upwards [Iio_mem_nhds hlt] with u hu
      exact wdP_zero_of_le s R hR u (le_of_lt hu)
    exact continuousAt_const.congr hev.symm

/-- Scaling: `bandCos (wdP s R) m M y = R^{s+1} dilKernelP s (R y)`. -/
theorem bandCos_wdP (s R : ℝ) (hR : 0 < R) (m M : ℕ) (hm : (m : ℝ) ≤ R)
    (hM : 2 * R ≤ (M : ℝ)) (y : ℝ) :
    bandCos (wdP s R) m M y = R ^ (s + 1) * dilKernelP s (R * y) := by
  unfold bandCos
  set f : ℝ → ℝ := fun t => wdP s R t * Real.cos (2 * Real.pi * t * y) with hf
  have hfc : Continuous f := (wdP_continuous s R hR).mul (by fun_prop)
  have hint : ∀ a b : ℝ, IntervalIntegrable f volume a b := fun a b =>
    hfc.intervalIntegrable a b
  have hsplit : ∫ t in (m : ℝ)..M, f t
      = (∫ t in (m : ℝ)..R, f t) + (∫ t in R..(2 * R), f t)
        + ∫ t in (2 * R)..(M : ℝ), f t := by
    rw [intervalIntegral.integral_add_adjacent_intervals (hint _ _) (hint _ _),
      intervalIntegral.integral_add_adjacent_intervals (hint _ _) (hint _ _)]
  have hz1 : ∫ t in (m : ℝ)..R, f t = 0 := by
    have : ∀ t ∈ Set.uIcc (m : ℝ) R, f t = 0 := by
      intro t ht
      rw [Set.uIcc_of_le hm] at ht
      simp only [hf]
      rw [wdP_zero_of_le s R hR t ht.2, zero_mul]
    rw [intervalIntegral.integral_congr this]
    simp
  have hz2 : ∫ t in (2 * R)..(M : ℝ), f t = 0 := by
    have : ∀ t ∈ Set.uIcc (2 * R) (M : ℝ), f t = 0 := by
      intro t ht
      rw [Set.uIcc_of_le hM] at ht
      simp only [hf]
      rw [wdP_zero_of_ge s R hR t ht.1, zero_mul]
    rw [intervalIntegral.integral_congr this]
    simp
  have hcomp := intervalIntegral.integral_comp_mul_left (f := f) (a := (1 : ℝ)) (b := 2)
    (c := R) hR.ne'
  rw [show R * (1 : ℝ) = R by ring, show R * (2 : ℝ) = 2 * R by ring, smul_eq_mul] at hcomp
  have hmid : ∫ t in R..(2 * R), f t = R * ∫ v in (1 : ℝ)..2, f (R * v) := by
    rw [hcomp]
    field_simp
  have hpt : ∀ v ∈ Set.uIcc (1 : ℝ) 2, f (R * v) =
      R ^ s * (rhoBump v * v ^ s * Real.cos (2 * Real.pi * (R * y) * v)) := by
    intro v hv
    rw [Set.uIcc_of_le (by norm_num)] at hv
    have hv0 : 0 ≤ v := by linarith [hv.1]
    have hRv : R * v / R = v := by field_simp
    have hpow : (R * v) ^ s = R ^ s * v ^ s := Real.mul_rpow hR.le hv0
    simp only [hf, wdP]
    rw [hRv, hpow]
    have : 2 * Real.pi * (R * v) * y = 2 * Real.pi * (R * y) * v := by ring
    rw [this]
    ring
  have hk : dilKernelP s (R * y) = ∫ v in (1 : ℝ)..2, rhoBump v * v ^ s *
      Real.cos (2 * Real.pi * (R * y) * v) := rfl
  rw [hsplit, hz1, hz2, hmid, intervalIntegral.integral_congr hpt,
    intervalIntegral.integral_const_mul, ← hk, Real.rpow_add hR, Real.rpow_one]
  ring

/-- Poisson identity for one dilated bump with power `s`. -/
theorem poisson_wdP (s R : ℝ) (hR : 0 < R) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmR : (m : ℝ) ≤ R) (hMR : 2 * R ≤ (M : ℝ)) (x : ℝ) :
    HasSum
      (fun k : ℕ => R ^ (s + 1) * dilKernelP s (R * (x + ((k : ℝ) + 1)))
        + R ^ (s + 1) * dilKernelP s (R * (x - ((k : ℝ) + 1))))
      (∑ n ∈ Finset.Ioc m M, wdP s R (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - R ^ (s + 1) * dilKernelP s (R * x)) := by
  have hmM : m ≤ M := by
    have : (m : ℝ) ≤ M := by linarith
    exact_mod_cast this
  have h := poisson_band_identity (wdP s R) (wdP_contDiffOn s R hR) (wdP_continuous s R hR)
    m M hm1 hmM
    (fun t ht => wdP_zero_of_le s R hR t (le_trans ht hmR))
    (fun t ht => wdP_zero_of_ge s R hR t (le_trans hMR ht)) x
  rw [bandCos_wdP s R hR m M hmR hMR x] at h
  have hfun : (fun k : ℕ => bandCos (wdP s R) m M (x + ((k : ℝ) + 1))
        + bandCos (wdP s R) m M (x - ((k : ℝ) + 1)))
      = fun k : ℕ => R ^ (s + 1) * dilKernelP s (R * (x + ((k : ℝ) + 1)))
        + R ^ (s + 1) * dilKernelP s (R * (x - ((k : ℝ) + 1))) := by
    funext k
    rw [bandCos_wdP s R hR m M hmR hMR, bandCos_wdP s R hR m M hmR hMR]
  rw [hfun] at h
  exact h

/-- One dilated bump with power `s`: the cosine sum equals the central dual term up to
exponentially small tails (`0 ≤ x ≤ 1/2`, `R ≥ 1`, `-2 ≤ s ≤ S`). -/
theorem wdP_cos_sum_sub_central_le (S s R : ℝ) (hS0 : 0 ≤ S) (hs0 : -2 ≤ s) (hs : s ≤ S)
    (hR : 1 ≤ R) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmR : (m : ℝ) ≤ R) (hMR : 2 * R ≤ (M : ℝ)) (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2) :
    |∑ n ∈ Finset.Ioc m M, wdP s R (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - R ^ (s + 1) * dilKernelP s (R * x)| ≤
      (R ^ (s + 1) * dilKP S s) * (Real.exp (-((dilC / 2) * Real.sqrt R)) * (1 + 768 / dilC ^ 4))
      + 2 * (R ^ (s + 1) * dilKP S s) * (Real.exp (-(dilC * Real.sqrt (R * x)))
          + Real.exp (-((dilC / 2) * Real.sqrt (R / 2))) * (1 + 768 / dilC ^ 4)) := by
  have hR0 : 0 < R := by linarith
  have hS := poisson_wdP s R hR0 m M hm1 hmR hMR x
  have hlim := hS.tendsto_sum_nat
  have hK : 0 ≤ R ^ (s + 1) * dilKP S s := by
    have := dilKP_nonneg S s
    positivity
  have hdec : ∀ ξ : ℝ, |R ^ (s + 1) * dilKernelP s ξ|
      ≤ (R ^ (s + 1) * dilKP S s) * Real.exp (-(dilC * Real.sqrt |ξ|)) := by
    intro ξ
    have h := dilKernelP_decay S s ξ hS0 hs0 hs
    have hRp : 0 ≤ R ^ (s + 1) := by positivity
    rw [abs_mul, abs_of_nonneg hRp]
    calc R ^ (s + 1) * |dilKernelP s ξ|
        ≤ R ^ (s + 1) * (dilKP S s * Real.exp (-(dilC * Real.sqrt |ξ|))) :=
          mul_le_mul_of_nonneg_left h hRp
      _ = (R ^ (s + 1) * dilKP S s) * Real.exp (-(dilC * Real.sqrt |ξ|)) := by ring
  refine le_of_tendsto' hlim.abs (fun n => ?_)
  have hplus := dual_plus_tail (R ^ (s + 1) * dilKP S s) dilC R x
    (fun ζ => R ^ (s + 1) * dilKernelP s ζ) hdec hK dilC_pos hR hx0 n
  have hminus := dual_minus_tail (R ^ (s + 1) * dilKP S s) dilC R x
    (fun ζ => R ^ (s + 1) * dilKernelP s ζ) hdec hK dilC_pos hR 0
    (by simpa [abs_of_nonneg hx0] using hx1) n
  simp only [Int.cast_zero, sub_zero, abs_of_nonneg hx0] at hminus
  calc |∑ k ∈ Finset.range n,
        (R ^ (s + 1) * dilKernelP s (R * (x + ((k : ℝ) + 1)))
          + R ^ (s + 1) * dilKernelP s (R * (x - ((k : ℝ) + 1))))|
      ≤ ∑ k ∈ Finset.range n,
        |R ^ (s + 1) * dilKernelP s (R * (x + ((k : ℝ) + 1)))
          + R ^ (s + 1) * dilKernelP s (R * (x - ((k : ℝ) + 1)))| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ k ∈ Finset.range n,
        (|R ^ (s + 1) * dilKernelP s (R * (x + ((k : ℝ) + 1)))|
          + |R ^ (s + 1) * dilKernelP s (R * (x - ((k : ℝ) + 1)))|) :=
        Finset.sum_le_sum (fun k _ => abs_add_le _ _)
    _ = ∑ k ∈ Finset.range n, |R ^ (s + 1) * dilKernelP s (R * (x + ((k : ℝ) + 1)))| +
        ∑ k ∈ Finset.range n, |R ^ (s + 1) * dilKernelP s (R * (x - ((k : ℝ) + 1)))| :=
        Finset.sum_add_distrib
    _ ≤ _ := add_le_add hplus hminus

end ThreeTen
end DirichletDivisor
