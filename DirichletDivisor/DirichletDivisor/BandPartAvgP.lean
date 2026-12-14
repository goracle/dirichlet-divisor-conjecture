import DirichletDivisor.BandDilateP
import DirichletDivisor.BandNearContinuity

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-! # Monomial band weights `n^p` as averages of dilated bumps

`partWeightP p T n = thetaBand(n/T) * n^p` is the band weight carrying a power `n^p`
(`p = m - 2` for the `m`-th Taylor monomial of the smoothing factor).  It equals
`T⁻¹ ∫_{1/2}^{1} wdP (p+1) (T/d) n dd`, and the Poisson/near-column evaluation of the
dilated bumps (`wdP`, `dilKernelP`) averages to a finite position-space sum with explicit error.
The constant `K = (2T)^(p+2) * dilKP S (p+1)` plays the role of `dilK`. -/

noncomputable def partWeightP (p T t : ℝ) : ℝ := thetaBand (t / T) * t ^ p

theorem wdP_div_eq (s T d n : ℝ) : wdP s (T / d) n = rhoBump (n * d / T) * n ^ s := by
  unfold wdP
  rw [div_div_eq_mul_div]

theorem partWeightP_eq_avg (p T : ℝ) (hT : 0 < T) (n : ℝ) (hn : 0 < n) :
    partWeightP p T n = T⁻¹ * ∫ d in (1 / 2 : ℝ)..1, wdP (p + 1) (T / d) n := by
  have hc : 0 < n / T := div_pos hn hT
  have hpt : ∫ d in (1 / 2 : ℝ)..1, wdP (p + 1) (T / d) n
      = n ^ (p + 1) * ∫ d in (1 / 2 : ℝ)..1, rhoBump (n / T * d) := by
    rw [← intervalIntegral.integral_const_mul]
    apply intervalIntegral.integral_congr
    intro d _
    show wdP (p + 1) (T / d) n = n ^ (p + 1) * rhoBump (n / T * d)
    rw [wdP_div_eq]
    have : n * d / T = n / T * d := by ring
    rw [this]
    ring
  have hcomp := intervalIntegral.integral_comp_mul_left (f := rhoBump) (a := (1 / 2 : ℝ))
    (b := 1) (c := n / T) hc.ne'
  rw [smul_eq_mul, rhoBump_integral] at hcomp
  rw [hpt, hcomp]
  have e1 : n / T * (1 / 2 : ℝ) = n / T / 2 := by ring
  have e2 : n / T * (1 : ℝ) = n / T := by ring
  rw [e1, e2]
  have hpow : n ^ (p + 1) = n ^ p * n := Real.rpow_add_one hn.ne' p
  unfold partWeightP thetaBand
  rw [hpow]
  first
    | (field_simp; done)
    | (field_simp; ring)

theorem partWeightP_cos_sum_eq_avg (p T : ℝ) (hT : 0 < T) (m M : ℕ) (x : ℝ) :
    ∑ n ∈ Finset.Ioc m M, partWeightP p T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
      = T⁻¹ * ∫ d in (1 / 2 : ℝ)..1, ∑ n ∈ Finset.Ioc m M,
          wdP (p + 1) (T / d) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x) := by
  have hcont : ∀ n : ℕ, Continuous fun d : ℝ =>
      wdP (p + 1) (T / d) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x) := by
    intro n
    have : (fun d : ℝ => wdP (p + 1) (T / d) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x))
        = fun d : ℝ => rhoBump ((n : ℝ) * d / T) * (n : ℝ) ^ (p + 1) *
          Real.cos (2 * Real.pi * (n : ℝ) * x) := by
      funext d
      rw [wdP_div_eq]
    rw [this]
    exact ((rhoBump_contDiff.continuous.comp (by fun_prop)).mul continuous_const).mul
      continuous_const
  have hfs : ∫ d in (1 / 2 : ℝ)..1, ∑ n ∈ Finset.Ioc m M,
        wdP (p + 1) (T / d) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
      = ∑ n ∈ Finset.Ioc m M, ∫ d in (1 / 2 : ℝ)..1,
        wdP (p + 1) (T / d) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x) := by
    first
      | exact intervalIntegral.integral_finsetSum
          (fun n _ => (hcont n).intervalIntegrable _ _)
      | exact intervalIntegral.integral_finset_sum
          (fun n _ => (hcont n).intervalIntegrable _ _)
  rw [hfs, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro n hn
  have hnpos : (0 : ℝ) < n := by
    have : m < n := (Finset.mem_Ioc.1 hn).1
    exact_mod_cast (lt_of_le_of_lt (Nat.zero_le m) this)
  rw [partWeightP_eq_avg p T hT n hnpos, mul_assoc, ← intervalIntegral.integral_mul_const]

/-! ## One dilated bump: near-column evaluation -/

theorem wdP_near_eval (S s R K : ℝ) (hS0 : 0 ≤ S) (hs0 : -2 ≤ s) (hs : s ≤ S)
    (hR : 1 ≤ R) (hK : R ^ (s + 1) * dilKP S s ≤ K)
    (m M : ℕ) (hm1 : 1 ≤ m)
    (hmR : (m : ℝ) ≤ R) (hMR : 2 * R ≤ (M : ℝ)) (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2)
    (k0 : ℕ) :
    |∑ n ∈ Finset.Ioc m M, wdP s R (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - (R ^ (s + 1) * dilKernelP s (R * x)
            + ∑ k ∈ Finset.range k0,
                (R ^ (s + 1) * dilKernelP s (R * (x + ((k : ℝ) + 1)))
                  + R ^ (s + 1) * dilKernelP s (R * (x - ((k : ℝ) + 1)))))|
      ≤ tailBd K dilC R x k0 := by
  have hR0 : 0 < R := by linarith
  have hS := poisson_wdP s R hR0 m M hm1 hmR hMR x
  have h2 := (hasSum_nat_add_iff'
    (f := fun k : ℕ => R ^ (s + 1) * dilKernelP s (R * (x + ((k : ℝ) + 1)))
      + R ^ (s + 1) * dilKernelP s (R * (x - ((k : ℝ) + 1))))
    k0).mpr hS
  have hK0 : 0 ≤ K := by
    have : 0 ≤ R ^ (s + 1) * dilKP S s :=
      mul_nonneg (Real.rpow_nonneg hR0.le _) (dilKP_nonneg S s)
    linarith
  set κ : ℝ → ℝ := fun ξ => R ^ (s + 1) * dilKernelP s ξ with hκdef
  have hκ : ∀ ξ, |κ ξ| ≤ K * Real.exp (-(dilC * Real.sqrt |ξ|)) := by
    intro ξ
    have hd := dilKernelP_decay S s ξ hS0 hs0 hs
    have hRp : 0 ≤ R ^ (s + 1) := Real.rpow_nonneg hR0.le _
    show |R ^ (s + 1) * dilKernelP s ξ| ≤ _
    rw [abs_mul, abs_of_nonneg hRp]
    have hex : 0 ≤ Real.exp (-(dilC * Real.sqrt |ξ|)) := (Real.exp_pos _).le
    calc R ^ (s + 1) * |dilKernelP s ξ|
        ≤ R ^ (s + 1) * (dilKP S s * Real.exp (-(dilC * Real.sqrt |ξ|))) :=
          mul_le_mul_of_nonneg_left hd hRp
      _ = (R ^ (s + 1) * dilKP S s) * Real.exp (-(dilC * Real.sqrt |ξ|)) := by ring
      _ ≤ K * Real.exp (-(dilC * Real.sqrt |ξ|)) := mul_le_mul_of_nonneg_right hK hex
  have hrw : ∑ n ∈ Finset.Ioc m M, wdP s R (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - (R ^ (s + 1) * dilKernelP s (R * x)
            + ∑ k ∈ Finset.range k0,
                (R ^ (s + 1) * dilKernelP s (R * (x + ((k : ℝ) + 1)))
                  + R ^ (s + 1) * dilKernelP s (R * (x - ((k : ℝ) + 1)))))
      = (∑ n ∈ Finset.Ioc m M, wdP s R (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
          - R ^ (s + 1) * dilKernelP s (R * x))
        - ∑ k ∈ Finset.range k0,
            (R ^ (s + 1) * dilKernelP s (R * (x + ((k : ℝ) + 1)))
              + R ^ (s + 1) * dilKernelP s (R * (x - ((k : ℝ) + 1)))) := by
    ring
  rw [hrw]
  have hb : ∀ n : ℕ,
      |∑ k ∈ Finset.range n,
        (R ^ (s + 1) * dilKernelP s (R * (x + (((k + k0 : ℕ) : ℝ) + 1)))
          + R ^ (s + 1) * dilKernelP s (R * (x - (((k + k0 : ℕ) : ℝ) + 1))))|
        ≤ tailBd K dilC R x k0 := by
    intro n
    have hp := plus_tail_shift K dilC R x κ hκ hK0 dilC_pos hR hx0 k0 n
    have hm := minus_tail_shift K dilC R x κ hκ hK0 dilC_pos hR hx0 hx1 k0 n
    have eA : ∀ k : ℕ, R ^ (s + 1) * dilKernelP s (R * (x + (((k + k0 : ℕ) : ℝ) + 1)))
        = κ (R * (x + (k0 : ℝ) + ((k : ℝ) + 1))) := by
      intro k
      show _ = R ^ (s + 1) * dilKernelP s _
      congr 2
      push_cast
      ring
    have eB : ∀ k : ℕ, R ^ (s + 1) * dilKernelP s (R * (x - (((k + k0 : ℕ) : ℝ) + 1)))
        = κ (R * (x - (k0 : ℝ) - ((k : ℝ) + 1))) := by
      intro k
      show _ = R ^ (s + 1) * dilKernelP s _
      congr 2
      push_cast
      ring
    calc |∑ k ∈ Finset.range n,
          (R ^ (s + 1) * dilKernelP s (R * (x + (((k + k0 : ℕ) : ℝ) + 1)))
            + R ^ (s + 1) * dilKernelP s (R * (x - (((k + k0 : ℕ) : ℝ) + 1))))|
        ≤ ∑ k ∈ Finset.range n,
          |R ^ (s + 1) * dilKernelP s (R * (x + (((k + k0 : ℕ) : ℝ) + 1)))
            + R ^ (s + 1) * dilKernelP s (R * (x - (((k + k0 : ℕ) : ℝ) + 1)))| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ k ∈ Finset.range n,
          (|κ (R * (x + (k0 : ℝ) + ((k : ℝ) + 1)))|
            + |κ (R * (x - (k0 : ℝ) - ((k : ℝ) + 1)))|) := by
          apply Finset.sum_le_sum
          intro k _
          rw [eA k, eB k]
          exact abs_add_le _ _
      _ = ∑ k ∈ Finset.range n, |κ (R * (x + (k0 : ℝ) + ((k : ℝ) + 1)))|
          + ∑ k ∈ Finset.range n, |κ (R * (x - (k0 : ℝ) - ((k : ℝ) + 1)))| :=
          Finset.sum_add_distrib
      _ ≤ tailBd K dilC R x k0 := by
          unfold tailBd
          linarith
  exact le_of_tendsto' h2.tendsto_sum_nat.abs (fun n => hb n)

/-! ## Continuity of the kernel, and the finite evaluator -/

theorem dilKernelP_continuous (s : ℝ) : Continuous (dilKernelP s) := by
  have hform : dilKernelP s = fun ζ : ℝ => ∫ u in (1 : ℝ)..2,
      rhoBump u * (max u 1) ^ s * Real.cos (2 * Real.pi * ζ * u) := by
    funext ζ
    unfold dilKernelP
    apply intervalIntegral.integral_congr
    intro u hu
    rw [Set.uIcc_of_le (by norm_num)] at hu
    simp only
    rw [max_eq_left hu.1]
  rw [hform]
  have hmax : Continuous fun u : ℝ => (max u 1) ^ s := by
    apply Continuous.rpow_const (continuous_id.max continuous_const)
    intro u
    left
    exact (lt_of_lt_of_le one_pos (le_max_right u 1)).ne'
  have hjoint : Continuous (Function.uncurry fun (ζ u : ℝ) =>
      rhoBump u * (max u 1) ^ s * Real.cos (2 * Real.pi * ζ * u)) := by
    have h1 : Continuous fun p : ℝ × ℝ => rhoBump p.2 :=
      rhoBump_contDiff.continuous.comp continuous_snd
    have h2 : Continuous fun p : ℝ × ℝ => (max p.2 1) ^ s := hmax.comp continuous_snd
    have h3 : Continuous fun p : ℝ × ℝ => Real.cos (2 * Real.pi * p.1 * p.2) := by fun_prop
    exact (h1.mul h2).mul h3
  first
    | exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' hjoint 1 2
    | exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous hjoint
        continuous_const

/-- The finite position-space evaluator of one dilated bump, as a function of the dilation `d`
(`R = T/d`). -/
noncomputable def nearP (s T x : ℝ) (k0 : ℕ) (d : ℝ) : ℝ :=
  (T / d) ^ (s + 1) * dilKernelP s (T / d * x)
    + ∑ k ∈ Finset.range k0,
        ((T / d) ^ (s + 1) * dilKernelP s (T / d * (x + ((k : ℝ) + 1)))
          + (T / d) ^ (s + 1) * dilKernelP s (T / d * (x - ((k : ℝ) + 1))))

theorem nearP_integrable (s T x : ℝ) (hT : 0 < T) (k0 : ℕ) :
    IntervalIntegrable (nearP s T x k0) volume (1 / 2 : ℝ) 1 := by
  apply ContinuousOn.intervalIntegrable
  have hne : ∀ d ∈ Set.uIcc (1 / 2 : ℝ) 1, d ≠ 0 := by
    intro d hd
    rw [Set.uIcc_of_le (by norm_num)] at hd
    have := hd.1
    intro h0
    rw [h0] at this
    norm_num at this
  have hdiv : ContinuousOn (fun d : ℝ => T / d) (Set.uIcc (1 / 2 : ℝ) 1) :=
    continuousOn_const.div continuousOn_id hne
  have hpow : ContinuousOn (fun d : ℝ => (T / d) ^ (s + 1)) (Set.uIcc (1 / 2 : ℝ) 1) :=
    hdiv.rpow_const (fun d hd => Or.inl (div_ne_zero hT.ne' (hne d hd)))
  have hk : ∀ c : ℝ, ContinuousOn (fun d : ℝ => (T / d) ^ (s + 1) * dilKernelP s (T / d * c))
      (Set.uIcc (1 / 2 : ℝ) 1) :=
    fun c => hpow.mul ((dilKernelP_continuous s).comp_continuousOn
      (hdiv.mul continuousOn_const))
  unfold nearP
  refine (hk x).add ?_
  first
    | refine continuousOn_finset_sum _ (fun k _ => ?_)
      exact (hk _).add (hk _)
    | refine continuousOn_finsetSum _ (fun k _ => ?_)
      exact (hk _).add (hk _)

/-! ## The band: uniform dilated-bump bound, far-column bound, near-column evaluation -/

/-- The prefactor `K = (2T)^(p+2) * dilKP S (p+1)` bounding `R^(p+2) * dilKP` for `R ≤ 2T`. -/
noncomputable def bandKP (S p T : ℝ) : ℝ := (2 * T) ^ (p + 1 + 1) * dilKP S (p + 1)

theorem bandKP_nonneg (S p T : ℝ) (hT : 0 ≤ T) : 0 ≤ bandKP S p T :=
  mul_nonneg (Real.rpow_nonneg (by linarith) _) (dilKP_nonneg _ _)

theorem rpow_dil_le (S p T R : ℝ) (hp : -2 ≤ p) (hTR : T ≤ R) (hR2 : R ≤ 2 * T)
    (hT : 0 < T) : R ^ (p + 1 + 1) * dilKP S (p + 1) ≤ bandKP S p T := by
  unfold bandKP
  apply mul_le_mul_of_nonneg_right _ (dilKP_nonneg _ _)
  exact Real.rpow_le_rpow (by linarith) hR2 (by linarith)

noncomputable def bandBoundP (S p T x : ℝ) : ℝ :=
  bandKP S p T * Real.exp (-(dilC * Real.sqrt (T * x)))
    + bandKP S p T * (Real.exp (-((dilC / 2) * Real.sqrt T)) * (1 + 768 / dilC ^ 4))
    + 2 * bandKP S p T * (Real.exp (-(dilC * Real.sqrt (T * x)))
        + Real.exp (-((dilC / 2) * Real.sqrt (T / 2))) * (1 + 768 / dilC ^ 4))

theorem dilatedP_sum_le (S p T : ℝ) (hS0 : 0 ≤ S) (hp : -2 ≤ p) (hpS : p + 1 ≤ S)
    (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m) (hmT : (m : ℝ) ≤ T)
    (hMT : 4 * T ≤ (M : ℝ)) (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2) (d : ℝ)
    (hd1 : 1 / 2 < d) (hd2 : d ≤ 1) :
    |∑ n ∈ Finset.Ioc m M, wdP (p + 1) (T / d) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)|
      ≤ bandBoundP S p T x := by
  have hT0 : 0 < T := by linarith
  have hd0 : 0 < d := by linarith
  have hRge : T ≤ T / d := by
    rw [le_div_iff₀ hd0]; nlinarith
  have hRle : T / d ≤ 2 * T := by
    rw [div_le_iff₀ hd0]; nlinarith
  have hR1 : 1 ≤ T / d := le_trans hT hRge
  have hR0 : 0 < T / d := by linarith
  have hKr := rpow_dil_le S p T (T / d) hp hRge hRle hT0
  have hkey := wdP_cos_sum_sub_central_le S (p + 1) (T / d) hS0 (by linarith) hpS hR1 m M hm1
    (hmT.trans hRge) (by linarith) x hx0 hx1
  have hker := dilKernelP_decay S (p + 1) (T / d * x) hS0 (by linarith) hpS
  have hRx : 0 ≤ T / d * x := by positivity
  rw [abs_of_nonneg hRx] at hker
  have hxT : T * x ≤ T / d * x := mul_le_mul_of_nonneg_right hRge hx0
  have hc1 : (0 : ℝ) ≤ dilC := dilC_pos.le
  have hC0 : 0 ≤ 1 + 768 / dilC ^ 4 := by have := dilC_pos; positivity
  have hK0 := bandKP_nonneg S p T hT0.le
  have hKr0 : 0 ≤ (T / d) ^ (p + 1 + 1) * dilKP S (p + 1) :=
    mul_nonneg (Real.rpow_nonneg hR0.le _) (dilKP_nonneg _ _)
  have e1 := exp_sqrt_anti dilC (T * x) (T / d * x) hc1 hxT
  have e2 := exp_sqrt_anti (dilC / 2) T (T / d) (by linarith) hRge
  have e3 := exp_sqrt_anti (dilC / 2) (T / 2) ((T / d) / 2) (by linarith) (by linarith)
  have hEr : 0 ≤ Real.exp (-(dilC * Real.sqrt (T / d * x))) := (Real.exp_pos _).le
  have hAr : 0 ≤ Real.exp (-((dilC / 2) * Real.sqrt (T / d))) * (1 + 768 / dilC ^ 4) :=
    mul_nonneg (Real.exp_pos _).le hC0
  have hBr : 0 ≤ Real.exp (-((dilC / 2) * Real.sqrt ((T / d) / 2))) * (1 + 768 / dilC ^ 4) :=
    mul_nonneg (Real.exp_pos _).le hC0
  -- the central term
  have hcen : |(T / d) ^ (p + 1 + 1) * dilKernelP (p + 1) (T / d * x)|
      ≤ (T / d) ^ (p + 1 + 1) * dilKP S (p + 1)
          * Real.exp (-(dilC * Real.sqrt (T / d * x))) := by
    rw [abs_mul, abs_of_nonneg (Real.rpow_nonneg hR0.le _)]
    calc (T / d) ^ (p + 1 + 1) * |dilKernelP (p + 1) (T / d * x)|
        ≤ (T / d) ^ (p + 1 + 1) * (dilKP S (p + 1)
            * Real.exp (-(dilC * Real.sqrt (T / d * x)))) :=
          mul_le_mul_of_nonneg_left hker (Real.rpow_nonneg hR0.le _)
      _ = _ := by ring
  have p1 : (T / d) ^ (p + 1 + 1) * dilKP S (p + 1)
          * Real.exp (-(dilC * Real.sqrt (T / d * x)))
      ≤ bandKP S p T * Real.exp (-(dilC * Real.sqrt (T * x))) :=
    mul_le_mul hKr e1 hEr hK0
  have p2 : (T / d) ^ (p + 1 + 1) * dilKP S (p + 1)
        * (Real.exp (-((dilC / 2) * Real.sqrt (T / d))) * (1 + 768 / dilC ^ 4))
      ≤ bandKP S p T * (Real.exp (-((dilC / 2) * Real.sqrt T)) * (1 + 768 / dilC ^ 4)) :=
    mul_le_mul hKr (mul_le_mul_of_nonneg_right e2 hC0) hAr hK0
  have p3 : (T / d) ^ (p + 1 + 1) * dilKP S (p + 1)
        * (Real.exp (-(dilC * Real.sqrt (T / d * x)))
          + Real.exp (-((dilC / 2) * Real.sqrt ((T / d) / 2))) * (1 + 768 / dilC ^ 4))
      ≤ bandKP S p T * (Real.exp (-(dilC * Real.sqrt (T * x)))
          + Real.exp (-((dilC / 2) * Real.sqrt (T / 2))) * (1 + 768 / dilC ^ 4)) :=
    mul_le_mul hKr (add_le_add e1 (mul_le_mul_of_nonneg_right e3 hC0)) (add_nonneg hEr hBr) hK0
  have habs := abs_sub_abs_le_abs_sub
    (∑ n ∈ Finset.Ioc m M, wdP (p + 1) (T / d) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x))
    ((T / d) ^ (p + 1 + 1) * dilKernelP (p + 1) (T / d * x))
  unfold bandBoundP
  linarith [hkey, hcen, p1, p2, p3, habs]

theorem partWeightP_cos_sum_le (S p T : ℝ) (hS0 : 0 ≤ S) (hp : -2 ≤ p) (hpS : p + 1 ≤ S)
    (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2) :
    |∑ n ∈ Finset.Ioc m M, partWeightP p T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)|
      ≤ T⁻¹ * (bandBoundP S p T x * (1 / 2)) := by
  have hT0 : 0 < T := by linarith
  have hTinv : 0 ≤ T⁻¹ := inv_nonneg.2 hT0.le
  rw [partWeightP_cos_sum_eq_avg p T hT0 m M x, abs_mul, abs_of_nonneg hTinv]
  apply mul_le_mul_of_nonneg_left _ hTinv
  have hcont : ∀ n : ℕ, Continuous fun d : ℝ =>
      wdP (p + 1) (T / d) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x) := by
    intro n
    have : (fun d : ℝ => wdP (p + 1) (T / d) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x))
        = fun d : ℝ => rhoBump ((n : ℝ) * d / T) * (n : ℝ) ^ (p + 1) *
          Real.cos (2 * Real.pi * (n : ℝ) * x) := by
      funext d
      rw [wdP_div_eq]
    rw [this]
    exact ((rhoBump_contDiff.continuous.comp (by fun_prop)).mul continuous_const).mul
      continuous_const
  have hnorm := intervalIntegral.norm_integral_le_of_norm_le_const
    (f := fun d : ℝ => ∑ n ∈ Finset.Ioc m M,
      wdP (p + 1) (T / d) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x))
    (a := (1 / 2 : ℝ)) (b := 1) (C := bandBoundP S p T x) (by
      intro d hd
      rw [Set.uIoc_of_le (by norm_num)] at hd
      rw [Real.norm_eq_abs]
      exact dilatedP_sum_le S p T hS0 hp hpS hT m M hm1 hmT hMT x hx0 hx1 d hd.1 hd.2)
  rw [Real.norm_eq_abs] at hnorm
  calc _ ≤ bandBoundP S p T x * |(1 : ℝ) - 1 / 2| := hnorm
    _ = bandBoundP S p T x * (1 / 2) := by norm_num

/-- **Near-column evaluation of a monomial band.**  For `0 ≤ x ≤ 1/2`, the band cosine sum with
weight `thetaBand(n/T) n^p` is `T⁻¹ ∫_{1/2}^{1}` of the finite evaluator `nearP`, up to
`T⁻¹ · tailBd(K,T,x,k0)/2` with `K = bandKP S p T`. -/
theorem partWeightP_near_eval (S p T : ℝ) (hS0 : 0 ≤ S) (hp : -2 ≤ p) (hpS : p + 1 ≤ S)
    (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2)
    (k0 : ℕ) :
    |∑ n ∈ Finset.Ioc m M, partWeightP p T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - T⁻¹ * ∫ d in (1 / 2 : ℝ)..1, nearP (p + 1) T x k0 d|
      ≤ T⁻¹ * (tailBd (bandKP S p T) dilC T x k0 * (1 / 2)) := by
  have hT0 : 0 < T := by linarith
  have hTinv : 0 ≤ T⁻¹ := inv_nonneg.2 hT0.le
  have hcont : ∀ n : ℕ, Continuous fun d : ℝ =>
      wdP (p + 1) (T / d) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x) := by
    intro n
    have : (fun d : ℝ => wdP (p + 1) (T / d) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x))
        = fun d : ℝ => rhoBump ((n : ℝ) * d / T) * (n : ℝ) ^ (p + 1) *
          Real.cos (2 * Real.pi * (n : ℝ) * x) := by
      funext d
      rw [wdP_div_eq]
    rw [this]
    exact ((rhoBump_contDiff.continuous.comp (by fun_prop)).mul continuous_const).mul
      continuous_const
  have hFint : IntervalIntegrable (fun d : ℝ => ∑ n ∈ Finset.Ioc m M,
      wdP (p + 1) (T / d) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)) volume
      (1 / 2 : ℝ) 1 :=
    (by
      first
        | exact (continuous_finset_sum _ (fun n _ => hcont n)).intervalIntegrable _ _
        | exact (continuous_finsetSum _ (fun n _ => hcont n)).intervalIntegrable _ _)
  have hint := nearP_integrable (p + 1) T x hT0 k0
  rw [partWeightP_cos_sum_eq_avg p T hT0 m M x, ← mul_sub, abs_mul, abs_of_nonneg hTinv,
    ← intervalIntegral.integral_sub hFint hint]
  apply mul_le_mul_of_nonneg_left _ hTinv
  have hnorm := intervalIntegral.norm_integral_le_of_norm_le_const
    (f := fun d : ℝ => (∑ n ∈ Finset.Ioc m M,
        wdP (p + 1) (T / d) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x))
      - nearP (p + 1) T x k0 d)
    (a := (1 / 2 : ℝ)) (b := 1) (C := tailBd (bandKP S p T) dilC T x k0) (by
      intro d hd
      rw [Set.uIoc_of_le (by norm_num)] at hd
      obtain ⟨hd1, hd2⟩ := hd
      have hd0 : 0 < d := by linarith
      have hRge : T ≤ T / d := by
        rw [le_div_iff₀ hd0]
        nlinarith
      have hR2 : T / d ≤ 2 * T := by
        rw [div_le_iff₀ hd0]
        nlinarith
      rw [Real.norm_eq_abs]
      have h := wdP_near_eval S (p + 1) (T / d) (bandKP S p T) hS0 (by linarith) hpS
        (by linarith) (rpow_dil_le S p T (T / d) hp hRge hR2 hT0) m M hm1 (by linarith)
        (by linarith) x hx0 hx1 k0
      exact h.trans (tailBd_mono (bandKP S p T) dilC T (T / d) x k0
        (bandKP_nonneg S p T hT0.le) dilC_pos hT0.le hRge hx0))
  rw [Real.norm_eq_abs] at hnorm
  calc _ ≤ tailBd (bandKP S p T) dilC T x k0 * |(1 : ℝ) - 1 / 2| := hnorm
    _ = tailBd (bandKP S p T) dilC T x k0 * (1 / 2) := by norm_num

end ThreeTen
end DirichletDivisor
