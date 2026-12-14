import DirichletDivisor.BandTaylorPick
import DirichletDivisor.BandColumnP

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-! # Fast (polynomial) column evaluation for monomial band weights

`dilWP s u = rhoBump u * (max u 1)^s`, moments `dilMomP s m`, Taylor polynomial `dilTaylorP`,
the central-term form of the near evaluation, and the fast column `colFastP` with its error. -/

noncomputable def wCap (s : ℝ) : ℝ := (2 : ℝ) ^ |s|

theorem wCap_nonneg (s : ℝ) : 0 ≤ wCap s := Real.rpow_nonneg (by norm_num) _

noncomputable def dilWP (s u : ℝ) : ℝ := rhoBump u * (max u 1) ^ s

theorem rhoBump_nonneg' (u : ℝ) : 0 ≤ rhoBump u := by
  unfold rhoBump
  have := eta_nonneg (2 * u - 3)
  linarith

theorem dilWP_continuous (s : ℝ) : Continuous (dilWP s) := by
  unfold dilWP
  have hmax : Continuous fun u : ℝ => (max u 1) ^ s := by
    apply Continuous.rpow_const (continuous_id.max continuous_const)
    intro u
    left
    exact (lt_of_lt_of_le one_pos (le_max_right u 1)).ne'
  exact rhoBump_contDiff.continuous.mul hmax

theorem dilWP_nonneg (s u : ℝ) : 0 ≤ dilWP s u := by
  unfold dilWP
  have h2 : 0 < max u 1 := lt_of_lt_of_le one_pos (le_max_right u 1)
  exact mul_nonneg (rhoBump_nonneg' u) (Real.rpow_nonneg h2.le _)

theorem dilWP_le (s u : ℝ) (hu1 : 1 ≤ u) (hu2 : u ≤ 2) :
    dilWP s u ≤ rhoBump u * wCap s := by
  unfold dilWP wCap
  rw [max_eq_left hu1]
  apply mul_le_mul_of_nonneg_left _ (rhoBump_nonneg' u)
  calc u ^ s ≤ u ^ |s| := Real.rpow_le_rpow_of_exponent_le hu1 (le_abs_self s)
    _ ≤ (2 : ℝ) ^ |s| := Real.rpow_le_rpow (by linarith) hu2 (abs_nonneg s)

theorem dilKernelP_eq_W (s ζ : ℝ) :
    dilKernelP s ζ = ∫ u in (1 : ℝ)..2, dilWP s u * Real.cos (2 * Real.pi * ζ * u) := by
  unfold dilKernelP
  apply intervalIntegral.integral_congr
  intro u hu
  rw [Set.uIcc_of_le (by norm_num)] at hu
  simp only [dilWP]
  rw [max_eq_left hu.1]

noncomputable def dilMomP (s : ℝ) (m : ℕ) : ℝ := ∫ u in (1 : ℝ)..2, dilWP s u * u ^ m

noncomputable def dilTaylorP (s : ℝ) (n : ℕ) (ζ : ℝ) : ℝ :=
  ∑ m ∈ Finset.range n,
    ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * dilMomP s m

noncomputable def dilCoefP (s : ℝ) (m : ℕ) : ℝ :=
  (((2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ)).re) * dilMomP s m

theorem dilTaylorP_eq (s : ℝ) (n : ℕ) (ζ : ℝ) :
    dilTaylorP s n ζ = ∑ m ∈ Finset.range n, dilCoefP s m * ζ ^ m := by
  unfold dilTaylorP dilCoefP
  apply Finset.sum_congr rfl
  intro m _
  have h : (2 * (Real.pi : ℂ) * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)
      = ((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)) * ((ζ ^ m : ℝ) : ℂ) := by
    push_cast
    rw [mul_pow]
    ring
  rw [h]
  have hre : (((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)) * ((ζ ^ m : ℝ) : ℂ)).re
      = ((2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ)).re * ζ ^ m := by
    first
      | exact Complex.re_mul_ofReal _ _
      | simp [Complex.mul_re]
  rw [hre]
  ring

theorem dilTaylorP_continuous (s : ℝ) (n : ℕ) : Continuous (dilTaylorP s n) := by
  have h : dilTaylorP s n = fun ζ : ℝ => ∑ m ∈ Finset.range n, dilCoefP s m * ζ ^ m :=
    funext (dilTaylorP_eq s n)
  rw [h]
  first
    | exact continuous_finset_sum _ (fun m _ => continuous_const.mul (continuous_pow m))
    | exact continuous_finsetSum _ (fun m _ => continuous_const.mul (continuous_pow m))

theorem dilKernelP_taylor_le (s : ℝ) (n : ℕ) (ζ : ℝ)
    (hζ : 4 * Real.pi * |ζ| / ((n : ℝ) + 1) ≤ 1 / 2) :
    |dilKernelP s ζ - dilTaylorP s n ζ|
      ≤ wCap s * ((4 * Real.pi * |ζ|) ^ n / (n.factorial : ℝ) * 2) := by
  set B : ℝ := (4 * Real.pi * |ζ|) ^ n / (n.factorial : ℝ) * 2 with hBdef
  have hB0 : 0 ≤ B := by rw [hBdef]; positivity
  have hcont : ∀ m : ℕ, Continuous fun u : ℝ => dilWP s u * u ^ m :=
    fun m => (dilWP_continuous s).mul (continuous_pow m)
  have hpoly : dilTaylorP s n ζ = ∫ u in (1 : ℝ)..2,
      dilWP s u * ∑ m ∈ Finset.range n,
        ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * u ^ m := by
    have e1 : ∀ u : ℝ, dilWP s u * ∑ m ∈ Finset.range n,
        ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * u ^ m
        = ∑ m ∈ Finset.range n,
          ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re
            * (dilWP s u * u ^ m) := by
      intro u
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro m _
      ring
    have hfs : ∫ u in (1 : ℝ)..2, ∑ m ∈ Finset.range n,
          ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re
            * (dilWP s u * u ^ m)
        = ∑ m ∈ Finset.range n, ∫ u in (1 : ℝ)..2,
          ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re
            * (dilWP s u * u ^ m) := by
      first
        | exact intervalIntegral.integral_finsetSum
            (fun m _ => (continuous_const.mul (hcont m)).intervalIntegrable _ _)
        | exact intervalIntegral.integral_finset_sum
            (fun m _ => (continuous_const.mul (hcont m)).intervalIntegrable _ _)
    rw [intervalIntegral.integral_congr (fun u _ => e1 u), hfs]
    unfold dilTaylorP dilMomP
    apply Finset.sum_congr rfl
    intro m _
    rw [intervalIntegral.integral_const_mul]
  have hcosint : IntervalIntegrable (fun u : ℝ => dilWP s u * Real.cos (2 * Real.pi * ζ * u))
      volume 1 2 :=
    ((dilWP_continuous s).mul (by fun_prop)).intervalIntegrable _ _
  have hpolyint : IntervalIntegrable (fun u : ℝ => dilWP s u * ∑ m ∈ Finset.range n,
        ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * u ^ m)
        volume 1 2 :=
    (by
      have hc : Continuous fun u : ℝ => ∑ m ∈ Finset.range n,
          ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * u ^ m := by
        first
          | exact continuous_finset_sum _ (fun m _ => continuous_const.mul (continuous_pow m))
          | exact continuous_finsetSum _ (fun m _ => continuous_const.mul (continuous_pow m))
      exact ((dilWP_continuous s).mul hc).intervalIntegrable _ _)
  rw [dilKernelP_eq_W, hpoly, ← intervalIntegral.integral_sub hcosint hpolyint]
  have hrho : ∫ u in (1 : ℝ)..2, rhoBump u * (wCap s * B) = wCap s * B := by
    rw [intervalIntegral.integral_mul_const, rhoBump_integral, thetaCut_eq_one 1 le_rfl,
      thetaCut_eq_zero 2 le_rfl]
    ring
  have hbd := intervalIntegral.norm_integral_le_of_norm_le (a := (1 : ℝ)) (b := 2)
    (f := fun u : ℝ => dilWP s u * Real.cos (2 * Real.pi * ζ * u)
      - dilWP s u * ∑ m ∈ Finset.range n,
        ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * u ^ m)
    (g := fun u : ℝ => rhoBump u * (wCap s * B)) (by norm_num)
    (MeasureTheory.ae_of_all _ (fun u hu => by
      obtain ⟨hu1, hu2⟩ := hu
      rw [Real.norm_eq_abs, ← mul_sub, abs_mul, abs_of_nonneg (dilWP_nonneg s u)]
      have hb := cos_sub_taylor_le n ζ u hu1.le hu2 hζ
      calc dilWP s u * |Real.cos (2 * Real.pi * ζ * u) - ∑ m ∈ Finset.range n,
              ((2 * Real.pi * Complex.I * (ζ : ℂ)) ^ m / (m.factorial : ℂ)).re * u ^ m|
          ≤ dilWP s u * B := mul_le_mul_of_nonneg_left hb (dilWP_nonneg s u)
        _ ≤ (rhoBump u * wCap s) * B :=
            mul_le_mul_of_nonneg_right (dilWP_le s u hu1.le hu2) hB0
        _ = rhoBump u * (wCap s * B) := mul_assoc _ _ _))
    (show IntervalIntegrable (fun u : ℝ => rhoBump u * (wCap s * B)) volume 1 2 from
      (rhoBump_contDiff.continuous.mul continuous_const).intervalIntegrable _ _)
  rw [hrho, Real.norm_eq_abs] at hbd
  exact hbd

/-! ## Central/shift split of the finite evaluator -/

noncomputable def centralP (s T x d : ℝ) : ℝ := (T / d) ^ (s + 1) * dilKernelP s (T / d * x)

noncomputable def shiftP (s T x : ℝ) (k0 : ℕ) (d : ℝ) : ℝ :=
  ∑ k ∈ Finset.range k0,
    ((T / d) ^ (s + 1) * dilKernelP s (T / d * (x + ((k : ℝ) + 1)))
      + (T / d) ^ (s + 1) * dilKernelP s (T / d * (x - ((k : ℝ) + 1))))

theorem nearP_eq (s T x : ℝ) (k0 : ℕ) (d : ℝ) :
    nearP s T x k0 d = centralP s T x d + shiftP s T x k0 d := rfl

theorem dil_ne_zero (d : ℝ) (hd : d ∈ Set.uIcc (1 / 2 : ℝ) 1) : d ≠ 0 := by
  rw [Set.uIcc_of_le (by norm_num)] at hd
  have := hd.1
  intro h0
  rw [h0] at this
  norm_num at this

theorem termP_contOn (s T c : ℝ) (hT : 0 < T) :
    ContinuousOn (fun d : ℝ => (T / d) ^ (s + 1) * dilKernelP s (T / d * c))
      (Set.uIcc (1 / 2 : ℝ) 1) := by
  have hdiv : ContinuousOn (fun d : ℝ => T / d) (Set.uIcc (1 / 2 : ℝ) 1) :=
    continuousOn_const.div continuousOn_id dil_ne_zero
  have hpow : ContinuousOn (fun d : ℝ => (T / d) ^ (s + 1)) (Set.uIcc (1 / 2 : ℝ) 1) :=
    hdiv.rpow_const (fun d hd => Or.inl (div_ne_zero hT.ne' (dil_ne_zero d hd)))
  exact hpow.mul ((dilKernelP_continuous s).comp_continuousOn (hdiv.mul continuousOn_const))

theorem centralP_integrable (s T x : ℝ) (hT : 0 < T) :
    IntervalIntegrable (centralP s T x) volume (1 / 2 : ℝ) 1 :=
  (termP_contOn s T x hT).intervalIntegrable

theorem shiftP_integrable (s T x : ℝ) (hT : 0 < T) (k0 : ℕ) :
    IntervalIntegrable (shiftP s T x k0) volume (1 / 2 : ℝ) 1 := by
  apply ContinuousOn.intervalIntegrable
  unfold shiftP
  first
    | refine continuousOn_finset_sum _ (fun k _ => ?_)
      exact (termP_contOn s T _ hT).add (termP_contOn s T _ hT)
    | refine continuousOn_finsetSum _ (fun k _ => ?_)
      exact (termP_contOn s T _ hT).add (termP_contOn s T _ hT)

theorem shiftedP_small (S p T N B x d : ℝ) (k : ℕ) (hS0 : 0 ≤ S) (hp : -2 ≤ p)
    (hpS : p + 1 ≤ S) (hT : 1 ≤ T) (hN : 1 ≤ N) (hB : 0 ≤ B)
    (hTl : 2 * (2 * B * Real.log N / dilC) ^ 2 ≤ T) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2)
    (hd0 : 0 < d) (hd1 : d ≤ 1) (hd2 : 1 / 2 < d) :
    |(T / d) ^ (p + 1 + 1) * dilKernelP (p + 1) (T / d * (x + ((k : ℝ) + 1)))|
        ≤ bandKP S p T * N ^ (-B)
      ∧ |(T / d) ^ (p + 1 + 1) * dilKernelP (p + 1) (T / d * (x - ((k : ℝ) + 1)))|
        ≤ bandKP S p T * N ^ (-B) := by
  have hN0 : 0 < N := by linarith
  have hdc := dilC_pos
  have hlog : 0 ≤ Real.log N := Real.log_nonneg hN
  have hT0 : 0 < T := by linarith
  have hu : 0 ≤ 2 * B * Real.log N / dilC := by positivity
  have hsq : (2 * B * Real.log N / dilC) ^ 2 ≤ T / 2 := by linarith
  have hsqrt : 2 * B * Real.log N / dilC ≤ Real.sqrt (T / 2) := Real.le_sqrt_of_sq_le hsq
  have hbig : B * Real.log N ≤ dilC * Real.sqrt (T / 2) := by
    have := mul_le_mul_of_nonneg_left hsqrt hdc.le
    have e : dilC * (2 * B * Real.log N / dilC) = 2 * B * Real.log N := by
      field_simp
    have hBL : 0 ≤ B * Real.log N := mul_nonneg hB hlog
    linarith
  have hexp : Real.exp (-(dilC * Real.sqrt (T / 2))) ≤ N ^ (-B) := by
    rw [← exp_neg_mul_log_eq N B hN0]
    exact Real.exp_le_exp.2 (neg_le_neg hbig)
  have hNB : 0 ≤ N ^ (-B) := Real.rpow_nonneg hN0.le _
  have hRge : T ≤ T / d := by
    rw [le_div_iff₀ hd0]; nlinarith
  have hRle : T / d ≤ 2 * T := by
    rw [div_le_iff₀ hd0]; nlinarith
  have hR0 : 0 < T / d := by linarith
  have hKr := rpow_dil_le S p T (T / d) hp hRge hRle hT0
  have hKr0 : 0 ≤ (T / d) ^ (p + 1 + 1) := Real.rpow_nonneg hR0.le _
  have hdec : ∀ ξ : ℝ, T / 2 ≤ |ξ| →
      |(T / d) ^ (p + 1 + 1) * dilKernelP (p + 1) ξ| ≤ bandKP S p T * N ^ (-B) := by
    intro ξ hξ
    have hd := dilKernelP_decay S (p + 1) ξ hS0 (by linarith) hpS
    have h1 : |dilKernelP (p + 1) ξ| ≤ dilKP S (p + 1) * N ^ (-B) := by
      refine hd.trans (mul_le_mul_of_nonneg_left ?_ (dilKP_nonneg _ _))
      refine le_trans (Real.exp_le_exp.2 (neg_le_neg ?_)) hexp
      exact mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hξ) hdc.le
    rw [abs_mul, abs_of_nonneg hKr0]
    calc (T / d) ^ (p + 1 + 1) * |dilKernelP (p + 1) ξ|
        ≤ (T / d) ^ (p + 1 + 1) * (dilKP S (p + 1) * N ^ (-B)) :=
          mul_le_mul_of_nonneg_left h1 hKr0
      _ = ((T / d) ^ (p + 1 + 1) * dilKP S (p + 1)) * N ^ (-B) := by ring
      _ ≤ bandKP S p T * N ^ (-B) := mul_le_mul_of_nonneg_right hKr hNB
  have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  constructor
  · apply hdec
    have hpos : 0 ≤ T / d * (x + ((k : ℝ) + 1)) := by positivity
    rw [abs_of_nonneg hpos]
    have : T / d * 1 ≤ T / d * (x + ((k : ℝ) + 1)) :=
      mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    linarith
  · apply hdec
    have hnp : T / d * (x - ((k : ℝ) + 1)) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)
    rw [abs_of_nonpos hnp]
    have : T / d * (1 / 2) ≤ T / d * (((k : ℝ) + 1) - x) :=
      mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    nlinarith

theorem partWeightP_near_eval_central (S p T : ℝ) (hS0 : 0 ≤ S) (hp : -2 ≤ p)
    (hpS : p + 1 ≤ S) (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2)
    (N B : ℝ) (hN : 1 ≤ N) (hB : 0 ≤ B)
    (hTl : 2 * (2 * B * Real.log N / dilC) ^ 2 ≤ T) :
    |∑ n ∈ Finset.Ioc m M, partWeightP p T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - T⁻¹ * ∫ d in (1 / 2 : ℝ)..1, centralP (p + 1) T x d|
      ≤ T⁻¹ * ((bandKP S p T * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * N ^ (-B) * (1 / 2))
          + bandKP S p T * N ^ (-B)) := by
  have hT0 : 0 < T := by linarith
  have hN0 : 0 < N := by linarith
  have hTinv : 0 ≤ T⁻¹ := inv_nonneg.2 hT0.le
  have hNB : 0 ≤ N ^ (-B) := Real.rpow_nonneg hN0.le _
  have hK0 := bandKP_nonneg S p T hT0.le
  have hbase := partWeightP_near_eval_small S p T hS0 hp hpS hT m M hm1 hmT hMT x hx0 hx1 N B hN hB
  have hk01 : truncLen T N B dilC ≤ 1 := truncLen_le_one T N B dilC hT0 dilC_pos (by
    have : 0 ≤ (2 * B * Real.log N / dilC) ^ 2 := sq_nonneg _
    linarith)
  have hsplit : ∫ d in (1 / 2 : ℝ)..1, nearP (p + 1) T x (truncLen T N B dilC) d
      = (∫ d in (1 / 2 : ℝ)..1, centralP (p + 1) T x d)
        + ∫ d in (1 / 2 : ℝ)..1, shiftP (p + 1) T x (truncLen T N B dilC) d :=
    intervalIntegral.integral_add (centralP_integrable _ T x hT0)
      (shiftP_integrable _ T x hT0 _)
  have hgb : |∫ d in (1 / 2 : ℝ)..1, shiftP (p + 1) T x (truncLen T N B dilC) d|
      ≤ bandKP S p T * N ^ (-B) := by
    have hnorm := intervalIntegral.norm_integral_le_of_norm_le_const
      (f := fun d : ℝ => shiftP (p + 1) T x (truncLen T N B dilC) d)
      (a := (1 / 2 : ℝ)) (b := 1) (C := 2 * (bandKP S p T * N ^ (-B))) (by
        intro d hd
        rw [Set.uIoc_of_le (by norm_num)] at hd
        obtain ⟨hd1, hd2⟩ := hd
        have hd0 : 0 < d := by linarith
        rw [Real.norm_eq_abs]
        have hpt : ∀ k ∈ Finset.range (truncLen T N B dilC),
            |(T / d) ^ (p + 1 + 1) * dilKernelP (p + 1) (T / d * (x + ((k : ℝ) + 1)))
              + (T / d) ^ (p + 1 + 1) * dilKernelP (p + 1) (T / d * (x - ((k : ℝ) + 1)))|
              ≤ 2 * (bandKP S p T * N ^ (-B)) := by
          intro k _
          have h := shiftedP_small S p T N B x d k hS0 hp hpS hT hN hB hTl hx0 hx1 hd0 hd2 hd1
          exact (abs_add_le _ _).trans (by linarith [h.1, h.2])
        unfold shiftP
        calc |∑ k ∈ Finset.range (truncLen T N B dilC),
              ((T / d) ^ (p + 1 + 1) * dilKernelP (p + 1) (T / d * (x + ((k : ℝ) + 1)))
                + (T / d) ^ (p + 1 + 1) * dilKernelP (p + 1) (T / d * (x - ((k : ℝ) + 1))))|
            ≤ ∑ k ∈ Finset.range (truncLen T N B dilC),
              |(T / d) ^ (p + 1 + 1) * dilKernelP (p + 1) (T / d * (x + ((k : ℝ) + 1)))
                + (T / d) ^ (p + 1 + 1) * dilKernelP (p + 1) (T / d * (x - ((k : ℝ) + 1)))| :=
              Finset.abs_sum_le_sum_abs _ _
          _ ≤ ∑ k ∈ Finset.range (truncLen T N B dilC), 2 * (bandKP S p T * N ^ (-B)) :=
              Finset.sum_le_sum hpt
          _ = (truncLen T N B dilC : ℝ) * (2 * (bandKP S p T * N ^ (-B))) := by simp
          _ ≤ 2 * (bandKP S p T * N ^ (-B)) := by
              have h1 : (truncLen T N B dilC : ℝ) ≤ 1 := by exact_mod_cast hk01
              exact mul_le_of_le_one_left (by positivity) h1)
    rw [Real.norm_eq_abs] at hnorm
    calc _ ≤ 2 * (bandKP S p T * N ^ (-B)) * |(1 : ℝ) - 1 / 2| := hnorm
      _ = bandKP S p T * N ^ (-B) := by norm_num; ring
  rw [hsplit] at hbase
  have hid : ∑ n ∈ Finset.Ioc m M, partWeightP p T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - T⁻¹ * ∫ d in (1 / 2 : ℝ)..1, centralP (p + 1) T x d
      = (∑ n ∈ Finset.Ioc m M, partWeightP p T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - T⁻¹ * ((∫ d in (1 / 2 : ℝ)..1, centralP (p + 1) T x d)
          + ∫ d in (1 / 2 : ℝ)..1, shiftP (p + 1) T x (truncLen T N B dilC) d))
        + T⁻¹ * ∫ d in (1 / 2 : ℝ)..1, shiftP (p + 1) T x (truncLen T N B dilC) d := by
    ring
  rw [hid]
  refine (abs_add_le _ _).trans ?_
  have h2 : |T⁻¹ * ∫ d in (1 / 2 : ℝ)..1, shiftP (p + 1) T x (truncLen T N B dilC) d|
      ≤ T⁻¹ * (bandKP S p T * N ^ (-B)) := by
    rw [abs_mul, abs_of_nonneg hTinv]
    exact mul_le_mul_of_nonneg_left hgb hTinv
  have : T⁻¹ * (bandKP S p T * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * N ^ (-B) * (1 / 2))
      + T⁻¹ * (bandKP S p T * N ^ (-B))
      = T⁻¹ * ((bandKP S p T * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * N ^ (-B) * (1 / 2))
          + bandKP S p T * N ^ (-B)) := by ring
  linarith

/-! ## The fast column -/

/-- `∫_{1/2}^{1} d^{-e} dd`, a closed-form constant. -/
noncomputable def sIntP (e : ℝ) : ℝ := ∫ d in (1 / 2 : ℝ)..1, d ^ (-e)

theorem rpow_splitP (T x d e : ℝ) (hT : 0 < T) (hd : 0 < d) (m : ℕ) :
    (T / d) ^ e * (T / d * x) ^ m = T ^ e * (T * x) ^ m * d ^ (-(e + (m : ℝ))) := by
  have h1 : d ^ (-(e + (m : ℝ))) = (d ^ e)⁻¹ * (d ^ m)⁻¹ := by
    rw [show -(e + (m : ℝ)) = -e + -(m : ℝ) by ring, Real.rpow_add hd, Real.rpow_neg hd.le e,
      Real.rpow_neg hd.le (m : ℝ), Real.rpow_natCast]
  rw [h1, Real.div_rpow hT.le hd.le, show T / d * x = (T * x) / d by ring, div_pow,
    div_eq_mul_inv, div_eq_mul_inv]
  ring

noncomputable def colFastP (p T N A : ℝ) (n : ℕ) (a : ℕ) : ℝ :=
  open Classical in
  if colDist N a < nearThreshold T N A then
    T⁻¹ * (T ^ (p + 1 + 1) * ∑ m ∈ Finset.range n,
      dilCoefP (p + 1) m * (T * colDist N a) ^ m * sIntP (p + 1 + 1 + (m : ℝ)))
  else 0

theorem near_poly_integralP (p T x : ℝ) (hT : 0 < T) (n : ℕ) :
    ∫ d in (1 / 2 : ℝ)..1, (T / d) ^ (p + 1 + 1) * dilTaylorP (p + 1) n (T / d * x)
      = T ^ (p + 1 + 1) * ∑ m ∈ Finset.range n,
          dilCoefP (p + 1) m * (T * x) ^ m * sIntP (p + 1 + 1 + (m : ℝ)) := by
  have hcont : ∀ m : ℕ, ContinuousOn (fun d : ℝ => d ^ (-(p + 1 + 1 + (m : ℝ))))
      (Set.uIcc (1 / 2 : ℝ) 1) :=
    fun m => continuousOn_id.rpow_const (fun d hd => Or.inl (dil_ne_zero d hd))
  have hpos : ∀ d ∈ Set.uIcc (1 / 2 : ℝ) 1, 0 < d := by
    intro d hd
    rw [Set.uIcc_of_le (by norm_num)] at hd
    linarith [hd.1]
  have e1 : ∀ d ∈ Set.uIcc (1 / 2 : ℝ) 1,
      (T / d) ^ (p + 1 + 1) * dilTaylorP (p + 1) n (T / d * x)
        = ∑ m ∈ Finset.range n,
          (dilCoefP (p + 1) m * T ^ (p + 1 + 1) * (T * x) ^ m)
            * d ^ (-(p + 1 + 1 + (m : ℝ))) := by
    intro d hd
    rw [dilTaylorP_eq, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro m _
    have := rpow_splitP T x d (p + 1 + 1) hT (hpos d hd) m
    calc (T / d) ^ (p + 1 + 1) * (dilCoefP (p + 1) m * (T / d * x) ^ m)
        = dilCoefP (p + 1) m * ((T / d) ^ (p + 1 + 1) * (T / d * x) ^ m) := by ring
      _ = _ := by rw [this]; ring
  rw [intervalIntegral.integral_congr e1]
  have hfs : ∫ d in (1 / 2 : ℝ)..1, ∑ m ∈ Finset.range n,
        (dilCoefP (p + 1) m * T ^ (p + 1 + 1) * (T * x) ^ m) * d ^ (-(p + 1 + 1 + (m : ℝ)))
      = ∑ m ∈ Finset.range n, ∫ d in (1 / 2 : ℝ)..1,
        (dilCoefP (p + 1) m * T ^ (p + 1 + 1) * (T * x) ^ m) * d ^ (-(p + 1 + 1 + (m : ℝ))) := by
    first
      | exact intervalIntegral.integral_finsetSum
          (fun m _ => ((continuousOn_const.mul (hcont m))).intervalIntegrable)
      | exact intervalIntegral.integral_finset_sum
          (fun m _ => ((continuousOn_const.mul (hcont m))).intervalIntegrable)
  rw [hfs, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro m _
  rw [intervalIntegral.integral_const_mul]
  unfold sIntP
  ring

theorem fastP_central_diff (S p T N A x : ℝ) (hS0 : 0 ≤ S) (hp : -2 ≤ p) (hpS : p + 1 ≤ S)
    (hT : 1 ≤ T) (hx0 : 0 ≤ x) (hN : 1 ≤ N) (hA : 0 ≤ A)
    (hTx : T * x < (A * Real.log N / dilC) ^ 2) (n : ℕ)
    (hn : 8 * Real.pi * (A * Real.log N / dilC) ^ 2 / ((n : ℝ) + 1) ≤ 1 / 2)
    (hTay : (8 * Real.pi * (A * Real.log N / dilC) ^ 2) ^ n / (n.factorial : ℝ) * 2
      ≤ N ^ (-A)) :
    |(∫ d in (1 / 2 : ℝ)..1, centralP (p + 1) T x d)
        - ∫ d in (1 / 2 : ℝ)..1, (T / d) ^ (p + 1 + 1) * dilTaylorP (p + 1) n (T / d * x)|
      ≤ ((2 * T) ^ (p + 1 + 1) * wCap (p + 1) * N ^ (-A)) * (1 / 2) := by
  have hT0 : 0 < T := by linarith
  set c0 : ℝ := (A * Real.log N / dilC) ^ 2 with hc0
  have hc00 : 0 ≤ c0 := sq_nonneg _
  have hint1 := centralP_integrable (p + 1) T x hT0
  have hne := dil_ne_zero
  have hdiv : ContinuousOn (fun d : ℝ => T / d) (Set.uIcc (1 / 2 : ℝ) 1) :=
    continuousOn_const.div continuousOn_id hne
  have hint2 : IntervalIntegrable (fun d : ℝ =>
      (T / d) ^ (p + 1 + 1) * dilTaylorP (p + 1) n (T / d * x)) volume (1 / 2 : ℝ) 1 := by
    apply ContinuousOn.intervalIntegrable
    have hpow : ContinuousOn (fun d : ℝ => (T / d) ^ (p + 1 + 1)) (Set.uIcc (1 / 2 : ℝ) 1) :=
      hdiv.rpow_const (fun d hd => Or.inl (div_ne_zero hT0.ne' (hne d hd)))
    exact hpow.mul ((dilTaylorP_continuous (p + 1) n).comp_continuousOn
      (hdiv.mul continuousOn_const))
  rw [← intervalIntegral.integral_sub hint1 hint2]
  set Bt : ℝ := (8 * Real.pi * c0) ^ n / (n.factorial : ℝ) * 2 with hBt
  have hBt0 : 0 ≤ Bt := by rw [hBt]; positivity
  have hnorm := intervalIntegral.norm_integral_le_of_norm_le_const
    (f := fun d : ℝ => centralP (p + 1) T x d
      - (T / d) ^ (p + 1 + 1) * dilTaylorP (p + 1) n (T / d * x))
    (a := (1 / 2 : ℝ)) (b := 1) (C := (2 * T) ^ (p + 1 + 1) * wCap (p + 1) * Bt) (by
      intro d hd
      rw [Set.uIoc_of_le (by norm_num)] at hd
      obtain ⟨hd1, hd2⟩ := hd
      have hd0 : 0 < d := by linarith
      have hR0 : 0 < T / d := by positivity
      have hRle : T / d ≤ 2 * T := by
        rw [div_le_iff₀ hd0]; nlinarith
      have hζ0 : 0 ≤ T / d * x := by positivity
      have hζle : T / d * x ≤ 2 * c0 := by
        calc T / d * x ≤ 2 * T * x := mul_le_mul_of_nonneg_right hRle hx0
          _ = 2 * (T * x) := by ring
          _ ≤ 2 * c0 := by linarith
      have hζ : 4 * Real.pi * |T / d * x| / ((n : ℝ) + 1) ≤ 1 / 2 := by
        rw [abs_of_nonneg hζ0]
        have hp := Real.pi_pos
        refine le_trans (div_le_div_of_nonneg_right ?_ (by positivity)) hn
        nlinarith
      rw [Real.norm_eq_abs]
      have h := dilKernelP_taylor_le (p + 1) n (T / d * x) hζ
      have hRp : 0 ≤ (T / d) ^ (p + 1 + 1) := Real.rpow_nonneg hR0.le _
      have hRb : (T / d) ^ (p + 1 + 1) ≤ (2 * T) ^ (p + 1 + 1) :=
        Real.rpow_le_rpow hR0.le hRle (by linarith)
      have hdiff : centralP (p + 1) T x d
          - (T / d) ^ (p + 1 + 1) * dilTaylorP (p + 1) n (T / d * x)
          = (T / d) ^ (p + 1 + 1) * (dilKernelP (p + 1) (T / d * x)
            - dilTaylorP (p + 1) n (T / d * x)) := by
        unfold centralP; ring
      rw [hdiff, abs_mul, abs_of_nonneg hRp]
      have hp := Real.pi_pos
      have hbase : 4 * Real.pi * |T / d * x| ≤ 8 * Real.pi * c0 := by
        rw [abs_of_nonneg hζ0]; nlinarith
      have hpow := pow_le_pow_left₀ (by positivity) hbase n
      have hfac : (0 : ℝ) < (n.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos n
      have hTb : (4 * Real.pi * |T / d * x|) ^ n / (n.factorial : ℝ) * 2 ≤ Bt := by
        rw [hBt]
        exact mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right hpow hfac.le) (by norm_num)
      have hw := wCap_nonneg (p + 1)
      calc (T / d) ^ (p + 1 + 1) * |dilKernelP (p + 1) (T / d * x)
            - dilTaylorP (p + 1) n (T / d * x)|
          ≤ (2 * T) ^ (p + 1 + 1) * (wCap (p + 1) * Bt) := by
            apply mul_le_mul hRb _ (abs_nonneg _) (Real.rpow_nonneg (by linarith) _)
            exact h.trans (mul_le_mul_of_nonneg_left hTb hw)
        _ = (2 * T) ^ (p + 1 + 1) * wCap (p + 1) * Bt := by ring)
  rw [Real.norm_eq_abs] at hnorm
  have hw := wCap_nonneg (p + 1)
  have h2T : 0 ≤ (2 * T) ^ (p + 1 + 1) := Real.rpow_nonneg (by linarith) _
  calc _ ≤ (2 * T) ^ (p + 1 + 1) * wCap (p + 1) * Bt * |(1 : ℝ) - 1 / 2| := hnorm
    _ = (2 * T) ^ (p + 1 + 1) * wCap (p + 1) * Bt * (1 / 2) := by norm_num
    _ ≤ ((2 * T) ^ (p + 1 + 1) * wCap (p + 1) * N ^ (-A)) * (1 / 2) := by
        have := mul_le_mul_of_nonneg_left hTay (mul_nonneg h2T hw)
        nlinarith

noncomputable def fastConstP (S p T : ℝ) : ℝ :=
  colConstP S p T + bandKP S p T + (2 * T) ^ (p + 1 + 1) * wCap (p + 1) + 1

theorem fastConstP_nonneg (S p T : ℝ) (hT : 0 ≤ T) : 0 ≤ fastConstP S p T := by
  have h1 := colConstP_nonneg S p T hT
  have h2 := bandKP_nonneg S p T hT
  have h3 : 0 ≤ (2 * T) ^ (p + 1 + 1) * wCap (p + 1) :=
    mul_nonneg (Real.rpow_nonneg (by linarith) _) (wCap_nonneg _)
  unfold fastConstP; linarith

/-- **Fast column error for monomial weights.**  The polynomial evaluation `colFastP` agrees with
the exact band cosine sum up to `T⁻¹ · fastConstP · N^{-A}`. -/
theorem column_fast_errorP_le (S p T : ℝ) (hS0 : 0 ≤ S) (hp : -2 ≤ p) (hpS : p + 1 ≤ S)
    (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (N A : ℝ) (hN : 1 ≤ N) (hA : 0 ≤ A)
    (hTl : 2 * (2 * A * Real.log N / dilC) ^ 2 ≤ T) (n : ℕ)
    (hn : 8 * Real.pi * (A * Real.log N / dilC) ^ 2 / ((n : ℝ) + 1) ≤ 1 / 2)
    (hTay : (8 * Real.pi * (A * Real.log N / dilC) ^ 2) ^ n / (n.factorial : ℝ) * 2 ≤ N ^ (-A))
    (a : ℕ) :
    |colSumP p T N m M a - colFastP p T N A n a| ≤ T⁻¹ * (fastConstP S p T * N ^ (-A)) := by
  classical
  have hT0 : 0 < T := by linarith
  have hN0 : 0 < N := by linarith
  have hTinv : 0 ≤ T⁻¹ := inv_nonneg.2 hT0.le
  have hNA : 0 ≤ N ^ (-A) := Real.rpow_nonneg hN0.le _
  have hb := hb_of_Tl N A T hA hN hTl
  have hz0 : 0 ≤ colDist N a := abs_nonneg _
  have hz1 : colDist N a ≤ 1 / 2 := abs_sub_round (N / (a : ℝ))
  have hK0 := bandKP_nonneg S p T hT0.le
  have h2T : 0 ≤ (2 * T) ^ (p + 1 + 1) := Real.rpow_nonneg (by linarith) _
  have hw := wCap_nonneg (p + 1)
  have hcc := colConstP_nonneg S p T hT0.le
  by_cases hnear : colDist N a < nearThreshold T N A
  · have hfast : colFastP p T N A n a
        = T⁻¹ * (T ^ (p + 1 + 1) * ∑ m ∈ Finset.range n,
          dilCoefP (p + 1) m * (T * colDist N a) ^ m * sIntP (p + 1 + 1 + (m : ℝ))) := by
      unfold colFastP
      rw [if_pos hnear]
    rw [hfast, ← near_poly_integralP p T (colDist N a) hT0 n, colSumP_eq_dist]
    set x := colDist N a with hx
    have hTx : T * x < (A * Real.log N / dilC) ^ 2 := by
      unfold nearThreshold at hnear
      rw [lt_div_iff₀ hT0] at hnear
      linarith
    have hcen := partWeightP_near_eval_central S p T hS0 hp hpS hT m M hm1 hmT hMT x hz0 hz1
      N A hN hA hTl
    have hdiff := fastP_central_diff S p T N A x hS0 hp hpS hT hz0 hN hA hTx n hn hTay
    have hsplit : ∑ n_1 ∈ Finset.Ioc m M,
          partWeightP p T (n_1 : ℝ) * Real.cos (2 * Real.pi * (n_1 : ℝ) * x)
          - T⁻¹ * ∫ d in (1 / 2 : ℝ)..1,
            (T / d) ^ (p + 1 + 1) * dilTaylorP (p + 1) n (T / d * x)
        = (∑ n_1 ∈ Finset.Ioc m M,
            partWeightP p T (n_1 : ℝ) * Real.cos (2 * Real.pi * (n_1 : ℝ) * x)
            - T⁻¹ * ∫ d in (1 / 2 : ℝ)..1, centralP (p + 1) T x d)
          + T⁻¹ * ((∫ d in (1 / 2 : ℝ)..1, centralP (p + 1) T x d)
            - ∫ d in (1 / 2 : ℝ)..1,
              (T / d) ^ (p + 1 + 1) * dilTaylorP (p + 1) n (T / d * x)) := by ring
    rw [hsplit]
    refine (abs_add_le _ _).trans ?_
    have h2 : |T⁻¹ * ((∫ d in (1 / 2 : ℝ)..1, centralP (p + 1) T x d)
          - ∫ d in (1 / 2 : ℝ)..1,
            (T / d) ^ (p + 1 + 1) * dilTaylorP (p + 1) n (T / d * x))|
        ≤ T⁻¹ * (((2 * T) ^ (p + 1 + 1) * wCap (p + 1) * N ^ (-A)) * (1 / 2)) := by
      rw [abs_mul, abs_of_nonneg hTinv]
      exact mul_le_mul_of_nonneg_left hdiff hTinv
    have hX : (bandKP S p T * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * N ^ (-A) * (1 / 2))
          + bandKP S p T * N ^ (-A)
          + ((2 * T) ^ (p + 1 + 1) * wCap (p + 1) * N ^ (-A)) * (1 / 2)
        ≤ fastConstP S p T * N ^ (-A) := by
      have hk1 : 0 ≤ 3 * bandKP S p T * (1 + (1 + 768 / dilC ^ 4)) * (1 / 2) := by
        have := dilC_pos; positivity
      have hprod : 0 ≤ (2 * T) ^ (p + 1 + 1) * wCap (p + 1) := mul_nonneg h2T hw
      unfold fastConstP colConstP
      nlinarith [mul_nonneg hk1 hNA, mul_nonneg hK0 hNA, mul_nonneg hprod hNA, hNA]
    have hX' := mul_le_mul_of_nonneg_left hX hTinv
    nlinarith [hcen, h2, hX']
  · have hfast : colFastP p T N A n a = 0 := by
      unfold colFastP
      rw [if_neg hnear]
    have hev : colEvalP p T N A a = 0 := by
      unfold colEvalP
      rw [if_neg hnear]
    have h := column_errorP_le S p T hS0 hp hpS hT m M hm1 hmT hMT N A hN hA hb a
    rw [hev, sub_zero] at h
    rw [hfast, sub_zero]
    refine h.trans (mul_le_mul_of_nonneg_left ?_ hTinv)
    have hprod : 0 ≤ (2 * T) ^ (p + 1 + 1) * wCap (p + 1) := mul_nonneg h2T hw
    unfold fastConstP
    nlinarith [mul_nonneg hK0 hNA, mul_nonneg hprod hNA, hNA]

end ThreeTen
end DirichletDivisor
