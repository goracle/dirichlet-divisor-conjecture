import DirichletDivisor.BandKernelTaylor
import DirichletDivisor.BandCentral

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-- Coefficients of the polynomial evaluator: `((2πi)^m / m!).re · dilMom m`. -/
noncomputable def dilCoef (m : ℕ) : ℝ :=
  (((2 * Real.pi * Complex.I) ^ m / (m.factorial : ℂ)).re) * dilMom m

/-- `∫_{1/2}^{1} s^{-m} ds`, a closed-form constant. -/
noncomputable def sInt (m : ℕ) : ℝ := ∫ s in (1 / 2 : ℝ)..1, (s⁻¹) ^ m

theorem dilTaylor_eq (n : ℕ) (ζ : ℝ) :
    dilTaylor n ζ = ∑ m ∈ Finset.range n, dilCoef m * ζ ^ m := by
  unfold dilTaylor dilCoef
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

theorem hb_of_Tl (N A T : ℝ) (hA : 0 ≤ A) (hN : 1 ≤ N)
    (hTl : 2 * (2 * A * Real.log N / dilC) ^ 2 ≤ T) :
    A * Real.log N ≤ (dilC / 2) * Real.sqrt (T / 2) := by
  have hd := dilC_pos
  have hlog : 0 ≤ Real.log N := Real.log_nonneg hN
  have hsq : (2 * A * Real.log N / dilC) ^ 2 ≤ T / 2 := by linarith
  have hs : 2 * A * Real.log N / dilC ≤ Real.sqrt (T / 2) := Real.le_sqrt_of_sq_le hsq
  have := mul_le_mul_of_nonneg_left hs (show 0 ≤ dilC / 2 by linarith)
  have e : dilC / 2 * (2 * A * Real.log N / dilC) = A * Real.log N := by field_simp
  linarith

open Classical in
/-- The fast column evaluation: a polynomial in `T x` (`x = colDist`) with the explicit
coefficients `dilCoef m · sInt m`; `0` for far columns. -/
noncomputable def colFast (T N A : ℝ) (n : ℕ) (a : ℕ) : ℝ :=
  if colDist N a < nearThreshold T N A then
    T⁻¹ * ∑ m ∈ Finset.range n, dilCoef m * (T * colDist N a) ^ m * sInt m
  else 0

theorem near_poly_integral (T x : ℝ) (n : ℕ) :
    ∫ s in (1 / 2 : ℝ)..1, dilTaylor n (T / s * x)
      = ∑ m ∈ Finset.range n, dilCoef m * (T * x) ^ m * sInt m := by
  have hne : ∀ s ∈ Set.uIcc (1 / 2 : ℝ) 1, s ≠ 0 := by
    intro s hs
    rw [Set.uIcc_of_le (by norm_num)] at hs
    have := hs.1
    intro h0
    rw [h0] at this
    norm_num at this
  have hcont : ∀ m : ℕ, ContinuousOn (fun s : ℝ => (s⁻¹) ^ m) (Set.uIcc (1 / 2 : ℝ) 1) :=
    fun m => (continuousOn_id.inv₀ hne).pow m
  have e1 : ∀ s : ℝ, s ≠ 0 → dilTaylor n (T / s * x)
      = ∑ m ∈ Finset.range n, (dilCoef m * (T * x) ^ m) * (s⁻¹) ^ m := by
    intro s hs
    rw [dilTaylor_eq]
    apply Finset.sum_congr rfl
    intro m _
    rw [show T / s * x = (T * x) * s⁻¹ by field_simp, mul_pow]
    ring
  have hcongr : ∫ s in (1 / 2 : ℝ)..1, dilTaylor n (T / s * x)
      = ∫ s in (1 / 2 : ℝ)..1, ∑ m ∈ Finset.range n, (dilCoef m * (T * x) ^ m) * (s⁻¹) ^ m := by
    apply intervalIntegral.integral_congr
    intro s hs
    exact e1 s (hne s hs)
  rw [hcongr]
  have hfs : ∫ s in (1 / 2 : ℝ)..1, ∑ m ∈ Finset.range n, (dilCoef m * (T * x) ^ m) * (s⁻¹) ^ m
      = ∑ m ∈ Finset.range n, ∫ s in (1 / 2 : ℝ)..1, (dilCoef m * (T * x) ^ m) * (s⁻¹) ^ m := by
    first
      | exact intervalIntegral.integral_finsetSum
          (fun m _ => ((continuousOn_const.mul (hcont m))).intervalIntegrable)
      | exact intervalIntegral.integral_finset_sum
          (fun m _ => ((continuousOn_const.mul (hcont m))).intervalIntegrable)
  rw [hfs]
  apply Finset.sum_congr rfl
  intro m _
  rw [intervalIntegral.integral_const_mul]
  unfold sInt
  ring

end ThreeTen
end DirichletDivisor

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory

theorem dilTaylor_continuous (n : ℕ) : Continuous (dilTaylor n) := by
  have h : dilTaylor n = fun ζ : ℝ => ∑ m ∈ Finset.range n, dilCoef m * ζ ^ m :=
    funext (dilTaylor_eq n)
  rw [h]
  first
    | exact continuous_finset_sum _ (fun m _ => continuous_const.mul (continuous_pow m))
    | exact continuous_finsetSum _ (fun m _ => continuous_const.mul (continuous_pow m))

/-- Constant of the fast column error. -/
noncomputable def fastConst : ℝ := colConst + dilK + 1

theorem fastConst_nonneg : 0 ≤ fastConst := by
  have := colConst_nonneg; have := dilK_nonneg
  unfold fastConst; linarith

/-- **Fast column error.**  For `T ≥ 2(2A ln N/dilC)²` and an `n` with `8π c₀/(n+1) ≤ 1/2` and
`2 (8π c₀)^n / n! ≤ N^{-A}` (`c₀ = (A ln N/dilC)²`), the polynomial column evaluation `colFast`
agrees with the exact band cosine sum up to `T⁻¹ · fastConst · N^{-A}`. -/
theorem column_fast_error_le (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (N A : ℝ) (hN : 1 ≤ N) (hA : 0 ≤ A)
    (hTl : 2 * (2 * A * Real.log N / dilC) ^ 2 ≤ T) (n : ℕ)
    (hn : 8 * Real.pi * (A * Real.log N / dilC) ^ 2 / ((n : ℝ) + 1) ≤ 1 / 2)
    (hTay : (8 * Real.pi * (A * Real.log N / dilC) ^ 2) ^ n / (n.factorial : ℝ) * 2 ≤ N ^ (-A))
    (a : ℕ) :
    |colSum T N m M a - colFast T N A n a| ≤ T⁻¹ * (fastConst * N ^ (-A)) := by
  classical
  have hT0 : 0 < T := by linarith
  have hN0 : 0 < N := by linarith
  have hTinv : 0 ≤ T⁻¹ := inv_nonneg.2 hT0.le
  have hNA : 0 ≤ N ^ (-A) := Real.rpow_nonneg hN0.le _
  have hb := hb_of_Tl N A T hA hN hTl
  have hz0 : 0 ≤ colDist N a := abs_nonneg _
  have hz1 : colDist N a ≤ 1 / 2 := abs_sub_round (N / (a : ℝ))
  by_cases hnear : colDist N a < nearThreshold T N A
  · have hfast : colFast T N A n a
        = T⁻¹ * ∑ m ∈ Finset.range n, dilCoef m * (T * colDist N a) ^ m * sInt m := by
      unfold colFast
      rw [if_pos hnear]
    rw [hfast, colSum_eq_dist]
    set x := colDist N a with hx
    set c0 : ℝ := (A * Real.log N / dilC) ^ 2 with hc0
    have hc00 : 0 ≤ c0 := sq_nonneg _
    have hTx : T * x < c0 := by
      unfold nearThreshold at hnear
      rw [← hc0, lt_div_iff₀ hT0] at hnear
      linarith
    have hcen := partWeight_near_eval_central T hT m M hm1 hmT hMT x hz0 hz1 N A hN hA hTl
    rw [← near_poly_integral T x n]
    have hKint : IntervalIntegrable (fun s : ℝ => dilKernel (T / s * x)) volume (1 / 2 : ℝ) 1 := by
      have h0 := near_integrand_integrable T x 0
      simpa using h0
    have hne : ∀ s ∈ Set.uIcc (1 / 2 : ℝ) 1, s ≠ 0 := by
      intro s hs
      rw [Set.uIcc_of_le (by norm_num)] at hs
      have := hs.1
      intro h0
      rw [h0] at this
      norm_num at this
    have hdiv : ContinuousOn (fun s : ℝ => T / s) (Set.uIcc (1 / 2 : ℝ) 1) :=
      continuousOn_const.div continuousOn_id hne
    have hTint : IntervalIntegrable (fun s : ℝ => dilTaylor n (T / s * x)) volume (1 / 2 : ℝ) 1 :=
      ContinuousOn.intervalIntegrable
        ((dilTaylor_continuous n).comp_continuousOn (hdiv.mul continuousOn_const))
    set Bt : ℝ := (8 * Real.pi * c0) ^ n / (n.factorial : ℝ) * 2 with hBt
    have hdiff : |(∫ s in (1 / 2 : ℝ)..1, dilKernel (T / s * x))
        - ∫ s in (1 / 2 : ℝ)..1, dilTaylor n (T / s * x)| ≤ Bt * (1 / 2) := by
      rw [← intervalIntegral.integral_sub hKint hTint]
      have hnorm := intervalIntegral.norm_integral_le_of_norm_le_const
        (f := fun s : ℝ => dilKernel (T / s * x) - dilTaylor n (T / s * x))
        (a := (1 / 2 : ℝ)) (b := 1) (C := Bt) (by
          intro s hs
          rw [Set.uIoc_of_le (by norm_num)] at hs
          obtain ⟨hs1, hs2⟩ := hs
          have hs0 : 0 < s := by linarith
          have hζ0 : 0 ≤ T / s * x := by positivity
          have hζle : T / s * x ≤ 2 * c0 := by
            have h1 : T / s ≤ 2 * T := by
              rw [div_le_iff₀ hs0]; nlinarith
            calc T / s * x ≤ 2 * T * x := mul_le_mul_of_nonneg_right h1 hz0
              _ = 2 * (T * x) := by ring
              _ ≤ 2 * c0 := by linarith
          have hζ : 4 * Real.pi * |T / s * x| / ((n : ℝ) + 1) ≤ 1 / 2 := by
            rw [abs_of_nonneg hζ0]
            have hp := Real.pi_pos
            refine le_trans (div_le_div_of_nonneg_right ?_ (by positivity)) hn
            nlinarith
          rw [Real.norm_eq_abs]
          have h := dilKernel_taylor_le n (T / s * x) hζ
          refine h.trans ?_
          rw [abs_of_nonneg hζ0]
          have hp := Real.pi_pos
          have hbase : 4 * Real.pi * (T / s * x) ≤ 8 * Real.pi * c0 := by nlinarith
          have hpow := pow_le_pow_left₀ (by positivity) hbase n
          have hfac : (0 : ℝ) < (n.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos n
          rw [hBt]
          exact mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right hpow hfac.le) (by norm_num))
      rw [Real.norm_eq_abs] at hnorm
      calc _ ≤ Bt * |(1 : ℝ) - 1 / 2| := hnorm
        _ = Bt * (1 / 2) := by norm_num
    have hBt' : Bt ≤ N ^ (-A) := hTay
    have hsum := hcen
    have hstep : |∑ n_1 ∈ Finset.Ioc m M,
          partWeight T (n_1 : ℝ) * Real.cos (2 * Real.pi * (n_1 : ℝ) * x)
          - T⁻¹ * ∫ s in (1 / 2 : ℝ)..1, dilTaylor n (T / s * x)|
        ≤ |∑ n_1 ∈ Finset.Ioc m M,
          partWeight T (n_1 : ℝ) * Real.cos (2 * Real.pi * (n_1 : ℝ) * x)
          - T⁻¹ * ∫ s in (1 / 2 : ℝ)..1, dilKernel (T / s * x)|
        + T⁻¹ * (Bt * (1 / 2)) := by
      have hsplit : ∑ n_1 ∈ Finset.Ioc m M,
          partWeight T (n_1 : ℝ) * Real.cos (2 * Real.pi * (n_1 : ℝ) * x)
          - T⁻¹ * ∫ s in (1 / 2 : ℝ)..1, dilTaylor n (T / s * x)
          = (∑ n_1 ∈ Finset.Ioc m M,
            partWeight T (n_1 : ℝ) * Real.cos (2 * Real.pi * (n_1 : ℝ) * x)
            - T⁻¹ * ∫ s in (1 / 2 : ℝ)..1, dilKernel (T / s * x))
          + T⁻¹ * ((∫ s in (1 / 2 : ℝ)..1, dilKernel (T / s * x))
            - ∫ s in (1 / 2 : ℝ)..1, dilTaylor n (T / s * x)) := by ring
      rw [hsplit]
      refine (abs_add_le _ _).trans ?_
      have h2 : |T⁻¹ * ((∫ s in (1 / 2 : ℝ)..1, dilKernel (T / s * x))
            - ∫ s in (1 / 2 : ℝ)..1, dilTaylor n (T / s * x))| ≤ T⁻¹ * (Bt * (1 / 2)) := by
        rw [abs_mul, abs_of_nonneg hTinv]
        exact mul_le_mul_of_nonneg_left hdiff hTinv
      linarith
    refine hstep.trans ?_
    have hX : dilK * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * N ^ (-A) * (1 / 2)
        ≤ colConst * N ^ (-A) := by
      have hk1 : 0 ≤ 3 * dilK * (1 + (1 + 768 / dilC ^ 4)) * (1 / 2) := by
        have := dilK_nonneg; have := dilC_pos; positivity
      unfold colConst
      nlinarith [mul_nonneg hk1 hNA]
    have hdk : dilK * N ^ (-A) ≤ dilK * N ^ (-A) := le_rfl
    unfold fastConst
    have e1 : T⁻¹ * (dilK * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * N ^ (-A) * (1 / 2)
        + dilK * N ^ (-A)) + T⁻¹ * (Bt * (1 / 2))
        = T⁻¹ * (dilK * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * N ^ (-A) * (1 / 2)
        + dilK * N ^ (-A) + Bt * (1 / 2)) := by ring
    have hcen' := hcen
    calc |∑ n_1 ∈ Finset.Ioc m M,
          partWeight T (n_1 : ℝ) * Real.cos (2 * Real.pi * (n_1 : ℝ) * x)
          - T⁻¹ * ∫ s in (1 / 2 : ℝ)..1, dilKernel (T / s * x)| + T⁻¹ * (Bt * (1 / 2))
        ≤ T⁻¹ * (dilK * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * N ^ (-A) * (1 / 2)
          + dilK * N ^ (-A)) + T⁻¹ * (Bt * (1 / 2)) := by linarith
      _ = T⁻¹ * (dilK * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * N ^ (-A) * (1 / 2)
          + dilK * N ^ (-A) + Bt * (1 / 2)) := e1
      _ ≤ T⁻¹ * ((colConst + dilK + 1) * N ^ (-A)) := by
          apply mul_le_mul_of_nonneg_left _ hTinv
          nlinarith [mul_nonneg dilK_nonneg hNA]
  · have hfast : colFast T N A n a = 0 := by
      unfold colFast
      rw [if_neg hnear]
    have hev : colEval T N A a = 0 := by
      unfold colEval
      rw [if_neg hnear]
    have h := column_error_le T hT m M hm1 hmT hMT N A hN hA hb a
    rw [hev, sub_zero] at h
    rw [hfast, sub_zero]
    refine h.trans (mul_le_mul_of_nonneg_left ?_ hTinv)
    unfold fastConst
    have := dilK_nonneg
    nlinarith [mul_nonneg this hNA]

end ThreeTen
end DirichletDivisor
