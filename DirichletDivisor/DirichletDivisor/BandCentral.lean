import DirichletDivisor.BandColumnLedger

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-- For `T ≥ 2 (2B ln N/dilC)²` the shifted kernel values `κ(R(x ± (k+1)))` (`R = T/s ≥ T`,
`0 ≤ x ≤ 1/2`) are all at most `dilK N^{-B}`: only the central term of the position-space sum
matters. -/
theorem shifted_kernel_small (T N B x s : ℝ) (k : ℕ) (hT : 1 ≤ T) (hN : 1 ≤ N) (hB : 0 ≤ B)
    (hTl : 2 * (2 * B * Real.log N / dilC) ^ 2 ≤ T) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2)
    (hs0 : 0 < s) (hs1 : s ≤ 1) :
    |dilKernel (T / s * (x + ((k : ℝ) + 1)))| ≤ dilK * N ^ (-B)
      ∧ |dilKernel (T / s * (x - ((k : ℝ) + 1)))| ≤ dilK * N ^ (-B) := by
  have hN0 : 0 < N := by linarith
  have hd := dilC_pos
  have hlog : 0 ≤ Real.log N := Real.log_nonneg hN
  have hT0 : 0 < T := by linarith
  have hu : 0 ≤ 2 * B * Real.log N / dilC := by positivity
  have hsq : (2 * B * Real.log N / dilC) ^ 2 ≤ T / 2 := by linarith
  have hsqrt : 2 * B * Real.log N / dilC ≤ Real.sqrt (T / 2) := Real.le_sqrt_of_sq_le hsq
  have hbig : B * Real.log N ≤ dilC * Real.sqrt (T / 2) := by
    have := mul_le_mul_of_nonneg_left hsqrt hd.le
    have e : dilC * (2 * B * Real.log N / dilC) = 2 * B * Real.log N := by
      field_simp
    have hBL : 0 ≤ B * Real.log N := mul_nonneg hB hlog
    linarith
  have hexp : Real.exp (-(dilC * Real.sqrt (T / 2))) ≤ N ^ (-B) := by
    rw [← exp_neg_mul_log_eq N B hN0]
    exact Real.exp_le_exp.2 (neg_le_neg hbig)
  have hdec : ∀ ξ : ℝ, T / 2 ≤ |ξ| → |dilKernel ξ| ≤ dilK * N ^ (-B) := by
    intro ξ hξ
    refine (dilKernel_decay ξ).trans (mul_le_mul_of_nonneg_left ?_ dilK_nonneg)
    refine le_trans (Real.exp_le_exp.2 (neg_le_neg ?_)) hexp
    exact mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hξ) hd.le
  have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  have hTs : T ≤ T / s := by
    rw [le_div_iff₀ hs0]; nlinarith
  constructor
  · apply hdec
    have hpos : 0 ≤ T / s * (x + ((k : ℝ) + 1)) := by positivity
    rw [abs_of_nonneg hpos]
    have : T / s * 1 ≤ T / s * (x + ((k : ℝ) + 1)) :=
      mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    linarith
  · apply hdec
    have hnp : T / s * (x - ((k : ℝ) + 1)) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)
    rw [abs_of_nonpos hnp]
    have : T / s * (1 / 2) ≤ T / s * (((k : ℝ) + 1) - x) :=
      mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    nlinarith

theorem truncLen_le_one (T N B c : ℝ) (hT : 0 < T) (hc : 0 < c)
    (hTl : (2 * B * Real.log N / c) ^ 2 ≤ T) : truncLen T N B c ≤ 1 := by
  unfold truncLen
  apply Nat.ceil_le.2
  push_cast
  rw [div_le_iff₀ hT]
  linarith

/-- **Central-term form of the near-column evaluation.**  For `T ≥ 2(2B ln N/dilC)²` the band cosine
sum is `T⁻¹ ∫_{1/2}^{1} dilKernel(T x / s) ds` up to
`T⁻¹ (dilK(3A+2)/2 + dilK) N^{-B}` (with `A = 1 + 768/(dilC/2)⁴`). Only one kernel per column. -/
theorem partWeight_near_eval_central (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2)
    (N B : ℝ) (hN : 1 ≤ N) (hB : 0 ≤ B)
    (hTl : 2 * (2 * B * Real.log N / dilC) ^ 2 ≤ T) :
    |∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - T⁻¹ * ∫ s in (1 / 2 : ℝ)..1, dilKernel (T / s * x)|
      ≤ T⁻¹ * ((dilK * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * N ^ (-B) * (1 / 2))
          + dilK * N ^ (-B)) := by
  have hT0 : 0 < T := by linarith
  have hN0 : 0 < N := by linarith
  have hTinv : 0 ≤ T⁻¹ := inv_nonneg.2 hT0.le
  have hNB : 0 ≤ N ^ (-B) := Real.rpow_nonneg hN0.le _
  have hbase := partWeight_near_eval_small T hT m M hm1 hmT hMT x hx0 hx1 N B hN hB
  have hk01 : truncLen T N B dilC ≤ 1 := truncLen_le_one T N B dilC hT0 dilC_pos (by
    have : 0 ≤ (2 * B * Real.log N / dilC) ^ 2 := sq_nonneg _
    linarith)
  have hK0int : IntervalIntegrable (fun s : ℝ => dilKernel (T / s * x)) volume (1 / 2 : ℝ) 1 := by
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
  have hkc : ∀ c : ℝ, ContinuousOn (fun s : ℝ => dilKernel (T / s * c))
      (Set.uIcc (1 / 2 : ℝ) 1) :=
    fun c => dilKernel_continuous.comp_continuousOn (hdiv.mul continuousOn_const)
  have hgint : IntervalIntegrable (fun s : ℝ => ∑ k ∈ Finset.range (truncLen T N B dilC),
      (dilKernel (T / s * (x + ((k : ℝ) + 1))) + dilKernel (T / s * (x - ((k : ℝ) + 1)))))
      volume (1 / 2 : ℝ) 1 := by
    apply ContinuousOn.intervalIntegrable
    first
      | refine continuousOn_finset_sum _ (fun k _ => ?_)
        exact (hkc _).add (hkc _)
      | refine continuousOn_finsetSum _ (fun k _ => ?_)
        exact (hkc _).add (hkc _)
  have hsplit : ∫ s in (1 / 2 : ℝ)..1,
      (dilKernel (T / s * x) + ∑ k ∈ Finset.range (truncLen T N B dilC),
        (dilKernel (T / s * (x + ((k : ℝ) + 1))) + dilKernel (T / s * (x - ((k : ℝ) + 1)))))
      = (∫ s in (1 / 2 : ℝ)..1, dilKernel (T / s * x))
        + ∫ s in (1 / 2 : ℝ)..1, ∑ k ∈ Finset.range (truncLen T N B dilC),
          (dilKernel (T / s * (x + ((k : ℝ) + 1))) + dilKernel (T / s * (x - ((k : ℝ) + 1)))) :=
    intervalIntegral.integral_add hK0int hgint
  have hgb : |∫ s in (1 / 2 : ℝ)..1, ∑ k ∈ Finset.range (truncLen T N B dilC),
      (dilKernel (T / s * (x + ((k : ℝ) + 1))) + dilKernel (T / s * (x - ((k : ℝ) + 1))))|
      ≤ dilK * N ^ (-B) := by
    have hnorm := intervalIntegral.norm_integral_le_of_norm_le_const
      (f := fun s : ℝ => ∑ k ∈ Finset.range (truncLen T N B dilC),
        (dilKernel (T / s * (x + ((k : ℝ) + 1))) + dilKernel (T / s * (x - ((k : ℝ) + 1)))))
      (a := (1 / 2 : ℝ)) (b := 1) (C := 2 * (dilK * N ^ (-B))) (by
        intro s hs
        rw [Set.uIoc_of_le (by norm_num)] at hs
        obtain ⟨hs1, hs2⟩ := hs
        have hs0 : 0 < s := by linarith
        rw [Real.norm_eq_abs]
        have hpt : ∀ k ∈ Finset.range (truncLen T N B dilC),
            |dilKernel (T / s * (x + ((k : ℝ) + 1))) + dilKernel (T / s * (x - ((k : ℝ) + 1)))|
              ≤ 2 * (dilK * N ^ (-B)) := by
          intro k _
          have h := shifted_kernel_small T N B x s k hT hN hB hTl hx0 hx1 hs0 hs2
          exact (abs_add_le _ _).trans (by linarith [h.1, h.2])
        calc |∑ k ∈ Finset.range (truncLen T N B dilC),
              (dilKernel (T / s * (x + ((k : ℝ) + 1))) + dilKernel (T / s * (x - ((k : ℝ) + 1))))|
            ≤ ∑ k ∈ Finset.range (truncLen T N B dilC),
              |dilKernel (T / s * (x + ((k : ℝ) + 1))) + dilKernel (T / s * (x - ((k : ℝ) + 1)))| :=
              Finset.abs_sum_le_sum_abs _ _
          _ ≤ ∑ k ∈ Finset.range (truncLen T N B dilC), 2 * (dilK * N ^ (-B)) :=
              Finset.sum_le_sum hpt
          _ = (truncLen T N B dilC : ℝ) * (2 * (dilK * N ^ (-B))) := by simp
          _ ≤ 2 * (dilK * N ^ (-B)) := by
              have h1 : (truncLen T N B dilC : ℝ) ≤ 1 := by exact_mod_cast hk01
              exact mul_le_of_le_one_left (by have := dilK_nonneg; positivity) h1)
    rw [Real.norm_eq_abs] at hnorm
    calc _ ≤ 2 * (dilK * N ^ (-B)) * |(1 : ℝ) - 1 / 2| := hnorm
      _ = dilK * N ^ (-B) := by norm_num; ring
  rw [hsplit] at hbase
  have hid : ∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - T⁻¹ * ∫ s in (1 / 2 : ℝ)..1, dilKernel (T / s * x)
      = (∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - T⁻¹ * ((∫ s in (1 / 2 : ℝ)..1, dilKernel (T / s * x))
          + ∫ s in (1 / 2 : ℝ)..1, ∑ k ∈ Finset.range (truncLen T N B dilC),
            (dilKernel (T / s * (x + ((k : ℝ) + 1))) + dilKernel (T / s * (x - ((k : ℝ) + 1))))))
        + T⁻¹ * ∫ s in (1 / 2 : ℝ)..1, ∑ k ∈ Finset.range (truncLen T N B dilC),
            (dilKernel (T / s * (x + ((k : ℝ) + 1))) + dilKernel (T / s * (x - ((k : ℝ) + 1)))) := by
    ring
  rw [hid]
  refine (abs_add_le _ _).trans ?_
  have h2 : |T⁻¹ * ∫ s in (1 / 2 : ℝ)..1, ∑ k ∈ Finset.range (truncLen T N B dilC),
      (dilKernel (T / s * (x + ((k : ℝ) + 1))) + dilKernel (T / s * (x - ((k : ℝ) + 1))))|
      ≤ T⁻¹ * (dilK * N ^ (-B)) := by
    rw [abs_mul, abs_of_nonneg hTinv]
    exact mul_le_mul_of_nonneg_left hgb hTinv
  have h3 := hbase
  have : T⁻¹ * (dilK * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * N ^ (-B) * (1 / 2))
      + T⁻¹ * (dilK * N ^ (-B))
      = T⁻¹ * ((dilK * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * N ^ (-B) * (1 / 2))
          + dilK * N ^ (-B)) := by ring
  linarith

end ThreeTen
end DirichletDivisor
