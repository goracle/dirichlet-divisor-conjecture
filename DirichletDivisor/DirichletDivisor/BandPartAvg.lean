module

public import DirichletDivisor.BandPartitionSmooth
public import DirichletDivisor.BandDilateWeight

@[expose] public section
set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-! # The partition band as an average of dilated bumps, and its cosine-sum bound

`partWeight T n = T⁻¹ ∫_{1/2}^{1} wd (T/s) n ds`, so `∑_n partWeight T n cos(2π n x)` is
`T⁻¹ ∫_{1/2}^{1}` of the dilated-bump sums.  Each of those is bounded by the per-bump dual-tail
estimate (uniformly in `s`, since `T/s ∈ [T, 2T]`), giving an exponentially small bound for the
whole band when `0 ≤ x ≤ 1/2`. -/

theorem rhoBump_integral (a b : ℝ) :
    ∫ u in a..b, rhoBump u = thetaCut a - thetaCut b := by
  have h1 := intervalIntegral.integral_comp_mul_add (f := eta) (a := a) (b := b) (c := 2)
    two_ne_zero (-3 : ℝ)
  have hpt : ∫ u in a..b, rhoBump u = 2 * ∫ u in a..b, eta (2 * u + -3) := by
    rw [← intervalIntegral.integral_const_mul]
    apply intervalIntegral.integral_congr
    intro u _
    simp only [rhoBump]
    ring_nf
  rw [hpt, h1, smul_eq_mul]
  have hadd := intervalIntegral.integral_add_adjacent_intervals
    (eta_intervalIntegrable (2 * a - 3) (2 * b - 3)) (eta_intervalIntegrable (2 * b - 3) 1)
  unfold thetaCut
  have e1 : (2 : ℝ) * a + -3 = 2 * a - 3 := by ring
  have e2 : (2 : ℝ) * b + -3 = 2 * b - 3 := by ring
  rw [e1, e2]
  linarith

theorem wd_div_eq (T s n : ℝ) : wd (T / s) n = rhoBump (n * s / T) * n ^ (-1 : ℝ) := by
  unfold wd
  rw [div_div_eq_mul_div]

theorem partWeight_eq_avg (T : ℝ) (hT : 0 < T) (n : ℝ) (hn : 0 < n) :
    partWeight T n = T⁻¹ * ∫ s in (1 / 2 : ℝ)..1, wd (T / s) n := by
  have hc : 0 < n / T := div_pos hn hT
  have hpt : ∫ s in (1 / 2 : ℝ)..1, wd (T / s) n
      = n ^ (-1 : ℝ) * ∫ s in (1 / 2 : ℝ)..1, rhoBump (n / T * s) := by
    rw [← intervalIntegral.integral_const_mul]
    apply intervalIntegral.integral_congr
    intro s _
    show wd (T / s) n = n ^ (-1 : ℝ) * rhoBump (n / T * s)
    rw [wd_div_eq]
    have : n * s / T = n / T * s := by ring
    rw [this]
    ring
  have hcomp := intervalIntegral.integral_comp_mul_left (f := rhoBump) (a := (1 / 2 : ℝ))
    (b := 1) (c := n / T) hc.ne'
  rw [smul_eq_mul, rhoBump_integral] at hcomp
  rw [hpt, hcomp]
  have e1 : n / T * (1 / 2 : ℝ) = n / T / 2 := by ring
  have e2 : n / T * (1 : ℝ) = n / T := by ring
  rw [e1, e2]
  have hneg : n ^ (-1 : ℝ) = n⁻¹ := Real.rpow_neg_one n
  have hneg2 : n ^ (-2 : ℝ) = (n ^ 2)⁻¹ := by
    rw [Real.rpow_neg hn.le, show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
  unfold partWeight thetaBand
  rw [hneg, hneg2]
  field_simp

theorem exp_sqrt_anti (c a b : ℝ) (hc : 0 ≤ c) (hab : a ≤ b) :
    Real.exp (-(c * Real.sqrt b)) ≤ Real.exp (-(c * Real.sqrt a)) :=
  Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hab) hc))

/-- The uniform bound for one dilated bump, in terms of `T` (using `T/s ≥ T`). -/
noncomputable def partBandBound (T x : ℝ) : ℝ :=
  dilK * Real.exp (-(dilC * Real.sqrt (T * x)))
    + dilK * (Real.exp (-((dilC / 2) * Real.sqrt T)) * (1 + 768 / dilC ^ 4))
    + 2 * dilK * (Real.exp (-(dilC * Real.sqrt (T * x)))
        + Real.exp (-((dilC / 2) * Real.sqrt (T / 2))) * (1 + 768 / dilC ^ 4))

theorem dilated_sum_le (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m) (hmT : (m : ℝ) ≤ T)
    (hMT : 4 * T ≤ (M : ℝ)) (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2) (s : ℝ)
    (hs1 : 1 / 2 < s) (hs2 : s ≤ 1) :
    |∑ n ∈ Finset.Ioc m M, wd (T / s) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)|
      ≤ partBandBound T x := by
  have hT0 : 0 < T := by linarith
  have hs0 : 0 < s := by linarith
  have hRge : T ≤ T / s := by
    rw [le_div_iff₀ hs0]; nlinarith
  have hRle : T / s ≤ 2 * T := by
    rw [div_le_iff₀ hs0]; nlinarith
  have hR1 : 1 ≤ T / s := le_trans hT hRge
  have hkey := wd_cos_sum_sub_central_le (T / s) hR1 m M hm1 (hmT.trans hRge)
    (by linarith) x hx0 hx1
  have hker := dilKernel_decay (T / s * x)
  have hRx : 0 ≤ T / s * x := by positivity
  rw [abs_of_nonneg hRx] at hker
  have hxT : T * x ≤ T / s * x := mul_le_mul_of_nonneg_right hRge hx0
  have hc1 : (0 : ℝ) ≤ dilC := dilC_pos.le
  have hK1 : 0 ≤ 1 + 768 / dilC ^ 4 := by have := dilC_pos; positivity
  have hdk := dilK_nonneg
  have e1 := exp_sqrt_anti dilC (T * x) (T / s * x) hc1 hxT
  have e2 := exp_sqrt_anti (dilC / 2) T (T / s) (by linarith) hRge
  have e3 := exp_sqrt_anti (dilC / 2) (T / 2) ((T / s) / 2) (by linarith)
    (by linarith)
  have e4 := exp_sqrt_anti dilC (T * x) (T / s * x) hc1 hxT
  have hP1 : dilK * (Real.exp (-((dilC / 2) * Real.sqrt (T / s))) * (1 + 768 / dilC ^ 4))
      ≤ dilK * (Real.exp (-((dilC / 2) * Real.sqrt T)) * (1 + 768 / dilC ^ 4)) :=
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right e2 hK1) hdk
  have hP2 : 2 * dilK * (Real.exp (-(dilC * Real.sqrt (T / s * x)))
        + Real.exp (-((dilC / 2) * Real.sqrt ((T / s) / 2))) * (1 + 768 / dilC ^ 4))
      ≤ 2 * dilK * (Real.exp (-(dilC * Real.sqrt (T * x)))
        + Real.exp (-((dilC / 2) * Real.sqrt (T / 2))) * (1 + 768 / dilC ^ 4)) :=
    mul_le_mul_of_nonneg_left (add_le_add e1 (mul_le_mul_of_nonneg_right e3 hK1))
      (by positivity)
  have hKer : |dilKernel (T / s * x)| ≤ dilK * Real.exp (-(dilC * Real.sqrt (T * x))) :=
    hker.trans (mul_le_mul_of_nonneg_left e4 hdk)
  have habs := abs_sub_abs_le_abs_sub
    (∑ n ∈ Finset.Ioc m M, wd (T / s) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x))
    (dilKernel (T / s * x))
  unfold partBandBound
  linarith

theorem partWeight_cos_sum_le (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2) :
    |∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)|
      ≤ T⁻¹ * (partBandBound T x * (1 / 2)) := by
  have hT0 : 0 < T := by linarith
  have hTinv : 0 ≤ T⁻¹ := inv_nonneg.2 hT0.le
  have hcont : ∀ n : ℕ, Continuous fun s : ℝ =>
      wd (T / s) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x) := by
    intro n
    have : (fun s : ℝ => wd (T / s) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x))
        = fun s : ℝ => rhoBump ((n : ℝ) * s / T) * (n : ℝ) ^ (-1 : ℝ) *
          Real.cos (2 * Real.pi * (n : ℝ) * x) := by
      funext s
      rw [wd_div_eq]
    rw [this]
    exact ((rhoBump_contDiff.continuous.comp (by fun_prop)).mul continuous_const).mul
      continuous_const
  have hid : ∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
      = T⁻¹ * ∫ s in (1 / 2 : ℝ)..1, ∑ n ∈ Finset.Ioc m M,
          wd (T / s) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x) := by
    have hfs : ∫ s in (1 / 2 : ℝ)..1, ∑ n ∈ Finset.Ioc m M,
          wd (T / s) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        = ∑ n ∈ Finset.Ioc m M, ∫ s in (1 / 2 : ℝ)..1,
          wd (T / s) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x) := by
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
    rw [partWeight_eq_avg T hT0 n hnpos, mul_assoc,
      ← intervalIntegral.integral_mul_const]
  rw [hid, abs_mul, abs_of_nonneg hTinv]
  apply mul_le_mul_of_nonneg_left _ hTinv
  have hnorm := intervalIntegral.norm_integral_le_of_norm_le_const
    (f := fun s : ℝ => ∑ n ∈ Finset.Ioc m M,
      wd (T / s) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x))
    (a := (1 / 2 : ℝ)) (b := 1) (C := partBandBound T x) (by
      intro s hs
      rw [Set.uIoc_of_le (by norm_num)] at hs
      rw [Real.norm_eq_abs]
      exact dilated_sum_le T hT m M hm1 hmT hMT x hx0 hx1 s hs.1 hs.2)
  rw [Real.norm_eq_abs] at hnorm
  calc _ ≤ partBandBound T x * |(1 : ℝ) - 1 / 2| := hnorm
    _ = partBandBound T x * (1 / 2) := by norm_num

end ThreeTen
end DirichletDivisor
