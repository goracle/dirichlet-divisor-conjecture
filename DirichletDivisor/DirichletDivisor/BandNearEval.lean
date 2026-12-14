import DirichletDivisor.BandPartAvg
import DirichletDivisor.BandTailShift

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-! # Exact near-column evaluation of a band, with an explicit truncation error

For `0 ≤ x ≤ 1/2`, the cosine sum of one dilated bump equals the *finite* position-space sum
`κ(R x) + Σ_{k<k0} (κ(R(x+k+1)) + κ(R(x-k-1)))` up to `tailBd`, which is small once
`√(R k0)` is a multiple of `ln N`.  Averaging over the dilations gives the same for the band
weight `partWeight T`. -/

theorem wd_near_eval (R : ℝ) (hR : 1 ≤ R) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmR : (m : ℝ) ≤ R) (hMR : 2 * R ≤ (M : ℝ)) (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2)
    (k0 : ℕ) :
    |∑ n ∈ Finset.Ioc m M, wd R (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - (dilKernel (R * x)
            + ∑ k ∈ Finset.range k0,
                (dilKernel (R * (x + ((k : ℝ) + 1))) + dilKernel (R * (x - ((k : ℝ) + 1)))))|
      ≤ tailBd dilK dilC R x k0 := by
  have hR0 : 0 < R := by linarith
  have hS := poisson_wd R hR0 m M hm1 hmR hMR x
  have h2 := (hasSum_nat_add_iff'
    (f := fun k : ℕ => dilKernel (R * (x + ((k : ℝ) + 1))) + dilKernel (R * (x - ((k : ℝ) + 1))))
    k0).mpr hS
  have hrw : ∑ n ∈ Finset.Ioc m M, wd R (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - (dilKernel (R * x)
            + ∑ k ∈ Finset.range k0,
                (dilKernel (R * (x + ((k : ℝ) + 1))) + dilKernel (R * (x - ((k : ℝ) + 1)))))
      = (∑ n ∈ Finset.Ioc m M, wd R (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
          - dilKernel (R * x))
        - ∑ k ∈ Finset.range k0,
            (dilKernel (R * (x + ((k : ℝ) + 1))) + dilKernel (R * (x - ((k : ℝ) + 1)))) := by
    ring
  rw [hrw]
  have hb : ∀ n : ℕ,
      |∑ k ∈ Finset.range n,
        (dilKernel (R * (x + (((k + k0 : ℕ) : ℝ) + 1)))
          + dilKernel (R * (x - (((k + k0 : ℕ) : ℝ) + 1))))|
        ≤ tailBd dilK dilC R x k0 := by
    intro n
    have hp := plus_tail_shift dilK dilC R x dilKernel dilKernel_decay dilK_nonneg dilC_pos hR hx0
      k0 n
    have hm := minus_tail_shift dilK dilC R x dilKernel dilKernel_decay dilK_nonneg dilC_pos hR
      hx0 hx1 k0 n
    have eA : ∀ k : ℕ, dilKernel (R * (x + (((k + k0 : ℕ) : ℝ) + 1)))
        = dilKernel (R * (x + (k0 : ℝ) + ((k : ℝ) + 1))) := by
      intro k
      congr 2
      push_cast
      ring
    have eB : ∀ k : ℕ, dilKernel (R * (x - (((k + k0 : ℕ) : ℝ) + 1)))
        = dilKernel (R * (x - (k0 : ℝ) - ((k : ℝ) + 1))) := by
      intro k
      congr 2
      push_cast
      ring
    calc |∑ k ∈ Finset.range n,
          (dilKernel (R * (x + (((k + k0 : ℕ) : ℝ) + 1)))
            + dilKernel (R * (x - (((k + k0 : ℕ) : ℝ) + 1))))|
        ≤ ∑ k ∈ Finset.range n,
          |dilKernel (R * (x + (((k + k0 : ℕ) : ℝ) + 1)))
            + dilKernel (R * (x - (((k + k0 : ℕ) : ℝ) + 1)))| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ k ∈ Finset.range n,
          (|dilKernel (R * (x + (k0 : ℝ) + ((k : ℝ) + 1)))|
            + |dilKernel (R * (x - (k0 : ℝ) - ((k : ℝ) + 1)))|) := by
          apply Finset.sum_le_sum
          intro k _
          rw [eA k, eB k]
          exact abs_add_le _ _
      _ = ∑ k ∈ Finset.range n, |dilKernel (R * (x + (k0 : ℝ) + ((k : ℝ) + 1)))|
          + ∑ k ∈ Finset.range n, |dilKernel (R * (x - (k0 : ℝ) - ((k : ℝ) + 1)))| :=
          Finset.sum_add_distrib
      _ ≤ tailBd dilK dilC R x k0 := by
          unfold tailBd
          linarith
  exact le_of_tendsto' h2.tendsto_sum_nat.abs (fun n => hb n)

theorem tailBd_mono (K c T R x : ℝ) (k0 : ℕ) (hK : 0 ≤ K) (hc : 0 < c) (hT : 0 ≤ T)
    (hTR : T ≤ R) (hx : 0 ≤ x) :
    tailBd K c R x k0 ≤ tailBd K c T x k0 := by
  have hA : 0 ≤ 1 + 768 / (c / 2) ^ 4 := by positivity
  have hc2 : 0 ≤ c / 2 := by linarith
  have hc4 : 0 ≤ c / 2 / 2 := by linarith
  have e1 := exp_sqrt_anti (c / 2) (T * (k0 : ℝ)) (R * (k0 : ℝ)) hc2
    (mul_le_mul_of_nonneg_right hTR (Nat.cast_nonneg k0))
  have e2 := exp_sqrt_anti (c / 2 / 2) T R hc4 hTR
  have e3 := exp_sqrt_anti (c / 2) (T * x) (R * x) hc2 (mul_le_mul_of_nonneg_right hTR hx)
  have e4 := exp_sqrt_anti (c / 2 / 2) (T / 2) (R / 2) hc4 (by linarith)
  unfold tailBd
  have p1 : 0 ≤ Real.exp (-((c / 2 / 2) * Real.sqrt R)) * (1 + 768 / (c / 2) ^ 4) :=
    mul_nonneg (Real.exp_pos _).le hA
  have p2 : 0 ≤ K * Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ)))) :=
    mul_nonneg hK (Real.exp_pos _).le
  have p3 : 0 ≤ Real.exp (-((c / 2) * Real.sqrt (R * x)))
      + Real.exp (-((c / 2 / 2) * Real.sqrt (R / 2))) * (1 + 768 / (c / 2) ^ 4) :=
    add_nonneg (Real.exp_pos _).le (mul_nonneg (Real.exp_pos _).le hA)
  have p4 : 0 ≤ 2 * K * Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ)))) :=
    mul_nonneg (by linarith) (Real.exp_pos _).le
  have t1 : K * Real.exp (-((c / 2) * Real.sqrt (R * (k0 : ℝ))))
        * (Real.exp (-((c / 2 / 2) * Real.sqrt R)) * (1 + 768 / (c / 2) ^ 4))
      ≤ K * Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ))))
        * (Real.exp (-((c / 2 / 2) * Real.sqrt T)) * (1 + 768 / (c / 2) ^ 4)) :=
    mul_le_mul (mul_le_mul_of_nonneg_left e1 hK)
      (mul_le_mul_of_nonneg_right e2 hA) p1 p2
  have t2 : 2 * K * Real.exp (-((c / 2) * Real.sqrt (R * (k0 : ℝ))))
        * (Real.exp (-((c / 2) * Real.sqrt (R * x)))
          + Real.exp (-((c / 2 / 2) * Real.sqrt (R / 2))) * (1 + 768 / (c / 2) ^ 4))
      ≤ 2 * K * Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ))))
        * (Real.exp (-((c / 2) * Real.sqrt (T * x)))
          + Real.exp (-((c / 2 / 2) * Real.sqrt (T / 2))) * (1 + 768 / (c / 2) ^ 4)) :=
    mul_le_mul (mul_le_mul_of_nonneg_left e1 (by linarith))
      (add_le_add e3 (mul_le_mul_of_nonneg_right e4 hA)) p3 p4
  linarith

/-- The band cosine sum equals `T⁻¹ ∫_{1/2}^{1}` of the dilated-bump sums. -/
theorem partWeight_cos_sum_eq_avg (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (x : ℝ) :
    ∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
      = T⁻¹ * ∫ s in (1 / 2 : ℝ)..1, ∑ n ∈ Finset.Ioc m M,
          wd (T / s) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x) := by
  have hT0 : 0 < T := by linarith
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
  rw [partWeight_eq_avg T hT0 n hnpos, mul_assoc, ← intervalIntegral.integral_mul_const]

/-- **Near-column evaluation of a band.**  For `0 ≤ x ≤ 1/2`, the band cosine sum is the
`s`-average of a finite position-space sum, with error `T⁻¹ · tailBd(T,x,k0)/2`.  (The integrand
of the finite sum is assumed interval integrable; it is continuous in `s`.) -/
theorem partWeight_near_eval (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2)
    (k0 : ℕ)
    (hint : IntervalIntegrable
      (fun s : ℝ => dilKernel (T / s * x)
        + ∑ k ∈ Finset.range k0,
            (dilKernel (T / s * (x + ((k : ℝ) + 1))) + dilKernel (T / s * (x - ((k : ℝ) + 1)))))
      volume (1 / 2 : ℝ) 1) :
    |∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - T⁻¹ * ∫ s in (1 / 2 : ℝ)..1,
            (dilKernel (T / s * x)
              + ∑ k ∈ Finset.range k0,
                  (dilKernel (T / s * (x + ((k : ℝ) + 1)))
                    + dilKernel (T / s * (x - ((k : ℝ) + 1)))))|
      ≤ T⁻¹ * (tailBd dilK dilC T x k0 * (1 / 2)) := by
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
  have hFint : IntervalIntegrable (fun s : ℝ => ∑ n ∈ Finset.Ioc m M,
      wd (T / s) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)) volume (1 / 2 : ℝ) 1 :=
    (by
      first
        | exact (continuous_finset_sum _ (fun n _ => hcont n)).intervalIntegrable _ _
        | exact (continuous_finsetSum _ (fun n _ => hcont n)).intervalIntegrable _ _)
  rw [partWeight_cos_sum_eq_avg T hT m M x, ← mul_sub, abs_mul, abs_of_nonneg hTinv,
    ← intervalIntegral.integral_sub hFint hint]
  apply mul_le_mul_of_nonneg_left _ hTinv
  have hnorm := intervalIntegral.norm_integral_le_of_norm_le_const
    (f := fun s : ℝ => (∑ n ∈ Finset.Ioc m M,
        wd (T / s) (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x))
      - (dilKernel (T / s * x)
        + ∑ k ∈ Finset.range k0,
            (dilKernel (T / s * (x + ((k : ℝ) + 1))) + dilKernel (T / s * (x - ((k : ℝ) + 1))))))
    (a := (1 / 2 : ℝ)) (b := 1) (C := tailBd dilK dilC T x k0) (by
      intro s hs
      rw [Set.uIoc_of_le (by norm_num)] at hs
      obtain ⟨hs1, hs2⟩ := hs
      have hs0 : 0 < s := by linarith
      have hRge : T ≤ T / s := by
        rw [le_div_iff₀ hs0]
        nlinarith
      have hR2 : T / s ≤ 2 * T := by
        rw [div_le_iff₀ hs0]
        nlinarith
      rw [Real.norm_eq_abs]
      have h := wd_near_eval (T / s) (by linarith) m M hm1 (by linarith) (by linarith) x hx0 hx1 k0
      exact h.trans (tailBd_mono dilK dilC T (T / s) x k0 dilK_nonneg dilC_pos hT0.le hRge hx0))
  rw [Real.norm_eq_abs] at hnorm
  calc _ ≤ tailBd dilK dilC T x k0 * |(1 : ℝ) - 1 / 2| := hnorm
    _ = tailBd dilK dilC T x k0 * (1 / 2) := by norm_num

end ThreeTen
end DirichletDivisor
