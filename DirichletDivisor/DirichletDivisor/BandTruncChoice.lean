import DirichletDivisor.BandNearContinuity
import DirichletDivisor.BandFarTotal

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- `tailBd ≤ K (3A+2) exp(-(c/2) √(T k0))` with `A = 1 + 768/(c/2)^4` (all other exponentials
are at most `1`). -/
theorem tailBd_le (K c T x : ℝ) (k0 : ℕ) (hK : 0 ≤ K) (hc : 0 < c) (hT : 0 ≤ T) (hx : 0 ≤ x) :
    tailBd K c T x k0 ≤
      K * (3 * (1 + 768 / (c / 2) ^ 4) + 2) * Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ)))) := by
  set A : ℝ := 1 + 768 / (c / 2) ^ 4 with hA
  have hA0 : 0 ≤ A := by rw [hA]; positivity
  set E : ℝ := Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ)))) with hE
  have hE0 : 0 ≤ E := (Real.exp_pos _).le
  have hc2 : 0 ≤ c / 2 := by linarith
  have hc4 : 0 ≤ c / 2 / 2 := by linarith
  have e2 : Real.exp (-((c / 2 / 2) * Real.sqrt T)) ≤ 1 := by
    rw [Real.exp_le_one_iff]
    have := Real.sqrt_nonneg T
    nlinarith
  have e3 : Real.exp (-((c / 2) * Real.sqrt (T * x))) ≤ 1 := by
    rw [Real.exp_le_one_iff]
    have := Real.sqrt_nonneg (T * x)
    nlinarith
  have e4 : Real.exp (-((c / 2 / 2) * Real.sqrt (T / 2))) ≤ 1 := by
    rw [Real.exp_le_one_iff]
    have := Real.sqrt_nonneg (T / 2)
    nlinarith
  have p2 := Real.exp_pos (-((c / 2 / 2) * Real.sqrt T))
  have p4 := Real.exp_pos (-((c / 2 / 2) * Real.sqrt (T / 2)))
  have t1 : Real.exp (-((c / 2 / 2) * Real.sqrt T)) * A ≤ A := by nlinarith
  have t2 : Real.exp (-((c / 2) * Real.sqrt (T * x)))
      + Real.exp (-((c / 2 / 2) * Real.sqrt (T / 2))) * A ≤ 1 + A := by nlinarith
  unfold tailBd
  rw [← hA, ← hE]
  have s1 : K * E * (Real.exp (-((c / 2 / 2) * Real.sqrt T)) * A) ≤ K * E * A :=
    mul_le_mul_of_nonneg_left t1 (mul_nonneg hK hE0)
  have s2 : 2 * K * E * (Real.exp (-((c / 2) * Real.sqrt (T * x)))
      + Real.exp (-((c / 2 / 2) * Real.sqrt (T / 2))) * A) ≤ 2 * K * E * (1 + A) :=
    mul_le_mul_of_nonneg_left t2 (mul_nonneg (by linarith) hE0)
  nlinarith [s1, s2]

/-- The truncation length: `k0 = ⌈(2 B ln N / c)² / T⌉`. -/
noncomputable def truncLen (T N B c : ℝ) : ℕ := ⌈(2 * B * Real.log N / c) ^ 2 / T⌉₊

theorem truncLen_exp_le (T N B c : ℝ) (hT : 0 < T) (hN : 1 ≤ N) (hB : 0 ≤ B) (hc : 0 < c) :
    Real.exp (-((c / 2) * Real.sqrt (T * (truncLen T N B c : ℝ)))) ≤ N ^ (-B) := by
  have hN0 : 0 < N := by linarith
  have hlog : 0 ≤ Real.log N := Real.log_nonneg hN
  have hq : 0 ≤ 2 * B * Real.log N / c := by positivity
  have hceil : (2 * B * Real.log N / c) ^ 2 / T ≤ (truncLen T N B c : ℝ) := Nat.le_ceil _
  have h1 : (2 * B * Real.log N / c) ^ 2 ≤ T * (truncLen T N B c : ℝ) := by
    rw [div_le_iff₀ hT] at hceil
    linarith
  have h2 : 2 * B * Real.log N / c ≤ Real.sqrt (T * (truncLen T N B c : ℝ)) :=
    Real.le_sqrt_of_sq_le h1
  have h3 : B * Real.log N ≤ (c / 2) * Real.sqrt (T * (truncLen T N B c : ℝ)) := by
    have := mul_le_mul_of_nonneg_left h2 (show 0 ≤ c / 2 by linarith)
    have e : c / 2 * (2 * B * Real.log N / c) = B * Real.log N := by
      field_simp
    linarith
  rw [← exp_neg_mul_log_eq N B hN0]
  exact Real.exp_le_exp.2 (neg_le_neg h3)

theorem truncLen_le (T N B c : ℝ) (hT : 0 < T) (hB : 0 ≤ B) (hc : 0 < c) :
    (truncLen T N B c : ℝ) ≤ (2 * B * Real.log N / c) ^ 2 / T + 1 := by
  unfold truncLen
  have hnn : 0 ≤ (2 * B * Real.log N / c) ^ 2 / T := by positivity
  exact (Nat.ceil_lt_add_one hnn).le

/-- **Near-column band evaluation with an `N^{-B}` error.**  With `k0 = truncLen T N B dilC`
terms on each side, the band cosine sum equals the explicit finite position-space average up to
`T⁻¹ · (dilK (3A+2)/2) · N^{-B}`. -/
theorem partWeight_near_eval_small (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (hm1 : 1 ≤ m)
    (hmT : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ)) (x : ℝ) (hx0 : 0 ≤ x) (hx1 : x ≤ 1 / 2)
    (N B : ℝ) (hN : 1 ≤ N) (hB : 0 ≤ B) :
    |∑ n ∈ Finset.Ioc m M, partWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)
        - T⁻¹ * ∫ s in (1 / 2 : ℝ)..1,
            (dilKernel (T / s * x)
              + ∑ k ∈ Finset.range (truncLen T N B dilC),
                  (dilKernel (T / s * (x + ((k : ℝ) + 1)))
                    + dilKernel (T / s * (x - ((k : ℝ) + 1)))))|
      ≤ T⁻¹ * (dilK * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * N ^ (-B) * (1 / 2)) := by
  have hT0 : 0 < T := by linarith
  have hTinv : 0 ≤ T⁻¹ := inv_nonneg.2 hT0.le
  have h1 := partWeight_near_eval' T hT m M hm1 hmT hMT x hx0 hx1 (truncLen T N B dilC)
  have h2 := tailBd_le dilK dilC T x (truncLen T N B dilC) dilK_nonneg dilC_pos hT0.le hx0
  have h3 := truncLen_exp_le T N B dilC hT0 hN hB dilC_pos
  have hK : 0 ≤ dilK * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) := by
    have := dilK_nonneg; have := dilC_pos; positivity
  have h4 : tailBd dilK dilC T x (truncLen T N B dilC)
      ≤ dilK * (3 * (1 + 768 / (dilC / 2) ^ 4) + 2) * N ^ (-B) :=
    h2.trans (mul_le_mul_of_nonneg_left h3 hK)
  refine h1.trans (mul_le_mul_of_nonneg_left ?_ hTinv)
  exact mul_le_mul_of_nonneg_right h4 (by norm_num)

end ThreeTen
end DirichletDivisor
