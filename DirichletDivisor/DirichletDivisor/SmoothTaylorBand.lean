import DirichletDivisor.SincTaylor
import DirichletDivisor.BandFastTotalP
import DirichletDivisor.BandOverhang

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-! # Taylor expansion of the smoothing factor inside one band

For one band `T` and column `a`, the smoothed band sum
`Σ_n partWeight T n · σ_a(n) · cos(2π n N/a)`, with `σ_a(n) = cosM (unifH h) (2π n/a)^r`, equals
`Σ_{k<d} κ_k (2π/a)^k · colSumP (k-2) T N m M a` up to an explicit error, provided the Taylor
radius condition `16π T r h/(a (d+1)) ≤ 1/2` holds. -/

/-- Total mass of a band's weight: `Σ_n partWeight T n ≤ 2/T`. -/
theorem partWeight_sum_le (T : ℝ) (hT : 1 ≤ T) (m M : ℕ) (hm : (m : ℝ) ≤ T)
    (hMT : 4 * T ≤ (M : ℝ)) :
    ∑ n ∈ Ioc m M, partWeight T (n : ℝ) ≤ 2 / T := by
  have hT0 : 0 < T := by linarith
  set k : ℕ := ⌊T⌋₊ with hk
  have hk1 : 1 ≤ k := Nat.le_floor (by simpa using hT)
  have hkT : (k : ℝ) ≤ T := Nat.floor_le hT0.le
  have hmk : m ≤ k := Nat.le_floor hm
  have hkM : k ≤ M := by
    have : (k : ℝ) ≤ M := by linarith
    exact_mod_cast this
  rw [← Finset.sum_Ioc_consecutive _ hmk hkM]
  have h0 : ∑ n ∈ Ioc m k, partWeight T (n : ℝ) = 0 := by
    apply Finset.sum_eq_zero
    intro n hn
    have : (n : ℝ) ≤ k := by exact_mod_cast (Finset.mem_Ioc.1 hn).2
    exact partWeight_zero_of_le T hT0 _ (by linarith)
  rw [h0, zero_add]
  have h1 : ∑ n ∈ Ioc k M, partWeight T (n : ℝ) ≤ ∑ n ∈ Ioc k M, 1 / ((n : ℝ) ^ 2) :=
    Finset.sum_le_sum (fun n _ => partWeight_le_inv_sq T _ hT0 (Nat.cast_nonneg n))
  refine h1.trans ((inv_sq_tail k M hk1 hkM).trans ?_)
  have hkpos : (0 : ℝ) < k := by exact_mod_cast hk1
  have hlt : T < (k : ℝ) + 1 := Nat.lt_floor_add_one T
  have hk1' : (1 : ℝ) ≤ k := by exact_mod_cast hk1
  rw [div_le_div_iff₀ hkpos hT0]
  linarith

theorem pw_mono (T n a : ℝ) (hn : 0 < n) (k : ℕ) :
    (2 * Real.pi / a) ^ k * partWeightP ((k : ℝ) - 2) T n
      = partWeight T n * (2 * Real.pi * (n / a)) ^ k := by
  unfold partWeight partWeightP
  rw [show (k : ℝ) - 2 = (k : ℝ) + (-2) by ring, Real.rpow_add hn, Real.rpow_natCast,
    show 2 * Real.pi * (n / a) = (2 * Real.pi / a) * n by ring, mul_pow]
  ring

/-- The Taylor-expanded smoothed band sum: `Σ_k κ_k (2π/a)^k · colSumP (k-2)`. -/
noncomputable def tayBand (h : ℝ) (r d : ℕ) (T N : ℝ) (m M a : ℕ) : ℝ :=
  ∑ k ∈ Finset.range d,
    (((Complex.I ^ k).re / (k.factorial : ℝ)) * (2 * Real.pi / (a : ℝ)) ^ k
        * ∫ t, t ^ k ∂(boxSpline h r)) * colSumP ((k : ℝ) - 2) T N m M a

/-- The exactly smoothed band sum of column `a`. -/
noncomputable def smBand (h : ℝ) (r : ℕ) (T N : ℝ) (m M a : ℕ) : ℝ :=
  ∑ n ∈ Ioc m M, partWeight T (n : ℝ) *
    (cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ r
      * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ))))

theorem band_smooth_taylor {h : ℝ} (hh : 0 < h) (r d : ℕ) (T N : ℝ) (hT : 1 ≤ T)
    (m M a : ℕ) (ha : 0 < (a : ℝ)) (hm : (m : ℝ) ≤ T) (hMT : 4 * T ≤ (M : ℝ))
    (hcond : 16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ) / ((d : ℝ) + 1) ≤ 1 / 2) :
    |smBand h r T N m M a - tayBand h r d T N m M a|
      ≤ 2 / T * ((16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ)) ^ d / (d.factorial : ℝ) * 2) := by
  have hT0 : 0 < T := by linarith
  have hpi := Real.pi_pos
  have hmz := compactMeanZero_boxSpline hh r
  set E : ℝ := (16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ)) ^ d / (d.factorial : ℝ) * 2 with hE
  have hE0 : 0 ≤ E := by
    have : 0 ≤ (r : ℝ) * h := mul_nonneg (Nat.cast_nonneg r) hh.le
    rw [hE]; positivity
  -- rewrite the Taylor sum as a sum over `n`
  have hsw : tayBand h r d T N m M a
      = ∑ n ∈ Ioc m M, ∑ k ∈ Finset.range d,
          (((Complex.I ^ k).re / (k.factorial : ℝ)) * (2 * Real.pi / (a : ℝ)) ^ k
            * ∫ t, t ^ k ∂(boxSpline h r))
          * (partWeightP ((k : ℝ) - 2) T (n : ℝ)
              * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))) := by
    unfold tayBand colSumP
    simp_rw [Finset.mul_sum]
    exact Finset.sum_comm
  have hn_term : ∀ n ∈ Ioc m M,
      ∑ k ∈ Finset.range d,
          (((Complex.I ^ k).re / (k.factorial : ℝ)) * (2 * Real.pi / (a : ℝ)) ^ k
            * ∫ t, t ^ k ∂(boxSpline h r))
          * (partWeightP ((k : ℝ) - 2) T (n : ℝ)
              * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ))))
        = partWeight T (n : ℝ) * (∑ k ∈ Finset.range d,
            ((Complex.I ^ k).re / (k.factorial : ℝ)) * (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ k
              * ∫ t, t ^ k ∂(boxSpline h r))
          * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ))) := by
    intro n hn
    have hnpos : (0 : ℝ) < n := by
      have : m < n := (Finset.mem_Ioc.1 hn).1
      exact_mod_cast (lt_of_le_of_lt (Nat.zero_le m) this)
    rw [Finset.mul_sum, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro k _
    have hpm := pw_mono T (n : ℝ) (a : ℝ) hnpos k
    calc (((Complex.I ^ k).re / (k.factorial : ℝ)) * (2 * Real.pi / (a : ℝ)) ^ k
            * ∫ t, t ^ k ∂(boxSpline h r))
          * (partWeightP ((k : ℝ) - 2) T (n : ℝ)
              * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ))))
        = ((Complex.I ^ k).re / (k.factorial : ℝ)) * (∫ t, t ^ k ∂(boxSpline h r))
            * ((2 * Real.pi / (a : ℝ)) ^ k * partWeightP ((k : ℝ) - 2) T (n : ℝ))
            * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ))) := by ring
      _ = ((Complex.I ^ k).re / (k.factorial : ℝ)) * (∫ t, t ^ k ∂(boxSpline h r))
            * (partWeight T (n : ℝ) * (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ k)
            * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ))) := by rw [hpm]
      _ = partWeight T (n : ℝ) * (((Complex.I ^ k).re / (k.factorial : ℝ))
            * (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ k
              * ∫ t, t ^ k ∂(boxSpline h r))
            * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ))) := by ring
  have hdiff : smBand h r T N m M a - tayBand h r d T N m M a
      = ∑ n ∈ Ioc m M, partWeight T (n : ℝ) *
          (cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ r
            - ∑ k ∈ Finset.range d,
              ((Complex.I ^ k).re / (k.factorial : ℝ)) * (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ k
                * ∫ t, t ^ k ∂(boxSpline h r))
          * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ))) := by
    rw [hsw, Finset.sum_congr rfl hn_term]
    unfold smBand
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro n _
    ring
  rw [hdiff]
  have hpt : ∀ n ∈ Ioc m M,
      |partWeight T (n : ℝ) *
          (cosM (unifH h) (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ r
            - ∑ k ∈ Finset.range d,
              ((Complex.I ^ k).re / (k.factorial : ℝ)) * (2 * Real.pi * ((n : ℝ) / (a : ℝ))) ^ k
                * ∫ t, t ^ k ∂(boxSpline h r))
          * Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))|
        ≤ partWeight T (n : ℝ) * E := by
    intro n hn
    have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    have hw0 := partWeight_nonneg' T (n : ℝ) hT0 hn0
    by_cases h4 : 4 * T ≤ (n : ℝ)
    · rw [partWeight_zero_of_ge T hT0 _ h4]
      simp
    · push Not at h4
      set c : ℝ := 2 * Real.pi * ((n : ℝ) / (a : ℝ)) with hc
      have hc0 : 0 ≤ c := by rw [hc]; positivity
      have hcle : c ≤ 8 * Real.pi * T / (a : ℝ) := by
        rw [hc, show 2 * Real.pi * ((n : ℝ) / (a : ℝ)) = 2 * Real.pi * (n : ℝ) / (a : ℝ) by ring]
        apply div_le_div_of_nonneg_right _ ha.le
        nlinarith
      have hL : 0 ≤ (r : ℝ) * h := mul_nonneg (Nat.cast_nonneg r) hh.le
      have h2cL : 2 * |c| * ((r : ℝ) * h) ≤ 16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ) := by
        rw [abs_of_nonneg hc0]
        have : 2 * c * ((r : ℝ) * h) ≤ 2 * (8 * Real.pi * T / (a : ℝ)) * ((r : ℝ) * h) :=
          mul_le_mul_of_nonneg_right (by linarith) hL
        calc 2 * c * ((r : ℝ) * h) ≤ 2 * (8 * Real.pi * T / (a : ℝ)) * ((r : ℝ) * h) := this
          _ = 16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ) := by field_simp; ring
      have hcond' : 2 * |c| * ((r : ℝ) * h) / ((d : ℝ) + 1) ≤ 1 / 2 :=
        le_trans (div_le_div_of_nonneg_right h2cL (by positivity)) hcond
      have htay := cosM_taylor_le hmz c d hcond'
      have hpow : (2 * |c| * ((r : ℝ) * h)) ^ d
          ≤ (16 * Real.pi * T * ((r : ℝ) * h) / (a : ℝ)) ^ d :=
        pow_le_pow_left₀ (by positivity) h2cL d
      have hfac : (0 : ℝ) < (d.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos d
      have hE' : |cosM (boxSpline h r) c - ∑ k ∈ Finset.range d,
            ((Complex.I ^ k).re / (k.factorial : ℝ)) * c ^ k * ∫ t, t ^ k ∂(boxSpline h r)|
          ≤ E :=
        htay.trans (mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right hpow hfac.le)
          (by norm_num))
      rw [abs_mul, abs_mul, abs_of_nonneg hw0]
      have hcosle := Real.abs_cos_le_one (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))
      calc partWeight T (n : ℝ) * |cosM (unifH h) c ^ r - ∑ k ∈ Finset.range d,
              ((Complex.I ^ k).re / (k.factorial : ℝ)) * c ^ k * ∫ t, t ^ k ∂(boxSpline h r)|
            * |Real.cos (2 * Real.pi * (n : ℝ) * (N / (a : ℝ)))|
          ≤ partWeight T (n : ℝ) * E * 1 := by
            apply mul_le_mul _ hcosle (abs_nonneg _) (mul_nonneg hw0 hE0)
            rw [← cosM_boxSpline hh r c]
            exact mul_le_mul_of_nonneg_left hE' hw0
        _ = partWeight T (n : ℝ) * E := mul_one _
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  refine (Finset.sum_le_sum hpt).trans ?_
  rw [← Finset.sum_mul]
  have hW := partWeight_sum_le T hT m M hm hMT
  calc (∑ n ∈ Ioc m M, partWeight T (n : ℝ)) * E ≤ 2 / T * E :=
        mul_le_mul_of_nonneg_right hW hE0
    _ = _ := by rw [hE]

end ThreeTen
end DirichletDivisor
