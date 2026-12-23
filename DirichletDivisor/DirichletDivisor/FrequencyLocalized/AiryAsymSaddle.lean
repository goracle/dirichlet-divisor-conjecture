module

public import DirichletDivisor.FrequencyLocalized.AiryTwoRootStretch

@[expose] public section

set_option linter.style.whitespace false

/-!
# Real-saddle evaluator with independent left/right saddle radii

`airy_eval_real_saddle` uses one radius `δ` on both sides of the saddle.  Here the saddle part
is `[y0 - δ1, y0 + δ2]`, so an integration endpoint may sit at distance `δ1` (resp. `δ2`) from
the saddle, as long as that distance is at least the Gaussian width.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

theorem airy_sqrt2_half (δ : ℝ) : δ = (δ * Real.sqrt 2) * (Real.sqrt 2 / 2) := by
  have h2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  linear_combination (-(δ) / 2) * h2

theorem airy_cR_of_five (c δ s : ℝ) (hδ : 0 < δ) (h : 5 * |c| * δ ≤ s) :
    |c| * (δ * Real.sqrt 2) ≤ s / 3 := by
  have hsq : Real.sqrt 2 ≤ 3 / 2 := by nlinarith [Real.sqrt_nonneg 2, Real.mul_self_sqrt (by norm_num : (0:ℝ) ≤ 2)]
  have e2 : |c| * (δ * Real.sqrt 2) ≤ (|c| * δ) * (3 / 2) := by
    calc |c| * (δ * Real.sqrt 2) = (|c| * δ) * Real.sqrt 2 := by ring
      _ ≤ (|c| * δ) * (3 / 2) :=
        mul_le_mul_of_nonneg_left hsq (mul_nonneg (abs_nonneg c) hδ.le)
  nlinarith [mul_nonneg (abs_nonneg c) hδ.le]

theorem airy_eval_real_saddle_asym (c η4 η3 η0 y0 s δ1 δ2 U1 U2 : ℝ) (j : ℕ)
    (hp : 3 * c * y0 + η4 = -s)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (hs : 0 < s) (hδ1 : 0 < δ1) (hδ2 : 0 < δ2)
    (hδU : δ1 ≤ U1) (hδU2 : δ2 ≤ U2)
    (hcU : 3 * |c| * U1 ≤ s) (hcU2 : 3 * |c| * U2 ≤ s)
    (hc1 : 5 * |c| * δ1 ≤ s) (hc2 : 5 * |c| * δ2 ≤ s) (ha : 0 ≤ y0 - U1)
    (T T' T2 T2' : ℝ) (n nE n2 nE2 : ℕ)
    (hn : 0 < n) (hnE : 0 < nE) (hn2 : 0 < n2) (hnE2 : 0 < nE2)
    (hT : 0 < T) (hTR : T ≤ δ2 * Real.sqrt 2) (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1)
    (hT' : 0 < T') (hT'K : T' ≤ δ2)
    (hQ : 4 * Real.pi * s * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1)
    (hT2 : 0 < T2) (hT2R : T2 ≤ δ1 * Real.sqrt 2) (hz2 : 2 * Real.pi * |c| * T2 ^ 3 ≤ 1)
    (hT2' : 0 < T2') (hT2'K : T2' ≤ δ1)
    (hQ2 : 4 * Real.pi * s * T2' ^ 2 + 2 * Real.pi * |c| * T2' ^ 3 ≤ 1)
    (ε : ℝ)
    (ht1 : 2 * (y0 - δ1) ^ j * (3 / (2 * Real.pi * (s * δ1))) ≤ ε / 4)
    (ht2 : 2 * (y0 + U2) ^ j * (3 / (2 * Real.pi * (s * δ2))) ≤ ε / 4)
    (hsum : ∑ i ∈ Finset.range (j + 1),
          ‖(((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i))‖ *
            (saddleTotalErr i (-c) s δ1 (δ1 * Real.sqrt 2) T2 T2' n2 nE2 +
              saddleTotalErr i c s δ2 (δ2 * Real.sqrt 2) T T' n nE) ≤ ε / 2) :
    ‖(∫ y in (y0 - U1)..(y0 + U2), airyPhaseTerm c η4 η3 η0 j y) -
        Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0 : ℝ) : ℂ)) *
          ∑ i ∈ Finset.range (j + 1),
            (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
              ((-1 : ℂ) ^ i * saddleTotalApprox i (-c) s δ1 n2 nE2 +
                saddleTotalApprox i c s δ2 n nE)‖ ≤ ε := by
  have hU : 0 ≤ U1 := hδ1.le.trans hδU
  have hR2 : 0 < δ2 * Real.sqrt 2 := mul_pos hδ2 (Real.sqrt_pos.2 (by norm_num))
  have hR1 : 0 < δ1 * Real.sqrt 2 := mul_pos hδ1 (Real.sqrt_pos.2 (by norm_num))
  have hsaddle := airy_saddle_total c η4 η3 η0 y0 s hp hq j (δ2 * Real.sqrt 2) δ2 T T' n nE
    (δ1 * Real.sqrt 2) δ1 T2 T2' n2 nE2 (airy_sqrt2_half δ2) (airy_sqrt2_half δ1)
    hn hnE hn2 hnE2 hs hR2 (airy_cR_of_five c δ2 s hδ2 hc2) hR1
    (airy_cR_of_five c δ1 s hδ1 hc1) hT hTR hz hT' hT'K hQ hT2 hT2R hz2 hT2' hT2'K hQ2
  have hc := airyPhaseTerm_continuous c η4 η3 η0 j
  have hI : ∀ x y : ℝ, IntervalIntegrable (airyPhaseTerm c η4 η3 η0 j) MeasureTheory.volume x y :=
    fun x y => hc.intervalIntegrable x y
  have hs1 := intervalIntegral.integral_add_adjacent_intervals
    (hI (y0 - U1) (y0 - δ1)) (hI (y0 - δ1) (y0 + U2))
  have hs2 := intervalIntegral.integral_add_adjacent_intervals
    (hI (y0 - δ1) (y0 + δ2)) (hI (y0 + δ2) (y0 + U2))
  have hA := airy_tail_left c η4 η3 η0 y0 s δ1 U1 j hp hq hs hδ1 hδU hcU ha
  have hC := airy_tail_right c η4 η3 η0 y0 s δ2 U2 j hp hq hs hδ2 hδU2 hcU2
    (by linarith)
  set A := ∫ y in (y0 - U1)..(y0 - δ1), airyPhaseTerm c η4 η3 η0 j y with hAdef
  set B := ∫ y in (y0 - δ1)..(y0 + δ2), airyPhaseTerm c η4 η3 η0 j y with hBdef
  set C := ∫ y in (y0 + δ2)..(y0 + U2), airyPhaseTerm c η4 η3 η0 j y with hCdef
  have htot : (∫ y in (y0 - U1)..(y0 + U2), airyPhaseTerm c η4 η3 η0 j y) = A + B + C := by
    rw [← hs1, ← hs2]
    ring
  rw [htot]
  set S := Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((c * y0 ^ 3 + η4 * y0 ^ 2 + η3 * y0 + η0 : ℝ) : ℂ)) *
          ∑ i ∈ Finset.range (j + 1),
            (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
              ((-1 : ℂ) ^ i * saddleTotalApprox i (-c) s δ1 n2 nE2 +
                saddleTotalApprox i c s δ2 n nE) with hSdef
  have hsplit : A + B + C - S = A + (B - S) + C := by ring
  rw [hsplit]
  calc ‖A + (B - S) + C‖ ≤ ‖A + (B - S)‖ + ‖C‖ := norm_add_le _ _
    _ ≤ (‖A‖ + ‖B - S‖) + ‖C‖ := by gcongr; exact norm_add_le _ _
    _ ≤ ε := by linarith [hA, hC, hsaddle]

/-- **Convex-saddle evaluator, asymmetric radii.** Conjugate of the concave one for the negated
phase `(-c,-η4,-η3,-η0)`. -/
theorem airy_eval_convex_saddle_asym (c η4 η3 η0 y0 s δ1 δ2 U1 U2 : ℝ) (j : ℕ)
    (hp : 3 * c * y0 + η4 = s)
    (hq : 3 * c * y0 ^ 2 + 2 * η4 * y0 + η3 = 0) (hs : 0 < s) (hδ1 : 0 < δ1) (hδ2 : 0 < δ2)
    (hδU : δ1 ≤ U1) (hδU2 : δ2 ≤ U2)
    (hcU : 3 * |c| * U1 ≤ s) (hcU2 : 3 * |c| * U2 ≤ s)
    (hc1 : 5 * |c| * δ1 ≤ s) (hc2 : 5 * |c| * δ2 ≤ s) (ha : 0 ≤ y0 - U1)
    (T T' T2 T2' : ℝ) (n nE n2 nE2 : ℕ)
    (hn : 0 < n) (hnE : 0 < nE) (hn2 : 0 < n2) (hnE2 : 0 < nE2)
    (hT : 0 < T) (hTR : T ≤ δ2 * Real.sqrt 2) (hz : 2 * Real.pi * |c| * T ^ 3 ≤ 1)
    (hT' : 0 < T') (hT'K : T' ≤ δ2)
    (hQ : 4 * Real.pi * s * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1)
    (hT2 : 0 < T2) (hT2R : T2 ≤ δ1 * Real.sqrt 2) (hz2 : 2 * Real.pi * |c| * T2 ^ 3 ≤ 1)
    (hT2' : 0 < T2') (hT2'K : T2' ≤ δ1)
    (hQ2 : 4 * Real.pi * s * T2' ^ 2 + 2 * Real.pi * |c| * T2' ^ 3 ≤ 1)
    (ε : ℝ)
    (ht1 : 2 * (y0 - δ1) ^ j * (3 / (2 * Real.pi * (s * δ1))) ≤ ε / 4)
    (ht2 : 2 * (y0 + U2) ^ j * (3 / (2 * Real.pi * (s * δ2))) ≤ ε / 4)
    (hsum : ∑ i ∈ Finset.range (j + 1),
          ‖(((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i))‖ *
            (saddleTotalErr i (-(-c)) s δ1 (δ1 * Real.sqrt 2) T2 T2' n2 nE2 +
              saddleTotalErr i (-c) s δ2 (δ2 * Real.sqrt 2) T T' n nE) ≤ ε / 2) :
    ‖(∫ y in (y0 - U1)..(y0 + U2), airyPhaseTerm c η4 η3 η0 j y) -
        starRingEnd ℂ (Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            (((-c) * y0 ^ 3 + (-η4) * y0 ^ 2 + (-η3) * y0 + (-η0) : ℝ) : ℂ)) *
          ∑ i ∈ Finset.range (j + 1),
            (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
              ((-1 : ℂ) ^ i * saddleTotalApprox i (-(-c)) s δ1 n2 nE2 +
                saddleTotalApprox i (-c) s δ2 n nE))‖ ≤ ε := by
  have h := airy_eval_real_saddle_asym (-c) (-η4) (-η3) (-η0) y0 s δ1 δ2 U1 U2 j
    (by linarith) (by linarith) hs hδ1 hδ2 hδU hδU2
    (by simpa [abs_neg] using hcU) (by simpa [abs_neg] using hcU2)
    (by simpa [abs_neg] using hc1) (by simpa [abs_neg] using hc2) ha
    T T' T2 T2' n nE n2 nE2 hn hnE hn2 hnE2 hT hTR (by simpa [abs_neg] using hz) hT' hT'K
    (by simpa [abs_neg] using hQ) hT2 hT2R (by simpa [abs_neg] using hz2) hT2' hT2'K
    (by simpa [abs_neg] using hQ2) ε ht1 ht2 hsum
  rw [airy_integral_neg_conj] at h
  set I := ∫ y in (y0 - U1)..(y0 + U2), airyPhaseTerm c η4 η3 η0 j y
  set E := Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            (((-c) * y0 ^ 3 + (-η4) * y0 ^ 2 + (-η3) * y0 + (-η0) : ℝ) : ℂ)) *
          ∑ i ∈ Finset.range (j + 1),
            (((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i)) *
              ((-1 : ℂ) ^ i * saddleTotalApprox i (-(-c)) s δ1 n2 nE2 +
                saddleTotalApprox i (-c) s δ2 n nE)
  have e : starRingEnd ℂ (I - starRingEnd ℂ E) = starRingEnd ℂ I - E := by simp
  calc ‖I - starRingEnd ℂ E‖ = ‖starRingEnd ℂ (I - starRingEnd ℂ E)‖ :=
        (RCLike.norm_conj _).symm
    _ = ‖starRingEnd ℂ I - E‖ := by rw [e]
    _ ≤ ε := h


end ThreeTen
end DirichletDivisor
