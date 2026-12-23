module

public import DirichletDivisor.FrequencyLocalized.AiryRealSaddleOps

@[expose] public section

set_option linter.style.whitespace false

/-!
# Rounding-error propagation for `saddleTotalApprox`

A fixed-precision evaluator replaces the exact ingredients of `saddleTotalApprox` by rounded
ones: the coefficients `saddleMomentCoeff i c m`, the Gaussian moments `saddleFullMoment`, the
end-polynomial coefficients, the end moments `endMomentFull`, and the phase `endPhase`.  If each
rounded ingredient is within an absolute tolerance of the exact one, the total deviation is
bounded explicitly (`saddleApprox_rounding_err`).  Choosing the tolerances polylog-small makes
the deviation `≤ ε`; the cost of each ingredient is in `AiryRealSaddleOps`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem norm_le_add_of_sub_le (u v : ℂ) (C a : ℝ) (hu : ‖u‖ ≤ C) (h : ‖v - u‖ ≤ a) :
    ‖v‖ ≤ C + a := by
  have h1 : ‖v‖ ≤ ‖u‖ + ‖v - u‖ := by
    calc ‖v‖ = ‖u + (v - u)‖ := by rw [show u + (v - u) = v by ring]
      _ ≤ _ := norm_add_le _ _
  linarith

theorem sum_mul_err (s : Finset ℕ) (x y x' y' : ℕ → ℂ) (C B a b : ℝ)
    (hC : ∀ m ∈ s, ‖x m‖ ≤ C) (hB : ∀ m ∈ s, ‖y m‖ ≤ B)
    (ha : ∀ m ∈ s, ‖x' m - x m‖ ≤ a) (hb : ∀ m ∈ s, ‖y' m - y m‖ ≤ b)
    (ha0 : 0 ≤ a) (hb0 : 0 ≤ b) :
    ‖(∑ m ∈ s, x' m * y' m) - ∑ m ∈ s, x m * y m‖ ≤ (s.card : ℝ) * (a * B + (C + a) * b) := by
  rw [← Finset.sum_sub_distrib]
  calc ‖∑ m ∈ s, (x' m * y' m - x m * y m)‖
      ≤ ∑ m ∈ s, ‖x' m * y' m - x m * y m‖ := norm_sum_le _ _
    _ ≤ ∑ m ∈ s, (a * B + (C + a) * b) := by
        apply Finset.sum_le_sum
        intro m hm
        have e : x' m * y' m - x m * y m = (x' m - x m) * y m + x' m * (y' m - y m) := by ring
        rw [e]
        refine (norm_add_le _ _).trans ?_
        rw [norm_mul, norm_mul]
        have hx' := norm_le_add_of_sub_le (x m) (x' m) C a (hC m hm) (ha m hm)
        have h1 := mul_le_mul (ha m hm) (hB m hm) (norm_nonneg _) ha0
        have h2 := mul_le_mul hx' (hb m hm) (norm_nonneg _) (by linarith [norm_nonneg (x m), hC m hm])
        linarith
    _ = (s.card : ℝ) * (a * B + (C + a) * b) := by
        rw [Finset.sum_const, nsmul_eq_mul]

theorem sum_mul_norm_le (s : Finset ℕ) (x y : ℕ → ℂ) (C B : ℝ)
    (hC : ∀ m ∈ s, ‖x m‖ ≤ C) (hB : ∀ m ∈ s, ‖y m‖ ≤ B) (hC0 : 0 ≤ C) :
    ‖∑ m ∈ s, x m * y m‖ ≤ (s.card : ℝ) * (C * B) := by
  calc ‖∑ m ∈ s, x m * y m‖ ≤ ∑ m ∈ s, ‖x m * y m‖ := norm_sum_le _ _
    _ ≤ ∑ m ∈ s, (C * B) := by
        apply Finset.sum_le_sum
        intro m hm
        rw [norm_mul]
        exact mul_le_mul (hC m hm) (hB m hm) (norm_nonneg _) hC0
    _ = (s.card : ℝ) * (C * B) := by
        rw [Finset.sum_const, nsmul_eq_mul]

/-- The rounded counterpart of `saddleTotalApprox`, built from arbitrary ingredient lists. -/
noncomputable def saddleApproxRounded (nd n : ℕ) (x y z w : ℕ → ℂ) (ph : ℂ) : ℂ :=
  (∑ m ∈ Finset.range n, x m * y m) +
    Complex.I * (ph * ∑ p ∈ Finset.range nd, z p * w p)

/-- **Rounding propagation.** Moment part: coefficients within `a1` (norm `≤ C1`), moments within
`b1` (norm `≤ B1`).  End part: polynomial coefficients within `a2` (norm `≤ C2`), end moments
within `b2` (norm `≤ B2`), phase within `a3` of the exact unit-modulus phase. -/
theorem saddleApprox_rounding_err (i : ℕ) (c β K : ℝ) (n nE : ℕ)
    (x' y' z' w' : ℕ → ℂ) (ph' : ℂ) (C1 B1 a1 b1 C2 B2 a2 b2 a3 : ℝ)
    (hC1 : ∀ m < n, ‖saddleMomentCoeff i c m‖ ≤ C1)
    (hB1 : ∀ m < n, ‖((saddleFullMoment (2 * Real.pi * β) (i + 3 * m) : ℝ) : ℂ)‖ ≤ B1)
    (ha1 : ∀ m < n, ‖x' m - saddleMomentCoeff i c m‖ ≤ a1)
    (hb1 : ∀ m < n, ‖y' m - ((saddleFullMoment (2 * Real.pi * β) (i + 3 * m) : ℝ) : ℂ)‖ ≤ b1)
    (hC2 : ∀ p < (endPolyP i c β K nE).natDegree + 1, ‖(endPolyP i c β K nE).coeff p‖ ≤ C2)
    (hB2 : ∀ p < (endPolyP i c β K nE).natDegree + 1,
      ‖((endMomentFull (endRate c β K) p : ℝ) : ℂ)‖ ≤ B2)
    (ha2 : ∀ p < (endPolyP i c β K nE).natDegree + 1,
      ‖z' p - (endPolyP i c β K nE).coeff p‖ ≤ a2)
    (hb2 : ∀ p < (endPolyP i c β K nE).natDegree + 1,
      ‖w' p - ((endMomentFull (endRate c β K) p : ℝ) : ℂ)‖ ≤ b2)
    (ha3 : ‖ph' - endPhase c β K‖ ≤ a3)
    (ha10 : 0 ≤ a1) (hb10 : 0 ≤ b1) (ha20 : 0 ≤ a2) (hb20 : 0 ≤ b2) (ha30 : 0 ≤ a3)
    (hC20 : 0 ≤ C2) (_hB20 : 0 ≤ B2) :
    ‖saddleApproxRounded ((endPolyP i c β K nE).natDegree + 1) n x' y' z' w' ph' -
        saddleTotalApprox i c β K n nE‖ ≤
      (n : ℝ) * (a1 * B1 + (C1 + a1) * b1) +
        (a3 * (((endPolyP i c β K nE).natDegree + 1 : ℕ) : ℝ) * ((C2 + a2) * (B2 + b2)) +
          (((endPolyP i c β K nE).natDegree + 1 : ℕ) : ℝ) * (a2 * B2 + (C2 + a2) * b2)) := by
  set d := (endPolyP i c β K nE).natDegree + 1 with hd
  set S1 := ∑ m ∈ Finset.range n, saddleMomentCoeff i c m *
      ((saddleFullMoment (2 * Real.pi * β) (i + 3 * m) : ℝ) : ℂ) with hS1
  set S1' := ∑ m ∈ Finset.range n, x' m * y' m with hS1'
  set S2 := ∑ p ∈ Finset.range d, (endPolyP i c β K nE).coeff p *
      ((endMomentFull (endRate c β K) p : ℝ) : ℂ) with hS2
  set S2' := ∑ p ∈ Finset.range d, z' p * w' p with hS2'
  have hA : saddleTotalApprox i c β K n nE = S1 + Complex.I * (endPhase c β K * S2) := rfl
  have hA' : saddleApproxRounded d n x' y' z' w' ph' = S1' + Complex.I * (ph' * S2') := rfl
  have e1 : ‖S1' - S1‖ ≤ (n : ℝ) * (a1 * B1 + (C1 + a1) * b1) := by
    have := sum_mul_err (Finset.range n) (fun m => saddleMomentCoeff i c m)
      (fun m => ((saddleFullMoment (2 * Real.pi * β) (i + 3 * m) : ℝ) : ℂ)) x' y' C1 B1 a1 b1
      (fun m hm => hC1 m (Finset.mem_range.1 hm)) (fun m hm => hB1 m (Finset.mem_range.1 hm))
      (fun m hm => ha1 m (Finset.mem_range.1 hm)) (fun m hm => hb1 m (Finset.mem_range.1 hm))
      ha10 hb10
    simpa [Finset.card_range] using this
  have e2 : ‖S2' - S2‖ ≤ (d : ℝ) * (a2 * B2 + (C2 + a2) * b2) := by
    have := sum_mul_err (Finset.range d) (fun p => (endPolyP i c β K nE).coeff p)
      (fun p => ((endMomentFull (endRate c β K) p : ℝ) : ℂ)) z' w' C2 B2 a2 b2
      (fun m hm => hC2 m (Finset.mem_range.1 hm)) (fun m hm => hB2 m (Finset.mem_range.1 hm))
      (fun m hm => ha2 m (Finset.mem_range.1 hm)) (fun m hm => hb2 m (Finset.mem_range.1 hm))
      ha20 hb20
    simpa [Finset.card_range] using this
  have e3 : ‖S2'‖ ≤ (d : ℝ) * ((C2 + a2) * (B2 + b2)) := by
    have := sum_mul_norm_le (Finset.range d) z' w' (C2 + a2) (B2 + b2)
      (fun m hm => norm_le_add_of_sub_le _ _ C2 a2 (hC2 m (Finset.mem_range.1 hm))
        (ha2 m (Finset.mem_range.1 hm)))
      (fun m hm => norm_le_add_of_sub_le _ _ B2 b2 (hB2 m (Finset.mem_range.1 hm))
        (hb2 m (Finset.mem_range.1 hm)))
      (by linarith)
    simpa [Finset.card_range] using this
  have hph : ‖endPhase c β K‖ = 1 := endPhase_norm c β K
  have e4 : ‖ph' * S2' - endPhase c β K * S2‖ ≤
      a3 * ((d : ℝ) * ((C2 + a2) * (B2 + b2))) + (d : ℝ) * (a2 * B2 + (C2 + a2) * b2) := by
    have e : ph' * S2' - endPhase c β K * S2 =
        (ph' - endPhase c β K) * S2' + endPhase c β K * (S2' - S2) := by ring
    rw [e]
    refine (norm_add_le _ _).trans ?_
    rw [norm_mul, norm_mul, hph, one_mul]
    have h1 := mul_le_mul ha3 e3 (norm_nonneg _) ha30
    linarith
  rw [hA, hA']
  have e : S1' + Complex.I * (ph' * S2') - (S1 + Complex.I * (endPhase c β K * S2)) =
      (S1' - S1) + Complex.I * (ph' * S2' - endPhase c β K * S2) := by ring
  rw [e]
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul, Complex.norm_I, one_mul]
  nlinarith [e1, e4]

end ThreeTen
end DirichletDivisor
