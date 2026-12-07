import DirichletDivisor.HigherSplineTransition

set_option linter.style.whitespace false

namespace DirichletDivisor

/-! ## Part III (band decomposition of the transition sum)

`∑_{v=1}^{sh-1} d(T+v) Φ(-v) = ∑_{j<s} ∑_{jh<v≤(j+1)h} d(T+v) P_j(v)`.
The endpoint `v = sh` has weight `Φ(-sh) = 0`, so including it is harmless. -/

theorem Icc_one_eq_Ioc_zero (N : ℕ) : Finset.Icc 1 N = Finset.Ioc 0 N := by
  ext v
  simp only [Finset.mem_Icc, Finset.mem_Ioc]
  omega

theorem block_sum_Ioc (G : ℕ → ℚ) (h n : ℕ) :
    ∑ v ∈ Finset.Ioc 0 (n * h), G v
      = ∑ j ∈ Finset.range n, ∑ v ∈ Finset.Ioc (j * h) ((j + 1) * h), G v := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, ← ih]
    exact (Finset.sum_Ioc_consecutive G (Nat.zero_le _)
      (Nat.mul_le_mul_right h (Nat.le_succ n))).symm

theorem transition_sum_eq_bands (s h T : ℕ) (hs : 1 ≤ s) (hh : 0 < h) :
    ∑ v ∈ Finset.Icc 1 (s * h - 1), (d (T + v) : ℚ) * higherSpline s h (-(v : ℚ))
      = ∑ j ∈ Finset.range s, ∑ v ∈ Finset.Ioc (j * h) ((j + 1) * h),
          (d (T + v) : ℚ) * higherSplineBand s h j (v : ℚ) := by
  have hpos : 0 < s * h := Nat.mul_pos hs hh
  set G : ℕ → ℚ := fun v => (d (T + v) : ℚ) * higherSpline s h (-(v : ℚ)) with hG
  have hlast : G (s * h) = 0 := by
    simp only [hG]
    rw [higherSpline_of_le_neg s h hs hh _ (by simp), mul_zero]
  have h1 : ∑ v ∈ Finset.Icc 1 (s * h - 1), G v = ∑ v ∈ Finset.Icc 1 (s * h), G v := by
    have e2 : s * h - 1 + 1 = s * h := by omega
    have := Finset.sum_Icc_succ_top (show 1 ≤ s * h - 1 + 1 by omega) G
    rw [e2, hlast, add_zero] at this
    exact this.symm
  rw [h1, Icc_one_eq_Ioc_zero, block_sum_Ioc G h s]
  refine Finset.sum_congr rfl (fun j _ => Finset.sum_congr rfl (fun v hv => ?_))
  have hv' := Finset.mem_Ioc.mp hv
  have c1 : ((j * h : ℕ) : ℚ) < (v : ℚ) := by exact_mod_cast hv'.1
  have c2 : (v : ℚ) ≤ (((j + 1) * h : ℕ) : ℚ) := by exact_mod_cast hv'.2
  push_cast at c1 c2
  simp only [hG]
  rw [higherSpline_neg_eq_band s h j hs (v : ℚ) c1 c2]

/-- Exact correction decomposition: the correction pair-sum equals the band sum. -/
theorem correction_pair_sum_eq_bands (s h T : ℕ) (hs : 1 ≤ s) (hh : 0 < h) :
    ∑ x ∈ Finset.Icc 1 (T + (s * h - 1)),
        ∑ y ∈ Finset.Icc 1 ((T + (s * h - 1)) / x),
          higherSplineCorrection s h ((T : ℚ) - ((x * y : ℕ) : ℚ))
      = ∑ j ∈ Finset.range s, ∑ v ∈ Finset.Ioc (j * h) ((j + 1) * h),
          (d (T + v) : ℚ) * higherSplineBand s h j (v : ℚ) := by
  have hpair : ∑ x ∈ Finset.Icc 1 (T + (s * h - 1)),
        ∑ y ∈ Finset.Icc 1 ((T + (s * h - 1)) / x),
          higherSplineCorrection s h ((T : ℚ) - ((x * y : ℕ) : ℚ))
      = ∑ m ∈ Finset.Icc 1 (T + (s * h - 1)),
          (d m : ℚ) * higherSplineCorrection s h ((T : ℚ) - (m : ℚ)) :=
    sum_pairs_eq_sum_d_rat (T + (s * h - 1))
      (fun k => higherSplineCorrection s h ((T : ℚ) - (k : ℚ)))
  rw [hpair, sum_Icc_split_add
    (fun m => (d m : ℚ) * higherSplineCorrection s h ((T : ℚ) - (m : ℚ))) T (s * h - 1)]
  have hA : ∑ k ∈ Finset.Icc 1 T, (d k : ℚ) * higherSplineCorrection s h ((T : ℚ) - (k : ℚ))
      = 0 := by
    refine Finset.sum_eq_zero (fun k hk => ?_)
    have hk' : (k : ℚ) ≤ (T : ℚ) := by exact_mod_cast (Finset.mem_Icc.mp hk).2
    rw [higherSplineCorrection_of_nonneg s h hs hh _ (by linarith), mul_zero]
  have hB : ∑ v ∈ Finset.Icc 1 (s * h - 1),
        (d (T + v) : ℚ) * higherSplineCorrection s h ((T : ℚ) - ((T + v : ℕ) : ℚ))
      = ∑ v ∈ Finset.Icc 1 (s * h - 1), (d (T + v) : ℚ) * higherSpline s h (-(v : ℚ)) := by
    refine Finset.sum_congr rfl (fun v _ => ?_)
    have e : (T : ℚ) - ((T + v : ℕ) : ℚ) = -(v : ℚ) := by
      push_cast
      ring
    rw [e]
    unfold higherSplineCorrection
    have hm : max (-(v : ℚ)) 0 = 0 := max_eq_right (by
      have : (0 : ℚ) ≤ (v : ℚ) := Nat.cast_nonneg v
      linarith)
    rw [hm, sub_zero]
  rw [hA, zero_add, hB, transition_sum_eq_bands s h T hs hh]

/-- Finite transition formula with the correction expressed through the exact bands. -/
theorem riesz1_transition_band_formula (s h T : ℕ) (hs : 1 ≤ s) (hh : 0 < h) :
    riesz1Q T
      = (∑ x ∈ Finset.Icc 1 (T + (s * h - 1)),
          ∑ y ∈ Finset.Icc 1 ((T + (s * h - 1)) / x),
            splineWeight s h T ((x : ℤ) * (y : ℤ)))
        - ∑ j ∈ Finset.range s, ∑ v ∈ Finset.Ioc (j * h) ((j + 1) * h),
            (d (T + v) : ℚ) * higherSplineBand s h j (v : ℚ) := by
  rw [riesz1_transition_formula s h T hs hh, transition_sum_eq_bands s h T hs hh]

end DirichletDivisor
