import DirichletDivisor.Lipschitz

set_option linter.style.whitespace false

open Finset

namespace DirichletDivisor

/-- The symmetric second difference of the positive-part ramp is the tent kernel. -/
theorem ramp_second_difference (y h : ℝ) (hh : 0 ≤ h) :
    max (y + h) 0 - 2 * max y 0 + max (y - h) 0
      = max (h - |y|) 0 := by
  by_cases hleft : y ≤ -h
  · have hy : y ≤ 0 := by linarith
    have habs : h - |y| = h + y := by
      rw [abs_of_nonpos hy]
      ring
    simp only
      [max_eq_right (show y + h ≤ 0 by linarith),
       max_eq_right hy,
       max_eq_right (show y - h ≤ 0 by linarith),
       habs,
       max_eq_right (show h + y ≤ 0 by linarith)]
    ring
  · have hleft' : -h < y := lt_of_not_ge hleft
    by_cases hright : h ≤ y
    · have hy : 0 ≤ y := by linarith
      have habs : h - |y| = h - y := by
        rw [abs_of_nonneg hy]
      simp only
        [max_eq_left (show 0 ≤ y + h by linarith),
         max_eq_left hy,
         max_eq_left (show 0 ≤ y - h by linarith),
         habs,
         max_eq_right (show h - y ≤ 0 by linarith)]
      ring
    · have hright' : y < h := lt_of_not_ge hright
      by_cases hy : 0 ≤ y
      · have habs : h - |y| = h - y := by
          rw [abs_of_nonneg hy]
        simp only
          [max_eq_left (show 0 ≤ y + h by linarith),
           max_eq_left hy,
           max_eq_right (show y - h ≤ 0 by linarith),
           habs,
           max_eq_left (show 0 ≤ h - y by linarith)]
        ring
      · have hy' : y ≤ 0 := le_of_not_ge hy
        have habs : h - |y| = h + y := by
          rw [abs_of_nonpos hy']
          ring
        simp only
          [max_eq_left (show 0 ≤ y + h by linarith),
           max_eq_right hy',
           max_eq_right (show y - h ≤ 0 by linarith),
           habs,
           max_eq_left (show 0 ≤ h + y by linarith)]
        ring

/-- The second difference of the first Riesz mean is an exact divisor-weighted
tent sum. The cutoff hypotheses ensure that the finite ramp representation
covers all three arguments of R. -/
theorem R_second_difference (x h : ℝ) (hh : 0 ≤ h) (K : ℕ)
    (hplus : ⌊x + h⌋₊ ≤ K)
    (hcenter : ⌊x⌋₊ ≤ K)
    (hminus : ⌊x - h⌋₊ ≤ K) :
    R (x + h) - 2 * R x + R (x - h)
      = ∑ k ∈ Icc 1 K, (d k : ℝ) * max (h - |x - k|) 0 := by
  rw [R_eq_sum_max K (x + h) hplus,
      R_eq_sum_max K x hcenter,
      R_eq_sum_max K (x - h) hminus]
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro k hk
  have hramp := ramp_second_difference (x - (k : ℝ)) h hh
  calc
    (d k : ℝ) * max (x + h - k) 0
        - 2 * ((d k : ℝ) * max (x - k) 0)
        + (d k : ℝ) * max (x - h - k) 0
      = (d k : ℝ) *
          (max ((x - (k : ℝ)) + h) 0
            - 2 * max (x - (k : ℝ)) 0
            + max ((x - (k : ℝ)) - h) 0) := by
              congr 1 <;> congr 1 <;> ring
    _ = (d k : ℝ) * max (h - |x - k|) 0 := by
          rw [show x + h - (k : ℝ) = (x - (k : ℝ)) + h by ring,
              show x - h - (k : ℝ) = (x - (k : ℝ)) - h by ring] at hramp
          exact congrArg (fun z : ℝ => (d k : ℝ) * z) hramp

end DirichletDivisor
