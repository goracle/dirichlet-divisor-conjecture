module

public import Mathlib

@[expose] public section



set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-! # Summing the exponentially decaying dual terms

The dual sum of the band identity has terms `T⁻¹ κ(T(x ± k))` with
`|κ(ξ)| ≤ C exp(-c √|ξ|)`.  Along an arithmetic progression of arguments `A + T j` (`j = 0, 1, …`),
the terms sum to at most `exp(-(c/2)√A) · (1 + 768/c⁴)`: the first term already carries the
decay, and the remaining progression only costs an absolute constant. -/

theorem exp_neg_le_inv_pow_four (u : ℝ) (hu : 0 < u) : Real.exp (-u) ≤ 24 / u ^ 4 := by
  have h := Real.pow_div_factorial_le_exp u hu.le 4
  have h24 : ((Nat.factorial 4 : ℕ) : ℝ) = 24 := by norm_num [Nat.factorial]
  rw [h24] at h
  have hp : 0 < u ^ 4 / 24 := by positivity
  rw [Real.exp_neg, ← one_div]
  calc 1 / Real.exp u ≤ 1 / (u ^ 4 / 24) := one_div_le_one_div_of_le hp h
    _ = 24 / u ^ 4 := by field_simp

theorem exp_sqrt_split (c A B : ℝ) (hc : 0 ≤ c) (hA : 0 ≤ A) (hB : 0 ≤ B) :
    Real.exp (-(c * Real.sqrt (A + B)))
      ≤ Real.exp (-((c / 2) * Real.sqrt A)) * Real.exp (-((c / 2) * Real.sqrt B)) := by
  rw [← Real.exp_add]
  apply Real.exp_le_exp.2
  have hsA := Real.sq_sqrt hA
  have hsB := Real.sq_sqrt hB
  have hnA := Real.sqrt_nonneg A
  have hnB := Real.sqrt_nonneg B
  have hsq : ((Real.sqrt A + Real.sqrt B) / 2) ^ 2 ≤ A + B := by
    nlinarith [sq_nonneg (Real.sqrt A - Real.sqrt B)]
  have hroot : (Real.sqrt A + Real.sqrt B) / 2 ≤ Real.sqrt (A + B) := by
    calc (Real.sqrt A + Real.sqrt B) / 2
        = Real.sqrt (((Real.sqrt A + Real.sqrt B) / 2) ^ 2) :=
          (Real.sqrt_sq (by positivity)).symm
      _ ≤ Real.sqrt (A + B) := Real.sqrt_le_sqrt hsq
  nlinarith [mul_le_mul_of_nonneg_left hroot hc]

theorem sum_range_inv_succ_sq_le_two (m : ℕ) :
    ∑ j ∈ Finset.range m, (1 : ℝ) / ((j : ℝ) + 1) ^ 2 ≤ 2 := by
  rcases Nat.eq_zero_or_pos m with h0 | hm
  · subst h0
    simp
  · have key : ∀ k : ℕ, 1 ≤ k →
        ∑ j ∈ Finset.range k, (1 : ℝ) / ((j : ℝ) + 1) ^ 2 ≤ 2 - 1 / (k : ℝ) := by
      intro k hk
      induction k, hk using Nat.le_induction with
      | base => norm_num
      | succ k hk ih =>
        rw [Finset.sum_range_succ]
        have hk' : (1 : ℝ) ≤ k := by exact_mod_cast hk
        have h1 : (1 : ℝ) / ((k : ℝ) + 1) ^ 2 ≤ 1 / ((k : ℝ) * ((k : ℝ) + 1)) :=
          one_div_le_one_div_of_le (by positivity) (by nlinarith)
        have h2 : (1 : ℝ) / ((k : ℝ) * ((k : ℝ) + 1)) = 1 / (k : ℝ) - 1 / ((k : ℝ) + 1) := by
          field_simp
          ring
        push_cast
        linarith
    have := key m hm
    have hpos : 0 ≤ 1 / (m : ℝ) := by positivity
    linarith

theorem sum_range_exp_sqrt_le (c T A : ℝ) (hc : 0 < c) (hT : 1 ≤ T) (hA : 0 ≤ A) (n : ℕ) :
    ∑ j ∈ Finset.range n, Real.exp (-(c * Real.sqrt (A + T * (j : ℝ))))
      ≤ Real.exp (-((c / 2) * Real.sqrt A)) * (1 + 768 / c ^ 4) := by
  set E := Real.exp (-((c / 2) * Real.sqrt A)) with hE
  have hEpos : 0 < E := Real.exp_pos _
  set e : ℕ → ℝ := fun j => if j = 0 then 1 else 384 / (c ^ 4 * (j : ℝ) ^ 2) with he
  have hT0 : 0 ≤ T := by linarith
  have hterm : ∀ j : ℕ,
      Real.exp (-(c * Real.sqrt (A + T * (j : ℝ)))) ≤ E * e j := by
    intro j
    have hB : 0 ≤ T * (j : ℝ) := mul_nonneg hT0 (Nat.cast_nonneg _)
    have h1 := exp_sqrt_split c A (T * (j : ℝ)) hc.le hA hB
    have h2 : Real.exp (-((c / 2) * Real.sqrt (T * (j : ℝ)))) ≤ e j := by
      by_cases hj : j = 0
      · subst hj
        simp [he]
      · have hjpos : (1 : ℝ) ≤ (j : ℝ) := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr hj
        have hTj : 0 < T * (j : ℝ) := by positivity
        have hsq : 0 < Real.sqrt (T * (j : ℝ)) := Real.sqrt_pos.2 hTj
        have hu : 0 < (c / 2) * Real.sqrt (T * (j : ℝ)) := by positivity
        have h3 := exp_neg_le_inv_pow_four _ hu
        have hsq2 : Real.sqrt (T * (j : ℝ)) ^ 2 = T * (j : ℝ) := Real.sq_sqrt hTj.le
        have h4 : ((c / 2) * Real.sqrt (T * (j : ℝ))) ^ 4 = c ^ 4 / 16 * (T * (j : ℝ)) ^ 2 := by
          have : Real.sqrt (T * (j : ℝ)) ^ 4 = (T * (j : ℝ)) ^ 2 := by
            rw [show (4 : ℕ) = 2 * 2 by norm_num, pow_mul, hsq2]
          calc ((c / 2) * Real.sqrt (T * (j : ℝ))) ^ 4
              = (c / 2) ^ 4 * Real.sqrt (T * (j : ℝ)) ^ 4 := by rw [mul_pow]
            _ = c ^ 4 / 16 * (T * (j : ℝ)) ^ 2 := by rw [this]; ring
        rw [h4] at h3
        have h5 : (j : ℝ) ^ 2 ≤ (T * (j : ℝ)) ^ 2 := by
          apply pow_le_pow_left₀ (Nat.cast_nonneg _)
          nlinarith
        have h6 : 24 / (c ^ 4 / 16 * (T * (j : ℝ)) ^ 2) ≤ 384 / (c ^ 4 * (j : ℝ) ^ 2) := by
          have hc4 : 0 < c ^ 4 := by positivity
          have hj2 : 0 < (j : ℝ) ^ 2 := by positivity
          rw [div_le_div_iff₀ (by positivity) (by positivity)]
          nlinarith [mul_le_mul_of_nonneg_left h5 hc4.le]
        simp only [he, if_neg hj]
        exact h3.trans h6
    calc Real.exp (-(c * Real.sqrt (A + T * (j : ℝ))))
        ≤ E * Real.exp (-((c / 2) * Real.sqrt (T * (j : ℝ)))) := h1
      _ ≤ E * e j := mul_le_mul_of_nonneg_left h2 hEpos.le
  calc ∑ j ∈ Finset.range n, Real.exp (-(c * Real.sqrt (A + T * (j : ℝ))))
      ≤ ∑ j ∈ Finset.range n, E * e j := Finset.sum_le_sum (fun j _ => hterm j)
    _ = E * ∑ j ∈ Finset.range n, e j := by rw [Finset.mul_sum]
    _ ≤ E * (1 + 768 / c ^ 4) := by
        apply mul_le_mul_of_nonneg_left _ hEpos.le
        rcases n with _ | m
        · simp
          positivity
        · rw [Finset.sum_range_succ']
          have hc4 : 0 < c ^ 4 := by positivity
          have h0 : e 0 = 1 := by simp [he]
          have hs : ∑ j ∈ Finset.range m, e (j + 1)
              = (384 / c ^ 4) * ∑ j ∈ Finset.range m, (1 : ℝ) / ((j : ℝ) + 1) ^ 2 := by
            rw [Finset.mul_sum]
            apply Finset.sum_congr rfl
            intro j _
            simp only [he, if_neg (Nat.succ_ne_zero j)]
            push_cast
            field_simp
          rw [hs, h0]
          have h2 := sum_range_inv_succ_sq_le_two m
          have : (384 / c ^ 4) * ∑ j ∈ Finset.range m, (1 : ℝ) / ((j : ℝ) + 1) ^ 2
              ≤ (384 / c ^ 4) * 2 :=
            mul_le_mul_of_nonneg_left h2 (by positivity)
          have h768 : 768 / c ^ 4 = (384 / c ^ 4) * 2 := by ring
          linarith

/-- The infinite progression sum (all terms are nonnegative, partial sums are bounded). -/
theorem summable_exp_sqrt (c T A : ℝ) (hc : 0 < c) (hT : 1 ≤ T) (hA : 0 ≤ A) :
    Summable (fun j : ℕ => Real.exp (-(c * Real.sqrt (A + T * (j : ℝ))))) :=
  summable_of_sum_range_le (fun _ => (Real.exp_pos _).le)
    (sum_range_exp_sqrt_le c T A hc hT hA)

theorem tsum_exp_sqrt_le (c T A : ℝ) (hc : 0 < c) (hT : 1 ≤ T) (hA : 0 ≤ A) :
    ∑' j : ℕ, Real.exp (-(c * Real.sqrt (A + T * (j : ℝ))))
      ≤ Real.exp (-((c / 2) * Real.sqrt A)) * (1 + 768 / c ^ 4) :=
  Real.tsum_le_of_sum_range_le (fun _ => (Real.exp_pos _).le)
    (sum_range_exp_sqrt_le c T A hc hT hA)

end ThreeTen
end DirichletDivisor
