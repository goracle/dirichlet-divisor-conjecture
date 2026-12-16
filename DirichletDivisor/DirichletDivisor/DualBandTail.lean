module
public import DirichletDivisor.DualSumBound

@[expose] public section
set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-! # The dual tail of one band

For a kernel `κ` with `|κ ξ| ≤ K exp(-c √|ξ|)`, the dual terms `κ(T(x ± (k+1)))`, `k = 0,1,…`,
sum to at most `K · (spike term + absolute constant · exp(-(c/2)√(T/2)))` where the spike term is
`exp(-c √(T · dist(x, ℤ)))`.  Nothing here uses the specific kernel. -/

theorem natAbs_cast_real (z : ℤ) : ((z.natAbs : ℕ) : ℝ) = |(z : ℝ)| := by
  rcases le_total 0 z with h | h
  · have h1 : ((z.natAbs : ℕ) : ℤ) = z := Int.natAbs_of_nonneg h
    have h2 : (((z.natAbs : ℕ) : ℤ) : ℝ) = (z : ℝ) := by rw [h1]
    rw [abs_of_nonneg (by exact_mod_cast h)]
    simpa using h2
  · have h1 : ((z.natAbs : ℕ) : ℤ) = -z := Int.ofNat_natAbs_of_nonpos h
    have h2 : (((z.natAbs : ℕ) : ℤ) : ℝ) = -(z : ℝ) := by rw [h1]; push_cast; ring
    rw [abs_of_nonpos (by exact_mod_cast h)]
    simpa using h2

/-- A function of `|k + 1 - r|` summed over `k < n` is at most twice the sum over `j`. -/
theorem sum_natAbs_sub_le (h : ℕ → ℝ) (hh : ∀ j, 0 ≤ h j) (r : ℤ) (n : ℕ) :
    ∑ k ∈ Finset.range n, h ((((k : ℤ) + 1) - r).natAbs)
      ≤ 2 * ∑ j ∈ Finset.range (n + r.natAbs + 2), h j := by
  set φ : ℕ → ℕ := fun k => (((k : ℤ) + 1) - r).natAbs with hφ
  set s1 := (Finset.range n).filter (fun k : ℕ => r ≤ (k : ℤ) + 1) with hs1
  set s2 := (Finset.range n).filter (fun k : ℕ => ¬ r ≤ (k : ℤ) + 1) with hs2
  have hsplit : ∑ k ∈ Finset.range n, h (φ k) = ∑ k ∈ s1, h (φ k) + ∑ k ∈ s2, h (φ k) :=
    (Finset.sum_filter_add_sum_filter_not _ _ _).symm
  have hmap : ∀ k ∈ Finset.range n, φ k ∈ Finset.range (n + r.natAbs + 2) := by
    intro k hk
    rw [Finset.mem_range] at hk ⊢
    simp only [hφ]
    omega
  have hinj1 : Set.InjOn φ (s1 : Set ℕ) := by
    intro a ha b hb hab
    simp only [hs1, Finset.coe_filter, Finset.mem_range, Set.mem_setOf_eq] at ha hb
    simp only [hφ] at hab
    omega
  have hinj2 : Set.InjOn φ (s2 : Set ℕ) := by
    intro a ha b hb hab
    simp only [hs2, Finset.coe_filter, Finset.mem_range, Set.mem_setOf_eq] at ha hb
    simp only [hφ] at hab
    omega
  have hb1 : ∑ k ∈ s1, h (φ k) ≤ ∑ j ∈ Finset.range (n + r.natAbs + 2), h j := by
    rw [← Finset.sum_image hinj1]
    apply Finset.sum_le_sum_of_subset_of_nonneg
    · intro j hj
      rw [Finset.mem_image] at hj
      obtain ⟨k, hk, rfl⟩ := hj
      exact hmap k (Finset.mem_filter.1 hk).1
    · intro j _ _
      exact hh j
  have hb2 : ∑ k ∈ s2, h (φ k) ≤ ∑ j ∈ Finset.range (n + r.natAbs + 2), h j := by
    rw [← Finset.sum_image hinj2]
    apply Finset.sum_le_sum_of_subset_of_nonneg
    · intro j hj
      rw [Finset.mem_image] at hj
      obtain ⟨k, hk, rfl⟩ := hj
      exact hmap k (Finset.mem_filter.1 hk).1
    · intro j _ _
      exact hh j
  rw [hsplit]
  linarith

/-- Dual terms on the `x - (k+1)` side, for `r` an integer within `1/2` of `x`. -/
theorem dual_minus_tail (K c T x : ℝ) (κ : ℝ → ℝ)
    (hκ : ∀ ξ, |κ ξ| ≤ K * Real.exp (-(c * Real.sqrt |ξ|)))
    (hK : 0 ≤ K) (hc : 0 < c) (hT : 1 ≤ T) (r : ℤ) (hr : |x - r| ≤ 1 / 2) (n : ℕ) :
    ∑ k ∈ Finset.range n, |κ (T * (x - ((k : ℝ) + 1)))|
      ≤ 2 * K * (Real.exp (-(c * Real.sqrt (T * |x - r|)))
          + Real.exp (-((c / 2) * Real.sqrt (T / 2))) * (1 + 768 / c ^ 4)) := by
  have hT0 : 0 < T := by linarith
  set Q : ℕ → ℝ := fun j => if j = 0 then Real.exp (-(c * Real.sqrt (T * |x - r|)))
    else Real.exp (-(c * Real.sqrt (T / 2 + T * (((j - 1 : ℕ)) : ℝ)))) with hQ
  have hQnn : ∀ j, 0 ≤ Q j := fun j => by
    simp only [hQ]; split_ifs <;> exact (Real.exp_pos _).le
  have hterm : ∀ k : ℕ, |κ (T * (x - ((k : ℝ) + 1)))|
      ≤ K * Q ((((k : ℤ) + 1) - r).natAbs) := by
    intro k
    have h1 := hκ (T * (x - ((k : ℝ) + 1)))
    rw [abs_mul, abs_of_pos hT0] at h1
    refine h1.trans (mul_le_mul_of_nonneg_left ?_ hK)
    set j := (((k : ℤ) + 1) - r).natAbs with hj
    have hjr : (j : ℝ) = |((k : ℝ) + 1) - r| := by
      rw [hj, natAbs_cast_real]
      push_cast
      rfl
    by_cases hj0 : j = 0
    · have hz : (((k : ℤ) + 1) - r) = 0 := by omega
      have hz' : ((k : ℝ) + 1) = r := by
        have : (((k : ℤ) + 1 - r : ℤ) : ℝ) = 0 := by rw [hz]; simp
        push_cast at this
        linarith
      simp only [hQ, if_pos hj0]
      rw [hz', abs_sub_comm]
    · simp only [hQ, if_neg hj0]
      apply Real.exp_le_exp.2
      have hj1 : (1 : ℝ) ≤ (j : ℝ) := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr hj0
      have hcast : (((j - 1 : ℕ)) : ℝ) = (j : ℝ) - 1 := by
        rw [Nat.cast_sub (by omega)]; simp
      have hlow : (j : ℝ) - 1 / 2 ≤ |x - ((k : ℝ) + 1)| := by
        have h3 : |((k : ℝ) + 1) - r| ≤ |x - ((k : ℝ) + 1)| + |x - r| := by
          calc |((k : ℝ) + 1) - r| = |(x - r) - (x - ((k : ℝ) + 1))| := by ring_nf
            _ ≤ |x - r| + |x - ((k : ℝ) + 1)| := abs_sub _ _
            _ = |x - ((k : ℝ) + 1)| + |x - r| := add_comm _ _
        linarith
      have hmono : Real.sqrt (T / 2 + T * ((j : ℝ) - 1)) ≤ Real.sqrt (T * |x - ((k : ℝ) + 1)|) := by
        apply Real.sqrt_le_sqrt
        nlinarith
      rw [hcast]
      have := mul_le_mul_of_nonneg_left hmono hc.le
      linarith
  have hS : ∑ k ∈ Finset.range n, |κ (T * (x - ((k : ℝ) + 1)))|
      ≤ K * ∑ k ∈ Finset.range n, Q ((((k : ℤ) + 1) - r).natAbs) := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum (fun k _ => hterm k)
  have hR := sum_natAbs_sub_le Q hQnn r n
  have hN : ∑ j ∈ Finset.range (n + r.natAbs + 2), Q j
      ≤ Real.exp (-(c * Real.sqrt (T * |x - r|)))
        + Real.exp (-((c / 2) * Real.sqrt (T / 2))) * (1 + 768 / c ^ 4) := by
    obtain ⟨N', hN'⟩ : ∃ N', n + r.natAbs + 2 = N' + 1 := ⟨n + r.natAbs + 1, by omega⟩
    rw [hN', Finset.sum_range_succ']
    have h0 : Q 0 = Real.exp (-(c * Real.sqrt (T * |x - r|))) := by simp [hQ]
    have hsh : ∑ j ∈ Finset.range N', Q (j + 1)
        = ∑ j ∈ Finset.range N', Real.exp (-(c * Real.sqrt (T / 2 + T * (j : ℝ)))) := by
      apply Finset.sum_congr rfl
      intro j _
      simp [hQ]
    rw [hsh, h0]
    have := sum_range_exp_sqrt_le c T (T / 2) hc hT (by positivity) N'
    linarith
  calc ∑ k ∈ Finset.range n, |κ (T * (x - ((k : ℝ) + 1)))|
      ≤ K * ∑ k ∈ Finset.range n, Q ((((k : ℤ) + 1) - r).natAbs) := hS
    _ ≤ K * (2 * ∑ j ∈ Finset.range (n + r.natAbs + 2), Q j) :=
        mul_le_mul_of_nonneg_left hR hK
    _ ≤ K * (2 * (Real.exp (-(c * Real.sqrt (T * |x - r|)))
          + Real.exp (-((c / 2) * Real.sqrt (T / 2))) * (1 + 768 / c ^ 4))) := by
        apply mul_le_mul_of_nonneg_left _ hK
        linarith
    _ = 2 * K * (Real.exp (-(c * Real.sqrt (T * |x - r|)))
          + Real.exp (-((c / 2) * Real.sqrt (T / 2))) * (1 + 768 / c ^ 4)) := by ring

/-- Dual terms on the `x + (k+1)` side (`x ≥ 0`). -/
theorem dual_plus_tail (K c T x : ℝ) (κ : ℝ → ℝ)
    (hκ : ∀ ξ, |κ ξ| ≤ K * Real.exp (-(c * Real.sqrt |ξ|)))
    (hK : 0 ≤ K) (hc : 0 < c) (hT : 1 ≤ T) (hx : 0 ≤ x) (n : ℕ) :
    ∑ k ∈ Finset.range n, |κ (T * (x + ((k : ℝ) + 1)))|
      ≤ K * (Real.exp (-((c / 2) * Real.sqrt T)) * (1 + 768 / c ^ 4)) := by
  have hT0 : 0 < T := by linarith
  have hterm : ∀ k : ℕ, |κ (T * (x + ((k : ℝ) + 1)))|
      ≤ K * Real.exp (-(c * Real.sqrt (T + T * (k : ℝ)))) := by
    intro k
    have h1 := hκ (T * (x + ((k : ℝ) + 1)))
    have hpos : 0 ≤ T * (x + ((k : ℝ) + 1)) := by positivity
    rw [abs_of_nonneg hpos] at h1
    refine h1.trans (mul_le_mul_of_nonneg_left ?_ hK)
    apply Real.exp_le_exp.2
    have : Real.sqrt (T + T * (k : ℝ)) ≤ Real.sqrt (T * (x + ((k : ℝ) + 1))) := by
      apply Real.sqrt_le_sqrt
      nlinarith [mul_nonneg hT0.le hx]
    have := mul_le_mul_of_nonneg_left this hc.le
    linarith
  calc ∑ k ∈ Finset.range n, |κ (T * (x + ((k : ℝ) + 1)))|
      ≤ ∑ k ∈ Finset.range n, K * Real.exp (-(c * Real.sqrt (T + T * (k : ℝ)))) :=
        Finset.sum_le_sum (fun k _ => hterm k)
    _ = K * ∑ k ∈ Finset.range n, Real.exp (-(c * Real.sqrt (T + T * (k : ℝ)))) := by
        rw [Finset.mul_sum]
    _ ≤ K * (Real.exp (-((c / 2) * Real.sqrt T)) * (1 + 768 / c ^ 4)) :=
        mul_le_mul_of_nonneg_left (sum_range_exp_sqrt_le c T T hc hT hT0.le n) hK

end ThreeTen
end DirichletDivisor
