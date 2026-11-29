import DirichletDivisor.Sladkey.Leaves

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: summing the leaf counts over the roots (harmonic sum)

Per root `s`, `leaves_sqrt_bound` gives `L √L ≤ A_s/2`.  With the cited root-span input
`A_s² s³ ≤ 4 γ³ t³`  (i.e. `A_s ≤ 2γ t^(3/2) / s^(3/2)`, the note's `A_a ≤ √n/(2 r^(3/2))` with
`n = t³`), this gives `L_s ≤ γ t / s`, and the sum over `s ≤ R` is `≤ γ t (1 + ln R)`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem leaf_le_of_span (x A s γ t : ℝ) (hx : 0 ≤ x) (hxs : x * Real.sqrt x ≤ A / 2)
    (hs : 0 < s) (hγ : 0 ≤ γ) (ht : 0 ≤ t) (hA : A ^ 2 * s ^ 3 ≤ 4 * γ ^ 3 * t ^ 3) :
    x ≤ γ * t / s := by
  have h0 : 0 ≤ x * Real.sqrt x := mul_nonneg hx (Real.sqrt_nonneg _)
  have h1 : x ^ 3 = (x * Real.sqrt x) ^ 2 := by
    calc x ^ 3 = x ^ 2 * x := by ring
      _ = x ^ 2 * (Real.sqrt x) ^ 2 := by rw [Real.sq_sqrt hx]
      _ = (x * Real.sqrt x) ^ 2 := by ring
  have h2 : (x * Real.sqrt x) ^ 2 ≤ (A / 2) ^ 2 := pow_le_pow_left₀ h0 hxs 2
  rw [le_div_iff₀ hs]
  by_contra hcon
  push_neg at hcon
  have h3 : (γ * t) ^ 3 < (x * s) ^ 3 := pow_lt_pow_left₀ hcon (mul_nonneg hγ ht) (by norm_num)
  have h4 : (x * s) ^ 3 = x ^ 3 * s ^ 3 := by ring
  have hs3 : 0 < s ^ 3 := by positivity
  have h5 : x ^ 3 * s ^ 3 ≤ (A / 2) ^ 2 * s ^ 3 := mul_le_mul_of_nonneg_right (h1 ▸ h2) hs3.le
  nlinarith [h3, h4, h5, hA]

theorem harmonic_real_le (R : ℕ) :
    (∑ s ∈ Finset.Icc 1 R, (1 / (s : ℝ))) ≤ 1 + Real.log R := by
  have := harmonic_le_one_add_log R
  rw [harmonic_eq_sum_Icc] at this
  push_cast at this
  simpa [one_div] using this

/-- **Leaf count over all roots**: `∑_s L_s ≤ γ t (1 + ln R)`. -/
theorem leaf_sum_bound (n C F : ℕ) (root : ℕ → Node) (rs : Finset ℕ) (R : ℕ)
    (hrs : rs ⊆ Finset.Icc 1 R) (t γ : ℝ) (ht : 0 ≤ t) (hγ : 0 ≤ γ)
    (hT : ∀ s ∈ rs, TreeMono n C F (root s))
    (hN : ∀ s ∈ rs, 0 < (root s).w ∧ 0 < (root s).h ∧ 0 < (root s).F.b1 ∧ 0 < (root s).F.b2)
    (hA : ∀ s ∈ rs, (spanX (root s) : ℝ) ^ 2 * (s : ℝ) ^ 3 ≤ 4 * γ ^ 3 * t ^ 3) :
    (∑ s ∈ rs, ((run n C F (root s)).leaves : ℝ)) ≤ γ * t * (1 + Real.log R) := by
  have hpt : ∀ s ∈ rs, ((run n C F (root s)).leaves : ℝ) ≤ γ * t * (1 / (s : ℝ)) := by
    intro s hs
    have hs1 : 1 ≤ s := (Finset.mem_Icc.mp (hrs hs)).1
    have hspos : (0 : ℝ) < s := by exact_mod_cast hs1
    have := leaf_le_of_span ((run n C F (root s)).leaves : ℝ) (spanX (root s) : ℝ) s γ t
      (Nat.cast_nonneg _) (leaves_sqrt_bound n C F (root s) (hT s hs) (hN s hs)) hspos hγ ht
      (hA s hs)
    calc ((run n C F (root s)).leaves : ℝ) ≤ γ * t / s := this
      _ = γ * t * (1 / (s : ℝ)) := by ring
  calc (∑ s ∈ rs, ((run n C F (root s)).leaves : ℝ))
      ≤ ∑ s ∈ rs, γ * t * (1 / (s : ℝ)) := Finset.sum_le_sum hpt
    _ = γ * t * ∑ s ∈ rs, (1 / (s : ℝ)) := by rw [Finset.mul_sum]
    _ ≤ γ * t * ∑ s ∈ Finset.Icc 1 R, (1 / (s : ℝ)) := by
        apply mul_le_mul_of_nonneg_left _ (mul_nonneg hγ ht)
        apply Finset.sum_le_sum_of_subset_of_nonneg hrs
        intro i _ _
        positivity
    _ ≤ γ * t * (1 + Real.log R) :=
        mul_le_mul_of_nonneg_left (harmonic_real_le R) (mul_nonneg hγ ht)

/-- **Total work, upper bound**: fallback bound `Ub` plus `2(1+C) γ t (1 + ln R)`, and with
`R ≤ c' t`, `n = t³`: `2(1+C) γ t (1 + ln c' + ln n / 3)`. -/
theorem total_work_upper (n C F : ℕ) (hC : 1 ≤ C) (root : ℕ → Node) (rs : Finset ℕ) (R : ℕ)
    (hrs : rs ⊆ Finset.Icc 1 R) (t γ c' : ℝ) (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (hγ : 0 ≤ γ)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (hT : ∀ s ∈ rs, TreeMono n C F (root s))
    (hN : ∀ s ∈ rs, 0 < (root s).w ∧ 0 < (root s).h ∧ 0 < (root s).F.b1 ∧ 0 < (root s).F.b2)
    (hA : ∀ s ∈ rs, (spanX (root s) : ℝ) ^ 2 * (s : ℝ) ^ 3 ≤ 4 * γ ^ 3 * t ^ 3)
    (hst : ∀ s ∈ rs, stubs n C F (root s) = 0) (Ub : ℝ)
    (hfb : (∑ s ∈ rs, (runFb n C F (root s) : ℝ)) ≤ Ub) :
    (∑ s ∈ rs, ((run n C F (root s)).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) * (γ * t * (1 + (Real.log c' + Real.log n / 3))) + Ub := by
  have hL := leaf_sum_bound n C F root rs R hrs t γ ht.le hγ hT hN hA
  have hRpos : (0 : ℝ) < R := by exact_mod_cast hR0
  have hc' : 0 < c' := by
    by_contra h
    push_neg at h
    nlinarith [mul_nonpos_of_nonpos_of_nonneg h ht.le]
  have hlogR : Real.log R ≤ Real.log c' + Real.log n / 3 := by
    have h1 : Real.log R ≤ Real.log (c' * t) := Real.log_le_log hRpos hRt
    rw [Real.log_mul hc'.ne' ht.ne'] at h1
    have h2 : Real.log (n : ℝ) = 3 * Real.log t := by
      rw [hn, Real.log_pow]; norm_num
    linarith
  have hL' : (∑ s ∈ rs, ((run n C F (root s)).leaves : ℝ)) ≤
      γ * t * (1 + (Real.log c' + Real.log n / 3)) :=
    hL.trans (mul_le_mul_of_nonneg_left (by linarith) (mul_nonneg hγ ht.le))
  exact total_work_sum_bound n C hC root rs F hst _ Ub hL' hfb

end Sladkey
end DirichletDivisor
