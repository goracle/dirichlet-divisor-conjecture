import DirichletDivisor.DualBandTail

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- The truncation-tail envelope for the dual sums after keeping `k0` terms on each side:
two geometric-type sums, each carrying the extra factor `exp(-(c/2) √(T k0))`. -/
noncomputable def tailBd (K c T x : ℝ) (k0 : ℕ) : ℝ :=
  K * Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ))))
      * (Real.exp (-((c / 2 / 2) * Real.sqrt T)) * (1 + 768 / (c / 2) ^ 4))
    + 2 * K * Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ))))
      * (Real.exp (-((c / 2) * Real.sqrt (T * x)))
          + Real.exp (-((c / 2 / 2) * Real.sqrt (T / 2))) * (1 + 768 / (c / 2) ^ 4))

/-- Cutting a decaying kernel at `|ξ| ≥ T k0` yields a kernel with the same shape of decay,
with `K ↦ K e^{-(c/2)√(T k0)}` and `c ↦ c/2`. -/
theorem cut_decay (K c T : ℝ) (k0 : ℕ) (κ : ℝ → ℝ)
    (hκ : ∀ ξ, |κ ξ| ≤ K * Real.exp (-(c * Real.sqrt |ξ|)))
    (hK : 0 ≤ K) (hc : 0 < c) :
    ∃ κ' : ℝ → ℝ,
      (∀ ξ, T * (k0 : ℝ) ≤ |ξ| → κ' ξ = κ ξ) ∧
      ∀ ξ, |κ' ξ| ≤ (K * Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ)))))
          * Real.exp (-((c / 2) * Real.sqrt |ξ|)) := by
  classical
  refine ⟨fun ξ => if T * (k0 : ℝ) ≤ |ξ| then κ ξ else 0, ?_, ?_⟩
  · intro ξ h
    dsimp only
    rw [if_pos h]
  · intro ξ
    by_cases h : T * (k0 : ℝ) ≤ |ξ|
    · dsimp only
      rw [if_pos h]
      have h1 := hκ ξ
      have hs : Real.sqrt (T * (k0 : ℝ)) ≤ Real.sqrt |ξ| := Real.sqrt_le_sqrt h
      have hm : (c / 2) * Real.sqrt (T * (k0 : ℝ)) ≤ (c / 2) * Real.sqrt |ξ| :=
        mul_le_mul_of_nonneg_left hs (by linarith)
      have hexp : Real.exp (-(c * Real.sqrt |ξ|))
          ≤ Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ)))) * Real.exp (-((c / 2) * Real.sqrt |ξ|)) := by
        rw [← Real.exp_add]
        apply Real.exp_le_exp.2
        nlinarith [hm]
      calc |κ ξ| ≤ K * Real.exp (-(c * Real.sqrt |ξ|)) := h1
        _ ≤ K * (Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ))))
              * Real.exp (-((c / 2) * Real.sqrt |ξ|))) := mul_le_mul_of_nonneg_left hexp hK
        _ = _ := by ring
    · dsimp only
      rw [if_neg h, abs_zero]
      exact mul_nonneg (mul_nonneg hK (Real.exp_pos _).le) (Real.exp_pos _).le

/-- Tail on the `+` side, after skipping the first `k0` terms. -/
theorem plus_tail_shift (K c T x : ℝ) (κ : ℝ → ℝ)
    (hκ : ∀ ξ, |κ ξ| ≤ K * Real.exp (-(c * Real.sqrt |ξ|)))
    (hK : 0 ≤ K) (hc : 0 < c) (hT : 1 ≤ T) (hx : 0 ≤ x) (k0 n : ℕ) :
    ∑ k ∈ Finset.range n, |κ (T * (x + (k0 : ℝ) + ((k : ℝ) + 1)))|
      ≤ K * Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ))))
          * (Real.exp (-((c / 2 / 2) * Real.sqrt T)) * (1 + 768 / (c / 2) ^ 4)) := by
  obtain ⟨κ', hagree, hdec⟩ := cut_decay K c T k0 κ hκ hK hc
  have hT0 : 0 < T := by linarith
  have hK' : 0 ≤ K * Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ)))) :=
    mul_nonneg hK (Real.exp_pos _).le
  have hx' : 0 ≤ x + (k0 : ℝ) := by positivity
  have h := dual_plus_tail (K * Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ))))) (c / 2) T
    (x + (k0 : ℝ)) κ' hdec hK' (by linarith) hT hx' n
  have hcongr : ∑ k ∈ Finset.range n, |κ (T * (x + (k0 : ℝ) + ((k : ℝ) + 1)))|
      = ∑ k ∈ Finset.range n, |κ' (T * (x + (k0 : ℝ) + ((k : ℝ) + 1)))| := by
    apply Finset.sum_congr rfl
    intro k _
    have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
    have hnn : 0 ≤ T * (x + (k0 : ℝ) + ((k : ℝ) + 1)) := by positivity
    have hge : T * (k0 : ℝ) ≤ |T * (x + (k0 : ℝ) + ((k : ℝ) + 1))| := by
      rw [abs_of_nonneg hnn]
      exact mul_le_mul_of_nonneg_left (by linarith) hT0.le
    rw [hagree _ hge]
  rw [hcongr]
  exact h

/-- Tail on the `-` side, after skipping the first `k0` terms. -/
theorem minus_tail_shift (K c T x : ℝ) (κ : ℝ → ℝ)
    (hκ : ∀ ξ, |κ ξ| ≤ K * Real.exp (-(c * Real.sqrt |ξ|)))
    (hK : 0 ≤ K) (hc : 0 < c) (hT : 1 ≤ T) (hx : 0 ≤ x) (hx1 : x ≤ 1 / 2) (k0 n : ℕ) :
    ∑ k ∈ Finset.range n, |κ (T * (x - (k0 : ℝ) - ((k : ℝ) + 1)))|
      ≤ 2 * K * Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ))))
          * (Real.exp (-((c / 2) * Real.sqrt (T * x)))
              + Real.exp (-((c / 2 / 2) * Real.sqrt (T / 2))) * (1 + 768 / (c / 2) ^ 4)) := by
  obtain ⟨κ', hagree, hdec⟩ := cut_decay K c T k0 κ hκ hK hc
  have hT0 : 0 < T := by linarith
  have hK' : 0 ≤ K * Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ)))) :=
    mul_nonneg hK (Real.exp_pos _).le
  have hr : |(x - (k0 : ℝ)) - (((-(k0 : ℤ)) : ℤ) : ℝ)| ≤ 1 / 2 := by
    have : (x - (k0 : ℝ)) - (((-(k0 : ℤ)) : ℤ) : ℝ) = x := by push_cast; ring
    rw [this, abs_of_nonneg hx]
    exact hx1
  have hxr : |(x - (k0 : ℝ)) - (((-(k0 : ℤ)) : ℤ) : ℝ)| = x := by
    have : (x - (k0 : ℝ)) - (((-(k0 : ℤ)) : ℤ) : ℝ) = x := by push_cast; ring
    rw [this, abs_of_nonneg hx]
  have h := dual_minus_tail (K * Real.exp (-((c / 2) * Real.sqrt (T * (k0 : ℝ))))) (c / 2) T
    (x - (k0 : ℝ)) κ' hdec hK' (by linarith) hT (-(k0 : ℤ)) hr n
  rw [hxr] at h
  have hcongr : ∑ k ∈ Finset.range n, |κ (T * (x - (k0 : ℝ) - ((k : ℝ) + 1)))|
      = ∑ k ∈ Finset.range n, |κ' (T * (x - (k0 : ℝ) - ((k : ℝ) + 1)))| := by
    apply Finset.sum_congr rfl
    intro k _
    have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
    have hnp : T * (x - (k0 : ℝ) - ((k : ℝ) + 1)) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos hT0.le (by linarith)
    have hge : T * (k0 : ℝ) ≤ |T * (x - (k0 : ℝ) - ((k : ℝ) + 1))| := by
      rw [abs_of_nonpos hnp]
      nlinarith
    rw [hagree _ hge]
  rw [hcongr]
  refine h.trans (le_of_eq ?_)
  ring

/-- Both tails together, in the `tailBd` envelope. -/
theorem tailBd_nonneg (K c T x : ℝ) (k0 : ℕ) (hK : 0 ≤ K) (hT : 0 ≤ T) (hx : 0 ≤ x)
    (hc : 0 < c) : 0 ≤ tailBd K c T x k0 := by
  unfold tailBd
  have h1 : 0 ≤ 1 + 768 / (c / 2) ^ 4 := by positivity
  positivity

end ThreeTen
end DirichletDivisor
