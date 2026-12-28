import Mathlib

set_option linter.style.whitespace false

namespace DirichletDivisor

open Finset Complex

/-! # Moment-table identity (paper eq. (11))

`e(q k^j / K^j)` depends on `q` only modulo `K^j`, so a block sum with polynomial phase
`∑_{j≤R} q_j (k/K)^j` and polynomial amplitude `∑ h_r (k/K)^r` is a combination of the moments
`T_r(K; q̄) = ∑_{k<K} (k/K)^r e(∑_j q̄_j (k/K)^j)` with residues `q̄_j = q_j mod K^j`. -/

/-- `e(x) = exp(2πi x)`. -/
noncomputable def eC (x : ℝ) : ℂ := Complex.exp (2 * Real.pi * x * Complex.I)

/-- The moment table entry. -/
noncomputable def momT (K R r : ℕ) (q : ℕ → ℤ) : ℂ :=
  ∑ k ∈ range K, ((k : ℂ) / K) ^ r * eC (∑ j ∈ range (R + 1), (q j : ℝ) * ((k : ℝ) / K) ^ j)

theorem eC_add_int (x : ℝ) (m : ℤ) : eC (x + m) = eC x := by
  unfold eC
  have : (2 * Real.pi * ((x + m : ℝ) : ℂ) * Complex.I)
      = 2 * Real.pi * x * Complex.I + (m : ℂ) * (2 * Real.pi * Complex.I) := by
    push_cast; ring
  rw [this, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]

/-- Residues: if `q' j ≡ q j (mod K^j)` the moment table is unchanged. -/
theorem momT_congr (K R r : ℕ) (hK : 0 < K) (q q' : ℕ → ℤ)
    (h : ∀ j, ((K : ℤ) ^ j) ∣ q j - q' j) : momT K R r q = momT K R r q' := by
  unfold momT
  refine Finset.sum_congr rfl fun k _ => ?_
  have key : ∀ j, ∃ m : ℤ, (q j : ℝ) * ((k : ℝ) / K) ^ j
      = (q' j : ℝ) * ((k : ℝ) / K) ^ j + m * (k : ℝ) ^ j := by
    intro j
    obtain ⟨c, hc⟩ := h j
    refine ⟨c, ?_⟩
    have hKr : (K : ℝ) ≠ 0 := by exact_mod_cast hK.ne'
    have h1 : q j = q' j + c * (K : ℤ) ^ j := by linarith
    have : (q j : ℝ) = q' j + c * (K : ℝ) ^ j := by
      have := congrArg (fun z : ℤ => (z : ℝ)) h1
      simpa using this
    rw [this, div_pow]; field_simp
  choose m hm using key
  have : ∑ j ∈ range (R + 1), (q j : ℝ) * ((k : ℝ) / K) ^ j
      = (∑ j ∈ range (R + 1), (q' j : ℝ) * ((k : ℝ) / K) ^ j)
        + ((∑ j ∈ range (R + 1), m j * (k : ℤ) ^ j : ℤ) : ℝ) := by
    rw [Finset.sum_congr rfl fun j _ => hm j]
    push_cast
    rw [Finset.sum_add_distrib]
  show _ * eC _ = _ * eC _
  rw [this, eC_add_int]

theorem momT_congr_sum (K R : ℕ) (hK : 0 < K) (D : ℕ) (h : ℕ → ℂ) (q q' : ℕ → ℤ)
    (hq : ∀ j, ((K : ℤ) ^ j) ∣ q j - q' j) :
    ∑ r ∈ range (D + 1), h r * momT K R r q'
      = ∑ k ∈ range K, (∑ r ∈ range (D + 1), h r * ((k : ℂ) / K) ^ r) *
        eC (∑ j ∈ range (R + 1), (q j : ℝ) * ((k : ℝ) / K) ^ j) := by
  simp_rw [← momT_congr K R _ hK q q' hq]
  unfold momT
  simp_rw [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun r _ => by ring

/-- Eq. (11), exact part: the block sum with polynomial amplitude `h` is `∑_r h_r T_r(K; q̄)`
for any residues `q̄ ≡ q (mod K^j)`. -/
theorem block_poly_sum (K R : ℕ) (hK : 0 < K) (D : ℕ) (h : ℕ → ℂ) (q q' : ℕ → ℤ)
    (hq : ∀ j, ((K : ℤ) ^ j) ∣ q j - q' j) :
    ∑ k ∈ range K, (∑ r ∈ range (D + 1), h r * ((k : ℂ) / K) ^ r) *
        eC (∑ j ∈ range (R + 1), (q j : ℝ) * ((k : ℝ) / K) ^ j)
      = ∑ r ∈ range (D + 1), h r * momT K R r q' := by
  rw [← momT_congr_sum K R hK D h q q' hq]

end DirichletDivisor
