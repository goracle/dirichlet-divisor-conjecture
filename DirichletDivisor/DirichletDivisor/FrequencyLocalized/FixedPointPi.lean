module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

/-!
# `π` to `p` bits by integer arithmetic (Machin)

`π = 16 arctan(1/5) - 4 arctan(1/239)` (Mathlib's `four_mul_arctan_inv_5_sub_arctan_inv_239`).
For `x ≥ 0` we prove the alternating-series remainder bound
`|arctan x - ∑_{k<n} (-1)^k x^{2k+1}/(2k+1)| ≤ x^{2n+1}/(2n+1)`
(by monotonicity of `x^{2n+1}/(2n+1) ± (arctan x - partial sum)`, whose derivative is
`x^{2n} ± (-x²)^n/(1+x²) ≥ 0`), then evaluate the partial sums with floored integer division.
The result `piFx P : ℤ` satisfies `|piFx P / 2^P - π| ≤ 20 (P+1) / 2^P`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- Partial sum of the arctangent series. -/
noncomputable def atanPart (n : ℕ) (x : ℝ) : ℝ :=
  ∑ k ∈ range n, (-1 : ℝ) ^ k * x ^ (2 * k + 1) / (2 * (k : ℝ) + 1)

theorem atanPart_hasDerivAt (n : ℕ) (x : ℝ) :
    HasDerivAt (atanPart n) (∑ k ∈ range n, (-x ^ 2) ^ k) x := by
  have hk : ∀ k : ℕ, HasDerivAt
      (fun y : ℝ => (-1 : ℝ) ^ k * y ^ (2 * k + 1) / (2 * (k : ℝ) + 1)) ((-x ^ 2) ^ k) x := by
    intro k
    have h := ((hasDerivAt_pow (2 * k + 1) x).const_mul ((-1 : ℝ) ^ k)).div_const
      (2 * (k : ℝ) + 1)
    convert h using 1
    have e : (-x ^ 2) ^ k = (-1) ^ k * x ^ (2 * k) := by rw [neg_pow, pow_mul]
    rw [e]
    simp only [Nat.add_sub_cancel]
    push_cast
    field_simp
  have h := HasDerivAt.sum (u := range n)
    (A := fun (k : ℕ) (y : ℝ) => (-1 : ℝ) ^ k * y ^ (2 * k + 1) / (2 * (k : ℝ) + 1))
    (A' := fun k : ℕ => (-x ^ 2) ^ k) (x := x) (fun k _ => hk k)
  convert h using 1
  funext y
  simp [atanPart, Finset.sum_apply]

theorem atan_deriv_nonneg_aux (n : ℕ) (x s : ℝ) (hs : s = 1 ∨ s = -1) :
    0 ≤ x ^ (2 * n) + s * (1 / (1 + x ^ 2) - ∑ k ∈ range n, (-x ^ 2) ^ k) := by
  have hpos : (0 : ℝ) < 1 + x ^ 2 := by positivity
  have hx1 : -x ^ 2 ≠ 1 := by
    intro h
    nlinarith [sq_nonneg x]
  have hden : (-x ^ 2 - 1) ≠ 0 := by
    intro h
    nlinarith [sq_nonneg x]
  have hG : ∑ k ∈ range n, (-x ^ 2) ^ k = (1 - (-x ^ 2) ^ n) / (1 + x ^ 2) := by
    rw [geom_sum_eq hx1]
    field_simp
    ring
  have hD : 1 / (1 + x ^ 2) - ∑ k ∈ range n, (-x ^ 2) ^ k = (-x ^ 2) ^ n / (1 + x ^ 2) := by
    rw [hG]
    field_simp
    ring
  have habs : |(-x ^ 2) ^ n| = x ^ (2 * n) := by
    rw [abs_pow, abs_neg, abs_of_nonneg (sq_nonneg x), pow_mul]
  have hxn : 0 ≤ x ^ (2 * n) := by
    rw [pow_mul]; positivity
  have hle : |(-x ^ 2) ^ n / (1 + x ^ 2)| ≤ x ^ (2 * n) := by
    rw [abs_div, abs_of_pos hpos, habs]
    exact div_le_self hxn (by nlinarith [sq_nonneg x])
  rw [hD]
  rcases hs with rfl | rfl
  · have := neg_abs_le ((-x ^ 2) ^ n / (1 + x ^ 2))
    linarith
  · have := le_abs_self ((-x ^ 2) ^ n / (1 + x ^ 2))
    linarith

/-- Alternating-series remainder bound for `arctan` on `x ≥ 0`. -/
theorem atan_partial_error (n : ℕ) (x : ℝ) (hx : 0 ≤ x) :
    |Real.arctan x - atanPart n x| ≤ x ^ (2 * n + 1) / (2 * (n : ℝ) + 1) := by
  have key : ∀ s : ℝ, (s = 1 ∨ s = -1) →
      0 ≤ x ^ (2 * n + 1) / (2 * (n : ℝ) + 1) + s * (Real.arctan x - atanPart n x) := by
    intro s hs
    let φ : ℝ → ℝ := fun y =>
      y ^ (2 * n + 1) / (2 * (n : ℝ) + 1) + s * (Real.arctan y - atanPart n y)
    have hder : ∀ y : ℝ, HasDerivAt φ
        (y ^ (2 * n) + s * (1 / (1 + y ^ 2) - ∑ k ∈ range n, (-y ^ 2) ^ k)) y := by
      intro y
      have h1 : HasDerivAt (fun y : ℝ => y ^ (2 * n + 1) / (2 * (n : ℝ) + 1)) (y ^ (2 * n)) y := by
        have h := (hasDerivAt_pow (2 * n + 1) y).div_const (2 * (n : ℝ) + 1)
        convert h using 1
        simp only [Nat.add_sub_cancel]
        push_cast
        field_simp
      exact h1.add (((Real.hasDerivAt_arctan y).sub (atanPart_hasDerivAt n y)).const_mul s)
    have hmono : Monotone φ :=
      monotone_of_deriv_nonneg (fun y => (hder y).differentiableAt) (fun y => by
        rw [(hder y).deriv]
        exact atan_deriv_nonneg_aux n y s hs)
    have h0 : φ 0 = 0 := by
      simp [φ, atanPart, Real.arctan_zero]
    have := hmono hx
    rw [h0] at this
    exact this
  have k1 := key 1 (Or.inl rfl)
  have k2 := key (-1) (Or.inr rfl)
  rw [abs_le]
  constructor <;> linarith

/-- Floored integer series for `arctan (1/m)` at scale `2^P`, `n` terms. -/
def atanInvFx (P m n : ℕ) : ℤ :=
  ∑ k ∈ range n, (-1 : ℤ) ^ k * ((2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1)) : ℕ) : ℤ)

theorem atanInv_term_error (P m k : ℕ) (hm : 1 ≤ m) :
    |(((2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1)) : ℕ) : ℝ)) / 2 ^ P -
        ((m : ℝ)⁻¹) ^ (2 * k + 1) / (2 * (k : ℝ) + 1)| ≤ 1 / 2 ^ P := by
  have hD : (0 : ℝ) < 2 ^ P := by positivity
  have hd : 0 < (2 * k + 1) * m ^ (2 * k + 1) :=
    Nat.mul_pos (by omega) (Nat.pow_pos (by omega : 0 < m))
  obtain ⟨d, hdef⟩ : ∃ d : ℕ, d = (2 * k + 1) * m ^ (2 * k + 1) := ⟨_, rfl⟩
  rw [← hdef] at hd ⊢
  have hdR : (d : ℝ) = (2 * (k : ℝ) + 1) * (m : ℝ) ^ (2 * k + 1) := by
    rw [hdef]; push_cast; ring
  have hdpos : (0 : ℝ) < d := by exact_mod_cast hd
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  have e : ((m : ℝ)⁻¹) ^ (2 * k + 1) / (2 * (k : ℝ) + 1) = 1 / (d : ℝ) := by
    rw [hdR, inv_pow]
    have : (0 : ℝ) < 2 * (k : ℝ) + 1 := by positivity
    field_simp
  obtain ⟨q, hq⟩ : ∃ q : ℕ, q = 2 ^ P / d := ⟨_, rfl⟩
  rw [← hq]
  have hdm := Nat.div_add_mod (2 ^ P) d
  have hmod := Nat.mod_lt (2 ^ P) hd
  rw [← hq] at hdm
  have hdmR : (d : ℝ) * q + ((2 ^ P % d : ℕ) : ℝ) = 2 ^ P := by exact_mod_cast hdm
  have hmodR : ((2 ^ P % d : ℕ) : ℝ) < d := by exact_mod_cast hmod
  have hmod0 : (0 : ℝ) ≤ ((2 ^ P % d : ℕ) : ℝ) := Nat.cast_nonneg _
  have hq1 : (q : ℝ) ≤ 2 ^ P / d := by
    rw [le_div_iff₀ hdpos]; nlinarith
  have hq2 : (2 : ℝ) ^ P / d < q + 1 := by
    rw [div_lt_iff₀ hdpos]; nlinarith
  have key : (q : ℝ) / 2 ^ P - 1 / d = ((q : ℝ) - 2 ^ P / d) / 2 ^ P := by
    field_simp
  rw [e, key, abs_div, abs_of_pos hD, div_le_div_iff_of_pos_right hD, abs_le]
  constructor <;> linarith

theorem atanInvFx_error (P m n : ℕ) (hm : 1 ≤ m) :
    |(atanInvFx P m n : ℝ) / 2 ^ P - atanPart n ((m : ℝ)⁻¹)| ≤ n / 2 ^ P := by
  have hD : (0 : ℝ) < 2 ^ P := by positivity
  have hdiff : (atanInvFx P m n : ℝ) / 2 ^ P - atanPart n ((m : ℝ)⁻¹) =
      ∑ k ∈ range n, (-1 : ℝ) ^ k *
        ((((2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1)) : ℕ) : ℝ)) / 2 ^ P -
          ((m : ℝ)⁻¹) ^ (2 * k + 1) / (2 * (k : ℝ) + 1)) := by
    unfold atanInvFx atanPart
    simp only [Int.cast_sum, Int.cast_mul, Int.cast_pow, Int.cast_neg, Int.cast_one,
      Int.cast_natCast]
    rw [Finset.sum_div, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro k _
    generalize (((2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1)) : ℕ) : ℝ)) = q
    ring
  rw [hdiff]
  calc |∑ k ∈ range n, (-1 : ℝ) ^ k *
        ((((2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1)) : ℕ) : ℝ)) / 2 ^ P -
          ((m : ℝ)⁻¹) ^ (2 * k + 1) / (2 * (k : ℝ) + 1))|
      ≤ ∑ k ∈ range n, |(-1 : ℝ) ^ k *
        ((((2 ^ P / ((2 * k + 1) * m ^ (2 * k + 1)) : ℕ) : ℝ)) / 2 ^ P -
          ((m : ℝ)⁻¹) ^ (2 * k + 1) / (2 * (k : ℝ) + 1))| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _k ∈ range n, 1 / (2 : ℝ) ^ P := by
        apply Finset.sum_le_sum
        intro k _
        rw [abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul]
        exact atanInv_term_error P m k hm
    _ = n / 2 ^ P := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        ring

theorem inv_pow_tail_le (m : ℝ) (hm : 2 ≤ m) (n : ℕ) :
    (m⁻¹) ^ (2 * n + 1) / (2 * (n : ℝ) + 1) ≤ 1 / 2 ^ n := by
  have hm0 : 0 < m := by linarith
  have hinv0 : 0 ≤ m⁻¹ := (inv_pos.2 hm0).le
  have hinv : m⁻¹ ≤ 1 / 2 := by
    rw [inv_eq_one_div]
    exact one_div_le_one_div_of_le (by norm_num) hm
  have h1 : (m⁻¹) ^ (2 * n + 1) / (2 * (n : ℝ) + 1) ≤ (m⁻¹) ^ (2 * n + 1) := by
    apply div_le_self (pow_nonneg hinv0 _)
    have : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    linarith
  have h2 : (m⁻¹) ^ (2 * n + 1) ≤ (1 / 2 : ℝ) ^ (2 * n + 1) :=
    pow_le_pow_left₀ hinv0 hinv _
  have h3 : (1 / 2 : ℝ) ^ (2 * n + 1) ≤ (1 / 2 : ℝ) ^ n :=
    pow_le_pow_of_le_one (by norm_num) (by norm_num) (by omega)
  have h4 : (1 / 2 : ℝ) ^ n = 1 / 2 ^ n := by rw [one_div_pow]
  linarith

/-- `π · 2^P` to within `20 (P+1)`, by Machin's formula. -/
def piFx (P : ℕ) : ℤ := 16 * atanInvFx P 5 P - 4 * atanInvFx P 239 P

theorem piFx_error (P : ℕ) :
    |(piFx P : ℝ) / 2 ^ P - Real.pi| ≤ 20 * ((P : ℝ) + 1) / 2 ^ P := by
  have hD : (0 : ℝ) < 2 ^ P := by positivity
  have hM := Real.four_mul_arctan_inv_5_sub_arctan_inv_239
  have h5 : ((5 : ℕ) : ℝ) = 5 := by norm_num
  have h239 : ((239 : ℕ) : ℝ) = 239 := by norm_num
  have E5 := atanInvFx_error P 5 P (by norm_num)
  have E239 := atanInvFx_error P 239 P (by norm_num)
  rw [h5] at E5
  rw [h239] at E239
  have T5 := atan_partial_error P ((5 : ℝ)⁻¹) (by positivity)
  have T239 := atan_partial_error P ((239 : ℝ)⁻¹) (by positivity)
  have B5 := inv_pow_tail_le 5 (by norm_num) P
  have B239 := inv_pow_tail_le 239 (by norm_num) P
  have T5' : |Real.arctan 5⁻¹ - atanPart P (5 : ℝ)⁻¹| ≤ 1 / 2 ^ P := T5.trans B5
  have T239' : |Real.arctan 239⁻¹ - atanPart P (239 : ℝ)⁻¹| ≤ 1 / 2 ^ P := T239.trans B239
  rw [abs_le] at E5 E239 T5' T239'
  have hpi : Real.pi = 16 * Real.arctan 5⁻¹ - 4 * Real.arctan 239⁻¹ := by linarith
  have hcast : (piFx P : ℝ) = 16 * (atanInvFx P 5 P : ℝ) - 4 * (atanInvFx P 239 P : ℝ) := by
    unfold piFx; push_cast; ring
  have hrhs : 20 * ((P : ℝ) + 1) / 2 ^ P = 20 * ((P : ℝ) / 2 ^ P) + 20 * (1 / 2 ^ P) := by
    ring
  rw [hrhs, abs_le, hcast, hpi]
  obtain ⟨E5a, E5b⟩ := E5
  obtain ⟨E239a, E239b⟩ := E239
  obtain ⟨T5a, T5b⟩ := T5'
  obtain ⟨T239a, T239b⟩ := T239'
  have s1 : (16 * (atanInvFx P 5 P : ℝ) - 4 * (atanInvFx P 239 P : ℝ)) / 2 ^ P =
      16 * ((atanInvFx P 5 P : ℝ) / 2 ^ P) - 4 * ((atanInvFx P 239 P : ℝ) / 2 ^ P) := by ring
  rw [s1]
  constructor <;> linarith

end ThreeTen
end DirichletDivisor
