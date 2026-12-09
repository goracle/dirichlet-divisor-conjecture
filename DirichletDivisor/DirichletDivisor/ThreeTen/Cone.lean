import Mathlib

set_option linter.style.whitespace false

/-!
# Restricted-cone geometry and the cubic block table (`notes/3-10_conditional_case.md` §4)

On a dyadic product shell `X ≤ a b ≤ 2X` of the restricted cone `b ≥ Q a`, a contiguous
block `b = B + j`, `0 ≤ j < K`, `t = j/K`, has phase
`φ(t) = 2√(N a (B + K t)) = Σ_ν α_ν t^ν`,  `α_ν = 2√(N a B) · C(1/2, ν) · (K/B)^ν`.
In particular `α₃ = (1/8)√(NaB)(K/B)³` and `α₄ = -(5/64)√(NaB)(K/B)⁴`.

This file proves, in polynomial (division-free) form:

* `cone_a_sq`, `cone_b_sq` : `a² Q ≤ 2X` and `Q X ≤ b²` (eq. 4.1);
* `cubic_range`  : `N a K⁶ Q³ X² ≤ 2 N K⁶ B⁵`, i.e. `(8α₃)² ≤ 2 N K⁶ / (Q³ X²)` (eq. 4.3);
* `curvature`    : `(N a K⁸)² X² Q⁸ ≤ 2 N² B¹⁴` when `K⁴ ≤ X`, i.e.
  `N a K⁸ / B⁷ ≤ √2 N / (X Q⁴)` (eq. 4.13); note `(64 α₄ / 5)² = N a K⁸ / B⁷`;
* `alpha3_sq`, `alpha4_sq` : the identities linking `α₃, α₄` to these ratios;
* `curvature_at_balance` : with `Q = N^{4/15} ≤ X`, `N/(X Q⁴) ≤ N^{-1/3}`.

Together: on the restricted cone at the `3/10` balance, the quartic Taylor coefficient is
`O(N^{-1/6})`, so a cubic phase table suffices (`3-10_verification_and_convention.md` §2).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Cone + shell upper bound on the short factor: `a² Q ≤ 2X`. -/
theorem cone_a_sq (a b Q X : ℝ) (ha : 0 ≤ a) (hcone : Q * a ≤ b) (hshell : a * b ≤ 2 * X) :
    a ^ 2 * Q ≤ 2 * X := by
  calc a ^ 2 * Q = a * (Q * a) := by ring
    _ ≤ a * b := mul_le_mul_of_nonneg_left hcone ha
    _ ≤ 2 * X := hshell

/-- Cone + shell lower bound on the long factor: `Q X ≤ b²`. -/
theorem cone_b_sq (a b Q X : ℝ) (hb : 0 ≤ b) (hQ : 0 ≤ Q) (hcone : Q * a ≤ b)
    (hshell : X ≤ a * b) :
    Q * X ≤ b ^ 2 := by
  calc Q * X ≤ Q * (a * b) := mul_le_mul_of_nonneg_left hshell hQ
    _ = (Q * a) * b := by ring
    _ ≤ b * b := mul_le_mul_of_nonneg_right hcone hb
    _ = b ^ 2 := by ring

/-- Key polynomial inequality behind the cubic range: `a Q³ X² ≤ 2 B⁵`. -/
theorem cone_aQX_le (a B Q X : ℝ) (ha : 0 ≤ a) (hB : 0 < B) (hQ : 0 ≤ Q) (hX : 0 ≤ X)
    (hshell : a * B ≤ 2 * X) (hQX : Q * X ≤ B ^ 2) :
    a * Q ^ 3 * X ^ 2 ≤ 2 * B ^ 5 := by
  have hQX0 : 0 ≤ Q * X := mul_nonneg hQ hX
  have h1 : (a * B) * (Q ^ 3 * X ^ 2) ≤ (2 * X) * (Q ^ 3 * X ^ 2) :=
    mul_le_mul_of_nonneg_right hshell (by positivity)
  have h2 : (Q * X) ^ 3 ≤ (B ^ 2) ^ 3 := pow_le_pow_left₀ hQX0 hQX 3
  have hmul : B * (a * Q ^ 3 * X ^ 2) ≤ B * (2 * B ^ 5) := by
    calc B * (a * Q ^ 3 * X ^ 2) = (a * B) * (Q ^ 3 * X ^ 2) := by ring
      _ ≤ (2 * X) * (Q ^ 3 * X ^ 2) := h1
      _ = 2 * (Q * X) ^ 3 := by ring
      _ ≤ 2 * (B ^ 2) ^ 3 := by linarith
      _ = B * (2 * B ^ 5) := by ring
  exact le_of_mul_le_mul_left hmul hB

/-- **Cubic key range (4.3).**  `N a K⁶ · Q³ X² ≤ 2 N K⁶ · B⁵`; since
`(8α₃)² = N a K⁶ / B⁵` (`alpha3_sq`), this says `|α₃| ≤ (√2/8) √N K³ / (X Q^{3/2})`. -/
theorem cubic_range (N a B K Q X : ℝ) (hN : 0 ≤ N) (ha : 0 ≤ a) (hB : 0 < B) (hQ : 0 ≤ Q)
    (hX : 0 ≤ X) (hshell : a * B ≤ 2 * X) (hQX : Q * X ≤ B ^ 2) :
    N * a * K ^ 6 * (Q ^ 3 * X ^ 2) ≤ 2 * N * K ^ 6 * B ^ 5 := by
  have h := cone_aQX_le a B Q X ha hB hQ hX hshell hQX
  have hNK : 0 ≤ N * K ^ 6 := mul_nonneg hN (by positivity)
  calc N * a * K ^ 6 * (Q ^ 3 * X ^ 2) = (N * K ^ 6) * (a * Q ^ 3 * X ^ 2) := by ring
    _ ≤ (N * K ^ 6) * (2 * B ^ 5) := mul_le_mul_of_nonneg_left h hNK
    _ = 2 * N * K ^ 6 * B ^ 5 := by ring

/-- **Curvature (4.13).**  With `K⁴ ≤ X` on the restricted cone:
`(N a K⁸)² X² Q⁸ ≤ 2 N² B¹⁴`, i.e. `N a K⁸ / B⁷ ≤ √2 N / (X Q⁴)`. -/
theorem curvature (N a B K Q X : ℝ) (ha : 0 ≤ a) (hB : 0 ≤ B) (hK : 0 ≤ K) (hQ : 0 ≤ Q)
    (hX : 0 ≤ X) (haQ : a ^ 2 * Q ≤ 2 * X) (hQX : Q * X ≤ B ^ 2) (hKX : K ^ 4 ≤ X) :
    (N * a * K ^ 8) ^ 2 * X ^ 2 * Q ^ 8 ≤ 2 * N ^ 2 * B ^ 14 := by
  have hK16 : K ^ 16 ≤ X ^ 4 := by
    have := pow_le_pow_left₀ (by positivity) hKX 4
    calc K ^ 16 = (K ^ 4) ^ 4 := by ring
      _ ≤ X ^ 4 := this
  have hQX0 : 0 ≤ Q * X := mul_nonneg hQ hX
  have hB14 : (Q * X) ^ 7 ≤ (B ^ 2) ^ 7 := pow_le_pow_left₀ hQX0 hQX 7
  have hc : 0 ≤ N ^ 2 * a ^ 2 * X ^ 2 * Q ^ 8 := by positivity
  have s1 : (N * a * K ^ 8) ^ 2 * X ^ 2 * Q ^ 8 = (N ^ 2 * a ^ 2 * X ^ 2 * Q ^ 8) * K ^ 16 := by
    ring
  have s2 : (N ^ 2 * a ^ 2 * X ^ 2 * Q ^ 8) * K ^ 16
      ≤ (N ^ 2 * a ^ 2 * X ^ 2 * Q ^ 8) * X ^ 4 := mul_le_mul_of_nonneg_left hK16 hc
  have hc2 : 0 ≤ N ^ 2 * X ^ 6 * Q ^ 7 := by positivity
  have s3 : (N ^ 2 * a ^ 2 * X ^ 2 * Q ^ 8) * X ^ 4 = (N ^ 2 * X ^ 6 * Q ^ 7) * (a ^ 2 * Q) := by
    ring
  have s4 : (N ^ 2 * X ^ 6 * Q ^ 7) * (a ^ 2 * Q) ≤ (N ^ 2 * X ^ 6 * Q ^ 7) * (2 * X) :=
    mul_le_mul_of_nonneg_left haQ hc2
  have s5 : (N ^ 2 * X ^ 6 * Q ^ 7) * (2 * X) = 2 * N ^ 2 * (Q * X) ^ 7 := by ring
  have s6 : 2 * N ^ 2 * (Q * X) ^ 7 ≤ 2 * N ^ 2 * (B ^ 2) ^ 7 :=
    mul_le_mul_of_nonneg_left hB14 (by positivity)
  have s7 : 2 * N ^ 2 * (B ^ 2) ^ 7 = 2 * N ^ 2 * B ^ 14 := by ring
  linarith

/-- `(√(NaB) (K/B)³)² = N a K⁶ / B⁵`, so `(8α₃)²` is the cubic ratio. -/
theorem alpha3_sq (N a B K : ℝ) (hN : 0 ≤ N) (ha : 0 ≤ a) (hB : 0 < B) :
    (Real.sqrt (N * a * B) * (K / B) ^ 3) ^ 2 = N * a * K ^ 6 / B ^ 5 := by
  have hB0 : B ≠ 0 := hB.ne'
  rw [mul_pow, Real.sq_sqrt (by positivity)]
  field_simp
  ring

/-- `(√(NaB) (K/B)⁴)² = N a K⁸ / B⁷`, so `(64α₄/5)²` is the curvature ratio. -/
theorem alpha4_sq (N a B K : ℝ) (hN : 0 ≤ N) (ha : 0 ≤ a) (hB : 0 < B) :
    (Real.sqrt (N * a * B) * (K / B) ^ 4) ^ 2 = N * a * K ^ 8 / B ^ 7 := by
  have hB0 : B ≠ 0 := hB.ne'
  rw [mul_pow, Real.sq_sqrt (by positivity)]
  field_simp
  ring

/-- `(N^{4/15})^5 = N^{4/3}`. -/
theorem Q5_eq (N : ℝ) (hN : 0 < N) : (N ^ (4 / 15 : ℝ)) ^ 5 = N ^ (4 / 3 : ℝ) := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hN.le]
  congr 1
  norm_num

/-- **Curvature at the balance.**  If `Q = N^{4/15} ≤ X` then `N ≤ N^{-1/3} · X Q⁴`, i.e.
`N/(X Q⁴) ≤ N^{-1/3}`. -/
theorem curvature_at_balance (N X : ℝ) (hN : 0 < N) (hX : N ^ (4 / 15 : ℝ) ≤ X) :
    N ≤ N ^ (-(1 / 3) : ℝ) * (X * (N ^ (4 / 15 : ℝ)) ^ 4) := by
  have hQ : 0 < N ^ (4 / 15 : ℝ) := Real.rpow_pos_of_pos hN _
  have h5 := Q5_eq N hN
  have hle : (N ^ (4 / 15 : ℝ)) ^ 5 ≤ X * (N ^ (4 / 15 : ℝ)) ^ 4 := by
    calc (N ^ (4 / 15 : ℝ)) ^ 5 = N ^ (4 / 15 : ℝ) * (N ^ (4 / 15 : ℝ)) ^ 4 := by ring
      _ ≤ X * (N ^ (4 / 15 : ℝ)) ^ 4 :=
          mul_le_mul_of_nonneg_right hX (by positivity)
  have hcomb : N ^ (-(1 / 3) : ℝ) * N ^ (4 / 3 : ℝ) = N := by
    rw [← Real.rpow_add hN]
    norm_num
  have hpos : 0 ≤ N ^ (-(1 / 3) : ℝ) := (Real.rpow_pos_of_pos hN _).le
  calc N = N ^ (-(1 / 3) : ℝ) * N ^ (4 / 3 : ℝ) := hcomb.symm
    _ = N ^ (-(1 / 3) : ℝ) * (N ^ (4 / 15 : ℝ)) ^ 5 := by rw [h5]
    _ ≤ N ^ (-(1 / 3) : ℝ) * (X * (N ^ (4 / 15 : ℝ)) ^ 4) :=
        mul_le_mul_of_nonneg_left hle hpos

end ThreeTen
end DirichletDivisor
