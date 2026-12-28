import DirichletDivisor.FrequencyLocalized.AiryBoundedSelExplicit
import DirichletDivisor.FrequencyLocalized.AiryBoundedSelOps
import DirichletDivisor.FrequencyLocalized.AiryBoundedOps

/-!
# Sizes of the bounded-`η4` Airy evaluator

`airyEvalSel` runs `airySelP` pieces, each of degree `airySelN` / `airySelNm`.  Under a bounded
window `0 ≤ A ≤ B ≤ Δ ≤ 2^d`, accuracy `ε ≥ 2^{-b}`, and `W = |c| + 3|c|Δ + H ≤ w0`, all three sizes
are at most linear in `(d+1) j + d + b + w0` (the piece count is linear in `(B-A)·W`), so the
operation count `airyBoundedSelOps` is polynomial in those parameters.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem nat_log_ceil_le (x : ℝ) (k : ℕ) (hx : x ≤ 2 ^ k) : Nat.log 2 ⌈x⌉₊ ≤ k := by
  have h1 : ⌈x⌉₊ ≤ 2 ^ k := Nat.ceil_le.2 (by exact_mod_cast hx)
  calc Nat.log 2 ⌈x⌉₊ ≤ Nat.log 2 (2 ^ k) := Nat.log_mono_right h1
    _ = k := Nat.log_pow (by norm_num) k

theorem airySelP_le (c Δ H A B : ℝ) (pb : ℕ) (hAB : A ≤ B)
    (hP : (B - A) * max 1 (2 * Real.pi * (|c| + 3 * |c| * Δ + H)) ≤ pb) :
    airySelP c Δ H A B ≤ pb + 2 := by
  unfold airySelP
  have := pieceCountW_le (|c| + 3 * |c| * Δ + H) A B hAB
  have h : (pieceCountW (|c| + 3 * |c| * Δ + H) A B : ℝ) ≤ pb + 2 := by linarith
  exact_mod_cast h

theorem airySelN_le (c Δ H A B ε : ℝ) (j d b : ℕ) (hA : 0 ≤ A) (hAB : A ≤ B) (hBΔ : B ≤ Δ)
    (hΔ : Δ ≤ 2 ^ d) (hε : 0 < ε) (hεb : 1 / 2 ^ b ≤ ε)
    (hW : 0 ≤ |c| + 3 * |c| * Δ + H) :
    airySelN c Δ H A B ε j ≤ (d + 1) * j + d + b + 4 := by
  unfold airySelN
  have hspec := pieceCountW_spec (|c| + 3 * |c| * Δ + H) A B hAB
  have hh : airySelH c Δ H A B ≤ 1 := hspec.2.1
  have hh0 : 0 ≤ airySelH c Δ H A B := by
    unfold airySelH; exact div_nonneg (by linarith) (Nat.cast_nonneg _)
  have h2d : (1 : ℝ) ≤ 2 ^ d := one_le_pow₀ (by norm_num)
  have hBA : B - A ≤ 2 ^ d := by linarith
  have hC : (Δ + airySelH c Δ H A B) ^ j * (B - A) ≤ ((2 : ℝ) ^ (d + 1)) ^ j * 2 ^ d := by
    apply mul_le_mul _ hBA (by linarith) (by positivity)
    apply pow_le_pow_left₀ (by linarith [hh0])
    rw [pow_succ]; linarith
  have hb0 : (0 : ℝ) < 2 ^ b := by positivity
  have hx : 4 * ((Δ + airySelH c Δ H A B) ^ j * (B - A)) / (ε / 2) ≤ 2 ^ ((d + 1) * j + d + b + 3) := by
    rw [div_le_iff₀ (by positivity)]
    have e1 : (2 : ℝ) ^ ((d + 1) * j + d + b + 3) * (ε / 2) =
        (((2 : ℝ) ^ (d + 1)) ^ j * 2 ^ d) * (2 ^ b * ε) * 4 := by
      rw [pow_add, pow_add, pow_add, pow_mul]; ring
    rw [e1]
    have h3 : 1 ≤ 2 ^ b * ε := by
      have := hεb
      rw [one_div, inv_le_iff_one_le_mul₀ hb0] at this
      linarith
    have hX : 0 ≤ ((2 : ℝ) ^ (d + 1)) ^ j * 2 ^ d := by positivity
    nlinarith [mul_le_mul_of_nonneg_left h3 hX]
  have hl := nat_log_ceil_le _ _ hx
  have hd := pieceDeg_le ((Δ + airySelH c Δ H A B) ^ j * (B - A)) (ε / 2)
  have hd' : (pieceDeg ((Δ + airySelH c Δ H A B) ^ j * (B - A)) (ε / 2) : ℝ) ≤ (d + 1) * j + d + b + 4 := by
    have : ((Nat.log 2 ⌈4 * ((Δ + airySelH c Δ H A B) ^ j * (B - A)) / (ε / 2)⌉₊ : ℕ) : ℝ) ≤ ((d + 1) * j + d + b + 3 : ℕ) := by
      exact_mod_cast hl
    push_cast at this
    linarith
  exact_mod_cast hd'

theorem airySelNm_le (c Δ H A B ε : ℝ) (j d b w0 : ℕ) (hA : 0 ≤ A) (hAB : A ≤ B) (hBΔ : B ≤ Δ)
    (hΔ : Δ ≤ 2 ^ d) (hε : 0 < ε) (hεb : 1 / 2 ^ b ≤ ε) (hH : 0 ≤ H)
    (hW : |c| + 3 * |c| * Δ + H ≤ w0) :
    airySelNm c Δ H A B ε j ≤ (d + 1) * j + d + b + 12 * w0 + 4 := by
  unfold airySelNm
  have h2d : (1 : ℝ) ≤ 2 ^ d := one_le_pow₀ (by norm_num)
  have hBA : B - A ≤ 2 ^ d := by linarith
  have hb0 : (0 : ℝ) < 2 ^ b := by positivity
  have hpi : Real.pi ≤ 7 / 2 := by linarith [Real.pi_lt_d2]
  have hexp : Real.exp (2 * Real.pi * (|c| + 3 * |c| * Δ + H)) ≤ 2 ^ (12 * w0) := by
    have h1 : 2 * Real.pi * (|c| + 3 * |c| * Δ + H) ≤ 7 * w0 := by
      have hc : 0 ≤ |c| := abs_nonneg c
      have hΔ0 : 0 ≤ Δ := by linarith
      have hW0 : 0 ≤ |c| + 3 * |c| * Δ + H := by positivity
      nlinarith
    calc _ ≤ Real.exp (7 * w0) := Real.exp_le_exp.2 h1
      _ = (Real.exp 1) ^ (7 * w0) := by rw [← Real.exp_nat_mul]; push_cast; ring_nf
      _ ≤ 3 ^ (7 * w0) := pow_le_pow_left₀ (Real.exp_pos 1).le (by linarith [Real.exp_one_lt_d9]) _
      _ ≤ 2 ^ (12 * w0) := by
        rw [pow_mul, pow_mul]
        exact pow_le_pow_left₀ (by positivity) (by norm_num) _
  have hC : (1 + Δ) ^ j * Real.exp (2 * Real.pi * (|c| + 3 * |c| * Δ + H)) * (B - A) ≤
      ((2 : ℝ) ^ (d + 1)) ^ j * 2 ^ (12 * w0) * 2 ^ d := by
    apply mul_le_mul (mul_le_mul _ hexp (Real.exp_pos _).le (by positivity)) hBA (by linarith) (by positivity)
    apply pow_le_pow_left₀ (by linarith [show (0:ℝ) ≤ Δ by linarith])
    rw [pow_succ]; linarith
  have hx : 4 * ((1 + Δ) ^ j * Real.exp (2 * Real.pi * (|c| + 3 * |c| * Δ + H)) * (B - A)) / (ε / 2) ≤
      2 ^ ((d + 1) * j + d + b + 12 * w0 + 3) := by
    rw [div_le_iff₀ (by positivity)]
    have e1 : (2 : ℝ) ^ ((d + 1) * j + d + b + 12 * w0 + 3) * (ε / 2) =
        (((2 : ℝ) ^ (d + 1)) ^ j * 2 ^ (12 * w0) * 2 ^ d) * (2 ^ b * ε) * 4 := by
      rw [pow_add, pow_add, pow_add, pow_add, pow_mul]; ring
    rw [e1]
    have h3 : 1 ≤ 2 ^ b * ε := by
      have := hεb
      rw [one_div, inv_le_iff_one_le_mul₀ hb0] at this
      linarith
    have hX : 0 ≤ ((2 : ℝ) ^ (d + 1)) ^ j * 2 ^ (12 * w0) * 2 ^ d := by positivity
    nlinarith [mul_le_mul_of_nonneg_left h3 hX]
  have hl := nat_log_ceil_le _ _ hx
  have hd := pieceDeg_le ((1 + Δ) ^ j * Real.exp (2 * Real.pi * (|c| + 3 * |c| * Δ + H)) * (B - A)) (ε / 2)
  have hd' : (pieceDeg ((1 + Δ) ^ j * Real.exp (2 * Real.pi * (|c| + 3 * |c| * Δ + H)) * (B - A)) (ε / 2) : ℝ) ≤
      (d + 1) * j + d + b + 12 * w0 + 4 := by
    have : ((Nat.log 2 ⌈4 * ((1 + Δ) ^ j * Real.exp (2 * Real.pi * (|c| + 3 * |c| * Δ + H)) * (B - A)) / (ε / 2)⌉₊ : ℕ) : ℝ) ≤
        ((d + 1) * j + d + b + 12 * w0 + 3 : ℕ) := by exact_mod_cast hl
    push_cast at this
    linarith
  exact_mod_cast hd'

/-- **Per-call cost of the bounded-`η4` Airy evaluator is polynomial in `(d+1)j + d + b + w0 + pb`.** -/
theorem airyEvalSel_ops_le (c Δ H A B ε : ℝ) (j d b w0 pb : ℕ) (hA : 0 ≤ A) (hAB : A ≤ B)
    (hBΔ : B ≤ Δ) (hΔ : Δ ≤ 2 ^ d) (hε : 0 < ε) (hεb : 1 / 2 ^ b ≤ ε) (hH : 0 ≤ H)
    (hW : |c| + 3 * |c| * Δ + H ≤ w0)
    (hP : (B - A) * max 1 (2 * Real.pi * (|c| + 3 * |c| * Δ + H)) ≤ pb) :
    airyBoundedSelOps j (airySelN c Δ H A B ε j) (airySelNm c Δ H A B ε j) (airySelP c Δ H A B) ≤
      110 * ((d + 1) * j + d + b + 12 * w0 + pb + j + 8 + (d + 1) * j + d + b + 4) ^ 5 := by
  have hW0 : 0 ≤ |c| + 3 * |c| * Δ + H := by
    have hΔ0 : 0 ≤ Δ := by linarith
    positivity
  have h1 := airySelN_le c Δ H A B ε j d b hA hAB hBΔ hΔ hε hεb hW0
  have h2 := airySelNm_le c Δ H A B ε j d b w0 hA hAB hBΔ hΔ hε hεb hH hW
  have h3 := airySelP_le c Δ H A B pb hAB hP
  refine (airyBoundedSelOps_le_pow _ _ _ _).trans ?_
  have : j + airySelN c Δ H A B ε j + airySelNm c Δ H A B ε j + airySelP c Δ H A B + 1 ≤
      (d + 1) * j + d + b + 12 * w0 + pb + j + 8 + (d + 1) * j + d + b + 4 := by omega
  exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_left this 5)

end ThreeTen
end DirichletDivisor
