import DirichletDivisor.FrequencyLocalized.QuadOuterTermValue
import DirichletDivisor.FrequencyLocalized.AirySelSizes
import DirichletDivisor.FrequencyLocalized.QuadLbBound

/-!
# Sizes of the large-`β` lead parameters

`lbN0` (the number of Airy moment orders) and the derived accuracies of `lbParE` are
logarithmic in the polynomially bounded data.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem lbN0_le (B σ nmax ε1 : ℝ) (a e f : ℕ) (hσ : 0 < σ) (hε : 0 < ε1)
    (hn : |nmax| * |B| ≤ 2 ^ a) (hσe : 1 / σ ≤ 2 ^ e) (hεf : 1 / ε1 ≤ 2 ^ f) :
    lbN0 B σ nmax ε1 ≤ a + e + f + 1 := by
  unfold lbN0
  have hx : |nmax| * |B| / (σ * ε1) ≤ 2 ^ (a + e + f) := by
    have : |nmax| * |B| / (σ * ε1) = (|nmax| * |B|) * (1 / σ) * (1 / ε1) := by field_simp
    rw [this, pow_add, pow_add]
    have h0 : 0 ≤ |nmax| * |B| := by positivity
    have h1 : 0 ≤ 1 / σ := by positivity
    have h2 : 0 ≤ 1 / ε1 := by positivity
    exact mul_le_mul (mul_le_mul hn hσe h1 (by positivity)) hεf h2 (by positivity)
  have hc : (⌈|nmax| * |B| / (σ * ε1)⌉₊ + 1 : ℕ) ≤ 2 ^ (a + e + f + 1) := by
    have h1 : ⌈|nmax| * |B| / (σ * ε1)⌉₊ ≤ 2 ^ (a + e + f) := Nat.ceil_le.2 (by exact_mod_cast hx)
    have h2 : 1 ≤ 2 ^ (a + e + f) := Nat.one_le_two_pow
    calc _ ≤ 2 ^ (a + e + f) + 2 ^ (a + e + f) := by omega
      _ = 2 ^ (a + e + f + 1) := by ring
  exact Nat.clog_le_of_le_pow hc

/-- The number of dyadic sweep pieces is at most `2 + 2 d` when `1 + σ(e-y0)/ℓ0 ≤ 2^d`. -/
theorem sweepN_le (ℓ0 σ y0 e : ℝ) (d : ℕ) (hℓ : 0 < ℓ0) (hσ : σ ≠ 0) (hdir : 0 ≤ σ * (e - y0))
    (hd : 1 + σ * (e - y0) / ℓ0 ≤ 2 ^ d) : sweepN ℓ0 σ y0 e ≤ 2 * d + 2 := by
  have h3 : σ * (e - y0) = |σ| * |e - y0| := by rw [← abs_mul, abs_of_nonneg hdir]
  have hb := sweepN_bound ℓ0 σ y0 e hℓ hσ hdir
  have hX : (3 / 2 : ℝ) ^ (sweepN ℓ0 σ y0 e - 1) ≤ 2 ^ d := by
    refine hb.trans ?_
    rw [← h3]; exact hd
  by_contra hcon
  push_neg at hcon
  have hn : 2 * d + 1 ≤ sweepN ℓ0 σ y0 e - 1 := by omega
  have h1 : (3 / 2 : ℝ) ^ (2 * d + 1) ≤ (3 / 2 : ℝ) ^ (sweepN ℓ0 σ y0 e - 1) :=
    pow_le_pow_right₀ (by norm_num) hn
  have h2 : (2 : ℝ) ^ d < (3 / 2 : ℝ) ^ (2 * d + 1) := by
    have e1 : (3 / 2 : ℝ) ^ (2 * d + 1) = (9 / 4) ^ d * (3 / 2) := by
      rw [pow_succ, pow_mul]; norm_num
    rw [e1]
    have : (2 : ℝ) ^ d ≤ (9 / 4) ^ d := pow_le_pow_left₀ (by norm_num) (by norm_num) d
    have hp : (0 : ℝ) < (9 / 4) ^ d := by positivity
    nlinarith
  linarith

theorem cRho_le (N : ℕ) (B εo ℓ0 σ y0 e : ℝ) (q : ℕ) (hB0 : 0 ≤ B) (hB : B ≤ 2 ^ q)
    (hx : |(ℓ0 + |σ| * |e - y0|) / 2| ≤ 2 ^ q) (hd : |e - y0| ≤ 2 ^ q)
    (hn : (sweepN ℓ0 σ y0 e : ℝ) ≤ 2 ^ q) (hy : |σ| * (1 + max |y0| |e|) ≤ 2 ^ q)
    (hε0 : 0 ≤ εo) (hε : εo ≤ 1) :
    cRho N B εo ℓ0 σ y0 e ≤ 2 ^ (4 * N + 1 + q * (N + 2)) := by
  unfold cRho
  have hq1 : (1 : ℝ) ≤ 2 ^ q := one_le_pow₀ (by norm_num)
  have hterm : ∀ k ∈ Finset.range N,
      (2 * Real.pi) ^ k / (k.factorial : ℝ) *
        (B * ((ℓ0 + |σ| * |e - y0|) / 2) ^ k * |e - y0| +
          (sweepN ℓ0 σ y0 e : ℝ) * ((|σ| * (1 + max |y0| |e|)) ^ k * εo)) ≤
      2 * 8 ^ N * 2 ^ (q * (N + 2)) := by
    intro k hk
    have hkN : k ≤ N := (Finset.mem_range.1 hk).le
    have hf : (1 : ℝ) ≤ k.factorial := by exact_mod_cast Nat.one_le_iff_ne_zero.2 (Nat.factorial_ne_zero k)
    have hpi : 2 * Real.pi ≤ 8 := by linarith [Real.pi_lt_d2]
    have hc : (2 * Real.pi) ^ k / (k.factorial : ℝ) ≤ 8 ^ N := by
      calc _ ≤ (2 * Real.pi) ^ k := div_le_self (by positivity) hf
        _ ≤ 8 ^ k := pow_le_pow_left₀ (by positivity) hpi k
        _ ≤ 8 ^ N := pow_le_pow_right₀ (by norm_num) hkN
    have hxk : ((ℓ0 + |σ| * |e - y0|) / 2) ^ k ≤ 2 ^ (q * k) := by
      calc _ ≤ |((ℓ0 + |σ| * |e - y0|) / 2) ^ k| := le_abs_self _
        _ = |(ℓ0 + |σ| * |e - y0|) / 2| ^ k := abs_pow _ _
        _ ≤ (2 ^ q) ^ k := pow_le_pow_left₀ (abs_nonneg _) hx k
        _ = 2 ^ (q * k) := by rw [← pow_mul]
    have hyk : (|σ| * (1 + max |y0| |e|)) ^ k ≤ 2 ^ (q * k) := by
      calc _ ≤ (2 ^ q) ^ k := pow_le_pow_left₀ (by positivity) hy k
        _ = 2 ^ (q * k) := by rw [← pow_mul]
    have hpos : 0 ≤ (2 : ℝ) ^ (q * k) := by positivity
    have hin : B * ((ℓ0 + |σ| * |e - y0|) / 2) ^ k * |e - y0| +
          (sweepN ℓ0 σ y0 e : ℝ) * ((|σ| * (1 + max |y0| |e|)) ^ k * εo) ≤
        2 * 2 ^ (q * (k + 2)) := by
      have t1 : B * ((ℓ0 + |σ| * |e - y0|) / 2) ^ k * |e - y0| ≤ 2 ^ q * 2 ^ (q * k) * 2 ^ q := by
        have := abs_nonneg (e - y0)
        calc _ ≤ B * 2 ^ (q * k) * |e - y0| := by
                apply mul_le_mul_of_nonneg_right _ this
                exact mul_le_mul_of_nonneg_left hxk hB0
          _ ≤ 2 ^ q * 2 ^ (q * k) * 2 ^ q := by
                apply mul_le_mul (mul_le_mul_of_nonneg_right hB hpos) hd this (by positivity)
      have t2 : (sweepN ℓ0 σ y0 e : ℝ) * ((|σ| * (1 + max |y0| |e|)) ^ k * εo) ≤ 2 ^ q * 2 ^ (q * k) := by
        have hyk0 : 0 ≤ (|σ| * (1 + max |y0| |e|)) ^ k := by positivity
        calc _ ≤ 2 ^ q * ((|σ| * (1 + max |y0| |e|)) ^ k * εo) :=
              mul_le_mul_of_nonneg_right hn (by positivity)
          _ ≤ 2 ^ q * (2 ^ (q * k) * 1) := by
              apply mul_le_mul_of_nonneg_left _ (by positivity)
              exact mul_le_mul hyk hε hε0 hpos
          _ = _ := by ring
      have e1 : (2 : ℝ) ^ q * 2 ^ (q * k) * 2 ^ q = 2 ^ (q * (k + 2)) := by
        rw [← pow_add, ← pow_add]; congr 1; ring
      have e2 : (2 : ℝ) ^ q * 2 ^ (q * k) ≤ 2 ^ (q * (k + 2)) := by
        rw [← pow_add]
        exact pow_le_pow_right₀ (by norm_num) (by rw [Nat.mul_add]; omega)
      linarith
    have hnn : 0 ≤ (2 : ℝ) * 2 ^ (q * (k + 2)) := by positivity
    have hfin : (2 * Real.pi) ^ k / (k.factorial : ℝ) *
        (B * ((ℓ0 + |σ| * |e - y0|) / 2) ^ k * |e - y0| +
          (sweepN ℓ0 σ y0 e : ℝ) * ((|σ| * (1 + max |y0| |e|)) ^ k * εo)) ≤
        8 ^ N * (2 * 2 ^ (q * (k + 2))) := by
      by_cases hneg : B * ((ℓ0 + |σ| * |e - y0|) / 2) ^ k * |e - y0| +
          (sweepN ℓ0 σ y0 e : ℝ) * ((|σ| * (1 + max |y0| |e|)) ^ k * εo) ≤ 0
      · have h0 : (2 * Real.pi) ^ k / (k.factorial : ℝ) *
            (B * ((ℓ0 + |σ| * |e - y0|) / 2) ^ k * |e - y0| +
              (sweepN ℓ0 σ y0 e : ℝ) * ((|σ| * (1 + max |y0| |e|)) ^ k * εo)) ≤ 0 :=
          mul_nonpos_of_nonneg_of_nonpos (by positivity) hneg
        have : 0 ≤ (8 : ℝ) ^ N * (2 * 2 ^ (q * (k + 2))) := by positivity
        linarith
      · push_neg at hneg
        exact mul_le_mul hc hin hneg.le (by positivity)
    calc _ ≤ 8 ^ N * (2 * 2 ^ (q * (k + 2))) := hfin
      _ ≤ 2 * 8 ^ N * 2 ^ (q * (N + 2)) := by
          have : (2 : ℝ) ^ (q * (k + 2)) ≤ 2 ^ (q * (N + 2)) :=
            pow_le_pow_right₀ (by norm_num) (Nat.mul_le_mul_left _ (by omega))
          nlinarith [pow_pos (by norm_num : (0:ℝ) < 8) N]
  calc _ ≤ ∑ _k ∈ Finset.range N, 2 * 8 ^ N * 2 ^ (q * (N + 2)) := Finset.sum_le_sum hterm
    _ = N * (2 * 8 ^ N * 2 ^ (q * (N + 2))) := by simp
    _ ≤ 2 ^ N * (2 * 8 ^ N * 2 ^ (q * (N + 2))) := by
        apply mul_le_mul_of_nonneg_right _ (by positivity)
        exact_mod_cast (Nat.lt_two_pow_self).le
    _ = 2 ^ (4 * N + 1 + q * (N + 2)) := by
        have : (8 : ℝ) ^ N = 2 ^ (3 * N) := by rw [pow_mul]; norm_num
        rw [this]
        rw [show (2 : ℝ) ^ N * (2 * 2 ^ (3 * N) * 2 ^ (q * (N + 2))) =
            2 ^ (N + (1 + 3 * N + q * (N + 2))) by simp only [pow_add, pow_one]]
        congr 1; ring

end ThreeTen
end DirichletDivisor
