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

theorem lbCRho_le_six (N : ℕ) (α s β w g K B εo X : ℝ)
    (h1 : cRho N B εo (-(α + s * lbQ1 α s g K)) (-s) (lbQ1 α s g K) 0 ≤ X)
    (h2 : cRho N B εo (2 * β * w - (α + s * lbQ1 α s g K)) (-s) (lbQ1 α s g K) 0 ≤ X)
    (h3 : cRho N B εo (α + s * lbQ2 α s g K) s (lbQ2 α s g K) (lbQ3 α s β w g K) ≤ X)
    (h4 : cRho N B εo (2 * β * w - (α + s * lbQ3 α s β w g K)) (-s) (lbQ3 α s β w g K)
      (lbQ2 α s g K) ≤ X)
    (h5 : cRho N B εo (α + s * lbQ4 α s β w g K) s (lbQ4 α s β w g K) K ≤ X)
    (h6 : cRho N B εo (α + s * lbQ4 α s β w g K - 2 * β * w) s (lbQ4 α s β w g K) K ≤ X)
    (hX : 0 ≤ X) : lbCRho N α s β w g K B εo ≤ 6 * X := by
  unfold lbCRho
  split_ifs <;> linarith

theorem lbG_inv_le (δ s β B : ℝ) (f e e' q : ℕ) (hδ : 0 < δ) (hs : 0 < s) (hβ : 0 < β) (hB : 0 ≤ B)
    (hδf : 1 / δ ≤ 2 ^ f) (hse : 1 / s ≤ 2 ^ e) (hβe : 1 / Real.sqrt β ≤ 2 ^ e')
    (hBq : B ≤ 2 ^ q) :
    1 / (δ * s * Real.sqrt β / (80 * B + 1)) ≤ 2 ^ (q + 7 + f + e + e') := by
  have hsq : 0 < Real.sqrt β := Real.sqrt_pos.2 hβ
  have e1 : 1 / (δ * s * Real.sqrt β / (80 * B + 1)) = (80 * B + 1) * (1 / δ) * (1 / s) * (1 / Real.sqrt β) := by
    field_simp
  rw [e1]
  have hq1 : (1 : ℝ) ≤ 2 ^ q := one_le_pow₀ (by norm_num)
  have hB' : 80 * B + 1 ≤ 2 ^ (q + 7) := by
    rw [pow_add]; nlinarith
  have e2 : (2 : ℝ) ^ (q + 7 + f + e + e') = 2 ^ (q + 7) * 2 ^ f * 2 ^ e * 2 ^ e' := by
    simp only [pow_add]
  rw [e2]
  have a0 : 0 ≤ 1 / δ := by positivity
  have a1 : 0 ≤ 1 / s := by positivity
  have a2 : 0 ≤ 1 / Real.sqrt β := by positivity
  exact mul_le_mul (mul_le_mul (mul_le_mul hB' hδf a0 (by positivity)) hse a1 (by positivity)) hβe a2
    (by positivity)

theorem lbEo_inv_le (N : ℕ) (δ s K g : ℝ) (f a q : ℕ) (hδ : 0 < δ) (hg : 0 < g) (hs : 0 < s)
    (hK : 0 ≤ K) (hδf : 1 / δ ≤ 2 ^ f) (hga : 1 / g ≤ 2 ^ a) (hsq : s * (1 + K) ≤ 2 ^ q) :
    1 / (δ / 60 * (2 * Real.pi * g) /
      ((2 * (1 + s * K / g) + 1) * (∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k + 1))) ≤
      2 ^ (9 + f + 2 * a + q + N + (q + a) * N) := by
  set Y : ℝ := 2 ^ (q + a) with hY
  have hY1 : (1 : ℝ) ≤ Y := one_le_pow₀ (by norm_num)
  have hy : s * (1 + K) / g ≤ Y := by
    have e1 : s * (1 + K) / g = s * (1 + K) * (1 / g) := by ring
    rw [e1, hY, pow_add]
    exact mul_le_mul hsq hga (by positivity) (by positivity)
  have hy0 : 0 ≤ s * (1 + K) / g := by positivity
  have hD : 2 * (1 + s * K / g) + 1 ≤ 2 ^ (q + a + 3) := by
    have : s * K / g ≤ Y := le_trans (div_le_div_of_nonneg_right (by nlinarith) hg.le) hy
    rw [pow_add _ (q + a) 3, ← hY]
    nlinarith
  have hS : ∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k + 1 ≤ 2 ^ N * Y ^ N := by
    have h1 : ∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k ≤ ∑ _k ∈ Finset.range N, Y ^ N := by
      apply Finset.sum_le_sum
      intro k hk
      calc (s * (1 + K) / g) ^ k ≤ Y ^ k := pow_le_pow_left₀ hy0 hy k
        _ ≤ Y ^ N := pow_le_pow_right₀ hY1 (Finset.mem_range.1 hk).le
    have h2 : ∑ _k ∈ Finset.range N, Y ^ N = N * Y ^ N := by simp
    have hN : (N : ℝ) + 1 ≤ 2 ^ N := by exact_mod_cast Nat.lt_two_pow_self
    have hYN : 1 ≤ Y ^ N := one_le_pow₀ hY1
    nlinarith
  have hδ60 : 1 / (δ / 60) ≤ 2 ^ (6 + f) := by
    have : 1 / (δ / 60) = 60 * (1 / δ) := by field_simp
    rw [this, pow_add]
    have h0 : (0 : ℝ) ≤ 2 ^ f := by positivity
    have h6 : (2 : ℝ) ^ 6 = 64 := by norm_num
    rw [h6]
    linarith
  have hpi : 1 ≤ 2 * Real.pi := by linarith [Real.pi_gt_three]
  have e1 : 1 / (δ / 60 * (2 * Real.pi * g) /
      ((2 * (1 + s * K / g) + 1) * (∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k + 1))) =
      (1 / (δ / 60)) * (1 / (2 * Real.pi)) * (1 / g) * (2 * (1 + s * K / g) + 1) *
        (∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k + 1) := by
    field_simp
  rw [e1]
  have hpi' : 1 / (2 * Real.pi) ≤ 1 := by
    rw [div_le_one (by positivity)]; exact hpi
  have hpos1 : 0 ≤ 1 / (δ / 60) := by positivity
  have hpos2 : 0 ≤ 1 / (2 * Real.pi) := by positivity
  have hpos3 : 0 ≤ 1 / g := by positivity
  have hD0 : 0 ≤ 2 * (1 + s * K / g) + 1 := by positivity
  have hS0 : 0 ≤ ∑ k ∈ Finset.range N, (s * (1 + K) / g) ^ k + 1 := by positivity
  have t1 : (1 / (δ / 60)) * (1 / (2 * Real.pi)) ≤ 2 ^ (6 + f) * 1 :=
    mul_le_mul hδ60 hpi' hpos2 (by positivity)
  have t2 : (1 / (δ / 60)) * (1 / (2 * Real.pi)) * (1 / g) ≤ 2 ^ (6 + f) * 1 * 2 ^ a :=
    mul_le_mul t1 hga hpos3 (by positivity)
  have t3 := mul_le_mul t2 hD (by positivity) (by positivity)
  have t4 := mul_le_mul t3 hS hS0 (by positivity)
  refine t4.trans (le_of_eq ?_)
  rw [hY, ← pow_mul]
  simp only [pow_add, mul_one]
  ring

theorem lbRho0_inv_le (δ C : ℝ) (f x : ℕ) (hδ : 0 < δ) (hC : 0 ≤ C) (hδf : 1 / δ ≤ 2 ^ f)
    (hCx : C ≤ 2 ^ x) : 1 / (δ / 60 / (C + 1)) ≤ 2 ^ (f + x + 7) := by
  have e1 : 1 / (δ / 60 / (C + 1)) = 60 * (1 / δ) * (C + 1) := by field_simp
  rw [e1]
  have hx1 : (1 : ℝ) ≤ 2 ^ x := one_le_pow₀ (by norm_num)
  have h0 : (0 : ℝ) ≤ 2 ^ f := by positivity
  have h1 : 60 * (1 / δ) ≤ 64 * 2 ^ f := by linarith
  have h2 : C + 1 ≤ 2 * 2 ^ x := by linarith
  have e2 : (2 : ℝ) ^ (f + x + 7) = 64 * 2 ^ f * (2 * 2 ^ x) := by
    simp only [pow_add]; norm_num; ring
  rw [e2]
  exact mul_le_mul h1 h2 (by positivity) (by positivity)

end ThreeTen
end DirichletDivisor
