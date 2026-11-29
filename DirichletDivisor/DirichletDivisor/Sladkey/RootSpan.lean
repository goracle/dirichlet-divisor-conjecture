import DirichletDivisor.Sladkey.RootModel

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: the root-span input `hA`, proved from the top-level geometry

In `weighted_sladkey.py` the top-level region for `a2 = s`, `a1 = s + 1` has
`w = a1 x2 + y2 − c5`, `h = a2 x5 + y5 − c2`, hence (since `a1 − a2 = 1`)
`w + h = x2 − x5 = isqrt(n/s) − (isqrt(n/(s+1)) + 1)`, where `x2 = isqrt(n/a2)`
(for `s = 1`, `x2 = x_max = isqrt n`) and `x4 = isqrt(n/a1)`.  We take this as the interface
hypothesis `hWH : W s + H s + (isqrt(n/(s+1)) + 1) = isqrt(n/s)`.

From it: `(W + H)² s³ ≤ n/4` (exactly the note's `A_a ≤ √n/(2 r^(3/2))`), and fuel `isqrt n`
suffices.
-/

namespace DirichletDivisor
namespace Sladkey

theorem root_span_real (n s a b d : ℝ) (hs : 0 < s) (hn : 0 < n) (hd : 0 ≤ d) (hb0 : 0 ≤ b)
    (hab : a = d + b) (ha : a * a * s ≤ n) (hb : n ≤ (s + 1) * (b * b)) :
    d ^ 2 * s ^ 3 ≤ n / 4 := by
  subst hab
  have s1 : s * (s + 1) * ((d + b) * (d + b) - b * b) ≤ n := by
    nlinarith [mul_le_mul_of_nonneg_left ha (by linarith : (0 : ℝ) ≤ s + 1),
      mul_le_mul_of_nonneg_left hb hs.le]
  have hs1 : 0 < s + 1 := by linarith
  have h2 : 0 ≤ s * (s + 1) * d ^ 2 := by positivity
  have P : s * (s + 1) * d * b ≤ n / 2 := by nlinarith [s1, h2]
  have P0 : 0 ≤ s * (s + 1) * d * b := by positivity
  have Q : (s * (s + 1) * d * b) ^ 2 ≤ (n / 2) ^ 2 := pow_le_pow_left₀ P0 P 2
  have R : s ^ 2 * (s + 1) * d ^ 2 * n ≤ s ^ 2 * (s + 1) * d ^ 2 * ((s + 1) * (b * b)) :=
    mul_le_mul_of_nonneg_left hb (by positivity)
  have T : s ^ 2 * (s + 1) * d ^ 2 * n ≤ (n / 4) * n := by nlinarith [Q, R]
  have U : s ^ 2 * (s + 1) * d ^ 2 ≤ n / 4 := le_of_mul_le_mul_right T hn
  nlinarith [U, mul_nonneg (sq_nonneg s) (sq_nonneg d)]

theorem root_A_bound (n s W H : ℕ) (hs : 1 ≤ s) (hn : 0 < n)
    (hWH : W + H + (Nat.sqrt (n / (s + 1)) + 1) = Nat.sqrt (n / s)) :
    ((W : ℝ) + H) ^ 2 * (s : ℝ) ^ 3 ≤ (n : ℝ) / 4 := by
  have hspos : (0 : ℝ) < s := by exact_mod_cast hs
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have ha_nat : Nat.sqrt (n / s) * Nat.sqrt (n / s) * s ≤ n :=
    le_trans (Nat.mul_le_mul_right s (Nat.sqrt_le (n / s))) (Nat.div_mul_le_self n s)
  have hlt : n / (s + 1) < (Nat.sqrt (n / (s + 1)) + 1) * (Nat.sqrt (n / (s + 1)) + 1) :=
    Nat.lt_succ_sqrt (n / (s + 1))
  have hn1 : n < (s + 1) * (n / (s + 1) + 1) := Nat.lt_mul_div_succ n (Nat.succ_pos s)
  have hb_nat : n ≤ (s + 1) * ((Nat.sqrt (n / (s + 1)) + 1) * (Nat.sqrt (n / (s + 1)) + 1)) :=
    le_of_lt (lt_of_lt_of_le hn1 (Nat.mul_le_mul_left _ hlt))
  have ha : (Nat.sqrt (n / s) : ℝ) * (Nat.sqrt (n / s) : ℝ) * (s : ℝ) ≤ (n : ℝ) := by
    exact_mod_cast ha_nat
  have hb : (n : ℝ) ≤ ((s : ℝ) + 1) * (((Nat.sqrt (n / (s + 1)) : ℝ) + 1) *
      ((Nat.sqrt (n / (s + 1)) : ℝ) + 1)) := by
    exact_mod_cast hb_nat
  have hab : (Nat.sqrt (n / s) : ℝ) = ((W : ℝ) + H) + ((Nat.sqrt (n / (s + 1)) : ℝ) + 1) := by
    have : ((W + H + (Nat.sqrt (n / (s + 1)) + 1) : ℕ) : ℝ) = (Nat.sqrt (n / s) : ℝ) := by
      rw [hWH]
    push_cast at this
    linarith
  have hb0 : (0 : ℝ) ≤ (Nat.sqrt (n / (s + 1)) : ℝ) + 1 := by positivity
  exact root_span_real n s _ _ _ hspos hnpos (by positivity) hb0 hab ha hb

/-- `hA` for the root family, with `γ = 1/2` (`4 γ³ = 1/2 ≥ 1/4`). -/
theorem hA_of_WH (n s W H : ℕ) (t : ℝ) (hn : (n : ℝ) = t ^ 3) (hs : 1 ≤ s) (hn0 : 0 < n)
    (hWH : W + H + (Nat.sqrt (n / (s + 1)) + 1) = Nat.sqrt (n / s)) :
    ((W : ℝ) + H) ^ 2 * (s : ℝ) ^ 3 ≤ 4 * (1 / 2 : ℝ) ^ 3 * t ^ 3 := by
  have h := root_A_bound n s W H hs hn0 hWH
  rw [hn] at h
  have : 0 ≤ t ^ 3 := by rw [← hn]; positivity
  nlinarith [h]

theorem hfuel_of_WH (n s W H : ℕ) (hs : 1 ≤ s)
    (hWH : W + H + (Nat.sqrt (n / (s + 1)) + 1) = Nat.sqrt (n / s)) :
    W + H ≤ Nat.sqrt n := by
  have h1 : Nat.sqrt (n / s) ≤ Nat.sqrt n := Nat.sqrt_le_sqrt (Nat.div_le_self n s)
  omega

/-- **Total work upper bound**, with the root span input and the fuel discharged:
`∑ work ≤ (1 + C) t (1 + ln c' + ln n / 3) + Ub`  (`2(1+C) γ` with `γ = 1/2`). -/
theorem total_work_upper_final (n C F : ℕ) (hC : 1 ≤ C) (hF : Nat.sqrt n ≤ F) (hF1 : 1 ≤ F)
    (W H C1 C2 : ℕ → ℕ) (rs0 : Finset ℕ) (R : ℕ) (hrs : rs0 ⊆ Finset.Icc 1 R)
    (t c' : ℝ) (hn : (n : ℝ) = t ^ 3) (hn0 : 0 < n) (ht : 0 < t)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (hWH : ∀ s ∈ rs0, W s + H s + (Nat.sqrt (n / (s + 1)) + 1) = Nat.sqrt (n / s))
    (hT : ∀ s ∈ rs0, 0 < W s → 0 < H s → TreeMono n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)))
    (Ub : ℝ)
    (hfb : (∑ s ∈ rs0.filter (fun s => 0 < W s ∧ 0 < H s),
      (runFb n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)) : ℝ)) ≤ Ub) :
    (∑ s ∈ rs0, ((run n C F (mkRoot s (W s) (H s) (C1 s) (C2 s))).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) * ((1 / 2 : ℝ) * t * (1 + (Real.log c' + Real.log n / 3))) + Ub := by
  refine total_work_upper_roots n C F hC hF1 W H C1 C2 rs0 R hrs t (1 / 2) c' hn ht (by norm_num)
    hR0 hRt hT ?_ ?_ Ub hfb
  · intro s hs _ _
    exact hA_of_WH n s (W s) (H s) t hn (Finset.mem_Icc.mp (hrs hs)).1 hn0 (hWH s hs)
  · intro s hs _ _
    exact (hfuel_of_WH n s (W s) (H s) (Finset.mem_Icc.mp (hrs hs)).1 (hWH s hs)).trans hF

end Sladkey
end DirichletDivisor
