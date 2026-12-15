module

public import Mathlib
public import DirichletDivisor.FrequencyLocalized.CubicDyadic
public import DirichletDivisor.FrequencyLocalized.CubicQ3
public import DirichletDivisor.ThreeTen.ReciprocalMomentTable

@[expose] public section

set_option linter.style.whitespace false

/-!
# Low modes (`h ≤ L`, `L = (log N)^C`): block phases are cheap

Roadmap queue item 4 (`notes/3-10_roadmap.md` §2.A).  For the low harmonics the *whole*
cubic phase on a block is `O(L)`, so no Hiary evaluator is needed: the cubic factor
`e(-(hNK³/B⁴) t³)` is a degree-`O(L + log N)` polynomial in `t` up to error `N⁻²`, and the
quartic remainder is `≤ L N^(-7/30)`.  Everything is on the same shells as the middle regime
(`X ≥ N^(3/10)`, `K ≤ X / R`, `R = N^(7/30)`).

Contents:
* `low_cubic_phase_le`   : `h N K³ / B⁴ ≤ L` for `h ≤ L`.
* `low_quartic_le`       : `h N K⁴ / B⁵ ≤ L N^(-7/30)`.
* `pow_div_factorial_le_half_pow` : `a^T / T! ≤ 2^(-T)` once `T ≥ 7a`.
* `low_cubicFactor_taylor_error` / `low_cubicFactor_error_le` : Taylor error of the cubic
  factor, `≤ 2/N²` at order `lowTaylorOrder N L = 56 L + 2 (log₂ N + 1)`.
* `low_cubic_block_factor_error` : the above on a block, with the hypotheses of the shell.
* `low_mode_calls_le` : `L · #blocks ≤ 3 L (log₂ Y + 1) N^(7/30)`, the `R`-only count.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Size of the cubic and quartic phase terms for `h ≤ L` -/

/-- For `h ≤ Lam` the cubic phase coefficient of a block is at most `Lam`:
`h N K³ / B⁴ ≤ h N / (R³ X) ≤ h`, because `R³ X ≥ N^(7/10) N^(3/10) = N`. -/
theorem low_cubic_phase_le (N : ℕ) (hN : 0 < N) (Lam h K B X : ℝ) (hh : 0 ≤ h)
    (hhL : h ≤ Lam) (hK0 : 0 ≤ K) (hK : K ≤ X / cubicScale N)
    (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ X) (hXB : X ≤ B) :
    h * (N : ℝ) * K ^ 3 / B ^ 4 ≤ Lam := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hRpos : 0 < cubicScale N := cubicScale_pos N hN
  have hXpos : 0 < X := lt_of_lt_of_le (Real.rpow_pos_of_pos hNpos _) hXlow
  have hBpos : 0 < B := lt_of_lt_of_le hXpos hXB
  have hR3 : cubicScale N ^ 3 = (N : ℝ) ^ (7 / 10 : ℝ) := by
    unfold cubicScale
    rw [← Real.rpow_natCast, ← Real.rpow_mul hNpos.le]
    norm_num
  have hR3pos : 0 < cubicScale N ^ 3 := pow_pos hRpos 3
  have hK3 : K ^ 3 ≤ X ^ 3 / cubicScale N ^ 3 := by
    rw [← div_pow]
    exact pow_le_pow_left₀ hK0 hK 3
  have hs1 : h * (N : ℝ) * K ^ 3 / B ^ 4
      ≤ h * (N : ℝ) * (X ^ 3 / cubicScale N ^ 3) / X ^ 4 := by
    have hnum : h * (N : ℝ) * K ^ 3 ≤ h * (N : ℝ) * (X ^ 3 / cubicScale N ^ 3) :=
      mul_le_mul_of_nonneg_left hK3 (mul_nonneg hh hNpos.le)
    have hden : X ^ 4 ≤ B ^ 4 := pow_le_pow_left₀ hXpos.le hXB 4
    calc h * (N : ℝ) * K ^ 3 / B ^ 4
        ≤ h * (N : ℝ) * (X ^ 3 / cubicScale N ^ 3) / B ^ 4 :=
          div_le_div_of_nonneg_right hnum (by positivity)
      _ ≤ h * (N : ℝ) * (X ^ 3 / cubicScale N ^ 3) / X ^ 4 := by
          apply div_le_div_of_nonneg_left _ (by positivity) hden
          positivity
  have hs2 : h * (N : ℝ) * (X ^ 3 / cubicScale N ^ 3) / X ^ 4
      = h * (N : ℝ) / (cubicScale N ^ 3 * X) := by
    field_simp
  have hprod : (N : ℝ) ≤ cubicScale N ^ 3 * X := by
    have e : (N : ℝ) ^ (7 / 10 : ℝ) * (N : ℝ) ^ (3 / 10 : ℝ) = (N : ℝ) := by
      rw [← Real.rpow_add hNpos]
      norm_num
    calc (N : ℝ) = (N : ℝ) ^ (7 / 10 : ℝ) * (N : ℝ) ^ (3 / 10 : ℝ) := e.symm
      _ ≤ cubicScale N ^ 3 * X := by
          rw [hR3]
          exact mul_le_mul_of_nonneg_left hXlow (Real.rpow_pos_of_pos hNpos _).le
  have hs3 : h * (N : ℝ) / (cubicScale N ^ 3 * X) ≤ h := by
    rw [div_le_iff₀ (by positivity)]
    exact mul_le_mul_of_nonneg_left hprod hh
  calc h * (N : ℝ) * K ^ 3 / B ^ 4
      ≤ h * (N : ℝ) * (X ^ 3 / cubicScale N ^ 3) / X ^ 4 := hs1
    _ = h * (N : ℝ) / (cubicScale N ^ 3 * X) := hs2
    _ ≤ h := hs3
    _ ≤ Lam := hhL

/-- For `h ≤ Lam` the quartic remainder coefficient is `≤ Lam · N^(-7/30)`:
`h N K⁴ / B⁵ ≤ h N / (R⁴ X) ≤ h N / N^(37/30)`. -/
theorem low_quartic_le (N : ℕ) (hN : 0 < N) (Lam h K B X : ℝ) (hh : 0 ≤ h)
    (hhL : h ≤ Lam) (hK0 : 0 ≤ K) (hK : K ≤ X / cubicScale N)
    (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ X) (hXB : X ≤ B) :
    h * (N : ℝ) * K ^ 4 / B ^ 5 ≤ Lam * (N : ℝ) ^ (-(7 / 30) : ℝ) := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hRpos : 0 < cubicScale N := cubicScale_pos N hN
  have hXpos : 0 < X := lt_of_lt_of_le (Real.rpow_pos_of_pos hNpos _) hXlow
  have hBpos : 0 < B := lt_of_lt_of_le hXpos hXB
  have hR4 : cubicScale N ^ 4 = (N : ℝ) ^ (14 / 15 : ℝ) := by
    unfold cubicScale
    rw [← Real.rpow_natCast, ← Real.rpow_mul hNpos.le]
    norm_num
  have hR4pos : 0 < cubicScale N ^ 4 := pow_pos hRpos 4
  have hK4 : K ^ 4 ≤ X ^ 4 / cubicScale N ^ 4 := by
    rw [← div_pow]
    exact pow_le_pow_left₀ hK0 hK 4
  have hs1 : h * (N : ℝ) * K ^ 4 / B ^ 5
      ≤ h * (N : ℝ) * (X ^ 4 / cubicScale N ^ 4) / X ^ 5 := by
    have hnum : h * (N : ℝ) * K ^ 4 ≤ h * (N : ℝ) * (X ^ 4 / cubicScale N ^ 4) :=
      mul_le_mul_of_nonneg_left hK4 (mul_nonneg hh hNpos.le)
    have hden : X ^ 5 ≤ B ^ 5 := pow_le_pow_left₀ hXpos.le hXB 5
    calc h * (N : ℝ) * K ^ 4 / B ^ 5
        ≤ h * (N : ℝ) * (X ^ 4 / cubicScale N ^ 4) / B ^ 5 :=
          div_le_div_of_nonneg_right hnum (by positivity)
      _ ≤ h * (N : ℝ) * (X ^ 4 / cubicScale N ^ 4) / X ^ 5 := by
          apply div_le_div_of_nonneg_left _ (by positivity) hden
          positivity
  have hs2 : h * (N : ℝ) * (X ^ 4 / cubicScale N ^ 4) / X ^ 5
      = h * (N : ℝ) / (cubicScale N ^ 4 * X) := by
    field_simp
  have e2 : (N : ℝ) ^ (14 / 15 : ℝ) * (N : ℝ) ^ (3 / 10 : ℝ) = (N : ℝ) ^ (37 / 30 : ℝ) := by
    rw [← Real.rpow_add hNpos]
    norm_num
  have hprod : (N : ℝ) ^ (37 / 30 : ℝ) ≤ cubicScale N ^ 4 * X := by
    rw [← e2, hR4]
    exact mul_le_mul_of_nonneg_left hXlow (Real.rpow_pos_of_pos hNpos _).le
  have he : (N : ℝ) / (N : ℝ) ^ (37 / 30 : ℝ) = (N : ℝ) ^ (-(7 / 30) : ℝ) := by
    have h1 : (N : ℝ) ^ (-(7 / 30) : ℝ) = (N : ℝ) ^ ((1 : ℝ) - 37 / 30) := by norm_num
    rw [h1, Real.rpow_sub hNpos, Real.rpow_one]
  have hpowpos : 0 < (N : ℝ) ^ (37 / 30 : ℝ) := Real.rpow_pos_of_pos hNpos _
  calc h * (N : ℝ) * K ^ 4 / B ^ 5
      ≤ h * (N : ℝ) * (X ^ 4 / cubicScale N ^ 4) / X ^ 5 := hs1
    _ = h * (N : ℝ) / (cubicScale N ^ 4 * X) := hs2
    _ ≤ h * (N : ℝ) / (N : ℝ) ^ (37 / 30 : ℝ) :=
        div_le_div_of_nonneg_left (mul_nonneg hh hNpos.le) hpowpos hprod
    _ = h * ((N : ℝ) / (N : ℝ) ^ (37 / 30 : ℝ)) := by ring
    _ = h * (N : ℝ) ^ (-(7 / 30) : ℝ) := by rw [he]
    _ ≤ Lam * (N : ℝ) ^ (-(7 / 30) : ℝ) :=
        mul_le_mul_of_nonneg_right hhL (Real.rpow_pos_of_pos hNpos _).le

/-! ## Taylor tail with large argument -/

/-- `a^T / T! ≤ 2^(-T)` as soon as `T ≥ 7a`.  (From `x^T/T! ≤ eˣ` at `x = T/2` and
`√e ≤ 7/4`, since `(2/7) · (7/4) = 1/2`.) -/
theorem pow_div_factorial_le_half_pow (a : ℝ) (ha : 0 ≤ a) (T : ℕ) (hT : 7 * a ≤ (T : ℝ)) :
    a ^ T / (T.factorial : ℝ) ≤ (1 / 2 : ℝ) ^ T := by
  rcases Nat.eq_zero_or_pos T with h0 | hpos
  · subst h0
    simp
  · have hfac : (0 : ℝ) < (T.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos T
    have hTpos : (0 : ℝ) < (T : ℝ) := by exact_mod_cast hpos
    have h := Real.pow_div_factorial_le_exp ((T : ℝ) * (1 / 2)) (by positivity) T
    rw [Real.exp_natCast_mul] at h
    have hy : Real.exp (1 / 2) ≤ 7 / 4 := by
      have hsq : Real.exp (1 / 2) * Real.exp (1 / 2) = Real.exp 1 := by
        rw [← Real.exp_add]
        norm_num
      have h1 := Real.exp_one_lt_d9
      have hy0 := Real.exp_pos (1 / 2 : ℝ)
      nlinarith
    have haT : a ≤ (T : ℝ) / 7 := by linarith
    have h1 : a ^ T ≤ ((T : ℝ) / 7) ^ T := pow_le_pow_left₀ ha haT T
    have h2 : ((T : ℝ) / 7) ^ T = (2 / 7 : ℝ) ^ T * ((T : ℝ) * (1 / 2)) ^ T := by
      rw [← mul_pow]
      congr 1
      ring
    have h3 : (2 / 7 : ℝ) ^ T * Real.exp (1 / 2) ^ T ≤ (1 / 2 : ℝ) ^ T := by
      rw [← mul_pow]
      exact pow_le_pow_left₀ (by positivity) (by linarith) T
    calc a ^ T / (T.factorial : ℝ)
        ≤ ((T : ℝ) / 7) ^ T / (T.factorial : ℝ) := div_le_div_of_nonneg_right h1 hfac.le
      _ = (2 / 7 : ℝ) ^ T * (((T : ℝ) * (1 / 2)) ^ T / (T.factorial : ℝ)) := by
          rw [h2]
          ring
      _ ≤ (2 / 7 : ℝ) ^ T * Real.exp (1 / 2) ^ T :=
          mul_le_mul_of_nonneg_left h (by positivity)
      _ ≤ (1 / 2 : ℝ) ^ T := h3

/-- `‖2π i c‖ = 2π |c|` for real `c`. -/
theorem norm_twoPiI_real (c : ℝ) :
    ‖2 * Real.pi * Complex.I * (c : ℂ)‖ = 2 * Real.pi * |c| := by
  have h : 2 * (Real.pi : ℂ) * Complex.I * (c : ℂ)
      = ((2 * Real.pi * c : ℝ) : ℂ) * Complex.I := by
    push_cast
    ring
  rw [h, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs,
    abs_mul, abs_mul, abs_of_pos Real.pi_pos]
  norm_num

/-- **Taylor error of a bounded-phase factor.**  If `|c| ≤ L` and `T ≥ 56 L`, the order-`T`
Taylor polynomial of `e(c)` has error `≤ 2 · 2^(-T)`. -/
theorem low_cubicFactor_taylor_error (L : ℕ) (c : ℝ) (hc : |c| ≤ (L : ℝ)) (T : ℕ)
    (hT : 56 * L ≤ T) :
    ‖unitPhase c - unitPhaseTaylor T c‖ ≤ 2 * (1 / 2 : ℝ) ^ T := by
  have hn := norm_twoPiI_real c
  have hpi := Real.pi_le_four
  have hpi0 := Real.pi_pos
  have habs := abs_nonneg c
  have hL0 : (0 : ℝ) ≤ (L : ℝ) := Nat.cast_nonneg _
  have hTr : (56 : ℝ) * L ≤ (T : ℝ) := by exact_mod_cast hT
  have ha0 : 0 ≤ 2 * Real.pi * |c| := by positivity
  have ha8 : 2 * Real.pi * |c| ≤ 8 * (L : ℝ) := by
    nlinarith [mul_nonneg (sub_nonneg.2 hpi) habs, hc]
  have hratio : ‖2 * Real.pi * Complex.I * (c : ℂ)‖ / ((T.succ : ℕ) : ℝ) ≤ 1 / 2 := by
    rw [hn, div_le_iff₀ (by positivity)]
    push_cast
    linarith
  have h1 := norm_unitPhase_sub_taylor_le T c hratio
  rw [hn] at h1
  have h2 : (2 * Real.pi * |c|) ^ T / (T.factorial : ℝ) ≤ (1 / 2 : ℝ) ^ T :=
    pow_div_factorial_le_half_pow _ ha0 T (by linarith)
  linarith

/-- Taylor order for the low band: `56 L + 2 (log₂ N + 1) = O(L + log N)`. -/
def lowTaylorOrder (N L : ℕ) : ℕ := 56 * L + 2 * (Nat.log 2 N + 1)

theorem lowTaylorOrder_ge (N L : ℕ) : 56 * L ≤ lowTaylorOrder N L := by
  unfold lowTaylorOrder
  omega

theorem lowTaylorOrder_power_bound (N L : ℕ) : N ^ 2 ≤ 2 ^ lowTaylorOrder N L := by
  let k : ℕ := Nat.log 2 N + 1
  have hlog : N < 2 ^ k := by
    dsimp [k]
    exact Nat.lt_pow_succ_log_self (by norm_num : 1 < 2) N
  have hsquare : N ^ 2 ≤ (2 ^ k) ^ 2 := by
    gcongr
  have hsquareEq : (2 ^ k) ^ 2 = 2 ^ (2 * k) := by
    calc (2 ^ k) ^ 2 = (2 ^ k) * (2 ^ k) := by rw [pow_two]
      _ = 2 ^ (k + k) := by rw [← pow_add]
      _ = 2 ^ (2 * k) := by congr 1 <;> omega
  have hexp : 2 * k ≤ lowTaylorOrder N L := by
    dsimp [k, lowTaylorOrder]
    omega
  have hpow : 2 ^ (2 * k) ≤ 2 ^ lowTaylorOrder N L := by
    gcongr
  calc N ^ 2 ≤ (2 ^ k) ^ 2 := hsquare
    _ = 2 ^ (2 * k) := hsquareEq
    _ ≤ 2 ^ lowTaylorOrder N L := hpow

/-- The cubic factor `e(c)`, `|c| ≤ L`, is a polynomial of degree `lowTaylorOrder N L` up to
error `2 / N²`. -/
theorem low_cubicFactor_error_le (N L : ℕ) (hN : 0 < N) (c : ℝ) (hc : |c| ≤ (L : ℝ)) :
    ‖unitPhase c - unitPhaseTaylor (lowTaylorOrder N L) c‖ ≤ 2 / (N : ℝ) ^ 2 := by
  refine (low_cubicFactor_taylor_error L c hc _ (lowTaylorOrder_ge N L)).trans ?_
  have hNr : (0 : ℝ) < (N : ℝ) ^ 2 := by positivity
  have hpow : (N : ℝ) ^ 2 ≤ (2 : ℝ) ^ lowTaylorOrder N L := by
    exact_mod_cast lowTaylorOrder_power_bound N L
  have h := one_div_le_one_div_of_le hNr hpow
  have e : (1 / 2 : ℝ) ^ lowTaylorOrder N L = 1 / (2 : ℝ) ^ lowTaylorOrder N L := by
    rw [one_div_pow]
  rw [e]
  calc 2 * (1 / (2 : ℝ) ^ lowTaylorOrder N L)
      ≤ 2 * (1 / (N : ℝ) ^ 2) := mul_le_mul_of_nonneg_left h (by norm_num)
    _ = 2 / (N : ℝ) ^ 2 := by ring

/-- **Block-level statement.**  On a shell block (`X ≥ N^(3/10)`, `K ≤ X/R`, `X ≤ B`,
`0 ≤ h ≤ L`, `t ∈ [0,1]`) the cubic factor `e(-(hNK³/B⁴) t³)` equals its Taylor polynomial of
degree `lowTaylorOrder N L` up to `2/N²`. -/
theorem low_cubic_block_factor_error (N : ℕ) (hN : 0 < N) (L : ℕ) (h K B X t : ℝ)
    (hh : 0 ≤ h) (hhL : h ≤ (L : ℝ)) (hK0 : 0 ≤ K) (hK : K ≤ X / cubicScale N)
    (hXlow : (N : ℝ) ^ (3 / 10 : ℝ) ≤ X) (hXB : X ≤ B) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    ‖unitPhase (-(h * (N : ℝ) * K ^ 3 / B ^ 4) * t ^ 3)
        - unitPhaseTaylor (lowTaylorOrder N L) (-(h * (N : ℝ) * K ^ 3 / B ^ 4) * t ^ 3)‖
      ≤ 2 / (N : ℝ) ^ 2 := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hA0 : 0 ≤ h * (N : ℝ) * K ^ 3 / B ^ 4 := by positivity
  have hA := low_cubic_phase_le N hN (L : ℝ) h K B X hh hhL hK0 hK hXlow hXB
  have ht3 : t ^ 3 ≤ 1 := pow_le_one₀ ht0 ht1
  have hc : |-(h * (N : ℝ) * K ^ 3 / B ^ 4) * t ^ 3| ≤ (L : ℝ) := by
    rw [abs_mul, abs_neg, abs_of_nonneg hA0, abs_of_nonneg (pow_nonneg ht0 3)]
    calc h * (N : ℝ) * K ^ 3 / B ^ 4 * t ^ 3
        ≤ h * (N : ℝ) * K ^ 3 / B ^ 4 * 1 := mul_le_mul_of_nonneg_left ht3 hA0
      _ = h * (N : ℝ) * K ^ 3 / B ^ 4 := mul_one _
      _ ≤ (L : ℝ) := hA
  exact low_cubicFactor_error_le N L hN _ hc

/-! ## Call count: the low band costs `R · polylog`, not `H R` -/

/-- `L` harmonics times the dyadic block family: `≤ 3 L (log₂ Y + 1) N^(7/30)`. -/
theorem low_mode_calls_le (N Y L : ℕ) (hN : 2 ^ 36 ≤ N) :
    (L : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)
      ≤ 3 * (L : ℝ) * ((Nat.log 2 Y : ℝ) + 1) * (N : ℝ) ^ (7 / 30 : ℝ) := by
  have hc := cubicDyadicBlocks_card_le N Y hN
  have hL : (0 : ℝ) ≤ (L : ℝ) := Nat.cast_nonneg _
  have hR : cubicScale N = (N : ℝ) ^ (7 / 30 : ℝ) := rfl
  calc (L : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)
      ≤ (L : ℝ) * (((Nat.log 2 Y : ℝ) + 1) * (3 * cubicScale N)) :=
        mul_le_mul_of_nonneg_left hc hL
    _ = 3 * (L : ℝ) * ((Nat.log 2 Y : ℝ) + 1) * (N : ℝ) ^ (7 / 30 : ℝ) := by
        rw [hR]
        ring

/-- The same count against the global budget `N^(3/10)`: `7/30 ≤ 3/10`. -/
theorem low_mode_calls_le_three_tenths (N Y L : ℕ) (hN : 2 ^ 36 ≤ N) :
    (L : ℝ) * ((cubicDyadicBlocks N Y).card : ℝ)
      ≤ 3 * (L : ℝ) * ((Nat.log 2 Y : ℝ) + 1) * (N : ℝ) ^ (3 / 10 : ℝ) := by
  have h1 := low_mode_calls_le N Y L hN
  have hN1 : (1 : ℝ) ≤ (N : ℝ) := by
    have : 1 ≤ N := le_trans (by norm_num) hN
    exact_mod_cast this
  have hexp : (N : ℝ) ^ (7 / 30 : ℝ) ≤ (N : ℝ) ^ (3 / 10 : ℝ) :=
    Real.rpow_le_rpow_of_exponent_le hN1 (by norm_num)
  have hnn : 0 ≤ 3 * (L : ℝ) * ((Nat.log 2 Y : ℝ) + 1) := by positivity
  exact h1.trans (mul_le_mul_of_nonneg_left hexp hnn)

end ThreeTen
end DirichletDivisor
