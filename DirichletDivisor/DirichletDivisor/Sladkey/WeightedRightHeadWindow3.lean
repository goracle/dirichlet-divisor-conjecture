module

public import Mathlib
public import DirichletDivisor.Sladkey.WeightedRightHeadWindow
public import DirichletDivisor.Sladkey.WeightedRightHeadDelta

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma R: the three-node window

Build-confirmed in the owner-reported green aggregate build at repo head d6408fc (2026-12-04).
This is a three-node q→∞ model window; it does not close the exact finite-q tree-level Lemma R and
is not on the `WeightedHstep` correctness dependency path.

The two-node window (`WeightedRightHeadWindow`) has only about 0.01% of slack at `eta = 1/4`
in the chain model, far less than the finite-`q` corrections (~0.1% before cancellations).
Adding one more node (`x5 >= 0` three nodes back instead of two) gives about 0.3% of slack at
`eta = 1/4` in the model (about 0.4% on exact finite-`q` chains).

Notation as in `WeightedRightHeadWindow`; nodes `A = i-2`, `B = i-1`, `C = i`.

* `window_linear3` : (S) at A, B, C, (X) at A, B, C, (U) at C, (W) at C, `x0 >= 0` imply
    (d3) `L_C + L_B/2 + L_A/4 > 5`   and   (f3) `Delta + L_C/2 + L_B/4 + L_A/8 > 27/2 - eta`.
* `polyS3_pos` : `9s^5 - 177s^4 + 769s^3 - 1091s^2 + 198s + 324 > 0` for `s >= 287/20`
    (largest real root 14.2637; all coefficients positive after the shift).
* `polyW3_pos` : `-8s^6 + 194s^5 - 1391s^4 + 4043s^3 - 4627s^2 + 867s + 954 > 0` for
    `7 <= s <= 287/20` (largest real root 14.4467; six interval pieces).
* `identS3`, `identW3` : `Istar s * c = 5 - PS/(2 den)`, resp. `53/4 - PW/(4 den)`,
    `den = (s-3)^2 (s-2)(s-1)(3s+1)`.
* `model_threshold3` : in the chain model, (d3) and (f3) with `eta <= 1/4` force `Istar s <= I`.
* `model_threshold3_width` : same with the width error bounded by `delta5Model`
    (hypothesis `10 <= I/s^2`).
-/

namespace WeightedRightHeadWindow

/-- The purely linear part of the three-node window argument. -/
theorem window_linear3 (LA LB LC yA yB yC x0 xA xB xC Δ η : ℝ)
    (hx0 : 0 ≤ x0)
    (hSA : 2 * yA + x0 < LA) (hXA : 2 - yA ≤ xA)
    (hSB : 2 * yB + xA < LB) (hXB : 2 - yB ≤ xB)
    (hSC : 2 * yC + xB < LC) (hUC : 1 ≤ yC) (hXC : 2 - yC ≤ xC)
    (hW : 10 - η + xC ≤ Δ) :
    5 < LC + LB / 2 + LA / 4 ∧ 27 / 2 - η < Δ + LC / 2 + LB / 4 + LA / 8 := by
  constructor <;> linarith

/-- Regime S polynomial (three nodes); positive coefficients after the shift `s = 287/20 + t`. -/
theorem polyS3_pos (s : ℝ) (hs : 287 / 20 ≤ s) :
    0 < 9 * s ^ 5 - 177 * s ^ 4 + 769 * s ^ 3 - 1091 * s ^ 2 + 198 * s + 324 := by
  have ht : 0 ≤ s - 287 / 20 := by linarith
  have key : 9 * s ^ 5 - 177 * s ^ 4 + 769 * s ^ 3 - 1091 * s ^ 2 + 198 * s + 324
      = 9 * (s - 287 / 20) ^ 5 + 1875 / 4 * (s - 287 / 20) ^ 4
        + 365689 / 40 * (s - 287 / 20) ^ 3 + 63418931 / 800 * (s - 287 / 20) ^ 2
        + 8320048393 / 32000 * (s - 287 / 20) + 69934372723 / 3200000 := by ring
  rw [key]
  have h2 := pow_nonneg ht 2
  have h3 := pow_nonneg ht 3
  have h4 := pow_nonneg ht 4
  have h5 := pow_nonneg ht 5
  linarith

/-- One interval piece for regime W (three nodes), in `t = s - 7`: termwise bound with the
positive-coefficient terms evaluated at `a` and the negative ones at `b`. -/
theorem polyW3_piece (t a b : ℝ) (ha : 0 ≤ a) (hat : a ≤ t) (htb : t ≤ b)
    (hpos : 0 < 146624 + 144192 * a + 48622 * a ^ 2 + 5275 * a ^ 3
      - 481 * b ^ 4 - 142 * b ^ 5 - 8 * b ^ 6) :
    0 < 146624 + 144192 * t + 48622 * t ^ 2 + 5275 * t ^ 3
      - 481 * t ^ 4 - 142 * t ^ 5 - 8 * t ^ 6 := by
  have ht : 0 ≤ t := ha.trans hat
  have h2 : a ^ 2 ≤ t ^ 2 := pow_le_pow_left₀ ha hat 2
  have h3 : a ^ 3 ≤ t ^ 3 := pow_le_pow_left₀ ha hat 3
  have h4 : t ^ 4 ≤ b ^ 4 := pow_le_pow_left₀ ht htb 4
  have h5 : t ^ 5 ≤ b ^ 5 := pow_le_pow_left₀ ht htb 5
  have h6 : t ^ 6 ≤ b ^ 6 := pow_le_pow_left₀ ht htb 6
  linarith

/-- Regime W polynomial (three nodes) on `[7, 287/20]` (largest real root about 14.4467). -/
theorem polyW3_pos (s : ℝ) (hs : 7 ≤ s) (hs' : s ≤ 287 / 20) :
    0 < -8 * s ^ 6 + 194 * s ^ 5 - 1391 * s ^ 4 + 4043 * s ^ 3 - 4627 * s ^ 2
      + 867 * s + 954 := by
  have key : -8 * s ^ 6 + 194 * s ^ 5 - 1391 * s ^ 4 + 4043 * s ^ 3 - 4627 * s ^ 2
      + 867 * s + 954
      = 146624 + 144192 * (s - 7) + 48622 * (s - 7) ^ 2 + 5275 * (s - 7) ^ 3
        - 481 * (s - 7) ^ 4 - 142 * (s - 7) ^ 5 - 8 * (s - 7) ^ 6 := by ring
  rw [key]
  set t := s - 7 with ht_def
  have ht0 : 0 ≤ t := by linarith
  have ht1 : t ≤ 147 / 20 := by linarith
  rcases le_total t (1755 / 512) with h1 | h1
  · exact polyW3_piece t 0 (1755 / 512) le_rfl ht0 h1 (by norm_num)
  rcases le_total t (709 / 128) with h2 | h2
  · exact polyW3_piece t (1755 / 512) (709 / 128) (by norm_num) h1 h2 (by norm_num)
  rcases le_total t (3375 / 512) with h3 | h3
  · exact polyW3_piece t (709 / 128) (3375 / 512) (by norm_num) h2 h3 (by norm_num)
  rcases le_total t (7243 / 1024) with h4 | h4
  · exact polyW3_piece t (3375 / 512) (7243 / 1024) (by norm_num) h3 h4 (by norm_num)
  rcases le_total t (1865 / 256) with h5 | h5
  · exact polyW3_piece t (7243 / 1024) (1865 / 256) (by norm_num) h4 h5 (by norm_num)
  · exact polyW3_piece t (1865 / 256) (147 / 20) (by norm_num) h5 ht1 (by norm_num)

theorem identS3 (s : ℝ) (hs : 7 ≤ s) :
    Istar s * (wa s + wa (s - 1) / 2 + wa (s - 2) / 4)
      = 5 - (9 * s ^ 5 - 177 * s ^ 4 + 769 * s ^ 3 - 1091 * s ^ 2 + 198 * s + 324)
            / (2 * ((s - 3) ^ 2 * (s - 2) * (s - 1) * (3 * s + 1))) := by
  have h0 : s ≠ 0 := by intro h; linarith
  have h1 : s - 1 ≠ 0 := by intro h; linarith
  have h2 : s - 2 ≠ 0 := by intro h; linarith
  have h3 : s - 3 ≠ 0 := by intro h; linarith
  have h4 : 3 * s + 1 ≠ 0 := by intro h; linarith
  have h5 : s - 1 - 1 ≠ 0 := by intro h; linarith
  have h6 : s - 2 - 1 ≠ 0 := by intro h; linarith
  unfold Istar wa
  field_simp
  ring

theorem identW3 (s : ℝ) (hs : 7 ≤ s) :
    Istar s * (1 / s ^ 2 + wa s / 2 + wa (s - 1) / 4 + wa (s - 2) / 8)
      = 53 / 4 - (-8 * s ^ 6 + 194 * s ^ 5 - 1391 * s ^ 4 + 4043 * s ^ 3 - 4627 * s ^ 2
            + 867 * s + 954)
            / (4 * ((s - 3) ^ 2 * (s - 2) * (s - 1) * (3 * s + 1))) := by
  have h0 : s ≠ 0 := by intro h; linarith
  have h1 : s - 1 ≠ 0 := by intro h; linarith
  have h2 : s - 2 ≠ 0 := by intro h; linarith
  have h3 : s - 3 ≠ 0 := by intro h; linarith
  have h4 : 3 * s + 1 ≠ 0 := by intro h; linarith
  have h5 : s - 1 - 1 ≠ 0 := by intro h; linarith
  have h6 : s - 2 - 1 ≠ 0 := by intro h; linarith
  unfold Istar wa
  field_simp
  ring

theorem den3_pos (s : ℝ) (hs : 7 ≤ s) :
    0 < (s - 3) ^ 2 * (s - 2) * (s - 1) * (3 * s + 1) := by
  have e3 : 0 < s - 3 := by linarith
  have e2 : 0 < s - 2 := by linarith
  have e1 : 0 < s - 1 := by linarith
  have e4 : 0 < 3 * s + 1 := by linarith
  exact mul_pos (mul_pos (mul_pos (pow_pos e3 2) e2) e1) e4

/-- Regime S of the three-node model theorem needs only (d3). -/
theorem model_threshold3_S (s I : ℝ) (hs : 287 / 20 ≤ s) (hI : 0 < I)
    (hd : 5 < I * wa s + I * wa (s - 1) / 2 + I * wa (s - 2) / 4) : Istar s ≤ I := by
  have hs7 : 7 ≤ s := by linarith
  have hden := den3_pos s hs7
  have wa1 : 0 < wa s := wa_pos s (by linarith)
  have wa2 : 0 < wa (s - 1) := wa_pos (s - 1) (by linarith)
  have wa3 : 0 < wa (s - 2) := wa_pos (s - 2) (by linarith)
  by_contra hlt
  push_neg at hlt
  have hc : 0 < wa s + wa (s - 1) / 2 + wa (s - 2) / 4 := by linarith
  have hP := polyS3_pos s hs
  have hq : 0 ≤ (9 * s ^ 5 - 177 * s ^ 4 + 769 * s ^ 3 - 1091 * s ^ 2 + 198 * s + 324)
      / (2 * ((s - 3) ^ 2 * (s - 2) * (s - 1) * (3 * s + 1))) :=
    div_nonneg hP.le (by linarith)
  have hS := identS3 s hs7
  have hmul : I * (wa s + wa (s - 1) / 2 + wa (s - 2) / 4)
      < Istar s * (wa s + wa (s - 1) / 2 + wa (s - 2) / 4) :=
    mul_lt_mul_of_pos_right hlt hc
  nlinarith

/-- Model form of the three-node window theorem: (d3) and (f3) at a node with `s >= 7`,
with any width error `eta <= 1/4`, force `I >= Istar s`, i.e. RightHeadThreshold margin >= 1.
Regime `s >= 287/20` uses (d3); `s <= 287/20` uses (f3). -/
theorem model_threshold3 (s I η : ℝ) (hs : 7 ≤ s) (hI : 0 < I) (hη : η ≤ 1 / 4)
    (hd : 5 < I * wa s + I * wa (s - 1) / 2 + I * wa (s - 2) / 4)
    (hf : 27 / 2 - η < I / s ^ 2 + I * wa s / 2 + I * wa (s - 1) / 4 + I * wa (s - 2) / 8) :
    Istar s ≤ I := by
  rcases le_total (287 / 20) s with hbig | hsmall
  · exact model_threshold3_S s I hbig hI hd
  · have hden := den3_pos s hs
    have wa1 : 0 < wa s := wa_pos s (by linarith)
    have wa2 : 0 < wa (s - 1) := wa_pos (s - 1) (by linarith)
    have wa3 : 0 < wa (s - 2) := wa_pos (s - 2) (by linarith)
    have hs2 : 0 < 1 / s ^ 2 := one_div_pos.mpr (pow_pos (by linarith) 2)
    by_contra hlt
    push_neg at hlt
    have hc : 0 < 1 / s ^ 2 + wa s / 2 + wa (s - 1) / 4 + wa (s - 2) / 8 := by linarith
    have hP := polyW3_pos s hs hsmall
    have hq : 0 ≤ (-8 * s ^ 6 + 194 * s ^ 5 - 1391 * s ^ 4 + 4043 * s ^ 3 - 4627 * s ^ 2
        + 867 * s + 954) / (4 * ((s - 3) ^ 2 * (s - 2) * (s - 1) * (3 * s + 1))) :=
      div_nonneg hP.le (by linarith)
    have hW := identW3 s hs
    have hmul : I * (1 / s ^ 2 + wa s / 2 + wa (s - 1) / 4 + wa (s - 2) / 8)
        < Istar s * (1 / s ^ 2 + wa s / 2 + wa (s - 1) / 4 + wa (s - 2) / 8) :=
      mul_lt_mul_of_pos_right hlt hc
    have e1 : I * (1 / s ^ 2 + wa s / 2 + wa (s - 1) / 4 + wa (s - 2) / 8)
        = I / s ^ 2 + I * wa s / 2 + I * wa (s - 1) / 4 + I * wa (s - 2) / 8 := by ring
    nlinarith

/-- Three-node model theorem with the width error bounded by the model `delta5(1)`:
only the a priori width bound `10 <= Delta = I/s^2` is needed. -/
theorem model_threshold3_width (s I η : ℝ) (hs : 7 ≤ s) (hI : 0 < I)
    (hΔ : 10 ≤ I / s ^ 2) (hη : η ≤ delta5Model s (I / s ^ 2))
    (hd : 5 < I * wa s + I * wa (s - 1) / 2 + I * wa (s - 2) / 4)
    (hf : 27 / 2 - η < I / s ^ 2 + I * wa s / 2 + I * wa (s - 1) / 4 + I * wa (s - 2) / 8) :
    Istar s ≤ I := by
  rcases le_total (287 / 20) s with hbig | hsmall
  · exact model_threshold3_S s I hbig hI hd
  · have h1 := delta5Model_le s (I / s ^ 2) hs (by linarith) hΔ
    exact model_threshold3 s I η hs hI (by linarith) hd hf

end WeightedRightHeadWindow
