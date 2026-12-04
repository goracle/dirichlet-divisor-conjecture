module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma R: the two-step window argument for `RightHeadThreshold`

NEW, NOT YET BUILT.  Written without a Lean toolchain; expect small tactic fixes.

Notation along a right chain (q = a2*b2 fixed), node i, previous nodes i-1, i-2:
`e = T - 2 sqrt(p n)`, `Delta = sqrt(4qn + n/D) - 2 sqrt(qn)`, `y = T - c1`,
`x5 = c1 + u5 - T`, and `Lam_i = Delta_{i-1} - Delta_i + e_i`.

Node facts (checked on real nodes, see ROADMAP "Lemma R: two-step window"):
* (S) survival (`v6 < h`):  `Lam_i > 2 y_i + x5_{i-1}`
* (U) `u4 >= 1`:            `y_i >= 1`
* (X) definition:           `x5_i = ceil y_i - y_i >= 2 - y_i`
* (W) width (`v5 >= 11`):   `Delta_i >= 10 - eta + x5_i`

Contents
* `window_linear` : (S) at i-1 and i, (U) at i, (X) at i-1 and i, (W) at i, `x5_{i-2} >= 0`
                    imply the two linear conditions
                    (d) `Lam_i + Lam_{i-1}/2 > 4` and (f) `Delta_i + Lam_i/2 + Lam_{i-1}/4 > 13 - eta`.
* `polyS_pos`     : `3s^4 - 50s^3 + 99s^2 - 24s - 32 > 0` for `s >= 29/2`.
* `polyW_neg`     : `16s^5 - 321s^4 + 1402s^3 - 1937s^2 + 444s + 412 < 0` for `7 <= s <= 29/2`.
* `model_lam`     : in the q -> infinity chain model (`Delta = I/s^2`, `e = I/(s^2 (s-1))`,
                    consecutive s differ by 1) `Lam = I * wa s`, `wa s = (3s-2)/(s^2 (s-1)^2)`.
* `model_threshold` : in that model, (d) and (f) with `eta = 1/8` force `I >= Istar s`,
                    i.e. margin >= 1 (`e >= 2(s+1)^2/((s-1)(3s+1))`), for every `s >= 7`.
                    Regime `s >= 29/2` uses (d) (`polyS_pos`); regime `s <= 29/2` uses (f) (`polyW_neg`).

Still open for the real statement: replacing the model formulas by the exact finite-q chain
quantities (numerically the margin is 1.005..1.010 for q = 1..1e5, so the error terms must be
controlled to about 0.5%), and proving (S) and (W) from the lattice definitions.
-/

namespace WeightedRightHeadWindow

/-- The purely linear part of the window argument. -/
theorem window_linear (L1 L2 y1 y2 x0 x1 x2 Δ η : ℝ)
    (hx0 : 0 ≤ x0) (hS1 : 2 * y1 + x0 < L1) (hX1 : 2 - y1 ≤ x1)
    (hS2 : 2 * y2 + x1 < L2) (hU2 : 1 ≤ y2) (hX2 : 2 - y2 ≤ x2)
    (hW : 10 - η + x2 ≤ Δ) :
    4 < L2 + L1 / 2 ∧ 13 - η < Δ + L2 / 2 + L1 / 4 := by
  constructor <;> linarith

/-- Regime S polynomial, after the shift `s = 29/2 + t` all coefficients are positive. -/
theorem polyS_pos (s : ℝ) (hs : 29 / 2 ≤ s) :
    0 < 3 * s ^ 4 - 50 * s ^ 3 + 99 * s ^ 2 - 24 * s - 32 := by
  have ht : 0 ≤ s - 29 / 2 := by linarith
  have key : 3 * s ^ 4 - 50 * s ^ 3 + 99 * s ^ 2 - 24 * s - 32
      = 3 * (s - 29 / 2) ^ 4 + 124 * (s - 29 / 2) ^ 3 + 3417 / 2 * (s - 29 / 2) ^ 2
        + 7893 * (s - 29 / 2) + 9899 / 16 := by ring
  rw [key]
  have h2 := pow_nonneg ht 2
  have h3 := pow_nonneg ht 3
  have h4 := pow_nonneg ht 4
  linarith

/-- One interval piece for regime W, in the shifted variable `t = s - 7`:
termwise bound with positive coefficients at `a` and negative ones at `b`. -/
theorem polyW_piece (t a b : ℝ) (ha : 0 ≤ a) (hat : a ≤ t) (htb : t ≤ b)
    (hpos : 0 < 112316 + 68912 * a + 11989 * a ^ 2 - 254 * b ^ 3 - 239 * b ^ 4 - 16 * b ^ 5) :
    0 < 112316 + 68912 * t + 11989 * t ^ 2 - 254 * t ^ 3 - 239 * t ^ 4 - 16 * t ^ 5 := by
  have ht : 0 ≤ t := ha.trans hat
  have h2 : a ^ 2 ≤ t ^ 2 := pow_le_pow_left₀ ha hat 2
  have h3 : t ^ 3 ≤ b ^ 3 := pow_le_pow_left₀ ht htb 3
  have h4 : t ^ 4 ≤ b ^ 4 := pow_le_pow_left₀ ht htb 4
  have h5 : t ^ 5 ≤ b ^ 5 := pow_le_pow_left₀ ht htb 5
  linarith

/-- Regime W polynomial on `[7, 29/2]` (largest real root is about 14.6289).
Six interval pieces in `t = s - 7`: breakpoints 0, 15/4, 45/8, 105/16, 225/32, 465/64, 15/2. -/
theorem polyW_neg (s : ℝ) (hs : 7 ≤ s) (hs' : s ≤ 29 / 2) :
    16 * s ^ 5 - 321 * s ^ 4 + 1402 * s ^ 3 - 1937 * s ^ 2 + 444 * s + 412 < 0 := by
  have key : 16 * s ^ 5 - 321 * s ^ 4 + 1402 * s ^ 3 - 1937 * s ^ 2 + 444 * s + 412
      = -(112316 + 68912 * (s - 7) + 11989 * (s - 7) ^ 2 - 254 * (s - 7) ^ 3
          - 239 * (s - 7) ^ 4 - 16 * (s - 7) ^ 5) := by ring
  rw [key, neg_lt_zero]
  set t := s - 7 with ht_def
  have ht0 : 0 ≤ t := by linarith
  have ht1 : t ≤ 15 / 2 := by linarith
  rcases le_total t (15 / 4) with h1 | h1
  · exact polyW_piece t 0 (15 / 4) le_rfl ht0 h1 (by norm_num)
  rcases le_total t (45 / 8) with h2 | h2
  · exact polyW_piece t (15 / 4) (45 / 8) (by norm_num) h1 h2 (by norm_num)
  rcases le_total t (105 / 16) with h3 | h3
  · exact polyW_piece t (45 / 8) (105 / 16) (by norm_num) h2 h3 (by norm_num)
  rcases le_total t (225 / 32) with h4 | h4
  · exact polyW_piece t (105 / 16) (225 / 32) (by norm_num) h3 h4 (by norm_num)
  rcases le_total t (465 / 64) with h5 | h5
  · exact polyW_piece t (225 / 32) (465 / 64) (by norm_num) h4 h5 (by norm_num)
  · exact polyW_piece t (465 / 64) (15 / 2) (by norm_num) h5 ht1 (by norm_num)

/-- Model coefficient: `Lam = I * wa s` in the q -> infinity chain model. -/
noncomputable def wa (s : ℝ) : ℝ := (3 * s - 2) / (s ^ 2 * (s - 1) ^ 2)

/-- Model value of `I` at which the margin equals 1: `e = Istar/(s^2 (s-1)) = e*(s)`. -/
noncomputable def Istar (s : ℝ) : ℝ := 2 * (s + 1) ^ 2 * s ^ 2 / (3 * s + 1)

/-- In the model, `Delta_{i-1} - Delta_i + e_i = I * wa s`. -/
theorem model_lam (s I : ℝ) (hs : 2 < s) :
    I / (s - 1) ^ 2 - I / s ^ 2 + I / (s ^ 2 * (s - 1)) = I * wa s := by
  have h0 : s ≠ 0 := by intro h; linarith
  have h1 : s - 1 ≠ 0 := by intro h; linarith
  unfold wa
  field_simp
  ring

theorem wa_pos (s : ℝ) (hs : 2 < s) : 0 < wa s := by
  unfold wa
  apply div_pos
  · linarith
  · have h0 : 0 < s := by linarith
    have h1 : 0 < s - 1 := by linarith
    exact mul_pos (pow_pos h0 2) (pow_pos h1 2)

theorem identS (s : ℝ) (hs : 3 < s) :
    Istar s * (wa s + wa (s - 1) / 2)
      = 4 - (3 * s ^ 4 - 50 * s ^ 3 + 99 * s ^ 2 - 24 * s - 32)
            / ((s - 2) ^ 2 * (s - 1) * (3 * s + 1)) := by
  have h0 : s ≠ 0 := by intro h; linarith
  have h1 : s - 1 ≠ 0 := by intro h; linarith
  have h2 : s - 2 ≠ 0 := by intro h; linarith
  have h3 : 3 * s + 1 ≠ 0 := by intro h; linarith
  have h4 : s - 1 - 1 ≠ 0 := by intro h; linarith
  unfold Istar wa
  field_simp
  ring

theorem identW (s : ℝ) (hs : 3 < s) :
    Istar s * (1 / s ^ 2 + wa s / 2 + wa (s - 1) / 4)
      = 103 / 8 + (16 * s ^ 5 - 321 * s ^ 4 + 1402 * s ^ 3 - 1937 * s ^ 2 + 444 * s + 412)
            / (8 * ((s - 2) ^ 2 * (s - 1) * (3 * s + 1))) := by
  have h0 : s ≠ 0 := by intro h; linarith
  have h1 : s - 1 ≠ 0 := by intro h; linarith
  have h2 : s - 2 ≠ 0 := by intro h; linarith
  have h3 : 3 * s + 1 ≠ 0 := by intro h; linarith
  have h4 : s - 1 - 1 ≠ 0 := by intro h; linarith
  unfold Istar wa
  field_simp
  ring

/-- Model form of the window theorem (`eta = 1/8`): conditions (d) and (f) at a node with
`s >= 7` (i.e. `D/q >= 49`) force `I >= Istar s`, i.e. RightHeadThreshold margin >= 1. -/
theorem model_threshold (s I : ℝ) (hs : 7 ≤ s) (hI : 0 < I)
    (hd : 4 < I * wa s + I * wa (s - 1) / 2)
    (hf : 13 - 1 / 8 < I / s ^ 2 + I * wa s / 2 + I * wa (s - 1) / 4) :
    Istar s ≤ I := by
  have hs3 : 3 < s := by linarith
  have hden : 0 < (s - 2) ^ 2 * (s - 1) * (3 * s + 1) := by
    have e2 : 0 < s - 2 := by linarith
    have e1 : 0 < s - 1 := by linarith
    have e3 : 0 < 3 * s + 1 := by linarith
    exact mul_pos (mul_pos (pow_pos e2 2) e1) e3
  have wa1 : 0 < wa s := wa_pos s (by linarith)
  have wa2 : 0 < wa (s - 1) := wa_pos (s - 1) (by linarith)
  have hs2 : 0 < 1 / s ^ 2 := one_div_pos.mpr (pow_pos (by linarith) 2)
  by_contra hlt
  push_neg at hlt
  rcases le_total (29 / 2) s with hbig | hsmall
  · -- regime S: Istar * cS <= 4 < I * cS, contradiction with I < Istar
    have hc : 0 < wa s + wa (s - 1) / 2 := by linarith
    have hP := polyS_pos s hbig
    have hq : 0 ≤ (3 * s ^ 4 - 50 * s ^ 3 + 99 * s ^ 2 - 24 * s - 32)
        / ((s - 2) ^ 2 * (s - 1) * (3 * s + 1)) := div_nonneg hP.le hden.le
    have hS := identS s hs3
    have hmul : I * (wa s + wa (s - 1) / 2) < Istar s * (wa s + wa (s - 1) / 2) :=
      mul_lt_mul_of_pos_right hlt hc
    nlinarith
  · -- regime W: Istar * cW < 103/8 < I * cW, contradiction with I < Istar
    have hc : 0 < 1 / s ^ 2 + wa s / 2 + wa (s - 1) / 4 := by linarith
    have hP := polyW_neg s hs hsmall
    have hq : (16 * s ^ 5 - 321 * s ^ 4 + 1402 * s ^ 3 - 1937 * s ^ 2 + 444 * s + 412)
        / (8 * ((s - 2) ^ 2 * (s - 1) * (3 * s + 1))) < 0 :=
      div_neg_of_neg_of_pos hP (by linarith)
    have hW := identW s hs3
    have hmul : I * (1 / s ^ 2 + wa s / 2 + wa (s - 1) / 4)
        < Istar s * (1 / s ^ 2 + wa s / 2 + wa (s - 1) / 4) :=
      mul_lt_mul_of_pos_right hlt hc
    have e1 : I * (1 / s ^ 2 + wa s / 2 + wa (s - 1) / 4)
        = I / s ^ 2 + I * wa s / 2 + I * wa (s - 1) / 4 := by ring
    nlinarith

end WeightedRightHeadWindow
