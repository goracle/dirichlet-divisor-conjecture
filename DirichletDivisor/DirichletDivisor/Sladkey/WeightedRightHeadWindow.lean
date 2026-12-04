module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma R: the two-step window argument for `RightHeadThreshold`

Build-confirmed in the owner-reported green aggregate build at repo head d6408fc (2026-12-04).
This file formalizes the two-step linear reduction and the q→∞ model threshold; the exact finite-q,
tree-level standalone Lemma R remains open. It is not on the `WeightedHstep` correctness dependency path.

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
* `polyS_pos`     : `3s^4 - 50s^3 + 99s^2 - 24s - 32 > 0` for `s >= 577/40`.
* `polyW_neg`     : `8s^5 - 159s^4 + 694s^3 - 959s^2 + 220s + 204 < 0` for `7 <= s <= 577/40`
                    (regime W polynomial for `eta = 1/4`).
* `model_lam`     : in the q -> infinity chain model (`Delta = I/s^2`, `e = I/(s^2 (s-1))`,
                    consecutive s differ by 1) `Lam = I * wa s`, `wa s = (3s-2)/(s^2 (s-1)^2)`.
* `model_threshold` : in that model, (d) and (f) with any `eta <= 1/4` force `I >= Istar s`,
                    i.e. margin >= 1 (`e >= 2(s+1)^2/((s-1)(3s+1))`), for every `s >= 7`.
                    Regime `s >= 577/40` uses (d) (`polyS_pos`); `s <= 577/40` uses (f) (`polyW_neg`).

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

/-- Regime S polynomial; after the shift `s = 577/40 + t` all coefficients are positive
(largest real root is about 14.4202). -/
theorem polyS_pos (s : ℝ) (hs : 577 / 40 ≤ s) :
    0 < 3 * s ^ 4 - 50 * s ^ 3 + 99 * s ^ 2 - 24 * s - 32 := by
  have ht : 0 ≤ s - 577 / 40 := by linarith
  have key : 3 * s ^ 4 - 50 * s ^ 3 + 99 * s ^ 2 - 24 * s - 32
      = 3 * (s - 577 / 40) ^ 4 + 1231 / 10 * (s - 577 / 40) ^ 3
        + 1344561 / 800 * (s - 577 / 40) ^ 2 + 122220999 / 16000 * (s - 577 / 40)
        + 92852723 / 2560000 := by ring
  rw [key]
  have h2 := pow_nonneg ht 2
  have h3 := pow_nonneg ht 3
  have h4 := pow_nonneg ht 4
  linarith

/-- One interval piece for regime W (`eta = 1/4`), in the shifted variable `t = s - 7`:
termwise bound with positive coefficients at `a` and negative ones at `b`. -/
theorem polyW_piece (t a b : ℝ) (ha : 0 ≤ a) (hat : a ≤ t) (htb : t ≤ b)
    (hpos : 0 < 54508 + 33296 * a + 5691 * a ^ 2 - 162 * b ^ 3 - 121 * b ^ 4 - 8 * b ^ 5) :
    0 < 54508 + 33296 * t + 5691 * t ^ 2 - 162 * t ^ 3 - 121 * t ^ 4 - 8 * t ^ 5 := by
  have ht : 0 ≤ t := ha.trans hat
  have h2 : a ^ 2 ≤ t ^ 2 := pow_le_pow_left₀ ha hat 2
  have h3 : t ^ 3 ≤ b ^ 3 := pow_le_pow_left₀ ht htb 3
  have h4 : t ^ 4 ≤ b ^ 4 := pow_le_pow_left₀ ht htb 4
  have h5 : t ^ 5 ≤ b ^ 5 := pow_le_pow_left₀ ht htb 5
  linarith

/-- Regime W polynomial (`eta = 1/4`) on `[7, 577/40]` (largest real root about 14.4288).
Eleven interval pieces in `t = s - 7`. -/
theorem polyW_neg (s : ℝ) (hs : 7 ≤ s) (hs' : s ≤ 577 / 40) :
    8 * s ^ 5 - 159 * s ^ 4 + 694 * s ^ 3 - 959 * s ^ 2 + 220 * s + 204 < 0 := by
  have key : 8 * s ^ 5 - 159 * s ^ 4 + 694 * s ^ 3 - 959 * s ^ 2 + 220 * s + 204
      = -(54508 + 33296 * (s - 7) + 5691 * (s - 7) ^ 2 - 162 * (s - 7) ^ 3
          - 121 * (s - 7) ^ 4 - 8 * (s - 7) ^ 5) := by ring
  rw [key, neg_lt_zero]
  set t := s - 7 with ht_def
  have ht0 : 0 ≤ t := by linarith
  have ht1 : t ≤ 297 / 40 := by linarith
  rcases le_total t (297 / 80) with h1 | h1
  · exact polyW_piece t 0 (297 / 80) le_rfl ht0 h1 (by norm_num)
  rcases le_total t (891 / 160) with h2 | h2
  · exact polyW_piece t (297 / 80) (891 / 160) (by norm_num) h1 h2 (by norm_num)
  rcases le_total t (2079 / 320) with h3 | h3
  · exact polyW_piece t (891 / 160) (2079 / 320) (by norm_num) h2 h3 (by norm_num)
  rcases le_total t (891 / 128) with h4 | h4
  · exact polyW_piece t (2079 / 320) (891 / 128) (by norm_num) h3 h4 (by norm_num)
  rcases le_total t (9207 / 1280) with h5 | h5
  · exact polyW_piece t (891 / 128) (9207 / 1280) (by norm_num) h4 h5 (by norm_num)
  rcases le_total t (18711 / 2560) with h6 | h6
  · exact polyW_piece t (9207 / 1280) (18711 / 2560) (by norm_num) h5 h6 (by norm_num)
  rcases le_total t (37719 / 5120) with h7 | h7
  · exact polyW_piece t (18711 / 2560) (37719 / 5120) (by norm_num) h6 h7 (by norm_num)
  rcases le_total t (15147 / 2048) with h8 | h8
  · exact polyW_piece t (37719 / 5120) (15147 / 2048) (by norm_num) h7 h8 (by norm_num)
  rcases le_total t (151767 / 20480) with h9 | h9
  · exact polyW_piece t (15147 / 2048) (151767 / 20480) (by norm_num) h8 h9 (by norm_num)
  rcases le_total t (303831 / 40960) with h10 | h10
  · exact polyW_piece t (151767 / 20480) (303831 / 40960) (by norm_num) h9 h10 (by norm_num)
  · exact polyW_piece t (303831 / 40960) (297 / 40) (by norm_num) h10 ht1 (by norm_num)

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
      = 51 / 4 + (8 * s ^ 5 - 159 * s ^ 4 + 694 * s ^ 3 - 959 * s ^ 2 + 220 * s + 204)
            / (4 * ((s - 2) ^ 2 * (s - 1) * (3 * s + 1))) := by
  have h0 : s ≠ 0 := by intro h; linarith
  have h1 : s - 1 ≠ 0 := by intro h; linarith
  have h2 : s - 2 ≠ 0 := by intro h; linarith
  have h3 : 3 * s + 1 ≠ 0 := by intro h; linarith
  have h4 : s - 1 - 1 ≠ 0 := by intro h; linarith
  unfold Istar wa
  field_simp
  ring

/-- Model form of the window theorem: conditions (d) and (f) at a node with `s >= 7`
(i.e. `D/q >= 49`), with any width error `eta <= 1/4`, force `I >= Istar s`, i.e.
RightHeadThreshold margin >= 1.  The real width error is `eta = delta5 <= delta5(1)`, about 0.215
at the extremal node (a priori <= 0.225 for s <= 14.425).  Switch at `s = 577/40`. -/
theorem model_threshold (s I η : ℝ) (hs : 7 ≤ s) (hI : 0 < I) (hη : η ≤ 1 / 4)
    (hd : 4 < I * wa s + I * wa (s - 1) / 2)
    (hf : 13 - η < I / s ^ 2 + I * wa s / 2 + I * wa (s - 1) / 4) :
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
  rcases le_total (577 / 40) s with hbig | hsmall
  · -- regime S: Istar * cS <= 4 < I * cS, contradiction with I < Istar
    have hc : 0 < wa s + wa (s - 1) / 2 := by linarith
    have hP := polyS_pos s hbig
    have hq : 0 ≤ (3 * s ^ 4 - 50 * s ^ 3 + 99 * s ^ 2 - 24 * s - 32)
        / ((s - 2) ^ 2 * (s - 1) * (3 * s + 1)) := div_nonneg hP.le hden.le
    have hS := identS s hs3
    have hmul : I * (wa s + wa (s - 1) / 2) < Istar s * (wa s + wa (s - 1) / 2) :=
      mul_lt_mul_of_pos_right hlt hc
    nlinarith
  · -- regime W: Istar * cW < 51/4 <= 13 - eta < I * cW, contradiction with I < Istar
    have hc : 0 < 1 / s ^ 2 + wa s / 2 + wa (s - 1) / 4 := by linarith
    have hP := polyW_neg s hs hsmall
    have hq : (8 * s ^ 5 - 159 * s ^ 4 + 694 * s ^ 3 - 959 * s ^ 2 + 220 * s + 204)
        / (4 * ((s - 2) ^ 2 * (s - 1) * (3 * s + 1))) < 0 :=
      div_neg_of_neg_of_pos hP (by linarith)
    have hW := identW s hs3
    have hmul : I * (1 / s ^ 2 + wa s / 2 + wa (s - 1) / 4)
        < Istar s * (1 / s ^ 2 + wa s / 2 + wa (s - 1) / 4) :=
      mul_lt_mul_of_pos_right hlt hc
    have e1 : I * (1 / s ^ 2 + wa s / 2 + wa (s - 1) / 4)
        = I / s ^ 2 + I * wa s / 2 + I * wa (s - 1) / 4 := by ring
    nlinarith

end WeightedRightHeadWindow
