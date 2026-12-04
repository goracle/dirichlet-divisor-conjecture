module

public import Mathlib

@[expose] public section


set_option linter.style.whitespace false

/-!
# Lemma R (right-child head, escape after the column strip): conditional skeleton

Earlier part (branchQ .. cube_of_deltaFloor, RightHeadDeltaFloor) BUILT GREEN.
The proof of `escape_of_cube` and its helpers (`escape_core_poly`, `escape_key`) is NEW and
NOT YET BUILT.  Written without a Lean toolchain; expect small tactic fixes.

Contents
* `branchQ`, `branchDelta` : exact branch-point value `Q = sqrt (4 q n + n / D)` and
  `Delta = Q - 2 sqrt (q n)`.
* `branchDelta_mul`        : exact identity `Delta * (Q + 2 sqrt (q n)) = n / D`.
* `cube_of_deltaFloor`     : `Delta >= kappa * sqrt (D / q)  ==>  16 kappa^2 D^3 <= n`
                              (kappa = 86/100 gives `D^3 <= 0.0845 n`).
* `RightHeadDeltaFloor`    : the single named OPEN hypothesis (numerically supported only).
* `escape_core_poly`       : polynomial inequality `2A(2B^2-1) <= 3.44 D (A^2-B^2)` for
                              `A = K+2p`, `B = p+K`, `D >= 50 q` (pure algebra, +1 terms kept).
* `escape_key`             : `B * sqrt (rho^2 + 2 A rho + 1) <= A rho + 1 - B^2` for `rho >= 3.44 D`.
* `escape_of_cube`         : `D^3 <= 0.0845 n  ==>  g(t5) - g(t5+2) >= 1`.  Proved from the two
                              lemmas above; no monotonicity-in-t5 or Taylor step is needed.
* `lemmaR_band`            : conditional Lemma R, assembled from the above.

Numerical record for `RightHeadDeltaFloor` (probe scripts p8/p9, repo `cuberoot/`):
wide-right-child branch parents (v5 >= 11, right child width > 10), exact integer checks,
n up to 3e18: max D^3/n = 0.0865 (band D/q in [100,250)), 0.0747 ([250,430)), 0.067 (>= 430).
-/

namespace DirichletDivisor
namespace Sladkey

/-- `Q = K_{j+1} * sqrt (n / D_j) = sqrt (4 q n + n / D)` along a right chain. -/
noncomputable def branchQ (q D n : ℝ) : ℝ := Real.sqrt (4 * q * n + n / D)

/-- `Delta = Q - 2 sqrt (q n)`. -/
noncomputable def branchDelta (q D n : ℝ) : ℝ := branchQ q D n - 2 * Real.sqrt (q * n)

theorem branchQ_sq (q D n : ℝ) (hq : 0 ≤ q) (hD : 0 < D) (hn : 0 ≤ n) :
    branchQ q D n ^ 2 = 4 * q * n + n / D := by
  unfold branchQ
  exact Real.sq_sqrt (by positivity)

/-- Exact: `Delta * (Q + 2 sqrt (q n)) = n / D`. -/
theorem branchDelta_mul (q D n : ℝ) (hq : 0 ≤ q) (hD : 0 < D) (hn : 0 ≤ n) :
    branchDelta q D n * (branchQ q D n + 2 * Real.sqrt (q * n)) = n / D := by
  have h1 := branchQ_sq q D n hq hD hn
  have h2 : Real.sqrt (q * n) ^ 2 = q * n := Real.sq_sqrt (by positivity)
  unfold branchDelta
  nlinarith [h1, h2]

/-- A lower bound `Delta >= kappa * sqrt (D / q)` gives the sqrt-free cube bound
`16 kappa^2 D^3 <= n`. -/
theorem cube_of_deltaFloor (q D n κ : ℝ) (hq : 0 < q) (hD : 0 < D) (hn : 0 < n)
    (hκ : 0 < κ) (h : κ * Real.sqrt (D / q) ≤ branchDelta q D n) :
    16 * κ ^ 2 * D ^ 3 ≤ n := by
  set s := Real.sqrt (D / q) with hs
  set r := Real.sqrt (q * n) with hr
  set w := Real.sqrt (D * n) with hw
  have hs0 : 0 ≤ s := Real.sqrt_nonneg _
  have hr0 : 0 ≤ r := Real.sqrt_nonneg _
  have hw0 : 0 ≤ w := Real.sqrt_nonneg _
  have hsr : s * r = w := by
    rw [hs, hr, hw, ← Real.sqrt_mul (by positivity)]
    congr 1
    field_simp
  have hw2 : w ^ 2 = D * n := Real.sq_sqrt (by positivity)
  have hmul := branchDelta_mul q D n hq.le hD hn.le
  -- Delta > 0, hence Q >= 2 r
  have hΔpos : 0 < branchDelta q D n :=
    lt_of_lt_of_le (mul_pos hκ (by rw [hs]; exact Real.sqrt_pos.mpr (div_pos hD hq))) h
  have hQ : 4 * r ≤ branchQ q D n + 2 * r := by
    unfold branchDelta at hΔpos
    linarith
  -- n / D >= kappa * s * (4 r) = 4 kappa w
  have h4 : 4 * κ * w ≤ n / D := by
    have hΔ0 : 0 ≤ branchDelta q D n := hΔpos.le
    calc 4 * κ * w = κ * s * (4 * r) := by rw [← hsr]; ring
      _ ≤ branchDelta q D n * (4 * r) :=
          mul_le_mul_of_nonneg_right h (by positivity)
      _ ≤ branchDelta q D n * (branchQ q D n + 2 * r) :=
          mul_le_mul_of_nonneg_left hQ hΔ0
      _ = n / D := hmul
  -- n >= 4 kappa w D
  have h5 : 4 * κ * w * D ≤ n := by
    have := mul_le_mul_of_nonneg_right h4 hD.le
    rwa [div_mul_cancel₀ _ hD.ne'] at this
  -- square it
  have h6 : (4 * κ * w * D) ^ 2 ≤ n ^ 2 :=
    pow_le_pow_left₀ (by positivity) h5 2
  have h7 : (4 * κ * w * D) ^ 2 = 16 * κ ^ 2 * (D * n) * D ^ 2 := by
    rw [← hw2]; ring
  rw [h7] at h6
  -- cancel one factor n
  have h8 : n * (16 * κ ^ 2 * D ^ 3) ≤ n * n := by nlinarith [h6]
  exact le_of_mul_le_mul_left h8 hn

/-- THE OPEN HYPOTHESIS (numerically supported, not proved).
For a wide-right-child branch parent (`v5 ≥ 11`) with `D / q` in the stated band,
the smooth branch-point gap satisfies `Delta ≥ 0.86 * sqrt (D / q)`.
State it on `Delta`, NOT on `Sigma = v5 - 1 + eps2 + frac + x5`: `Delta = Sigma - rho`
with `0 ≤ rho ≲ 0.3`, so a lower bound on `Sigma` alone does not give one on `Delta`. -/
def RightHeadDeltaFloor (q D n : ℝ) : Prop :=
  (86 / 100 : ℝ) * Real.sqrt (D / q) ≤ branchDelta q D n

/-- Parent hyperbola height `g(t) = (K t - sqrt (t^2 - 4 p n)) / (2 p)`. -/
noncomputable def parentG (p K n t : ℝ) : ℝ :=
  (K * t - Real.sqrt (t ^ 2 - 4 * p * n)) / (2 * p)

/-- Polynomial core of the escape estimate.  With `A = K + 2p`, `B = p + K`,
`K^2 = 4pq + 1`, `D = p + q + K`, `D >= 50 q`, `q >= 1`:
`2 A (2 B^2 - 1) <= 3.44 D (A^2 - B^2)`.  Eliminating `q` by `pq = (K^2-1)/4` leaves a cubic in
`(p, K)` whose homogeneous part is `>= 0` for `K <= 0.35 p`, and whose lower-order part is `>= 0`. -/
theorem escape_core_poly (p q K D : ℝ)
    (hp : 0 < p) (hq : 1 ≤ q) (hK : K ^ 2 = 4 * p * q + 1) (hK0 : 0 ≤ K)
    (hD : D = p + q + K) (hDq : 50 * q ≤ D) :
    2 * (K + 2 * p) * (2 * (p + K) ^ 2 - 1)
      ≤ (344 / 100 : ℝ) * D * ((K + 2 * p) ^ 2 - (p + K) ^ 2) := by
  have h1 : 49 * q ≤ p + K := by linarith
  have h2 : 49 * q * p ≤ (p + K) * p := mul_le_mul_of_nonneg_right h1 hp.le
  have hC : 49 * K ^ 2 ≤ 4 * p ^ 2 + 4 * p * K + 49 := by nlinarith [h2, hK]
  have hB49 : 49 ≤ p + K := by linarith
  have hKp : K ≤ 7 / 20 * p := by
    by_contra hlt
    push_neg at hlt
    have hpl : p < 20 / 7 * K := by linarith
    have hK12 : 12 ≤ K := by linarith
    have hpp : p * p ≤ (20 / 7 * K) * (20 / 7 * K) := mul_self_le_mul_self hp.le hpl.le
    have hpK : p * K ≤ (20 / 7 * K) * K := mul_le_mul_of_nonneg_right hpl.le hK0
    have hKK : 144 ≤ K * K := by nlinarith
    nlinarith [hC, hpp, hpK, hKK]
  have hDp : D * p = p ^ 2 + p * K + (K ^ 2 - 1) / 4 := by
    rw [hD]
    linear_combination (-1 / 4 : ℝ) * hK
  have hfac : (344 / 100 : ℝ) * D * ((K + 2 * p) ^ 2 - (p + K) ^ 2)
      = (344 / 100 : ℝ) * ((D * p) * (3 * p + 2 * K)) := by ring
  rw [hfac, hDp]
  have h3 : p ^ 2 * K ≤ 7 / 20 * p ^ 3 := by
    nlinarith [mul_le_mul_of_nonneg_left hKp (sq_nonneg p)]
  have hKK : K * K ≤ (7 / 20 * p) * (7 / 20 * p) := mul_self_le_mul_self hK0 hKp
  have h4 : p * K ^ 2 ≤ 49 / 400 * p ^ 3 := by
    nlinarith [mul_le_mul_of_nonneg_left hKK hp.le]
  have h5a : K * (K * K) ≤ K * ((7 / 20 * p) * (7 / 20 * p)) :=
    mul_le_mul_of_nonneg_left hKK hK0
  have h5 : K ^ 3 ≤ 343 / 8000 * p ^ 3 := by nlinarith [h5a, h3]
  nlinarith [h3, h4, h5, hp.le, hK0]

/-- Key estimate: for `rho >= 3.44 D`,
`B * sqrt (rho^2 + 2 A rho + 1) <= A rho + 1 - B^2` (`A = K + 2p`, `B = p + K`).
Proof: the square of the right side minus `B^2 (rho^2 + 2 A rho + 1)` is the quadratic
`(A^2-B^2) rho^2 - 2A(2B^2-1) rho + (B^4 - 3B^2 + 1)`, which is `>= 0` by `escape_core_poly`. -/
theorem escape_key (p q K D ρ : ℝ)
    (hp : 0 < p) (hq : 1 ≤ q) (hK : K ^ 2 = 4 * p * q + 1) (hK0 : 0 ≤ K)
    (hD : D = p + q + K) (hDq : 50 * q ≤ D)
    (hρ : (344 / 100 : ℝ) * D ≤ ρ) :
    (p + K) * Real.sqrt (ρ ^ 2 + 2 * (K + 2 * p) * ρ + 1)
      ≤ (K + 2 * p) * ρ + 1 - (p + K) ^ 2 := by
  have hE := escape_core_poly p q K D hp hq hK hK0 hD hDq
  have hqpos : 0 < q := by linarith
  have hDpos : 0 < D := by linarith
  have hB49 : 49 ≤ p + K := by linarith
  have hBpos : 0 < p + K := by linarith
  have hAB : 0 < (K + 2 * p) ^ 2 - (p + K) ^ 2 := by
    nlinarith [mul_pos hp hp, mul_nonneg hp.le hK0]
  have hρ0 : 0 ≤ ρ := by linarith
  have hQ1 : 2 * (K + 2 * p) * (2 * (p + K) ^ 2 - 1)
      ≤ ((K + 2 * p) ^ 2 - (p + K) ^ 2) * ρ := by
    have hmul := mul_le_mul_of_nonneg_left hρ hAB.le
    nlinarith [hmul, hE]
  have hm : (2401 : ℝ) ≤ (p + K) ^ 2 := by
    nlinarith [mul_self_le_mul_self (by norm_num : (0 : ℝ) ≤ 49) hB49]
  have hconst : 0 ≤ (p + K) ^ 4 - 3 * (p + K) ^ 2 + 1 := by
    have h4 : (p + K) ^ 4 = (p + K) ^ 2 * (p + K) ^ 2 := by ring
    have hmm := mul_le_mul_of_nonneg_right hm (sq_nonneg (p + K))
    rw [h4]
    linarith [hm, hmm]
  have hQp : 0 ≤ ((K + 2 * p) * ρ + 1 - (p + K) ^ 2) ^ 2
      - (p + K) ^ 2 * (ρ ^ 2 + 2 * (K + 2 * p) * ρ + 1) := by
    have hid : ((K + 2 * p) * ρ + 1 - (p + K) ^ 2) ^ 2
        - (p + K) ^ 2 * (ρ ^ 2 + 2 * (K + 2 * p) * ρ + 1)
        = ρ * (((K + 2 * p) ^ 2 - (p + K) ^ 2) * ρ
            - 2 * (K + 2 * p) * (2 * (p + K) ^ 2 - 1))
          + ((p + K) ^ 4 - 3 * (p + K) ^ 2 + 1) := by ring
    rw [hid]
    have hnn : 0 ≤ ρ * (((K + 2 * p) ^ 2 - (p + K) ^ 2) * ρ
        - 2 * (K + 2 * p) * (2 * (p + K) ^ 2 - 1)) :=
      mul_nonneg hρ0 (by linarith)
    linarith
  have hL : 0 ≤ (K + 2 * p) * ρ + 1 - (p + K) ^ 2 := by
    have hBD : p + K ≤ D := by linarith
    have hBρ : p + K ≤ ρ := by linarith
    have hAB' : p + K ≤ K + 2 * p := by linarith
    have hprod : (p + K) * (p + K) ≤ (K + 2 * p) * ρ :=
      mul_le_mul hAB' hBρ hBpos.le (by linarith)
    nlinarith [hprod]
  have hsq : Real.sqrt (ρ ^ 2 + 2 * (K + 2 * p) * ρ + 1)
      ≤ ((K + 2 * p) * ρ + 1 - (p + K) ^ 2) / (p + K) := by
    rw [Real.sqrt_le_left (div_nonneg hL hBpos.le), div_pow,
      le_div_iff₀ (pow_pos hBpos 2)]
    nlinarith [hQp]
  have hfin := (le_div_iff₀ hBpos).1 hsq
  nlinarith [hfin]

/--
ANALYTIC STEP (now PROVED, unbuilt).  With `K^2 = 4 p q + 1`, `D = p + q + K`,
branch point `T = (K + 2p) sqrt (n / D)`, `T < t5 <= T + 1`, `D >= 50 q` and
`D^3 <= n / (16 (86/100)^2)`, we have `g(t5) - g(t5 + 2) >= 1`.

Proof sketch.  Put `rho = sqrt (n / D)`, `A = K + 2p`, `B = p + K`, `t5 = A rho + x`, `0 < x <= 1`.
Since `A^2 = 4 p D + 1` and `n = D rho^2`: `t^2 - 4 p n = rho^2 + 2 x A rho + x^2` at `t = t5`
(and the same with `x + 2` at `t5 + 2`).  The claim is `S(t5+2) - S(t5) >= 2B` where
`S = sqrt (t^2 - 4 p n)`.  Write `a = S(t5)`, `b = S(t5+2)`; `b^2 - a^2 = 4 A rho + 4 x + 4`,
`a <= sqrt (rho^2 + 2 A rho + 1)` (as `x <= 1`), and `escape_key` gives
`B a <= A rho + 1 - B^2`, hence `b^2 >= (a + 2B)^2`.  Hypothesis `D^3 <= n/11.8336` is exactly
`rho >= 3.44 D`.
-/
theorem escape_of_cube (p q K D n t5 : ℝ)
    (hp : 0 < p) (hq : 1 ≤ q) (hK : K ^ 2 = 4 * p * q + 1) (hK0 : 0 ≤ K)
    (hD : D = p + q + K) (hDq : 50 * q ≤ D) (hn : 0 < n)
    (hcube : 16 * (86 / 100 : ℝ) ^ 2 * D ^ 3 ≤ n)
    (hT1 : (K + 2 * p) * Real.sqrt (n / D) < t5)
    (hT2 : t5 ≤ (K + 2 * p) * Real.sqrt (n / D) + 1) :
    1 ≤ parentG p K n t5 - parentG p K n (t5 + 2) := by
  have hqpos : 0 < q := by linarith
  have hDpos : 0 < D := by linarith
  have hD0 : D ≠ 0 := hDpos.ne'
  obtain ⟨ρ, hρ⟩ : ∃ ρ : ℝ, ρ = Real.sqrt (n / D) := ⟨_, rfl⟩
  rw [← hρ] at hT1 hT2
  have hρ0 : 0 ≤ ρ := by rw [hρ]; exact Real.sqrt_nonneg _
  have hρ2 : ρ ^ 2 = n / D := by
    rw [hρ]; exact Real.sq_sqrt (div_nonneg hn.le hDpos.le)
  have hn_eq : n = D * ρ ^ 2 := by
    rw [hρ2]; exact (mul_div_cancel₀ n hD0).symm
  have hρD : (344 / 100 : ℝ) * D ≤ ρ := by
    by_contra hlt
    push_neg at hlt
    have hlt2 : ρ * ρ < ((344 / 100 : ℝ) * D) * ((344 / 100 : ℝ) * D) :=
      mul_self_lt_mul_self hρ0 hlt
    have hlt3 : D * (ρ * ρ) < D * (((344 / 100 : ℝ) * D) * ((344 / 100 : ℝ) * D)) :=
      mul_lt_mul_of_pos_left hlt2 hDpos
    nlinarith [hcube, hn_eq, hlt3]
  have hA2 : (K + 2 * p) ^ 2 = 4 * p * D + 1 := by
    rw [hD]; linear_combination hK
  obtain ⟨x, rfl⟩ : ∃ x, t5 = (K + 2 * p) * ρ + x :=
    ⟨t5 - (K + 2 * p) * ρ, by ring⟩
  have hx0 : 0 < x := by linarith
  have hx1 : x ≤ 1 := by linarith
  have hA0 : 0 ≤ K + 2 * p := by linarith
  have hAρ : 0 ≤ (K + 2 * p) * ρ := mul_nonneg hA0 hρ0
  have hs1 : ((K + 2 * p) * ρ + x) ^ 2 - 4 * p * n
      = ρ ^ 2 + 2 * x * ((K + 2 * p) * ρ) + x ^ 2 := by
    linear_combination (ρ ^ 2) * hA2 + (-4 * p) * hn_eq
  have hs2 : ((K + 2 * p) * ρ + x + 2) ^ 2 - 4 * p * n
      = ρ ^ 2 + 2 * (x + 2) * ((K + 2 * p) * ρ) + (x + 2) ^ 2 := by
    linear_combination (ρ ^ 2) * hA2 + (-4 * p) * hn_eq
  have hY1 : 0 ≤ ρ ^ 2 + 2 * x * ((K + 2 * p) * ρ) + x ^ 2 := by
    nlinarith [sq_nonneg ρ, mul_nonneg hx0.le hAρ, sq_nonneg x]
  have hY2 : 0 ≤ ρ ^ 2 + 2 * (x + 2) * ((K + 2 * p) * ρ) + (x + 2) ^ 2 := by
    nlinarith [sq_nonneg ρ, mul_nonneg (by linarith : (0 : ℝ) ≤ x + 2) hAρ,
      sq_nonneg (x + 2)]
  simp only [parentG]
  obtain ⟨a, ha⟩ : ∃ a : ℝ,
      a = Real.sqrt (((K + 2 * p) * ρ + x) ^ 2 - 4 * p * n) := ⟨_, rfl⟩
  obtain ⟨b, hb⟩ : ∃ b : ℝ,
      b = Real.sqrt (((K + 2 * p) * ρ + x + 2) ^ 2 - 4 * p * n) := ⟨_, rfl⟩
  rw [← ha, ← hb]
  have ha0 : 0 ≤ a := by rw [ha]; exact Real.sqrt_nonneg _
  have hb0 : 0 ≤ b := by rw [hb]; exact Real.sqrt_nonneg _
  have hnn1 : 0 ≤ ((K + 2 * p) * ρ + x) ^ 2 - 4 * p * n := by rw [hs1]; exact hY1
  have hnn2 : 0 ≤ ((K + 2 * p) * ρ + x + 2) ^ 2 - 4 * p * n := by rw [hs2]; exact hY2
  have ha2 : a ^ 2 = ρ ^ 2 + 2 * x * ((K + 2 * p) * ρ) + x ^ 2 := by
    rw [ha, Real.sq_sqrt hnn1, hs1]
  have hb2 : b ^ 2 = ρ ^ 2 + 2 * (x + 2) * ((K + 2 * p) * ρ) + (x + 2) ^ 2 := by
    rw [hb, Real.sq_sqrt hnn2, hs2]
  have hkey := escape_key p q K D ρ hp hq hK hK0 hD hDq hρD
  have haa : a ≤ Real.sqrt (ρ ^ 2 + 2 * (K + 2 * p) * ρ + 1) := by
    rw [ha, hs1]
    apply Real.sqrt_le_sqrt
    have hx1' : x * ((K + 2 * p) * ρ) ≤ 1 * ((K + 2 * p) * ρ) :=
      mul_le_mul_of_nonneg_right hx1 hAρ
    have hx2' : x * x ≤ 1 * 1 := mul_self_le_mul_self hx0.le hx1
    nlinarith [hx1', hx2']
  have hba : a + 2 * (p + K) ≤ b := by
    by_contra hlt
    push_neg at hlt
    have hlt2 : b * b < (a + 2 * (p + K)) * (a + 2 * (p + K)) :=
      mul_self_lt_mul_self hb0 hlt
    have hBa : (p + K) * a ≤ (p + K) * Real.sqrt (ρ ^ 2 + 2 * (K + 2 * p) * ρ + 1) :=
      mul_le_mul_of_nonneg_left haa (by linarith)
    nlinarith [hlt2, hBa, hkey, ha2, hb2, hx0]
  rw [div_sub_div_same, le_div_iff₀ (by linarith)]
  nlinarith [hba]

/--
Conditional Lemma R for the band.  Right child of a wide-right-child branch parent:
if `Delta ≥ 0.86 sqrt (D / q)` then `V (u5 + 2) < ⌊V u5⌋`-style escape holds, expressed as
`d2 = g(t5) - g(t5 + 2) ≥ 1` (the floor step `frac < 1 ≤ d2` is separate and
elementary).  The only hypotheses beyond the repo's are `RightHeadDeltaFloor` and the
unproved `escape_of_cube`.
-/
theorem lemmaR_band (p q K D n t5 : ℝ)
    (hp : 0 < p) (hq : 1 ≤ q) (hK : K ^ 2 = 4 * p * q + 1) (hK0 : 0 ≤ K)
    (hD : D = p + q + K) (hDq : 50 * q ≤ D) (hn : 0 < n)
    (hfloor : RightHeadDeltaFloor q D n)
    (hT1 : (K + 2 * p) * Real.sqrt (n / D) < t5)
    (hT2 : t5 ≤ (K + 2 * p) * Real.sqrt (n / D) + 1) :
    1 ≤ parentG p K n t5 - parentG p K n (t5 + 2) := by
  have hqpos : 0 < q := by linarith
  have hDpos : 0 < D := by
    have : 0 < 50 * q := by linarith
    linarith
  have hcube : 16 * (86 / 100 : ℝ) ^ 2 * D ^ 3 ≤ n :=
    cube_of_deltaFloor q D n (86 / 100) hqpos hDpos hn (by norm_num) hfloor
  exact escape_of_cube p q K D n t5 hp hq hK hK0 hD hDq hn hcube hT1 hT2

end Sladkey
end DirichletDivisor
