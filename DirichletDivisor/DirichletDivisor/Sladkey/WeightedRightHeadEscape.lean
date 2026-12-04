import Mathlib

set_option linter.style.whitespace false

/-!
# Lemma R (right-child head, escape after the column strip): conditional skeleton

NOT YET BUILT.  Written without a Lean toolchain; expect small tactic fixes.

Contents
* `branchQ`, `branchDelta` : exact branch-point value `Q = sqrt (4 q n + n / D)` and
  `Delta = Q - 2 sqrt (q n)`.
* `branchDelta_mul`        : exact identity `Delta * (Q + 2 sqrt (q n)) = n / D`.
* `cube_of_deltaFloor`     : `Delta >= kappa * sqrt (D / q)  ==>  16 kappa^2 D^3 <= n`
                              (kappa = 86/100 gives `D^3 <= 0.0845 n`).
* `RightHeadDeltaFloor`    : the single named OPEN hypothesis (numerically supported only).
* `escape_of_cube`         : the analytic step `D^3 <= 0.0845 n  ==>  g(t5) - g(t5+2) >= 1`.
                              This is `sorry`.  It is NOT proved anywhere; the threshold table
                              was computed numerically with the worst case `x5 = 1` assumed.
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

/--
ANALYTIC STEP (SORRY, unproved).  With `K^2 = 4 p q + 1`, `D = p + q + K`,
branch point `T = (K + 2p) sqrt (n / D)`, `T < t5 ≤ T + 1`, `D ≥ 50 q` and
`D^3 ≤ 0.0845 n` (that is, `16 (86/100)^2 D^3 ≤ n`), we have `g(t5) - g(t5 + 2) ≥ 1`.

Numerical support only: the exact threshold `c_thr(D/q)` (largest `D^3/n` with this
property at the worst case `x5 = 1`) is 0.0993 at `D/q = 50`, 0.1126 at 100, 0.1263 at 250,
0.140 at 1000, 0.148 at 5000, all above 0.0845.  That the worst case is `x5 = 1`, and the
threshold itself, are NOT proved.  The `+1` terms from `K^2 = 4pq + 1` must be kept exactly.
-/
theorem escape_of_cube (p q K D n t5 : ℝ)
    (hp : 0 < p) (hq : 1 ≤ q) (hK : K ^ 2 = 4 * p * q + 1) (hK0 : 0 ≤ K)
    (hD : D = p + q + K) (hDq : 50 * q ≤ D) (hn : 0 < n)
    (hcube : 16 * (86 / 100 : ℝ) ^ 2 * D ^ 3 ≤ n)
    (hT1 : (K + 2 * p) * Real.sqrt (n / D) < t5)
    (hT2 : t5 ≤ (K + 2 * p) * Real.sqrt (n / D) + 1) :
    1 ≤ parentG p K n t5 - parentG p K n (t5 + 2) := by
  sorry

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
