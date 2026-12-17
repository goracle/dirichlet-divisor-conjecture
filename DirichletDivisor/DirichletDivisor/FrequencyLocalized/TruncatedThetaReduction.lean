module

public import DirichletDivisor.FrequencyLocalized.QuadMomentBridge
public import DirichletDivisor.FrequencyLocalized.CubicHalfRecombine

@[expose] public section

set_option linter.style.whitespace false

/-!
# Exact reduction identity for the truncated theta sum

This is the *shortening step* of the quadratic evaluator (the engine of Hiary's algorithm,
arXiv 0711.5002, in the exact "Mordell integral" form of Kuznetsov, Math. Comp. 84 (2015),
arXiv 1306.4081, Theorem 1).

Write `e(x) = exp(2πix)` (`unitPhase`) and, for a length `n`,

  `thetaSum n z τ = ∑_{k<n} e(z k + τ k²)`.

For `τ > 0` the identity is, for **all** lengths `n` and `m` (no relation between them),

  `thetaSum n z τ = P(z,τ) · thetaSum m (z/(2τ)) (-1/(4τ)) + (B(m,n) - B(0,0))`,

where `P(z,τ) = e^{πi/4 - πi z²/(2τ)} / √(2τ)` (`thetaPrefactor`) and

  `B(m,n) = (i/2) · e(m/2 + (n-1/2)(z + τ(n-1/2))) · K(z + (2n-1)τ - m + 1/2)`

(`thetaBoundary`), with `K(u) = h(u,-2τ)` the Mordell integral.  In Kuznetsov's indexing
(sums over `0..n`, `0..m`) this is `F_{n-1}(z,τ) = P·F_{m-1}(z/(2τ), -1/(4τ)) + R_{m-1,n-1}`
with `R = -B(0,0) + B(m,n)`; the term `-B(0,0)` is Kuznetsov's first Mordell term.

## What is proved here, and what is deliberately *not*

The proof is a **double induction using only two difference equations of `K`**
(`MordellDiff1`: a step-`1` relation, `MordellDiff2`: a step-`2τ` relation).  No integral is
touched in this file: `K` is an arbitrary function `ℝ → ℂ` satisfying the two relations.

* `MordellDiff1` is the Gaussian shift identity `h(u,σ)+h(u+1,σ) = (2/√σ) e^{πi/4+πi(u+1/2)²/σ}`
  (Kuznetsov Lemma 1, eq. (8)) conjugated to the parameter `-2τ`.
* `MordellDiff2` is the combination of eq. (9) (modular relation) with eq. (8) at parameter
  `1/(2τ)`.

Discharging both for the actual Mordell integral `θ∫ e^{-πsy²-2πuθy}/cosh(πθy) dy`,
`θ = e^{πi/4}`, is the next module (eq. (8) is a Gaussian integral that Mathlib's
`integral_cexp_quadratic` covers; eq. (9)/`MordellDiff2` needs a contour shift or the Fourier
transform of `sech`).  Numerical evaluation of `K` to precision `δ` in polylog time is a
separate obligation.  See `notes/3-10_theta_reduction_blueprint.md`.

The identity was checked numerically (30-40 digits) for several `(n, m, z, τ)` including
`m = 0` and `m > n`; the three exponent identities closed below by `ring` were checked in exact
rational arithmetic.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ### Elementary unit-phase facts -/

theorem unitPhase_half : unitPhase (1 / 2) = -1 := by
  have h : unitPhase (1 / 2) = Complex.exp ((Real.pi : ℂ) * Complex.I) := by
    unfold unitPhase
    congr 1
    push_cast
    ring
  rw [h]
  exact Complex.exp_pi_mul_I

theorem unitPhase_neg_half : unitPhase (-(1 / 2)) = -1 := by
  have h : unitPhase (-(1 / 2)) = Complex.exp (-((Real.pi : ℂ) * Complex.I)) := by
    unfold unitPhase
    congr 1
    push_cast
    ring
  rw [h]
  exact Complex.exp_neg_pi_mul_I

theorem unitPhase_quarter : unitPhase (1 / 4) = Complex.I := by
  have h : unitPhase (1 / 4) = Complex.exp ((Real.pi : ℂ) / 2 * Complex.I) := by
    unfold unitPhase
    congr 1
    push_cast
    ring
  rw [h]
  exact Complex.exp_pi_div_two_mul_I

theorem unitPhase_add_half (x : ℝ) : unitPhase (x + 1 / 2) = -unitPhase x := by
  rw [unitPhase_add, unitPhase_half]
  ring

theorem unitPhase_sub_half (x : ℝ) : unitPhase (x + -(1 / 2)) = -unitPhase x := by
  rw [unitPhase_add, unitPhase_neg_half]
  ring

theorem unitPhase_mul3 (a b c : ℝ) :
    unitPhase a * unitPhase b * unitPhase c = unitPhase (a + b + c) := by
  rw [unitPhase_add, unitPhase_add]

/-! ### The truncated theta sum -/

/-- `thetaSum n z τ = ∑_{k<n} e(z k + τ k²)`: the truncated theta sum of length `n`
(so `thetaSum (K+1) a b` is the paper's `F(K,0;a,b)`). -/
noncomputable def thetaSum (n : ℕ) (z τ : ℝ) : ℂ :=
  ∑ k ∈ Finset.range n, unitPhase (z * (k : ℝ) + τ * (k : ℝ) ^ 2)

theorem thetaSum_zero (z τ : ℝ) : thetaSum 0 z τ = 0 := by
  unfold thetaSum
  simp

theorem thetaSum_succ (n : ℕ) (z τ : ℝ) :
    thetaSum (n + 1) z τ = thetaSum n z τ + unitPhase (z * (n : ℝ) + τ * (n : ℝ) ^ 2) := by
  unfold thetaSum
  rw [Finset.sum_range_succ]

/-- The paper's unweighted sum is the length-`(K+1)` theta sum. -/
theorem paperQuadSum_zero_eq_thetaSum (K : ℕ) (a b : ℝ) :
    paperQuadSum K 0 a b = thetaSum (K + 1) a b := by
  unfold paperQuadSum thetaSum
  apply Finset.sum_congr rfl
  intro k _
  simp

/-- Integer shifts of the linear coefficient do not change the sum. -/
theorem thetaSum_add_int_left (n : ℕ) (z τ : ℝ) (a : ℤ) :
    thetaSum n (z + (a : ℝ)) τ = thetaSum n z τ := by
  unfold thetaSum
  apply Finset.sum_congr rfl
  intro k _
  have h : (z + (a : ℝ)) * (k : ℝ) + τ * (k : ℝ) ^ 2 =
      (z * (k : ℝ) + τ * (k : ℝ) ^ 2) + ((a * (k : ℤ) : ℤ) : ℝ) := by
    push_cast
    ring
  rw [h, unitPhase_add_int]

/-- Integer shifts of the quadratic coefficient do not change the sum. -/
theorem thetaSum_add_int_right (n : ℕ) (z τ : ℝ) (a : ℤ) :
    thetaSum n z (τ + (a : ℝ)) = thetaSum n z τ := by
  unfold thetaSum
  apply Finset.sum_congr rfl
  intro k _
  have h : z * (k : ℝ) + (τ + (a : ℝ)) * (k : ℝ) ^ 2 =
      (z * (k : ℝ) + τ * (k : ℝ) ^ 2) + ((a * (k : ℤ) ^ 2 : ℤ) : ℝ) := by
    push_cast
    ring
  rw [h, unitPhase_add_int]

/-- Negating both coefficients conjugates the sum. -/
theorem thetaSum_neg (n : ℕ) (z τ : ℝ) :
    thetaSum n (-z) (-τ) = (starRingEnd ℂ) (thetaSum n z τ) := by
  unfold thetaSum
  rw [map_sum]
  apply Finset.sum_congr rfl
  intro k _
  rw [← unitPhase_neg_eq_conj]
  congr 1
  ring

/-! ### The Mordell kernel `K(u) = h(u, -2τ)`: the two difference equations -/

/-- Step-`1` relation: `K(u) + K(u+1) = (2/√(2τ)) e^{-πi/4 - πi(u+1/2)²/(2τ)}`.
This is Kuznetsov's eq. (8), conjugated to parameter `-2τ`. -/
def MordellDiff1 (K : ℝ → ℂ) (τ : ℝ) : Prop :=
  ∀ u : ℝ, K u + K (u + 1) =
    2 / (Real.sqrt (2 * τ) : ℂ) * unitPhase (-1 / 8 - (u + 1 / 2) ^ 2 / (4 * τ))

/-- Step-`2τ` relation: `K(u+2τ) + e^{-2πi(u+τ)} K(u) = 2 e^{-πi(u+3τ/2)}`.
This is eq. (9) combined with eq. (8) at parameter `1/(2τ)`. -/
def MordellDiff2 (K : ℝ → ℂ) (τ : ℝ) : Prop :=
  ∀ u : ℝ, K (u + 2 * τ) + unitPhase (-(u + τ)) * K u =
    2 * unitPhase (-(u + 3 * τ / 2) / 2)

/-- The prefactor `P(z,τ) = e^{πi/4 - πi z²/(2τ)} / √(2τ)`. -/
noncomputable def thetaPrefactor (z τ : ℝ) : ℂ :=
  unitPhase (1 / 8 - z ^ 2 / (4 * τ)) / (Real.sqrt (2 * τ) : ℂ)

/-- The boundary term `B(m,n)` with real indices (the integrality of `m`, `n` is only needed in
the step lemmas below). -/
noncomputable def thetaBoundaryR (K : ℝ → ℂ) (z τ m n : ℝ) : ℂ :=
  (Complex.I / 2) * unitPhase (m / 2 + (n - 1 / 2) * (z + τ * (n - 1 / 2))) *
    K (z + (2 * n - 1) * τ - m + 1 / 2)

/-- The boundary term `B(m,n)` at natural lengths. -/
noncomputable def thetaBoundary (K : ℝ → ℂ) (z τ : ℝ) (m n : ℕ) : ℂ :=
  thetaBoundaryR K z τ (m : ℝ) (n : ℝ)

/-! ### Pure-algebra cores (no exponentials) -/

theorem boundary_step_n_core (Ku Kv pE pE' pq pH pg : ℂ)
    (h2 : Kv + pq * Ku = 2 * pH) (key1 : pE' * pq = -pE)
    (key2 : Complex.I * pE' * pH = pg) :
    Complex.I / 2 * pE' * Kv - Complex.I / 2 * pE * Ku = pg := by
  linear_combination (Complex.I / 2 * pE') * h2 - (Complex.I / 2 * Ku) * key1 + key2

theorem boundary_step_m_core (Ka Kb pE pE' pP pD pG s : ℂ)
    (hE : pE' = -pE) (hD : Kb + Ka = 2 / s * pG)
    (key : Complex.I * pE * pG = pP * pD) :
    Complex.I / 2 * pE * Ka - Complex.I / 2 * pE' * Kb = pP / s * pD := by
  subst hE
  have h1 : Complex.I / 2 * pE * Ka - Complex.I / 2 * (-pE) * Kb =
      Complex.I / 2 * pE * (Kb + Ka) := by
    ring
  rw [h1, hD]
  calc Complex.I / 2 * pE * (2 / s * pG) = (Complex.I * pE * pG) / s := by ring
    _ = (pP * pD) / s := by rw [key]
    _ = pP / s * pD := by ring

/-! ### The two step lemmas, with real indices -/

/-- Increasing the dual length `m` by one changes the boundary by exactly the new dual term. -/
theorem thetaBoundaryR_step_m (K : ℝ → ℂ) (z τ : ℝ) (hτ : 0 < τ) (hD1 : MordellDiff1 K τ)
    (m n : ℝ) (k : ℤ) (hk : n * m = k) :
    thetaBoundaryR K z τ m n - thetaBoundaryR K z τ (m + 1) n =
      thetaPrefactor z τ * unitPhase (z / (2 * τ) * m + (-1 / (4 * τ)) * m ^ 2) := by
  have hτ0 : τ ≠ 0 := ne_of_gt hτ
  have hD := hD1 (z + (2 * n - 1) * τ - (m + 1) + 1 / 2)
  have hu : z + (2 * n - 1) * τ - (m + 1) + 1 / 2 + 1 = z + (2 * n - 1) * τ - m + 1 / 2 := by
    ring
  rw [hu] at hD
  have hE : unitPhase ((m + 1) / 2 + (n - 1 / 2) * (z + τ * (n - 1 / 2))) =
      -unitPhase (m / 2 + (n - 1 / 2) * (z + τ * (n - 1 / 2))) := by
    have h : (m + 1) / 2 + (n - 1 / 2) * (z + τ * (n - 1 / 2)) =
        (m / 2 + (n - 1 / 2) * (z + τ * (n - 1 / 2))) + 1 / 2 := by
      ring
    rw [h]
    exact unitPhase_add_half _
  have key : Complex.I * unitPhase (m / 2 + (n - 1 / 2) * (z + τ * (n - 1 / 2))) *
      unitPhase (-1 / 8 - (z + (2 * n - 1) * τ - (m + 1) + 1 / 2 + 1 / 2) ^ 2 / (4 * τ)) =
      unitPhase (1 / 8 - z ^ 2 / (4 * τ)) *
        unitPhase (z / (2 * τ) * m + (-1 / (4 * τ)) * m ^ 2) := by
    rw [← unitPhase_quarter, unitPhase_mul3, ← unitPhase_add]
    have hx : 1 / 4 + (m / 2 + (n - 1 / 2) * (z + τ * (n - 1 / 2))) +
        (-1 / 8 - (z + (2 * n - 1) * τ - (m + 1) + 1 / 2 + 1 / 2) ^ 2 / (4 * τ)) =
        (1 / 8 - z ^ 2 / (4 * τ) + (z / (2 * τ) * m + (-1 / (4 * τ)) * m ^ 2)) + (k : ℝ) := by
      rw [← hk]
      field_simp
      ring
    rw [hx, unitPhase_add_int]
  unfold thetaBoundaryR thetaPrefactor
  exact boundary_step_m_core _ _ _ _ _ _ _ _ hE hD key

/-- Increasing the primal length `n` by one changes the boundary by exactly the new primal term. -/
theorem thetaBoundaryR_step_n (K : ℝ → ℂ) (z τ : ℝ) (hD2 : MordellDiff2 K τ)
    (m n : ℝ) (j : ℤ) (hm : m = j) :
    thetaBoundaryR K z τ m (n + 1) - thetaBoundaryR K z τ m n =
      unitPhase (z * n + τ * n ^ 2) := by
  have hu : z + (2 * (n + 1) - 1) * τ - m + 1 / 2 =
      (z + (2 * n - 1) * τ - m + 1 / 2) + 2 * τ := by
    ring
  have h2 := hD2 (z + (2 * n - 1) * τ - m + 1 / 2)
  have key1 : unitPhase (m / 2 + (n + 1 - 1 / 2) * (z + τ * (n + 1 - 1 / 2))) *
      unitPhase (-((z + (2 * n - 1) * τ - m + 1 / 2) + τ)) =
      -unitPhase (m / 2 + (n - 1 / 2) * (z + τ * (n - 1 / 2))) := by
    rw [← unitPhase_add]
    have hx : m / 2 + (n + 1 - 1 / 2) * (z + τ * (n + 1 - 1 / 2)) +
        -((z + (2 * n - 1) * τ - m + 1 / 2) + τ) =
        (m / 2 + (n - 1 / 2) * (z + τ * (n - 1 / 2)) + -(1 / 2)) + (j : ℝ) := by
      rw [← hm]
      ring
    rw [hx, unitPhase_add_int]
    exact unitPhase_sub_half _
  have key2 : Complex.I * unitPhase (m / 2 + (n + 1 - 1 / 2) * (z + τ * (n + 1 - 1 / 2))) *
      unitPhase (-((z + (2 * n - 1) * τ - m + 1 / 2) + 3 * τ / 2) / 2) =
      unitPhase (z * n + τ * n ^ 2) := by
    rw [← unitPhase_quarter, unitPhase_mul3]
    have hx : 1 / 4 + (m / 2 + (n + 1 - 1 / 2) * (z + τ * (n + 1 - 1 / 2))) +
        -((z + (2 * n - 1) * τ - m + 1 / 2) + 3 * τ / 2) / 2 =
        (z * n + τ * n ^ 2) + (j : ℝ) := by
      rw [← hm]
      ring
    rw [hx, unitPhase_add_int]
  unfold thetaBoundaryR
  rw [hu]
  exact boundary_step_n_core _ _ _ _ _ _ _ h2 key1 key2

/-! ### Natural-length versions -/

theorem thetaBoundary_succ_m (K : ℝ → ℂ) (z τ : ℝ) (m n : ℕ) :
    thetaBoundary K z τ (m + 1) n = thetaBoundaryR K z τ ((m : ℝ) + 1) (n : ℝ) := by
  simp [thetaBoundary]

theorem thetaBoundary_succ_n (K : ℝ → ℂ) (z τ : ℝ) (m n : ℕ) :
    thetaBoundary K z τ m (n + 1) = thetaBoundaryR K z τ (m : ℝ) ((n : ℝ) + 1) := by
  simp [thetaBoundary]

theorem thetaBoundary_step_m (K : ℝ → ℂ) (z τ : ℝ) (hτ : 0 < τ) (hD1 : MordellDiff1 K τ)
    (m n : ℕ) :
    thetaBoundary K z τ m n - thetaBoundary K z τ (m + 1) n =
      thetaPrefactor z τ *
        unitPhase (z / (2 * τ) * (m : ℝ) + (-1 / (4 * τ)) * (m : ℝ) ^ 2) := by
  have h := thetaBoundaryR_step_m K z τ hτ hD1 (m : ℝ) (n : ℝ) ((n * m : ℕ) : ℤ) (by simp)
  rw [thetaBoundary_succ_m]
  unfold thetaBoundary
  exact h

theorem thetaBoundary_step_n (K : ℝ → ℂ) (z τ : ℝ) (hD2 : MordellDiff2 K τ) (m n : ℕ) :
    thetaBoundary K z τ m (n + 1) - thetaBoundary K z τ m n =
      unitPhase (z * (n : ℝ) + τ * (n : ℝ) ^ 2) := by
  have h := thetaBoundaryR_step_n K z τ hD2 (m : ℝ) (n : ℝ) (m : ℤ) (by simp)
  rw [thetaBoundary_succ_n]
  unfold thetaBoundary
  exact h

/-! ### The reduction identity -/

/-- **Exact reduction of the truncated theta sum.**  For `τ > 0` and any kernel `K` satisfying the
two Mordell difference equations, for *all* natural lengths `n`, `m`,

`thetaSum n z τ = P(z,τ) · thetaSum m (z/(2τ)) (-1/(4τ)) + (B(m,n) - B(0,0))`. -/
theorem thetaSum_reduction (K : ℝ → ℂ) (τ : ℝ) (hτ : 0 < τ)
    (hD1 : MordellDiff1 K τ) (hD2 : MordellDiff2 K τ) (z : ℝ) (m n : ℕ) :
    thetaSum n z τ = thetaPrefactor z τ * thetaSum m (z / (2 * τ)) (-1 / (4 * τ)) +
      (thetaBoundary K z τ m n - thetaBoundary K z τ 0 0) := by
  have h0 : ∀ n : ℕ, thetaSum n z τ =
      thetaPrefactor z τ * thetaSum 0 (z / (2 * τ)) (-1 / (4 * τ)) +
        (thetaBoundary K z τ 0 n - thetaBoundary K z τ 0 0) := by
    intro n
    induction n with
    | zero => simp [thetaSum_zero]
    | succ n ih =>
      have hs := thetaBoundary_step_n K z τ hD2 0 n
      rw [thetaSum_succ, ih]
      linear_combination (-1 : ℂ) * hs
  induction m with
  | zero => exact h0 n
  | succ m ih =>
    have hs := thetaBoundary_step_m K z τ hτ hD1 m n
    rw [thetaSum_succ]
    linear_combination ih + hs

/-- In particular the two sums are tied by the (explicit, two-term) Mordell remainder
`B(m,n) - B(0,0)`; this is the form consumed by the recursive evaluator. -/
theorem thetaSum_eq_dual_add_remainder (K : ℝ → ℂ) (τ : ℝ) (hτ : 0 < τ)
    (hD1 : MordellDiff1 K τ) (hD2 : MordellDiff2 K τ) (z : ℝ) (m n : ℕ) :
    thetaSum n z τ - thetaPrefactor z τ * thetaSum m (z / (2 * τ)) (-1 / (4 * τ)) =
      thetaBoundary K z τ m n - thetaBoundary K z τ 0 0 := by
  rw [thetaSum_reduction K τ hτ hD1 hD2 z m n]
  ring

/-! ### Length bookkeeping for the recursion -/

/-- With `0 ≤ τ ≤ 1/4`, the dual length `⌊2nτ⌋` is at most half the primal length. -/
theorem dual_length_le_half (n : ℕ) (τ : ℝ) (hτ0 : 0 ≤ τ) (hτ : τ ≤ 1 / 4) :
    2 * ⌊2 * (n : ℝ) * τ⌋₊ ≤ n := by
  have hn : (0 : ℝ) ≤ (n : ℝ) := Nat.cast_nonneg n
  have h1 : ((⌊2 * (n : ℝ) * τ⌋₊ : ℕ) : ℝ) ≤ 2 * (n : ℝ) * τ :=
    Nat.floor_le (mul_nonneg (mul_nonneg (by norm_num) hn) hτ0)
  have h2 := mul_le_mul_of_nonneg_left hτ hn
  have h3 : (2 * (⌊2 * (n : ℝ) * τ⌋₊ : ℝ)) ≤ (n : ℝ) := by
    linarith
  exact_mod_cast h3

end ThreeTen
end DirichletDivisor
