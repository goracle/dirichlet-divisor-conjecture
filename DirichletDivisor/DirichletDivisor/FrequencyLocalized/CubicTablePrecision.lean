module

public import DirichletDivisor.FrequencyLocalized.CubicTableEntryError

@[expose] public section

set_option linter.style.whitespace false

/-!
# Precision schedule for the fixed-point cubic table (WP C8)

`cubicTable_query_fx_error` expresses the whole table-query error through
`E = thetaRationalPhaseError q P`, the FFT length `n`, the Taylor order `D` and `q`.  This file
chooses the parameters.

* `thetaRationalPhaseError_self_le`: for `P = q ≥ 11`, `E ≤ 100 (q+1) / 2^q`.
* `exists_pow_ge_mul`: `A (q+1) ≤ 2^q` for every `q ≥ 2 ⌈log₂ ⌈A⌉⌉ + 11`; hence the required
  precision is `O(log A)` bits.
* `cubicTable_precision_schedule`: for every target `τ > 0` there are a Taylor order `D` and a
  threshold `q₀ = 2 ⌈log₂ ⌈4C/τ⌉⌉ + 11` (with `C = N^{l+3D}(n 3^n + 100 (2n+1) 6^n)`) such that
  every `q ≥ q₀` (with `P = q`) makes the fixed-point interpolated query accurate to `τ`.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

theorem hundred_succ_le_two_pow (q : ℕ) (hq : 11 ≤ q) : 100 * (q + 1) ≤ 2 ^ q := by
  induction q, hq using Nat.le_induction with
  | base => norm_num
  | succ q hq ih =>
    rw [pow_succ]
    nlinarith [ih]

theorem thetaRationalPhaseError_self_le (q : ℕ) (hq : 11 ≤ q) :
    thetaRationalPhaseError q q ≤ 100 * (((q : ℝ) + 1) / 2 ^ q) := by
  have ht : (100 : ℝ) * ((q : ℝ) + 1) ≤ 2 ^ q := by
    exact_mod_cast hundred_succ_le_two_pow q hq
  have ht0 : (0 : ℝ) < 2 ^ q := by positivity
  have hq0 : (0 : ℝ) ≤ q := Nat.cast_nonneg q
  obtain ⟨r, hr⟩ : ∃ r : ℝ, r = ((2 : ℝ) ^ q)⁻¹ := ⟨_, rfl⟩
  have hr0 : 0 < r := by rw [hr]; positivity
  have hrt : r * 2 ^ q = 1 := by rw [hr]; exact inv_mul_cancel₀ ht0.ne'
  have hw : ((q : ℝ) + 1) / 2 ^ q = ((q : ℝ) + 1) * r := by rw [hr]; ring
  have e1 : (1 : ℝ) / 2 ^ (q + 1) = r / 2 := by rw [hr]; ring
  have e2 : 20 * ((q : ℝ) + 1) / 2 ^ q = 20 * ((q : ℝ) + 1) * r := by rw [hr]; ring
  have e3 : (18 * (((q + 2 : ℕ) : ℝ) + 4) + 4) / 2 ^ (q + 2) = (18 * (q : ℝ) + 112) * r / 4 := by
    rw [hr]
    push_cast
    ring
  have hr1 : 100 * ((q : ℝ) + 1) * r ≤ 1 := by nlinarith [ht, hrt, hr0]
  have hqr : 0 ≤ (q : ℝ) * r := mul_nonneg hq0 hr0.le
  have hy1 : r / 2 + 20 * ((q : ℝ) + 1) * r ≤ 1 := by nlinarith [hqr, hr0, hr1]
  have hy0 : 0 ≤ r / 2 + 20 * ((q : ℝ) + 1) * r := by positivity
  have hexp : Real.exp (r / 2 + 20 * ((q : ℝ) + 1) * r) ≤ 3 := by
    have h1 := Real.exp_le_exp.2 hy1
    have h2 := Real.exp_one_lt_d9
    linarith
  have hyx : (r / 2 + 20 * ((q : ℝ) + 1) * r) * Real.exp (r / 2 + 20 * ((q : ℝ) + 1) * r) ≤
      (r / 2 + 20 * ((q : ℝ) + 1) * r) * 3 := mul_le_mul_of_nonneg_left hexp hy0
  unfold thetaRationalPhaseError
  rw [e3, e1, e2, hw]
  nlinarith [hyx, hqr, hr0]

theorem two_mul_add_twelve_le (m : ℕ) : 2 * m + 12 ≤ 2 ^ (m + 11) := by
  induction m with
  | zero => norm_num
  | succ m ih =>
    have e : (2 : ℕ) ^ (m + 1 + 11) = 2 * 2 ^ (m + 11) := by ring
    rw [e]
    have : 2 ≤ 2 * m + 12 := by omega
    linarith

theorem exists_pow_ge_mul (A : ℝ) (hA : 0 ≤ A) :
    ∀ q : ℕ, 2 * Nat.clog 2 ⌈A⌉₊ + 11 ≤ q → A * ((q : ℝ) + 1) ≤ 2 ^ q := by
  intro q hq
  have hAm : A ≤ (2 : ℝ) ^ Nat.clog 2 ⌈A⌉₊ := by
    have h1 : ⌈A⌉₊ ≤ 2 ^ Nat.clog 2 ⌈A⌉₊ := Nat.le_pow_clog (by norm_num) _
    have h2 : (⌈A⌉₊ : ℝ) ≤ 2 ^ Nat.clog 2 ⌈A⌉₊ := by exact_mod_cast h1
    exact (Nat.le_ceil A).trans h2
  have hbase : A * (((2 * Nat.clog 2 ⌈A⌉₊ + 11 : ℕ) : ℝ) + 1) ≤
      2 ^ (2 * Nat.clog 2 ⌈A⌉₊ + 11) := by
    have hk := two_mul_add_twelve_le (Nat.clog 2 ⌈A⌉₊)
    have hk' : (2 * (Nat.clog 2 ⌈A⌉₊ : ℝ) + 12) ≤ 2 ^ (Nat.clog 2 ⌈A⌉₊ + 11) := by
      exact_mod_cast hk
    have hpos : (0 : ℝ) ≤ 2 * (Nat.clog 2 ⌈A⌉₊ : ℝ) + 12 := by positivity
    calc A * (((2 * Nat.clog 2 ⌈A⌉₊ + 11 : ℕ) : ℝ) + 1)
        = A * (2 * (Nat.clog 2 ⌈A⌉₊ : ℝ) + 12) := by push_cast; ring
      _ ≤ 2 ^ Nat.clog 2 ⌈A⌉₊ * 2 ^ (Nat.clog 2 ⌈A⌉₊ + 11) :=
          mul_le_mul hAm hk' hpos (by positivity)
      _ = 2 ^ (2 * Nat.clog 2 ⌈A⌉₊ + 11) := by ring
  induction q, hq using Nat.le_induction with
  | base => exact hbase
  | succ q hq ih =>
    rw [pow_succ]
    push_cast
    nlinarith [ih, mul_nonneg hA (Nat.cast_nonneg q : (0 : ℝ) ≤ q)]

theorem inv_pow_two_le (q : ℕ) : (1 : ℝ) / 2 ^ (q + 2) ≤ ((q : ℝ) + 1) / 2 ^ q := by
  have h : (2 : ℝ) ^ (q + 2) = 4 * 2 ^ q := by ring
  have ht0 : (0 : ℝ) < 2 ^ q := by positivity
  rw [h, div_le_div_iff₀ (by positivity) ht0]
  have hq0 : (0 : ℝ) ≤ q := Nat.cast_nonneg q
  nlinarith [mul_nonneg hq0 ht0.le]

theorem cubicTable_precision_schedule (l N T : ℕ) (hN : 1 ≤ N) (hNR : N ≤ 2 ^ T)
    (τ : ℝ) (hτ : 0 < τ) :
    ∃ D q₀ : ℕ, ∀ q : ℕ, q₀ ≤ q → ∀ (a : ℕ → ℤ) (d : ℕ) (b : ℤ), 0 < b → ∀ (m₁ : ℤ)
      (s δ₁ δ₂ δ₃ : ℝ), 3 * Real.pi * s ≤ 1 / 2 →
      |δ₁| * (N : ℝ) ≤ s / 2 → |δ₂| * (N : ℝ) ^ 2 ≤ s / 2 → |δ₃| * (N : ℝ) ^ 3 ≤ s / 2 →
      ‖cubicQueryApprox D δ₁ δ₂ δ₃
          (fun r => gfxEv (q + 2) (fxEvalMX (fftMachinePairs T (q + 2) (twiddleWord q q T))
            (phaseInputFx q q (l + r) N (2 ^ T) a d b)) (-(m₁ : ZMod (2 ^ T)))) -
        polyExpSum N l
          ((Polynomial.C ((m₁ : ℝ) / ((2 ^ T : ℕ) : ℝ)) * Polynomial.X +
            polyPhasePoly a d b) + cubicOffsetPoly δ₁ δ₂ δ₃)‖ ≤ τ := by
  have hN' : (1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  have hNl1 : (0 : ℝ) ≤ 4 * (N : ℝ) ^ (l + 1) / τ := by positivity
  -- the Taylor order
  obtain ⟨D, hD⟩ : ∃ D : ℕ, 4 * (N : ℝ) ^ (l + 1) / τ ≤ 2 ^ D := by
    refine ⟨Nat.clog 2 ⌈4 * (N : ℝ) ^ (l + 1) / τ⌉₊, ?_⟩
    have h1 : ⌈4 * (N : ℝ) ^ (l + 1) / τ⌉₊ ≤ 2 ^ Nat.clog 2 ⌈4 * (N : ℝ) ^ (l + 1) / τ⌉₊ :=
      Nat.le_pow_clog (by norm_num) _
    have h2 : (⌈4 * (N : ℝ) ^ (l + 1) / τ⌉₊ : ℝ) ≤
        2 ^ Nat.clog 2 ⌈4 * (N : ℝ) ^ (l + 1) / τ⌉₊ := by exact_mod_cast h1
    exact (Nat.le_ceil _).trans h2
  have hD' : 2 * (N : ℝ) ^ (l + 1) * (1 / 2) ^ D ≤ τ / 2 := by
    have hpos : (0 : ℝ) < 2 ^ D := by positivity
    have h4 : 4 * (N : ℝ) ^ (l + 1) ≤ τ * 2 ^ D := by
      rw [div_le_iff₀ hτ] at hD
      linarith
    rw [one_div_pow, ← mul_div_assoc, div_le_iff₀ hpos]
    linarith
  set n := (fftFactors T).length with hn
  set cN : ℝ := (n : ℝ) * 3 ^ n + 100 * (2 * (n : ℝ) + 1) * 6 ^ n with hcN
  have hcN0 : 0 ≤ cN := by rw [hcN]; positivity
  set C : ℝ := (N : ℝ) ^ (l + 3 * D) * cN with hC
  have hC0 : 0 ≤ C := by rw [hC]; positivity
  have hA0 : 0 ≤ 4 * C / τ := by positivity
  refine ⟨D, 2 * Nat.clog 2 ⌈4 * C / τ⌉₊ + 11,
    fun q hq a d b hb m₁ s δ₁ δ₂ δ₃ hs h1 h2 h3 => ?_⟩
  have hq11 : 11 ≤ q := by omega
  have ht0 : (0 : ℝ) < 2 ^ q := by positivity
  have hw0 : 0 ≤ ((q : ℝ) + 1) / 2 ^ q := by positivity
  have hw1 : ((q : ℝ) + 1) / 2 ^ q ≤ 1 / 100 := by
    rw [div_le_iff₀ ht0]
    have : (100 : ℝ) * ((q : ℝ) + 1) ≤ 2 ^ q := by exact_mod_cast hundred_succ_le_two_pow q hq11
    linarith
  have hEw := thetaRationalPhaseError_self_le q hq11
  have hE : thetaRationalPhaseError q q ≤ 1 := by linarith
  have main := cubicTable_query_fx_error q q l N T D hN hNR a d b hb (by omega) (by omega) hE m₁
    s δ₁ δ₂ δ₃ hs h1 h2 h3
  -- bound K ≤ cN * w
  have hn0 : (0 : ℝ) ≤ (n : ℝ) * 3 ^ n := by positivity
  have hK : (n : ℝ) * 3 ^ n / 2 ^ (q + 2) +
      (2 * (n : ℝ) + 1) * 6 ^ n * thetaRationalPhaseError q q ≤
      cN * (((q : ℝ) + 1) / 2 ^ q) := by
    have k1 : (n : ℝ) * 3 ^ n / 2 ^ (q + 2) ≤ (n : ℝ) * 3 ^ n * (((q : ℝ) + 1) / 2 ^ q) := by
      have := mul_le_mul_of_nonneg_left (inv_pow_two_le q) hn0
      calc (n : ℝ) * 3 ^ n / 2 ^ (q + 2) = (n : ℝ) * 3 ^ n * (1 / 2 ^ (q + 2)) := by ring
        _ ≤ _ := this
    have k2 : (2 * (n : ℝ) + 1) * 6 ^ n * thetaRationalPhaseError q q ≤
        100 * (2 * (n : ℝ) + 1) * 6 ^ n * (((q : ℝ) + 1) / 2 ^ q) := by
      have hc : (0 : ℝ) ≤ (2 * (n : ℝ) + 1) * 6 ^ n := by positivity
      calc (2 * (n : ℝ) + 1) * 6 ^ n * thetaRationalPhaseError q q
          ≤ (2 * (n : ℝ) + 1) * 6 ^ n * (100 * (((q : ℝ) + 1) / 2 ^ q)) :=
            mul_le_mul_of_nonneg_left hEw hc
        _ = _ := by ring
    rw [hcN]
    nlinarith [k1, k2]
  have hKN : 2 * ((N : ℝ) ^ (l + 3 * D) *
      ((n : ℝ) * 3 ^ n / 2 ^ (q + 2) +
        (2 * (n : ℝ) + 1) * 6 ^ n * thetaRationalPhaseError q q)) ≤
      2 * (C * (((q : ℝ) + 1) / 2 ^ q)) := by
    have := mul_le_mul_of_nonneg_left hK (by positivity : (0 : ℝ) ≤ (N : ℝ) ^ (l + 3 * D))
    rw [hC]
    nlinarith [this]
  -- the precision condition
  have hkey : (4 * C / τ) * ((q : ℝ) + 1) ≤ 2 ^ q := exists_pow_ge_mul _ hA0 q hq
  have hkey2 : 4 * C * ((q : ℝ) + 1) ≤ τ * 2 ^ q := by
    have := mul_le_mul_of_nonneg_left hkey hτ.le
    have e : τ * (4 * C / τ * ((q : ℝ) + 1)) = 4 * C * ((q : ℝ) + 1) := by
      field_simp
    linarith
  have hwt : ((q : ℝ) + 1) / 2 ^ q * 2 ^ q = (q : ℝ) + 1 := div_mul_cancel₀ _ ht0.ne'
  have hCw : 4 * C * (((q : ℝ) + 1) / 2 ^ q) ≤ τ := by
    refine le_of_mul_le_mul_right ?_ ht0
    calc 4 * C * (((q : ℝ) + 1) / 2 ^ q) * 2 ^ q
        = 4 * C * ((((q : ℝ) + 1) / 2 ^ q) * 2 ^ q) := by ring
      _ = 4 * C * ((q : ℝ) + 1) := by rw [hwt]
      _ ≤ τ * 2 ^ q := hkey2
  linarith [main, hKN, hCw, hD']

end ThreeTen
end DirichletDivisor
