import DirichletDivisor.FrequencyLocalized.ExpSumQuery
import DirichletDivisor.FrequencyLocalized.CubicTablePrecision

/-!
# WP9(b'): precision schedule for the degree-`S` fixed-point table

For every target `τ > 0` there are a Taylor order `D` and a bit threshold `q₀ = O(log(C/τ))` so
that every `q ≥ q₀` makes the fixed-point interpolated degree-`S` query accurate to `τ`.  This is the
ordinary Hiary §4.4 table (Taylor absorption in the offsets); no compression machinery.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

theorem polyTable_precision_schedule (l N T S : ℕ) (hN : 1 ≤ N) (hNR : N ≤ 2 ^ T)
    (τ : ℝ) (hτ : 0 < τ) :
    ∃ D q₀ : ℕ, D = Nat.clog 2 ⌈4 * (N : ℝ) ^ (l + 1) / τ⌉₊ ∧ ∀ q : ℕ, q₀ ≤ q → ∀ (a : ℕ → ℤ) (d : ℕ) (b : ℤ), 0 < b → ∀ (m₁ : ℤ)
      (s : ℝ) (δ : ℕ → ℝ), (S : ℝ) * Real.pi * s ≤ 1 / 2 →
      (∀ i ∈ Finset.Icc 1 S, |δ i| * (N : ℝ) ^ i ≤ s / 2) →
      ‖polyQueryApprox D S δ
          (fun r => gfxEv (q + 2) (fxEvalMX (fftMachinePairs T (q + 2) (twiddleWord q q T))
            (phaseInputFx q q (l + r) N (2 ^ T) a d b)) (-(m₁ : ZMod (2 ^ T)))) -
        polyExpSum N l
          ((Polynomial.C ((m₁ : ℝ) / ((2 ^ T : ℕ) : ℝ)) * Polynomial.X +
            polyPhasePoly a d b) + phasePoly S δ)‖ ≤ τ := by
  have hN' : (1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  have hNl1 : (0 : ℝ) ≤ 4 * (N : ℝ) ^ (l + 1) / τ := by positivity
  -- the Taylor order
  obtain ⟨D, hDdef, hD⟩ : ∃ D : ℕ, D = Nat.clog 2 ⌈4 * (N : ℝ) ^ (l + 1) / τ⌉₊ ∧
      4 * (N : ℝ) ^ (l + 1) / τ ≤ 2 ^ D := by
    refine ⟨Nat.clog 2 ⌈4 * (N : ℝ) ^ (l + 1) / τ⌉₊, rfl, ?_⟩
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
  set C : ℝ := (N : ℝ) ^ (l + S * D) * cN with hC
  have hC0 : 0 ≤ C := by rw [hC]; positivity
  have hA0 : 0 ≤ 4 * C / τ := by positivity
  refine ⟨D, 2 * Nat.clog 2 ⌈4 * C / τ⌉₊ + 11, hDdef,
    fun q hq a d b hb m₁ s δ hs hδ => ?_⟩
  have hq11 : 11 ≤ q := by omega
  have ht0 : (0 : ℝ) < 2 ^ q := by positivity
  have hw0 : 0 ≤ ((q : ℝ) + 1) / 2 ^ q := by positivity
  have hw1 : ((q : ℝ) + 1) / 2 ^ q ≤ 1 / 100 := by
    rw [div_le_iff₀ ht0]
    have : (100 : ℝ) * ((q : ℝ) + 1) ≤ 2 ^ q := by exact_mod_cast hundred_succ_le_two_pow q hq11
    linarith
  have hEw := thetaRationalPhaseError_self_le q hq11
  have hE : thetaRationalPhaseError q q ≤ 1 := by linarith
  have hNpow : ∀ i : ℕ, (1 : ℝ) ≤ (N : ℝ) ^ i := fun i => one_le_pow₀ hN'
  have hδs : ∀ i ∈ Finset.Icc 1 S, |δ i| ≤ s / 2 := fun i hi =>
    (le_mul_of_one_le_right (abs_nonneg _) (hNpow i)).trans (hδ i hi)
  have hsum1 : ∑ i ∈ Finset.Icc 1 S, |δ i| ≤ (S : ℝ) * (s / 2) := by
    calc ∑ i ∈ Finset.Icc 1 S, |δ i| ≤ ∑ i ∈ Finset.Icc 1 S, (s / 2) := Finset.sum_le_sum hδs
      _ = (S : ℝ) * (s / 2) := by simp
  have hL : 2 * Real.pi * ∑ i ∈ Finset.Icc 1 S, |δ i| ≤ 1 / 2 := by
    have := mul_le_mul_of_nonneg_left hsum1 (by positivity : (0 : ℝ) ≤ 2 * Real.pi)
    nlinarith [this, hs]
  have hQ : ∀ k ∈ Finset.range N, 2 * Real.pi * |(phasePoly S δ).eval (k : ℝ)| ≤ 1 / 2 := by
    intro k hk
    have hkN : (k : ℝ) ≤ N := by exact_mod_cast (Finset.mem_range.1 hk).le
    rw [phasePoly_eval]
    have h1 : |∑ i ∈ Finset.Icc 1 S, δ i * (k : ℝ) ^ i| ≤ ∑ i ∈ Finset.Icc 1 S, s / 2 := by
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i hi => ?_)
      rw [abs_mul, abs_pow, Nat.abs_cast]
      exact (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (Nat.cast_nonneg _) hkN i)
        (abs_nonneg _)).trans (hδ i hi)
    have h2 : ∑ i ∈ Finset.Icc 1 S, s / 2 = (S : ℝ) * (s / 2) := by simp
    have := mul_le_mul_of_nonneg_left (h1.trans h2.le) (by positivity : (0 : ℝ) ≤ 2 * Real.pi)
    nlinarith [this, hs]
  have main := polyQuery_fx_error q q l N T D S hN hNR a d b hb (by omega) (by omega) hE m₁ δ (1 / 2)
    (by
      have : (1 / 2 : ℝ) / (D.succ : ℝ) ≤ 1 / 2 := by
        rw [div_le_iff₀ (by positivity)]
        have : (1 : ℝ) ≤ (D.succ : ℝ) := by exact_mod_cast Nat.succ_pos D
        linarith
      exact this) hQ hL
  have hTay : (N : ℝ) ^ (l + 1) * ((1 / 2 : ℝ) ^ D / (D.factorial : ℝ) * 2) ≤ τ / 2 := by
    have hf : (1 : ℝ) ≤ (D.factorial : ℝ) := by exact_mod_cast Nat.one_le_iff_ne_zero.2 (Nat.factorial_ne_zero D)
    have h3 : (1 / 2 : ℝ) ^ D / (D.factorial : ℝ) ≤ (1 / 2 : ℝ) ^ D :=
      div_le_self (by positivity) hf
    have h4 : (N : ℝ) ^ (l + 1) * ((1 / 2 : ℝ) ^ D / (D.factorial : ℝ) * 2) ≤
        2 * (N : ℝ) ^ (l + 1) * (1 / 2) ^ D := by
      have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h3 (by norm_num : (0 : ℝ) ≤ 2))
        (by positivity : (0 : ℝ) ≤ (N : ℝ) ^ (l + 1))
      nlinarith [this]
    exact h4.trans hD'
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
  have hKN : 2 * ((N : ℝ) ^ (l + S * D) *
      ((n : ℝ) * 3 ^ n / 2 ^ (q + 2) +
        (2 * (n : ℝ) + 1) * 6 ^ n * thetaRationalPhaseError q q)) ≤
      2 * (C * (((q : ℝ) + 1) / 2 ^ q)) := by
    have := mul_le_mul_of_nonneg_left hK (by positivity : (0 : ℝ) ≤ (N : ℝ) ^ (l + S * D))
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
  linarith [main, hKN, hCw, hTay]

end ThreeTen
end DirichletDivisor
