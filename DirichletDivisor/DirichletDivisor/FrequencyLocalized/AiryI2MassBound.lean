module

public import DirichletDivisor.FrequencyLocalized.AiryI2Mass
public import DirichletDivisor.FrequencyLocalized.AiryLinApproxSel

@[expose] public section

set_option linter.style.whitespace false

/-!
# Closed form for the `I₂` weight mass

`‖i2CT β t‖ = (2π|β|)^t/t!` and `‖momentCoef k m‖ ≤ (2π)^m/m!`, so the two inner masses are at most
`ε exp(2π(|p|+|q|))`, the binomial layers collapse to `(⌊w⌋+1)(1+w)^s`, and

`i2AiryMass β w p q T N ε ≤ (⌊w⌋+1) exp(2π|β|(1+w)²) exp(2π(|p|+|q|)) ε`.

Note the `exp(2π|β|)` factor: in the `β ≤ L` regime this is `e^{O(ν)}`, so the per-integral accuracy
`ε` must be exponentially small in `ν`.  That costs `O(ν)` extra bits, which is inside the paper's
`O(ν²)` bit budget — the mass is not a cost blow-up, it is a precision requirement.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem i2CT_norm (β : ℝ) (t : ℕ) :
    ‖i2CT β t‖ = (2 * Real.pi * |β|) ^ t / (t.factorial : ℝ) := by
  unfold i2CT
  have h : -(2 * (Real.pi : ℂ) * Complex.I * (β : ℂ)) =
      ((2 * Real.pi * β : ℝ) : ℂ) * (-Complex.I) := by push_cast; ring
  rw [norm_div, norm_pow, h, norm_mul, norm_neg, Complex.norm_I, mul_one, Complex.norm_real,
    Real.norm_eq_abs, abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2 * Real.pi),
    Complex.norm_natCast]

theorem momentCoef_norm_le (k m : ℕ) :
    ‖momentCoef k m‖ ≤ (2 * Real.pi) ^ m / (m.factorial : ℝ) := by
  unfold momentCoef
  rw [norm_mul, taylorCoeff_norm]
  have hz : ((k : ℂ) + m + 1) = (((k + m + 1 : ℕ) : ℂ)) := by push_cast; ring
  have h1 : (1 : ℝ) ≤ ‖((k : ℂ) + m + 1)‖ := by
    rw [hz, Complex.norm_natCast]
    exact_mod_cast Nat.one_le_iff_ne_zero.mpr (by omega)
  have h2 : ‖(1 : ℂ) / ((k : ℂ) + m + 1)‖ ≤ 1 := by
    rw [norm_div, norm_one, div_le_one (by linarith)]
    exact h1
  calc (2 * Real.pi) ^ m / (m.factorial : ℝ) * ‖(1 : ℂ) / ((k : ℂ) + m + 1)‖
      ≤ (2 * Real.pi) ^ m / (m.factorial : ℝ) * 1 :=
        mul_le_mul_of_nonneg_left h2 (by positivity)
    _ = (2 * Real.pi) ^ m / (m.factorial : ℝ) := mul_one _

theorem exp_partial_sum (x : ℝ) (hx : 0 ≤ x) (n : ℕ) :
    ∑ m ∈ Finset.range n, x ^ m / (m.factorial : ℝ) ≤ Real.exp x := by
  first
    | exact Real.sum_le_exp_of_nonneg hx n
    | exact Real.sum_le_exp_of_nonneg n hx
    | exact Real.sum_div_factorial_le_exp hx n

theorem i2MomMassInner_le (p q : ℝ) (k N : ℕ) (ε : ℝ) (hε : 0 ≤ ε) :
    i2MomMassInner p q k N ε ≤ ε * Real.exp (2 * Real.pi * (|q| + |p|)) := by
  unfold i2MomMassInner
  have hstep : ∀ m ∈ Finset.range N,
      ‖momentCoef k m‖ * ((|q| + |p|) ^ m * ε) ≤
        ε * ((2 * Real.pi * (|q| + |p|)) ^ m / (m.factorial : ℝ)) := by
    intro m _
    have hb : (2 * Real.pi * (|q| + |p|)) ^ m = (2 * Real.pi) ^ m * (|q| + |p|) ^ m :=
      mul_pow _ _ m
    calc ‖momentCoef k m‖ * ((|q| + |p|) ^ m * ε)
        ≤ ((2 * Real.pi) ^ m / (m.factorial : ℝ)) * ((|q| + |p|) ^ m * ε) :=
          mul_le_mul_of_nonneg_right (momentCoef_norm_le k m) (by positivity)
      _ = ε * ((2 * Real.pi * (|q| + |p|)) ^ m / (m.factorial : ℝ)) := by rw [hb]; ring
  refine (Finset.sum_le_sum hstep).trans ?_
  rw [← Finset.mul_sum]
  exact mul_le_mul_of_nonneg_left (exp_partial_sum _ (by positivity) N) hε

theorem i2MomMassFrac_le (w p q : ℝ) (k N : ℕ) (ε : ℝ) (hε : 0 ≤ ε) (hw : 0 ≤ w) :
    i2MomMassFrac w p q k N ε ≤ ε * Real.exp (2 * Real.pi * (|q| + |p|)) := by
  unfold i2MomMassFrac
  have hf0 : 0 ≤ w - (⌊w⌋₊ : ℝ) := by
    have := Nat.floor_le hw
    linarith
  have hf1 : w - (⌊w⌋₊ : ℝ) ≤ 1 := by
    have := Nat.lt_floor_add_one w
    linarith
  have hstep : ∀ m ∈ Finset.range N,
      ‖momentCoef k m * ((w - ⌊w⌋₊ : ℝ) : ℂ) ^ m‖ * ((|q| + |p|) ^ m * ε) ≤
        ε * ((2 * Real.pi * (|q| + |p|)) ^ m / (m.factorial : ℝ)) := by
    intro m _
    have hb : (2 * Real.pi * (|q| + |p|)) ^ m = (2 * Real.pi) ^ m * (|q| + |p|) ^ m :=
      mul_pow _ _ m
    have hfm : ‖((w - ⌊w⌋₊ : ℝ) : ℂ) ^ m‖ ≤ 1 := by
      rw [norm_pow, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hf0]
      exact pow_le_one₀ hf0 hf1
    have hnorm : ‖momentCoef k m * ((w - ⌊w⌋₊ : ℝ) : ℂ) ^ m‖ ≤
        (2 * Real.pi) ^ m / (m.factorial : ℝ) := by
      rw [norm_mul]
      calc ‖momentCoef k m‖ * ‖((w - ⌊w⌋₊ : ℝ) : ℂ) ^ m‖
          ≤ ((2 * Real.pi) ^ m / (m.factorial : ℝ)) * 1 :=
            mul_le_mul (momentCoef_norm_le k m) hfm (norm_nonneg _) (by positivity)
        _ = (2 * Real.pi) ^ m / (m.factorial : ℝ) := mul_one _
    calc ‖momentCoef k m * ((w - ⌊w⌋₊ : ℝ) : ℂ) ^ m‖ * ((|q| + |p|) ^ m * ε)
        ≤ ((2 * Real.pi) ^ m / (m.factorial : ℝ)) * ((|q| + |p|) ^ m * ε) :=
          mul_le_mul_of_nonneg_right hnorm (by positivity)
      _ = ε * ((2 * Real.pi * (|q| + |p|)) ^ m / (m.factorial : ℝ)) := by rw [hb]; ring
  refine (Finset.sum_le_sum hstep).trans ?_
  rw [← Finset.mul_sum]
  exact mul_le_mul_of_nonneg_left (exp_partial_sum _ (by positivity) N) hε

theorem i2MomMass_le (w p q : ℝ) (s N : ℕ) (ε : ℝ) (hε : 0 ≤ ε) (hw : 0 ≤ w) :
    i2MomMass w p q s N ε ≤
      ((⌊w⌋₊ : ℝ) + 1) * (1 + w) ^ s * (ε * Real.exp (2 * Real.pi * (|q| + |p|))) := by
  set E : ℝ := ε * Real.exp (2 * Real.pi * (|q| + |p|)) with hEdef
  have hE0 : 0 ≤ E := by rw [hEdef]; positivity
  have hf0 : 0 ≤ w - (⌊w⌋₊ : ℝ) := by
    have := Nat.floor_le hw
    linarith
  have hf1 : w - (⌊w⌋₊ : ℝ) ≤ 1 := by
    have := Nat.lt_floor_add_one w
    linarith
  have hfl : (⌊w⌋₊ : ℝ) ≤ w := Nat.floor_le hw
  unfold i2MomMass
  have hpart1 : (∑ n ∈ Finset.range ⌊w⌋₊, ∑ k ∈ Finset.range (s + 1),
        ‖((s.choose k : ℂ) * (n : ℂ) ^ (s - k))‖ * i2MomMassInner p q k N ε) ≤
      (⌊w⌋₊ : ℝ) * ((1 + w) ^ s * E) := by
    have hrow : ∀ n ∈ Finset.range ⌊w⌋₊,
        (∑ k ∈ Finset.range (s + 1),
          ‖((s.choose k : ℂ) * (n : ℂ) ^ (s - k))‖ * i2MomMassInner p q k N ε) ≤
        (1 + w) ^ s * E := by
      intro n hn
      have hnw : ((n : ℕ) : ℝ) ≤ w := by
        have h1 : (n : ℕ) < ⌊w⌋₊ := Finset.mem_range.mp hn
        have h2 : ((n : ℕ) : ℝ) ≤ ((⌊w⌋₊ : ℕ) : ℝ) := by exact_mod_cast h1.le
        linarith
      have hk : ∀ k ∈ Finset.range (s + 1),
          ‖((s.choose k : ℂ) * (n : ℂ) ^ (s - k))‖ * i2MomMassInner p q k N ε ≤
            (1 ^ k * ((n : ℕ) : ℝ) ^ (s - k) * (s.choose k : ℝ)) * E := by
        intro k _
        have hnorm : ‖((s.choose k : ℂ) * (n : ℂ) ^ (s - k))‖ =
            (s.choose k : ℝ) * ((n : ℕ) : ℝ) ^ (s - k) := by
          rw [norm_mul, Complex.norm_natCast, norm_pow, Complex.norm_natCast]
        rw [hnorm]
        calc (s.choose k : ℝ) * ((n : ℕ) : ℝ) ^ (s - k) * i2MomMassInner p q k N ε
            ≤ (s.choose k : ℝ) * ((n : ℕ) : ℝ) ^ (s - k) * E :=
              mul_le_mul_of_nonneg_left (i2MomMassInner_le p q k N ε hε) (by positivity)
          _ = (1 ^ k * ((n : ℕ) : ℝ) ^ (s - k) * (s.choose k : ℝ)) * E := by
              rw [one_pow]; ring
      calc ∑ k ∈ Finset.range (s + 1),
            ‖((s.choose k : ℂ) * (n : ℂ) ^ (s - k))‖ * i2MomMassInner p q k N ε
          ≤ ∑ k ∈ Finset.range (s + 1),
              (1 ^ k * ((n : ℕ) : ℝ) ^ (s - k) * (s.choose k : ℝ)) * E := Finset.sum_le_sum hk
        _ = (1 + ((n : ℕ) : ℝ)) ^ s * E := by rw [← Finset.sum_mul, ← add_pow]
        _ ≤ (1 + w) ^ s * E :=
            mul_le_mul_of_nonneg_right
              (pow_le_pow_left₀ (by positivity) (by linarith) s) hE0
    refine (Finset.sum_le_sum hrow).trans (le_of_eq ?_)
    rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  have hpart2 : (∑ k ∈ Finset.range (s + 1),
        ‖(((s.choose k : ℂ) * ((⌊w⌋₊ : ℝ) : ℂ) ^ (s - k)) * (((w - ⌊w⌋₊ : ℝ) : ℂ) ^ (k + 1)))‖ *
          i2MomMassFrac w p q k N ε) ≤ (1 + w) ^ s * E := by
    have hk : ∀ k ∈ Finset.range (s + 1),
        ‖(((s.choose k : ℂ) * ((⌊w⌋₊ : ℝ) : ℂ) ^ (s - k)) * (((w - ⌊w⌋₊ : ℝ) : ℂ) ^ (k + 1)))‖ *
            i2MomMassFrac w p q k N ε ≤
          ((w - (⌊w⌋₊ : ℝ)) ^ k * (⌊w⌋₊ : ℝ) ^ (s - k) * (s.choose k : ℝ)) * E := by
      intro k _
      have hnorm : ‖(((s.choose k : ℂ) * ((⌊w⌋₊ : ℝ) : ℂ) ^ (s - k)) *
          (((w - ⌊w⌋₊ : ℝ) : ℂ) ^ (k + 1)))‖ =
          (s.choose k : ℝ) * (⌊w⌋₊ : ℝ) ^ (s - k) * (w - (⌊w⌋₊ : ℝ)) ^ (k + 1) := by
        rw [norm_mul, norm_mul, Complex.norm_natCast, norm_pow, norm_pow, Complex.norm_real,
          Complex.norm_real, Real.norm_eq_abs, Real.norm_eq_abs,
          abs_of_nonneg (by positivity : (0 : ℝ) ≤ (⌊w⌋₊ : ℝ)), abs_of_nonneg hf0]
      rw [hnorm]
      have hfk : (w - (⌊w⌋₊ : ℝ)) ^ (k + 1) ≤ (w - (⌊w⌋₊ : ℝ)) ^ k := by
        rw [pow_succ]
        nlinarith [pow_nonneg hf0 k]
      calc (s.choose k : ℝ) * (⌊w⌋₊ : ℝ) ^ (s - k) * (w - (⌊w⌋₊ : ℝ)) ^ (k + 1) *
            i2MomMassFrac w p q k N ε
          ≤ (s.choose k : ℝ) * (⌊w⌋₊ : ℝ) ^ (s - k) * (w - (⌊w⌋₊ : ℝ)) ^ (k + 1) * E :=
            mul_le_mul_of_nonneg_left (i2MomMassFrac_le w p q k N ε hε hw) (by positivity)
        _ ≤ (s.choose k : ℝ) * (⌊w⌋₊ : ℝ) ^ (s - k) * (w - (⌊w⌋₊ : ℝ)) ^ k * E := by
            apply mul_le_mul_of_nonneg_right _ hE0
            exact mul_le_mul_of_nonneg_left hfk (by positivity)
        _ = ((w - (⌊w⌋₊ : ℝ)) ^ k * (⌊w⌋₊ : ℝ) ^ (s - k) * (s.choose k : ℝ)) * E := by ring
    calc ∑ k ∈ Finset.range (s + 1),
          ‖(((s.choose k : ℂ) * ((⌊w⌋₊ : ℝ) : ℂ) ^ (s - k)) *
            (((w - ⌊w⌋₊ : ℝ) : ℂ) ^ (k + 1)))‖ * i2MomMassFrac w p q k N ε
        ≤ ∑ k ∈ Finset.range (s + 1),
            ((w - (⌊w⌋₊ : ℝ)) ^ k * (⌊w⌋₊ : ℝ) ^ (s - k) * (s.choose k : ℝ)) * E :=
          Finset.sum_le_sum hk
      _ = (w - (⌊w⌋₊ : ℝ) + (⌊w⌋₊ : ℝ)) ^ s * E := by rw [← Finset.sum_mul, ← add_pow]
      _ ≤ (1 + w) ^ s * E := by
          have he : w - (⌊w⌋₊ : ℝ) + (⌊w⌋₊ : ℝ) = w := by ring
          rw [he]
          exact mul_le_mul_of_nonneg_right
            (pow_le_pow_left₀ hw (by linarith) s) hE0
  calc _ ≤ (⌊w⌋₊ : ℝ) * ((1 + w) ^ s * E) + (1 + w) ^ s * E := add_le_add hpart1 hpart2
    _ = ((⌊w⌋₊ : ℝ) + 1) * (1 + w) ^ s * E := by ring

theorem i2AiryMass_le (β w p q : ℝ) (T N : ℕ) (ε : ℝ) (hε : 0 ≤ ε) (hw : 0 ≤ w) :
    i2AiryMass β w p q T N ε ≤
      ((⌊w⌋₊ : ℝ) + 1) * Real.exp (2 * Real.pi * |β| * (1 + w) ^ 2) *
        (ε * Real.exp (2 * Real.pi * (|q| + |p|))) := by
  set E : ℝ := ε * Real.exp (2 * Real.pi * (|q| + |p|)) with hEdef
  have hE0 : 0 ≤ E := by rw [hEdef]; positivity
  have hw1 : (0 : ℝ) ≤ 1 + w := by linarith
  unfold i2AiryMass
  have hstep : ∀ t ∈ Finset.range T,
      ‖i2CT β t‖ * i2MomMass w p q (2 * t) N ε ≤
        ((⌊w⌋₊ : ℝ) + 1) * E *
          ((2 * Real.pi * |β| * (1 + w) ^ 2) ^ t / (t.factorial : ℝ)) := by
    intro t _
    have hm := i2MomMass_le w p q (2 * t) N ε hε hw
    have hb : (2 * Real.pi * |β| * (1 + w) ^ 2) ^ t =
        (2 * Real.pi * |β|) ^ t * ((1 + w) ^ 2) ^ t := mul_pow _ _ t
    have hpow : ((1 + w) ^ 2) ^ t = (1 + w) ^ (2 * t) := by
      rw [← pow_mul]
    calc ‖i2CT β t‖ * i2MomMass w p q (2 * t) N ε
        ≤ ‖i2CT β t‖ * (((⌊w⌋₊ : ℝ) + 1) * (1 + w) ^ (2 * t) * E) :=
          mul_le_mul_of_nonneg_left hm (norm_nonneg _)
      _ = ((⌊w⌋₊ : ℝ) + 1) * E *
            ((2 * Real.pi * |β| * (1 + w) ^ 2) ^ t / (t.factorial : ℝ)) := by
          rw [i2CT_norm, hb, hpow]
          field_simp
          try ring
  refine (Finset.sum_le_sum hstep).trans ?_
  rw [← Finset.mul_sum]
  calc ((⌊w⌋₊ : ℝ) + 1) * E *
        ∑ t ∈ Finset.range T, (2 * Real.pi * |β| * (1 + w) ^ 2) ^ t / (t.factorial : ℝ)
      ≤ ((⌊w⌋₊ : ℝ) + 1) * E * Real.exp (2 * Real.pi * |β| * (1 + w) ^ 2) :=
        mul_le_mul_of_nonneg_left (exp_partial_sum _ (by positivity) T) (by positivity)
    _ = ((⌊w⌋₊ : ℝ) + 1) * Real.exp (2 * Real.pi * |β| * (1 + w) ^ 2) * E := by ring

end ThreeTen
end DirichletDivisor
