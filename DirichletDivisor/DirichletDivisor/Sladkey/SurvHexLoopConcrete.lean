import DirichletDivisor.Sladkey.SurvHexLoopParameters

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- A canonical cutoff which simultaneously meets the linear and square-root scales. -/
noncomputable def rootLoopCanonicalX (t : ℝ) : ℕ :=
  Nat.ceil (max (Real.sqrt t) (t / 1250000))

/--
For `t ≥ 1.235·10^12`, choose
`X = ceil(max(sqrt(t), t / 1.25·10^6))`.
This satisfies all four hypotheses of the lower-bound counting theorem,
with `c₀ = 1/(1.25·10^6)`:

* `256 ≤ X`;
* `c₀ t ≤ X`;
* `t ≤ X²`;
* `X ≤ 9·10⁻⁷ t`.

The old choice `ceil(t / 1.25·10^6)` needed the much larger cutoff
`t ≥ (1.25·10^6)^2` just to guarantee `t ≤ X²`. Taking the maximum
with `sqrt(t)` removes that artificial restriction.
-/
theorem rootLoopCanonicalX_spec (t : ℝ)
    (htLarge : 1235000000000 ≤ t) :
    256 ≤ rootLoopCanonicalX t ∧
      (1 / 1250000 : ℝ) * t ≤ (rootLoopCanonicalX t : ℝ) ∧
      t ≤ (rootLoopCanonicalX t : ℝ) ^ 2 ∧
      (rootLoopCanonicalX t : ℝ) ≤ (9 : ℝ) / 10000000 * t := by
  let X : ℕ := rootLoopCanonicalX t
  have ht : 0 < t := by linarith
  have hmaxLow : max (Real.sqrt t) (t / 1250000) ≤ (X : ℝ) := by
    dsimp [X, rootLoopCanonicalX]
    exact Nat.le_ceil _
  have hceilUp : (X : ℝ) < max (Real.sqrt t) (t / 1250000) + 1 := by
    dsimp [X, rootLoopCanonicalX]
    exact Nat.ceil_lt_add_one (by positivity)
  have hX256R : (256 : ℝ) ≤ (X : ℝ) := by
    have hratio : (256 : ℝ) ≤ t / 1250000 := by
      apply (le_div_iff₀ (by norm_num : (0 : ℝ) < 1250000)).2
      nlinarith [htLarge]
    exact hratio.trans ((le_max_right _ _).trans hmaxLow)
  have hX256 : 256 ≤ X := by exact_mod_cast hX256R
  have hXt : (1 / 1250000 : ℝ) * t ≤ (X : ℝ) := by
    calc
      (1 / 1250000 : ℝ) * t = t / 1250000 := by ring
      _ ≤ max (Real.sqrt t) (t / 1250000) := le_max_right _ _
      _ ≤ (X : ℝ) := hmaxLow
  have hrootLe : Real.sqrt t ≤ (X : ℝ) :=
    (le_max_left _ _).trans hmaxLow
  have hrootSq : (Real.sqrt t) ^ 2 = t := Real.sq_sqrt ht.le
  have hrootPow :
      (Real.sqrt t) ^ 2 ≤ (X : ℝ) ^ 2 :=
    pow_le_pow_left₀ (Real.sqrt_nonneg t) hrootLe 2
  have hXsq : t ≤ (X : ℝ) ^ 2 := by
    rw [hrootSq] at hrootPow
    exact hrootPow
  have hKsq : (1111200 : ℝ) ^ 2 ≤ t := by
    have hconst : (1111200 : ℝ) ^ 2 ≤ (1235000000000 : ℝ) := by norm_num
    exact hconst.trans htLarge
  have hmul : (1111200 : ℝ) ^ 2 * t ≤ t * t :=
    mul_le_mul_of_nonneg_right hKsq ht.le
  have hrootBound : Real.sqrt t ≤ t / 1111200 := by
    apply Real.sqrt_le_iff.mpr
    constructor
    · positivity
    · rw [div_pow]
      apply (le_div_iff₀ (by norm_num : (0 : ℝ) < (1111200 : ℝ) ^ 2)).2
      nlinarith [hmul]
  have hdivBound : t / 1250000 ≤ t / 1111200 := by nlinarith
  have hmaxBound :
      max (Real.sqrt t) (t / 1250000) ≤ t / 1111200 :=
    max_le hrootBound hdivBound
  have hcoeff : 0 ≤ (9 : ℝ) / 10000000 - 1 / 1111200 := by norm_num
  have hmargin0 :
      1 ≤ ((9 : ℝ) / 10000000 - 1 / 1111200) * 1235000000000 := by norm_num
  have hmargin :
      1 ≤ ((9 : ℝ) / 10000000 - 1 / 1111200) * t :=
    le_trans hmargin0 (mul_le_mul_of_nonneg_left htLarge hcoeff)
  have hlinear : t / 1111200 + 1 ≤ (9 : ℝ) / 10000000 * t := by
    nlinarith [hmargin]
  have hXsmall : (X : ℝ) ≤ (9 : ℝ) / 10000000 * t := by
    apply le_of_lt
    calc
      (X : ℝ) < max (Real.sqrt t) (t / 1250000) + 1 := hceilUp
      _ ≤ t / 1111200 + 1 :=
        add_le_add_right hmaxBound 1
      _ ≤ (9 : ℝ) / 10000000 * t := hlinear
  exact ⟨hX256, hXt, hXsq, hXsmall⟩

/--
The concrete Sladkey survival bound with the lower-bound scale parameters
fixed explicitly.  The only asymptotic size premise is `t ≥ 1.235·10^12`; the
root loop, fallback cutoff, `X`, `c₀`, and `κ₀` are all canonical.

Here `κ₀ = 3/10` is the maximal value allowed by `hex_of_ctx`, and
`c₀ = 1/(1.25·10^6)` is compatible with the small-index interval
`X ≤ 9·10⁻⁷ t`.
-/
theorem sladkey_total_theta_root_surv_hex_loop_concrete
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 1235000000000 ≤ t) :
    ((3 / 10 : ℝ) * Real.sqrt (1 / 1250000 : ℝ) / 96) * t * Real.log n ≤
        ∑ s ∈ Finset.Icc 1 (rootLoopCanonicalX t),
          ((run n 10 (Nat.sqrt n)
            (mkRoot s (rootLoopW n s) (rootLoopH n s)
              (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ) ∧
    (∑ s ∈ Finset.Icc 1 (rootLoopCanonicalX t),
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ)) ≤
      2 * (1 + (10 : ℝ)) *
          ((1 / 2 : ℝ) * t * (1 + (Real.log (1 / 20000 : ℝ) + Real.log n / 3))) +
        (7 / 6 * (9.6 / ((1 / 10000 : ℝ) * Real.sqrt 7))) * t * Real.log n := by
  have ht : 0 < t := by linarith
  obtain ⟨hX256, hXt, hXt2, hXsmall⟩ := rootLoopCanonicalX_spec t htLarge
  simpa [rootLoopCanonicalX] using
    (sladkey_total_theta_root_surv_hex_loop_auto n t hn ht
      (rootLoopCanonicalX t) hX256
      (1 / 1250000 : ℝ) (3 / 10 : ℝ)
      (by positivity) (by norm_num) (by norm_num)
      hXt hXt2 hXsmall)

end Sladkey
end DirichletDivisor
