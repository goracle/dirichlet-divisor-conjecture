import DirichletDivisor.Sladkey.SurvHexLoopParameters

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- A fixed rational-scale choice for the lower-bound index cutoff. -/
noncomputable def rootLoopCanonicalX (t : ℝ) : ℕ :=
  Nat.ceil (t / 1250000)

/--
For `t ≥ 1.5625·10^12`, the canonical choice `X = ceil(t / 1.25·10^6)` satisfies
all four hypotheses of the lower-bound counting theorem, with
`c₀ = 1/(1.25·10^6)`:

* `256 ≤ X`;
* `c₀ t ≤ X`;
* `t ≤ X²`;
* `X ≤ 9·10⁻⁷ t`.
-/
theorem rootLoopCanonicalX_spec (t : ℝ)
    (htLarge : 1562500000000 ≤ t) :
    256 ≤ rootLoopCanonicalX t ∧
      (1 / 1250000 : ℝ) * t ≤ (rootLoopCanonicalX t : ℝ) ∧
      t ≤ (rootLoopCanonicalX t : ℝ) ^ 2 ∧
      (rootLoopCanonicalX t : ℝ) ≤ (9 : ℝ) / 10000000 * t := by
  let X : ℕ := rootLoopCanonicalX t
  have ht : 0 < t := by linarith
  have hceilLow : t / 1250000 ≤ (X : ℝ) := by
    dsimp [X, rootLoopCanonicalX]
    exact Nat.le_ceil _
  have hX256R : (256 : ℝ) ≤ (X : ℝ) := by
    have hratio : (256 : ℝ) ≤ t / 1250000 := by
      apply (le_div_iff₀ (by norm_num : (0 : ℝ) < 1250000)).2
      nlinarith [htLarge]
    exact hratio.trans hceilLow
  have hX256 : 256 ≤ X := by exact_mod_cast hX256R
  have hKsq : (1250000 : ℝ) ^ 2 ≤ t := by
    calc
      (1250000 : ℝ) ^ 2 = 1562500000000 := by norm_num
      _ ≤ t := htLarge
  have hmul : t * (1250000 : ℝ) ^ 2 ≤ t * t :=
    mul_le_mul_of_nonneg_left hKsq ht.le
  have hratioSq : t ≤ (t / 1250000) ^ 2 := by
    rw [div_pow]
    apply (le_div_iff₀ (by positivity : (0 : ℝ) < (1250000 : ℝ) ^ 2)).2
    nlinarith [hmul]
  have hXsq : t ≤ (X : ℝ) ^ 2 := by
    exact hratioSq.trans (pow_le_pow_left₀ (by positivity) hceilLow 2)
  have hceilUp : (X : ℝ) < t / 1250000 + 1 := by
    dsimp [X, rootLoopCanonicalX]
    exact Nat.ceil_lt_add_one (by positivity)
  have hgap : 1 ≤ (1 / 10000000 : ℝ) * t := by
    nlinarith [htLarge]
  have hlinear : t / 1250000 + 1 ≤ (9 : ℝ) / 10000000 * t := by
    nlinarith [hgap]
  have hXsmall : (X : ℝ) ≤ (9 : ℝ) / 10000000 * t :=
    hceilUp.le.trans hlinear
  have hXt : (1 / 1250000 : ℝ) * t ≤ (X : ℝ) := by
    calc
      (1 / 1250000 : ℝ) * t = t / 1250000 := by ring
      _ ≤ (X : ℝ) := hceilLow
  exact ⟨hX256, hXt, hXsq, hXsmall⟩

/--
The concrete Sladkey survival bound with the lower-bound scale parameters
fixed explicitly.  The only asymptotic size premise is `t ≥ 1.5625·10^12`; the
root loop, fallback cutoff, `X`, `c₀`, and `κ₀` are all canonical.

Here `κ₀ = 3/10` is the maximal value allowed by `hex_of_ctx`, and
`c₀ = 1/(1.25·10^6)` is compatible with the small-index interval
`X ≤ 9·10⁻⁷ t`.
-/
theorem sladkey_total_theta_root_surv_hex_loop_concrete
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 1562500000000 ≤ t) :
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
