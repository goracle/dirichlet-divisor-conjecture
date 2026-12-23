module

public import DirichletDivisor.FrequencyLocalized.CubicLemma53Polylog
public import DirichletDivisor.FrequencyLocalized.MidEvaluatorOfPaper

@[expose] public section

set_option linter.style.whitespace false

/-!
# From the operation ledger to the `MidEvaluatorFamily.cost` hypothesis

`nearCostEnvelope B ≤ 26 (B+1)^7`, so a ledger whose size parameters are all at most
`K₁ (log N)^a` has cost at most `26 (K₁+1)^7 (log N)^(7a)` — exactly the `hcost` shape of
`midEvaluatorFamily_of_paper` (with `K0 = 26 (K₁+1)^7`, `j = 7a`).
-/

namespace DirichletDivisor
namespace ThreeTen

theorem nearCostEnvelope_le_pow (B : ℕ) : nearCostEnvelope B ≤ 26 * (B + 1) ^ 7 := by
  set u : ℕ := B + 1 with hu
  have hu1 : 1 ≤ u := by omega
  have hBu : B ≤ u := by omega
  have hB2 : B * B + 1 ≤ u ^ 2 := by nlinarith
  have hB3 : B + 2 ≤ 2 * u := by omega
  have h1 : B * ((B + 1) * (B * B + 1)) ≤ u ^ 4 := by
    calc B * ((B + 1) * (B * B + 1)) ≤ u * (u * u ^ 2) :=
          Nat.mul_le_mul hBu (Nat.mul_le_mul le_rfl hB2)
      _ = u ^ 4 := by ring
  have h2 : (B * B + 1) * (B + 2) ≤ 2 * u ^ 3 := by
    calc (B * B + 1) * (B + 2) ≤ u ^ 2 * (2 * u) := Nat.mul_le_mul hB2 hB3
      _ = 2 * u ^ 3 := by ring
  have h3 : B * (2 * (B * ((B + 1) * (B * B + 1)) * 2 + (B * B + 1) * (B + 2)) + 8) ≤
      u * (2 * (u ^ 4 * 2 + 2 * u ^ 3) + 8) := by
    refine Nat.mul_le_mul hBu ?_
    have : B * ((B + 1) * (B * B + 1)) * 2 + (B * B + 1) * (B + 2) ≤ u ^ 4 * 2 + 2 * u ^ 3 :=
      Nat.add_le_add (Nat.mul_le_mul h1 le_rfl) h2
    omega
  have h4 : B * (2 * (B * ((B + 1) * (B * B + 1)) * 2 + (B * B + 1) * (B + 2)) + 8) + 10 ≤
      u * (2 * (u ^ 4 * 2 + 2 * u ^ 3) + 8) + 10 := by omega
  unfold nearCostEnvelope
  calc B * B * (B * (2 * (B * ((B + 1) * (B * B + 1)) * 2 + (B * B + 1) * (B + 2)) + 8) + 10)
      ≤ u * u * (u * (2 * (u ^ 4 * 2 + 2 * u ^ 3) + 8) + 10) :=
        Nat.mul_le_mul (Nat.mul_le_mul hBu hBu) h4
    _ ≤ 26 * u ^ 7 := by
        have p2 : u ^ 2 ≤ u ^ 7 := Nat.pow_le_pow_right hu1 (by norm_num)
        have p3 : u ^ 3 ≤ u ^ 7 := Nat.pow_le_pow_right hu1 (by norm_num)
        have p6 : u ^ 6 ≤ u ^ 7 := Nat.pow_le_pow_right hu1 (by norm_num)
        have e : u * u * (u * (2 * (u ^ 4 * 2 + 2 * u ^ 3) + 8) + 10)
            = 4 * u ^ 7 + 4 * u ^ 6 + 8 * u ^ 3 + 10 * u ^ 2 := by ring
        rw [e]
        omega

theorem ledger_cost_polylog (B : ℕ → ℕ) (K1 : ℝ) (a : ℕ) (hK1 : 0 ≤ K1)
    (hB : ∀ N : ℕ, 2 ^ 36 ≤ N → (B N : ℝ) ≤ K1 * (Real.log (N : ℝ)) ^ a) :
    ∀ N : ℕ, 2 ^ 36 ≤ N →
      (nearCostEnvelope (B N) : ℝ) ≤ 26 * (K1 + 1) ^ 7 * (Real.log (N : ℝ)) ^ (a * 7) := by
  intro N hN
  have hNR : ((2 : ℝ) ^ 36) ≤ (N : ℝ) := by exact_mod_cast hN
  have hlog : (1 : ℝ) ≤ Real.log (N : ℝ) := by
    have h1 : Real.log ((2 : ℝ) ^ 36) ≤ Real.log (N : ℝ) :=
      Real.log_le_log (by positivity) hNR
    rw [Real.log_pow] at h1
    push_cast at h1
    have := Real.log_two_gt_d9
    linarith
  set Lg : ℝ := Real.log (N : ℝ) with hLg
  have hLa : (1 : ℝ) ≤ Lg ^ a := one_le_pow₀ hlog
  have hB1 : ((B N : ℝ) + 1) ≤ (K1 + 1) * Lg ^ a := by
    have := hB N hN
    nlinarith
  have hpow : (((B N : ℕ) : ℝ) + 1) ^ 7 ≤ ((K1 + 1) * Lg ^ a) ^ 7 :=
    pow_le_pow_left₀ (by positivity) hB1 7
  have henv : (nearCostEnvelope (B N) : ℝ) ≤ 26 * (((B N : ℕ) : ℝ) + 1) ^ 7 := by
    exact_mod_cast nearCostEnvelope_le_pow (B N)
  calc (nearCostEnvelope (B N) : ℝ) ≤ 26 * (((B N : ℕ) : ℝ) + 1) ^ 7 := henv
    _ ≤ 26 * ((K1 + 1) * Lg ^ a) ^ 7 := by linarith
    _ = 26 * (K1 + 1) ^ 7 * Lg ^ (a * 7) := by
        rw [mul_pow, pow_mul]; ring

/-- Assembly with a ledger-defined cost: the family cost is `nearCostEnvelope (B N)`. -/
noncomputable def midEvaluatorFamily_of_ledger
    (G : ℕ → ℕ → ℕ → ℝ → ℝ → ℝ → ℂ) (B : ℕ → ℕ) (K1 : ℝ) (a : ℕ) (hK1 : 0 ≤ K1)
    (hB : ∀ N : ℕ, 2 ^ 36 ≤ N → (B N : ℝ) ≤ K1 * (Real.log (N : ℝ)) ^ a)
    (hG : ∀ N : ℕ, 2 ^ 36 ≤ N → PaperCubicAccuracy (G N) (midEvalEps N N / 2)) :
    MidEvaluatorFamily :=
  midEvaluatorFamily_of_paper G (fun N => (nearCostEnvelope (B N) : ℝ))
    (26 * (K1 + 1) ^ 7) (a * 7) (by positivity) (fun N => Nat.cast_nonneg _)
    (ledger_cost_polylog B K1 a hK1 hB) hG

end ThreeTen
end DirichletDivisor
