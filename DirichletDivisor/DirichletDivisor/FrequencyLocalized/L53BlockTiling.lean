module

public import DirichletDivisor.FrequencyLocalized.QuadSumFSplit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Index-block integrals for Lemma 5.3 (risk R8)

`blockInt a b t w z l p n` is the contribution of the index block `[p, p+n)` of the `k`-sum to
`∫_w^z quadSumF · x^l e(t x)`: a constant phase times the integral of a length-`n` sum with shifted
linear coefficient `a + 2bp` and frequency `t - p`.  It is additive over adjacent blocks, and the
block `[0, n)` is the whole sum.
-/

open intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

noncomputable def blockInt (a b t w z : ℝ) (l p n : ℕ) : ℂ :=
  unitPhase (a * (p : ℝ) + b * (p : ℝ) ^ 2) *
    ∫ x in w..z, quadSumF n (a + 2 * b * (p : ℝ)) b x *
      (((x : ℂ)) ^ l * unitPhase ((t - (p : ℝ)) * x))

theorem blockInt_zero (a b t w z : ℝ) (l n : ℕ) :
    blockInt a b t w z l 0 n =
      ∫ x in w..z, quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (t * x)) := by
  unfold blockInt
  have h0 : unitPhase 0 = 1 := by simp [unitPhase]
  simp [h0]

theorem blockInt_add (a b t w z : ℝ) (l p n₁ n₂ : ℕ) :
    blockInt a b t w z l p (n₁ + n₂) = blockInt a b t w z l p n₁ + blockInt a b t w z l (p + n₁) n₂ := by
  unfold blockInt
  rw [l53_integral_split n₁ n₂ l (a + 2 * b * (p : ℝ)) b (t - (p : ℝ)) w z]
  have hph : unitPhase (a * ((p + n₁ : ℕ) : ℝ) + b * ((p + n₁ : ℕ) : ℝ) ^ 2) =
      unitPhase (a * (p : ℝ) + b * (p : ℝ) ^ 2) *
        unitPhase ((a + 2 * b * (p : ℝ)) * (n₁ : ℝ) + b * (n₁ : ℝ) ^ 2) := by
    rw [← unitPhase_add]; congr 1; push_cast; ring
  have ha : a + 2 * b * ((p + n₁ : ℕ) : ℝ) = a + 2 * b * (p : ℝ) + 2 * b * (n₁ : ℝ) := by
    push_cast; ring
  have ht : t - ((p + n₁ : ℕ) : ℝ) = t - (p : ℝ) - (n₁ : ℝ) := by push_cast; ring
  rw [hph, ha, ht]
  ring

end ThreeTen
end DirichletDivisor
