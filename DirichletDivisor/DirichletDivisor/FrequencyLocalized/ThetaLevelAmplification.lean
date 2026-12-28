module

public import Mathlib

@[expose] public section

set_option linter.style.whitespace false

/-!
# Per-level amplification of the theta recursion error

`thetaEvalFixedPointConcreteErrorAux` has the shape `e_{f+1} = c_f + A_f · e_f(next) + ...` with local
terms `c_f` and amplification `A_f = 1/√(2τ) + thetaPrefactorFxTotalErrorBound`.  This is the pure arithmetic
unrolling: if every level has amplification `≤ A` (`A ≥ 1`) and local charge `≤ c`, and the base
error is `≤ ℓ`, then after `f` levels the error is `≤ A^f (ℓ + f c)`.  With `f = ⌊log₂ n⌋+1` and
`A = O(√n)`, `A^f` is quasi-polynomial in `n` only if `A` is bounded by a constant, so the application
must use `A ≤ 1 + O(1/f)` per level or absorb `A^f` into the precision `q` (extra `f log₂ A` bits).
-/

namespace DirichletDivisor
namespace ThreeTen

theorem theta_level_unroll (A c ℓ : ℝ) (hA : 1 ≤ A) (hc : 0 ≤ c) (hℓ : 0 ≤ ℓ)
    (e : ℕ → ℝ) (h0 : e 0 ≤ ℓ) (hs : ∀ f, e (f + 1) ≤ c + A * e f) (f : ℕ) :
    e f ≤ A ^ f * (ℓ + f * c) := by
  induction f with
  | zero => simpa using h0
  | succ f ih =>
    have hA0 : 0 ≤ A := by linarith
    have hf : (0 : ℝ) ≤ f := Nat.cast_nonneg f
    have hp : 1 ≤ A ^ f := one_le_pow₀ hA
    calc e (f + 1) ≤ c + A * e f := hs f
      _ ≤ c + A * (A ^ f * (ℓ + f * c)) := by nlinarith
      _ ≤ A ^ (f + 1) * (ℓ + ((f + 1 : ℕ) : ℝ) * c) := by
          push_cast
          rw [pow_succ]
          have hpA : 1 ≤ A ^ f * A := by nlinarith
          nlinarith [mul_nonneg hc (by linarith : (0:ℝ) ≤ A ^ f * A - 1)]

/-- Bits needed: `A^f ≤ 2^(f · ⌈log₂ A⌉)`. -/
theorem theta_level_amp_bits (A : ℝ) (k f : ℕ) (hA : A ≤ 2 ^ k) (hA0 : 0 ≤ A) :
    A ^ f ≤ 2 ^ (k * f) := by
  rw [pow_mul]
  exact pow_le_pow_left₀ hA0 hA f

end ThreeTen
end DirichletDivisor
