module

public import DirichletDivisor.FrequencyLocalized.AiryBoundedSelOps
public import DirichletDivisor.FrequencyLocalized.CubicLedgerPolylog

@[expose] public section

set_option linter.style.whitespace false

/-!
# From the Airy ledger to a polylog cost

`natCost_polylog` is the generic step: a natural-number cost bounded by `c0 · (S N)^d`, with the
single size parameter `S N` at most `K₁ (log N)^a`, has cost at most
`c0 K₁^d (log N)^(a d)` — the `hcost` shape of `midEvaluatorFamily_of_paper`.

`airySelCost_polylog` applies it to `airyBoundedSelOps` with
`S N = j N + n N + nm N + P N + 1`, `c0 = 110`, `d = 5`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem log_ge_one_of_large (N : ℕ) (hN : 2 ^ 36 ≤ N) : (1 : ℝ) ≤ Real.log (N : ℝ) := by
  have hNR : ((2 : ℝ) ^ 36) ≤ (N : ℝ) := by exact_mod_cast hN
  have h1 : Real.log ((2 : ℝ) ^ 36) ≤ Real.log (N : ℝ) :=
    Real.log_le_log (by positivity) hNR
  rw [Real.log_pow] at h1
  push_cast at h1
  have := Real.log_two_gt_d9
  linarith

theorem natCost_polylog (f S : ℕ → ℕ) (c0 d : ℕ) (K1 : ℝ) (a : ℕ) (hK1 : 0 ≤ K1)
    (hf : ∀ N : ℕ, f N ≤ c0 * (S N) ^ d)
    (hS : ∀ N : ℕ, 2 ^ 36 ≤ N → ((S N : ℕ) : ℝ) ≤ K1 * (Real.log (N : ℝ)) ^ a) :
    ∀ N : ℕ, 2 ^ 36 ≤ N →
      ((f N : ℕ) : ℝ) ≤ (c0 : ℝ) * K1 ^ d * (Real.log (N : ℝ)) ^ (a * d) := by
  intro N hN
  have hlog := log_ge_one_of_large N hN
  set Lg : ℝ := Real.log (N : ℝ) with hLg
  have hLg0 : (0 : ℝ) ≤ Lg := by linarith
  have hcast : ((f N : ℕ) : ℝ) ≤ (c0 : ℝ) * ((S N : ℕ) : ℝ) ^ d := by
    have h := hf N
    have : ((f N : ℕ) : ℝ) ≤ ((c0 * (S N) ^ d : ℕ) : ℝ) := by exact_mod_cast h
    simpa using this
  have hpow : ((S N : ℕ) : ℝ) ^ d ≤ (K1 * Lg ^ a) ^ d :=
    pow_le_pow_left₀ (by positivity) (hS N hN) d
  calc ((f N : ℕ) : ℝ) ≤ (c0 : ℝ) * ((S N : ℕ) : ℝ) ^ d := hcast
    _ ≤ (c0 : ℝ) * (K1 * Lg ^ a) ^ d :=
        mul_le_mul_of_nonneg_left hpow (Nat.cast_nonneg _)
    _ = (c0 : ℝ) * K1 ^ d * Lg ^ (a * d) := by
        rw [mul_pow, pow_mul]
        ring

/-- The well-conditioned Airy evaluator has polylog cost once every size parameter does. -/
theorem airySelCost_polylog (jN nN nmN PN : ℕ → ℕ) (K1 : ℝ) (a : ℕ) (hK1 : 0 ≤ K1)
    (hsize : ∀ N : ℕ, 2 ^ 36 ≤ N →
      ((jN N + nN N + nmN N + PN N + 1 : ℕ) : ℝ) ≤ K1 * (Real.log (N : ℝ)) ^ a) :
    ∀ N : ℕ, 2 ^ 36 ≤ N →
      ((airyBoundedSelOps (jN N) (nN N) (nmN N) (PN N) : ℕ) : ℝ) ≤
        110 * K1 ^ 5 * (Real.log (N : ℝ)) ^ (a * 5) := by
  have h := natCost_polylog
    (fun N => airyBoundedSelOps (jN N) (nN N) (nmN N) (PN N))
    (fun N => jN N + nN N + nmN N + PN N + 1) 110 5 K1 a hK1
    (fun N => airyBoundedSelOps_le_pow (jN N) (nN N) (nmN N) (PN N)) hsize
  intro N hN
  have h' := h N hN
  simpa using h'

end ThreeTen
end DirichletDivisor
