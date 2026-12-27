module

public import DirichletDivisor.FrequencyLocalized.QuadPhaseAnyValue
public import DirichletDivisor.FrequencyLocalized.QuadLbCalls

@[expose] public section

set_option linter.style.whitespace false

/-!
# Evaluator-call counts of the explicit Phase 1 values

A count is a pair `(lb55 calls, windowed Airy calls)`.  `xmomentVal` of order `r` makes `r+1` calls
of `lb55Val` and `2(r+1)` calls of `airyWinV`; `qampVal` is the case `r = 0`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Calls made by `xmomentVal … r`. -/
def xmomentCalls (r : ℕ) : ℕ × ℕ := (r + 1, 2 * (r + 1))

/-- Calls made by `qampVal`. -/
def qampCalls : ℕ × ℕ := xmomentCalls 0

theorem qampCalls_eq : qampCalls = (1, 2) := rfl

/-- The Phase 1 lead has `nL` quadratic-amplitude terms. -/
def leadCalls (nL : ℕ) : ℕ × ℕ := (nL * qampCalls.1, nL * qampCalls.2)

theorem leadCalls_eq (nL : ℕ) : leadCalls nL = (nL, 2 * nL) := by
  unfold leadCalls qampCalls xmomentCalls; simp [mul_comm]

/-- Calls of a remainder with `L` levels, two terms per level, `20 N` windows per term, and at most
`C` calls (of each kind) per window. -/
def remCalls (L N : ℕ) (C : ℕ × ℕ) : ℕ × ℕ := (2 * L * (20 * N) * C.1, 2 * L * (20 * N) * C.2)

/-- Total calls of the Phase 1 value. -/
def phase1Calls (nL L N : ℕ) (C : ℕ × ℕ) : ℕ × ℕ :=
  ((leadCalls nL).1 + (remCalls L N C).1, (leadCalls nL).2 + (remCalls L N C).2)

theorem phase1Calls_le (nL L N : ℕ) (C : ℕ × ℕ) (S : ℕ) (hn : nL ≤ S) (hL : L ≤ S) (hN : N ≤ S)
    (hC1 : C.1 ≤ S) (hC2 : C.2 ≤ S) :
    (phase1Calls nL L N C).1 ≤ S + 40 * S ^ 4 ∧ (phase1Calls nL L N C).2 ≤ 2 * S + 40 * S ^ 4 := by
  unfold phase1Calls remCalls
  rw [leadCalls_eq]
  have h4 : ∀ a b c d : ℕ, a ≤ S → b ≤ S → c ≤ S → d ≤ S → 2 * a * (20 * b) * c ≤ 40 * S ^ 3 := by
    intro a b c d ha hb hc _
    calc 2 * a * (20 * b) * c = 40 * (a * b * c) := by ring
      _ ≤ 40 * (S * S * S) := by gcongr
      _ = 40 * S ^ 3 := by ring
  have e1 := h4 L N C.1 0 hL hN hC1 (Nat.zero_le _)
  have e2 := h4 L N C.2 0 hL hN hC2 (Nat.zero_le _)
  have s3 : S ^ 3 ≤ S ^ 4 ∨ S = 0 := by
    rcases Nat.eq_zero_or_pos S with h | h
    · exact Or.inr h
    · exact Or.inl (Nat.pow_le_pow_right h (by norm_num))
  rcases s3 with s3 | s0
  · constructor <;> simp only [] <;> nlinarith
  · subst s0; simp at *; omega

end ThreeTen
end DirichletDivisor
