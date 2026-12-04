import DirichletDivisor.Sladkey.SurvHexSeparation
import DirichletDivisor.Sladkey.RootSpan

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
The small-index separation estimate, together with the exact square bounds
for the two adjacent square-root floors.  This packages precisely the inputs
needed by `rootGap_of_floor_dominance`; no new root estimate is assumed.
-/
theorem rootFloorBounds_of_small
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hs : 1 ≤ s)
    (hsSmall : (s : ℝ) ≤ (9 : ℝ) / 10000000 * t) :
    s * Nat.sqrt (n / s) * Nat.sqrt (n / s) ≤ n ∧
      n < (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) *
        (Nat.sqrt (n / (s + 1)) + 1) ∧
      Nat.sqrt (n / (s + 1)) + 1 < Nat.sqrt (n / s) ∧
      Nat.sqrt (n / s) <
        s * (Nat.sqrt (n / s) - (Nat.sqrt (n / (s + 1)) + 1)) *
          (Nat.sqrt (n / s) - (Nat.sqrt (n / (s + 1)) + 1)) := by
  have hSqLo :
      s * Nat.sqrt (n / s) * Nat.sqrt (n / s) ≤ n := by
    calc
      s * Nat.sqrt (n / s) * Nat.sqrt (n / s) =
          Nat.sqrt (n / s) * Nat.sqrt (n / s) * s := by ac_rfl
      _ ≤ n :=
        le_trans
          (Nat.mul_le_mul_right s (Nat.sqrt_le (n / s)))
          (Nat.div_mul_le_self n s)
  let x5 : ℕ := Nat.sqrt (n / (s + 1)) + 1
  have hroot5 : n / (s + 1) < x5 * x5 := by
    dsimp [x5]
    exact Nat.lt_succ_sqrt (n / (s + 1))
  have hquot5 : n / (s + 1) + 1 ≤ x5 * x5 :=
    Nat.succ_le_of_lt hroot5
  have hdiv : n < (s + 1) * (n / (s + 1) + 1) :=
    Nat.lt_mul_div_succ n (Nat.succ_pos s)
  have hSqHi : n < (s + 1) * x5 * x5 := by
    calc
      n < (s + 1) * (n / (s + 1) + 1) := hdiv
      _ ≤ (s + 1) * (x5 * x5) := Nat.mul_le_mul_left (s + 1) hquot5
      _ = (s + 1) * x5 * x5 := by ac_rfl
  have hDom := rootFloorDominance_of_small n s t hn ht hs hsSmall
  rcases hDom with ⟨hsep, hdominance⟩
  refine ⟨hSqLo, ?_, ?_, ?_⟩
  · simpa [x5, Nat.mul_assoc] using hSqHi
  · exact hsep
  · exact hdominance



/-- The floor-bound package in the wider s ≤ t/4000 window. -/
theorem rootFloorBounds_of_small_wide
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hs : 1 ≤ s)
    (hsSmall : (s : ℝ) ≤ t / 4000) :
    s * Nat.sqrt (n / s) * Nat.sqrt (n / s) ≤ n ∧
      n < (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) *
        (Nat.sqrt (n / (s + 1)) + 1) ∧
      Nat.sqrt (n / (s + 1)) + 1 < Nat.sqrt (n / s) ∧
      Nat.sqrt (n / s) <
        s * (Nat.sqrt (n / s) - (Nat.sqrt (n / (s + 1)) + 1)) *
          (Nat.sqrt (n / s) - (Nat.sqrt (n / (s + 1)) + 1)) := by
  have hSqLo :
      s * Nat.sqrt (n / s) * Nat.sqrt (n / s) ≤ n := by
    calc
      s * Nat.sqrt (n / s) * Nat.sqrt (n / s) =
          Nat.sqrt (n / s) * Nat.sqrt (n / s) * s := by ac_rfl
      _ ≤ n :=
        le_trans
          (Nat.mul_le_mul_right s (Nat.sqrt_le (n / s)))
          (Nat.div_mul_le_self n s)
  let x5 : ℕ := Nat.sqrt (n / (s + 1)) + 1
  have hroot5 : n / (s + 1) < x5 * x5 := by
    dsimp [x5]
    exact Nat.lt_succ_sqrt (n / (s + 1))
  have hquot5 : n / (s + 1) + 1 ≤ x5 * x5 :=
    Nat.succ_le_of_lt hroot5
  have hdiv : n < (s + 1) * (n / (s + 1) + 1) :=
    Nat.lt_mul_div_succ n (Nat.succ_pos s)
  have hSqHi : n < (s + 1) * x5 * x5 := by
    calc
      n < (s + 1) * (n / (s + 1) + 1) := hdiv
      _ ≤ (s + 1) * (x5 * x5) := Nat.mul_le_mul_left (s + 1) hquot5
      _ = (s + 1) * x5 * x5 := by ac_rfl
  have hDom :=
    rootFloorDominance_of_small_wide n s t hn ht hs hsSmall
  rcases hDom with ⟨hsep, hdominance⟩
  refine ⟨hSqLo, ?_, ?_, ?_⟩
  · simpa [x5, Nat.mul_assoc] using hSqHi
  · exact hsep
  · exact hdominance

end Sladkey
end DirichletDivisor
