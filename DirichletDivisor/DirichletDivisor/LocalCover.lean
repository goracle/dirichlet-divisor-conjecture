import DirichletDivisor.LocalStage

set_option linter.style.whitespace false

namespace DirichletDivisor

/-- The concrete window `[locLo n, locLo n + locLen n)` contains every integer `k` with
`|k - N| ≤ H + 2`, where `N = n + 1` and `H = N^{9/28}` (the window the note's exact local
correction needs). -/
theorem window_cover (n k : ℕ)
    (hk : |(k : ℝ) - ((n : ℝ) + 1)| ≤ ((n : ℝ) + 1) ^ (9 / 28 : ℝ) + 2) :
    locLo n ≤ k ∧ k < locLo n + locLen n := by
  obtain ⟨hk1, hk2⟩ := abs_le.mp hk
  have hH : ((n : ℝ) + 1) ^ (9 / 28 : ℝ) ≤ (Hn n : ℝ) := Nat.le_ceil _
  have hlen : (locLen n : ℝ) = 2 * (Hn n : ℝ) + 5 := by
    unfold locLen
    push_cast
    ring
  by_cases hc : Hn n + 2 ≤ n + 1
  · have e : (locLo n : ℝ) = (n : ℝ) + 1 - ((Hn n : ℝ) + 2) := by
      unfold locLo
      rw [Nat.cast_sub hc]
      push_cast
      ring
    constructor
    · have h1 : (locLo n : ℝ) ≤ k := by
        rw [e]
        linarith
      exact_mod_cast h1
    · have h2 : (k : ℝ) < (locLo n : ℝ) + (locLen n : ℝ) := by
        rw [e, hlen]
        linarith
      exact_mod_cast h2
  · have h0 : locLo n = 0 := by
      unfold locLo
      omega
    have hc' : (n : ℝ) + 1 ≤ (Hn n : ℝ) + 1 := by
      have h3 : n + 1 ≤ Hn n + 1 := by omega
      exact_mod_cast h3
    rw [h0]
    refine ⟨Nat.zero_le _, ?_⟩
    have h4 : (k : ℝ) < ((0 + locLen n : ℕ) : ℝ) := by
      push_cast
      rw [hlen]
      linarith
    exact_mod_cast h4

end DirichletDivisor
