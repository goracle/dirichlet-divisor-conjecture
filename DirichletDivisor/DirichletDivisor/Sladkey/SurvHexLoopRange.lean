import DirichletDivisor.Sladkey.SurvHexAllRoots

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- The square-root quotient is antitone in its positive index denominator. -/
theorem sqrt_div_antitone_index (n s₁ s₂ : ℕ) (h : s₁ ≤ s₂) :
    Nat.sqrt (n / (s₂ + 1)) ≤ Nat.sqrt (n / (s₁ + 1)) := by
  apply Nat.sqrt_le_sqrt
  apply (Nat.le_div_iff_mul_le (by omega : 0 < s₁ + 1)).2
  calc
    (n / (s₂ + 1)) * (s₁ + 1)
        ≤ (n / (s₂ + 1)) * (s₂ + 1) :=
          Nat.mul_le_mul_left _ (Nat.add_le_add_right h 1)
    _ ≤ n := Nat.div_mul_le_self n (s₂ + 1)

/-- For `n ≥ 9` and every index at least one, the upper stop test `x₄ ≥ x_max` is impossible. -/
theorem rootCandidate_lt_xmax (n s : ℕ) (hn : 9 ≤ n) (hs : 1 ≤ s) :
    Nat.sqrt (n / (s + 1)) < Nat.sqrt n := by
  have hden : 2 ≤ s + 1 := by omega
  have hqmul : (n / (s + 1)) * 2 ≤ n := by
    calc
      (n / (s + 1)) * 2 ≤ (n / (s + 1)) * (s + 1) :=
        Nat.mul_le_mul_left _ hden
      _ ≤ n := Nat.div_mul_le_self n (s + 1)
  have hr3 : 3 ≤ Nat.sqrt n := by
    apply Nat.le_sqrt.2
    nlinarith
  have hrmul : 3 * Nat.sqrt n ≤ Nat.sqrt n * Nat.sqrt n := by
    exact Nat.mul_le_mul_right (Nat.sqrt n) hr3
  have hbound : n < (Nat.sqrt n + 1) * (Nat.sqrt n + 1) :=
    Nat.lt_succ_sqrt n
  have htwice : (Nat.sqrt n + 1) * (Nat.sqrt n + 1) ≤
      2 * (Nat.sqrt n * Nat.sqrt n) := by
    nlinarith
  have hlarge : n < 2 * (Nat.sqrt n * Nat.sqrt n) :=
    lt_of_lt_of_le hbound htwice
  have hquot : n / (s + 1) < Nat.sqrt n * Nat.sqrt n := by
    omega
  exact Nat.sqrt_lt.2 hquot

/--
If the top-level loop stops after emitting root `R`, its next candidate is
`R+1`, and the failed lower-cutoff test forces every earlier candidate up to
`X` to have been emitted, provided the `X`-candidate is still above the cutoff.

The disjunction is exactly the code's stop test at `a₁ = R+2`.  The second
branch is ruled out by `rootCandidate_lt_xmax`.
-/
theorem rootLoop_prefix_of_stop
    (n xmin R X : ℕ)
    (hn : 9 ≤ n)
    (hstop : Nat.sqrt (n / (R + 2)) ≤ xmin ∨
      Nat.sqrt (n / (R + 2)) ≥ Nat.sqrt n)
    (hXcut : xmin < Nat.sqrt (n / (X + 1))) :
    X ≤ R := by
  have hupper : Nat.sqrt (n / (R + 2)) < Nat.sqrt n := by
    simpa [Nat.add_assoc] using rootCandidate_lt_xmax n (R + 1) hn (by omega)
  have hstop' : Nat.sqrt (n / (R + 2)) ≤ xmin := by
    rcases hstop with h | h
    · exact h
    · omega
  by_contra hXR
  have hRX : R + 2 ≤ X + 1 := by omega
  have hdiv : n / (X + 1) ≤ n / (R + 2) := by
    apply (Nat.le_div_iff_mul_le (by omega : 0 < R + 2)).2
    calc
      (n / (X + 1)) * (R + 2)
          ≤ (n / (X + 1)) * (X + 1) :=
            Nat.mul_le_mul_left _ hRX
      _ ≤ n := Nat.div_mul_le_self n (X + 1)
  have hroot : Nat.sqrt (n / (X + 1)) ≤ Nat.sqrt (n / (R + 2)) :=
    Nat.sqrt_le_sqrt hdiv
  omega


/--
The small lower-bound scale forces the next root candidate to remain above
any cutoff `xmin ≤ 2t`.  This is the simple quantitative part of the loop
coverage argument; the remaining code-specific input is the actual bound on
`xmin` and the terminal stop test.
-/
theorem rootCut_of_smallScale
    (n X xmin : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (ht : 0 < t)
    (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXsmall : (X : ℝ) ≤ (9 : ℝ) / 10000000 * t)
    (hxmin : (xmin : ℝ) ≤ 2 * t) :
    xmin < Nat.sqrt (n / (X + 1)) := by
  have ht800 : 800 ≤ t :=
    (hex_scale_thresholds n X t hn ht hXt2 hXsmall).1
  have ht3ge : 800 * t ^ 2 ≤ t ^ 3 := by
    have hmul := mul_nonneg (sub_nonneg.mpr ht800) (sq_nonneg t)
    nlinarith [hmul]
  have hcap :
      (2 * t + 1) ^ 2 * ((9 : ℝ) / 10000000 * t + 1) < t ^ 3 := by
    nlinarith [ht3ge]
  have hXplus : (X : ℝ) + 1 ≤ (9 : ℝ) / 10000000 * t + 1 := by
    linarith
  have hprodX :
      (2 * t + 1) ^ 2 * ((X : ℝ) + 1) < t ^ 3 := by
    calc
      (2 * t + 1) ^ 2 * ((X : ℝ) + 1)
          ≤ (2 * t + 1) ^ 2 * ((9 : ℝ) / 10000000 * t + 1) :=
            mul_le_mul_of_nonneg_left hXplus (sq_nonneg (2 * t + 1))
      _ < t ^ 3 := hcap
  have hminPlus : (xmin : ℝ) + 1 ≤ 2 * t + 1 := by
    linarith
  have hminSq : ((xmin : ℝ) + 1) ^ 2 ≤ (2 * t + 1) ^ 2 := by
    nlinarith
  have hfinalR : ((xmin : ℝ) + 1) ^ 2 * ((X : ℝ) + 1) < (n : ℝ) := by
    calc
      ((xmin : ℝ) + 1) ^ 2 * ((X : ℝ) + 1)
          ≤ (2 * t + 1) ^ 2 * ((X : ℝ) + 1) :=
            mul_le_mul_of_nonneg_right hminSq (by positivity)
      _ < t ^ 3 := hprodX
      _ = (n : ℝ) := hn.symm
  have hfinalN : (xmin + 1) ^ 2 * (X + 1) < n := by
    exact_mod_cast hfinalR
  have hdiv : (xmin + 1) ^ 2 ≤ n / (X + 1) := by
    apply (Nat.le_div_iff_mul_le (by omega : 0 < X + 1)).2
    exact hfinalN.le
  have hroot : xmin + 1 ≤ Nat.sqrt (n / (X + 1)) := Nat.le_sqrt'.2 hdiv
  omega

/-- The actual loop's first failed candidate supplies the range bound. -/
theorem rootLoop_range_bound_of_smallScale
    (n X xmin R : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (ht : 0 < t)
    (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXsmall : (X : ℝ) ≤ (9 : ℝ) / 10000000 * t)
    (hxmin : (xmin : ℝ) ≤ 2 * t)
    (hstop : Nat.sqrt (n / (R + 2)) ≤ xmin ∨
      Nat.sqrt (n / (R + 2)) ≥ Nat.sqrt n) :
    X ≤ R := by
  have ht800 : 800 ≤ t :=
    (hex_scale_thresholds n X t hn ht hXt2 hXsmall).1
  have hn9 : 9 ≤ n := by
    have htSq : (800 : ℝ) ^ 2 ≤ t ^ 2 := by
      have hmul := mul_nonneg (sub_nonneg.mpr ht800)
        (add_nonneg (le_of_lt ht) (by norm_num : (0 : ℝ) ≤ 800))
      nlinarith [hmul]
    have hcube : (800 : ℝ) ^ 3 ≤ t ^ 3 := by
      calc
        (800 : ℝ) ^ 3 = (800 : ℝ) ^ 2 * 800 := by ring
        _ ≤ t ^ 2 * 800 :=
          mul_le_mul_of_nonneg_right htSq (by positivity)
        _ ≤ t ^ 2 * t :=
          mul_le_mul_of_nonneg_left ht800 (sq_nonneg t)
        _ = t ^ 3 := by ring
    have h9 : (9 : ℝ) ≤ t ^ 3 := by
      have hconst : (9 : ℝ) ≤ (800 : ℝ) ^ 3 := by norm_num
      exact le_trans hconst hcube
    rw [← hn] at h9
    exact_mod_cast h9
  have hXcut := rootCut_of_smallScale n X xmin t hn ht hXt2 hXsmall hxmin
  exact rootLoop_prefix_of_stop n xmin R X hn9 hstop hXcut

/-- Every candidate through index `X` passes both strict loop bounds. -/
theorem rootLoop_candidate_pass
    (n xmin s X : ℕ)
    (hn : 9 ≤ n)
    (hs : 1 ≤ s)
    (hsX : s ≤ X)
    (hXcut : xmin < Nat.sqrt (n / (X + 1))) :
    xmin < Nat.sqrt (n / (s + 1)) ∧ Nat.sqrt (n / (s + 1)) < Nat.sqrt n := by
  have hmono := sqrt_div_antitone_index n s X hsX
  have hlow : xmin < Nat.sqrt (n / (s + 1)) := lt_of_lt_of_le hXcut hmono
  exact ⟨hlow, rootCandidate_lt_xmax n s hn hs⟩

/--
The exact range premise needed by `sladkey_total_theta_root_surv_hex_Icc`,
now derived from the top-level loop's first failed candidate.
-/
theorem rootLoop_range_bound
    (n xmin R X : ℕ)
    (hn : 9 ≤ n)
    (hstop : Nat.sqrt (n / (R + 2)) ≤ xmin ∨
      Nat.sqrt (n / (R + 2)) ≥ Nat.sqrt n)
    (hXcut : xmin < Nat.sqrt (n / (X + 1))) :
    X ≤ R :=
  rootLoop_prefix_of_stop n xmin R X hn hstop hXcut

end Sladkey
end DirichletDivisor
