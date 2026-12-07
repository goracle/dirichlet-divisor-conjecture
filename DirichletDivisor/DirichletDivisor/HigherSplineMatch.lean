import DirichletDivisor.HigherSplineMain

set_option linter.style.whitespace false

namespace DirichletDivisor

/-! ## Goal A: the moment `M_{s+1}` and the zero mode

`altSum s r = s! * S(r, s)` (Stirling numbers of the second kind) for `s ≤ r`, obtained from
Mathlib's `Nat.pow_eq_sum_stirlingSecond_mul_descFactorial` and Newton's forward-difference
formula.  Specializing at `r = s + 2` gives the new ingredient `altSum s (s+2)`. -/

/-- `∑_j (-1)^(s-j) C(s,j) C(j,m) = [s = m]` (the `s`-th forward difference of `C(·,m)` at `0`). -/
theorem altChoose (s m : ℕ) :
    ∑ j ∈ Finset.range (s + 1), (-1 : ℚ) ^ (s - j) * (s.choose j : ℚ) * (j.choose m : ℚ)
      = if s = m then 1 else 0 := by
  have h1 := fwdDiff_iter_eq_sum_shift (1 : ℕ) (fun x : ℕ => (x.choose m : ℚ)) s 0
  have h2 := fwdDiff_iter_choose_zero (R := ℚ) m s
  rw [h2] at h1
  refine Eq.trans ?_ h1.symm
  refine Finset.sum_congr rfl (fun k _ => ?_)
  simp [zsmul_eq_mul] <;> ring

theorem altSum_eq_factorial_stirling (s r : ℕ) (hsr : s ≤ r) :
    altSum s r = (Nat.factorial s : ℚ) * (Nat.stirlingSecond r s : ℚ) := by
  have hpow : ∀ j : ℕ, (j : ℚ) ^ r
      = ∑ m ∈ Finset.range (r + 1),
          (Nat.stirlingSecond r m : ℚ) * ((Nat.factorial m : ℚ) * (j.choose m : ℚ)) := by
    intro j
    have h := Nat.pow_eq_sum_stirlingSecond_mul_descFactorial j r
    simp_rw [Nat.descFactorial_eq_factorial_mul_choose] at h
    exact_mod_cast h
  have hsw : ∑ j ∈ Finset.range (s + 1), (-1 : ℚ) ^ (s - j) * (s.choose j : ℚ) * (j : ℚ) ^ r
      = ∑ m ∈ Finset.range (r + 1), (Nat.stirlingSecond r m : ℚ) * (Nat.factorial m : ℚ) *
          ∑ j ∈ Finset.range (s + 1),
            (-1 : ℚ) ^ (s - j) * (s.choose j : ℚ) * (j.choose m : ℚ) := by
    simp_rw [hpow, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl (fun _ _ => Finset.sum_congr rfl (fun _ _ => by ring))
  unfold altSum
  rw [hsw, Finset.sum_eq_single s]
  · rw [altChoose, if_pos rfl]
    ring
  · intro m _ hm
    rw [altChoose, if_neg (fun h => hm h.symm)]
    ring
  · intro hs
    exact absurd (Finset.mem_range.mpr (by omega)) hs

/-- `S(n+2, n) = n(n+1)(n+2)(3n+1)/24 = C(n+2,3) + 3 C(n+2,4)`. -/
theorem stirlingSecond_add_two_cast (n : ℕ) :
    (Nat.stirlingSecond (n + 2) n : ℚ)
      = (n : ℚ) * ((n : ℚ) + 1) * ((n : ℚ) + 2) * (3 * (n : ℚ) + 1) / 24 := by
  induction n with
  | zero =>
    have h0 : Nat.stirlingSecond (0 + 2) 0 = 0 := rfl
    rw [h0]
    simp
  | succ n ih =>
    have e1 : Nat.stirlingSecond (n + 1 + 2) (n + 1)
        = (n + 1) * Nat.stirlingSecond (n + 2) (n + 1) + Nat.stirlingSecond (n + 2) n :=
      Nat.stirlingSecond_succ_succ (n + 2) n
    have h3 : Nat.stirlingSecond (n + 2) (n + 1) = (n + 2).choose 2 :=
      Nat.stirlingSecond_succ_self_left (n + 1)
    have e2 : (Nat.stirlingSecond (n + 2) (n + 1) : ℚ) = ((n : ℚ) + 2) * ((n : ℚ) + 1) / 2 := by
      rw [h3]
      exact choose_two_cast n
    rw [e1]
    push_cast
    rw [e2, ih]
    ring

/-- The new ingredient: `altSum s (s+2) = s! · s(s+1)(s+2)(3s+1)/24` (all `s`). -/
theorem altSum_add_two (s : ℕ) :
    altSum s (s + 2)
      = (Nat.factorial s : ℚ) *
        ((s : ℚ) * ((s : ℚ) + 1) * ((s : ℚ) + 2) * (3 * (s : ℚ) + 1) / 24) := by
  rw [altSum_eq_factorial_stirling s (s + 2) (by omega), stirlingSecond_add_two_cast]

/-- `M_{s+1} = ∑_j c_j j^(s+1)` for `s = n + 1`. -/
theorem splineMoment_succ_add_two (n : ℕ) :
    splineMoment (n + 1) (n + 2)
      = -((Nat.factorial (n + 2) : ℚ) * ((n : ℚ) * (3 * (n : ℚ) + 5)) / 24) := by
  have hn1 : ((n : ℚ) + 1) ≠ 0 := by positivity
  have hA1 : altSum (n + 1) (n + 2)
      = (Nat.factorial (n + 1) : ℚ) * (((n + 1 : ℕ) : ℚ) * (((n + 1 : ℕ) : ℚ) + 1) / 2) :=
    altSum_succ (n + 1)
  have hA2 : altSum (n + 1) (n + 2 + 1)
      = (Nat.factorial (n + 1) : ℚ) * (Nat.stirlingSecond (n + 1 + 2) (n + 1) : ℚ) :=
    altSum_eq_factorial_stirling (n + 1) (n + 2 + 1) (by omega)
  unfold splineMoment
  rw [higherSplineCoeff_moment_eq, hA1, hA2, stirlingSecond_add_two_cast (n + 1),
    fact_cast_succ2 n, fact_cast_succ n]
  push_cast
  first
    | (field_simp; done)
    | (field_simp; ring)

/-- Closed form of the zero mode: `-n(3n+5)h²/24`. -/
theorem splineZeroMode_eq (n h : ℕ) :
    splineZeroMode n h = -((n : ℚ) * (3 * (n : ℚ) + 5) * (h : ℚ) ^ 2 / 24) := by
  have hF : (Nat.factorial (n + 2) : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero _)
  unfold splineZeroMode
  rw [splineMoment_succ_add_two]
  first
    | (field_simp; done)
    | (field_simp; ring)

/-! ## Goal B: the reciprocal Bernoulli block -/

/-- Harmonic prefix `H_A = ∑_{x=1}^A 1/x`, with the same `Finset.Icc 1 A` convention. -/
def splineHarmonic (A : ℕ) : ℚ := ∑ x ∈ Finset.Icc 1 A, 1 / (x : ℚ)

/-- `𝓑_A(T) = -(1/2) ∑_{x ≤ A} x B₂({T/x})`, with `{T/x} = (T % x)/x`. -/
def reciprocalBernoulliBlock (T A : ℕ) : ℚ :=
  -(1 / 2) * ∑ x ∈ Finset.Icc 1 A, (x : ℚ) * bernoulli2 (((T % x : ℕ) : ℚ) / (x : ℚ))

theorem reciprocalBernoulliBlock_eq (T A : ℕ) :
    reciprocalBernoulliBlock T A
      = (partialRiesz T A : ℚ) - (T : ℚ) ^ 2 / 2 * splineHarmonic A
        + (T : ℚ) * (A : ℚ) / 2 - (A : ℚ) * ((A : ℚ) + 1) / 24 := by
  unfold reciprocalBernoulliBlock splineHarmonic
  rw [sum_x_bernoulli2_frac]
  ring

/-! ## Goal C: the signed matching theorem (§54.10–54.11, local same-cutoff only) -/

theorem splineQ_signed_reciprocal_match (n h T A : ℕ) (hh : 0 < h) :
    -splineQ (n + 1) h T A
      = reciprocalBernoulliBlock T A
        + (n : ℚ) * (3 * (n : ℚ) + 5) * (h : ℚ) ^ 2 / 24 * splineHarmonic A
        - splineBernS n h T A := by
  have hI := spline_partial_riesz_identity n h T A hh
  have hB := reciprocalBernoulliBlock_eq T A
  rw [splineZeroMode_eq] at hI
  unfold splineHarmonic at hB ⊢
  linear_combination (-1 : ℚ) * hI - hB

theorem splineQ_signed_expanded (n h T A : ℕ) (hh : 0 < h) :
    -splineQ (n + 1) h T A
      = (partialRiesz T A : ℚ) - (T : ℚ) ^ 2 / 2 * splineHarmonic A
        + (T : ℚ) * (A : ℚ) / 2 - (A : ℚ) * ((A : ℚ) + 1) / 24
        + (n : ℚ) * (3 * (n : ℚ) + 5) * (h : ℚ) ^ 2 / 24 * splineHarmonic A
        - splineBernS n h T A := by
  rw [splineQ_signed_reciprocal_match n h T A hh, reciprocalBernoulliBlock_eq]

end DirichletDivisor
