import DirichletDivisor.HigherSplineRiesz

set_option linter.style.whitespace false

namespace DirichletDivisor

/-! ## Part IV (completion): exact Faulhaber / Bernoulli evaluation of column power sums

All statements are exact rational identities.  The only external input is
Mathlib's `Polynomial.bernoulli_eval_one_add`:
`B_n(1 + x) = B_n(x) + n x^(n-1)`. -/

/-- One-step telescoping identity:
`(s+1) (a - x z)^s = x^s (B_{s+1}(a/x - (z-1)) - B_{s+1}(a/x - z))`. -/
theorem bernoulli_column_step (s x : ℕ) (hx : 0 < x) (a z : ℚ) :
    ((s : ℚ) + 1) * (a - (x : ℚ) * z) ^ s
      = (x : ℚ) ^ s *
        ((Polynomial.bernoulli (s + 1)).eval (a / (x : ℚ) - (z - 1))
          - (Polynomial.bernoulli (s + 1)).eval (a / (x : ℚ) - z)) := by
  have hxq : (x : ℚ) ≠ 0 := by exact_mod_cast hx.ne'
  have hu : a - (x : ℚ) * z = (x : ℚ) * (a / (x : ℚ) - z) := by
    first
      | (field_simp; done)
      | (field_simp; ring)
  have e : a / (x : ℚ) - (z - 1) = 1 + (a / (x : ℚ) - z) := by ring
  have h := Polynomial.bernoulli_eval_one_add (s + 1) (a / (x : ℚ) - z)
  simp only [Nat.add_sub_cancel] at h
  push_cast at h
  rw [hu, mul_pow, e, h]
  ring

/-- Power sum over a block `A < y ≤ A + k` of the arithmetic progression `a - x y`,
in closed Bernoulli form. -/
theorem bernoulli_column_sum_Icc (s x A k : ℕ) (hx : 0 < x) (a : ℚ) :
    ((s : ℚ) + 1) * ∑ y ∈ Finset.Icc (A + 1) (A + k), (a - (x : ℚ) * (y : ℚ)) ^ s
      = (x : ℚ) ^ s *
        ((Polynomial.bernoulli (s + 1)).eval (a / (x : ℚ) - ((A : ℕ) : ℚ))
          - (Polynomial.bernoulli (s + 1)).eval (a / (x : ℚ) - ((A + k : ℕ) : ℚ))) := by
  induction k with
  | zero =>
    have h0 : Finset.Icc (A + 1) (A + 0) = ∅ := Finset.Icc_eq_empty (by omega)
    rw [h0]
    simp
  | succ k ih =>
    rw [show A + (k + 1) = (A + k) + 1 from by omega,
      Finset.sum_Icc_succ_top (by omega), mul_add, ih]
    have hs := bernoulli_column_step s x hx a (((A + k + 1 : ℕ)) : ℚ)
    have e : (((A + k + 1 : ℕ)) : ℚ) - 1 = ((A + k : ℕ) : ℚ) := by push_cast; ring
    rw [hs, e]
    ring

/-- Same, for a block `A < y ≤ B` with `A ≤ B`. -/
theorem bernoulli_column_sum_Icc_of_le (s x A B : ℕ) (hx : 0 < x) (hAB : A ≤ B) (a : ℚ) :
    ((s : ℚ) + 1) * ∑ y ∈ Finset.Icc (A + 1) B, (a - (x : ℚ) * (y : ℚ)) ^ s
      = (x : ℚ) ^ s *
        ((Polynomial.bernoulli (s + 1)).eval (a / (x : ℚ) - (A : ℚ))
          - (Polynomial.bernoulli (s + 1)).eval (a / (x : ℚ) - (B : ℚ))) := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hAB
  exact bernoulli_column_sum_Icc s x A k hx a

/-- Exact Faulhaber evaluation of the spline weight summed over one transition-band column:
for the quotient interval `⌊(T+jh)/x⌋ < y ≤ ⌊(T+(j+1)h)/x⌋`,
`∑_y Φ(T - xy) = (x^s / ((s+1) s! h^(s-1))) ∑_{ℓ=j+1}^s c_ℓ
   (B_{s+1}((ℓh+T)/x - ⌊(T+jh)/x⌋) - B_{s+1}((ℓh+T)/x - ⌊(T+(j+1)h)/x⌋))`. -/
theorem splineWeight_column_band_bernoulli (s h T x j : ℕ) (hs : 1 ≤ s) (hh : 0 < h)
    (hx : 0 < x) :
    ∑ y ∈ Finset.Icc ((T + j * h) / x + 1) ((T + (j + 1) * h) / x),
        splineWeight s h T ((x : ℤ) * (y : ℤ))
      = (x : ℚ) ^ s / (((s : ℚ) + 1) * higherSplineNorm s h) *
        ∑ l ∈ Finset.Ico (j + 1) (s + 1), higherSplineCoeff s l *
          ((Polynomial.bernoulli (s + 1)).eval
              (((l : ℚ) * (h : ℚ) + (T : ℚ)) / (x : ℚ) - (((T + j * h) / x : ℕ) : ℚ))
            - (Polynomial.bernoulli (s + 1)).eval
              (((l : ℚ) * (h : ℚ) + (T : ℚ)) / (x : ℚ)
                - (((T + (j + 1) * h) / x : ℕ) : ℚ))) := by
  have hAB : (T + j * h) / x ≤ (T + (j + 1) * h) / x := by
    apply Nat.div_le_div_right
    have := Nat.mul_le_mul_right h (Nat.le_add_right j 1)
    omega
  have hs1 : ((s : ℚ) + 1) ≠ 0 := by positivity
  have hn : higherSplineNorm s h ≠ 0 := higherSplineNorm_ne_zero s h hh
  rw [splineWeight_column_band_sum s h T x j hs hx]
  have hS : ∀ l ∈ Finset.Ico (j + 1) (s + 1),
      higherSplineCoeff s l *
        ∑ y ∈ Finset.Icc ((T + j * h) / x + 1) ((T + (j + 1) * h) / x),
          (((l : ℚ) * (h : ℚ) + (T : ℚ)) - (x : ℚ) * (y : ℚ)) ^ s
      = (x : ℚ) ^ s / ((s : ℚ) + 1) *
        (higherSplineCoeff s l *
          ((Polynomial.bernoulli (s + 1)).eval
              (((l : ℚ) * (h : ℚ) + (T : ℚ)) / (x : ℚ) - (((T + j * h) / x : ℕ) : ℚ))
            - (Polynomial.bernoulli (s + 1)).eval
              (((l : ℚ) * (h : ℚ) + (T : ℚ)) / (x : ℚ)
                - (((T + (j + 1) * h) / x : ℕ) : ℚ)))) := by
    intro l _
    have key := bernoulli_column_sum_Icc_of_le s x ((T + j * h) / x)
      ((T + (j + 1) * h) / x) hx hAB (((l : ℚ) * (h : ℚ) + (T : ℚ)))
    have hsum : ∑ y ∈ Finset.Icc ((T + j * h) / x + 1) ((T + (j + 1) * h) / x),
          (((l : ℚ) * (h : ℚ) + (T : ℚ)) - (x : ℚ) * (y : ℚ)) ^ s
        = (x : ℚ) ^ s / ((s : ℚ) + 1) *
          ((Polynomial.bernoulli (s + 1)).eval
              (((l : ℚ) * (h : ℚ) + (T : ℚ)) / (x : ℚ) - (((T + j * h) / x : ℕ) : ℚ))
            - (Polynomial.bernoulli (s + 1)).eval
              (((l : ℚ) * (h : ℚ) + (T : ℚ)) / (x : ℚ)
                - (((T + (j + 1) * h) / x : ℕ) : ℚ))) := by
      rw [div_mul_eq_mul_div, eq_div_iff hs1, mul_comm]
      exact key
    rw [hsum]
    ring
  have hfin : ∀ X S : ℚ, X / ((s : ℚ) + 1) * S / higherSplineNorm s h
      = X / (((s : ℚ) + 1) * higherSplineNorm s h) * S := by
    intro X S
    first
      | (field_simp; done)
      | (field_simp; ring)
  rw [Finset.sum_congr rfl hS, ← Finset.mul_sum]
  exact hfin _ _
