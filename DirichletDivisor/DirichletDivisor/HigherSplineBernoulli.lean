import DirichletDivisor.HigherSplineFaulhaber

set_option linter.style.whitespace false

namespace DirichletDivisor

/-! ## Part VI (stage 1): shifted coefficient power sums and the Bernoulli polynomial part

Throughout `s = n + 1`.  `splineShiftSum n h p u = ∑_j c_j (u + j h)^p`. -/

/-- `M_r = ∑_j c_j j^r`. -/
def splineMoment (s r : ℕ) : ℚ :=
  ∑ j ∈ Finset.range (s + 1), higherSplineCoeff s j * (j : ℚ) ^ r

theorem splineMoment_lt (s r : ℕ) (hs : 2 ≤ s) (hr : r + 2 ≤ s) : splineMoment s r = 0 :=
  higherSplineCoeff_moment_lt s r hs hr

theorem splineMoment_pred (n : ℕ) : splineMoment (n + 1) n = (Nat.factorial n : ℚ) := by
  have h := higherSplineCoeff_moment_pred (n + 1) (by omega)
  rw [Nat.add_sub_cancel] at h
  exact h

theorem splineMoment_self (n : ℕ) : splineMoment (n + 1) (n + 1) = 0 :=
  higherSplineCoeff_moment_self (n + 1) (by omega)

/-- Binomial expansion of the shifted coefficient power sum in terms of moments. -/
theorem spline_shift_expand (s h p : ℕ) (u : ℚ) :
    ∑ j ∈ Finset.range (s + 1), higherSplineCoeff s j * (u + (j : ℚ) * (h : ℚ)) ^ p
      = ∑ r ∈ Finset.range (p + 1),
          (p.choose r : ℚ) * u ^ (p - r) * (h : ℚ) ^ r * splineMoment s r := by
  have hexp : ∀ j : ℕ, (u + (j : ℚ) * (h : ℚ)) ^ p
      = ∑ r ∈ Finset.range (p + 1),
          (j : ℚ) ^ r * ((h : ℚ) ^ r * u ^ (p - r) * (p.choose r : ℚ)) := by
    intro j
    rw [show u + (j : ℚ) * (h : ℚ) = (j : ℚ) * (h : ℚ) + u from add_comm _ _, add_pow]
    refine Finset.sum_congr rfl (fun r _ => ?_)
    ring
  calc ∑ j ∈ Finset.range (s + 1), higherSplineCoeff s j * (u + (j : ℚ) * (h : ℚ)) ^ p
      = ∑ j ∈ Finset.range (s + 1), ∑ r ∈ Finset.range (p + 1), higherSplineCoeff s j *
          ((j : ℚ) ^ r * ((h : ℚ) ^ r * u ^ (p - r) * (p.choose r : ℚ))) := by
        refine Finset.sum_congr rfl (fun j _ => ?_)
        rw [hexp j, Finset.mul_sum]
    _ = ∑ r ∈ Finset.range (p + 1), ∑ j ∈ Finset.range (s + 1), higherSplineCoeff s j *
          ((j : ℚ) ^ r * ((h : ℚ) ^ r * u ^ (p - r) * (p.choose r : ℚ))) := Finset.sum_comm
    _ = _ := by
        refine Finset.sum_congr rfl (fun r _ => ?_)
        unfold splineMoment
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        ring

theorem spline_shift_zero (s h p : ℕ) (u : ℚ) (hs : 2 ≤ s) (hp : p + 2 ≤ s) :
    ∑ j ∈ Finset.range (s + 1), higherSplineCoeff s j * (u + (j : ℚ) * (h : ℚ)) ^ p = 0 := by
  rw [spline_shift_expand]
  refine Finset.sum_eq_zero (fun r hr => ?_)
  have hr' := Finset.mem_range.mp hr
  rw [splineMoment_lt s r hs (by omega), mul_zero]

/-- Degree `s - 1`: `∑ c_j (u + jh)^(s-1) = (s-1)! h^(s-1)`, with `s = n + 1`. -/
theorem spline_shift_pred (n h : ℕ) (u : ℚ) :
    ∑ j ∈ Finset.range (n + 1 + 1), higherSplineCoeff (n + 1) j * (u + (j : ℚ) * (h : ℚ)) ^ n
      = (Nat.factorial n : ℚ) * (h : ℚ) ^ n := by
  rw [spline_shift_expand, Finset.sum_eq_single n]
  · rw [splineMoment_pred, Nat.choose_self, Nat.sub_self]
    push_cast
    ring
  · intro r hr hne
    have hr' := Finset.mem_range.mp hr
    rw [splineMoment_lt (n + 1) r (by omega) (by omega), mul_zero]
  · intro hn
    exact absurd (Finset.mem_range.mpr (by omega)) hn

/-- Degree `s`: `∑ c_j (u + jh)^s = s! h^(s-1) u` (existing theorem, reindexed). -/
theorem spline_shift_self (n h : ℕ) (u : ℚ) :
    ∑ j ∈ Finset.range (n + 1 + 1), higherSplineCoeff (n + 1) j * (u + (j : ℚ) * (h : ℚ)) ^ (n + 1)
      = (Nat.factorial (n + 1) : ℚ) * (h : ℚ) ^ n * u := by
  have := higherSplineCoeff_sum_pow (n + 1) h (by omega) u
  rw [Nat.add_sub_cancel] at this
  exact this

/-- Degree `s + 1`: the quadratic in `u` plus the new moment `M_{s+1}`. -/
theorem spline_shift_succ (n h : ℕ) (u : ℚ) :
    ∑ j ∈ Finset.range (n + 1 + 1), higherSplineCoeff (n + 1) j * (u + (j : ℚ) * (h : ℚ)) ^ (n + 2)
      = ((n + 2).choose 2 : ℚ) * (Nat.factorial n : ℚ) * (h : ℚ) ^ n * u ^ 2
        + (h : ℚ) ^ (n + 2) * splineMoment (n + 1) (n + 2) := by
  rw [spline_shift_expand, Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ]
  have hz : ∑ r ∈ Finset.range n, ((n + 2).choose r : ℚ) * u ^ (n + 2 - r) * (h : ℚ) ^ r
      * splineMoment (n + 1) r = 0 := by
    refine Finset.sum_eq_zero (fun r hr => ?_)
    have hr' := Finset.mem_range.mp hr
    rw [splineMoment_lt (n + 1) r (by omega) (by omega), mul_zero]
  rw [hz, splineMoment_self, splineMoment_pred, Nat.choose_self,
    show n + 2 - n = 2 from by omega, show n + 2 - (n + 2) = 0 from by omega,
    Nat.choose_symm_add (a := n) (b := 2)]
  push_cast
  ring

/-! ### Named wrapper -/

def splineShiftSum (n h p : ℕ) (u : ℚ) : ℚ :=
  ∑ j ∈ Finset.range (n + 1 + 1), higherSplineCoeff (n + 1) j * (u + (j : ℚ) * (h : ℚ)) ^ p

theorem splineShiftSum_zero (n h p : ℕ) (u : ℚ) (hn : 1 ≤ n) (hp : p + 2 ≤ n + 1) :
    splineShiftSum n h p u = 0 := by
  unfold splineShiftSum
  exact spline_shift_zero (n + 1) h p u (by omega) hp

theorem splineShiftSum_pred (n h : ℕ) (u : ℚ) :
    splineShiftSum n h n u = (Nat.factorial n : ℚ) * (h : ℚ) ^ n := by
  unfold splineShiftSum
  exact spline_shift_pred n h u

theorem splineShiftSum_self (n h : ℕ) (u : ℚ) :
    splineShiftSum n h (n + 1) u = (Nat.factorial (n + 1) : ℚ) * (h : ℚ) ^ n * u := by
  unfold splineShiftSum
  exact spline_shift_self n h u

theorem splineShiftSum_succ (n h : ℕ) (u : ℚ) :
    splineShiftSum n h (n + 2) u
      = ((n + 2).choose 2 : ℚ) * (Nat.factorial n : ℚ) * (h : ℚ) ^ n * u ^ 2
        + (h : ℚ) ^ (n + 2) * splineMoment (n + 1) (n + 2) := by
  unfold splineShiftSum
  exact spline_shift_succ n h u

theorem spline_div_pow (n h p : ℕ) (u x : ℚ) :
    ∑ j ∈ Finset.range (n + 1 + 1), higherSplineCoeff (n + 1) j
        * ((u + (j : ℚ) * (h : ℚ)) / x) ^ p
      = x⁻¹ ^ p * splineShiftSum n h p u := by
  unfold splineShiftSum
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  rw [div_eq_mul_inv, mul_pow]
  ring

/-! ### Bernoulli polynomial expansion -/

theorem bernoulli_eval_expand (n : ℕ) (t : ℚ) :
    (Polynomial.bernoulli n).eval t
      = ∑ i ∈ Finset.range (n + 1), (_root_.bernoulli i : ℚ) * (n.choose i : ℚ) * t ^ (n - i) := by
  rw [Polynomial.bernoulli_def, Polynomial.eval_finsetSum]
  simp_rw [Polynomial.eval_monomial]
  refine Eq.trans ?_ (Finset.sum_range_reflect
    (fun i => (_root_.bernoulli i : ℚ) * (n.choose i : ℚ) * t ^ (n - i)) (n + 1))
  refine Finset.sum_congr rfl (fun i hi => ?_)
  have hi' := Finset.mem_range.mp hi
  have e1 : n + 1 - 1 - i = n - i := by omega
  have e2 : n - (n - i) = i := by omega
  simp only [e1, e2, Nat.choose_symm (by omega : i ≤ n)]

theorem sum_range_split3 (g : ℕ → ℚ) (n : ℕ) :
    ∑ i ∈ Finset.range (n + 3), g i
      = g 0 + g 1 + g 2 + ∑ i ∈ Finset.range n, g (i + 3) := by
  induction n with
  | zero => simp [Finset.sum_range_succ]
  | succ n ih =>
    have h1 := Finset.sum_range_succ g (n + 3)
    have h2 := Finset.sum_range_succ (fun i => g (i + 3)) n
    have e : n + 1 + 3 = n + 3 + 1 := by omega
    rw [e, h1, ih, h2]
    ring

/-- `i`-th term of the Bernoulli expansion of `∑_j c_j B_{s+1}((u + jh)/x)`, `s = n + 1`. -/
def splineBernTerm (n h : ℕ) (u x : ℚ) (i : ℕ) : ℚ :=
  (_root_.bernoulli i : ℚ) * ((n + 2).choose i : ℚ) *
    (x⁻¹ ^ (n + 2 - i) * splineShiftSum n h (n + 2 - i) u)

/-- Polynomial part of the filtered Bernoulli sum, in terms of `splineShiftSum`:
`x^s ∑_j c_j B_{s+1}((T+jh)/x) = W_{s+1}/x - (s+1)/2 W_s + C(s+1,2)/6 W_{s-1} x`. -/
theorem spline_bernoulli_poly_part (n h T x : ℕ) (hx : 0 < x) :
    (x : ℚ) ^ (n + 1) * ∑ j ∈ Finset.range (n + 1 + 1), higherSplineCoeff (n + 1) j *
        (Polynomial.bernoulli (n + 2)).eval (((T : ℚ) + (j : ℚ) * (h : ℚ)) / (x : ℚ))
      = splineShiftSum n h (n + 2) (T : ℚ) / (x : ℚ)
        - ((n : ℚ) + 2) / 2 * splineShiftSum n h (n + 1) (T : ℚ)
        + ((n + 2).choose 2 : ℚ) / 6 * splineShiftSum n h n (T : ℚ) * (x : ℚ) := by
  have hxq : (x : ℚ) ≠ 0 := by exact_mod_cast hx.ne'
  have hxy : (x : ℚ) * (x : ℚ)⁻¹ = 1 := mul_inv_cancel₀ hxq
  have hp : ∀ m : ℕ, (x : ℚ) ^ m * ((x : ℚ)⁻¹) ^ m = 1 := fun m => by
    rw [← mul_pow, hxy, one_pow]
  have e2 : (x : ℚ) ^ (n + 1) * ((x : ℚ)⁻¹) ^ (n + 2) = (x : ℚ)⁻¹ := by
    linear_combination ((x : ℚ)⁻¹) * hp (n + 1)
  have e1 : (x : ℚ) ^ (n + 1) * ((x : ℚ)⁻¹) ^ (n + 1) = 1 := hp (n + 1)
  have e0 : (x : ℚ) ^ (n + 1) * ((x : ℚ)⁻¹) ^ n = (x : ℚ) := by
    linear_combination (x : ℚ) * hp n
  have hA : ∑ j ∈ Finset.range (n + 1 + 1), higherSplineCoeff (n + 1) j *
        (Polynomial.bernoulli (n + 2)).eval (((T : ℚ) + (j : ℚ) * (h : ℚ)) / (x : ℚ))
      = ∑ i ∈ Finset.range (n + 2 + 1), splineBernTerm n h (T : ℚ) (x : ℚ) i := by
    calc _ = ∑ j ∈ Finset.range (n + 1 + 1), ∑ i ∈ Finset.range (n + 2 + 1),
            higherSplineCoeff (n + 1) j *
              ((_root_.bernoulli i : ℚ) * ((n + 2).choose i : ℚ)
                * (((T : ℚ) + (j : ℚ) * (h : ℚ)) / (x : ℚ)) ^ (n + 2 - i)) := by
          refine Finset.sum_congr rfl (fun j _ => ?_)
          rw [bernoulli_eval_expand, Finset.mul_sum]
      _ = ∑ i ∈ Finset.range (n + 2 + 1), ∑ j ∈ Finset.range (n + 1 + 1),
            higherSplineCoeff (n + 1) j *
              ((_root_.bernoulli i : ℚ) * ((n + 2).choose i : ℚ)
                * (((T : ℚ) + (j : ℚ) * (h : ℚ)) / (x : ℚ)) ^ (n + 2 - i)) := Finset.sum_comm
      _ = _ := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          have hd := spline_div_pow n h (n + 2 - i) (T : ℚ) (x : ℚ)
          unfold splineBernTerm
          rw [← hd, Finset.mul_sum]
          exact Finset.sum_congr rfl (fun j _ => by ring)
  have hsplit := sum_range_split3 (splineBernTerm n h (T : ℚ) (x : ℚ)) n
  rw [show n + 3 = n + 2 + 1 from rfl] at hsplit
  have hz : ∑ i ∈ Finset.range n, splineBernTerm n h (T : ℚ) (x : ℚ) (i + 3) = 0 := by
    refine Finset.sum_eq_zero (fun i hi => ?_)
    have hi' := Finset.mem_range.mp hi
    unfold splineBernTerm
    rw [splineShiftSum_zero n h (n + 2 - (i + 3)) (T : ℚ) (by omega) (by omega)]
    simp
  have t0 : splineBernTerm n h (T : ℚ) (x : ℚ) 0
      = (x : ℚ)⁻¹ ^ (n + 2) * splineShiftSum n h (n + 2) (T : ℚ) := by
    unfold splineBernTerm
    rw [bernoulli_zero, Nat.choose_zero_right, Nat.sub_zero]
    push_cast
    ring
  have t1 : splineBernTerm n h (T : ℚ) (x : ℚ) 1
      = (-1 / 2) * ((n : ℚ) + 2) * ((x : ℚ)⁻¹ ^ (n + 1) * splineShiftSum n h (n + 1) (T : ℚ)) := by
    unfold splineBernTerm
    rw [bernoulli_one, Nat.choose_one_right, show n + 2 - 1 = n + 1 from by omega]
    push_cast
    ring
  have t2 : splineBernTerm n h (T : ℚ) (x : ℚ) 2
      = (1 / 6) * ((n + 2).choose 2 : ℚ) * ((x : ℚ)⁻¹ ^ n * splineShiftSum n h n (T : ℚ)) := by
    unfold splineBernTerm
    rw [bernoulli_two, show n + 2 - 2 = n from by omega]
    ring
  rw [hA, hsplit, hz, t0, t1, t2]
  linear_combination (splineShiftSum n h (n + 2) (T : ℚ)) * e2
    + (-(((n : ℚ) + 2) / 2) * splineShiftSum n h (n + 1) (T : ℚ)) * e1
    + (((n + 2).choose 2 : ℚ) / 6 * splineShiftSum n h n (T : ℚ)) * e0

/-- Same, with the three shifted power sums evaluated through the coefficient moments. -/
theorem spline_bernoulli_poly_part_closed (n h T x : ℕ) (hx : 0 < x) :
    (x : ℚ) ^ (n + 1) * ∑ j ∈ Finset.range (n + 1 + 1), higherSplineCoeff (n + 1) j *
        (Polynomial.bernoulli (n + 2)).eval (((T : ℚ) + (j : ℚ) * (h : ℚ)) / (x : ℚ))
      = (((n + 2).choose 2 : ℚ) * (Nat.factorial n : ℚ) * (h : ℚ) ^ n * (T : ℚ) ^ 2
            + (h : ℚ) ^ (n + 2) * splineMoment (n + 1) (n + 2)) / (x : ℚ)
        - ((n : ℚ) + 2) / 2 * ((Nat.factorial (n + 1) : ℚ) * (h : ℚ) ^ n * (T : ℚ))
        + ((n + 2).choose 2 : ℚ) / 6 * ((Nat.factorial n : ℚ) * (h : ℚ) ^ n) * (x : ℚ) := by
  rw [spline_bernoulli_poly_part n h T x hx, splineShiftSum_succ, splineShiftSum_self,
    splineShiftSum_pred]

end DirichletDivisor
