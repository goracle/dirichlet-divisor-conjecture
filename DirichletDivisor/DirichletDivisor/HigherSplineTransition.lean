import DirichletDivisor.Defs
import DirichletDivisor.HigherSpline
import DirichletDivisor.HigherSplineRiesz

set_option linter.style.whitespace false

namespace DirichletDivisor

/-! ## Part III (finite transition formula)

`R₁(T-1) = ∑_{x,y≥1} Φ(T-xy) - ∑_{v=1}^{sh-1} d(T+v) Φ(-v)`,
with the double sum cut off explicitly at `M = T + (s*h - 1)`; pairs with `xy > M`
have `Φ(T-xy) = 0` (support at `-sh`), which is why the cutoff is exact. -/

/-- `R₁(T-1) = ∑_{k=1}^{T} d(k) (T-k)`, exact over `ℚ`. -/
def riesz1Q (T : ℕ) : ℚ := ∑ k ∈ Finset.Icc 1 T, (d k : ℚ) * ((T : ℚ) - (k : ℚ))

theorem riesz1Q_succ (n : ℕ) : riesz1Q (n + 1) = ((hoyingSum n : ℕ) : ℚ) := by
  unfold riesz1Q hoyingSum
  rw [Finset.sum_Icc_succ_top (by omega)]
  push_cast
  simp only [sub_self, mul_zero, add_zero]
  refine Finset.sum_congr rfl fun k hk => ?_
  have hkn : k ≤ n := (Finset.mem_Icc.mp hk).2
  rw [Nat.cast_sub (by omega)]
  push_cast
  ring

theorem riesz1Q_cast_eq_R (T : ℕ) : ((riesz1Q T : ℚ) : ℝ) = R (T : ℝ) := by
  unfold riesz1Q R
  rw [Nat.floor_natCast]
  push_cast
  try rfl

/-- Pair sum with explicit hyperbola cutoff equals the divisor-weighted sum (over `ℚ`). -/
theorem sum_pairs_eq_sum_d_rat (M : ℕ) (f : ℕ → ℚ) :
    ∑ x ∈ Finset.Icc 1 M, ∑ y ∈ Finset.Icc 1 (M / x), f (x * y)
      = ∑ m ∈ Finset.Icc 1 M, (d m : ℚ) * f m := by
  have h1 : ∀ m ∈ Finset.Icc 1 M, (d m : ℚ) * f m
      = ∑ x ∈ Finset.Icc 1 M, if x ∣ m then f m else 0 := by
    intro m hm
    have hm' := Finset.mem_Icc.mp hm
    have hdiv : Nat.divisors m = (Finset.Icc 1 M).filter (fun x => x ∣ m) := by
      ext x
      simp only [Nat.mem_divisors, Finset.mem_filter, Finset.mem_Icc]
      constructor
      · rintro ⟨hxm, _⟩
        exact ⟨⟨Nat.pos_of_dvd_of_pos hxm (by omega),
          le_trans (Nat.le_of_dvd (by omega) hxm) hm'.2⟩, hxm⟩
      · rintro ⟨_, hxm⟩
        exact ⟨hxm, by omega⟩
    rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, ← hdiv]
    simp [d]
  rw [Finset.sum_congr rfl h1, Finset.sum_comm]
  refine Finset.sum_congr rfl (fun x hx => ?_)
  have hx0 : 0 < x := by
    have := (Finset.mem_Icc.mp hx).1
    omega
  rw [← Finset.sum_filter]
  have himg : (Finset.Icc 1 (M / x)).image (fun y => x * y)
      = (Finset.Icc 1 M).filter (fun m => x ∣ m) := by
    ext m
    simp only [Finset.mem_image, Finset.mem_filter, Finset.mem_Icc]
    constructor
    · rintro ⟨y, ⟨hy1, hy2⟩, rfl⟩
      have h2 : y * x ≤ M := (Nat.le_div_iff_mul_le hx0).mp hy2
      exact ⟨⟨Nat.mul_pos hx0 hy1, by rw [Nat.mul_comm]; exact h2⟩, dvd_mul_right x y⟩
    · rintro ⟨⟨hm1, hmM⟩, y, rfl⟩
      have hy1 : 1 ≤ y := by
        rcases Nat.eq_zero_or_pos y with h0 | h0
        · subst h0
          simp at hm1
        · exact h0
      refine ⟨y, ⟨hy1, ?_⟩, rfl⟩
      exact (Nat.le_div_iff_mul_le hx0).mpr (by rw [Nat.mul_comm]; exact hmM)
  rw [← himg, Finset.sum_image (fun a _ b _ hab => Nat.eq_of_mul_eq_mul_left hx0 hab)]

theorem sum_Icc_split_add (g : ℕ → ℚ) (T n : ℕ) :
    ∑ k ∈ Finset.Icc 1 (T + n), g k
      = ∑ k ∈ Finset.Icc 1 T, g k + ∑ v ∈ Finset.Icc 1 n, g (T + v) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have e : T + (n + 1) = (T + n) + 1 := by omega
    rw [e, Finset.sum_Icc_succ_top (by omega), Finset.sum_Icc_succ_top (by omega), ih]
    ring

/-- **Finite transition formula.**
`R₁(T-1) = ∑_{x,y} Φ_{s,h}(T-xy) - ∑_{v=1}^{sh-1} d(T+v) Φ_{s,h}(-v)`,
with the double sum cut off at `M = T + (s*h - 1)`. -/
theorem riesz1_transition_formula (s h T : ℕ) (hs : 1 ≤ s) (hh : 0 < h) :
    riesz1Q T
      = (∑ x ∈ Finset.Icc 1 (T + (s * h - 1)),
          ∑ y ∈ Finset.Icc 1 ((T + (s * h - 1)) / x),
            splineWeight s h T ((x : ℤ) * (y : ℤ)))
        - ∑ v ∈ Finset.Icc 1 (s * h - 1), (d (T + v) : ℚ) * higherSpline s h (-(v : ℚ)) := by
  have hpair : ∑ x ∈ Finset.Icc 1 (T + (s * h - 1)),
        ∑ y ∈ Finset.Icc 1 ((T + (s * h - 1)) / x),
          higherSpline s h ((T : ℚ) - ((x * y : ℕ) : ℚ))
      = ∑ m ∈ Finset.Icc 1 (T + (s * h - 1)),
          (d m : ℚ) * higherSpline s h ((T : ℚ) - (m : ℚ)) :=
    sum_pairs_eq_sum_d_rat (T + (s * h - 1)) (fun k => higherSpline s h ((T : ℚ) - (k : ℚ)))
  have h1 : (∑ x ∈ Finset.Icc 1 (T + (s * h - 1)),
          ∑ y ∈ Finset.Icc 1 ((T + (s * h - 1)) / x),
            splineWeight s h T ((x : ℤ) * (y : ℤ)))
      = ∑ x ∈ Finset.Icc 1 (T + (s * h - 1)),
          ∑ y ∈ Finset.Icc 1 ((T + (s * h - 1)) / x),
            higherSpline s h ((T : ℚ) - ((x * y : ℕ) : ℚ)) := by
    refine Finset.sum_congr rfl (fun x _ => Finset.sum_congr rfl (fun y _ => ?_))
    rw [splineWeight_apply]
    congr 1
  rw [h1, hpair,
    sum_Icc_split_add (fun m => (d m : ℚ) * higherSpline s h ((T : ℚ) - (m : ℚ))) T (s * h - 1)]
  have hA : ∑ k ∈ Finset.Icc 1 T, (d k : ℚ) * higherSpline s h ((T : ℚ) - (k : ℚ))
      = riesz1Q T := by
    unfold riesz1Q
    refine Finset.sum_congr rfl (fun k hk => ?_)
    have hk' : (k : ℚ) ≤ (T : ℚ) := by exact_mod_cast (Finset.mem_Icc.mp hk).2
    rw [higherSpline_of_nonneg s h hs hh _ (by linarith)]
  have hB : ∑ v ∈ Finset.Icc 1 (s * h - 1),
        (d (T + v) : ℚ) * higherSpline s h ((T : ℚ) - ((T + v : ℕ) : ℚ))
      = ∑ v ∈ Finset.Icc 1 (s * h - 1), (d (T + v) : ℚ) * higherSpline s h (-(v : ℚ)) := by
    refine Finset.sum_congr rfl (fun v _ => ?_)
    have e : (T : ℚ) - ((T + v : ℕ) : ℚ) = -(v : ℚ) := by
      push_cast
      ring
    rw [e]
  rw [hA, hB]
  ring

end DirichletDivisor
