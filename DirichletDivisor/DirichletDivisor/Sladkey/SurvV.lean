import DirichletDivisor.Sladkey.SurvZT

set_option linter.style.whitespace false

/-!
# Sladkey: survival test (b), `v₄, v₅ ≥ 1`  (`h0_proved` Prop. 3 (b))

* `vfloor_pos_of_f` : `c₂ + 1 ≤ f(u + c₁)` ⇒ `0 < Vfloor u`;
* `zTq_ge_9000`     : mirror of `zT_ge_9000`: `(K+2q)√(n/D) ≥ 2√(qn) + 9000` for `D ≤ 9ct`;
* `v_pos_of_small`  : for `ε₂ ≤ 15/2` and any column `u` with `4pn < (u+c₁)²` and
  `u + c₁ ≤ T + 1`, `0 < Vfloor u`.  (Covers both `u₄` and `u₅ = u₄ + 1`, since `u₄ + c₁ = ⌊T⌋`.)
  Proof: `E ≥ 0` gives `f(t) ≥ 2√(nD) − t`, and `2√(nD) − T = (K+2q)√(n/D)`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem vfloor_pos_of_f (n : ℕ) (N2 : Node) (hp : 0 < N2.F.p) (u : ℕ)
    (hd : 4 * N2.F.p * n < (u + N2.c1) ^ 2)
    (hf : (N2.c2 : ℝ) + 1 ≤ fOf N2.F n ((u : ℝ) + N2.c1)) :
    0 < N2.Vfloor n u := by
  have hd0 : (0 : ℤ) ≤ ((u : ℤ) + N2.c1) ^ 2 - 4 * (N2.F.p : ℤ) * n := by
    have : (4 * N2.F.p * n : ℤ) < (((u + N2.c1 : ℕ)) : ℤ) ^ 2 := by exact_mod_cast hd
    push_cast at this
    linarith
  have hpz : (0 : ℤ) < (N2.F.p : ℤ) := by exact_mod_cast hp
  have hden : (0 : ℤ) < 2 * (N2.F.p : ℤ) := by linarith
  have s0 := floorLinSqrt_spec ((N2.F.K : ℤ) * ((u : ℤ) + N2.c1))
    (((u : ℤ) + N2.c1) ^ 2 - 4 * (N2.F.p : ℤ) * n) (2 * (N2.F.p : ℤ)) hd0 hden
  simp only [Node.Vfloor, Node.tt]
  obtain ⟨z, hz⟩ : ∃ z : ℤ, z = floorLinSqrt ((N2.F.K : ℤ) * ((u : ℤ) + N2.c1))
      (((u : ℤ) + N2.c1) ^ 2 - 4 * (N2.F.p : ℤ) * n) (2 * (N2.F.p : ℤ)) := ⟨_, rfl⟩
  rw [← hz] at s0 ⊢
  push_cast at s0
  have hpR : (0 : ℝ) < (N2.F.p : ℝ) := by exact_mod_cast hp
  unfold fOf at hf
  rw [le_div_iff₀ (by positivity)] at hf
  have h1 : ((N2.c2 : ℝ) + 1) * (2 * (N2.F.p : ℝ)) < ((z : ℝ) + 1) * (2 * (N2.F.p : ℝ)) := by
    linarith [s0.2, hf]
  have h2 := lt_of_mul_lt_mul_right h1 (by positivity : (0 : ℝ) ≤ 2 * (N2.F.p : ℝ))
  have h3 : (N2.c2 : ℝ) < z := by linarith
  have h4 : (N2.c2 : ℤ) < z := by exact_mod_cast h3
  omega

theorem zTq_ge_9000 (F : Farey) (n : ℕ) (t c : ℝ) (hq : 0 < F.q) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 10000) (hD : (F.D : ℝ) ≤ 9 * c * t) :
    2 * Real.sqrt ((F.q : ℝ) * n) + 9000 ≤
      ((F.K : ℝ) + 2 * (F.q : ℝ)) * Real.sqrt ((n : ℝ) / (F.D : ℝ)) := by
  have hqR : (0 : ℝ) < F.q := by exact_mod_cast hq
  have hK2R : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * (F.q : ℝ) + 1 := by exact_mod_cast F.K_sq
  have hDR : (F.D : ℝ) = (F.p : ℝ) + (F.q : ℝ) + (F.K : ℝ) := by exact_mod_cast F.D_eq
  have hDpos : (0 : ℝ) < F.D := by
    have : 0 < F.D := lt_of_lt_of_le hq F.q_lt_D.le
    exact_mod_cast this
  have hnpos : (0 : ℝ) < n := by rw [ht3]; positivity
  have hT : ((F.K : ℝ) + 2 * (F.q : ℝ)) ^ 2 = 4 * (F.q : ℝ) * (F.D : ℝ) + 1 := by
    rw [hDR]; linear_combination hK2R
  have hk0 : (0 : ℝ) < (F.K : ℝ) + 2 * (F.q : ℝ) := by positivity
  have hkD : (F.K : ℝ) + 2 * (F.q : ℝ) ≤ 2 * (F.D : ℝ) := by
    have h : F.K + 2 * F.q ≤ 2 * F.D := by rw [F.D_eq]; omega
    exact_mod_cast h
  have hy0 : 0 < Real.sqrt ((n : ℝ) / (F.D : ℝ)) := Real.sqrt_pos.2 (div_pos hnpos hDpos)
  have hy2 : Real.sqrt ((n : ℝ) / (F.D : ℝ)) ^ 2 = (n : ℝ) / (F.D : ℝ) :=
    Real.sq_sqrt (by positivity)
  have hS2 : (2 * Real.sqrt ((F.q : ℝ) * n)) ^ 2 = 4 * (F.q : ℝ) * n := by
    rw [mul_pow, Real.sq_sqrt (by positivity)]; ring
  have h9 : 9 * c * t ≤ 9 / 10000 * t := by
    have := mul_le_mul_of_nonneg_right hc ht.le
    linarith
  have hD3 : (F.D : ℝ) ^ 3 ≤ (9 / 10000 * t) ^ 3 :=
    pow_le_pow_left₀ hDpos.le (hD.trans h9) 3
  have hn36 : (36000 : ℝ) ^ 2 * (F.D : ℝ) ^ 3 ≤ n := by
    have e : (36000 : ℝ) ^ 2 * (9 / 10000 * t) ^ 3 = (944784 / 1000000) * t ^ 3 := by ring
    have h1 : (36000 : ℝ) ^ 2 * (F.D : ℝ) ^ 3 ≤ (36000 : ℝ) ^ 2 * (9 / 10000 * t) ^ 3 :=
      mul_le_mul_of_nonneg_left hD3 (by positivity)
    rw [ht3]
    nlinarith [pow_pos ht 3]
  have hy : 36000 * (F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (F.D : ℝ)) := by
    by_contra h
    push Not at h
    have ha : 0 < 36000 * (F.D : ℝ) := by positivity
    have h5 := mul_pos (sub_pos.2 h) (add_pos hy0 ha)
    have h6 : (36000 * (F.D : ℝ)) ^ 2 ≤ (n : ℝ) / (F.D : ℝ) := by
      rw [le_div_iff₀ hDpos]
      nlinarith [hn36]
    nlinarith [hy2, h5, h6]
  exact zT_core (F.q : ℝ) (F.D : ℝ) ((F.K : ℝ) + 2 * (F.q : ℝ)) n _ _ hDpos hk0 hkD hT hnpos
    hy0 hy2 (by positivity) hS2 hy

theorem v_pos_of_small (n : ℕ) (N2 : Node) (t c : ℝ) (hp : 0 < N2.F.p) (hq : 0 < N2.F.q)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 10000)
    (hD : (N2.F.D : ℝ) ≤ 9 * c * t) (he2 : eps2 n N2 ≤ 15 / 2) (u : ℕ)
    (hd : 4 * N2.F.p * n < (u + N2.c1) ^ 2)
    (hu : (u : ℝ) + N2.c1 ≤
      ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) + 1) :
    0 < N2.Vfloor n u := by
  have hDpos : (0 : ℝ) < N2.F.D := by
    have : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
    exact_mod_cast this
  have hnpos : (0 : ℝ) < n := by rw [ht3]; positivity
  have hDR : (N2.F.D : ℝ) = (N2.F.p : ℝ) + (N2.F.q : ℝ) + (N2.F.K : ℝ) := by
    exact_mod_cast N2.F.D_eq
  have hdR : 4 * (N2.F.p : ℝ) * n ≤ ((u : ℝ) + N2.c1) ^ 2 := by
    have : (4 * (N2.F.p : ℝ) * n) < (((u + N2.c1) ^ 2 : ℕ) : ℝ) := by exact_mod_cast hd
    push_cast at this
    linarith
  have hE := Eof_nonneg N2.F (n : ℝ) ((u : ℝ) + N2.c1) hp hnpos.le (by positivity) hdR
  have hr : Real.sqrt ((n : ℝ) * (N2.F.D : ℝ)) =
      (N2.F.D : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) := by
    rw [mul_comm (n : ℝ)]; exact (mul_sqrt_div (N2.F.D : ℝ) n hDpos).symm
  have hz := zTq_ge_9000 N2.F n t c hq ht ht3 hc hD
  unfold Eof at hE
  rw [hr] at hE
  have he := he2
  unfold eps2 at he
  apply vfloor_pos_of_f n N2 hp u hd
  have hkey : (2 * (N2.F.D : ℝ) - ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ))) =
      (N2.F.K : ℝ) + 2 * (N2.F.q : ℝ) := by rw [hDR]; ring
  have hy := Real.sqrt_nonneg ((n : ℝ) / (N2.F.D : ℝ))
  have h2 : 2 * (N2.F.D : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) -
      ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) =
      ((N2.F.K : ℝ) + 2 * (N2.F.q : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) := by
    rw [← hkey]; ring
  linarith


theorem zTq_ge_2000_wide (F : Farey) (n : ℕ) (t c : ℝ) (hq : 0 < F.q) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 3700) (hD : (F.D : ℝ) ≤ 9 * c * t) :
    2 * Real.sqrt ((F.q : ℝ) * n) + 2000 ≤
      ((F.K : ℝ) + 2 * (F.q : ℝ)) * Real.sqrt ((n : ℝ) / (F.D : ℝ)) := by
  have hqR : (0 : ℝ) < F.q := by exact_mod_cast hq
  have hK2R : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * (F.q : ℝ) + 1 := by exact_mod_cast F.K_sq
  have hDR : (F.D : ℝ) = (F.p : ℝ) + (F.q : ℝ) + (F.K : ℝ) := by exact_mod_cast F.D_eq
  have hDpos : (0 : ℝ) < F.D := by
    have : 0 < F.D := lt_of_lt_of_le hq F.q_lt_D.le
    exact_mod_cast this
  have hnpos : (0 : ℝ) < n := by rw [ht3]; positivity
  have hT : ((F.K : ℝ) + 2 * (F.q : ℝ)) ^ 2 = 4 * (F.q : ℝ) * (F.D : ℝ) + 1 := by
    rw [hDR]; linear_combination hK2R
  have hk0 : (0 : ℝ) < (F.K : ℝ) + 2 * (F.q : ℝ) := by positivity
  have hkD : (F.K : ℝ) + 2 * (F.q : ℝ) ≤ 2 * (F.D : ℝ) := by
    have h : F.K + 2 * F.q ≤ 2 * F.D := by rw [F.D_eq]; omega
    exact_mod_cast h
  have hy0 : 0 < Real.sqrt ((n : ℝ) / (F.D : ℝ)) := Real.sqrt_pos.2 (div_pos hnpos hDpos)
  have hy2 : Real.sqrt ((n : ℝ) / (F.D : ℝ)) ^ 2 = (n : ℝ) / (F.D : ℝ) :=
    Real.sq_sqrt (by positivity)
  have hS2 : (2 * Real.sqrt ((F.q : ℝ) * n)) ^ 2 = 4 * (F.q : ℝ) * n := by
    rw [mul_pow, Real.sq_sqrt (by positivity)]; ring
  have h9 : 9 * c * t ≤ 9 / 3700 * t := by
    have := mul_le_mul_of_nonneg_right hc ht.le
    linarith
  have hD3 : (F.D : ℝ) ^ 3 ≤ (9 / 3700 * t) ^ 3 :=
    pow_le_pow_left₀ hDpos.le (hD.trans h9) 3
  have hn36 : (8000 : ℝ) ^ 2 * (F.D : ℝ) ^ 3 ≤ n := by
    have e : (8000 : ℝ) ^ 2 * (9 / 3700 * t) ^ 3 =
        (46656 / 50653 : ℝ) * t ^ 3 := by ring
    have hcoef : (46656 / 50653 : ℝ) ≤ 1 := by norm_num
    have h1 : (8000 : ℝ) ^ 2 * (F.D : ℝ) ^ 3 ≤
        (8000 : ℝ) ^ 2 * (9 / 3700 * t) ^ 3 :=
      mul_le_mul_of_nonneg_left hD3 (by positivity)
    have hscale : (8000 : ℝ) ^ 2 * (9 / 3700 * t) ^ 3 ≤ t ^ 3 := by
      rw [e]
      simpa only [one_mul] using
        (mul_le_mul_of_nonneg_right hcoef (by positivity : 0 ≤ t ^ 3))
    rw [ht3]
    exact h1.trans hscale
  have hy : 8000 * (F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (F.D : ℝ)) := by
    by_contra h
    push Not at h
    have ha : 0 < 8000 * (F.D : ℝ) := by positivity
    have h5 := mul_pos (sub_pos.2 h) (add_pos hy0 ha)
    have h6 : (8000 * (F.D : ℝ)) ^ 2 ≤ (n : ℝ) / (F.D : ℝ) := by
      rw [le_div_iff₀ hDpos]
      nlinarith [hn36]
    nlinarith [hy2, h5, h6]
  exact zT_core_wide (F.q : ℝ) (F.D : ℝ) ((F.K : ℝ) + 2 * (F.q : ℝ)) n _ _ hDpos hk0 hkD hT hnpos
    hy0 hy2 (by positivity) hS2 hy

theorem v_pos_of_small_wide (n : ℕ) (N2 : Node) (t c : ℝ) (hp : 0 < N2.F.p) (hq : 0 < N2.F.q)
    (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hc : c ≤ 1 / 3700)
    (hD : (N2.F.D : ℝ) ≤ 9 * c * t) (he2 : eps2 n N2 ≤ 15 / 2) (u : ℕ)
    (hd : 4 * N2.F.p * n < (u + N2.c1) ^ 2)
    (hu : (u : ℝ) + N2.c1 ≤
      ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) + 1) :
    0 < N2.Vfloor n u := by
  have hDpos : (0 : ℝ) < N2.F.D := by
    have : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
    exact_mod_cast this
  have hnpos : (0 : ℝ) < n := by rw [ht3]; positivity
  have hDR : (N2.F.D : ℝ) = (N2.F.p : ℝ) + (N2.F.q : ℝ) + (N2.F.K : ℝ) := by
    exact_mod_cast N2.F.D_eq
  have hdR : 4 * (N2.F.p : ℝ) * n ≤ ((u : ℝ) + N2.c1) ^ 2 := by
    have : (4 * (N2.F.p : ℝ) * n) < (((u + N2.c1) ^ 2 : ℕ) : ℝ) := by exact_mod_cast hd
    push_cast at this
    linarith
  have hE := Eof_nonneg N2.F (n : ℝ) ((u : ℝ) + N2.c1) hp hnpos.le (by positivity) hdR
  have hr : Real.sqrt ((n : ℝ) * (N2.F.D : ℝ)) =
      (N2.F.D : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) := by
    rw [mul_comm (n : ℝ)]; exact (mul_sqrt_div (N2.F.D : ℝ) n hDpos).symm
  have hz := zTq_ge_2000_wide N2.F n t c hq ht ht3 hc hD
  unfold Eof at hE
  rw [hr] at hE
  have he := he2
  unfold eps2 at he
  apply vfloor_pos_of_f n N2 hp u hd
  have hkey : (2 * (N2.F.D : ℝ) - ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ))) =
      (N2.F.K : ℝ) + 2 * (N2.F.q : ℝ) := by rw [hDR]; ring
  have hy := Real.sqrt_nonneg ((n : ℝ) / (N2.F.D : ℝ))
  have h2 : 2 * (N2.F.D : ℝ) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) -
      ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) =
      ((N2.F.K : ℝ) + 2 * (N2.F.q : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) := by
    rw [← hkey]; ring
  linarith

end Sladkey
end DirichletDivisor
