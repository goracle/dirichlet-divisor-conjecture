import DirichletDivisor.Sladkey.Prop6Min

set_option linter.style.whitespace false

/-!
# Sladkey: the Prop. 5 side conditions `hK`, `hA` from the size hypotheses

For a spine with short product `m = p` (left) / `q` (right) and long product `ℓ`:
`m ≤ t/10000`, `m·ℓ ≥ 50`, `ℓ³ ≤ (4/25) n` (`ℓ ≤ D_parent`, `κ_parent ≤ 2/5`), `n = t³` give

* `hK : K ≤ (39/250) · √√(m n)`,
* `hA : 3 + j < (92/100) · √√(m n) / m` whenever `2 m j ≤ K`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem hK_core (p q K t n : ℝ) (hp : 0 < p) (hK : 0 < K) (hK2 : K ^ 2 = 4 * p * q + 1)
    (ht : 0 < t) (hn : n = t ^ 3) (hpt : p ≤ t / 10000) (hmo : 50 ≤ p * q)
    (hq3 : q ^ 3 ≤ 25 / 144 * n) :
    K ≤ 39 / 250 * Real.sqrt (Real.sqrt (p * n)) := by
  have hq : 0 < q := by
    by_contra h
    push_neg at h
    nlinarith [mul_nonpos_of_nonneg_of_nonpos hp.le h]
  have ht3 : 0 < t ^ 3 := pow_pos ht 3
  have hqt : q ≤ 558 / 1000 * t := by
    by_contra h
    push_neg at h
    have hpos : 0 < q ^ 2 + 558 / 1000 * t * q + (558 / 1000 * t) ^ 2 := by positivity
    nlinarith [mul_pos (sub_pos.2 h) hpos, hq3, hn]
  have hK2' : K ^ 2 ≤ 402 / 100 * (p * q) := by nlinarith [hK2, hmo]
  have s1 : K ^ 4 ≤ (402 / 100 : ℝ) ^ 2 * (p * q) ^ 2 := by
    have h := pow_le_pow_left₀ (sq_nonneg K) hK2' 2
    calc K ^ 4 = (K ^ 2) ^ 2 := by ring
      _ ≤ (402 / 100 * (p * q)) ^ 2 := h
      _ = (402 / 100 : ℝ) ^ 2 * (p * q) ^ 2 := by ring
  have s2 : (p * q) ^ 2 ≤ (558 / 1000 : ℝ) ^ 2 * (p ^ 2 * t ^ 2) := by
    have h := pow_le_pow_left₀ (by positivity : 0 ≤ p * q)
      (mul_le_mul_of_nonneg_left hqt hp.le) 2
    calc (p * q) ^ 2 ≤ (p * (558 / 1000 * t)) ^ 2 := h
      _ = (558 / 1000 : ℝ) ^ 2 * (p ^ 2 * t ^ 2) := by ring
  have s3 : p ^ 2 * t ^ 2 ≤ 1 / 10000 * (p * t ^ 3) := by
    have h := mul_le_mul_of_nonneg_left hpt (by positivity : 0 ≤ p * t ^ 2)
    nlinarith [h]
  have hpn : 0 < p * n := by rw [hn]; positivity
  have hy2 : Real.sqrt (Real.sqrt (p * n)) ^ 2 = Real.sqrt (p * n) :=
    Real.sq_sqrt (Real.sqrt_nonneg _)
  have hy4 : Real.sqrt (Real.sqrt (p * n)) ^ 4 = p * n := by
    calc Real.sqrt (Real.sqrt (p * n)) ^ 4 = (Real.sqrt (Real.sqrt (p * n)) ^ 2) ^ 2 := by ring
      _ = p * n := by rw [hy2, Real.sq_sqrt hpn.le]
  have hKfin : K ^ 4 ≤ (39 / 250 : ℝ) ^ 4 * (p * n) := by
    have a1 := mul_le_mul_of_nonneg_left s2 (by positivity : (0 : ℝ) ≤ (402 / 100 : ℝ) ^ 2)
    have a2 := mul_le_mul_of_nonneg_left s3
      (by positivity : (0 : ℝ) ≤ (402 / 100 : ℝ) ^ 2 * (558 / 1000 : ℝ) ^ 2)
    have a3 : 0 ≤ p * t ^ 3 := by positivity
    rw [hn]
    nlinarith [s1, a1, a2, a3]
  by_contra hc
  push_neg at hc
  have hy0 : 0 ≤ Real.sqrt (Real.sqrt (p * n)) := Real.sqrt_nonneg _
  have h4 := pow_lt_pow_left₀ hc (by positivity) (by norm_num : (4 : ℕ) ≠ 0)
  have e : (39 / 250 * Real.sqrt (Real.sqrt (p * n))) ^ 4 = (39 / 250 : ℝ) ^ 4 * (p * n) := by
    rw [mul_pow, hy4]
  rw [e] at h4
  linarith

theorem hA_core (p K j t n : ℝ) (hp : 0 < p) (ht : 0 < t) (hn : n = t ^ 3)
    (hpt : p ≤ t / 10000) (hj : 2 * p * j ≤ K)
    (hKb : K ≤ 39 / 250 * Real.sqrt (Real.sqrt (p * n))) :
    3 + j < 92 / 100 * Real.sqrt (Real.sqrt (p * n)) / p := by
  have hpn : 0 < p * n := by rw [hn]; positivity
  have hy2 : Real.sqrt (Real.sqrt (p * n)) ^ 2 = Real.sqrt (p * n) :=
    Real.sq_sqrt (Real.sqrt_nonneg _)
  have hy4 : Real.sqrt (Real.sqrt (p * n)) ^ 4 = p * n := by
    calc Real.sqrt (Real.sqrt (p * n)) ^ 4 = (Real.sqrt (Real.sqrt (p * n)) ^ 2) ^ 2 := by ring
      _ = p * n := by rw [hy2, Real.sq_sqrt hpn.le]
  have hypos : 0 < Real.sqrt (Real.sqrt (p * n)) :=
    Real.sqrt_pos.2 (Real.sqrt_pos.2 hpn)
  have hy4p : 4 * p ≤ Real.sqrt (Real.sqrt (p * n)) := by
    by_contra h
    push_neg at h
    have h4 := pow_lt_pow_left₀ h hypos.le (by norm_num : (4 : ℕ) ≠ 0)
    rw [hy4, hn] at h4
    have ht' : 10000 * p ≤ t := by linarith
    have h5 : (10000 * p) ^ 3 ≤ t ^ 3 := pow_le_pow_left₀ (by positivity) ht' 3
    have h6 := mul_le_mul_of_nonneg_left h5 hp.le
    nlinarith [h6, pow_pos hp 4]
  rw [lt_div_iff₀ hp]
  nlinarith [hj, hKb, hy4p, hypos]

/-- `hK` and `hA` for a left spine (the hypotheses of `left_spine_one_strip`). -/
theorem left_hKA (n : ℕ) (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m) (t : ℝ) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hpt : ∀ j, j ≤ m → ((N j).F.p : ℝ) ≤ t / 10000)
    (hmo : ∀ j, j ≤ m → 50 ≤ ((N j).F.p : ℝ) * ((N j).F.q : ℝ))
    (hq3 : ∀ j, j ≤ m → ((N j).F.q : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) / ((N j).F.p : ℝ))) := by
  have hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by
    intro j hj
    have hpR : (0 : ℝ) < (N j).F.p := by exact_mod_cast S.hp j hj
    have hKR : (0 : ℝ) < (N j).F.K := by exact_mod_cast (N j).F.K_pos
    have hK2 : ((N j).F.K : ℝ) ^ 2 = 4 * ((N j).F.p : ℝ) * ((N j).F.q : ℝ) + 1 := by
      exact_mod_cast (N j).F.K_sq
    exact hK_core _ _ _ t _ hpR hKR hK2 ht ht3 (hpt j hj) (hmo j hj) (hq3 j hj)
  refine ⟨hK, fun j hj => ?_⟩
  have hpR : (0 : ℝ) < (N j).F.p := by exact_mod_cast S.hp j hj
  have hjj : 2 * ((N j).F.p : ℝ) * j ≤ (N j).F.K := by
    exact_mod_cast left_two_p_j_le n N S j hj
  have := hA_core _ _ (j : ℝ) t _ hpR ht ht3 (hpt j hj) hjj (hK j hj)
  rwa [mul_div_assoc] at this

/-- `hK` and `hA` for a right spine (the hypotheses of `right_spine_one_strip`). -/
theorem right_hKA (n : ℕ) (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m) (t : ℝ) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3) (hqt : ∀ j, j ≤ m → ((N j).F.q : ℝ) ≤ t / 10000)
    (hmo : ∀ j, j ≤ m → 50 ≤ ((N j).F.q : ℝ) * ((N j).F.p : ℝ))
    (hp3 : ∀ j, j ≤ m → ((N j).F.p : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) / ((N j).F.q : ℝ))) := by
  have hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by
    intro j hj
    have hqR : (0 : ℝ) < (N j).F.q := by exact_mod_cast S.hq j hj
    have hKR : (0 : ℝ) < (N j).F.K := by exact_mod_cast (N j).F.K_pos
    have hK2 : ((N j).F.K : ℝ) ^ 2 = 4 * ((N j).F.q : ℝ) * ((N j).F.p : ℝ) + 1 := by
      have h : ((N j).F.K : ℝ) ^ 2 = 4 * ((N j).F.p : ℝ) * ((N j).F.q : ℝ) + 1 := by
        exact_mod_cast (N j).F.K_sq
      linarith
    exact hK_core _ _ _ t _ hqR hKR hK2 ht ht3 (hqt j hj) (hmo j hj) (hp3 j hj)
  refine ⟨hK, fun j hj => ?_⟩
  have hqR : (0 : ℝ) < (N j).F.q := by exact_mod_cast S.hq j hj
  have hjj : 2 * ((N j).F.q : ℝ) * j ≤ (N j).F.K := by
    exact_mod_cast right_two_q_j_le n N S j hj
  have := hA_core _ _ (j : ℝ) t _ hqR ht ht3 (hqt j hj) hjj (hK j hj)
  rwa [mul_div_assoc] at this


/--
The weighted survival depth margin.  The original hA_core gives a
coefficient 92/100; for weighted boundary certificates we need 4/5.
The stronger conclusion follows from the same hypotheses: p ≤ t/10000
actually gives sqrt(sqrt(p*n))/p ≥ 5, while the tangent-index estimate
gives j ≤ (39/500) * sqrt(sqrt(p*n))/p.
-/
theorem hA_core_survival (p K j t n : ℝ) (hp : 0 < p) (ht : 0 < t)
    (hn : n = t ^ 3) (hpt : p ≤ t / 10000) (hj : 2 * p * j ≤ K)
    (hKb : K ≤ 39 / 250 * Real.sqrt (Real.sqrt (p * n))) :
    3 + j < (4 / 5 : ℝ) * Real.sqrt (Real.sqrt (p * n)) / p := by
  have hpn : 0 < p * n := by rw [hn]; positivity
  let Y : ℝ := Real.sqrt (Real.sqrt (p * n))
  have hy2 : Y ^ 2 = Real.sqrt (p * n) := by
    dsimp [Y]
    exact Real.sq_sqrt (Real.sqrt_nonneg _)
  have hy4 : Y ^ 4 = p * n := by
    calc
      Y ^ 4 = (Y ^ 2) ^ 2 := by ring
      _ = (Real.sqrt (p * n)) ^ 2 := by rw [hy2]
      _ = p * n := Real.sq_sqrt hpn.le
  have hpt' : 10000 * p ≤ t := by linarith
  have hcube : (10000 * p) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by positivity) hpt' 3
  have hprod : (5 * p) ^ 4 ≤ p * n := by
    rw [hn]
    have hmul := mul_le_mul_of_nonneg_left hcube hp.le
    nlinarith
  have hY : 5 * p ≤ Y := by
    by_contra h
    have hlt : Y < 5 * p := lt_of_not_ge h
    have hpow := pow_lt_pow_left₀ hlt (by positivity : 0 ≤ Y)
      (by norm_num : (4 : ℕ) ≠ 0)
    rw [hy4] at hpow
    nlinarith [hprod]
  have hratio : (5 : ℝ) ≤ Y / p := by
    rw [le_div_iff₀ hp]
    dsimp [Y] at hY ⊢
    linarith
  have hj' : j ≤ (39 / 500 : ℝ) * (Y / p) := by
    calc
      j ≤ (39 / 500 : ℝ) * Y / p :=
        (le_div_iff₀ hp).2 (by nlinarith [hj, hKb])
      _ = (39 / 500 : ℝ) * (Y / p) := by ring
  have hthree : (3 : ℝ) ≤ (3 / 5 : ℝ) * (Y / p) := by
    nlinarith [hratio]
  have hsum : 3 + j ≤ (339 / 500 : ℝ) * (Y / p) := by
    linarith
  have hcoef : (339 / 500 : ℝ) < 4 / 5 := by norm_num
  have hratioPos : 0 < Y / p := by positivity
  have hstrict := mul_lt_mul_of_pos_right hcoef hratioPos
  have hfinal : 3 + j < (4 / 5 : ℝ) * (Y / p) :=
    lt_of_le_of_lt hsum hstrict
  simpa [Y, mul_div_assoc] using hfinal

/-- Weighted hK,hA estimates on a left spine. -/
theorem left_hKA_survival (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m) (t : ℝ) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hpt : ∀ j, j ≤ m → ((N j).F.p : ℝ) ≤ t / 10000)
    (hmo : ∀ j, j ≤ m → 50 ≤ ((N j).F.p : ℝ) * ((N j).F.q : ℝ))
    (hq3 : ∀ j, j ≤ m → ((N j).F.q : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 *
        Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 *
        Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by
    intro j hj
    have hpR : (0 : ℝ) < (N j).F.p := by exact_mod_cast S.hp j hj
    have hKR : (0 : ℝ) < (N j).F.K := by exact_mod_cast (N j).F.K_pos
    have hK2 : ((N j).F.K : ℝ) ^ 2 =
        4 * ((N j).F.p : ℝ) * ((N j).F.q : ℝ) + 1 := by
      exact_mod_cast (N j).F.K_sq
    exact hK_core _ _ _ t _ hpR hKR hK2 ht ht3
      (hpt j hj) (hmo j hj) (hq3 j hj)
  refine ⟨hK, fun j hj => ?_⟩
  have hpR : (0 : ℝ) < (N j).F.p := by exact_mod_cast S.hp j hj
  have hjj : 2 * ((N j).F.p : ℝ) * j ≤ (N j).F.K := by
    exact_mod_cast left_two_p_j_le n N S j hj
  have h := hA_core_survival _ _ (j : ℝ) _ _ hpR ht ht3
    (hpt j hj) hjj (hK j hj)
  rwa [mul_div_assoc] at h

/-- Weighted hK,hA estimates on a right spine. -/
theorem right_hKA_survival (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m) (t : ℝ) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hqt : ∀ j, j ≤ m → ((N j).F.q : ℝ) ≤ t / 10000)
    (hmo : ∀ j, j ≤ m → 50 ≤ ((N j).F.q : ℝ) * ((N j).F.p : ℝ))
    (hp3 : ∀ j, j ≤ m → ((N j).F.p : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 *
        Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 *
        Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by
    intro j hj
    have hqR : (0 : ℝ) < (N j).F.q := by exact_mod_cast S.hq j hj
    have hKR : (0 : ℝ) < (N j).F.K := by exact_mod_cast (N j).F.K_pos
    have hK2 : ((N j).F.K : ℝ) ^ 2 =
        4 * ((N j).F.q : ℝ) * ((N j).F.p : ℝ) + 1 := by
      have h : ((N j).F.K : ℝ) ^ 2 =
          4 * ((N j).F.p : ℝ) * ((N j).F.q : ℝ) + 1 := by
        exact_mod_cast (N j).F.K_sq
      linarith
    exact hK_core _ _ _ t _ hqR hKR hK2 ht ht3
      (hqt j hj) (hmo j hj) (hp3 j hj)
  refine ⟨hK, fun j hj => ?_⟩
  have hqR : (0 : ℝ) < (N j).F.q := by exact_mod_cast S.hq j hj
  have hjj : 2 * ((N j).F.q : ℝ) * j ≤ (N j).F.K := by
    exact_mod_cast right_two_q_j_le n N S j hj
  have h := hA_core_survival _ _ (j : ℝ) _ _ hqR ht ht3
    (hqt j hj) hjj (hK j hj)
  rwa [mul_div_assoc] at h


/-! ### Relaxed wide-window weighted survival estimates

The wide-root branch needs the short product bounded by t/4000.
The determinant identity and the same long-axis cube bound give the
slightly weaker, but still ample, constant 23/100 for K; the resulting
depth estimate remains strictly below 4/5.
-/

/-- Wide-window determinant estimate: p ≤ t/4000 gives K ≤ (23/100)Y. -/
theorem hK_core_survival_wide (p q K t n : ℝ) (hp : 0 < p) (hK : 0 < K)
    (hK2 : K ^ 2 = 4 * p * q + 1) (ht : 0 < t) (hn : n = t ^ 3)
    (hpt : p ≤ t / 4000) (hmo : 50 ≤ p * q)
    (hq3 : q ^ 3 ≤ 25 / 144 * n) :
    K ≤ 23 / 100 * Real.sqrt (Real.sqrt (p * n)) := by
  have hq : 0 < q := by
    by_contra h
    push_neg at h
    nlinarith [mul_nonpos_of_nonneg_of_nonpos hp.le h]
  have ht3 : 0 < t ^ 3 := pow_pos ht 3
  have hqt : q ≤ 558 / 1000 * t := by
    by_contra h
    push_neg at h
    have hpos : 0 < q ^ 2 + 558 / 1000 * t * q + (558 / 1000 * t) ^ 2 := by positivity
    nlinarith [mul_pos (sub_pos.2 h) hpos, hq3, hn]
  have hK2' : K ^ 2 ≤ 402 / 100 * (p * q) := by nlinarith [hK2, hmo]
  have s1 : K ^ 4 ≤ (402 / 100 : ℝ) ^ 2 * (p * q) ^ 2 := by
    have h := pow_le_pow_left₀ (sq_nonneg K) hK2' 2
    calc K ^ 4 = (K ^ 2) ^ 2 := by ring
      _ ≤ (402 / 100 * (p * q)) ^ 2 := h
      _ = (402 / 100 : ℝ) ^ 2 * (p * q) ^ 2 := by ring
  have s2 : (p * q) ^ 2 ≤ (558 / 1000 : ℝ) ^ 2 * (p ^ 2 * t ^ 2) := by
    have h := pow_le_pow_left₀ (by positivity : 0 ≤ p * q)
      (mul_le_mul_of_nonneg_left hqt hp.le) 2
    calc (p * q) ^ 2 ≤ (p * (558 / 1000 * t)) ^ 2 := h
      _ = (558 / 1000 : ℝ) ^ 2 * (p ^ 2 * t ^ 2) := by ring
  have s3 : p ^ 2 * t ^ 2 ≤ 1 / 4000 * (p * t ^ 3) := by
    have h := mul_le_mul_of_nonneg_left hpt (by positivity : 0 ≤ p * t ^ 2)
    nlinarith [h]
  have hpn : 0 < p * n := by rw [hn]; positivity
  have hy2 : Real.sqrt (Real.sqrt (p * n)) ^ 2 = Real.sqrt (p * n) :=
    Real.sq_sqrt (Real.sqrt_nonneg _)
  have hy4 : Real.sqrt (Real.sqrt (p * n)) ^ 4 = p * n := by
    calc Real.sqrt (Real.sqrt (p * n)) ^ 4 = (Real.sqrt (Real.sqrt (p * n)) ^ 2) ^ 2 := by ring
      _ = p * n := by rw [hy2, Real.sq_sqrt hpn.le]
  have hKfin : K ^ 4 ≤ (23 / 100 : ℝ) ^ 4 * (p * n) := by
    have a1 := mul_le_mul_of_nonneg_left s2
      (by positivity : (0 : ℝ) ≤ (402 / 100 : ℝ) ^ 2)
    have a2 := mul_le_mul_of_nonneg_left s3
      (by positivity : (0 : ℝ) ≤ (402 / 100 : ℝ) ^ 2 * (558 / 1000 : ℝ) ^ 2)
    have a3 : 0 ≤ p * t ^ 3 := by positivity
    have hc :
        (402 / 100 : ℝ) ^ 2 * (558 / 1000 : ℝ) ^ 2 / 4000 ≤
          (23 / 100 : ℝ) ^ 4 := by norm_num
    rw [hn]
    nlinarith [s1, a1, a2, a3, hc]
  by_contra hc
  push_neg at hc
  have hy0 : 0 ≤ Real.sqrt (Real.sqrt (p * n)) := Real.sqrt_nonneg _
  have h4 := pow_lt_pow_left₀ hc (by positivity) (by norm_num : (4 : ℕ) ≠ 0)
  have e : (23 / 100 * Real.sqrt (Real.sqrt (p * n))) ^ 4 =
      (23 / 100 : ℝ) ^ 4 * (p * n) := by rw [mul_pow, hy4]
  rw [e] at h4
  linarith

/-- The wide-window weighted depth margin, from p ≤ t/4000. -/
theorem hA_core_survival_wide (p K j t n : ℝ) (hp : 0 < p) (ht : 0 < t)
    (hn : n = t ^ 3) (hpt : p ≤ t / 4000) (hj : 2 * p * j ≤ K)
    (hKb : K ≤ 23 / 100 * Real.sqrt (Real.sqrt (p * n))) :
    3 + j < (4 / 5 : ℝ) * Real.sqrt (Real.sqrt (p * n)) / p := by
  have hpn : 0 < p * n := by rw [hn]; positivity
  let Y : ℝ := Real.sqrt (Real.sqrt (p * n))
  have hy2 : Y ^ 2 = Real.sqrt (p * n) := by
    dsimp [Y]
    exact Real.sq_sqrt (Real.sqrt_nonneg _)
  have hy4 : Y ^ 4 = p * n := by
    calc
      Y ^ 4 = (Y ^ 2) ^ 2 := by ring
      _ = (Real.sqrt (p * n)) ^ 2 := by rw [hy2]
      _ = p * n := Real.sq_sqrt hpn.le
  have hpt' : 4000 * p ≤ t := by linarith
  have hcube : (4000 * p) ^ 3 ≤ t ^ 3 :=
    pow_le_pow_left₀ (by positivity) hpt' 3
  have hmul := mul_le_mul_of_nonneg_left hcube hp.le
  have hprod : (100 * p) ^ 4 ≤ p * n := by
    rw [hn]
    nlinarith [hmul]
  have hY : 100 * p ≤ Y := by
    by_contra h
    have hlt : Y < 100 * p := lt_of_not_ge h
    have hpow := pow_lt_pow_left₀ hlt (by positivity : 0 ≤ Y)
      (by norm_num : (4 : ℕ) ≠ 0)
    rw [hy4] at hpow
    nlinarith [hprod]
  have hratio : (100 : ℝ) ≤ Y / p := by
    rw [le_div_iff₀ hp]
    dsimp [Y] at hY ⊢
    linarith
  have hj' : j ≤ (23 / 200 : ℝ) * (Y / p) := by
    calc
      j ≤ (23 / 200 : ℝ) * Y / p :=
        (le_div_iff₀ hp).2 (by nlinarith [hj, hKb])
      _ = (23 / 200 : ℝ) * (Y / p) := by ring
  have hthree : (3 : ℝ) ≤ (3 / 100 : ℝ) * (Y / p) := by
    nlinarith [hratio]
  have hsum : 3 + j ≤ (29 / 200 : ℝ) * (Y / p) := by
    linarith
  have hcoef : (29 / 200 : ℝ) < 4 / 5 := by norm_num
  have hratioPos : 0 < Y / p := by positivity
  have hstrict := mul_lt_mul_of_pos_right hcoef hratioPos
  have hfinal : 3 + j < (4 / 5 : ℝ) * (Y / p) :=
    lt_of_le_of_lt hsum hstrict
  simpa [Y, mul_div_assoc] using hfinal

/-- Weighted hK,hA estimates on a left spine in the wide window. -/
theorem left_hKA_survival_wide (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m) (t : ℝ) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hpt : ∀ j, j ≤ m → ((N j).F.p : ℝ) ≤ t / 4000)
    (hmo : ∀ j, j ≤ m → 50 ≤ ((N j).F.p : ℝ) * ((N j).F.q : ℝ))
    (hq3 : ∀ j, j ≤ m → ((N j).F.q : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 23 / 100 *
        Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 23 / 100 *
        Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by
    intro j hj
    have hpR : (0 : ℝ) < (N j).F.p := by exact_mod_cast S.hp j hj
    have hKR : (0 : ℝ) < (N j).F.K := by exact_mod_cast (N j).F.K_pos
    have hK2 : ((N j).F.K : ℝ) ^ 2 =
        4 * ((N j).F.p : ℝ) * ((N j).F.q : ℝ) + 1 := by
      exact_mod_cast (N j).F.K_sq
    exact hK_core_survival_wide _ _ _ t _ hpR hKR hK2 ht ht3
      (hpt j hj) (hmo j hj) (hq3 j hj)
  refine ⟨hK, fun j hj => ?_⟩
  have hpR : (0 : ℝ) < (N j).F.p := by exact_mod_cast S.hp j hj
  have hjj : 2 * ((N j).F.p : ℝ) * j ≤ (N j).F.K := by
    exact_mod_cast left_two_p_j_le n N S j hj
  have h := hA_core_survival_wide _ _ (j : ℝ) _ _ hpR ht ht3
    (hpt j hj) hjj (hK j hj)
  rwa [mul_div_assoc] at h

/-- Weighted hK,hA estimates on a right spine in the wide window. -/
theorem right_hKA_survival_wide (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m) (t : ℝ) (ht : 0 < t)
    (ht3 : (n : ℝ) = t ^ 3)
    (hqt : ∀ j, j ≤ m → ((N j).F.q : ℝ) ≤ t / 4000)
    (hmo : ∀ j, j ≤ m → 50 ≤ ((N j).F.q : ℝ) * ((N j).F.p : ℝ))
    (hp3 : ∀ j, j ≤ m → ((N j).F.p : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 23 / 100 *
        Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 23 / 100 *
        Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by
    intro j hj
    have hqR : (0 : ℝ) < (N j).F.q := by exact_mod_cast S.hq j hj
    have hKR : (0 : ℝ) < (N j).F.K := by exact_mod_cast (N j).F.K_pos
    have hK2 : ((N j).F.K : ℝ) ^ 2 =
        4 * ((N j).F.q : ℝ) * ((N j).F.p : ℝ) + 1 := by
      have h : ((N j).F.K : ℝ) ^ 2 =
          4 * ((N j).F.p : ℝ) * ((N j).F.q : ℝ) + 1 := by
        exact_mod_cast (N j).F.K_sq
      linarith
    exact hK_core_survival_wide _ _ _ t _ hqR hKR hK2 ht ht3
      (hqt j hj) (hmo j hj) (hp3 j hj)
  refine ⟨hK, fun j hj => ?_⟩
  have hqR : (0 : ℝ) < (N j).F.q := by exact_mod_cast S.hq j hj
  have hjj : 2 * ((N j).F.q : ℝ) * j ≤ (N j).F.K := by
    exact_mod_cast right_two_q_j_le n N S j hj
  have h := hA_core_survival_wide _ _ (j : ℝ) _ _ hqR ht ht3
    (hqt j hj) hjj (hK j hj)
  rwa [mul_div_assoc] at h

end Sladkey
end DirichletDivisor
