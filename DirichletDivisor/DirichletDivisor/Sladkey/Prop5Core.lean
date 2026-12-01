import DirichletDivisor.Sladkey.StripCrit

set_option linter.style.whitespace false

/-!
# Sladkey: analytic core of "at most one strip per spine"  (`h1_removed` Prop. 5)

With `X = √(Pn)`, `Y = √X`, `A = Y/P` (`A = u^{3/4}` in the note) and `ρ = K/(2Y)`:

* `phi_ge_scaled` : `A (√e − ρ e) ≤ Φ_P(e)`;
* `sqrt_sub_ge`   : `ρ ≤ 0.078`, `1 ≤ e ≤ 7.5` ⇒ `√e − ρ e ≥ 0.92`;
* `Phi_gt`        : `3 + j < 0.92 A` ⇒ `3 + j < Φ_P(e)`;
* `no_second_strip` : `g > −3 − j` and `g ≤ −Φ_P(e)` are contradictory;
* `spine_numeric` : `s ≥ 10` (`s = u^{1/4}`), `j ≤ 0.78 s²` ⇒ `3 + j < 0.92 s³`.

(The note writes `Φ ≥ u^{3/4}√e − ρe`; the correct scaling is `u^{3/4}(√e − ρe)`, which is what is
used, and gives the same `0.92 u^{3/4}`.)
-/

namespace DirichletDivisor
namespace Sladkey

theorem phi_ge_scaled (n P K : ℕ) (e : ℝ) (hP : 0 < P) (hn : 0 < n) (he : 0 ≤ e) :
    (Real.sqrt (Real.sqrt ((P : ℝ) * n)) / (P : ℝ)) *
        (Real.sqrt e - ((K : ℝ) / (2 * Real.sqrt (Real.sqrt ((P : ℝ) * n)))) * e) ≤
      Phi n P K e := by
  have hPR : (0 : ℝ) < P := by exact_mod_cast hP
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hXpos : 0 < (P : ℝ) * n := mul_pos hPR hnR
  have hX : 0 < Real.sqrt ((P : ℝ) * n) := Real.sqrt_pos.mpr hXpos
  have hY : 0 < Real.sqrt (Real.sqrt ((P : ℝ) * n)) := Real.sqrt_pos.mpr hX
  have hY2 : Real.sqrt (Real.sqrt ((P : ℝ) * n)) ^ 2 = Real.sqrt ((P : ℝ) * n) :=
    Real.sq_sqrt hX.le
  have hE : Real.sqrt e ^ 2 = e := Real.sq_sqrt he
  have hsq : (2 * Real.sqrt (Real.sqrt ((P : ℝ) * n)) * Real.sqrt e) ^ 2 =
      4 * Real.sqrt ((P : ℝ) * n) * e := by
    rw [mul_pow, mul_pow, hY2, hE]; ring
  have h1 : 2 * Real.sqrt (Real.sqrt ((P : ℝ) * n)) * Real.sqrt e ≤
      Real.sqrt (4 * Real.sqrt ((P : ℝ) * n) * e + e ^ 2) := by
    calc 2 * Real.sqrt (Real.sqrt ((P : ℝ) * n)) * Real.sqrt e
        = Real.sqrt ((2 * Real.sqrt (Real.sqrt ((P : ℝ) * n)) * Real.sqrt e) ^ 2) :=
          (Real.sqrt_sq (by positivity)).symm
      _ ≤ Real.sqrt (4 * Real.sqrt ((P : ℝ) * n) * e + e ^ 2) :=
          Real.sqrt_le_sqrt (by rw [hsq]; nlinarith [sq_nonneg e])
  have heq : (Real.sqrt (Real.sqrt ((P : ℝ) * n)) / (P : ℝ)) *
        (Real.sqrt e - ((K : ℝ) / (2 * Real.sqrt (Real.sqrt ((P : ℝ) * n)))) * e) =
      (2 * Real.sqrt (Real.sqrt ((P : ℝ) * n)) * Real.sqrt e - (K : ℝ) * e) / (2 * (P : ℝ)) := by
    have hYne := hY.ne'
    have hPne := hPR.ne'
    first | (field_simp; ring) | field_simp
  rw [heq]
  unfold Phi
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith [h1, hPR, mul_nonneg (sub_nonneg.2 h1) hPR.le]

theorem sqrt_sub_ge (ρ e : ℝ) (hρ : ρ ≤ 39 / 500) (he1 : 1 ≤ e) (he2 : e ≤ 15 / 2) :
    (92 / 100 : ℝ) ≤ Real.sqrt e - ρ * e := by
  have he0 : 0 ≤ e := by linarith
  have hy0 : 0 ≤ Real.sqrt e := Real.sqrt_nonneg e
  have hy2 : Real.sqrt e ^ 2 = e := Real.sq_sqrt he0
  have hy1 : 1 ≤ Real.sqrt e := by
    by_contra h
    push_neg at h
    nlinarith
  have hy3 : Real.sqrt e ≤ 11 / 4 := by
    by_contra h
    push_neg at h
    nlinarith
  have hρe : ρ * e ≤ 39 / 500 * e := mul_le_mul_of_nonneg_right hρ he0
  nlinarith [mul_nonneg (sub_nonneg.2 hy1) (sub_nonneg.2 hy3)]

theorem Phi_gt (n P K : ℕ) (e j A : ℝ) (hP : 0 < P) (hn : 0 < n) (he1 : 1 ≤ e) (he2 : e ≤ 15 / 2)
    (hρ : (K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt ((P : ℝ) * n)))
    (hA : A = Real.sqrt (Real.sqrt ((P : ℝ) * n)) / (P : ℝ))
    (hj : 3 + j < 92 / 100 * A) : 3 + j < Phi n P K e := by
  have hPR : (0 : ℝ) < P := by exact_mod_cast hP
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hX : 0 < Real.sqrt ((P : ℝ) * n) := Real.sqrt_pos.mpr (mul_pos hPR hnR)
  have hY : 0 < Real.sqrt (Real.sqrt ((P : ℝ) * n)) := Real.sqrt_pos.mpr hX
  have hApos : 0 < A := by rw [hA]; positivity
  have hρ' : (K : ℝ) / (2 * Real.sqrt (Real.sqrt ((P : ℝ) * n))) ≤ 39 / 500 := by
    rw [div_le_iff₀ (by positivity)]
    linarith
  have h1 := sqrt_sub_ge _ e hρ' he1 he2
  have h2 := phi_ge_scaled n P K e hP hn (by linarith)
  rw [← hA] at h2
  have h3 : A * (92 / 100) ≤ A * (Real.sqrt e - ((K : ℝ) /
      (2 * Real.sqrt (Real.sqrt ((P : ℝ) * n)))) * e) := mul_le_mul_of_nonneg_left h1 hApos.le
  linarith

/-- A second strip is impossible: `g > −3 − j` and `g ≤ −Φ_P(e)` contradict `Φ_P(e) > 3 + j`. -/
theorem no_second_strip (n P K : ℕ) (e j A g : ℝ) (hP : 0 < P) (hn : 0 < n) (he1 : 1 ≤ e)
    (he2 : e ≤ 15 / 2) (hρ : (K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt ((P : ℝ) * n)))
    (hA : A = Real.sqrt (Real.sqrt ((P : ℝ) * n)) / (P : ℝ)) (hj : 3 + j < 92 / 100 * A)
    (hg : -3 - j < g) (hfire : g ≤ -Phi n P K e) : False := by
  have := Phi_gt n P K e j A hP hn he1 he2 hρ hA hj
  linarith

theorem spine_numeric (s j : ℝ) (hs : 10 ≤ s) (hj : j ≤ 39 / 50 * s ^ 2) :
    3 + j < 92 / 100 * s ^ 3 := by
  nlinarith [mul_nonneg (sq_nonneg s) (sub_nonneg.2 hs), sq_nonneg s,
    mul_nonneg (by linarith : (0 : ℝ) ≤ s - 10) (by linarith : (0 : ℝ) ≤ s + 10)]



/--
The survival-lineage bound is slightly weaker than the original 0.078
strip constant: it gives rho <= 0.1613. The corresponding uniform lower
bound on the radical expression is still 0.837, sufficient when the
depth estimate is expressed as 3+j < 0.837 A.
-/
theorem sqrt_sub_ge_survival
    (ρ e : ℝ) (hρ0 : 0 ≤ ρ) (hρ : ρ ≤ 1613 / 10000)
    (he1 : 1 ≤ e) (he2 : e ≤ 15 / 2) :
    (837 / 1000 : ℝ) ≤ Real.sqrt e - ρ * e := by
  have he0 : 0 ≤ e := by linarith
  have hy := Real.sqrt_nonneg e
  have hy2 : Real.sqrt e ^ 2 = e := Real.sq_sqrt he0
  have hy1 : 1 ≤ Real.sqrt e := by
    by_contra h
    push_neg at h
    nlinarith
  have hy3 : Real.sqrt e ≤ 11 / 4 := by
    have h := Real.sqrt_le_sqrt he2
    nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ (15 : ℝ) / 2)]
  have hsum : Real.sqrt e + 1 ≤ 15 / 4 := by linarith
  have hprod : ρ * (Real.sqrt e + 1) ≤
      (1613 / 10000 : ℝ) * (15 / 4) := by
    exact mul_le_mul hρ hsum (by positivity) (by positivity)
  have hnonneg :
      0 ≤ 1 - ρ * (Real.sqrt e + 1) := by
    norm_num at *
    nlinarith
  have hfactor : 0 ≤ (Real.sqrt e - 1) *
      (1 - ρ * (Real.sqrt e + 1)) :=
    mul_nonneg (by linarith) hnonneg
  have hidentity :
      Real.sqrt e - ρ * e =
        (1 - ρ) + (Real.sqrt e - 1) *
          (1 - ρ * (Real.sqrt e + 1)) := by
    calc
      Real.sqrt e - ρ * e =
          Real.sqrt e - ρ * (Real.sqrt e) ^ 2 := by rw [hy2]
      _ = (1 - ρ) + (Real.sqrt e - 1) *
          (1 - ρ * (Real.sqrt e + 1)) := by ring
  rw [hidentity]
  have hρlarge : 1 - ρ ≥ (8387 / 10000 : ℝ) := by linarith
  norm_num
  linarith [hfactor, hρlarge]

/-- Phi lower bound at the survival constant 0.1613. -/
theorem Phi_gt_survival
    (n P K : ℕ) (e j A : ℝ) (hP : 0 < P) (hn : 0 < n)
    (he1 : 1 ≤ e) (he2 : e ≤ 15 / 2)
    (hK : (K : ℝ) ≤ (3226 / 10000) *
      Real.sqrt (Real.sqrt ((P : ℝ) * n)))
    (hA : A = Real.sqrt (Real.sqrt ((P : ℝ) * n)) / (P : ℝ))
    (hj : 3 + j < (837 / 1000 : ℝ) * A) :
    3 + j < Phi n P K e := by
  have hPR : (0 : ℝ) < P := by exact_mod_cast hP
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hY : 0 < Real.sqrt (Real.sqrt ((P : ℝ) * n)) :=
    Real.sqrt_pos.2 (Real.sqrt_pos.2 (mul_pos hPR hnR))
  have hApos : 0 < A := by rw [hA]; positivity
  have hρ : (K : ℝ) /
      (2 * Real.sqrt (Real.sqrt ((P : ℝ) * n))) ≤
        (1613 / 10000 : ℝ) := by
    rw [div_le_iff₀ (by positivity)]
    nlinarith
  have hRad := sqrt_sub_ge_survival
    ((K : ℝ) / (2 * Real.sqrt (Real.sqrt ((P : ℝ) * n)))) e
    (by positivity) hρ he1 he2
  have hScaled := phi_ge_scaled n P K e hP hn (by linarith)
  rw [← hA] at hScaled
  have hmul :
      A * (837 / 1000 : ℝ) ≤
        A * (Real.sqrt e -
          ((K : ℝ) /
            (2 * Real.sqrt (Real.sqrt ((P : ℝ) * n))) * e)) :=
    mul_le_mul_of_nonneg_left hRad hApos.le
  linarith

/-- The no-second-strip contradiction at the survival constant. -/
theorem no_second_strip_survival
    (n P K : ℕ) (e j A g : ℝ)
    (hP : 0 < P) (hn : 0 < n)
    (he1 : 1 ≤ e) (he2 : e ≤ 15 / 2)
    (hK : (K : ℝ) ≤ (3226 / 10000) *
      Real.sqrt (Real.sqrt ((P : ℝ) * n)))
    (hA : A = Real.sqrt (Real.sqrt ((P : ℝ) * n)) / (P : ℝ))
    (hj : 3 + j < (837 / 1000 : ℝ) * A)
    (hg : -3 - j < g)
    (hfire : g ≤ -Phi n P K e) :
    False := by
  have hPhi := Phi_gt_survival n P K e j A hP hn he1 he2 hK hA hj
  linarith




/-- The wider survival constant rho <= 1/5 still leaves a uniform 4/5
margin in the radical expression for 1 <= e <= 15/2. -/
theorem sqrt_sub_ge_survival_wide
    (rho e : ℝ) (hrho0 : 0 ≤ rho) (hrho : rho ≤ 1 / 5)
    (he1 : 1 ≤ e) (he2 : e ≤ 15 / 2) :
    (4 / 5 : ℝ) ≤ Real.sqrt e - rho * e := by
  have he0 : 0 ≤ e := by linarith
  have hy0 : 0 ≤ Real.sqrt e := Real.sqrt_nonneg _
  have hy2 : Real.sqrt e ^ 2 = e := Real.sq_sqrt he0
  have hy1 : 1 ≤ Real.sqrt e := by
    by_contra h
    push_neg at h
    nlinarith
  have hy3 : Real.sqrt e ≤ 11 / 4 := by
    have h := Real.sqrt_le_sqrt he2
    nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ (15 : ℝ) / 2)]
  have hsum : Real.sqrt e + 1 ≤ 15 / 4 := by linarith
  have hprod : rho * (Real.sqrt e + 1) ≤ (1 / 5 : ℝ) * (15 / 4) := by
    exact mul_le_mul hrho hsum (by positivity) (by positivity)
  have hnonneg : 0 ≤ 1 - rho * (Real.sqrt e + 1) := by
    norm_num at *
    nlinarith
  have hfactor : 0 ≤ (Real.sqrt e - 1) *
      (1 - rho * (Real.sqrt e + 1)) :=
    mul_nonneg (by linarith) hnonneg
  have hidentity :
      Real.sqrt e - rho * e =
        (1 - rho) + (Real.sqrt e - 1) *
          (1 - rho * (Real.sqrt e + 1)) := by
    calc
      Real.sqrt e - rho * e =
          Real.sqrt e - rho * (Real.sqrt e) ^ 2 := by rw [hy2]
      _ = (1 - rho) + (Real.sqrt e - 1) *
          (1 - rho * (Real.sqrt e + 1)) := by ring
  rw [hidentity]
  have hbase : 1 - rho ≥ (4 / 5 : ℝ) := by linarith
  linarith [hfactor, hbase]

/-- Phi lower bound for the uniform K <= 0.4 sqrt(sqrt(P*n)) condition. -/
theorem Phi_gt_survival_wide
    (n P K : ℕ) (e j A : ℝ) (hP : 0 < P) (hn : 0 < n)
    (he1 : 1 ≤ e) (he2 : e ≤ 15 / 2)
    (hK : (K : ℝ) ≤ (2 / 5 : ℝ) *
      Real.sqrt (Real.sqrt ((P : ℝ) * n)))
    (hA : A = Real.sqrt (Real.sqrt ((P : ℝ) * n)) / (P : ℝ))
    (hj : 3 + j < (4 / 5 : ℝ) * A) :
    3 + j < Phi n P K e := by
  have hPR : (0 : ℝ) < P := by exact_mod_cast hP
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hY : 0 < Real.sqrt (Real.sqrt ((P : ℝ) * n)) :=
    Real.sqrt_pos.2 (Real.sqrt_pos.2 (mul_pos hPR hnR))
  have hApos : 0 < A := by rw [hA]; positivity
  have hrho : (K : ℝ) /
      (2 * Real.sqrt (Real.sqrt ((P : ℝ) * n))) ≤ (1 / 5 : ℝ) := by
    rw [div_le_iff₀ (by positivity)]
    nlinarith
  have hRad := sqrt_sub_ge_survival_wide
    ((K : ℝ) / (2 * Real.sqrt (Real.sqrt ((P : ℝ) * n)))) e
    (by positivity) hrho he1 he2
  have hScaled := phi_ge_scaled n P K e hP hn (by linarith)
  rw [← hA] at hScaled
  have hmul :
      A * (4 / 5 : ℝ) ≤
        A * (Real.sqrt e -
          ((K : ℝ) /
            (2 * Real.sqrt (Real.sqrt ((P : ℝ) * n))) * e)) :=
    mul_le_mul_of_nonneg_left hRad hApos.le
  linarith

/-- No second strip under the uniform survival constant. -/
theorem no_second_strip_survival_wide
    (n P K : ℕ) (e j A g : ℝ)
    (hP : 0 < P) (hn : 0 < n)
    (he1 : 1 ≤ e) (he2 : e ≤ 15 / 2)
    (hK : (K : ℝ) ≤ (2 / 5 : ℝ) *
      Real.sqrt (Real.sqrt ((P : ℝ) * n)))
    (hA : A = Real.sqrt (Real.sqrt ((P : ℝ) * n)) / (P : ℝ))
    (hj : 3 + j < (4 / 5 : ℝ) * A)
    (hg : -3 - j < g)
    (hfire : g ≤ -Phi n P K e) :
    False := by
  have hPhi := Phi_gt_survival_wide n P K e j A hP hn he1 he2 hK hA hj
  linarith




/--
A child whose Farey parameter satisfies K_child <= 2D inherits the uniform
0.4 bound from the parent's entry inequality 25D <= sqrt(n/D).
-/
theorem entry_K_le_of_parent_kappa
    (n D K : ℕ) (hD : 0 < D) (hK : K ≤ 2 * D)
    (hκ : 25 * (D : ℝ) ≤ Real.sqrt ((n : ℝ) / (D : ℝ))) :
    (K : ℝ) ≤ (2 / 5 : ℝ) *
      Real.sqrt (Real.sqrt ((D : ℝ) * n)) := by
  let d : ℝ := (D : ℝ)
  let s : ℝ := Real.sqrt ((n : ℝ) / d)
  let Y : ℝ := Real.sqrt (Real.sqrt (d * n))
  have hd : 0 < d := by dsimp [d]; exact_mod_cast hD
  have hs2 : s ^ 2 = (n : ℝ) / d := by
    dsimp [s]
    exact Real.sq_sqrt (by positivity)
  have hroot : Real.sqrt (d * n) = d * s := by
    have hsq : d * n = (d * s) ^ 2 := by
      rw [mul_pow, hs2]
      field_simp
    rw [hsq, Real.sqrt_sq (by positivity)]
  have hY2 : Y ^ 2 = d * s := by
    dsimp [Y]
    rw [Real.sq_sqrt (Real.sqrt_nonneg (d * n)), hroot]
  have hκ' : 25 * d ≤ s := by
    dsimp [d, s] at *
    exact hκ
  have hmul : 25 * d ^ 2 ≤ Y ^ 2 := by
    have hm := mul_le_mul_of_nonneg_left hκ' hd.le
    rw [hY2]
    nlinarith
  have h5 : 5 * d ≤ Y := by
    by_contra h
    have hlt : Y < 5 * d := lt_of_not_ge h
    have hsquare := mul_self_lt_mul_self (by positivity : 0 ≤ Y) hlt
    nlinarith [hmul]
  have hKcast : (K : ℝ) ≤ 2 * d := by
    dsimp [d]
    exact_mod_cast hK
  change (K : ℝ) ≤ (2 / 5 : ℝ) * Y
  nlinarith [hKcast, h5]

/-- The existing 0.1613 survival depth leaves the uniform 0.8 margin
whenever X >= 5, including at the spine head j=0. -/
theorem survival_depth_margin_wide
    (X j : ℝ) (hX : 5 ≤ X)
    (hj : j ≤ (1613 / 10000 : ℝ) * X) :
    3 + j < (4 / 5 : ℝ) * X := by
  norm_num
  nlinarith


end Sladkey
end DirichletDivisor
