import DirichletDivisor.Sladkey.EPlusMinus

set_option linter.style.whitespace false

/-!
# Sladkey: an exact formula for `E`, hence the Taylor-type bound without calculus

`E(t) = t + f(t) − 2√(nD)` (`E⁻` at `t₀`, `E⁺` at `t₅`; see `EPlusMinus`).  Put `σ = √(n/D)`,
`a = K + 2p`, `T = aσ` (the minimiser of `F₀`) and `s = √(t² − 4pn)`.  The hyperbola identity
`(Tt − c)² − σ²s² = c (T − t)²` (`c = 4pn`) gives the **exact** formula

    E(t) · σ · (T t − 4pn + σ s)  =  2 n (T − t)².

No derivative or Taylor remainder is needed.  Since `s ≥ 0`, `E ≥ 0`:

    E(t) · σ · (T t − 4pn)  ≤  2 n (T − t)²,

i.e. `E ≤ 2n θ² / (σ (n/D − Tθ))` with `θ = T − t`, the form used to bound `E⁻` (`h1_removed` Lemma 3,
`left_child_offset` Lemma 2) and `E⁺`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- Pure algebra behind the exact formula (`n = Dσ²`, `s² = t² − 4pn`, `a² = 4pD + 1`). -/
theorem E_identity (p D K n s t σ : ℝ) (hp : 0 < p) (hT : (K + 2 * p) ^ 2 = 4 * p * D + 1)
    (hn : n = D * σ ^ 2) (hs2 : s ^ 2 = t ^ 2 - 4 * p * n) :
    (t + (K * t - s) / (2 * p) - 2 * (D * σ)) *
        (σ * (((K + 2 * p) * σ) * t - 4 * p * n + σ * s)) =
      2 * n * (((K + 2 * p) * σ) - t) ^ 2 := by
  subst hn
  have hp0 : p ≠ 0 := hp.ne'
  have step2 : ((K + 2 * p) * t - s - 4 * p * D * σ) * ((K + 2 * p) * t + s - 4 * p * D * σ) =
      4 * p * D * (t - (K + 2 * p) * σ) ^ 2 := by
    linear_combination (t ^ 2 - 4 * p * D * σ ^ 2) * hT - hs2
  have e : t + (K * t - s) / (2 * p) - 2 * (D * σ) =
      ((K + 2 * p) * t - s - 4 * p * D * σ) / (2 * p) := by
    field_simp; ring
  have e2 : σ * (((K + 2 * p) * σ) * t - 4 * p * (D * σ ^ 2) + σ * s) =
      σ ^ 2 * ((K + 2 * p) * t + s - 4 * p * D * σ) := by ring
  rw [e, e2]
  have h3 : ((K + 2 * p) * t - s - 4 * p * D * σ) / (2 * p) *
      (σ ^ 2 * ((K + 2 * p) * t + s - 4 * p * D * σ)) =
      σ ^ 2 / (2 * p) * (((K + 2 * p) * t - s - 4 * p * D * σ) *
        ((K + 2 * p) * t + s - 4 * p * D * σ)) := by ring
  rw [h3, step2]
  field_simp
  ring

/-- `E` for a Farey pair: the exact formula, with `σ = √(n/D)`, `s = √(t² − 4pn)`. -/
theorem Eof_identity (F : Farey) (n t : ℝ) (hp : 0 < F.p) (hn : 0 ≤ n)
    (hdisc : 4 * (F.p : ℝ) * n ≤ t ^ 2) :
    Eof F n t * (Real.sqrt (n / (F.D : ℝ)) *
        ((((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ))) * t - 4 * (F.p : ℝ) * n +
          Real.sqrt (n / (F.D : ℝ)) * Real.sqrt (t ^ 2 - 4 * (F.p : ℝ) * n))) =
      2 * n * ((((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ))) - t) ^ 2 := by
  have hpR : (0 : ℝ) < F.p := by exact_mod_cast hp
  have hK2R : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * (F.q : ℝ) + 1 := by exact_mod_cast F.K_sq
  have hDR : (F.D : ℝ) = (F.p : ℝ) + (F.q : ℝ) + (F.K : ℝ) := by exact_mod_cast F.D_eq
  have hDpos : (0 : ℝ) < F.D := by
    have : 0 < F.D := lt_of_lt_of_le hp F.p_lt_D.le
    exact_mod_cast this
  have hT : ((F.K : ℝ) + 2 * (F.p : ℝ)) ^ 2 = 4 * (F.p : ℝ) * (F.D : ℝ) + 1 := by
    rw [hDR]; linear_combination hK2R
  have hσ2 : Real.sqrt (n / (F.D : ℝ)) ^ 2 = n / (F.D : ℝ) := Real.sq_sqrt (by positivity)
  have hnσ : n = (F.D : ℝ) * Real.sqrt (n / (F.D : ℝ)) ^ 2 := by
    rw [hσ2]; field_simp
  have hr : Real.sqrt (n * (F.D : ℝ)) = (F.D : ℝ) * Real.sqrt (n / (F.D : ℝ)) := by
    rw [mul_comm n]; exact (mul_sqrt_div (F.D : ℝ) n hDpos).symm
  have hs2 : Real.sqrt (t ^ 2 - 4 * (F.p : ℝ) * n) ^ 2 = t ^ 2 - 4 * (F.p : ℝ) * n :=
    Real.sq_sqrt (by linarith)
  have := E_identity (F.p : ℝ) (F.D : ℝ) (F.K : ℝ) n (Real.sqrt (t ^ 2 - 4 * (F.p : ℝ) * n)) t
    (Real.sqrt (n / (F.D : ℝ))) hpR hT hnσ hs2
  unfold Eof fOf
  rw [hr]
  linear_combination this

/-- **Upper bound for `E`** (multiplied out): `E · σ · (T t − 4pn) ≤ 2n(T − t)²`. -/
theorem Eof_le_mul (F : Farey) (n t : ℝ) (hp : 0 < F.p) (hn : 0 ≤ n) (ht : 0 ≤ t)
    (hdisc : 4 * (F.p : ℝ) * n ≤ t ^ 2) :
    Eof F n t * (Real.sqrt (n / (F.D : ℝ)) *
        ((((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ))) * t - 4 * (F.p : ℝ) * n)) ≤
      2 * n * ((((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ))) - t) ^ 2 := by
  have hid := Eof_identity F n t hp hn hdisc
  have hE := Eof_nonneg F n t hp hn ht hdisc
  have hσ := Real.sqrt_nonneg (n / (F.D : ℝ))
  have hs := Real.sqrt_nonneg (t ^ 2 - 4 * (F.p : ℝ) * n)
  have : 0 ≤ Eof F n t * (Real.sqrt (n / (F.D : ℝ)) *
      (Real.sqrt (n / (F.D : ℝ)) * Real.sqrt (t ^ 2 - 4 * (F.p : ℝ) * n))) := by positivity
  nlinarith [hid, this]

/-- Division form, when `T t > 4pn` (i.e. `n/D > Tθ`). -/
theorem Eof_le_div (F : Farey) (n t : ℝ) (hp : 0 < F.p) (hn : 0 < n) (ht : 0 ≤ t)
    (hdisc : 4 * (F.p : ℝ) * n ≤ t ^ 2)
    (hpos : 4 * (F.p : ℝ) * n <
      (((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ))) * t) :
    Eof F n t ≤ 2 * n * ((((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ))) - t) ^ 2 /
      (Real.sqrt (n / (F.D : ℝ)) *
        ((((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ))) * t - 4 * (F.p : ℝ) * n)) := by
  have hDpos : (0 : ℝ) < F.D := by
    have : 0 < F.D := lt_of_lt_of_le hp F.p_lt_D.le
    exact_mod_cast this
  have hσpos : 0 < Real.sqrt (n / (F.D : ℝ)) := Real.sqrt_pos.mpr (by positivity)
  rw [le_div_iff₀ (mul_pos hσpos (by linarith))]
  exact Eof_le_mul F n t hp hn.le ht hdisc

end Sladkey
end DirichletDivisor
