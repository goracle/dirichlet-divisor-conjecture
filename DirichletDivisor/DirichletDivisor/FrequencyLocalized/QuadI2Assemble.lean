module

public import DirichletDivisor.FrequencyLocalized.QuadI2Split

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

open scoped BigOperators

/-! ### Linear functional `Λ g = ∫ y^j airyPhase(y) · g(y) dy`

Everything in the I2 assembly is linear in the inner factor `g`, so the whole sum over
`t, n, k, m` is handled by `i2Lam_sum`, `i2Lam_const_mul` and `i2Lam_add` over free variables. -/

/-- The outer weight `y^j · airyPhase(y)`. -/
noncomputable def i2Wt (c η4 η3 η0 : ℝ) (j : ℕ) (y : ℝ) : ℂ :=
  (y : ℂ) ^ j * airyPhase c η4 η3 η0 y

theorem i2Wt_continuous (c η4 η3 η0 : ℝ) (j : ℕ) : Continuous (i2Wt c η4 η3 η0 j) :=
  (by fun_prop : Continuous fun y : ℝ => (y : ℂ) ^ j).mul (airyPhase_continuous c η4 η3 η0)

/-- The weighted integral functional. -/
noncomputable def i2Lam (c η4 η3 η0 a b : ℝ) (j : ℕ) (g : ℝ → ℂ) : ℂ :=
  ∫ y in a..b, i2Wt c η4 η3 η0 j y * g y

theorem i2_cont_sum {ι : Type*} (s : Finset ι) (g : ι → ℝ → ℂ)
    (hg : ∀ i ∈ s, Continuous (g i)) : Continuous (fun y => ∑ i ∈ s, g i y) := by
  first
    | exact continuous_finsetSum _ hg
    | exact continuous_finset_sum _ hg

theorem i2Lam_sum {ι : Type*} (c η4 η3 η0 a b : ℝ) (j : ℕ) (s : Finset ι) (g : ι → ℝ → ℂ)
    (hg : ∀ i ∈ s, Continuous (g i)) :
    i2Lam c η4 η3 η0 a b j (fun y => ∑ i ∈ s, g i y) =
      ∑ i ∈ s, i2Lam c η4 η3 η0 a b j (g i) := by
  simp only [i2Lam]
  have hp : ∀ y : ℝ, i2Wt c η4 η3 η0 j y * (∑ i ∈ s, g i y) =
      ∑ i ∈ s, i2Wt c η4 η3 η0 j y * g i y := fun y => Finset.mul_sum _ _ _
  have hint : ∀ i ∈ s, IntervalIntegrable
      (fun y => i2Wt c η4 η3 η0 j y * g i y) MeasureTheory.volume a b := fun i hi =>
    ((i2Wt_continuous c η4 η3 η0 j).mul (hg i hi)).intervalIntegrable _ _
  rw [intervalIntegral.integral_congr (fun y _ => hp y),
    intervalIntegral.integral_finsetSum hint]

theorem i2Lam_const_mul (c η4 η3 η0 a b : ℝ) (j : ℕ) (A : ℂ) (g : ℝ → ℂ) :
    i2Lam c η4 η3 η0 a b j (fun y => A * g y) = A * i2Lam c η4 η3 η0 a b j g := by
  simp only [i2Lam]
  have hp : ∀ y : ℝ, i2Wt c η4 η3 η0 j y * (A * g y) = A * (i2Wt c η4 η3 η0 j y * g y) :=
    fun y => by ring
  rw [intervalIntegral.integral_congr (fun y _ => hp y), intervalIntegral.integral_const_mul]

theorem i2Lam_add (c η4 η3 η0 a b : ℝ) (j : ℕ) (g h : ℝ → ℂ)
    (hg : Continuous g) (hh : Continuous h) :
    i2Lam c η4 η3 η0 a b j (fun y => g y + h y) =
      i2Lam c η4 η3 η0 a b j g + i2Lam c η4 η3 η0 a b j h := by
  simp only [i2Lam]
  have hp : ∀ y : ℝ, i2Wt c η4 η3 η0 j y * (g y + h y) =
      i2Wt c η4 η3 η0 j y * g y + i2Wt c η4 η3 η0 j y * h y := fun y => by ring
  rw [intervalIntegral.integral_congr (fun y _ => hp y)]
  exact intervalIntegral.integral_add
    (((i2Wt_continuous c η4 η3 η0 j).mul hg).intervalIntegrable _ _)
    (((i2Wt_continuous c η4 η3 η0 j).mul hh).intervalIntegrable _ _)

/-! ### The basic term `e(r κ) κ^m`, `κ = p + q y` -/

/-- `y ↦ e(r(p+qy)) (p+qy)^m`. -/
noncomputable def i2TermFn (r p q : ℝ) (m : ℕ) (y : ℝ) : ℂ :=
  Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((p + q * y) * r : ℝ) : ℂ)) *
    ((p + q * y : ℝ) : ℂ) ^ m

theorem i2TermFn_continuous (r p q : ℝ) (m : ℕ) : Continuous (i2TermFn r p q m) := by
  unfold i2TermFn
  fun_prop

/-- The Airy-side value of one basic term. -/
noncomputable def i2Ay (c η4 η3 η0 a b : ℝ) (j : ℕ) (r p q : ℝ) (m : ℕ) : ℂ :=
  i2Lam c η4 η3 η0 a b j (i2TermFn r p q m)

/-- One basic term is a finite combination of pure Airy moments with the linear phase
absorbed into `η3, η0`. -/
theorem i2Ay_eval (c η4 η3 η0 a b : ℝ) (j : ℕ) (r p q : ℝ) (m : ℕ) :
    i2Ay c η4 η3 η0 a b j r p q m =
      ∑ i ∈ Finset.range (m + 1),
        ((m.choose i : ℂ) * (q : ℂ) ^ i * (p : ℂ) ^ (m - i)) *
          ∫ y in a..b, airyPhaseTerm c η4 (η3 + r * q) (η0 + r * p) (j + i) y := by
  unfold i2Ay i2Lam
  have h : ∀ y : ℝ, i2Wt c η4 η3 η0 j y * i2TermFn r p q m y =
      (y : ℂ) ^ j * (((p + q * y : ℝ) : ℂ) ^ m *
        (airyPhase c η4 η3 η0 y *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            (((r * q : ℝ) : ℂ) * (y : ℂ) + ((r * p : ℝ) : ℂ))))) := by
    intro y
    unfold i2Wt i2TermFn
    have he : (2 * (Real.pi : ℂ) * Complex.I * (((p + q * y) * r : ℝ) : ℂ)) =
        2 * (Real.pi : ℂ) * Complex.I * (((r * q : ℝ) : ℂ) * (y : ℂ) + ((r * p : ℝ) : ℂ)) := by
      push_cast; ring
    rw [he]
    ring
  rw [intervalIntegral.integral_congr (fun y _ => h y)]
  exact airy_shifted_poly_integral c η4 η3 η0 (r * q) (r * p) p q a b j m

/-! ### Moment polynomial as a polynomial in `κ` -/

/-- Coefficient of `κ^m` in `momentPoly κ k N`. -/
noncomputable def momentCoef (k m : ℕ) : ℂ :=
  (2 * (Real.pi : ℂ) * Complex.I) ^ m / (m.factorial : ℂ) * (1 / ((k : ℂ) + m + 1))

theorem momentPoly_scaled (κ f : ℝ) (k N : ℕ) :
    momentPoly (κ * f) k N =
      ∑ m ∈ Finset.range N, (momentCoef k m * (f : ℂ) ^ m) * (κ : ℂ) ^ m := by
  unfold momentPoly momentCoef
  refine Finset.sum_congr rfl (fun m _ => ?_)
  push_cast
  ring

theorem momentPoly_plain (κ : ℝ) (k N : ℕ) :
    momentPoly κ k N = ∑ m ∈ Finset.range N, momentCoef k m * (κ : ℂ) ^ m := by
  unfold momentPoly momentCoef
  refine Finset.sum_congr rfl (fun m _ => ?_)
  push_cast
  ring

/-! ### Bottom level: one cell term -/

/-- Whole-cell term function `(A e(rκ)) · momentPoly κ k N`. -/
noncomputable def i2CellFn (A : ℂ) (r p q : ℝ) (k N : ℕ) (y : ℝ) : ℂ :=
  (A * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((p + q * y) * r : ℝ) : ℂ))) *
    momentPoly (p + q * y) k N

theorem i2CellFn_eq (A : ℂ) (r p q : ℝ) (k N : ℕ) :
    i2CellFn A r p q k N =
      fun y => A * ∑ m ∈ Finset.range N, momentCoef k m * i2TermFn r p q m y := by
  funext y
  unfold i2CellFn i2TermFn
  rw [momentPoly_plain]
  simp only [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun m _ => ?_)
  ring

theorem i2CellFn_continuous (A : ℂ) (r p q : ℝ) (k N : ℕ) :
    Continuous (i2CellFn A r p q k N) := by
  rw [i2CellFn_eq]
  exact continuous_const.mul
    (i2_cont_sum _ _ (fun m _ => continuous_const.mul (i2TermFn_continuous r p q m)))

theorem i2Lam_cell (c η4 η3 η0 a b : ℝ) (j : ℕ) (A : ℂ) (r p q : ℝ) (k N : ℕ) :
    i2Lam c η4 η3 η0 a b j (i2CellFn A r p q k N) =
      A * ∑ m ∈ Finset.range N, momentCoef k m * i2Ay c η4 η3 η0 a b j r p q m := by
  rw [i2CellFn_eq, i2Lam_const_mul, i2Lam_sum c η4 η3 η0 a b j (Finset.range N)
    (fun m y => momentCoef k m * i2TermFn r p q m y)
    (fun m _ => continuous_const.mul (i2TermFn_continuous r p q m))]
  congr 1
  refine Finset.sum_congr rfl (fun m _ => ?_)
  rw [i2Lam_const_mul]
  rfl

/-- Fractional-cell term function `(A e(rκ)) · (B · momentPoly (κ f) k N)`. -/
noncomputable def i2FracFn (A B : ℂ) (r f p q : ℝ) (k N : ℕ) (y : ℝ) : ℂ :=
  (A * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((p + q * y) * r : ℝ) : ℂ))) *
    (B * momentPoly ((p + q * y) * f) k N)

theorem i2FracFn_eq (A B : ℂ) (r f p q : ℝ) (k N : ℕ) :
    i2FracFn A B r f p q k N =
      fun y => (A * B) * ∑ m ∈ Finset.range N,
        (momentCoef k m * (f : ℂ) ^ m) * i2TermFn r p q m y := by
  funext y
  unfold i2FracFn i2TermFn
  rw [momentPoly_scaled]
  simp only [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun m _ => ?_)
  ring

theorem i2FracFn_continuous (A B : ℂ) (r f p q : ℝ) (k N : ℕ) :
    Continuous (i2FracFn A B r f p q k N) := by
  rw [i2FracFn_eq]
  exact continuous_const.mul
    (i2_cont_sum _ _ (fun m _ => continuous_const.mul (i2TermFn_continuous r p q m)))

theorem i2Lam_frac (c η4 η3 η0 a b : ℝ) (j : ℕ) (A B : ℂ) (r f p q : ℝ) (k N : ℕ) :
    i2Lam c η4 η3 η0 a b j (i2FracFn A B r f p q k N) =
      (A * B) * ∑ m ∈ Finset.range N,
        (momentCoef k m * (f : ℂ) ^ m) * i2Ay c η4 η3 η0 a b j r p q m := by
  rw [i2FracFn_eq, i2Lam_const_mul, i2Lam_sum c η4 η3 η0 a b j (Finset.range N)
    (fun m y => (momentCoef k m * (f : ℂ) ^ m) * i2TermFn r p q m y)
    (fun m _ => continuous_const.mul (i2TermFn_continuous r p q m))]
  congr 1
  refine Finset.sum_congr rfl (fun m _ => ?_)
  rw [i2Lam_const_mul]
  rfl

end ThreeTen
end DirichletDivisor
