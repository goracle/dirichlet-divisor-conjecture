module

public import DirichletDivisor.FrequencyLocalized.QuadI2Assemble

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

open scoped BigOperators

/-! ### The x-side moment function and its Airy-side value -/

/-- The explicit moment polynomial of `∫₀^w x^s e(κ x) dx` at `κ = p + q y`, built from the
whole-cell and fractional-cell term functions. -/
noncomputable def i2MomFn (w p q : ℝ) (s N : ℕ) (y : ℝ) : ℂ :=
  (∑ n ∈ Finset.range ⌊w⌋₊, ∑ k ∈ Finset.range (s + 1),
      i2CellFn ((s.choose k : ℂ) * (n : ℂ) ^ (s - k)) (n : ℝ) p q k N y) +
    ∑ k ∈ Finset.range (s + 1),
      i2FracFn ((s.choose k : ℂ) * ((⌊w⌋₊ : ℝ) : ℂ) ^ (s - k))
        (((w - ⌊w⌋₊ : ℝ) : ℂ) ^ (k + 1)) (⌊w⌋₊ : ℝ) (w - ⌊w⌋₊) p q k N y

/-- The Airy-side value of `i2MomFn`. -/
noncomputable def i2AiryMom (c η4 η3 η0 a b : ℝ) (j : ℕ) (w p q : ℝ) (s N : ℕ) : ℂ :=
  (∑ n ∈ Finset.range ⌊w⌋₊, ∑ k ∈ Finset.range (s + 1),
      ((s.choose k : ℂ) * (n : ℂ) ^ (s - k)) *
        ∑ m ∈ Finset.range N,
          momentCoef k m * i2Ay c η4 η3 η0 a b j (n : ℝ) p q m) +
    ∑ k ∈ Finset.range (s + 1),
      (((s.choose k : ℂ) * ((⌊w⌋₊ : ℝ) : ℂ) ^ (s - k)) *
          (((w - ⌊w⌋₊ : ℝ) : ℂ) ^ (k + 1))) *
        ∑ m ∈ Finset.range N,
          (momentCoef k m * ((w - ⌊w⌋₊ : ℝ) : ℂ) ^ m) *
            i2Ay c η4 η3 η0 a b j (⌊w⌋₊ : ℝ) p q m

theorem i2MomFn_continuous (w p q : ℝ) (s N : ℕ) : Continuous (i2MomFn w p q s N) := by
  unfold i2MomFn
  refine Continuous.add ?_ ?_
  · exact i2_cont_sum (Finset.range ⌊w⌋₊)
      (fun n y => ∑ k ∈ Finset.range (s + 1),
        i2CellFn ((s.choose k : ℂ) * (n : ℂ) ^ (s - k)) (n : ℝ) p q k N y)
      (fun n _ => i2_cont_sum _ _ (fun k _ => i2CellFn_continuous _ _ _ _ _ _))
  · exact i2_cont_sum (Finset.range (s + 1))
      (fun k y => i2FracFn ((s.choose k : ℂ) * ((⌊w⌋₊ : ℝ) : ℂ) ^ (s - k))
        (((w - ⌊w⌋₊ : ℝ) : ℂ) ^ (k + 1)) (⌊w⌋₊ : ℝ) (w - ⌊w⌋₊) p q k N y)
      (fun k _ => i2FracFn_continuous _ _ _ _ _ _ _ _)

theorem i2Lam_momFn (c η4 η3 η0 a b : ℝ) (j : ℕ) (w p q : ℝ) (s N : ℕ) :
    i2Lam c η4 η3 η0 a b j (i2MomFn w p q s N) =
      i2AiryMom c η4 η3 η0 a b j w p q s N := by
  have h1 : Continuous (fun y => ∑ n ∈ Finset.range ⌊w⌋₊, ∑ k ∈ Finset.range (s + 1),
      i2CellFn ((s.choose k : ℂ) * (n : ℂ) ^ (s - k)) (n : ℝ) p q k N y) :=
    i2_cont_sum (Finset.range ⌊w⌋₊)
      (fun n y => ∑ k ∈ Finset.range (s + 1),
        i2CellFn ((s.choose k : ℂ) * (n : ℂ) ^ (s - k)) (n : ℝ) p q k N y)
      (fun n _ => i2_cont_sum _ _ (fun k _ => i2CellFn_continuous _ _ _ _ _ _))
  have h2 : Continuous (fun y => ∑ k ∈ Finset.range (s + 1),
      i2FracFn ((s.choose k : ℂ) * ((⌊w⌋₊ : ℝ) : ℂ) ^ (s - k))
        (((w - ⌊w⌋₊ : ℝ) : ℂ) ^ (k + 1)) (⌊w⌋₊ : ℝ) (w - ⌊w⌋₊) p q k N y) :=
    i2_cont_sum (Finset.range (s + 1))
      (fun k y => i2FracFn ((s.choose k : ℂ) * ((⌊w⌋₊ : ℝ) : ℂ) ^ (s - k))
        (((w - ⌊w⌋₊ : ℝ) : ℂ) ^ (k + 1)) (⌊w⌋₊ : ℝ) (w - ⌊w⌋₊) p q k N y)
      (fun k _ => i2FracFn_continuous _ _ _ _ _ _ _ _)
  have hsplit : i2MomFn w p q s N = fun y => (∑ n ∈ Finset.range ⌊w⌋₊,
      ∑ k ∈ Finset.range (s + 1),
        i2CellFn ((s.choose k : ℂ) * (n : ℂ) ^ (s - k)) (n : ℝ) p q k N y) +
      ∑ k ∈ Finset.range (s + 1),
        i2FracFn ((s.choose k : ℂ) * ((⌊w⌋₊ : ℝ) : ℂ) ^ (s - k))
          (((w - ⌊w⌋₊ : ℝ) : ℂ) ^ (k + 1)) (⌊w⌋₊ : ℝ) (w - ⌊w⌋₊) p q k N y := by
    funext y
    rfl
  rw [hsplit, i2Lam_add c η4 η3 η0 a b j _ _ h1 h2]
  unfold i2AiryMom
  congr 1
  · rw [i2Lam_sum c η4 η3 η0 a b j _ _ (fun n _ =>
      i2_cont_sum _ _ (fun k _ => i2CellFn_continuous _ _ _ _ _ _))]
    refine Finset.sum_congr rfl (fun n _ => ?_)
    rw [i2Lam_sum c η4 η3 η0 a b j _ _ (fun k _ => i2CellFn_continuous _ _ _ _ _ _)]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    exact i2Lam_cell c η4 η3 η0 a b j _ _ p q k N
  · rw [i2Lam_sum c η4 η3 η0 a b j _ _ (fun k _ => i2FracFn_continuous _ _ _ _ _ _ _ _)]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    exact i2Lam_frac c η4 η3 η0 a b j _ _ _ _ p q k N

/-- The Taylor coefficient `(-(2πiβ))^t / t!`. -/
noncomputable def i2CT (β : ℝ) (t : ℕ) : ℂ :=
  (-(2 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) ^ t / (t.factorial : ℂ)

/-- The x-side polynomial in `y`: the Taylor sum of moment functions. -/
noncomputable def i2PFn (β w p q : ℝ) (T N : ℕ) (y : ℝ) : ℂ :=
  ∑ t ∈ Finset.range T, i2CT β t * i2MomFn w p q (2 * t) N y

/-- Its Airy-side value. -/
noncomputable def i2AiryP (c η4 η3 η0 a b : ℝ) (j : ℕ) (β w p q : ℝ) (T N : ℕ) : ℂ :=
  ∑ t ∈ Finset.range T, i2CT β t * i2AiryMom c η4 η3 η0 a b j w p q (2 * t) N

theorem i2PFn_continuous (β w p q : ℝ) (T N : ℕ) : Continuous (i2PFn β w p q T N) := by
  unfold i2PFn
  exact i2_cont_sum _ (fun t y => i2CT β t * i2MomFn w p q (2 * t) N y)
    (fun t _ => continuous_const.mul (i2MomFn_continuous w p q (2 * t) N))

theorem i2Lam_PFn (c η4 η3 η0 a b : ℝ) (j : ℕ) (β w p q : ℝ) (T N : ℕ) :
    i2Lam c η4 η3 η0 a b j (i2PFn β w p q T N) =
      i2AiryP c η4 η3 η0 a b j β w p q T N := by
  have hfun : i2PFn β w p q T N =
      fun y => ∑ t ∈ Finset.range T, i2CT β t * i2MomFn w p q (2 * t) N y := by
    funext y; rfl
  rw [hfun, i2Lam_sum c η4 η3 η0 a b j (Finset.range T)
    (fun t y => i2CT β t * i2MomFn w p q (2 * t) N y) (fun t _ =>
      continuous_const.mul (i2MomFn_continuous w p q (2 * t) N))]
  unfold i2AiryP
  refine Finset.sum_congr rfl (fun t _ => ?_)
  rw [i2Lam_const_mul, i2Lam_momFn]

/-! ### The x-side error -/

/-- Total pointwise error of the x-side: quadratic-phase Taylor tail plus the moment errors. -/
noncomputable def i2XErr (β w ρ : ℝ) (T N : ℕ) : ℝ :=
  w * (2 * (2 * Real.pi * |β| * w ^ 2) ^ T / (T.factorial : ℝ)) +
    ∑ t ∈ Finset.range T, ‖i2CT β t‖ *
      (((⌊w⌋₊ : ℝ) + 1) * ((w + 1) ^ (2 * t) *
        (2 * (2 * Real.pi * ρ) ^ N / (N.factorial : ℝ))))

theorem i2MomFn_approx (w p q ρ y : ℝ) (s N : ℕ) (hw : 0 ≤ w) (hκ : |p + q * y| ≤ ρ)
    (hN : 4 * Real.pi * ρ ≤ (N : ℝ) + 1) :
    ‖(∫ x in (0 : ℝ)..w, (x : ℂ) ^ s *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((p + q * y) * x : ℝ) : ℂ))) -
        i2MomFn w p q s N y‖ ≤
      ((⌊w⌋₊ : ℝ) + 1) * ((w + 1) ^ s *
        (2 * (2 * Real.pi * ρ) ^ N / (N.factorial : ℝ))) := by
  have h := moment_poly_W (p + q * y) ρ w s N hw hκ hN
  unfold i2MomFn i2CellFn i2FracFn
  exact h

/-- Pointwise x-side approximation: the inner integral is within `i2XErr` of `i2PFn`. -/
theorem i2_inner_approx (β w p q ρ y : ℝ) (T N : ℕ) (hw : 0 ≤ w) (hκ : |p + q * y| ≤ ρ)
    (hT : 4 * Real.pi * |β| * w ^ 2 ≤ (T : ℝ) + 1)
    (hN : 4 * Real.pi * ρ ≤ (N : ℝ) + 1) :
    ‖(∫ x in (0 : ℝ)..w, quadPhase (p + q * y) β (x : ℂ)) - i2PFn β w p q T N y‖ ≤
      i2XErr β w ρ T N := by
  have h1 := quad_inner_taylor (p + q * y) β w T hw hT
  set I : ℂ := ∫ x in (0 : ℝ)..w, quadPhase (p + q * y) β (x : ℂ) with hI
  set X : ℕ → ℂ := fun t => ∫ x in (0 : ℝ)..w, (x : ℂ) ^ (2 * t) *
    Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (((p + q * y) * x : ℝ) : ℂ)) with hX
  have h1' : ‖I - ∑ t ∈ Finset.range T, i2CT β t * X t‖ ≤
      w * (2 * (2 * Real.pi * |β| * w ^ 2) ^ T / (T.factorial : ℝ)) := h1
  have hE : ∀ t ∈ Finset.range T, ‖i2CT β t * (X t - i2MomFn w p q (2 * t) N y)‖ ≤
      ‖i2CT β t‖ * (((⌊w⌋₊ : ℝ) + 1) * ((w + 1) ^ (2 * t) *
        (2 * (2 * Real.pi * ρ) ^ N / (N.factorial : ℝ)))) := by
    intro t _
    rw [norm_mul]
    exact mul_le_mul_of_nonneg_left (i2MomFn_approx w p q ρ y (2 * t) N hw hκ hN)
      (norm_nonneg _)
  have hsum : ‖∑ t ∈ Finset.range T, i2CT β t * (X t - i2MomFn w p q (2 * t) N y)‖ ≤
      ∑ t ∈ Finset.range T, ‖i2CT β t‖ * (((⌊w⌋₊ : ℝ) + 1) * ((w + 1) ^ (2 * t) *
        (2 * (2 * Real.pi * ρ) ^ N / (N.factorial : ℝ)))) :=
    (norm_sum_le _ _).trans (Finset.sum_le_sum hE)
  have e : ∑ t ∈ Finset.range T, i2CT β t * (X t - i2MomFn w p q (2 * t) N y) =
      (∑ t ∈ Finset.range T, i2CT β t * X t) - i2PFn β w p q T N y := by
    unfold i2PFn
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl (fun t _ => mul_sub _ _ _)
  have hsplit : I - i2PFn β w p q T N y =
      (I - ∑ t ∈ Finset.range T, i2CT β t * X t) +
        ∑ t ∈ Finset.range T, i2CT β t * (X t - i2MomFn w p q (2 * t) N y) := by
    rw [e]; abel
  rw [hsplit]
  unfold i2XErr
  exact (norm_add_le _ _).trans (add_le_add h1' hsum)

/-! ### Final I2 assembly -/

/-- **I2 assembly.**  For `κ = p + q y` with `|κ| ≤ ρ` on `[a,b]`, the weighted integral of the
inner quadratic-phase integral equals the explicit finite Airy combination `i2AiryP` (each term a
finite combination of (5.27) integrals via `i2Ay_eval`), up to `Y^j · i2XErr · (b-a)`. -/
theorem quad_I2_assemble (c η4 η3 η0 β w p q a b Y ρ : ℝ) (j T N : ℕ) (hab : a ≤ b)
    (hw : 0 ≤ w) (hY : ∀ y ∈ Set.Icc a b, |y| ≤ Y)
    (hρ : ∀ y ∈ Set.Icc a b, |p + q * y| ≤ ρ)
    (hT : 4 * Real.pi * |β| * w ^ 2 ≤ (T : ℝ) + 1)
    (hN : 4 * Real.pi * ρ ≤ (N : ℝ) + 1) :
    ‖(∫ y in a..b, i2Wt c η4 η3 η0 j y *
          ∫ x in (0 : ℝ)..w, quadPhase (p + q * y) β (x : ℂ)) -
        i2AiryP c η4 η3 η0 a b j β w p q T N‖ ≤
      (Y ^ j * i2XErr β w ρ T N) * (b - a) := by
  have hjoint : Continuous (fun pr : ℝ × ℝ => quadPhase (p + q * pr.1) β (pr.2 : ℂ)) := by
    unfold quadPhase
    fun_prop
  have hpar : Continuous (fun y : ℝ => ∫ x in (0 : ℝ)..w, quadPhase (p + q * y) β (x : ℂ)) :=
    intervalIntegral.continuous_parametric_intervalIntegral_of_continuous
      (f := fun y x => quadPhase (p + q * y) β (x : ℂ)) hjoint continuous_const
  have hfc : ContinuousOn (fun y : ℝ => i2Wt c η4 η3 η0 j y *
      ∫ x in (0 : ℝ)..w, quadPhase (p + q * y) β (x : ℂ)) (Set.Icc a b) :=
    ((i2Wt_continuous c η4 η3 η0 j).mul hpar).continuousOn
  have hgc : ContinuousOn (fun y : ℝ => i2Wt c η4 η3 η0 j y * i2PFn β w p q T N y)
      (Set.Icc a b) :=
    ((i2Wt_continuous c η4 η3 η0 j).mul (i2PFn_continuous β w p q T N)).continuousOn
  have hpt : ∀ y ∈ Set.Icc a b,
      ‖i2Wt c η4 η3 η0 j y * (∫ x in (0 : ℝ)..w, quadPhase (p + q * y) β (x : ℂ)) -
          i2Wt c η4 η3 η0 j y * i2PFn β w p q T N y‖ ≤ Y ^ j * i2XErr β w ρ T N := by
    intro y hy
    rw [← mul_sub, norm_mul]
    have hwt : ‖i2Wt c η4 η3 η0 j y‖ ≤ Y ^ j := by
      unfold i2Wt
      rw [norm_mul, airyPhase_norm, mul_one, norm_pow, Complex.norm_real, Real.norm_eq_abs]
      exact pow_le_pow_left₀ (abs_nonneg y) (hY y hy) j
    have herr := i2_inner_approx β w p q ρ y T N hw (hρ y hy) hT hN
    exact mul_le_mul hwt herr (norm_nonneg _) (le_trans (norm_nonneg _) hwt)
  have key := norm_integral_sub_le_of_pointwise hab hfc hgc hpt
  have hI : (∫ y in a..b, i2Wt c η4 η3 η0 j y * i2PFn β w p q T N y) =
      i2AiryP c η4 η3 η0 a b j β w p q T N := by
    rw [← i2Lam_PFn c η4 η3 η0 a b j β w p q T N]
    rfl
  rw [hI] at key
  exact key

end ThreeTen
end DirichletDivisor
