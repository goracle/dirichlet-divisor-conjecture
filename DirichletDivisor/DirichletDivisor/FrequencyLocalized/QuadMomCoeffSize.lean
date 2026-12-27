module

public import DirichletDivisor.FrequencyLocalized.QuadXMomentExplicit
public import DirichletDivisor.FrequencyLocalized.QuadXMomentValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# Size of the x-moment coefficient polynomials

`Sm M p = ∑_{i<M} ‖p.coeff i‖`.  For `p = linP u v` the product with `p` is an explicit shift, so
`Sm M (linP u v * q) ≤ (‖u‖+‖v‖) Sm M q` and the three-term recursion gives
`Sm M (momP …) r ≤ ρ^r (r+1)!` with `ρ = max(1, ‖u‖+‖v‖, ‖κ‖, ‖w‖)`.
-/

open Polynomial Finset

namespace DirichletDivisor
namespace ThreeTen

noncomputable def Sm (M : ℕ) (p : Polynomial ℂ) : ℝ := ∑ i ∈ range M, ‖p.coeff i‖

theorem Sm_add (M : ℕ) (p q : Polynomial ℂ) : Sm M (p + q) ≤ Sm M p + Sm M q := by
  unfold Sm
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_le_sum (fun i _ => by rw [coeff_add]; exact norm_add_le _ _)

theorem Sm_C_mul (M : ℕ) (a : ℂ) (p : Polynomial ℂ) : Sm M (Polynomial.C a * p) = ‖a‖ * Sm M p := by
  unfold Sm
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun i _ => by rw [coeff_C_mul, norm_mul])

theorem Sm_linP_mul (M : ℕ) (u v : ℂ) (q : Polynomial ℂ) :
    Sm M (linP u v * q) ≤ (‖u‖ + ‖v‖) * Sm M q := by
  have e : linP u v * q = Polynomial.C u * q + Polynomial.C v * (Polynomial.X * q) := by
    unfold linP; ring
  rw [e]
  refine (Sm_add _ _ _).trans ?_
  rw [Sm_C_mul, Sm_C_mul]
  have hs : Sm M (Polynomial.X * q) ≤ Sm M q := by
    unfold Sm
    cases M with
    | zero => simp
    | succ M =>
      rw [Finset.sum_range_succ']
      simp only [coeff_X_mul, coeff_zero_eq_eval_zero]
      have : ‖(Polynomial.X * q).coeff 0‖ = 0 := by simp
      calc _ = ∑ i ∈ range M, ‖q.coeff i‖ + ‖(Polynomial.X * q).coeff 0‖ := by simp [coeff_X_mul]
        _ ≤ _ := by
          rw [this, add_zero, Finset.sum_range_succ]
          have := norm_nonneg (q.coeff M)
          linarith
  have := norm_nonneg v
  nlinarith [mul_le_mul_of_nonneg_left hs this]

theorem Sm_C_le (M : ℕ) (hM : 1 ≤ M) (a : ℂ) : Sm M (Polynomial.C a) ≤ ‖a‖ := by
  unfold Sm
  obtain ⟨M', rfl⟩ : ∃ M', M = M' + 1 := ⟨M - 1, by omega⟩
  rw [Finset.sum_range_succ']
  simp [coeff_C]

theorem Sm_momP_le (M : ℕ) (hM : 1 ≤ M) (u v κ : ℂ) (c0 c1 : Polynomial ℂ)
    (t : ℕ → Polynomial ℂ) (ρ : ℝ) (hρ1 : 1 ≤ ρ) (hP : ‖u‖ + ‖v‖ ≤ ρ) (hκ : ‖κ‖ ≤ ρ)
    (h0 : Sm M c0 ≤ 1) (h1 : Sm M c1 ≤ 2 * ρ)
    (ht : ∀ r, Sm M (t r) ≤ ρ ^ (r + 2) * ((r + 2).factorial : ℝ)) :
    ∀ r, Sm M (momP (linP u v) κ c0 c1 t r) ≤ ρ ^ r * ((r + 1).factorial : ℝ) := by
  intro r
  induction r using Nat.twoStepInduction with
  | zero => simpa [momP] using h0
  | one => simpa [momP] using (by simpa [mul_comm] using h1)
  | more r ih0 ih1 =>
    simp only [momP]
    have hρ0 : 0 ≤ ρ := by linarith
    have a1 : Sm M (linP u v * momP (linP u v) κ c0 c1 t (r + 1)) ≤ ρ * (ρ ^ (r + 1) * ((r + 2).factorial : ℝ)) :=
      (Sm_linP_mul _ _ _ _).trans (mul_le_mul hP ih1 (by unfold Sm; positivity) hρ0)
    have a3 : Sm M (Polynomial.C (((r + 1 : ℕ) : ℂ) * κ) * momP (linP u v) κ c0 c1 t r) ≤
        ((r + 1 : ℕ) : ℝ) * ρ * (ρ ^ r * ((r + 1).factorial : ℝ)) := by
      rw [Sm_C_mul, norm_mul, Complex.norm_natCast]
      exact mul_le_mul (mul_le_mul_of_nonneg_left hκ (Nat.cast_nonneg _)) ih0
        (by unfold Sm; positivity) (by positivity)
    refine (Sm_add _ _ _).trans ((add_le_add ((Sm_add _ _ _).trans (add_le_add a1 (ht r))) a3).trans ?_)
    have f1 : ((r + 3).factorial : ℝ) = (r + 3) * ((r + 2).factorial : ℝ) := by
      rw [show r + 3 = (r + 2) + 1 from rfl, Nat.factorial_succ]; push_cast; ring
    have f2 : ((r + 2).factorial : ℝ) = (r + 2) * ((r + 1).factorial : ℝ) := by
      rw [show r + 2 = (r + 1) + 1 from rfl, Nat.factorial_succ]; push_cast; ring
    have p1 : ρ ^ (r + 1) ≤ ρ ^ (r + 2) := pow_le_pow_right₀ hρ1 (by omega)
    have hf : (0 : ℝ) < ((r + 1).factorial : ℝ) := by positivity
    have hX : 0 ≤ ρ ^ (r + 2) * ((r + 1).factorial : ℝ) := by positivity
    have e1 : ρ * (ρ ^ (r + 1) * ((r + 2).factorial : ℝ)) =
        (ρ ^ (r + 2) * ((r + 1).factorial : ℝ)) * (r + 2) := by rw [f2]; ring
    have e2 : ρ ^ (r + 2) * ((r + 2).factorial : ℝ) =
        (ρ ^ (r + 2) * ((r + 1).factorial : ℝ)) * (r + 2) := by rw [f2]; ring
    have e3 : ((r + 1 : ℕ) : ℝ) * ρ * (ρ ^ r * ((r + 1).factorial : ℝ)) =
        ((r : ℝ) + 1) * (ρ ^ (r + 1) * ((r + 1).factorial : ℝ)) := by push_cast; ring
    have e4 : ρ ^ (r + 2 + 1 - 1 + 0) * 1 = 1 * ρ ^ (r + 2) := by simp
    have g : ρ ^ (r + 1) * ((r + 1).factorial : ℝ) ≤ ρ ^ (r + 2) * ((r + 1).factorial : ℝ) :=
      mul_le_mul_of_nonneg_right p1 hf.le
    have goal : ρ ^ (r + 2) * ((r + 2 + 1).factorial : ℝ) =
        (ρ ^ (r + 2) * ((r + 1).factorial : ℝ)) * ((r + 3) * (r + 2)) := by
      rw [show r + 2 + 1 = r + 3 from rfl, f1, f2]; ring
    rw [e1, e2, e3, goal]
    have hr : (0 : ℝ) ≤ r := Nat.cast_nonneg _
    nlinarith [mul_le_mul_of_nonneg_left g (by linarith : (0 : ℝ) ≤ (r : ℝ) + 1),
      mul_nonneg hX (sq_nonneg ((r : ℝ) + 1)), mul_nonneg hX hr]

/-- The common size parameter. -/
noncomputable def momRho (u v κ w : ℂ) : ℝ := max 1 (max (‖u‖ + ‖v‖) (max ‖κ‖ ‖w‖))

theorem momRho_ge (u v κ w : ℂ) : 1 ≤ momRho u v κ w ∧ ‖u‖ + ‖v‖ ≤ momRho u v κ w ∧
    ‖κ‖ ≤ momRho u v κ w ∧ ‖w‖ ≤ momRho u v κ w := by
  unfold momRho
  refine ⟨le_max_left _ _, ?_, ?_, ?_⟩
  · exact (le_max_left _ _).trans (le_max_right _ _)
  · exact ((le_max_left _ _).trans (le_max_right _ _)).trans (le_max_right _ _)
  · exact ((le_max_right _ _).trans (le_max_right _ _)).trans (le_max_right _ _)

theorem Sm_momAP_le (M : ℕ) (hM : 1 ≤ M) (u v κ w : ℂ) (r : ℕ) :
    Sm M (momAP u v κ r) ≤ momRho u v κ w ^ r * ((r + 1).factorial : ℝ) := by
  obtain ⟨h1, hP, hκ, -⟩ := momRho_ge u v κ w
  refine Sm_momP_le M hM u v κ _ _ _ _ h1 hP hκ ?_ ?_ ?_ r
  · have := Sm_C_le M hM 1; simpa using this
  · have e : linP u v = linP u v * 1 := by simp
    have h11 : Sm M (1 : Polynomial ℂ) ≤ 1 := by simpa using Sm_C_le M hM 1
    have := (Sm_linP_mul M u v 1).trans (mul_le_mul_of_nonneg_left h11 (by positivity))
    rw [← e] at this
    linarith
  · intro r; simp [Sm]; positivity

theorem Sm_momCP_le (M : ℕ) (hM : 1 ≤ M) (u v κ w : ℂ) (r : ℕ) :
    Sm M (momCP u v κ w r) ≤ momRho u v κ w ^ r * ((r + 1).factorial : ℝ) := by
  obtain ⟨h1, hP, hκ, hw⟩ := momRho_ge u v κ w
  have hρ0 : (0 : ℝ) ≤ momRho u v κ w := by linarith
  refine Sm_momP_le M hM u v κ _ _ _ _ h1 hP hκ ?_ ?_ ?_ r
  · simp [Sm]
  · refine (Sm_C_le M hM _).trans ?_
    rw [norm_neg]; linarith
  · intro r
    refine (Sm_C_le M hM _).trans ?_
    rw [norm_mul, norm_neg, norm_pow]
    have hf : (1 : ℝ) ≤ ((r + 2).factorial : ℝ) := by exact_mod_cast Nat.one_le_iff_ne_zero.2 (Nat.factorial_ne_zero _)
    have : ‖κ‖ * ‖w‖ ^ (r + 1) ≤ momRho u v κ w ^ (r + 2) := by
      rw [pow_succ' _ (r + 1)]
      exact mul_le_mul hκ (pow_le_pow_left₀ (norm_nonneg _) hw _) (by positivity) hρ0
    calc _ ≤ momRho u v κ w ^ (r + 2) * 1 := by linarith
      _ ≤ _ := mul_le_mul_of_nonneg_left hf (by positivity)

theorem Sm_momDP_le (M : ℕ) (hM : 1 ≤ M) (u v κ w : ℂ) (r : ℕ) :
    Sm M (momDP u v κ r) ≤ momRho u v κ w ^ r * ((r + 1).factorial : ℝ) := by
  obtain ⟨h1, hP, hκ, hw⟩ := momRho_ge u v κ w
  refine Sm_momP_le M hM u v κ _ _ _ _ h1 hP hκ ?_ ?_ ?_ r
  · simp [Sm]
  · exact (Sm_C_le M hM _).trans (by linarith)
  · intro r; simp [Sm]; positivity

/-- **ε/εA coefficients of `xmomentErr`** are polynomial in `‖u‖+‖v‖`, `‖κ‖`, `‖w‖`. -/
theorem xmomentErr_le (η α β θ c K w εA : ℝ) (j r : ℕ) (E : ℕ → ℝ) (Em : ℝ) (hE : ∀ i, 0 ≤ E i ∧ E i ≤ Em)
    (hεA : 0 ≤ εA) :
    xmomentErr η α β θ c K w εA j r E ≤
      (Em + 2 * εA) * (momRho ((α : ℂ) / (2 * (β : ℂ))) ((-(θ : ℂ)) / (2 * (β : ℂ)))
        (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) (w : ℂ) ^ r * ((r + 1).factorial : ℝ)) := by
  unfold xmomentErr
  set ρ := momRho ((α : ℂ) / (2 * (β : ℂ))) ((-(θ : ℂ)) / (2 * (β : ℂ)))
    (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) (w : ℂ)
  have hEm : 0 ≤ Em := le_trans (hE 0).1 (hE 0).2
  have hρ : 0 ≤ ρ ^ r * ((r + 1).factorial : ℝ) := by
    have : 1 ≤ ρ := (momRho_ge _ _ _ _).1
    positivity
  have h1 : ∑ i ∈ Finset.range (r + 1), ‖(momAP ((α : ℂ) / (2 * (β : ℂ))) ((-(θ : ℂ)) / (2 * (β : ℂ)))
      (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) r).coeff i‖ * E i ≤
      Em * (ρ ^ r * ((r + 1).factorial : ℝ)) := by
    calc _ ≤ ∑ i ∈ Finset.range (r + 1), ‖(momAP ((α : ℂ) / (2 * (β : ℂ))) ((-(θ : ℂ)) / (2 * (β : ℂ)))
          (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) r).coeff i‖ * Em :=
          Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left (hE i).2 (norm_nonneg _))
      _ = Em * Sm (r + 1) (momAP ((α : ℂ) / (2 * (β : ℂ))) ((-(θ : ℂ)) / (2 * (β : ℂ)))
          (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) r) := by
          unfold Sm; rw [Finset.mul_sum]; exact Finset.sum_congr rfl (fun i _ => by ring)
      _ ≤ _ := mul_le_mul_of_nonneg_left (Sm_momAP_le (r + 1) (by omega) _ _ _ (w : ℂ) r) hEm
  have h2 : ∑ i ∈ Finset.range (r + 1), ‖(momCP ((α : ℂ) / (2 * (β : ℂ))) ((-(θ : ℂ)) / (2 * (β : ℂ)))
      (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) (w : ℂ) r).coeff i‖ * εA ≤
      εA * (ρ ^ r * ((r + 1).factorial : ℝ)) := by
    rw [← Finset.sum_mul, mul_comm]
    exact mul_le_mul_of_nonneg_left (Sm_momCP_le (r + 1) (by omega) _ _ _ (w : ℂ) r) hεA
  have h3 : ∑ i ∈ Finset.range (r + 1), ‖(momDP ((α : ℂ) / (2 * (β : ℂ))) ((-(θ : ℂ)) / (2 * (β : ℂ)))
      (1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))) r).coeff i‖ * εA ≤
      εA * (ρ ^ r * ((r + 1).factorial : ℝ)) := by
    rw [← Finset.sum_mul, mul_comm]
    exact mul_le_mul_of_nonneg_left (Sm_momDP_le (r + 1) (by omega) _ _ _ (w : ℂ) r) hεA
  nlinarith

end ThreeTen
end DirichletDivisor
