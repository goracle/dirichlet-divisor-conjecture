module

public import DirichletDivisor.FrequencyLocalized.QuadXMomentPoly
public import DirichletDivisor.FrequencyLocalized.QuadXMomentOuter

@[expose] public section

set_option linter.style.whitespace false

/-!
# The x-moment coefficient polynomials, explicit
`momA`, `momC`, `momD` are defined by one three-term recursion; here the same recursion is run in
`Polynomial ℂ` so that the coefficients (in `y`, after `p = u + v y`) are explicit: `momACoef` etc.
-/

open Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- The common three-term recursion, numerically. -/
noncomputable def momN (p κ c0 c1 : ℂ) (t : ℕ → ℂ) : ℕ → ℂ
  | 0 => c0
  | 1 => c1
  | (r + 2) => p * momN p κ c0 c1 t (r + 1) + t r + ((r + 1 : ℕ) : ℂ) * κ * momN p κ c0 c1 t r

/-- The same recursion in `ℂ[X]`. -/
noncomputable def momP (p : Polynomial ℂ) (κ : ℂ) (c0 c1 : Polynomial ℂ) (t : ℕ → Polynomial ℂ) :
    ℕ → Polynomial ℂ
  | 0 => c0
  | 1 => c1
  | (r + 2) => p * momP p κ c0 c1 t (r + 1) + t r +
      Polynomial.C (((r + 1 : ℕ) : ℂ) * κ) * momP p κ c0 c1 t r

theorem momP_eval (p : Polynomial ℂ) (κ : ℂ) (c0 c1 : Polynomial ℂ) (t : ℕ → Polynomial ℂ)
    (y : ℂ) : ∀ r : ℕ, (momP p κ c0 c1 t r).eval y =
      momN (p.eval y) κ (c0.eval y) (c1.eval y) (fun r => (t r).eval y) r := by
  intro r
  induction r using Nat.twoStepInduction with
  | zero => simp [momP, momN]
  | one => simp [momP, momN]
  | more r h0 h1 =>
    simp only [momP, momN, eval_add, eval_mul, eval_C, h0, h1]

theorem momP_degree (p : Polynomial ℂ) (κ : ℂ) (c0 c1 : Polynomial ℂ) (t : ℕ → Polynomial ℂ)
    (hp : p.natDegree ≤ 1) (h0 : c0.natDegree ≤ 0) (h1 : c1.natDegree ≤ 1)
    (ht : ∀ r, (t r).natDegree ≤ r + 2) :
    ∀ r : ℕ, (momP p κ c0 c1 t r).natDegree ≤ r := by
  intro r
  induction r using Nat.twoStepInduction with
  | zero => simpa [momP] using h0
  | one => simpa [momP] using h1
  | more r ih0 ih1 =>
    simp only [momP]
    refine natDegree_add_le_of_degree_le (natDegree_add_le_of_degree_le ?_ (ht r)) ?_
    · exact (natDegree_mul_le).trans (by have := ih1; have := hp; omega)
    · exact (natDegree_mul_le).trans (by rw [natDegree_C]; omega)

theorem momA_eq_N (p κ : ℂ) (r : ℕ) : momA p κ r = momN p κ 1 p (fun _ => 0) r := by
  induction r using Nat.twoStepInduction with
  | zero => simp [momA, momN]
  | one => simp [momA, momN]
  | more r h0 h1 => simp only [momA, momN, h0, h1, add_zero]

theorem momC_eq_N (p κ w : ℂ) (r : ℕ) :
    momC p κ w r = momN p κ 0 (-κ) (fun r => -κ * w ^ (r + 1)) r := by
  induction r using Nat.twoStepInduction with
  | zero => simp [momC, momN]
  | one => simp [momC, momN]
  | more r h0 h1 => simp only [momC, momN, h0, h1]; ring

theorem momD_eq_N (p κ : ℂ) (r : ℕ) : momD p κ r = momN p κ 0 κ (fun _ => 0) r := by
  induction r using Nat.twoStepInduction with
  | zero => simp [momD, momN]
  | one => simp [momD, momN]
  | more r h0 h1 => simp only [momD, momN, h0, h1, add_zero]

/-- `p = u + v·y` as a polynomial. -/
noncomputable def linP (u v : ℂ) : Polynomial ℂ := Polynomial.C u + Polynomial.C v * Polynomial.X

theorem linP_degree (u v : ℂ) : (linP u v).natDegree ≤ 1 := by
  unfold linP
  refine natDegree_add_le_of_degree_le (by simp) ?_
  exact (natDegree_mul_le).trans (by simp)

noncomputable def momAP (u v κ : ℂ) (r : ℕ) : Polynomial ℂ :=
  momP (linP u v) κ 1 (linP u v) (fun _ => 0) r
noncomputable def momCP (u v κ w : ℂ) (r : ℕ) : Polynomial ℂ :=
  momP (linP u v) κ 0 (Polynomial.C (-κ)) (fun r => Polynomial.C (-κ * w ^ (r + 1))) r
noncomputable def momDP (u v κ : ℂ) (r : ℕ) : Polynomial ℂ :=
  momP (linP u v) κ 0 (Polynomial.C κ) (fun _ => 0) r

theorem momAP_eval (u v κ : ℂ) (r : ℕ) (y : ℂ) :
    (momAP u v κ r).eval y = momA (u + v * y) κ r := by
  unfold momAP
  rw [momP_eval, momA_eq_N]
  simp [linP]

theorem momCP_eval (u v κ w : ℂ) (r : ℕ) (y : ℂ) :
    (momCP u v κ w r).eval y = momC (u + v * y) κ w r := by
  unfold momCP
  rw [momP_eval, momC_eq_N]
  simp [linP]

theorem momDP_eval (u v κ : ℂ) (r : ℕ) (y : ℂ) :
    (momDP u v κ r).eval y = momD (u + v * y) κ r := by
  unfold momDP
  rw [momP_eval, momD_eq_N]
  simp [linP]

theorem momAP_degree (u v κ : ℂ) (r : ℕ) : (momAP u v κ r).natDegree ≤ r :=
  momP_degree _ _ _ _ _ (linP_degree u v) (by simp) (linP_degree u v) (by simp) r

theorem momCP_degree (u v κ w : ℂ) (r : ℕ) : (momCP u v κ w r).natDegree ≤ r :=
  momP_degree _ _ _ _ _ (linP_degree u v) (by simp) (by simp)
    (fun r => (natDegree_C _).le.trans (Nat.zero_le _)) r

theorem momDP_degree (u v κ : ℂ) (r : ℕ) : (momDP u v κ r).natDegree ≤ r :=
  momP_degree _ _ _ _ _ (linP_degree u v) (by simp) (by simp) (by simp) r

theorem poly_eval_sum_range (P : Polynomial ℂ) (r : ℕ) (hP : P.natDegree ≤ r) (y : ℂ) :
    P.eval y = ∑ i ∈ Finset.range (r + 1), P.coeff i * y ^ i :=
  Polynomial.eval_eq_sum_range' (by omega) y

end ThreeTen
end DirichletDivisor
