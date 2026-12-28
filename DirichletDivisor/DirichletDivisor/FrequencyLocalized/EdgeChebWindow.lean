module

public import DirichletDivisor.FrequencyLocalized.EdgeEZ
public import DirichletDivisor.FrequencyLocalized.MordellPhase2Outer
public import DirichletDivisor.FrequencyLocalized.ChebSampleL1

@[expose] public section

set_option linter.style.whitespace false

open MeasureTheory Set Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- **Generic pointwise oracle-polynomial approximation** of an entire `f` on `[0,w]`: values `v j`
within `δ` of `f` at the Chebyshev nodes of `[0,1]` give a polynomial within `12 M 2^{-n} + 2 n δ`
of `x ↦ f(x/w)` on `[0,w]`, where `M` bounds `f` on the Bernstein ellipse. -/
theorem cheb_oracle_pointwise_gen (f : ℂ → ℂ) (hfd : Differentiable ℂ f) (M : ℝ) (hM0 : 0 ≤ M)
    (hbd : ∀ t ∈ filledE2, ‖f t‖ ≤ M) (n : ℕ) (hn : 0 < n) (v : ℕ → ℂ) (δ : ℝ)
    (hv : ∀ j < n, ‖v j - f ((chebNode n j : ℝ) : ℂ)‖ ≤ δ) (w : ℝ) (hw : 0 < w)
    (x : ℝ) (hx : x ∈ Set.Icc (0 : ℝ) w) :
    ‖f ((x / w : ℝ) : ℂ) -
        ∑ r ∈ range ((∑ k ∈ range n, C (chebSampleV n v k) * chebP k).natDegree + 1),
          (∑ k ∈ range n, C (chebSampleV n v k) * chebP k).coeff r / (w : ℂ) ^ r * (x : ℂ) ^ r‖ ≤
      12 * M * (1 / 2 : ℝ) ^ n + 2 * n * δ := by
  obtain ⟨c, hc', happ⟩ := chebyshev_approx_E2 f Set.univ isOpen_univ
    (fun z _ => (hfd z).differentiableWithinAt) (Set.subset_univ _) M hbd
  set Q : ℂ[X] := ∑ k ∈ range n, C (chebSampleV n v k) * chebP k with hQ
  have hxw : 0 ≤ x / w ∧ x / w ≤ 1 :=
    ⟨div_nonneg hx.1 hw.le, (div_le_one hw).mpr hx.2⟩
  have h1 := chebInterp_error n hn f c M hM0 hc' happ (x / w) hxw.1 hxw.2
  have h2 := chebInterpV_sub_le n hn f v δ hv (x / w) hxw.1 hxw.2
  have e2 : chebInterpV n v ((x / w : ℝ) : ℂ) = Q.eval ((x / w : ℝ) : ℂ) := by
    rw [hQ, Polynomial.eval_finsetSum]
    unfold chebInterpV
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Polynomial.eval_mul, Polynomial.eval_C, chebP_eval]
  have e3 : Q.eval ((x / w : ℝ) : ℂ) =
      ∑ r ∈ range (Q.natDegree + 1), Q.coeff r / (w : ℂ) ^ r * (x : ℂ) ^ r := by
    rw [Polynomial.eval_eq_sum_range]
    refine Finset.sum_congr rfl fun r _ => ?_
    push_cast
    rw [div_pow]
    ring
  have e4 : f ((x / w : ℝ) : ℂ) - ∑ r ∈ range (Q.natDegree + 1),
        Q.coeff r / (w : ℂ) ^ r * (x : ℂ) ^ r =
      (f ((x / w : ℝ) : ℂ) - chebInterp n f ((x / w : ℝ) : ℂ)) +
        (chebInterp n f ((x / w : ℝ) : ℂ) - chebInterpV n v ((x / w : ℝ) : ℂ)) := by
    rw [e2, e3]; ring
  rw [e4]
  refine (norm_add_le _ _).trans ?_
  rw [norm_sub_rev (chebInterp n f _)]
  linarith

theorem edgeEcoef_zero (σ s : ℝ) : edgeEcoef σ s 0 = edgeE σ s := by
  unfold edgeEcoef edgeE
  simp

/-- Oracle value: the polylog panel evaluator of `e_0(σ, s)`. -/
noncomputable def edgeE0Oracle (σ s Y : ℝ) (P nq : ℕ) : ℂ := 2 * mordellTheta * compQuad σ s Y P nq

/-- Node `s_j` of the window `s = a + α w t`. -/
noncomputable def edgeWinNode (a α w : ℝ) (n j : ℕ) : ℝ := a + α * w * chebNode n j

theorem edgeE_window_cheb (σ a α w : ℝ) (n nq P : ℕ) (hn : 0 < n) (hnq : 0 < nq) (hP : 0 < P)
    (hσ : 0 < σ) (hw : 0 < w) (Y s0 smax : ℝ) (hY : 0 < Y) (L0 : ℝ) (hL0 : 0 < L0) (hYP : Y / P ≤ L0) (hs0 : 0 < s0)
    (hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → s0 ≤ a + α * w * t)
    (hhi : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → a + α * w * t ≤ smax)
    (x : ℝ) (hx : x ∈ Set.Icc (0 : ℝ) w) :
    ‖edgeE σ (a + α * x) -
        ∑ r ∈ range ((∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode a α w n j) Y P nq) k) *
            chebP k).natDegree + 1),
          (∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode a α w n j) Y P nq) k) *
            chebP k).coeff r / (w : ℂ) ^ r * (x : ℂ) ^ r‖ ≤
      12 * (2 * (Real.exp (2 * Real.pi * (|a| + 9 / 8 * (|α| * w)) ^ 2 / σ) * (Real.sqrt (2 / σ) / 2))) *
          (1 / 2 : ℝ) ^ n +
        2 * n * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
          2 * (12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
            (1 / 2 : ℝ) ^ nq * Y)) := by
  set S : ℝ := |a| + 9 / 8 * (|α| * w) with hS
  set f : ℂ → ℂ := fun t => edgeEZ σ ((a : ℂ) + ((α * w : ℝ) : ℂ) * t) with hf
  have hfd : Differentiable ℂ f := fun z =>
    ((differentiable_edgeEZ σ hσ).differentiableAt.comp z (by fun_prop))
  set M : ℝ := 2 * (Real.exp (2 * Real.pi * S ^ 2 / σ) * (Real.sqrt (2 / σ) / 2)) with hM
  have hM0 : 0 ≤ M := by positivity
  have hbd : ∀ t ∈ filledE2, ‖f t‖ ≤ M := by
    intro t ht
    have ht' := norm_filledE2_le ht
    refine norm_edgeEZ_le σ hσ S _ ?_
    calc ‖(a : ℂ) + ((α * w : ℝ) : ℂ) * t‖ ≤ ‖(a : ℂ)‖ + ‖((α * w : ℝ) : ℂ) * t‖ := norm_add_le _ _
      _ = |a| + |α * w| * ‖t‖ := by
          rw [Complex.norm_real, Real.norm_eq_abs, norm_mul, Complex.norm_real, Real.norm_eq_abs]
      _ ≤ S := by
          rw [hS, abs_mul, abs_of_pos hw]
          have := mul_le_mul_of_nonneg_left ht' (mul_nonneg (abs_nonneg α) hw.le)
          linarith
  set δ' : ℝ := 2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
          2 * (12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
            (1 / 2 : ℝ) ^ nq * Y) with hδ'
  have hv : ∀ j < n, ‖edgeE0Oracle σ (edgeWinNode a α w n j) Y P nq - f ((chebNode n j : ℝ) : ℂ)‖ ≤ δ' := by
    intro j _
    obtain ⟨h0, h1⟩ := chebNode_mem n j
    set sj := edgeWinNode a α w n j with hsj
    have hlo' : s0 ≤ sj := hlo _ h0 h1
    have hhi' : sj ≤ smax := hhi _ h0 h1
    have hspos : 0 < sj := lt_of_lt_of_le hs0 hlo'
    have hfj : f ((chebNode n j : ℝ) : ℂ) = edgeEcoef σ sj 0 := by
      rw [edgeEcoef_zero, ← edgeEZ_real]
      simp only [hf, hsj, edgeWinNode]
      congr 1
      push_cast
      ring
    rw [hfj, norm_sub_rev]
    have := edgeE0_cheb_err σ sj Y P nq hP hnq hσ hspos hY L0 hL0 hYP
    unfold edgeE0Oracle
    refine this.trans ?_
    have t1 : Real.exp (-(Real.pi * Real.sqrt 2 * sj * Y)) / (Real.pi * Real.sqrt 2 * sj) ≤
        Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0) := by
      have hc0 : 0 < Real.pi * Real.sqrt 2 * s0 := by positivity
      apply div_le_div₀ (Real.exp_pos _).le _ hc0 (by nlinarith [Real.pi_pos, Real.sqrt_nonneg 2])
      · apply Real.exp_le_exp.2
        have : 0 ≤ Real.pi * Real.sqrt 2 * Y := by positivity
        nlinarith
    have t2 : Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * sj * (L0 * (9 / 8))) ≤
        Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) := by
      apply Real.exp_le_exp.2
      gcongr
    have t3 : 0 ≤ (1 / 2 : ℝ) ^ nq * Y := by positivity
    rw [hδ']
    nlinarith [mul_le_mul_of_nonneg_right t2 t3]
  have h := cheb_oracle_pointwise_gen f hfd M hM0 hbd n hn _ δ' hv w hw x hx
  have e1 : f ((x / w : ℝ) : ℂ) = edgeE σ (a + α * x) := by
    rw [← edgeEZ_real]
    simp only [hf]
    congr 1
    push_cast
    field_simp
  rw [e1] at h
  exact h

theorem edgeE_window_l1 (σ a α w : ℝ) (n nq P : ℕ) (hn : 0 < n) (hnq : 0 < nq) (hP : 0 < P)
    (hσ : 0 < σ) (hw : 0 < w) (Y s0 smax : ℝ) (hY : 0 < Y) (L0 : ℝ) (hL0 : 0 < L0) (hYP : Y / P ≤ L0) (hs0 : 0 < s0)
    (hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → s0 ≤ a + α * w * t)
    (hhi : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → a + α * w * t ≤ smax) (m : ℕ) :
    l1 m (∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode a α w n j) Y P nq) k) * chebP k) ≤
      15 * (2 * (Real.exp (2 * Real.pi * (|a| + 9 / 8 * (|α| * w)) ^ 2 / σ) * (Real.sqrt (2 / σ) / 2))) * (lam / 2) ^ n +
        3 * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
          2 * (12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
            (1 / 2 : ℝ) ^ nq * Y)) * lam ^ n := by
  set S : ℝ := |a| + 9 / 8 * (|α| * w) with hS
  set f : ℂ → ℂ := fun t => edgeEZ σ ((a : ℂ) + ((α * w : ℝ) : ℂ) * t) with hf
  have hfd : Differentiable ℂ f := fun z =>
    ((differentiable_edgeEZ σ hσ).differentiableAt.comp z (by fun_prop))
  set M : ℝ := 2 * (Real.exp (2 * Real.pi * S ^ 2 / σ) * (Real.sqrt (2 / σ) / 2)) with hM
  have hM0 : 0 ≤ M := by positivity
  have hbd : ∀ t ∈ filledE2, ‖f t‖ ≤ M := by
    intro t ht
    have ht' := norm_filledE2_le ht
    refine norm_edgeEZ_le σ hσ S _ ?_
    calc ‖(a : ℂ) + ((α * w : ℝ) : ℂ) * t‖ ≤ ‖(a : ℂ)‖ + ‖((α * w : ℝ) : ℂ) * t‖ := norm_add_le _ _
      _ = |a| + |α * w| * ‖t‖ := by
          rw [Complex.norm_real, Real.norm_eq_abs, norm_mul, Complex.norm_real, Real.norm_eq_abs]
      _ ≤ S := by
          rw [hS, abs_mul, abs_of_pos hw]
          have := mul_le_mul_of_nonneg_left ht' (mul_nonneg (abs_nonneg α) hw.le)
          linarith
  set δ' : ℝ := 2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
          2 * (12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
            (1 / 2 : ℝ) ^ nq * Y) with hδ'
  have hv : ∀ j < n, ‖edgeE0Oracle σ (edgeWinNode a α w n j) Y P nq - f ((chebNode n j : ℝ) : ℂ)‖ ≤ δ' := by
    intro j _
    obtain ⟨h0, h1⟩ := chebNode_mem n j
    set sj := edgeWinNode a α w n j with hsj
    have hlo' : s0 ≤ sj := hlo _ h0 h1
    have hhi' : sj ≤ smax := hhi _ h0 h1
    have hspos : 0 < sj := lt_of_lt_of_le hs0 hlo'
    have hfj : f ((chebNode n j : ℝ) : ℂ) = edgeEcoef σ sj 0 := by
      rw [edgeEcoef_zero, ← edgeEZ_real]
      simp only [hf, hsj, edgeWinNode]
      congr 1
      push_cast
      ring
    rw [hfj, norm_sub_rev]
    have := edgeE0_cheb_err σ sj Y P nq hP hnq hσ hspos hY L0 hL0 hYP
    unfold edgeE0Oracle
    refine this.trans ?_
    have t1 : Real.exp (-(Real.pi * Real.sqrt 2 * sj * Y)) / (Real.pi * Real.sqrt 2 * sj) ≤
        Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0) := by
      have hc0 : 0 < Real.pi * Real.sqrt 2 * s0 := by positivity
      apply div_le_div₀ (Real.exp_pos _).le _ hc0 (by nlinarith [Real.pi_pos, Real.sqrt_nonneg 2])
      · apply Real.exp_le_exp.2
        have : 0 ≤ Real.pi * Real.sqrt 2 * Y := by positivity
        nlinarith
    have t2 : Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * sj * (L0 * (9 / 8))) ≤
        Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) := by
      apply Real.exp_le_exp.2
      gcongr
    have t3 : 0 ≤ (1 / 2 : ℝ) ^ nq * Y := by positivity
    rw [hδ']
    nlinarith [mul_le_mul_of_nonneg_right t2 t3]
  obtain ⟨c, hc', happ⟩ := chebyshev_approx_E2 f Set.univ isOpen_univ
    (fun z _ => (hfd z).differentiableWithinAt) (Set.subset_univ _) M hbd
  exact chebSampleV_l1 n hn f c M hM0 hc' happ _ δ' hv m

/-- **Node error of the panel evaluator of `e_0`**, uniform for `s0 ≤ s ≤ smax`. -/
theorem edgeE0Oracle_err (σ s Y s0 smax : ℝ) (P nq : ℕ) (hnq : 0 < nq) (hP : 0 < P) (hσ : 0 < σ)
    (hY : 0 < Y) (L0 : ℝ) (hL0 : 0 < L0) (hYP : Y / P ≤ L0) (hs0 : 0 < s0) (hlo : s0 ≤ s) (hhi : s ≤ smax) :
    ‖edgeE0Oracle σ s Y P nq - edgeE σ s‖ ≤
      2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
        2 * (12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
          (1 / 2 : ℝ) ^ nq * Y) := by
  have hspos : 0 < s := lt_of_lt_of_le hs0 hlo
  rw [← edgeEcoef_zero, norm_sub_rev]
  have := edgeE0_cheb_err σ s Y P nq hP hnq hσ hspos hY L0 hL0 hYP
  unfold edgeE0Oracle
  refine this.trans ?_
  have t1 : Real.exp (-(Real.pi * Real.sqrt 2 * s * Y)) / (Real.pi * Real.sqrt 2 * s) ≤
      Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0) := by
    have hc0 : 0 < Real.pi * Real.sqrt 2 * s0 := by positivity
    apply div_le_div₀ (Real.exp_pos _).le _ hc0 (by nlinarith [Real.pi_pos, Real.sqrt_nonneg 2])
    · apply Real.exp_le_exp.2
      have : 0 ≤ Real.pi * Real.sqrt 2 * Y := by positivity
      nlinarith
  have t2 : Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * s * (L0 * (9 / 8))) ≤
      Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) := by
    apply Real.exp_le_exp.2
    gcongr
  have t3 : 0 ≤ (1 / 2 : ℝ) ^ nq * Y := by positivity
  nlinarith [mul_le_mul_of_nonneg_right t2 t3]

/-- Window polynomial of the dyadic edge singular part. -/
noncomputable def edgeWinPoly (σ a α w : ℝ) (n nq P : ℕ) (Y : ℝ) : ℂ[X] :=
  ∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode a α w n j) Y P nq) k) * chebP k

/-- Its monomial coefficients in the window variable `x ∈ [0,w]`. -/
noncomputable def edgeWinCoeff (σ a α w : ℝ) (n nq P : ℕ) (Y : ℝ) (r : ℕ) : ℂ :=
  (edgeWinPoly σ a α w n nq P Y).coeff r / (w : ℂ) ^ r

theorem sum_edgeWinCoeff_le (σ a α w : ℝ) (n nq P : ℕ) (hn : 0 < n) (hnq : 0 < nq) (hP : 0 < P)
    (hσ : 0 < σ) (hw : 0 < w) (Y s0 smax : ℝ) (hY : 0 < Y) (L0 : ℝ) (hL0 : 0 < L0) (hYP : Y / P ≤ L0) (hs0 : 0 < s0)
    (hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → s0 ≤ a + α * w * t)
    (hhi : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → a + α * w * t ≤ smax) (x : ℝ) (hx0 : 0 ≤ x) (hxw : x ≤ w) :
    ∑ r ∈ range n, ‖edgeWinCoeff σ a α w n nq P Y r‖ * x ^ r ≤
      15 * (2 * (Real.exp (2 * Real.pi * (|a| + 9 / 8 * (|α| * w)) ^ 2 / σ) * (Real.sqrt (2 / σ) / 2))) * (lam / 2) ^ n +
        3 * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
          2 * (12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
            (1 / 2 : ℝ) ^ nq * Y)) * lam ^ n := by
  refine le_trans ?_ (edgeE_window_l1 σ a α w n nq P hn hnq hP hσ hw Y s0 smax hY L0 hL0 hYP hs0 hlo hhi n)
  unfold l1
  refine Finset.sum_le_sum fun r _ => ?_
  unfold edgeWinCoeff edgeWinPoly
  rw [norm_div, norm_pow, Complex.norm_real, Real.norm_of_nonneg hw.le]
  have hp : 0 < w ^ r := pow_pos hw r
  calc ‖(∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode a α w n j) Y P nq) k) *
        chebP k).coeff r‖ / w ^ r * x ^ r
      ≤ ‖(∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode a α w n j) Y P nq) k) *
        chebP k).coeff r‖ / w ^ r * w ^ r :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hx0 hxw r) (by positivity)
    _ = _ := by field_simp

theorem edgeE_window_cheb_gen (σ a α w : ℝ) (n nq P : ℕ) (M : ℝ) (hM0 : 0 ≤ M)
    (hMbd : ∀ t : ℂ, ‖t‖ ≤ 9 / 8 → ‖edgeEZ σ ((a : ℂ) + ((α * w : ℝ) : ℂ) * t)‖ ≤ M)
    (hn : 0 < n) (hnq : 0 < nq) (hP : 0 < P)
    (hσ : 0 < σ) (hw : 0 < w) (Y s0 smax : ℝ) (hY : 0 < Y) (L0 : ℝ) (hL0 : 0 < L0) (hYP : Y / P ≤ L0) (hs0 : 0 < s0)
    (hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → s0 ≤ a + α * w * t)
    (hhi : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → a + α * w * t ≤ smax)
    (x : ℝ) (hx : x ∈ Set.Icc (0 : ℝ) w) :
    ‖edgeE σ (a + α * x) -
        ∑ r ∈ range ((∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode a α w n j) Y P nq) k) *
            chebP k).natDegree + 1),
          (∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode a α w n j) Y P nq) k) *
            chebP k).coeff r / (w : ℂ) ^ r * (x : ℂ) ^ r‖ ≤
      12 * (M) *
          (1 / 2 : ℝ) ^ n +
        2 * n * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
          2 * (12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
            (1 / 2 : ℝ) ^ nq * Y)) := by
  set S : ℝ := |a| + 9 / 8 * (|α| * w) with hS
  set f : ℂ → ℂ := fun t => edgeEZ σ ((a : ℂ) + ((α * w : ℝ) : ℂ) * t) with hf
  have hfd : Differentiable ℂ f := fun z =>
    ((differentiable_edgeEZ σ hσ).differentiableAt.comp z (by fun_prop))
  have hbd : ∀ t ∈ filledE2, ‖f t‖ ≤ M := fun t ht => hMbd t (norm_filledE2_le ht)
  set δ' : ℝ := 2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
          2 * (12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
            (1 / 2 : ℝ) ^ nq * Y) with hδ'
  have hv : ∀ j < n, ‖edgeE0Oracle σ (edgeWinNode a α w n j) Y P nq - f ((chebNode n j : ℝ) : ℂ)‖ ≤ δ' := by
    intro j _
    obtain ⟨h0, h1⟩ := chebNode_mem n j
    set sj := edgeWinNode a α w n j with hsj
    have hlo' : s0 ≤ sj := hlo _ h0 h1
    have hhi' : sj ≤ smax := hhi _ h0 h1
    have hspos : 0 < sj := lt_of_lt_of_le hs0 hlo'
    have hfj : f ((chebNode n j : ℝ) : ℂ) = edgeEcoef σ sj 0 := by
      rw [edgeEcoef_zero, ← edgeEZ_real]
      simp only [hf, hsj, edgeWinNode]
      congr 1
      push_cast
      ring
    rw [hfj, norm_sub_rev]
    have := edgeE0_cheb_err σ sj Y P nq hP hnq hσ hspos hY L0 hL0 hYP
    unfold edgeE0Oracle
    refine this.trans ?_
    have t1 : Real.exp (-(Real.pi * Real.sqrt 2 * sj * Y)) / (Real.pi * Real.sqrt 2 * sj) ≤
        Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0) := by
      have hc0 : 0 < Real.pi * Real.sqrt 2 * s0 := by positivity
      apply div_le_div₀ (Real.exp_pos _).le _ hc0 (by nlinarith [Real.pi_pos, Real.sqrt_nonneg 2])
      · apply Real.exp_le_exp.2
        have : 0 ≤ Real.pi * Real.sqrt 2 * Y := by positivity
        nlinarith
    have t2 : Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * sj * (L0 * (9 / 8))) ≤
        Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) := by
      apply Real.exp_le_exp.2
      gcongr
    have t3 : 0 ≤ (1 / 2 : ℝ) ^ nq * Y := by positivity
    rw [hδ']
    nlinarith [mul_le_mul_of_nonneg_right t2 t3]
  have h := cheb_oracle_pointwise_gen f hfd M hM0 hbd n hn _ δ' hv w hw x hx
  have e1 : f ((x / w : ℝ) : ℂ) = edgeE σ (a + α * x) := by
    rw [← edgeEZ_real]
    simp only [hf]
    congr 1
    push_cast
    field_simp
  rw [e1] at h
  exact h

theorem edgeE_window_l1_gen (σ a α w : ℝ) (n nq P : ℕ) (M : ℝ) (hM0 : 0 ≤ M)
    (hMbd : ∀ t : ℂ, ‖t‖ ≤ 9 / 8 → ‖edgeEZ σ ((a : ℂ) + ((α * w : ℝ) : ℂ) * t)‖ ≤ M)
    (hn : 0 < n) (hnq : 0 < nq) (hP : 0 < P)
    (hσ : 0 < σ) (hw : 0 < w) (Y s0 smax : ℝ) (hY : 0 < Y) (L0 : ℝ) (hL0 : 0 < L0) (hYP : Y / P ≤ L0) (hs0 : 0 < s0)
    (hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → s0 ≤ a + α * w * t)
    (hhi : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → a + α * w * t ≤ smax) (m : ℕ) :
    l1 m (∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode a α w n j) Y P nq) k) * chebP k) ≤
      15 * (M) * (lam / 2) ^ n +
        3 * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
          2 * (12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
            (1 / 2 : ℝ) ^ nq * Y)) * lam ^ n := by
  set S : ℝ := |a| + 9 / 8 * (|α| * w) with hS
  set f : ℂ → ℂ := fun t => edgeEZ σ ((a : ℂ) + ((α * w : ℝ) : ℂ) * t) with hf
  have hfd : Differentiable ℂ f := fun z =>
    ((differentiable_edgeEZ σ hσ).differentiableAt.comp z (by fun_prop))
  have hbd : ∀ t ∈ filledE2, ‖f t‖ ≤ M := fun t ht => hMbd t (norm_filledE2_le ht)
  set δ' : ℝ := 2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
          2 * (12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
            (1 / 2 : ℝ) ^ nq * Y) with hδ'
  have hv : ∀ j < n, ‖edgeE0Oracle σ (edgeWinNode a α w n j) Y P nq - f ((chebNode n j : ℝ) : ℂ)‖ ≤ δ' := by
    intro j _
    obtain ⟨h0, h1⟩ := chebNode_mem n j
    set sj := edgeWinNode a α w n j with hsj
    have hlo' : s0 ≤ sj := hlo _ h0 h1
    have hhi' : sj ≤ smax := hhi _ h0 h1
    have hspos : 0 < sj := lt_of_lt_of_le hs0 hlo'
    have hfj : f ((chebNode n j : ℝ) : ℂ) = edgeEcoef σ sj 0 := by
      rw [edgeEcoef_zero, ← edgeEZ_real]
      simp only [hf, hsj, edgeWinNode]
      congr 1
      push_cast
      ring
    rw [hfj, norm_sub_rev]
    have := edgeE0_cheb_err σ sj Y P nq hP hnq hσ hspos hY L0 hL0 hYP
    unfold edgeE0Oracle
    refine this.trans ?_
    have t1 : Real.exp (-(Real.pi * Real.sqrt 2 * sj * Y)) / (Real.pi * Real.sqrt 2 * sj) ≤
        Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0) := by
      have hc0 : 0 < Real.pi * Real.sqrt 2 * s0 := by positivity
      apply div_le_div₀ (Real.exp_pos _).le _ hc0 (by nlinarith [Real.pi_pos, Real.sqrt_nonneg 2])
      · apply Real.exp_le_exp.2
        have : 0 ≤ Real.pi * Real.sqrt 2 * Y := by positivity
        nlinarith
    have t2 : Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * sj * (L0 * (9 / 8))) ≤
        Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) := by
      apply Real.exp_le_exp.2
      gcongr
    have t3 : 0 ≤ (1 / 2 : ℝ) ^ nq * Y := by positivity
    rw [hδ']
    nlinarith [mul_le_mul_of_nonneg_right t2 t3]
  obtain ⟨c, hc', happ⟩ := chebyshev_approx_E2 f Set.univ isOpen_univ
    (fun z _ => (hfd z).differentiableWithinAt) (Set.subset_univ _) M hbd
  exact chebSampleV_l1 n hn f c M hM0 hc' happ _ δ' hv m

theorem sum_edgeWinCoeff_le_gen (σ a α w : ℝ) (n nq P : ℕ) (M : ℝ) (hM0 : 0 ≤ M)
    (hMbd : ∀ t : ℂ, ‖t‖ ≤ 9 / 8 → ‖edgeEZ σ ((a : ℂ) + ((α * w : ℝ) : ℂ) * t)‖ ≤ M)
    (hn : 0 < n) (hnq : 0 < nq) (hP : 0 < P)
    (hσ : 0 < σ) (hw : 0 < w) (Y s0 smax : ℝ) (hY : 0 < Y) (L0 : ℝ) (hL0 : 0 < L0) (hYP : Y / P ≤ L0) (hs0 : 0 < s0)
    (hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → s0 ≤ a + α * w * t)
    (hhi : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → a + α * w * t ≤ smax) (x : ℝ) (hx0 : 0 ≤ x) (hxw : x ≤ w) :
    ∑ r ∈ range n, ‖edgeWinCoeff σ a α w n nq P Y r‖ * x ^ r ≤
      15 * (M) * (lam / 2) ^ n +
        3 * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
          2 * (12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
            (1 / 2 : ℝ) ^ nq * Y)) * lam ^ n := by
  refine le_trans ?_ (edgeE_window_l1_gen σ a α w n nq P M hM0 hMbd hn hnq hP hσ hw Y s0 smax hY L0 hL0 hYP hs0 hlo hhi n)
  unfold l1
  refine Finset.sum_le_sum fun r _ => ?_
  unfold edgeWinCoeff edgeWinPoly
  rw [norm_div, norm_pow, Complex.norm_real, Real.norm_of_nonneg hw.le]
  have hp : 0 < w ^ r := pow_pos hw r
  calc ‖(∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode a α w n j) Y P nq) k) *
        chebP k).coeff r‖ / w ^ r * x ^ r
      ≤ ‖(∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode a α w n j) Y P nq) k) *
        chebP k).coeff r‖ / w ^ r * w ^ r :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hx0 hxw r) (by positivity)
    _ = _ := by field_simp

end ThreeTen
end DirichletDivisor
