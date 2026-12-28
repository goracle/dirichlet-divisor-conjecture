module

public import DirichletDivisor.FrequencyLocalized.EdgeChebWindow
public import DirichletDivisor.FrequencyLocalized.MordellPeeledTaylorX
public import DirichletDivisor.FrequencyLocalized.MordellPeelSplit
public import DirichletDivisor.FrequencyLocalized.MordellPeeledBound
public import DirichletDivisor.FrequencyLocalized.MordellPhase2Final
public import DirichletDivisor.FrequencyLocalized.MordellKLink

@[expose] public section

set_option linter.style.whitespace false

open MeasureTheory Set Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- The singular half-line piece is the complex-`s` Gaussian at `s = u + 1/2`. -/
theorem two_mul_mordellHalfE (σ : ℝ) (u : ℂ) :
    2 * mordellHalfE σ u = mordellTheta⁻¹ * edgeEZ σ (u + 1 / 2) := by
  unfold mordellHalfE edgeEZ
  have h : (fun y : ℝ => if 0 < y then mordellNumC σ u y *
      Complex.exp (-((Real.pi : ℂ) * mordellTheta * (y : ℂ))) else 0) =
      (Ioi (0 : ℝ)).indicator (fun y : ℝ => Complex.exp (-((Real.pi * σ : ℝ) : ℂ) * (y : ℂ) ^ 2 +
        (-(2 * (Real.pi : ℂ) * (u + 1 / 2) * mordellTheta)) * (y : ℂ))) := by
    ext y
    by_cases hy : 0 < y
    · rw [Set.indicator_of_mem (by exact hy), if_pos hy]
      unfold mordellNumC
      rw [← Complex.exp_add]
      congr 1
      ring
    · rw [Set.indicator_of_notMem (by exact hy), if_neg hy]
  rw [h, integral_indicator measurableSet_Ioi]
  have := mordellTheta_ne_zero
  field_simp

/-- Oracle values of the peeled remainder `P = M₀ - 2E`: kernel-evaluator values of `M₀` minus the
panel evaluator of the singular part. -/
noncomputable def edgePeeledVals (τ a w α : ℝ) (p L n : ℕ) (Y : ℝ) (Pn nq : ℕ) : ℕ → ℂ := fun j =>
  mordellOracleVals τ a w α p L n j -
    mordellTheta⁻¹ * edgeE0Oracle (2 * τ) (a + α * w * chebNode n j + 1 / 2) Y Pn nq

theorem edgePeeled_window_cheb (τ a α w : ℝ) (p L n nq Pn : ℕ) (hn : 0 < n) (hnq : 0 < nq) (hPn : 0 < Pn)
    (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (hw : 0 < w) (hL : 1 ≤ 2 ^ L * (2 * τ))
    (Y s0 smax r : ℝ) (hY : 0 < Y) (L0 : ℝ) (hL0 : 0 < L0) (hYP : Y / Pn ≤ L0) (hs0 : 0 < s0) (hr : 2 * r < Real.sqrt 2 / 2)
    (hrc : |a + 1 / 2| + 9 / 8 * (|α| * w) ≤ r)
    (hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → s0 ≤ a + α * w * t + 1 / 2)
    (hhi : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → a + α * w * t + 1 / 2 ≤ smax)
    (x : ℝ) (hx : x ∈ Set.Icc (0 : ℝ) w) :
    ‖mordellPeeledC (2 * τ) ((a + α * x : ℝ) : ℂ) -
        ∑ q ∈ range ((∑ k ∈ range n, C (chebSampleV n (edgePeeledVals τ a w α p L n Y Pn nq) k) *
            chebP k).natDegree + 1),
          (∑ k ∈ range n, C (chebSampleV n (edgePeeledVals τ a w α p L n Y Pn nq) k) *
            chebP k).coeff q / (w : ℂ) ^ q * (x : ℂ) ^ q‖ ≤
      12 * (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) * (1 / 2 : ℝ) ^ n +
        2 * n * ((1 / 2 : ℝ) ^ p +
          ‖mordellTheta⁻¹‖ * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
            2 * (12 * Real.exp (Real.pi * (2 * τ) * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
              (1 / 2 : ℝ) ^ nq * Y))) := by
  set σ : ℝ := 2 * τ with hσdef
  have hσ : 0 < σ := by rw [hσdef]; linarith
  have hc : 0 < Real.pi * (Real.sqrt 2 / 2 - 2 * r) := mul_pos Real.pi_pos (by linarith)
  set f : ℂ → ℂ := fun t => mordellPeeledC σ ((a : ℂ) + ((α * w : ℝ) : ℂ) * t) with hf
  have hfd : Differentiable ℂ f := fun z =>
    ((differentiable_mordellPeeledC σ hσ).differentiableAt.comp z (by fun_prop))
  set M : ℝ := 8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r)) with hM
  have hM0 : 0 ≤ M := by positivity
  have hbd : ∀ t ∈ filledE2, ‖f t‖ ≤ M := by
    intro t ht
    have ht' := norm_filledE2_le ht
    refine norm_mordellPeeledC_le σ r hσ hr _ ?_
    have e : (a : ℂ) + ((α * w : ℝ) : ℂ) * t + 1 / 2 = ((a + 1 / 2 : ℝ) : ℂ) + ((α * w : ℝ) : ℂ) * t := by
      push_cast; ring
    rw [e]
    calc ‖((a + 1 / 2 : ℝ) : ℂ) + ((α * w : ℝ) : ℂ) * t‖ ≤ ‖((a + 1 / 2 : ℝ) : ℂ)‖ + ‖((α * w : ℝ) : ℂ) * t‖ :=
          norm_add_le _ _
      _ = |a + 1 / 2| + |α * w| * ‖t‖ := by
          rw [Complex.norm_real, Real.norm_eq_abs, norm_mul, Complex.norm_real, Real.norm_eq_abs]
      _ ≤ r := by
          rw [abs_mul, abs_of_pos hw]
          have := mul_le_mul_of_nonneg_left ht' (mul_nonneg (abs_nonneg α) hw.le)
          linarith
  set δ' : ℝ := 2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
            2 * (12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
              (1 / 2 : ℝ) ^ nq * Y) with hδ'
  have hv : ∀ j < n, ‖edgePeeledVals τ a w α p L n Y Pn nq j - f ((chebNode n j : ℝ) : ℂ)‖ ≤
      (1 / 2 : ℝ) ^ p + ‖mordellTheta⁻¹‖ * δ' := by
    intro j _
    obtain ⟨h0, h1⟩ := chebNode_mem n j
    set u : ℝ := a + α * w * chebNode n j with hu
    have hlo' : s0 ≤ u + 1 / 2 := hlo _ h0 h1
    have hhi' : u + 1 / 2 ≤ smax := hhi _ h0 h1
    have hur : ‖((u : ℝ) : ℂ) + 1 / 2‖ ≤ r := by
      have e : ((u : ℝ) : ℂ) + 1 / 2 = ((u + 1 / 2 : ℝ) : ℂ) := by push_cast; ring
      rw [e, Complex.norm_real, Real.norm_eq_abs]
      have hb : |u + 1 / 2| ≤ |a + 1 / 2| + |α| * w * chebNode n j := by
        have : u + 1 / 2 = (a + 1 / 2) + α * w * chebNode n j := by rw [hu]; ring
        rw [this]
        refine (abs_add_le _ _).trans ?_
        rw [abs_mul, abs_mul, abs_of_pos hw, abs_of_nonneg h0]
      have : |α| * w * chebNode n j ≤ |α| * w := by
        have := mul_nonneg (abs_nonneg α) hw.le
        nlinarith
      nlinarith [mul_nonneg (abs_nonneg α) hw.le]
    have hfj : f ((chebNode n j : ℝ) : ℂ) = mordellPeeledC σ ((u : ℝ) : ℂ) := by
      simp only [hf, hu]; congr 1; push_cast; ring
    have hsplit := mordellMomentC_eq_peeled_add σ r hσ hr ((u : ℝ) : ℂ) hur
    rw [two_mul_mordellHalfE] at hsplit
    have hE : edgeEZ σ (((u : ℝ) : ℂ) + 1 / 2) = edgeE σ (u + 1 / 2) := by
      rw [← edgeEZ_real]; congr 1; push_cast; ring
    rw [hE] at hsplit
    have hu0 : -(1 / 2) ≤ u := by linarith
    have hu1 : u ≤ 1 / 2 := by
      have hs2 : Real.sqrt 2 < 2 := by rw [Real.sqrt_lt' (by norm_num)]; norm_num
      have h1 : ‖((u : ℝ) : ℂ) + 1 / 2‖ = |u + 1 / 2| := by
        have e : ((u : ℝ) : ℂ) + 1 / 2 = ((u + 1 / 2 : ℝ) : ℂ) := by push_cast; ring
        rw [e, Complex.norm_real, Real.norm_eq_abs]
      have := le_abs_self (u + 1 / 2)
      linarith
    have ho := norm_oracle_sub_moment_params τ u hτ hτ4 hu0 hu1 p L hL
    have heo := edgeE0Oracle_err σ (u + 1 / 2) Y s0 smax Pn nq hnq hPn hσ hY L0 hL0 hYP hs0 hlo' hhi'
    have e1 : edgePeeledVals τ a w α p L n Y Pn nq j - f ((chebNode n j : ℝ) : ℂ) =
        (mordellOracleVals τ a w α p L n j - mordellMomentC σ ((u : ℝ) : ℂ)) -
          mordellTheta⁻¹ * (edgeE0Oracle σ (u + 1 / 2) Y Pn nq - edgeE σ (u + 1 / 2)) := by
      rw [hfj]
      unfold edgePeeledVals
      have : mordellPeeledC σ ((u : ℝ) : ℂ) = mordellMomentC σ ((u : ℝ) : ℂ) -
          mordellTheta⁻¹ * edgeE σ (u + 1 / 2) := by rw [hsplit]; ring
      rw [this]
      simp only [hu]
      ring
    rw [e1]
    refine (norm_sub_le _ _).trans ?_
    rw [norm_mul]
    have ho' : ‖mordellOracleVals τ a w α p L n j - mordellMomentC σ ((u : ℝ) : ℂ)‖ ≤ (1 / 2 : ℝ) ^ p := ho
    have := mul_le_mul_of_nonneg_left heo (norm_nonneg mordellTheta⁻¹)
    linarith
  have h := cheb_oracle_pointwise_gen f hfd M hM0 hbd n hn _ _ hv w hw x hx
  have e1 : f ((x / w : ℝ) : ℂ) = mordellPeeledC σ ((a + α * x : ℝ) : ℂ) := by
    simp only [hf]; congr 1; push_cast; field_simp
  rw [e1] at h
  exact h

theorem edgePeeled_window_l1 (τ a α w : ℝ) (p L n nq Pn : ℕ) (hn : 0 < n) (hnq : 0 < nq) (hPn : 0 < Pn)
    (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (hw : 0 < w) (hL : 1 ≤ 2 ^ L * (2 * τ))
    (Y s0 smax r : ℝ) (hY : 0 < Y) (L0 : ℝ) (hL0 : 0 < L0) (hYP : Y / Pn ≤ L0) (hs0 : 0 < s0) (hr : 2 * r < Real.sqrt 2 / 2)
    (hrc : |a + 1 / 2| + 9 / 8 * (|α| * w) ≤ r)
    (hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → s0 ≤ a + α * w * t + 1 / 2)
    (hhi : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → a + α * w * t + 1 / 2 ≤ smax) (m : ℕ) :
    l1 m (∑ k ∈ range n, C (chebSampleV n (edgePeeledVals τ a w α p L n Y Pn nq) k) * chebP k) ≤
      15 * (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) * (lam / 2) ^ n + 3 * ((1 / 2 : ℝ) ^ p + ‖mordellTheta⁻¹‖ * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
            2 * (12 * Real.exp (Real.pi * (2 * τ) * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
              (1 / 2 : ℝ) ^ nq * Y))) * lam ^ n := by
  set σ : ℝ := 2 * τ with hσdef
  have hσ : 0 < σ := by rw [hσdef]; linarith
  have hc : 0 < Real.pi * (Real.sqrt 2 / 2 - 2 * r) := mul_pos Real.pi_pos (by linarith)
  set f : ℂ → ℂ := fun t => mordellPeeledC σ ((a : ℂ) + ((α * w : ℝ) : ℂ) * t) with hf
  have hfd : Differentiable ℂ f := fun z =>
    ((differentiable_mordellPeeledC σ hσ).differentiableAt.comp z (by fun_prop))
  set M : ℝ := 8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r)) with hM
  have hM0 : 0 ≤ M := by positivity
  have hbd : ∀ t ∈ filledE2, ‖f t‖ ≤ M := by
    intro t ht
    have ht' := norm_filledE2_le ht
    refine norm_mordellPeeledC_le σ r hσ hr _ ?_
    have e : (a : ℂ) + ((α * w : ℝ) : ℂ) * t + 1 / 2 = ((a + 1 / 2 : ℝ) : ℂ) + ((α * w : ℝ) : ℂ) * t := by
      push_cast; ring
    rw [e]
    calc ‖((a + 1 / 2 : ℝ) : ℂ) + ((α * w : ℝ) : ℂ) * t‖ ≤ ‖((a + 1 / 2 : ℝ) : ℂ)‖ + ‖((α * w : ℝ) : ℂ) * t‖ :=
          norm_add_le _ _
      _ = |a + 1 / 2| + |α * w| * ‖t‖ := by
          rw [Complex.norm_real, Real.norm_eq_abs, norm_mul, Complex.norm_real, Real.norm_eq_abs]
      _ ≤ r := by
          rw [abs_mul, abs_of_pos hw]
          have := mul_le_mul_of_nonneg_left ht' (mul_nonneg (abs_nonneg α) hw.le)
          linarith
  set δ' : ℝ := 2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
            2 * (12 * Real.exp (Real.pi * σ * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
              (1 / 2 : ℝ) ^ nq * Y) with hδ'
  have hv : ∀ j < n, ‖edgePeeledVals τ a w α p L n Y Pn nq j - f ((chebNode n j : ℝ) : ℂ)‖ ≤
      (1 / 2 : ℝ) ^ p + ‖mordellTheta⁻¹‖ * δ' := by
    intro j _
    obtain ⟨h0, h1⟩ := chebNode_mem n j
    set u : ℝ := a + α * w * chebNode n j with hu
    have hlo' : s0 ≤ u + 1 / 2 := hlo _ h0 h1
    have hhi' : u + 1 / 2 ≤ smax := hhi _ h0 h1
    have hur : ‖((u : ℝ) : ℂ) + 1 / 2‖ ≤ r := by
      have e : ((u : ℝ) : ℂ) + 1 / 2 = ((u + 1 / 2 : ℝ) : ℂ) := by push_cast; ring
      rw [e, Complex.norm_real, Real.norm_eq_abs]
      have hb : |u + 1 / 2| ≤ |a + 1 / 2| + |α| * w * chebNode n j := by
        have : u + 1 / 2 = (a + 1 / 2) + α * w * chebNode n j := by rw [hu]; ring
        rw [this]
        refine (abs_add_le _ _).trans ?_
        rw [abs_mul, abs_mul, abs_of_pos hw, abs_of_nonneg h0]
      have : |α| * w * chebNode n j ≤ |α| * w := by
        have := mul_nonneg (abs_nonneg α) hw.le
        nlinarith
      nlinarith [mul_nonneg (abs_nonneg α) hw.le]
    have hfj : f ((chebNode n j : ℝ) : ℂ) = mordellPeeledC σ ((u : ℝ) : ℂ) := by
      simp only [hf, hu]; congr 1; push_cast; ring
    have hsplit := mordellMomentC_eq_peeled_add σ r hσ hr ((u : ℝ) : ℂ) hur
    rw [two_mul_mordellHalfE] at hsplit
    have hE : edgeEZ σ (((u : ℝ) : ℂ) + 1 / 2) = edgeE σ (u + 1 / 2) := by
      rw [← edgeEZ_real]; congr 1; push_cast; ring
    rw [hE] at hsplit
    have hu0 : -(1 / 2) ≤ u := by linarith
    have hu1 : u ≤ 1 / 2 := by
      have hs2 : Real.sqrt 2 < 2 := by rw [Real.sqrt_lt' (by norm_num)]; norm_num
      have h1 : ‖((u : ℝ) : ℂ) + 1 / 2‖ = |u + 1 / 2| := by
        have e : ((u : ℝ) : ℂ) + 1 / 2 = ((u + 1 / 2 : ℝ) : ℂ) := by push_cast; ring
        rw [e, Complex.norm_real, Real.norm_eq_abs]
      have := le_abs_self (u + 1 / 2)
      linarith
    have ho := norm_oracle_sub_moment_params τ u hτ hτ4 hu0 hu1 p L hL
    have heo := edgeE0Oracle_err σ (u + 1 / 2) Y s0 smax Pn nq hnq hPn hσ hY L0 hL0 hYP hs0 hlo' hhi'
    have e1 : edgePeeledVals τ a w α p L n Y Pn nq j - f ((chebNode n j : ℝ) : ℂ) =
        (mordellOracleVals τ a w α p L n j - mordellMomentC σ ((u : ℝ) : ℂ)) -
          mordellTheta⁻¹ * (edgeE0Oracle σ (u + 1 / 2) Y Pn nq - edgeE σ (u + 1 / 2)) := by
      rw [hfj]
      unfold edgePeeledVals
      have : mordellPeeledC σ ((u : ℝ) : ℂ) = mordellMomentC σ ((u : ℝ) : ℂ) -
          mordellTheta⁻¹ * edgeE σ (u + 1 / 2) := by rw [hsplit]; ring
      rw [this]
      simp only [hu]
      ring
    rw [e1]
    refine (norm_sub_le _ _).trans ?_
    rw [norm_mul]
    have ho' : ‖mordellOracleVals τ a w α p L n j - mordellMomentC σ ((u : ℝ) : ℂ)‖ ≤ (1 / 2 : ℝ) ^ p := ho
    have := mul_le_mul_of_nonneg_left heo (norm_nonneg mordellTheta⁻¹)
    linarith
  obtain ⟨c, hc', happ⟩ := chebyshev_approx_E2 f Set.univ isOpen_univ
    (fun z _ => (hfd z).differentiableWithinAt) (Set.subset_univ _) M hbd
  exact chebSampleV_l1 n hn f c M hM0 hc' happ _ _ hv m

/-- Peeled oracle values with an abstract oracle for the singular part. -/
noncomputable def edgePeeledValsG (τ a w α : ℝ) (p L n : ℕ) (Eor : ℕ → ℂ) : ℕ → ℂ := fun j =>
  mordellOracleVals τ a w α p L n j - mordellTheta⁻¹ * Eor j

theorem edgePeeled_window_chebG (τ a α w : ℝ) (p L n : ℕ) (Eor : ℕ → ℂ) (δE : ℝ) (hn : 0 < n)
    (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (hw : 0 < w) (hL : 1 ≤ 2 ^ L * (2 * τ))
    (r : ℝ) (hr : 2 * r < Real.sqrt 2 / 2)
    (hrc : |a + 1 / 2| + 9 / 8 * (|α| * w) ≤ r)
    (hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → 0 ≤ a + α * w * t + 1 / 2)
    (hEor : ∀ j < n, ‖Eor j - edgeE (2 * τ) (a + α * w * chebNode n j + 1 / 2)‖ ≤ δE)
    (x : ℝ) (hx : x ∈ Set.Icc (0 : ℝ) w) :
    ‖mordellPeeledC (2 * τ) ((a + α * x : ℝ) : ℂ) -
        ∑ q ∈ range ((∑ k ∈ range n, C (chebSampleV n (edgePeeledValsG τ a w α p L n Eor) k) *
            chebP k).natDegree + 1),
          (∑ k ∈ range n, C (chebSampleV n (edgePeeledValsG τ a w α p L n Eor) k) *
            chebP k).coeff q / (w : ℂ) ^ q * (x : ℂ) ^ q‖ ≤
      12 * (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) * (1 / 2 : ℝ) ^ n +
        2 * n * ((1 / 2 : ℝ) ^ p +
          ‖mordellTheta⁻¹‖ * δE) := by
  set σ : ℝ := 2 * τ with hσdef
  have hσ : 0 < σ := by rw [hσdef]; linarith
  have hc : 0 < Real.pi * (Real.sqrt 2 / 2 - 2 * r) := mul_pos Real.pi_pos (by linarith)
  set f : ℂ → ℂ := fun t => mordellPeeledC σ ((a : ℂ) + ((α * w : ℝ) : ℂ) * t) with hf
  have hfd : Differentiable ℂ f := fun z =>
    ((differentiable_mordellPeeledC σ hσ).differentiableAt.comp z (by fun_prop))
  set M : ℝ := 8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r)) with hM
  have hM0 : 0 ≤ M := by positivity
  have hbd : ∀ t ∈ filledE2, ‖f t‖ ≤ M := by
    intro t ht
    have ht' := norm_filledE2_le ht
    refine norm_mordellPeeledC_le σ r hσ hr _ ?_
    have e : (a : ℂ) + ((α * w : ℝ) : ℂ) * t + 1 / 2 = ((a + 1 / 2 : ℝ) : ℂ) + ((α * w : ℝ) : ℂ) * t := by
      push_cast; ring
    rw [e]
    calc ‖((a + 1 / 2 : ℝ) : ℂ) + ((α * w : ℝ) : ℂ) * t‖ ≤ ‖((a + 1 / 2 : ℝ) : ℂ)‖ + ‖((α * w : ℝ) : ℂ) * t‖ :=
          norm_add_le _ _
      _ = |a + 1 / 2| + |α * w| * ‖t‖ := by
          rw [Complex.norm_real, Real.norm_eq_abs, norm_mul, Complex.norm_real, Real.norm_eq_abs]
      _ ≤ r := by
          rw [abs_mul, abs_of_pos hw]
          have := mul_le_mul_of_nonneg_left ht' (mul_nonneg (abs_nonneg α) hw.le)
          linarith
  have hv : ∀ j < n, ‖edgePeeledValsG τ a w α p L n Eor j - f ((chebNode n j : ℝ) : ℂ)‖ ≤
      (1 / 2 : ℝ) ^ p + ‖mordellTheta⁻¹‖ * δE := by
    intro j hjn
    obtain ⟨h0, h1⟩ := chebNode_mem n j
    set u : ℝ := a + α * w * chebNode n j with hu
    have hlo' : 0 ≤ u + 1 / 2 := hlo _ h0 h1
    have hur : ‖((u : ℝ) : ℂ) + 1 / 2‖ ≤ r := by
      have e : ((u : ℝ) : ℂ) + 1 / 2 = ((u + 1 / 2 : ℝ) : ℂ) := by push_cast; ring
      rw [e, Complex.norm_real, Real.norm_eq_abs]
      have hb : |u + 1 / 2| ≤ |a + 1 / 2| + |α| * w * chebNode n j := by
        have : u + 1 / 2 = (a + 1 / 2) + α * w * chebNode n j := by rw [hu]; ring
        rw [this]
        refine (abs_add_le _ _).trans ?_
        rw [abs_mul, abs_mul, abs_of_pos hw, abs_of_nonneg h0]
      have : |α| * w * chebNode n j ≤ |α| * w := by
        have := mul_nonneg (abs_nonneg α) hw.le
        nlinarith
      nlinarith [mul_nonneg (abs_nonneg α) hw.le]
    have hfj : f ((chebNode n j : ℝ) : ℂ) = mordellPeeledC σ ((u : ℝ) : ℂ) := by
      simp only [hf, hu]; congr 1; push_cast; ring
    have hsplit := mordellMomentC_eq_peeled_add σ r hσ hr ((u : ℝ) : ℂ) hur
    rw [two_mul_mordellHalfE] at hsplit
    have hE : edgeEZ σ (((u : ℝ) : ℂ) + 1 / 2) = edgeE σ (u + 1 / 2) := by
      rw [← edgeEZ_real]; congr 1; push_cast; ring
    rw [hE] at hsplit
    have hu0 : -(1 / 2) ≤ u := by linarith
    have hu1 : u ≤ 1 / 2 := by
      have hs2 : Real.sqrt 2 < 2 := by rw [Real.sqrt_lt' (by norm_num)]; norm_num
      have h1 : ‖((u : ℝ) : ℂ) + 1 / 2‖ = |u + 1 / 2| := by
        have e : ((u : ℝ) : ℂ) + 1 / 2 = ((u + 1 / 2 : ℝ) : ℂ) := by push_cast; ring
        rw [e, Complex.norm_real, Real.norm_eq_abs]
      have := le_abs_self (u + 1 / 2)
      linarith
    have ho := norm_oracle_sub_moment_params τ u hτ hτ4 hu0 hu1 p L hL
    have heo := hEor j hjn
    have e1 : edgePeeledValsG τ a w α p L n Eor j - f ((chebNode n j : ℝ) : ℂ) =
        (mordellOracleVals τ a w α p L n j - mordellMomentC σ ((u : ℝ) : ℂ)) -
          mordellTheta⁻¹ * (Eor j - edgeE σ (u + 1 / 2)) := by
      rw [hfj]
      unfold edgePeeledValsG
      have : mordellPeeledC σ ((u : ℝ) : ℂ) = mordellMomentC σ ((u : ℝ) : ℂ) -
          mordellTheta⁻¹ * edgeE σ (u + 1 / 2) := by rw [hsplit]; ring
      rw [this]
      simp only [hu]
      ring
    rw [e1]
    refine (norm_sub_le _ _).trans ?_
    rw [norm_mul]
    have ho' : ‖mordellOracleVals τ a w α p L n j - mordellMomentC σ ((u : ℝ) : ℂ)‖ ≤ (1 / 2 : ℝ) ^ p := ho
    have := mul_le_mul_of_nonneg_left heo (norm_nonneg mordellTheta⁻¹)
    linarith
  have h := cheb_oracle_pointwise_gen f hfd M hM0 hbd n hn _ _ hv w hw x hx
  have e1 : f ((x / w : ℝ) : ℂ) = mordellPeeledC σ ((a + α * x : ℝ) : ℂ) := by
    simp only [hf]; congr 1; push_cast; field_simp
  rw [e1] at h
  exact h

theorem edgePeeled_window_l1G (τ a α w : ℝ) (p L n : ℕ) (Eor : ℕ → ℂ) (δE : ℝ) (hn : 0 < n)
    (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (hw : 0 < w) (hL : 1 ≤ 2 ^ L * (2 * τ))
    (r : ℝ) (hr : 2 * r < Real.sqrt 2 / 2)
    (hrc : |a + 1 / 2| + 9 / 8 * (|α| * w) ≤ r)
    (hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → 0 ≤ a + α * w * t + 1 / 2)
    (hEor : ∀ j < n, ‖Eor j - edgeE (2 * τ) (a + α * w * chebNode n j + 1 / 2)‖ ≤ δE) (m : ℕ) :
    l1 m (∑ k ∈ range n, C (chebSampleV n (edgePeeledValsG τ a w α p L n Eor) k) * chebP k) ≤
      15 * (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) * (lam / 2) ^ n + 3 * ((1 / 2 : ℝ) ^ p + ‖mordellTheta⁻¹‖ * δE) * lam ^ n := by
  set σ : ℝ := 2 * τ with hσdef
  have hσ : 0 < σ := by rw [hσdef]; linarith
  have hc : 0 < Real.pi * (Real.sqrt 2 / 2 - 2 * r) := mul_pos Real.pi_pos (by linarith)
  set f : ℂ → ℂ := fun t => mordellPeeledC σ ((a : ℂ) + ((α * w : ℝ) : ℂ) * t) with hf
  have hfd : Differentiable ℂ f := fun z =>
    ((differentiable_mordellPeeledC σ hσ).differentiableAt.comp z (by fun_prop))
  set M : ℝ := 8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r)) with hM
  have hM0 : 0 ≤ M := by positivity
  have hbd : ∀ t ∈ filledE2, ‖f t‖ ≤ M := by
    intro t ht
    have ht' := norm_filledE2_le ht
    refine norm_mordellPeeledC_le σ r hσ hr _ ?_
    have e : (a : ℂ) + ((α * w : ℝ) : ℂ) * t + 1 / 2 = ((a + 1 / 2 : ℝ) : ℂ) + ((α * w : ℝ) : ℂ) * t := by
      push_cast; ring
    rw [e]
    calc ‖((a + 1 / 2 : ℝ) : ℂ) + ((α * w : ℝ) : ℂ) * t‖ ≤ ‖((a + 1 / 2 : ℝ) : ℂ)‖ + ‖((α * w : ℝ) : ℂ) * t‖ :=
          norm_add_le _ _
      _ = |a + 1 / 2| + |α * w| * ‖t‖ := by
          rw [Complex.norm_real, Real.norm_eq_abs, norm_mul, Complex.norm_real, Real.norm_eq_abs]
      _ ≤ r := by
          rw [abs_mul, abs_of_pos hw]
          have := mul_le_mul_of_nonneg_left ht' (mul_nonneg (abs_nonneg α) hw.le)
          linarith
  have hv : ∀ j < n, ‖edgePeeledValsG τ a w α p L n Eor j - f ((chebNode n j : ℝ) : ℂ)‖ ≤
      (1 / 2 : ℝ) ^ p + ‖mordellTheta⁻¹‖ * δE := by
    intro j hjn
    obtain ⟨h0, h1⟩ := chebNode_mem n j
    set u : ℝ := a + α * w * chebNode n j with hu
    have hlo' : 0 ≤ u + 1 / 2 := hlo _ h0 h1
    have hur : ‖((u : ℝ) : ℂ) + 1 / 2‖ ≤ r := by
      have e : ((u : ℝ) : ℂ) + 1 / 2 = ((u + 1 / 2 : ℝ) : ℂ) := by push_cast; ring
      rw [e, Complex.norm_real, Real.norm_eq_abs]
      have hb : |u + 1 / 2| ≤ |a + 1 / 2| + |α| * w * chebNode n j := by
        have : u + 1 / 2 = (a + 1 / 2) + α * w * chebNode n j := by rw [hu]; ring
        rw [this]
        refine (abs_add_le _ _).trans ?_
        rw [abs_mul, abs_mul, abs_of_pos hw, abs_of_nonneg h0]
      have : |α| * w * chebNode n j ≤ |α| * w := by
        have := mul_nonneg (abs_nonneg α) hw.le
        nlinarith
      nlinarith [mul_nonneg (abs_nonneg α) hw.le]
    have hfj : f ((chebNode n j : ℝ) : ℂ) = mordellPeeledC σ ((u : ℝ) : ℂ) := by
      simp only [hf, hu]; congr 1; push_cast; ring
    have hsplit := mordellMomentC_eq_peeled_add σ r hσ hr ((u : ℝ) : ℂ) hur
    rw [two_mul_mordellHalfE] at hsplit
    have hE : edgeEZ σ (((u : ℝ) : ℂ) + 1 / 2) = edgeE σ (u + 1 / 2) := by
      rw [← edgeEZ_real]; congr 1; push_cast; ring
    rw [hE] at hsplit
    have hu0 : -(1 / 2) ≤ u := by linarith
    have hu1 : u ≤ 1 / 2 := by
      have hs2 : Real.sqrt 2 < 2 := by rw [Real.sqrt_lt' (by norm_num)]; norm_num
      have h1 : ‖((u : ℝ) : ℂ) + 1 / 2‖ = |u + 1 / 2| := by
        have e : ((u : ℝ) : ℂ) + 1 / 2 = ((u + 1 / 2 : ℝ) : ℂ) := by push_cast; ring
        rw [e, Complex.norm_real, Real.norm_eq_abs]
      have := le_abs_self (u + 1 / 2)
      linarith
    have ho := norm_oracle_sub_moment_params τ u hτ hτ4 hu0 hu1 p L hL
    have heo := hEor j hjn
    have e1 : edgePeeledValsG τ a w α p L n Eor j - f ((chebNode n j : ℝ) : ℂ) =
        (mordellOracleVals τ a w α p L n j - mordellMomentC σ ((u : ℝ) : ℂ)) -
          mordellTheta⁻¹ * (Eor j - edgeE σ (u + 1 / 2)) := by
      rw [hfj]
      unfold edgePeeledValsG
      have : mordellPeeledC σ ((u : ℝ) : ℂ) = mordellMomentC σ ((u : ℝ) : ℂ) -
          mordellTheta⁻¹ * edgeE σ (u + 1 / 2) := by rw [hsplit]; ring
      rw [this]
      simp only [hu]
      ring
    rw [e1]
    refine (norm_sub_le _ _).trans ?_
    rw [norm_mul]
    have ho' : ‖mordellOracleVals τ a w α p L n j - mordellMomentC σ ((u : ℝ) : ℂ)‖ ≤ (1 / 2 : ℝ) ^ p := ho
    have := mul_le_mul_of_nonneg_left heo (norm_nonneg mordellTheta⁻¹)
    linarith
  obtain ⟨c, hc', happ⟩ := chebyshev_approx_E2 f Set.univ isOpen_univ
    (fun z _ => (hfd z).differentiableWithinAt) (Set.subset_univ _) M hbd
  exact chebSampleV_l1 n hn f c M hM0 hc' happ _ _ hv m

end ThreeTen
end DirichletDivisor
