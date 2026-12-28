module

public import DirichletDivisor.FrequencyLocalized.EdgePeeledCheb
public import DirichletDivisor.FrequencyLocalized.MordellPhase2Size

@[expose] public section

set_option linter.style.whitespace false

open MeasureTheory Set Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- Peeled window polynomial. -/
noncomputable def edgePeeledPoly (τ a w α : ℝ) (p L n : ℕ) (Y : ℝ) (Pn nq : ℕ) : ℂ[X] :=
  ∑ k ∈ range n, C (chebSampleV n (edgePeeledVals τ a w α p L n Y Pn nq) k) * chebP k

/-- **Dyadic-cell edge window coefficients (polylog route)**: peeled Chebyshev window plus
`θ⁻¹ ×` the singular-part Chebyshev window. -/
noncomputable def edgeChebCoeff (τ a α w : ℝ) (p L n nq Pn : ℕ) (Y : ℝ) (r : ℕ) : ℂ :=
  (edgePeeledPoly τ a w α p L n Y Pn nq).coeff r / (w : ℂ) ^ r +
    mordellTheta⁻¹ * edgeWinCoeff (2 * τ) (a + 1 / 2) α w n nq Pn Y r

theorem mordellMoment_edgeCheb (τ a α w : ℝ) (p L n nq Pn : ℕ) (hn : 0 < n) (hnq : 0 < nq) (hPn : 0 < Pn)
    (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (hw : 0 < w) (hL : 1 ≤ 2 ^ L * (2 * τ))
    (Y s0 smax r : ℝ) (hY : 0 < Y) (L0 : ℝ) (hL0 : 0 < L0) (hYP : Y / Pn ≤ L0) (hs0 : 0 < s0) (hr : 2 * r < Real.sqrt 2 / 2)
    (hrc : |a + 1 / 2| + 9 / 8 * (|α| * w) ≤ r)
    (hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → s0 ≤ a + α * w * t + 1 / 2)
    (hhi : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → a + α * w * t + 1 / 2 ≤ smax)
    (x : ℝ) (hx : x ∈ Set.Icc (0 : ℝ) w) :
    ‖mordellMomentC (2 * τ) ((a + α * x : ℝ) : ℂ) -
        ∑ q ∈ range n, edgeChebCoeff τ a α w p L n nq Pn Y q * (x : ℂ) ^ q‖ ≤
      (12 * (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) * (1 / 2 : ℝ) ^ n +
        2 * n * ((1 / 2 : ℝ) ^ p +
          ‖mordellTheta⁻¹‖ * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
            2 * (12 * Real.exp (Real.pi * (2 * τ) * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
              (1 / 2 : ℝ) ^ nq * Y)))) +
      ‖mordellTheta⁻¹‖ * (12 * (2 * (Real.exp (2 * Real.pi * (|a + 1 / 2| + 9 / 8 * (|α| * w)) ^ 2 / (2 * τ)) *
            (Real.sqrt (2 / (2 * τ)) / 2))) * (1 / 2 : ℝ) ^ n +
        2 * n * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
          2 * (12 * Real.exp (Real.pi * (2 * τ) * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
            (1 / 2 : ℝ) ^ nq * Y))) := by
  set σ : ℝ := 2 * τ with hσdef
  have hσ : 0 < σ := by rw [hσdef]; linarith
  have hP := edgePeeled_window_cheb τ a α w p L n nq Pn hn hnq hPn hτ hτ4 hw hL Y s0 smax r hY L0 hL0 hYP hs0 hr hrc
    hlo hhi x hx
  have hE := edgeE_window_cheb σ (a + 1 / 2) α w n nq Pn hn hnq hPn hσ hw Y s0 smax hY L0 hL0 hYP hs0
    (fun t h0 h1 => by have := hlo t h0 h1; linarith)
    (fun t h0 h1 => by have := hhi t h0 h1; linarith) x hx
  have hdegP := chebQ_natDegree_lt (chebSampleV n (edgePeeledVals τ a w α p L n Y Pn nq)) n hn
  have hdegE := chebQ_natDegree_lt (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode (a + 1 / 2) α w n j) Y Pn nq)) n hn
  -- M0 = P + θ⁻¹ E at u = a + α x
  have hur : ‖((a + α * x : ℝ) : ℂ) + 1 / 2‖ ≤ r := by
    have e : ((a + α * x : ℝ) : ℂ) + 1 / 2 = (((a + 1 / 2) + α * x : ℝ) : ℂ) := by push_cast; ring
    rw [e, Complex.norm_real, Real.norm_eq_abs]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul]
    have : |α| * |x| ≤ |α| * w := mul_le_mul_of_nonneg_left (by rw [abs_of_nonneg hx.1]; exact hx.2) (abs_nonneg _)
    nlinarith [mul_nonneg (abs_nonneg α) hw.le]
  have hsplit := mordellMomentC_eq_peeled_add σ r hσ hr _ hur
  rw [two_mul_mordellHalfE] at hsplit
  have hEe : edgeEZ σ (((a + α * x : ℝ) : ℂ) + 1 / 2) = edgeE σ ((a + 1 / 2) + α * x) := by
    rw [← edgeEZ_real]; congr 1; push_cast; ring
  rw [hEe] at hsplit
  -- rewrite finite sums to range n
  have eP : ∑ q ∈ range n, (edgePeeledPoly τ a w α p L n Y Pn nq).coeff q / (w : ℂ) ^ q * (x : ℂ) ^ q =
      ∑ q ∈ range ((∑ k ∈ range n, C (chebSampleV n (edgePeeledVals τ a w α p L n Y Pn nq) k) * chebP k).natDegree + 1),
        (∑ k ∈ range n, C (chebSampleV n (edgePeeledVals τ a w α p L n Y Pn nq) k) * chebP k).coeff q /
          (w : ℂ) ^ q * (x : ℂ) ^ q := by
    unfold edgePeeledPoly
    symm
    refine Finset.sum_subset (fun r hr => ?_) (fun r _ hr => ?_)
    · simp only [Finset.mem_range] at hr ⊢; omega
    · have : (∑ k ∈ range n, C (chebSampleV n (edgePeeledVals τ a w α p L n Y Pn nq) k) * chebP k).coeff r = 0 :=
        Polynomial.coeff_eq_zero_of_natDegree_lt (by simp only [Finset.mem_range] at hr; omega)
      rw [this]; simp
  have eE : ∑ q ∈ range n, edgeWinCoeff σ (a + 1 / 2) α w n nq Pn Y q * (x : ℂ) ^ q =
      ∑ q ∈ range ((∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode (a + 1 / 2) α w n j) Y Pn nq) k) * chebP k).natDegree + 1),
        (∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode (a + 1 / 2) α w n j) Y Pn nq) k) * chebP k).coeff q /
          (w : ℂ) ^ q * (x : ℂ) ^ q := by
    unfold edgeWinCoeff edgeWinPoly
    symm
    refine Finset.sum_subset (fun r hr => ?_) (fun r _ hr => ?_)
    · simp only [Finset.mem_range] at hr ⊢; omega
    · have : (∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode (a + 1 / 2) α w n j) Y Pn nq) k) * chebP k).coeff r = 0 :=
        Polynomial.coeff_eq_zero_of_natDegree_lt (by simp only [Finset.mem_range] at hr; omega)
      rw [this]; simp
  have e : mordellMomentC σ ((a + α * x : ℝ) : ℂ) - ∑ q ∈ range n, edgeChebCoeff τ a α w p L n nq Pn Y q * (x : ℂ) ^ q =
      (mordellPeeledC σ ((a + α * x : ℝ) : ℂ) - ∑ q ∈ range n, (edgePeeledPoly τ a w α p L n Y Pn nq).coeff q /
        (w : ℂ) ^ q * (x : ℂ) ^ q) +
      mordellTheta⁻¹ * (edgeE σ ((a + 1 / 2) + α * x) -
        ∑ q ∈ range n, edgeWinCoeff σ (a + 1 / 2) α w n nq Pn Y q * (x : ℂ) ^ q) := by
    rw [hsplit]
    unfold edgeChebCoeff
    simp only [add_mul, Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum]
    ring
  rw [e, eP, eE]
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul]
  have := mul_le_mul_of_nonneg_left hE (norm_nonneg mordellTheta⁻¹)
  linarith

theorem sum_edgeChebCoeff_le (τ a α w : ℝ) (p L n nq Pn : ℕ) (hn : 0 < n) (hnq : 0 < nq) (hPn : 0 < Pn)
    (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (hw : 0 < w) (hL : 1 ≤ 2 ^ L * (2 * τ))
    (Y s0 smax r : ℝ) (hY : 0 < Y) (L0 : ℝ) (hL0 : 0 < L0) (hYP : Y / Pn ≤ L0) (hs0 : 0 < s0) (hr : 2 * r < Real.sqrt 2 / 2)
    (hrc : |a + 1 / 2| + 9 / 8 * (|α| * w) ≤ r)
    (hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → s0 ≤ a + α * w * t + 1 / 2)
    (hhi : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → a + α * w * t + 1 / 2 ≤ smax) (x : ℝ) (hx0 : 0 ≤ x) (hxw : x ≤ w) :
    ∑ q ∈ range n, ‖edgeChebCoeff τ a α w p L n nq Pn Y q‖ * x ^ q ≤
      (15 * (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) * (lam / 2) ^ n + 3 * ((1 / 2 : ℝ) ^ p + ‖mordellTheta⁻¹‖ * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
            2 * (12 * Real.exp (Real.pi * (2 * τ) * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
              (1 / 2 : ℝ) ^ nq * Y))) * lam ^ n) +
      (15 * (2 * (Real.exp (2 * Real.pi * (|a + 1 / 2| + 9 / 8 * (|α| * w)) ^ 2 / (2 * τ)) * (Real.sqrt (2 / (2 * τ)) / 2))) * (lam / 2) ^ n +
        3 * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
            2 * (12 * Real.exp (Real.pi * (2 * τ) * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
              (1 / 2 : ℝ) ^ nq * Y)) * lam ^ n) := by
  set σ : ℝ := 2 * τ with hσdef
  have hσ : 0 < σ := by rw [hσdef]; linarith
  have hPl := edgePeeled_window_l1 τ a α w p L n nq Pn hn hnq hPn hτ hτ4 hw hL Y s0 smax r hY L0 hL0 hYP hs0 hr hrc
    hlo hhi n
  have hEl := sum_edgeWinCoeff_le σ (a + 1 / 2) α w n nq Pn hn hnq hPn hσ hw Y s0 smax hY L0 hL0 hYP hs0
    (fun t h0 h1 => by have := hlo t h0 h1; linarith)
    (fun t h0 h1 => by have := hhi t h0 h1; linarith) x hx0 hxw
  have hθ : ‖mordellTheta⁻¹‖ = 1 := by rw [norm_inv, norm_mordellTheta_one]; simp
  have hP2 : ∑ q ∈ range n, ‖(edgePeeledPoly τ a w α p L n Y Pn nq).coeff q / (w : ℂ) ^ q‖ * x ^ q ≤
      15 * (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) * (lam / 2) ^ n + 3 * ((1 / 2 : ℝ) ^ p + ‖mordellTheta⁻¹‖ * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
            2 * (12 * Real.exp (Real.pi * (2 * τ) * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
              (1 / 2 : ℝ) ^ nq * Y))) * lam ^ n := by
    refine le_trans ?_ hPl
    unfold l1
    refine Finset.sum_le_sum fun q _ => ?_
    unfold edgePeeledPoly
    rw [norm_div, norm_pow, Complex.norm_real, Real.norm_of_nonneg hw.le]
    have hp : 0 < w ^ q := pow_pos hw q
    calc ‖(∑ k ∈ range n, C (chebSampleV n (edgePeeledVals τ a w α p L n Y Pn nq) k) * chebP k).coeff q‖ / w ^ q * x ^ q
        ≤ ‖(∑ k ∈ range n, C (chebSampleV n (edgePeeledVals τ a w α p L n Y Pn nq) k) * chebP k).coeff q‖ / w ^ q * w ^ q :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hx0 hxw q) (by positivity)
      _ = _ := by field_simp
  calc ∑ q ∈ range n, ‖edgeChebCoeff τ a α w p L n nq Pn Y q‖ * x ^ q
      ≤ ∑ q ∈ range n, (‖(edgePeeledPoly τ a w α p L n Y Pn nq).coeff q / (w : ℂ) ^ q‖ * x ^ q +
          ‖edgeWinCoeff σ (a + 1 / 2) α w n nq Pn Y q‖ * x ^ q) := by
        refine Finset.sum_le_sum fun q _ => ?_
        unfold edgeChebCoeff
        have h1 := norm_add_le ((edgePeeledPoly τ a w α p L n Y Pn nq).coeff q / (w : ℂ) ^ q)
          (mordellTheta⁻¹ * edgeWinCoeff σ (a + 1 / 2) α w n nq Pn Y q)
        rw [norm_mul, hθ, one_mul] at h1
        have := mul_le_mul_of_nonneg_right h1 (pow_nonneg hx0 q)
        linarith
    _ = _ := by rw [Finset.sum_add_distrib]
    _ ≤ _ := add_le_add hP2 hEl

theorem mordellMoment_edgeCheb_gen (τ a α w : ℝ) (p L n nq Pn : ℕ) (M : ℝ) (hM0 : 0 ≤ M)
    (hMbd : ∀ t : ℂ, ‖t‖ ≤ 9 / 8 → ‖edgeEZ (2 * τ) (((a + 1 / 2 : ℝ) : ℂ) + ((α * w : ℝ) : ℂ) * t)‖ ≤ M)
    (hn : 0 < n) (hnq : 0 < nq) (hPn : 0 < Pn)
    (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (hw : 0 < w) (hL : 1 ≤ 2 ^ L * (2 * τ))
    (Y s0 smax r : ℝ) (hY : 0 < Y) (L0 : ℝ) (hL0 : 0 < L0) (hYP : Y / Pn ≤ L0) (hs0 : 0 < s0) (hr : 2 * r < Real.sqrt 2 / 2)
    (hrc : |a + 1 / 2| + 9 / 8 * (|α| * w) ≤ r)
    (hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → s0 ≤ a + α * w * t + 1 / 2)
    (hhi : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → a + α * w * t + 1 / 2 ≤ smax)
    (x : ℝ) (hx : x ∈ Set.Icc (0 : ℝ) w) :
    ‖mordellMomentC (2 * τ) ((a + α * x : ℝ) : ℂ) -
        ∑ q ∈ range n, edgeChebCoeff τ a α w p L n nq Pn Y q * (x : ℂ) ^ q‖ ≤
      (12 * (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) * (1 / 2 : ℝ) ^ n +
        2 * n * ((1 / 2 : ℝ) ^ p +
          ‖mordellTheta⁻¹‖ * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
            2 * (12 * Real.exp (Real.pi * (2 * τ) * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
              (1 / 2 : ℝ) ^ nq * Y)))) +
      ‖mordellTheta⁻¹‖ * (12 * (M) * (1 / 2 : ℝ) ^ n +
        2 * n * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
          2 * (12 * Real.exp (Real.pi * (2 * τ) * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
            (1 / 2 : ℝ) ^ nq * Y))) := by
  set σ : ℝ := 2 * τ with hσdef
  have hσ : 0 < σ := by rw [hσdef]; linarith
  have hP := edgePeeled_window_cheb τ a α w p L n nq Pn hn hnq hPn hτ hτ4 hw hL Y s0 smax r hY L0 hL0 hYP hs0 hr hrc
    hlo hhi x hx
  have hE := edgeE_window_cheb_gen σ (a + 1 / 2) α w n nq Pn M hM0 hMbd hn hnq hPn hσ hw Y s0 smax hY L0 hL0 hYP hs0
    (fun t h0 h1 => by have := hlo t h0 h1; linarith)
    (fun t h0 h1 => by have := hhi t h0 h1; linarith) x hx
  have hdegP := chebQ_natDegree_lt (chebSampleV n (edgePeeledVals τ a w α p L n Y Pn nq)) n hn
  have hdegE := chebQ_natDegree_lt (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode (a + 1 / 2) α w n j) Y Pn nq)) n hn
  -- M0 = P + θ⁻¹ E at u = a + α x
  have hur : ‖((a + α * x : ℝ) : ℂ) + 1 / 2‖ ≤ r := by
    have e : ((a + α * x : ℝ) : ℂ) + 1 / 2 = (((a + 1 / 2) + α * x : ℝ) : ℂ) := by push_cast; ring
    rw [e, Complex.norm_real, Real.norm_eq_abs]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul]
    have : |α| * |x| ≤ |α| * w := mul_le_mul_of_nonneg_left (by rw [abs_of_nonneg hx.1]; exact hx.2) (abs_nonneg _)
    nlinarith [mul_nonneg (abs_nonneg α) hw.le]
  have hsplit := mordellMomentC_eq_peeled_add σ r hσ hr _ hur
  rw [two_mul_mordellHalfE] at hsplit
  have hEe : edgeEZ σ (((a + α * x : ℝ) : ℂ) + 1 / 2) = edgeE σ ((a + 1 / 2) + α * x) := by
    rw [← edgeEZ_real]; congr 1; push_cast; ring
  rw [hEe] at hsplit
  -- rewrite finite sums to range n
  have eP : ∑ q ∈ range n, (edgePeeledPoly τ a w α p L n Y Pn nq).coeff q / (w : ℂ) ^ q * (x : ℂ) ^ q =
      ∑ q ∈ range ((∑ k ∈ range n, C (chebSampleV n (edgePeeledVals τ a w α p L n Y Pn nq) k) * chebP k).natDegree + 1),
        (∑ k ∈ range n, C (chebSampleV n (edgePeeledVals τ a w α p L n Y Pn nq) k) * chebP k).coeff q /
          (w : ℂ) ^ q * (x : ℂ) ^ q := by
    unfold edgePeeledPoly
    symm
    refine Finset.sum_subset (fun r hr => ?_) (fun r _ hr => ?_)
    · simp only [Finset.mem_range] at hr ⊢; omega
    · have : (∑ k ∈ range n, C (chebSampleV n (edgePeeledVals τ a w α p L n Y Pn nq) k) * chebP k).coeff r = 0 :=
        Polynomial.coeff_eq_zero_of_natDegree_lt (by simp only [Finset.mem_range] at hr; omega)
      rw [this]; simp
  have eE : ∑ q ∈ range n, edgeWinCoeff σ (a + 1 / 2) α w n nq Pn Y q * (x : ℂ) ^ q =
      ∑ q ∈ range ((∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode (a + 1 / 2) α w n j) Y Pn nq) k) * chebP k).natDegree + 1),
        (∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode (a + 1 / 2) α w n j) Y Pn nq) k) * chebP k).coeff q /
          (w : ℂ) ^ q * (x : ℂ) ^ q := by
    unfold edgeWinCoeff edgeWinPoly
    symm
    refine Finset.sum_subset (fun r hr => ?_) (fun r _ hr => ?_)
    · simp only [Finset.mem_range] at hr ⊢; omega
    · have : (∑ k ∈ range n, C (chebSampleV n (fun j => edgeE0Oracle σ (edgeWinNode (a + 1 / 2) α w n j) Y Pn nq) k) * chebP k).coeff r = 0 :=
        Polynomial.coeff_eq_zero_of_natDegree_lt (by simp only [Finset.mem_range] at hr; omega)
      rw [this]; simp
  have e : mordellMomentC σ ((a + α * x : ℝ) : ℂ) - ∑ q ∈ range n, edgeChebCoeff τ a α w p L n nq Pn Y q * (x : ℂ) ^ q =
      (mordellPeeledC σ ((a + α * x : ℝ) : ℂ) - ∑ q ∈ range n, (edgePeeledPoly τ a w α p L n Y Pn nq).coeff q /
        (w : ℂ) ^ q * (x : ℂ) ^ q) +
      mordellTheta⁻¹ * (edgeE σ ((a + 1 / 2) + α * x) -
        ∑ q ∈ range n, edgeWinCoeff σ (a + 1 / 2) α w n nq Pn Y q * (x : ℂ) ^ q) := by
    rw [hsplit]
    unfold edgeChebCoeff
    simp only [add_mul, Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum]
    ring
  rw [e, eP, eE]
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul]
  have := mul_le_mul_of_nonneg_left hE (norm_nonneg mordellTheta⁻¹)
  linarith

theorem sum_edgeChebCoeff_le_gen (τ a α w : ℝ) (p L n nq Pn : ℕ) (M : ℝ) (hM0 : 0 ≤ M)
    (hMbd : ∀ t : ℂ, ‖t‖ ≤ 9 / 8 → ‖edgeEZ (2 * τ) (((a + 1 / 2 : ℝ) : ℂ) + ((α * w : ℝ) : ℂ) * t)‖ ≤ M)
    (hn : 0 < n) (hnq : 0 < nq) (hPn : 0 < Pn)
    (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) (hw : 0 < w) (hL : 1 ≤ 2 ^ L * (2 * τ))
    (Y s0 smax r : ℝ) (hY : 0 < Y) (L0 : ℝ) (hL0 : 0 < L0) (hYP : Y / Pn ≤ L0) (hs0 : 0 < s0) (hr : 2 * r < Real.sqrt 2 / 2)
    (hrc : |a + 1 / 2| + 9 / 8 * (|α| * w) ≤ r)
    (hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → s0 ≤ a + α * w * t + 1 / 2)
    (hhi : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → a + α * w * t + 1 / 2 ≤ smax) (x : ℝ) (hx0 : 0 ≤ x) (hxw : x ≤ w) :
    ∑ q ∈ range n, ‖edgeChebCoeff τ a α w p L n nq Pn Y q‖ * x ^ q ≤
      (15 * (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) * (lam / 2) ^ n + 3 * ((1 / 2 : ℝ) ^ p + ‖mordellTheta⁻¹‖ * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
            2 * (12 * Real.exp (Real.pi * (2 * τ) * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
              (1 / 2 : ℝ) ^ nq * Y))) * lam ^ n) +
      (15 * (M) * (lam / 2) ^ n +
        3 * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
            2 * (12 * Real.exp (Real.pi * (2 * τ) * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
              (1 / 2 : ℝ) ^ nq * Y)) * lam ^ n) := by
  set σ : ℝ := 2 * τ with hσdef
  have hσ : 0 < σ := by rw [hσdef]; linarith
  have hPl := edgePeeled_window_l1 τ a α w p L n nq Pn hn hnq hPn hτ hτ4 hw hL Y s0 smax r hY L0 hL0 hYP hs0 hr hrc
    hlo hhi n
  have hEl := sum_edgeWinCoeff_le_gen σ (a + 1 / 2) α w n nq Pn M hM0 hMbd hn hnq hPn hσ hw Y s0 smax hY L0 hL0 hYP hs0
    (fun t h0 h1 => by have := hlo t h0 h1; linarith)
    (fun t h0 h1 => by have := hhi t h0 h1; linarith) x hx0 hxw
  have hθ : ‖mordellTheta⁻¹‖ = 1 := by rw [norm_inv, norm_mordellTheta_one]; simp
  have hP2 : ∑ q ∈ range n, ‖(edgePeeledPoly τ a w α p L n Y Pn nq).coeff q / (w : ℂ) ^ q‖ * x ^ q ≤
      15 * (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * r))) * (lam / 2) ^ n + 3 * ((1 / 2 : ℝ) ^ p + ‖mordellTheta⁻¹‖ * (2 * (Real.exp (-(Real.pi * Real.sqrt 2 * s0 * Y)) / (Real.pi * Real.sqrt 2 * s0)) +
            2 * (12 * Real.exp (Real.pi * (2 * τ) * (L0 ^ 2 * (81 / 64)) + 2 * Real.pi * smax * (L0 * (9 / 8))) *
              (1 / 2 : ℝ) ^ nq * Y))) * lam ^ n := by
    refine le_trans ?_ hPl
    unfold l1
    refine Finset.sum_le_sum fun q _ => ?_
    unfold edgePeeledPoly
    rw [norm_div, norm_pow, Complex.norm_real, Real.norm_of_nonneg hw.le]
    have hp : 0 < w ^ q := pow_pos hw q
    calc ‖(∑ k ∈ range n, C (chebSampleV n (edgePeeledVals τ a w α p L n Y Pn nq) k) * chebP k).coeff q‖ / w ^ q * x ^ q
        ≤ ‖(∑ k ∈ range n, C (chebSampleV n (edgePeeledVals τ a w α p L n Y Pn nq) k) * chebP k).coeff q‖ / w ^ q * w ^ q :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hx0 hxw q) (by positivity)
      _ = _ := by field_simp
  calc ∑ q ∈ range n, ‖edgeChebCoeff τ a α w p L n nq Pn Y q‖ * x ^ q
      ≤ ∑ q ∈ range n, (‖(edgePeeledPoly τ a w α p L n Y Pn nq).coeff q / (w : ℂ) ^ q‖ * x ^ q +
          ‖edgeWinCoeff σ (a + 1 / 2) α w n nq Pn Y q‖ * x ^ q) := by
        refine Finset.sum_le_sum fun q _ => ?_
        unfold edgeChebCoeff
        have h1 := norm_add_le ((edgePeeledPoly τ a w α p L n Y Pn nq).coeff q / (w : ℂ) ^ q)
          (mordellTheta⁻¹ * edgeWinCoeff σ (a + 1 / 2) α w n nq Pn Y q)
        rw [norm_mul, hθ, one_mul] at h1
        have := mul_le_mul_of_nonneg_right h1 (pow_nonneg hx0 q)
        linarith
    _ = _ := by rw [Finset.sum_add_distrib]
    _ ≤ _ := add_le_add hP2 hEl

end ThreeTen
end DirichletDivisor
