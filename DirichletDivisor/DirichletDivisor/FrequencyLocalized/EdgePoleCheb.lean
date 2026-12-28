import DirichletDivisor.FrequencyLocalized.EdgeChebCoeff
import DirichletDivisor.FrequencyLocalized.MordellEdgeSplit

open MeasureTheory Set Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- Singular-part oracle in the pole cell: the exact degree-`2m` Taylor polynomial at `s = 0`. -/
noncomputable def edgePoleEor (τ a w α : ℝ) (n m : ℕ) : ℕ → ℂ := fun j =>
  edgeEwinCoef (2 * τ) 0 (a + α * w * chebNode n j + 1 / 2) 0 (2 * m) 0

/-- Peeled Chebyshev window polynomial of the pole cell. -/
noncomputable def edgePolePoly (τ a w α : ℝ) (p L n m : ℕ) : ℂ[X] :=
  ∑ k ∈ range n, C (chebSampleV n (edgePeeledValsG τ a w α p L n (edgePoleEor τ a w α n m)) k) * chebP k

/-- **Pole-cell edge window coefficients (polylog route)**. -/
noncomputable def edgePoleCoeff (τ a α w : ℝ) (p L n m : ℕ) (q : ℕ) : ℂ :=
  (edgePolePoly τ a w α p L n m).coeff q / (w : ℂ) ^ q +
    mordellTheta⁻¹ * edgeEwinCoef (2 * τ) 0 (a + 1 / 2) α (2 * m) q

theorem edgePoleEor_err (τ a α w : ℝ) (n m : ℕ) (hτ : 0 < τ)
    (hdw : |a + 1 / 2| + |α| * w ≤ Real.sqrt (2 * τ) / 8) (hw : 0 ≤ w)
    (j : ℕ) (hj : 0 ≤ a + α * w * chebNode n j + 1 / 2 ∧ True) (hnode : chebNode n j ∈ Set.Icc (0 : ℝ) 1) :
    ‖edgePoleEor τ a w α n m j - edgeE (2 * τ) (a + α * w * chebNode n j + 1 / 2)‖ ≤
      6 * ((Real.pi / 4) ^ m / (m.factorial : ℝ)) / Real.sqrt (2 * τ) := by
  have hσ : 0 < 2 * τ := by linarith
  set d : ℝ := a + α * w * chebNode n j + 1 / 2 with hd
  have hdb : |d| + |(0 : ℝ)| * 0 ≤ Real.sqrt (2 * τ) / 8 := by
    have : |d| ≤ |a + 1 / 2| + |α| * w := by
      have e : d = (a + 1 / 2) + α * w * chebNode n j := by rw [hd]; ring
      rw [e]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_mul, abs_of_nonneg hw, abs_of_nonneg hnode.1]
      have := mul_le_mul_of_nonneg_left hnode.2 (mul_nonneg (abs_nonneg α) hw)
      linarith
    simp only [abs_zero, mul_zero, add_zero]
    linarith
  have h := edgeE0_window_poly (2 * τ) d 0 0 0 m hσ le_rfl le_rfl hdb
  have e1 : (∑ j ∈ Finset.range (2 * m), edgeEwinCoef (2 * τ) 0 d 0 (2 * m) j * ((0 : ℝ) : ℂ) ^ j) =
      edgeEwinCoef (2 * τ) 0 d 0 (2 * m) 0 := by
    rcases Nat.eq_zero_or_pos m with hm | hm
    · subst hm; simp [edgeEwinCoef]
    · rw [Finset.sum_eq_single 0]
      · simp
      · intro b _ hb; simp [hb]
      · intro h0; exact absurd (Finset.mem_range.2 (by omega)) h0
  rw [e1] at h
  rw [norm_sub_rev]
  simpa [edgePoleEor, hd] using h

theorem mordellMoment_edgePole_cheb (τ a α w : ℝ) (p L n m : ℕ) (hn : 0 < n) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hw : 0 < w) (hL : 1 ≤ 2 ^ L * (2 * τ))
    (hdw : |a + 1 / 2| + |α| * w ≤ Real.sqrt (2 * τ) / 8)
    (hlo : ∀ t : ℝ, 0 ≤ t → t ≤ 1 → 0 ≤ a + α * w * t + 1 / 2)
    (x : ℝ) (hx : x ∈ Set.Icc (0 : ℝ) w) :
    ‖mordellMomentC (2 * τ) ((a + α * x : ℝ) : ℂ) -
        ∑ q ∈ range (max n (2 * m)), edgePoleCoeff τ a α w p L n m q * (x : ℂ) ^ q‖ ≤
      12 * (8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * (31 / 100)))) * (1 / 2 : ℝ) ^ n +
        2 * n * ((1 / 2 : ℝ) ^ p + 6 * ((Real.pi / 4) ^ m / (m.factorial : ℝ)) / Real.sqrt (2 * τ)) +
        6 * ((Real.pi / 4) ^ m / (m.factorial : ℝ)) / Real.sqrt (2 * τ) := by
  set σ : ℝ := 2 * τ with hσdef
  have hσ : 0 < σ := by rw [hσdef]; linarith
  set r : ℝ := 31 / 100 with hr
  have hs2 : (1.414 : ℝ) < Real.sqrt 2 := by rw [Real.lt_sqrt (by norm_num)]; norm_num
  have hr2 : 2 * r < Real.sqrt 2 / 2 := by rw [hr]; linarith
  have hσ1 : Real.sqrt σ ≤ 1 := by
    rw [Real.sqrt_le_one]; rw [hσdef]; linarith
  have hrc : |a + 1 / 2| + 9 / 8 * (|α| * w) ≤ r := by
    have := mul_nonneg (abs_nonneg α) hw.le
    have hs0 := Real.sqrt_nonneg σ
    have h3 := abs_nonneg (a + 1 / 2)
    rw [hr]; linarith
  set δE : ℝ := 6 * ((Real.pi / 4) ^ m / (m.factorial : ℝ)) / Real.sqrt σ with hδE
  have hEor : ∀ j < n, ‖edgePoleEor τ a w α n m j - edgeE σ (a + α * w * chebNode n j + 1 / 2)‖ ≤ δE := by
    intro j _
    exact edgePoleEor_err τ a α w n m hτ hdw hw.le j ⟨hlo _ (chebNode_mem n j).1 (chebNode_mem n j).2, trivial⟩
      (chebNode_mem n j)
  have hP := edgePeeled_window_chebG τ a α w p L n (edgePoleEor τ a w α n m) δE hn hτ hτ4 hw hL r hr2 hrc hlo hEor x hx
  have hE := edgeE0_window_poly σ (a + 1 / 2) α w x m hσ hx.1 hx.2 hdw
  have hdegP := chebQ_natDegree_lt (chebSampleV n (edgePeeledValsG τ a w α p L n (edgePoleEor τ a w α n m))) n hn
  have hur : ‖((a + α * x : ℝ) : ℂ) + 1 / 2‖ ≤ r := by
    have e : ((a + α * x : ℝ) : ℂ) + 1 / 2 = (((a + 1 / 2) + α * x : ℝ) : ℂ) := by push_cast; ring
    rw [e, Complex.norm_real, Real.norm_eq_abs]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul]
    have : |α| * |x| ≤ |α| * w := mul_le_mul_of_nonneg_left (by rw [abs_of_nonneg hx.1]; exact hx.2) (abs_nonneg _)
    nlinarith [mul_nonneg (abs_nonneg α) hw.le]
  have hsplit := mordellMomentC_eq_peeled_add σ r hσ hr2 _ hur
  rw [two_mul_mordellHalfE] at hsplit
  have hEe : edgeEZ σ (((a + α * x : ℝ) : ℂ) + 1 / 2) = edgeE σ ((a + 1 / 2) + α * x) := by
    rw [← edgeEZ_real]; congr 1; push_cast; ring
  rw [hEe] at hsplit
  set Qp : ℂ[X] := ∑ k ∈ range n, C (chebSampleV n (edgePeeledValsG τ a w α p L n (edgePoleEor τ a w α n m)) k) * chebP k with hQp
  have eP : ∑ q ∈ range (max n (2 * m)), Qp.coeff q / (w : ℂ) ^ q * (x : ℂ) ^ q =
      ∑ q ∈ range (Qp.natDegree + 1), Qp.coeff q / (w : ℂ) ^ q * (x : ℂ) ^ q := by
    symm
    refine Finset.sum_subset (fun r hr => ?_) (fun r _ hr => ?_)
    · simp only [Finset.mem_range] at hr ⊢; omega
    · have : Qp.coeff r = 0 :=
        Polynomial.coeff_eq_zero_of_natDegree_lt (by simp only [Finset.mem_range] at hr; omega)
      rw [this]; simp
  have eE : ∑ q ∈ range (max n (2 * m)), edgeEwinCoef σ 0 (a + 1 / 2) α (2 * m) q * (x : ℂ) ^ q =
      ∑ q ∈ range (2 * m), edgeEwinCoef σ 0 (a + 1 / 2) α (2 * m) q * (x : ℂ) ^ q := by
    symm
    refine Finset.sum_subset (fun r hr => ?_) (fun r _ hr => ?_)
    · simp only [Finset.mem_range] at hr ⊢; omega
    · simp only [Finset.mem_range, not_lt] at hr
      simp [edgeEwinCoef, Finset.Ico_eq_empty_of_le hr]
  have hxs : ((0 : ℝ) + ((a + 1 / 2) + α * x)) = (a + 1 / 2) + α * x := by ring
  rw [hxs] at hE
  have e : mordellMomentC σ ((a + α * x : ℝ) : ℂ) -
      ∑ q ∈ range (max n (2 * m)), edgePoleCoeff τ a α w p L n m q * (x : ℂ) ^ q =
      (mordellPeeledC σ ((a + α * x : ℝ) : ℂ) - ∑ q ∈ range (max n (2 * m)), Qp.coeff q / (w : ℂ) ^ q * (x : ℂ) ^ q) +
      mordellTheta⁻¹ * (edgeE σ ((a + 1 / 2) + α * x) -
        ∑ q ∈ range (max n (2 * m)), edgeEwinCoef σ 0 (a + 1 / 2) α (2 * m) q * (x : ℂ) ^ q) := by
    rw [hsplit]
    unfold edgePoleCoeff
    rw [show edgePolePoly τ a w α p L n m = Qp from rfl, ← hσdef]
    simp only [add_mul, Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum, div_eq_mul_inv]
    ring
  rw [e, eP, eE]
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul, norm_inv, norm_mordellTheta_one, inv_one, one_mul]
  have hθ : ‖mordellTheta⁻¹‖ = 1 := by rw [norm_inv, norm_mordellTheta_one]; simp
  rw [hθ] at hP
  linarith

end ThreeTen
end DirichletDivisor
