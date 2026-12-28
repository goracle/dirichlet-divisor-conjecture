import DirichletDivisor.FrequencyLocalized.SaddleAlg
import DirichletDivisor.FrequencyLocalized.CubicSaddleTotal
import DirichletDivisor.FrequencyLocalized.CubicSaddleTwoSided

/-!
# WP9(a): matching the recentred integrand to the Lemma 5.5 evaluator (Hiary (4.32)–(4.39))

`h_k(z) = c z³ − β z²` with `β = 1/(4α₂) − 3 c y_k`, and `(y_k+z)^j` expands binomially, so
`∫ (y_k+z)^j e(h_k(z)) dz = Σ_i C(j,i) y_k^{j−i} ∫ saddleIntegrand i c β z dz`.
-/

namespace DirichletDivisor
namespace ThreeTen

open MeasureTheory intervalIntegral

/-- The quadratic coefficient of the recentred cubic. -/
noncomputable def saddleBeta (c a2 y0 : ℝ) : ℝ := 1 / (4 * a2) - 3 * c * y0

theorem saddleH_eq (c a2 y0 z : ℝ) :
    saddleH c a2 y0 z = c * z ^ 3 - saddleBeta c a2 y0 * z ^ 2 := by
  unfold saddleH saddleBeta; ring

theorem saddle_integrand_eq (c a2 y0 : ℝ) (j : ℕ) (z : ℝ) :
    ((y0 + z : ℝ) : ℂ) ^ j * Complex.exp (2 * Real.pi * Complex.I * (saddleH c a2 y0 z : ℂ)) =
      ∑ i ∈ Finset.range (j + 1), ((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i) *
        saddleIntegrand i c (saddleBeta c a2 y0) (z : ℂ) := by
  unfold saddleIntegrand
  rw [saddleH_eq]
  push_cast
  rw [add_comm (y0 : ℂ) z, add_pow, Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  ring_nf

/-- At the saddle point, `β = √(1 − 24 c α₂ u) / (4 α₂)`. -/
theorem saddleBeta_at_saddle (c a2 u : ℝ) (hc : c ≠ 0) (ha : a2 ≠ 0) :
    saddleBeta c a2 (saddleY c a2 u) = Real.sqrt (1 - 24 * c * a2 * u) / (4 * a2) := by
  unfold saddleBeta saddleY
  field_simp
  ring

theorem saddleBeta_pos (c a2 u : ℝ) (hc : c ≠ 0) (ha : 0 < a2) (h : 24 * c * a2 * u < 1) :
    0 < saddleBeta c a2 (saddleY c a2 u) := by
  rw [saddleBeta_at_saddle c a2 u hc ha.ne']
  have : 0 < 1 - 24 * c * a2 * u := by linarith
  positivity

theorem saddleBeta_neg (c a2 u : ℝ) (hc : c ≠ 0) (ha : a2 < 0) (h : 24 * c * a2 * u < 1) :
    saddleBeta c a2 (saddleY c a2 u) < 0 := by
  rw [saddleBeta_at_saddle c a2 u hc ha.ne]
  have : 0 < 1 - 24 * c * a2 * u := by linarith
  have := Real.sqrt_pos.2 this
  exact div_neg_of_pos_of_neg this (by linarith)

/-- Size window for the evaluator hypothesis `|c| R ≤ β/3`: with `|t| ≤ 1/2` and `a2>0`,
`β ≥ 1/(4√2 a2)·…`; here the clean statement `β ≥ (1/4)/(a2·√2)`-free form `β ≥ 1/(8 a2)`. -/
theorem saddleBeta_ge (c a2 u : ℝ) (hc : c ≠ 0) (ha : 0 < a2) (h : |24 * c * a2 * u| ≤ 1 / 2) :
    1 / (8 * a2) ≤ saddleBeta c a2 (saddleY c a2 u) := by
  rw [saddleBeta_at_saddle c a2 u hc ha.ne']
  have h1 := (abs_le.1 h).2
  have h0 : (1 / 2 : ℝ) ≤ 1 - 24 * c * a2 * u := by linarith
  have hs : (1 / 2 : ℝ) ≤ Real.sqrt (1 - 24 * c * a2 * u) := by
    rw [show (1 / 2 : ℝ) = Real.sqrt (1 / 4) by
      rw [show (1 / 4 : ℝ) = (1 / 2) ^ 2 by norm_num]; exact (Real.sqrt_sq (by norm_num)).symm]
    exact Real.sqrt_le_sqrt (by linarith)
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith

/-- Reflection of the family: `saddleIntegrand i c β (−z) = (−1)^i saddleIntegrand i (−c) β z`. -/
theorem saddleIntegrand_neg (i : ℕ) (c β : ℝ) (z : ℂ) :
    saddleIntegrand i c β (-z) = (-1) ^ i * saddleIntegrand i (-c) β z := by
  unfold saddleIntegrand
  rw [neg_pow, show (-z) ^ 3 = -z ^ 3 by ring, show (-z) ^ 2 = z ^ 2 by ring]
  push_cast
  rw [show (-(c : ℂ)) * z ^ 3 - β * z ^ 2 = -((c : ℂ) * (-z ^ 3 * -1) ) - β * z ^ 2 by ring]
  ring_nf

/-- Left piece reflected onto `[0, y0]`. -/
theorem saddle_left_piece (i : ℕ) (c β y0 : ℝ) :
    (∫ z in (-y0 : ℝ)..0, saddleIntegrand i c β (z : ℂ)) =
      (-1) ^ i * ∫ z in (0 : ℝ)..y0, saddleIntegrand i (-c) β (z : ℂ) := by
  have h := intervalIntegral.integral_comp_neg (a := 0) (b := y0)
    (fun z : ℝ => saddleIntegrand i c β (z : ℂ))
  simp only [neg_zero] at h
  rw [← h, ← intervalIntegral.integral_const_mul]
  refine intervalIntegral.integral_congr fun z _ => ?_
  push_cast
  rw [saddleIntegrand_neg]

theorem saddleIntegrand_cont (i : ℕ) (c β : ℝ) :
    Continuous fun z : ℝ => saddleIntegrand i c β (z : ℂ) :=
  (saddleIntegrand_differentiable i c β).continuous.comp Complex.continuous_ofReal

/-- **Two-sided assembly of `I_{k,j}`** (Hiary (4.37)–(4.39) skeleton): the recentred integral over
`[−y₀, K_R]` is a binomial combination of the right-piece approximations `AR i` (family `c`, length
`K_R`) and the reflected left-piece approximations `AL i` (family `−c`, length `y₀`), with the
errors adding. -/
theorem saddle_two_sided_assembly (c β y0 KR : ℝ) (j : ℕ) (hy0 : 0 ≤ y0) (AR AL : ℕ → ℂ) (eR' eL' : ℕ → ℝ)
    (hR : ∀ i ∈ Finset.range (j + 1),
      ‖(∫ z in (0 : ℝ)..KR, saddleIntegrand i c β (z : ℂ)) - AR i‖ ≤ eR' i)
    (hL : ∀ i ∈ Finset.range (j + 1),
      ‖(∫ z in (0 : ℝ)..y0, saddleIntegrand i (-c) β (z : ℂ)) - AL i‖ ≤ eL' i) :
    ‖(∫ z in (-y0 : ℝ)..KR, ∑ i ∈ Finset.range (j + 1), ((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i) *
          saddleIntegrand i c β (z : ℂ)) -
        ∑ i ∈ Finset.range (j + 1), ((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i) *
          (AR i + (-1) ^ i * AL i)‖ ≤
      ∑ i ∈ Finset.range (j + 1), (j.choose i : ℝ) * y0 ^ (j - i) * (eR' i + eL' i) := by
  have hint : ∀ i : ℕ, ∀ a b : ℝ, IntervalIntegrable
      (fun z : ℝ => ((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i) * saddleIntegrand i c β (z : ℂ))
      MeasureTheory.volume a b := fun i a b =>
    (continuous_const.mul (saddleIntegrand_cont i c β)).intervalIntegrable a b
  have hsplit : (∫ z in (-y0 : ℝ)..KR, ∑ i ∈ Finset.range (j + 1), ((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i) *
          saddleIntegrand i c β (z : ℂ)) =
      ∑ i ∈ Finset.range (j + 1), ((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i) *
        ((-1) ^ i * (∫ z in (0 : ℝ)..y0, saddleIntegrand i (-c) β (z : ℂ)) +
          ∫ z in (0 : ℝ)..KR, saddleIntegrand i c β (z : ℂ)) := by
    rw [intervalIntegral.integral_finsetSum (fun i _ => hint i _ _)]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [intervalIntegral.integral_const_mul]
    congr 1
    rw [← intervalIntegral.integral_add_adjacent_intervals
      (b := 0) ((saddleIntegrand_cont i c β).intervalIntegrable _ _)
      ((saddleIntegrand_cont i c β).intervalIntegrable _ _), saddle_left_piece]
  rw [hsplit, ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i hi => ?_)
  have : ((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i) *
        ((-1) ^ i * (∫ z in (0 : ℝ)..y0, saddleIntegrand i (-c) β (z : ℂ)) +
          ∫ z in (0 : ℝ)..KR, saddleIntegrand i c β (z : ℂ)) -
      ((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i) * (AR i + (-1) ^ i * AL i) =
      ((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i) *
        (((∫ z in (0 : ℝ)..KR, saddleIntegrand i c β (z : ℂ)) - AR i) +
          (-1) ^ i * ((∫ z in (0 : ℝ)..y0, saddleIntegrand i (-c) β (z : ℂ)) - AL i)) := by ring
  rw [this, norm_mul, norm_mul, Complex.norm_natCast, norm_pow, Complex.norm_real,
    Real.norm_eq_abs, abs_of_nonneg hy0]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul]
  exact add_le_add (hR i hi) (hL i hi)

/-- The hypotheses of `saddle_total_error'` for one component `i`, packaged. -/
def SaddleParamsOK (c β R K T T' : ℝ) (n nE : ℕ) : Prop :=
  K = R * (Real.sqrt 2 / 2) ∧ 0 < n ∧ 0 < nE ∧ 0 < β ∧ 0 < R ∧ |c| * R ≤ β / 3 ∧ 0 < T ∧
    T ≤ R ∧ 2 * Real.pi * |c| * T ^ 3 ≤ 1 ∧ 0 < T' ∧ T' ≤ K ∧
    4 * Real.pi * β * T' ^ 2 + 2 * Real.pi * |c| * T' ^ 3 ≤ 1

theorem saddle_component_bound (i : ℕ) (c β R K T T' : ℝ) (n nE : ℕ)
    (h : SaddleParamsOK c β R K T T' n nE) :
    ‖(∫ y in (0 : ℝ)..K, saddleIntegrand i c β (y : ℂ)) - saddleTotalApprox i c β K n nE‖ ≤
      saddleTotalErr i c β K R T T' n nE := by
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12⟩ := h
  exact saddle_total_error' i c β R K T T' n nE h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12

/-- **`I_{k,j}` up to explicit error** (Hiary (4.39) skeleton, fully instantiated): both halves are
evaluated by the Lemma 5.5 cubic saddle evaluator with per-component parameters. -/
theorem saddle_Ikj_approx (c a2 y0 N : ℝ) (j : ℕ) (hy0 : 0 ≤ y0)
    (RR TR TR' RL TL TL' : ℕ → ℝ) (nR nER nL nEL : ℕ → ℕ)
    (hR : ∀ i ∈ Finset.range (j + 1),
      SaddleParamsOK c (saddleBeta c a2 y0) (RR i) (N - y0) (TR i) (TR' i) (nR i) (nER i))
    (hL : ∀ i ∈ Finset.range (j + 1),
      SaddleParamsOK (-c) (saddleBeta c a2 y0) (RL i) y0 (TL i) (TL' i) (nL i) (nEL i)) :
    ‖(∫ z in (-y0 : ℝ)..(N - y0), ((y0 + z : ℝ) : ℂ) ^ j *
          Complex.exp (2 * Real.pi * Complex.I * (saddleH c a2 y0 z : ℂ))) -
        ∑ i ∈ Finset.range (j + 1), ((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i) *
          (saddleTotalApprox i c (saddleBeta c a2 y0) (N - y0) (nR i) (nER i) +
            (-1) ^ i * saddleTotalApprox i (-c) (saddleBeta c a2 y0) y0 (nL i) (nEL i))‖ ≤
      ∑ i ∈ Finset.range (j + 1), (j.choose i : ℝ) * y0 ^ (j - i) *
        (saddleTotalErr i c (saddleBeta c a2 y0) (N - y0) (RR i) (TR i) (TR' i) (nR i) (nER i) +
          saddleTotalErr i (-c) (saddleBeta c a2 y0) y0 (RL i) (TL i) (TL' i) (nL i) (nEL i)) := by
  have hfun : (fun z : ℝ => ((y0 + z : ℝ) : ℂ) ^ j *
      Complex.exp (2 * Real.pi * Complex.I * (saddleH c a2 y0 z : ℂ))) =
      fun z : ℝ => ∑ i ∈ Finset.range (j + 1), ((j.choose i : ℕ) : ℂ) * (y0 : ℂ) ^ (j - i) *
        saddleIntegrand i c (saddleBeta c a2 y0) (z : ℂ) :=
    funext fun z => saddle_integrand_eq c a2 y0 j z
  rw [hfun]
  exact saddle_two_sided_assembly c (saddleBeta c a2 y0) y0 (N - y0) j hy0 _ _ _ _
    (fun i hi => saddle_component_bound i c _ _ _ _ _ _ _ (hR i hi))
    (fun i hi => saddle_component_bound i (-c) _ _ _ _ _ _ _ (hL i hi))

end ThreeTen
end DirichletDivisor
