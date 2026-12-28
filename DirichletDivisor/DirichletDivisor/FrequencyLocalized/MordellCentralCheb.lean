import DirichletDivisor.FrequencyLocalized.MordellPhase2Outer
import DirichletDivisor.FrequencyLocalized.MordellPhase2Final
import DirichletDivisor.FrequencyLocalized.MordellPhase2Size
import DirichletDivisor.FrequencyLocalized.MordellPeelSplit

/-!
# Central Mordell window from `n` oracle values (polylog route)

Replaces the Riemann-sum Taylor window `mordellCentralCoeff` (node count polynomial in `1/δ`) by the
Chebyshev polynomial of the explicit evaluator values `mordellOracleVals` at `n` nodes.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- The Chebyshev window polynomial from the explicit evaluator (`n` nodes, accuracy `2^{-p}`). -/
noncomputable def chebCentralPoly (τ a w α : ℝ) (p L n : ℕ) : ℂ[X] :=
  ∑ k ∈ range n, C (chebSampleV n (mordellOracleVals τ a w α p L n) k) * chebP k

/-- Monomial coefficients of the window polynomial in the variable `x ∈ [0, w]`. -/
noncomputable def chebCentralCoeff (τ a w α : ℝ) (p L n : ℕ) (r : ℕ) : ℂ :=
  (chebCentralPoly τ a w α p L n).coeff r / (w : ℂ) ^ r

theorem decayRate_central_ge (U : ℝ) (hU : U ≤ 49 / 160) : 1 / 4 ≤ mordellDecayRate U := by
  unfold mordellDecayRate
  have h2 : (1.414 : ℝ) < Real.sqrt 2 := by
    rw [Real.lt_sqrt (by norm_num)]; norm_num
  have hp : (3.14 : ℝ) < Real.pi := Real.pi_gt_d2
  nlinarith

/-- **Central window, oracle Chebyshev form.** -/
theorem mordellMoment_central_cheb (τ a w α : ℝ) (p L n : ℕ) (hn : 0 < n) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hL : 1 ≤ 2 ^ L * (2 * τ)) (ha : |a| ≤ 1 / 4) (hα : 0 ≤ α) (hw : 0 < w) (hαw : α * w ≤ 1 / 20) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC (2 * τ) ((a + α * x : ℝ) : ℂ) -
          ∑ r ∈ range n, chebCentralCoeff τ a w α p L n r * (x : ℂ) ^ r‖ ≤
        12 * 32 * (1 / 2 : ℝ) ^ n + 2 * n * (1 / 2 : ℝ) ^ p := by
  intro x hx0 hxw
  have hU : 2 * (|a| + 9 / 8 * (α * w)) < Real.sqrt 2 / 2 := by
    have h2 : (1.414 : ℝ) < Real.sqrt 2 := by
      rw [Real.lt_sqrt (by norm_num)]; norm_num
    nlinarith
  have hpt := mordellMomentC_oracle_pointwise (2 * τ) a w α n hn (by linarith) hα hw hU
    (mordellOracleVals τ a w α p L n) ((1 / 2 : ℝ) ^ p)
    (mordellOracleVals_node_err τ a w α p L n hτ hτ4 hα hw hU hL) x ⟨hx0, hxw⟩
  have hdeg := chebQ_natDegree_lt (chebSampleV n (mordellOracleVals τ a w α p L n)) n hn
  have hU' : |a| + 9 / 8 * (α * w) ≤ 49 / 160 := by
    nlinarith
  have hdr := decayRate_central_ge _ hU'
  have hM : 8 / mordellDecayRate (|a| + 9 / 8 * (α * w)) ≤ 32 := by
    rw [div_le_iff₀ (by linarith)]; linarith
  have e : ∑ r ∈ range n, chebCentralCoeff τ a w α p L n r * (x : ℂ) ^ r =
      ∑ r ∈ range ((∑ k ∈ range n, C (chebSampleV n (mordellOracleVals τ a w α p L n) k) * chebP k).natDegree + 1),
        (∑ k ∈ range n, C (chebSampleV n (mordellOracleVals τ a w α p L n) k) * chebP k).coeff r / (w : ℂ) ^ r *
          (x : ℂ) ^ r := by
    unfold chebCentralCoeff chebCentralPoly
    symm
    refine Finset.sum_subset (fun r hr => ?_) (fun r _ hr => ?_)
    · simp only [Finset.mem_range] at hr ⊢; omega
    · have : (∑ k ∈ range n, C (chebSampleV n (mordellOracleVals τ a w α p L n) k) * chebP k).coeff r = 0 :=
        Polynomial.coeff_eq_zero_of_natDegree_lt (by simp only [Finset.mem_range] at hr; omega)
      rw [this]; simp
  rw [e]
  refine hpt.trans ?_
  have : 12 * (8 / mordellDecayRate (|a| + 9 / 8 * (α * w))) * (1 / 2 : ℝ) ^ n ≤ 12 * 32 * (1 / 2 : ℝ) ^ n := by
    have := pow_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2) n
    nlinarith
  linarith

/-- Signed version: `β < 0` reduces to `(-a, -β)` by evenness of the moment. -/
noncomputable def chebCentralCoeffS (τ a β w : ℝ) (p L n : ℕ) (r : ℕ) : ℂ :=
  if 0 ≤ β then chebCentralCoeff τ a w β p L n r else chebCentralCoeff τ (-a) w (-β) p L n r

theorem mordellMoment_central_cheb_signed (τ a β w : ℝ) (p L n : ℕ) (hn : 0 < n) (hτ : 0 < τ)
    (hτ4 : τ ≤ 1 / 4) (hL : 1 ≤ 2 ^ L * (2 * τ)) (ha : |a| ≤ 1 / 4) (hw : 0 < w)
    (hβw : |β| * w ≤ 1 / 20) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC (2 * τ) ((a + β * x : ℝ) : ℂ) -
          ∑ r ∈ range n, chebCentralCoeffS τ a β w p L n r * (x : ℂ) ^ r‖ ≤
        12 * 32 * (1 / 2 : ℝ) ^ n + 2 * n * (1 / 2 : ℝ) ^ p := by
  intro x hx0 hxw
  by_cases hβ : 0 ≤ β
  · have := mordellMoment_central_cheb τ a w β p L n hn hτ hτ4 hL ha hβ hw
      (by rw [abs_of_nonneg hβ] at hβw; nlinarith) x hx0 hxw
    simpa [chebCentralCoeffS, hβ] using this
  · rw [not_le] at hβ
    have hab : |-a| ≤ 1 / 4 := by rwa [abs_neg]
    have := mordellMoment_central_cheb τ (-a) w (-β) p L n hn hτ hτ4 hL hab (by linarith) hw
      (by rw [abs_of_neg hβ] at hβw; nlinarith) x hx0 hxw
    have e : mordellMomentC (2 * τ) ((a + β * x : ℝ) : ℂ) =
        mordellMomentC (2 * τ) ((-a + -β * x : ℝ) : ℂ) := by
      rw [← mordellMomentC_neg (2 * τ) (((a + β * x : ℝ)) : ℂ)]
      congr 1; push_cast; ring
    rw [e]
    simpa [chebCentralCoeffS, not_le.2 hβ] using this

/-- Polynomial degree / node count for target accuracy `δ`: `n ≥ log₂(2·384/δ)`. -/
noncomputable def chebN (δ : ℝ) : ℕ := ⌈Real.logb 2 (768 / δ)⌉₊ + 1

/-- Per-node accuracy bits: `2^{-p} ≤ δ/(4n)`. -/
noncomputable def chebBits (δ : ℝ) : ℕ := ⌈Real.logb 2 (4 * (chebN δ : ℝ) / δ)⌉₊ + 1

theorem chebN_pos (δ : ℝ) : 0 < chebN δ := by unfold chebN; omega

theorem half_pow_chebN_le (δ : ℝ) (hδ : 0 < δ) : 12 * 32 * (1 / 2 : ℝ) ^ (chebN δ) ≤ δ / 2 := by
  unfold chebN
  have h2 := Nat.le_ceil (Real.logb 2 (768 / δ))
  have h3 : (768 / δ : ℝ) ≤ 2 ^ (⌈Real.logb 2 (768 / δ)⌉₊) := by
    calc (768 / δ : ℝ) = 2 ^ (Real.logb 2 (768 / δ)) := (Real.rpow_logb (by norm_num) (by norm_num) (by positivity)).symm
      _ ≤ 2 ^ ((⌈Real.logb 2 (768 / δ)⌉₊ : ℕ) : ℝ) := Real.rpow_le_rpow_of_exponent_le (by norm_num) h2
      _ = _ := by rw [Real.rpow_natCast]
  rw [pow_succ, one_div, inv_pow]
  have h4 : (0 : ℝ) < 2 ^ (⌈Real.logb 2 (768 / δ)⌉₊) := by positivity
  rw [div_le_iff₀ hδ] at h3
  rw [show (12 * 32 * ((2 ^ ⌈Real.logb 2 (768 / δ)⌉₊)⁻¹ * (2:ℝ)⁻¹)) = 192 / (2 ^ ⌈Real.logb 2 (768 / δ)⌉₊) by
    field_simp; norm_num]
  rw [div_le_iff₀ h4]
  nlinarith

theorem two_n_half_pow_le (δ : ℝ) (hδ : 0 < δ) :
    2 * (chebN δ : ℝ) * (1 / 2 : ℝ) ^ (chebBits δ) ≤ δ / 2 := by
  unfold chebBits
  set X : ℝ := 4 * (chebN δ : ℝ) / δ with hX
  have hn : (0 : ℝ) < chebN δ := by exact_mod_cast chebN_pos δ
  have hXp : 0 < X := by positivity
  have h2 := Nat.le_ceil (Real.logb 2 X)
  have h3 : X ≤ 2 ^ (⌈Real.logb 2 X⌉₊) := by
    calc X = 2 ^ (Real.logb 2 X) := (Real.rpow_logb (by norm_num) (by norm_num) hXp).symm
      _ ≤ 2 ^ ((⌈Real.logb 2 X⌉₊ : ℕ) : ℝ) := Real.rpow_le_rpow_of_exponent_le (by norm_num) h2
      _ = _ := by rw [Real.rpow_natCast]
  have h4 : (0 : ℝ) < 2 ^ (⌈Real.logb 2 X⌉₊) := by positivity
  rw [hX, div_le_iff₀ hδ] at h3
  rw [pow_succ, one_div, inv_pow]
  rw [show 2 * (chebN δ : ℝ) * ((2 ^ ⌈Real.logb 2 X⌉₊)⁻¹ * (2:ℝ)⁻¹) = (chebN δ : ℝ) / (2 ^ ⌈Real.logb 2 X⌉₊) by
    field_simp]
  rw [div_le_iff₀ h4]
  nlinarith

/-- **Central window at accuracy `δ`** with `n = chebN δ` nodes, `p = chebBits δ`: all logarithmic. -/
theorem mordellMoment_central_cheb_delta (τ a β w δ : ℝ) (L : ℕ) (hδ : 0 < δ) (hτ : 0 < τ)
    (hτ4 : τ ≤ 1 / 4) (hL : 1 ≤ 2 ^ L * (2 * τ)) (ha : |a| ≤ 1 / 4) (hw : 0 < w)
    (hβw : |β| * w ≤ 1 / 20) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC (2 * τ) ((a + β * x : ℝ) : ℂ) -
          ∑ r ∈ range (chebN δ), chebCentralCoeffS τ a β w (chebBits δ) L (chebN δ) r * (x : ℂ) ^ r‖ ≤ δ := by
  intro x hx0 hxw
  have h := mordellMoment_central_cheb_signed τ a β w (chebBits δ) L (chebN δ) (chebN_pos δ) hτ hτ4 hL ha hw hβw
    x hx0 hxw
  have h1 := half_pow_chebN_le δ hδ
  have h2 := two_n_half_pow_le δ hδ
  linarith

/-- **ℓ¹ size of the central window polynomial** (all coefficients, rescaled to the unit interval). -/
theorem chebCentralPoly_l1 (τ a w α : ℝ) (p L n : ℕ) (hn : 0 < n) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hL : 1 ≤ 2 ^ L * (2 * τ)) (ha : |a| ≤ 1 / 4) (hα : 0 ≤ α) (hw : 0 < w) (hαw : α * w ≤ 1 / 20) (m : ℕ) :
    l1 m (chebCentralPoly τ a w α p L n) ≤ 15 * 32 * (lam / 2) ^ n + 3 * (1 / 2 : ℝ) ^ p * lam ^ n := by
  have hU : 2 * (|a| + 9 / 8 * (α * w)) < Real.sqrt 2 / 2 := by
    have h2 : (1.414 : ℝ) < Real.sqrt 2 := by
      rw [Real.lt_sqrt (by norm_num)]; norm_num
    nlinarith
  have hσ : 0 < 2 * τ := by linarith
  have hv := mordellOracleVals_node_err τ a w α p L n hτ hτ4 hα hw hU hL
  set v := mordellOracleVals τ a w α p L n with hvdef
  set U := |a| + 9 / 8 * (α * w) with hUdef
  have hc := mordellDecayRate_pos U hU
  set M := 8 / mordellDecayRate U with hMdef
  have hM0 : 0 ≤ M := by positivity
  set f : ℂ → ℂ := mordellSampleFn (2 * τ) a (α * w) with hf
  have hfd : DifferentiableOn ℂ f Set.univ := by
    intro z _
    refine ((differentiableAt_mordellMomentC (2 * τ) hσ _).comp z ?_).differentiableWithinAt
    fun_prop
  have hbd : ∀ t ∈ filledE2, ‖f t‖ ≤ M := by
    intro t ht
    have ht' := norm_filledE2_le ht
    refine norm_mordellMomentC_le_unif (2 * τ) U hσ hU _ ?_
    calc ‖(a : ℂ) + ((α * w : ℝ) : ℂ) * t‖ ≤ ‖(a : ℂ)‖ + ‖((α * w : ℝ) : ℂ) * t‖ := norm_add_le _ _
      _ = |a| + (α * w) * ‖t‖ := by
          rw [Complex.norm_real, Real.norm_eq_abs, norm_mul, Complex.norm_real, Real.norm_of_nonneg
            (mul_nonneg hα hw.le)]
      _ ≤ U := by
          rw [hUdef]
          have := mul_le_mul_of_nonneg_left ht' (mul_nonneg hα hw.le)
          linarith
  obtain ⟨c, hc', happ⟩ := chebyshev_approx_E2 f Set.univ isOpen_univ hfd (Set.subset_univ _) M hbd
  have hU' : |a| + 9 / 8 * (α * w) ≤ 49 / 160 := by nlinarith
  have hdr := decayRate_central_ge _ hU'
  have hMle : M ≤ 32 := by
    rw [hMdef, div_le_iff₀ (by linarith)]; linarith
  have hl := chebSampleV_l1 n hn f c M hM0 hc' happ v ((1 / 2 : ℝ) ^ p) hv m
  unfold chebCentralPoly
  refine hl.trans ?_
  have hlam : 0 < lam / 2 := by linarith [lam_ge_six]
  have := pow_pos hlam n
  nlinarith

/-- Weighted coefficient sum: `∑_{r<n} ‖c_r‖ x^r ≤ ℓ¹` for `0 ≤ x ≤ w`. -/
theorem sum_chebCentralCoeff_le (τ a w α : ℝ) (p L n : ℕ) (hn : 0 < n) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hL : 1 ≤ 2 ^ L * (2 * τ)) (ha : |a| ≤ 1 / 4) (hα : 0 ≤ α) (hw : 0 < w) (hαw : α * w ≤ 1 / 20)
    (x : ℝ) (hx0 : 0 ≤ x) (hxw : x ≤ w) :
    ∑ r ∈ range n, ‖chebCentralCoeff τ a w α p L n r‖ * x ^ r ≤
      15 * 32 * (lam / 2) ^ n + 3 * (1 / 2 : ℝ) ^ p * lam ^ n := by
  refine le_trans ?_ (chebCentralPoly_l1 τ a w α p L n hn hτ hτ4 hL ha hα hw hαw n)
  unfold l1
  refine Finset.sum_le_sum fun r _ => ?_
  unfold chebCentralCoeff
  rw [norm_div, norm_pow, Complex.norm_real, Real.norm_of_nonneg hw.le]
  have hp : 0 < w ^ r := pow_pos hw r
  calc ‖(chebCentralPoly τ a w α p L n).coeff r‖ / w ^ r * x ^ r
      ≤ ‖(chebCentralPoly τ a w α p L n).coeff r‖ / w ^ r * w ^ r :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hx0 hxw r) (by positivity)
    _ = _ := by field_simp

theorem sum_chebCentralCoeffS_le (τ a β w : ℝ) (p L n : ℕ) (hn : 0 < n) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hL : 1 ≤ 2 ^ L * (2 * τ)) (ha : |a| ≤ 1 / 4) (hw : 0 < w) (hβw : |β| * w ≤ 1 / 20)
    (x : ℝ) (hx0 : 0 ≤ x) (hxw : x ≤ w) :
    ∑ r ∈ range n, ‖chebCentralCoeffS τ a β w p L n r‖ * x ^ r ≤
      15 * 32 * (lam / 2) ^ n + 3 * (1 / 2 : ℝ) ^ p * lam ^ n := by
  by_cases hβ : 0 ≤ β
  · simpa [chebCentralCoeffS, hβ] using
      sum_chebCentralCoeff_le τ a w β p L n hn hτ hτ4 hL ha hβ hw
        (by rw [abs_of_nonneg hβ] at hβw; nlinarith) x hx0 hxw
  · rw [not_le] at hβ
    simpa [chebCentralCoeffS, not_le.2 hβ] using
      sum_chebCentralCoeff_le τ (-a) w (-β) p L n hn hτ hτ4 hL (by rwa [abs_neg]) (by linarith) hw
        (by rw [abs_of_neg hβ] at hβw; nlinarith) x hx0 hxw

/-- Level parameter: `2^L · 2τ ≥ 1`. -/
noncomputable def chebL (τ : ℝ) : ℕ := ⌈Real.logb 2 (1 / (2 * τ))⌉₊

theorem chebL_spec (τ : ℝ) (hτ : 0 < τ) : 1 ≤ 2 ^ chebL τ * (2 * τ) := by
  unfold chebL
  have hpos : 0 < 1 / (2 * τ) := by positivity
  have h2 := Nat.le_ceil (Real.logb 2 (1 / (2 * τ)))
  have h3 : 1 / (2 * τ) ≤ 2 ^ (⌈Real.logb 2 (1 / (2 * τ))⌉₊) := by
    calc 1 / (2 * τ) = 2 ^ (Real.logb 2 (1 / (2 * τ))) := (Real.rpow_logb (by norm_num) (by norm_num) hpos).symm
      _ ≤ 2 ^ ((⌈Real.logb 2 (1 / (2 * τ))⌉₊ : ℕ) : ℝ) := Real.rpow_le_rpow_of_exponent_le (by norm_num) h2
      _ = _ := by rw [Real.rpow_natCast]
  rw [div_le_iff₀ (by positivity)] at h3
  linarith

/-- Window width on which the polynomial is built: `1/(20|β|)` (`1` for `β = 0`). -/
noncomputable def chebW (β : ℝ) : ℝ := if β = 0 then 1 else 1 / (20 * |β|)

theorem chebW_pos (β : ℝ) : 0 < chebW β := by
  unfold chebW; split_ifs with h
  · norm_num
  · have : 0 < |β| := abs_pos.2 h
    positivity

theorem chebW_spec (β : ℝ) : |β| * chebW β ≤ 1 / 20 := by
  unfold chebW; split_ifs with h
  · simp [h]
  · have : 0 < |β| := abs_pos.2 h
    rw [mul_one_div]; rw [div_le_div_iff₀ (by positivity) (by norm_num)]; nlinarith

theorem le_chebW (β w : ℝ) (hβ : β ≠ 0) (hw : 0 ≤ w) (h : |β| * w ≤ 1 / 20) : w ≤ chebW β := by
  unfold chebW; rw [if_neg hβ]
  have : 0 < |β| := abs_pos.2 hβ
  rw [le_div_iff₀ (by positivity)]; nlinarith

/-- Central coefficients, all slopes: Chebyshev window of width `chebW β` (constant for `β = 0`). -/
noncomputable def chebCentralAll (τ u0 β δ : ℝ) (k : ℕ) : ℂ :=
  if β = 0 then (if k = 0 then mordellOracleVals τ u0 1 0 (chebBits δ) (chebL τ) 1 0 else 0)
  else chebCentralCoeffS τ u0 β (chebW β) (chebBits δ) (chebL τ) (chebN δ) k

/-- **Central window, all slopes, accuracy `δ`**: uniform in the window width `w` with `|β| w ≤ 1/20`. -/
theorem mordellMoment_chebCentralAll (τ u0 β w δ : ℝ) (hδ : 0 < δ) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hu0 : |u0| ≤ 1 / 4) (hw : 0 ≤ w) (hβw : |β| * w ≤ 1 / 20) :
    ∀ x : ℝ, 0 ≤ x → x ≤ w →
      ‖mordellMomentC (2 * τ) ((u0 + β * x : ℝ) : ℂ) -
          ∑ r ∈ range (chebN δ), chebCentralAll τ u0 β δ r * (x : ℂ) ^ r‖ ≤ δ := by
  intro x hx0 hxw
  by_cases hβ : β = 0
  · have hn := chebN_pos δ
    have h2 := two_n_half_pow_le δ hδ
    have hnn : (1 : ℝ) ≤ chebN δ := by exact_mod_cast hn
    have hp : (0 : ℝ) < (1 / 2 : ℝ) ^ chebBits δ := by positivity
    have hU : 2 * (|u0| + 9 / 8 * (0 * 1)) < Real.sqrt 2 / 2 := by
      have h2' : (1.414 : ℝ) < Real.sqrt 2 := by
        rw [Real.lt_sqrt (by norm_num)]; norm_num
      nlinarith
    have hv := mordellOracleVals_node_err τ u0 1 0 (chebBits δ) (chebL τ) 1 hτ hτ4 le_rfl one_pos hU
      (chebL_spec τ hτ) 0 one_pos
    have hsum : ∑ r ∈ range (chebN δ), chebCentralAll τ u0 β δ r * (x : ℂ) ^ r =
        mordellOracleVals τ u0 1 0 (chebBits δ) (chebL τ) 1 0 := by
      rw [Finset.sum_eq_single 0]
      · simp [chebCentralAll, hβ]
      · intro r _ hr; simp [chebCentralAll, hβ, hr]
      · intro h; exact absurd (Finset.mem_range.2 hn) h
    rw [hsum]
    have e : mordellSampleFn (2 * τ) u0 (0 * 1) ((chebNode 1 0 : ℝ) : ℂ) =
        mordellMomentC (2 * τ) ((u0 + β * x : ℝ) : ℂ) := by
      unfold mordellSampleFn; subst hβ; congr 1; push_cast; ring
    rw [e] at hv
    rw [norm_sub_rev]
    refine hv.trans ?_
    nlinarith
  · have hw' : w ≤ chebW β := le_chebW β w hβ hw hβw
    have := mordellMoment_central_cheb_delta τ u0 β (chebW β) δ (chebL τ) hδ hτ hτ4 (chebL_spec τ hτ) hu0
      (chebW_pos β) (chebW_spec β) x hx0 (hxw.trans hw')
    simpa [chebCentralAll, hβ] using this

theorem sum_chebCentralAll_le (τ u0 β w δ : ℝ) (hδ : 0 < δ) (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4)
    (hu0 : |u0| ≤ 1 / 4) (hw : 0 ≤ w) (hβw : |β| * w ≤ 1 / 20) (x : ℝ) (hx0 : 0 ≤ x) (hxw : x ≤ w) :
    ∑ r ∈ range (chebN δ), ‖chebCentralAll τ u0 β δ r‖ * x ^ r ≤
      max 1 (15 * 32 * (lam / 2) ^ chebN δ + 3 * (1 / 2 : ℝ) ^ chebBits δ * lam ^ chebN δ) := by
  by_cases hβ : β = 0
  · have hn := chebN_pos δ
    rw [Finset.sum_eq_single 0]
    · simp only [chebCentralAll, hβ, if_true, pow_zero, mul_one]
      have hU : 2 * (|u0| + 9 / 8 * (0 * 1)) < Real.sqrt 2 / 2 := by
        have h2' : (1.414 : ℝ) < Real.sqrt 2 := by
          rw [Real.lt_sqrt (by norm_num)]; norm_num
        nlinarith
      have hv := mordellOracleVals_node_err τ u0 1 0 (chebBits δ) (chebL τ) 1 hτ hτ4 le_rfl one_pos hU
        (chebL_spec τ hτ) 0 one_pos
      have hu2 : 2 * |u0| < Real.sqrt 2 / 2 := by simpa using hU
      have hm := norm_mordellMomentC_le_unif (2 * τ) |u0| (by linarith) hu2 (((chebNode 1 0 : ℝ) * 0 + u0 : ℝ) : ℂ)
        (by rw [Complex.norm_real, Real.norm_eq_abs]; simp)
      have hdr := decayRate_central_ge |u0| (by linarith)
      have hM : 8 / (Real.pi * (Real.sqrt 2 / 2 - 2 * |u0|)) ≤ 32 := by
        unfold mordellDecayRate at hdr
        rw [div_le_iff₀ (by linarith)]; linarith
      have e : mordellSampleFn (2 * τ) u0 (0 * 1) ((chebNode 1 0 : ℝ) : ℂ) =
          mordellMomentC (2 * τ) (((chebNode 1 0 : ℝ) * 0 + u0 : ℝ) : ℂ) := by
        unfold mordellSampleFn; congr 1; push_cast; ring
      rw [e] at hv
      have hp : (1 / 2 : ℝ) ^ chebBits δ ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
      have h1 : ‖mordellOracleVals τ u0 1 0 (chebBits δ) (chebL τ) 1 0‖ ≤ 33 := by
        have := norm_le_norm_add_norm_sub' (mordellOracleVals τ u0 1 0 (chebBits δ) (chebL τ) 1 0)
          (mordellMomentC (2 * τ) (((chebNode 1 0 : ℝ) * 0 + u0 : ℝ) : ℂ))
        have h3 := norm_sub_norm_le (mordellOracleVals τ u0 1 0 (chebBits δ) (chebL τ) 1 0)
          (mordellMomentC (2 * τ) (((chebNode 1 0 : ℝ) * 0 + u0 : ℝ) : ℂ))
        linarith
      refine le_trans h1 (le_trans ?_ (le_max_right _ _))
      have hl6 := lam_ge_six
      have hb : (1 : ℝ) ≤ (lam / 2) ^ chebN δ := one_le_pow₀ (by linarith)
      have : 0 ≤ 3 * (1 / 2 : ℝ) ^ chebBits δ * lam ^ chebN δ := by positivity
      linarith
    · intro r _ hr; simp [chebCentralAll, hβ, hr]
    · intro h; exact absurd (Finset.mem_range.2 hn) h
  · have hw' : w ≤ chebW β := le_chebW β w hβ hw hβw
    have := sum_chebCentralCoeffS_le τ u0 β (chebW β) (chebBits δ) (chebL τ) (chebN δ) (chebN_pos δ) hτ hτ4
      (chebL_spec τ hτ) hu0 (chebW_pos β) (chebW_spec β) x hx0 (hxw.trans hw')
    refine le_trans ?_ (le_max_right _ _)
    simpa [chebCentralAll, hβ] using this

end ThreeTen
end DirichletDivisor
