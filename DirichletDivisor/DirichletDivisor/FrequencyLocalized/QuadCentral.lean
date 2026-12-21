module

public import DirichletDivisor.FrequencyLocalized.QuadFresnel

@[expose] public section

set_option linter.style.whitespace false

/-!
# Central regime of the outer `y`-integral (Hiary Lemma 5.5)

The inner integral `∫₀^w e((α-θy)x - βx²) dx` is `O(1/g)` when the stationary point is at
distance `g` from `[0,w]`, and `O(1/√β)` always.  Splitting `[0,K]` at cut points `t1 ≤ t2`
(far above the window on `[0,t1]`, far below on `[t2,K]`, anything in the middle) gives
`lemma55_central`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The integrand of the outer `y`-integral. -/
noncomputable def quadOuterTerm (α β θ c w : ℝ) (j : ℕ) (y : ℝ) : ℂ :=
  (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
    ∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)

theorem quadOuterTerm_continuous (α β θ c w : ℝ) (j : ℕ) :
    Continuous (quadOuterTerm α β θ c w j) := by
  have hjoint : Continuous (Function.uncurry fun (y x : ℝ) =>
      quadPhase (α - θ * y) β (x : ℂ)) := by
    unfold quadPhase
    fun_prop
  have hinner : Continuous fun y : ℝ => ∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ) := by
    first
      | exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous'
          (f := fun y x => quadPhase (α - θ * y) β (x : ℂ)) hjoint 0 w
      | exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous
          (f := fun y x => quadPhase (α - θ * y) β (x : ℂ)) (a₀ := 0) hjoint continuous_const
  have hfac : Continuous fun y : ℝ =>
      ((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3)) := by
    fun_prop
  exact hfac.mul hinner

theorem quadOuterTerm_norm_le (α β θ c w K : ℝ) (j : ℕ) (y : ℝ) (hy0 : 0 ≤ y) (hyK : y ≤ K) :
    ‖quadOuterTerm α β θ c w j y‖ ≤
      K ^ j * ‖∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)‖ := by
  unfold quadOuterTerm
  have hexp : ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))‖ = 1 := by
    have := lin_exp_norm (c * y ^ 3) 1
    push_cast at this
    simpa using this
  rw [norm_mul, norm_mul, hexp, mul_one, norm_pow, Complex.norm_real, Real.norm_eq_abs,
    abs_of_nonneg hy0]
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hy0 hyK j) (norm_nonneg _)

/-- Constant bound for the inner integral on a sub-interval gives a bound for the piece. -/
theorem quadOuter_piece_le (α β θ c w K : ℝ) (j : ℕ) (hK : 0 ≤ K) (a b B : ℝ)
    (ha : 0 ≤ a) (hab : a ≤ b) (hbK : b ≤ K)
    (hin : ∀ y ∈ Set.Ioc a b, ‖∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)‖ ≤ B) :
    ‖∫ y in a..b, quadOuterTerm α β θ c w j y‖ ≤ K ^ j * B * (b - a) := by
  have hB : ∀ y ∈ Set.uIoc a b, ‖quadOuterTerm α β θ c w j y‖ ≤ K ^ j * B := by
    intro y hy
    rw [Set.uIoc_of_le hab] at hy
    obtain ⟨h1, h2⟩ := hy
    exact le_trans (quadOuterTerm_norm_le α β θ c w K j y (by linarith) (by linarith))
      (mul_le_mul_of_nonneg_left (hin y ⟨h1, h2⟩) (pow_nonneg hK j))
  have := intervalIntegral.norm_integral_le_of_norm_le_const hB
  rw [abs_of_nonneg (sub_nonneg.mpr hab)] at this
  exact this

theorem farBound_mono (g g0 : ℝ) (hg0 : 0 < g0) (hg : g0 ≤ g) :
    1 / (Real.sqrt 2 * Real.pi * g) + 1 / (2 * Real.pi * g) ≤
      1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0) := by
  have hs2 : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hpi : 0 < Real.pi := Real.pi_pos
  apply add_le_add
  · apply one_div_le_one_div_of_le (by positivity)
    exact mul_le_mul_of_nonneg_left hg (by positivity)
  · apply one_div_le_one_div_of_le (by positivity)
    exact mul_le_mul_of_nonneg_left hg (by positivity)

/-- **Lemma 5.5, outer `y`-integral with a central window.**  If the stationary point is at
distance at least `g0` above the window on `[0,t1]` and at least `g0` below it on `[t2,K]`,
the double integral is at most `K^j (t1 F + (t2-t1) 4/√β + (K-t2) F)`,
`F = 1/(√2 π g0) + 1/(2 π g0)`. -/
theorem lemma55_central (α β θ c K w g0 t1 t2 : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hw : 0 ≤ w) (hg0 : 0 < g0) (h1 : 0 ≤ t1) (h12 : t1 ≤ t2) (h2 : t2 ≤ K)
    (hup : ∀ y ∈ Set.Ioc (0 : ℝ) t1, 2 * β * w + g0 ≤ α - θ * y)
    (hlow : ∀ y ∈ Set.Ioc t2 K, α - θ * y ≤ -g0) :
    ‖∫ y in (0 : ℝ)..K,
        (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
          ∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)‖ ≤
      K ^ j * (t1 * (1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0)) +
        (t2 - t1) * (4 / Real.sqrt β) +
        (K - t2) * (1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0))) := by
  have hcont := quadOuterTerm_continuous α β θ c w j
  have hint : ∀ a b : ℝ, IntervalIntegrable (quadOuterTerm α β θ c w j) volume a b :=
    fun a b => hcont.intervalIntegrable a b
  have hsplit : (∫ y in (0 : ℝ)..K, quadOuterTerm α β θ c w j y) =
      (∫ y in (0 : ℝ)..t1, quadOuterTerm α β θ c w j y) +
        (∫ y in t1..t2, quadOuterTerm α β θ c w j y) +
          (∫ y in t2..K, quadOuterTerm α β θ c w j y) := by
    rw [← intervalIntegral.integral_add_adjacent_intervals (hint 0 t1) (hint t1 K),
      ← intervalIntegral.integral_add_adjacent_intervals (hint t1 t2) (hint t2 K)]
    ring
  have p1 : ‖∫ y in (0 : ℝ)..t1, quadOuterTerm α β θ c w j y‖ ≤
      K ^ j * (1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0)) * (t1 - 0) := by
    apply quadOuter_piece_le α β θ c w K j hK 0 t1 _ le_rfl h1 (by linarith)
    intro y hy
    have hy' := hup y hy
    have hfar := quad_far_alpha_le (α - θ * y) β w hβ hw (by linarith)
    refine le_trans hfar (farBound_mono _ g0 hg0 (by linarith))
  have p2 : ‖∫ y in t1..t2, quadOuterTerm α β θ c w j y‖ ≤
      K ^ j * (4 / Real.sqrt β) * (t2 - t1) := by
    apply quadOuter_piece_le α β θ c w K j hK t1 t2 _ h1 h12 h2
    intro y _
    exact quad_uniform_le _ β w hβ hw
  have p3 : ‖∫ y in t2..K, quadOuterTerm α β θ c w j y‖ ≤
      K ^ j * (1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0)) * (K - t2) := by
    apply quadOuter_piece_le α β θ c w K j hK t2 K _ (by linarith) h2 le_rfl
    intro y hy
    have hy' := hlow y hy
    have hneg := quad_neg_alpha_le (α - θ * y) β w hβ hw (by linarith)
    refine le_trans hneg (farBound_mono _ g0 hg0 (by linarith))
  have hmain : ‖∫ y in (0 : ℝ)..K, quadOuterTerm α β θ c w j y‖ ≤
      K ^ j * (1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0)) * (t1 - 0) +
        K ^ j * (4 / Real.sqrt β) * (t2 - t1) +
        K ^ j * (1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0)) * (K - t2) := by
    rw [hsplit]
    refine le_trans (norm_add₃_le) ?_
    linarith
  refine le_trans hmain (le_of_eq ?_)
  ring

/-- **Lemma 5.5, outer `y`-integral, automatic cut points** (`θ > 0`).  The cuts are the
clamped stationary-point crossings `(α - 2βw - g0)/θ` and `(α + g0)/θ`. -/
theorem lemma55_central_auto (α β θ c K w g0 : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hw : 0 ≤ w) (hθ : 0 < θ) (hg0 : 0 < g0) :
    ‖∫ y in (0 : ℝ)..K,
        (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
          ∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)‖ ≤
      K ^ j *
        (max 0 (min K ((α - 2 * β * w - g0) / θ)) *
            (1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0)) +
          (max (max 0 (min K ((α - 2 * β * w - g0) / θ))) (min K ((α + g0) / θ)) -
              max 0 (min K ((α - 2 * β * w - g0) / θ))) * (4 / Real.sqrt β) +
          (K - max (max 0 (min K ((α - 2 * β * w - g0) / θ))) (min K ((α + g0) / θ))) *
            (1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0))) := by
  set v : ℝ := (α - 2 * β * w - g0) / θ with hv
  set u : ℝ := (α + g0) / θ with hu
  set t1 : ℝ := max 0 (min K v) with ht1
  set t2 : ℝ := max t1 (min K u) with ht2
  have h1 : 0 ≤ t1 := le_max_left _ _
  have h12 : t1 ≤ t2 := le_max_left _ _
  have ht1K : t1 ≤ K := max_le hK (min_le_left _ _)
  have h2 : t2 ≤ K := max_le ht1K (min_le_left _ _)
  have hup : ∀ y ∈ Set.Ioc (0 : ℝ) t1, 2 * β * w + g0 ≤ α - θ * y := by
    intro y hy
    obtain ⟨hy0, hy1⟩ := hy
    have hyv : y ≤ v := by
      rcases le_max_iff.mp hy1 with h | h
      · linarith
      · exact le_trans h (min_le_right _ _)
    have := (le_div_iff₀ hθ).mp hyv
    linarith [mul_comm y θ]
  have hlow : ∀ y ∈ Set.Ioc t2 K, α - θ * y ≤ -g0 := by
    intro y hy
    obtain ⟨hy0, hy1⟩ := hy
    have hmin : min K u < y := lt_of_le_of_lt (le_max_right _ _) hy0
    have huy : u < y := by
      rcases min_lt_iff.mp hmin with h | h
      · linarith
      · exact h
    have := (div_lt_iff₀ hθ).mp huy
    linarith [mul_comm y θ]
  exact lemma55_central α β θ c K w g0 t1 t2 j hβ hK hw hg0 h1 h12 h2 hup hlow

theorem min_add_le_min_add (K v W : ℝ) (hW : 0 ≤ W) :
    min K (v + W) ≤ min K v + W := by
  rcases le_total K v with h | h
  · rw [min_eq_left h]
    exact le_trans (min_le_left _ _) (by linarith)
  · rw [min_eq_right h]
    exact min_le_right _ _

/-- **Lemma 5.5, outer `y`-integral, simplified central bound** (`θ > 0`):
at most `K^j (K F + (2βw + 2g0)/θ · 4/√β)`, `F = 1/(√2 π g0) + 1/(2 π g0)`. -/
theorem lemma55_central_simple (α β θ c K w g0 : ℝ) (j : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hw : 0 ≤ w) (hθ : 0 < θ) (hg0 : 0 < g0) :
    ‖∫ y in (0 : ℝ)..K,
        (((y : ℂ) ^ j) * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((c : ℂ) * (y : ℂ) ^ 3))) *
          ∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ)‖ ≤
      K ^ j * (K * (1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0)) +
        (2 * β * w + 2 * g0) / θ * (4 / Real.sqrt β)) := by
  have h := lemma55_central_auto α β θ c K w g0 j hβ hK hw hθ hg0
  set v : ℝ := (α - 2 * β * w - g0) / θ with hv
  set W : ℝ := (2 * β * w + 2 * g0) / θ with hW
  set u : ℝ := (α + g0) / θ with hu
  set t1 : ℝ := max 0 (min K v) with ht1
  set t2 : ℝ := max t1 (min K u) with ht2
  set F : ℝ := 1 / (Real.sqrt 2 * Real.pi * g0) + 1 / (2 * Real.pi * g0) with hF
  have hs2 : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hpi : 0 < Real.pi := Real.pi_pos
  have hF0 : 0 ≤ F := by positivity
  have hS0 : 0 ≤ 4 / Real.sqrt β := by positivity
  have hW0 : 0 ≤ W := by positivity
  have huvW : u = v + W := by
    rw [hu, hv, hW, ← add_div]
    congr 1
    ring
  have h12 : t1 ≤ t2 := le_max_left _ _
  have hmin : min K v ≤ t1 := le_max_right _ _
  have hdiff : t2 - t1 ≤ W := by
    have hm : min K u ≤ t1 + W := by
      rw [huvW]
      have := min_add_le_min_add K v W hW0
      linarith
    have : t2 ≤ t1 + W := max_le (by linarith) hm
    linarith
  have ht1K : t1 ≤ K := max_le hK (min_le_left _ _)
  have hmain : K ^ j * (t1 * F + (t2 - t1) * (4 / Real.sqrt β) + (K - t2) * F) ≤
      K ^ j * (K * F + W * (4 / Real.sqrt β)) := by
    apply mul_le_mul_of_nonneg_left _ (pow_nonneg hK j)
    have a1 : (t1 + (K - t2)) * F ≤ K * F :=
      mul_le_mul_of_nonneg_right (by linarith) hF0
    have a2 : (t2 - t1) * (4 / Real.sqrt β) ≤ W * (4 / Real.sqrt β) :=
      mul_le_mul_of_nonneg_right hdiff hS0
    nlinarith [a1, a2]
  exact le_trans h hmain

end ThreeTen
end DirichletDivisor
