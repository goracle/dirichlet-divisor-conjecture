module

public import DirichletDivisor.FrequencyLocalized.CubicIntervalAssembly

@[expose] public section

set_option linter.style.whitespace false

/-!
# Parameter choice for the far evaluator (Hiary Lemma 5.3, accuracy part; WP C5)

The evaluator budget `poleBound K s D e r ρ W τ k₀ a b q₁ q₂` has three terms:

1. a frequency-rounding term, small once the scale `K` is large (`q₁ = ⌊aK⌋`, `q₂ = ⌊bK²⌋`);
2. a pole-series truncation term, small once the truncation order `D` is large (independent of `K`);
3. a coefficient-sum term times `2⁻ᵉ`, small once the precision `e` is large (depending on `K`, `D`).

So for every `η > 0` the budget is `≤ η` for all large `D`, then all large `K`, then all large `e`.
We prove this and conclude `farBudget ≤ η`.
-/

open Finset Filter

namespace DirichletDivisor
namespace ThreeTen

/-- Nested "eventually" over a finite index set. -/
theorem eventually_all_finset_nested {ι : Type*} (S : Finset ι) (P : ι → ℕ → ℕ → ℕ → Prop)
    (h : ∀ i ∈ S, ∀ᶠ D in atTop, ∀ᶠ K in atTop, ∀ᶠ e in atTop, P i D K e) :
    ∀ᶠ D in atTop, ∀ᶠ K in atTop, ∀ᶠ e in atTop, ∀ i ∈ S, P i D K e := by
  have h1 := (Filter.eventually_all_finset S).2 h
  filter_upwards [h1] with D hD
  have h2 := (Filter.eventually_all_finset S).2 (fun i hi => hD i hi)
  filter_upwards [h2] with K hK
  exact (Filter.eventually_all_finset S).2 (fun i hi => hK i hi)

/-- Floor rounding of a frequency to the grid `ℤ / K`. -/
theorem abs_sub_floor_div_le (a K : ℝ) (hK : 0 < K) :
    |a - (⌊a * K⌋ : ℝ) / K| ≤ 1 / K := by
  have e : a - (⌊a * K⌋ : ℝ) / K = (a * K - ⌊a * K⌋) / K := by field_simp
  rw [e, abs_of_nonneg (div_nonneg (sub_nonneg.2 (Int.floor_le _)) hK.le)]
  gcongr
  linarith [Int.lt_floor_add_one (a * K)]

/-- **Single pole-sum budget is eventually small.** -/
theorem poleBound_eventually_small (s r : ℕ) (ρ W : ℝ) (hρ0 : 0 ≤ ρ) (hρ : ρ < 1) (hW0 : 0 ≤ W)
    (τ k₀ : ℂ) (a b η : ℝ) (hη : 0 < η) :
    ∀ᶠ D in atTop, ∀ᶠ K in atTop, ∀ᶠ e in atTop,
      poleBound K s D e r ρ W τ k₀ a b ⌊a * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤ η := by
  -- Term 2: truncation in `D`.
  set M : ℝ := (s : ℝ) * (r : ℝ) * (W + 1) ^ (r - 1) with hM
  have hM0 : 0 ≤ M := by positivity
  set δ : ℝ := min 1 (η / (3 * (1 + M))) with hδ
  have hδpos : 0 < δ := lt_min one_pos (by positivity)
  have htail : Tendsto (fun D : ℕ => poleTail ρ D τ k₀) atTop (nhds 0) := by
    unfold poleTail
    have h1 : Tendsto (fun D : ℕ => ρ ^ (D + 1)) atTop (nhds 0) :=
      (tendsto_pow_atTop_nhds_zero_of_lt_one hρ0 hρ).comp (tendsto_add_atTop_nat 1)
    simpa using h1.div_const ((1 - ρ) * ‖τ - k₀‖)
  have hD : ∀ᶠ D in atTop,
      (s : ℝ) * ((r : ℝ) * (W + poleTail ρ D τ k₀) ^ (r - 1) * poleTail ρ D τ k₀) ≤ η / 3 := by
    filter_upwards [htail.eventually (Iio_mem_nhds hδpos)] with D hlt
    have ht0 : 0 ≤ poleTail ρ D τ k₀ := by
      unfold poleTail
      have : 0 < 1 - ρ := by linarith
      positivity
    have ht1 : poleTail ρ D τ k₀ ≤ 1 := hlt.le.trans (min_le_left _ _)
    have ht2 : poleTail ρ D τ k₀ ≤ η / (3 * (1 + M)) := hlt.le.trans (min_le_right _ _)
    have hpow : (W + poleTail ρ D τ k₀) ^ (r - 1) ≤ (W + 1) ^ (r - 1) :=
      pow_le_pow_left₀ (by linarith) (by linarith) _
    calc (s : ℝ) * ((r : ℝ) * (W + poleTail ρ D τ k₀) ^ (r - 1) * poleTail ρ D τ k₀)
        ≤ (s : ℝ) * ((r : ℝ) * (W + 1) ^ (r - 1) * poleTail ρ D τ k₀) := by
          gcongr
      _ = M * poleTail ρ D τ k₀ := by rw [hM]; ring
      _ ≤ M * (η / (3 * (1 + M))) := by gcongr
      _ ≤ η / 3 := by
          rw [← mul_div_assoc, div_le_div_iff₀ (by positivity) (by positivity)]
          nlinarith [hη, hM0]
  -- Term 1: rounding, small for large `K`.
  set C : ℝ := (s : ℝ) * W ^ r * (4 * Real.pi) * ((s : ℝ) + (s : ℝ) ^ 2) with hC
  have hC0 : 0 ≤ C := by positivity
  have hK : ∀ᶠ K : ℕ in atTop,
      (1 : ℝ) ≤ K ∧ (s : ℝ) * W ^ r * (4 * Real.pi * (|a - (⌊a * (K : ℝ)⌋ : ℝ) / K| * (s : ℝ) +
        |b - (⌊b * (K : ℝ) ^ 2⌋ : ℝ) / (K : ℝ) ^ 2| * (s : ℝ) ^ 2)) ≤ η / 3 := by
    filter_upwards [eventually_ge_atTop (⌈3 * C / η⌉₊ + 1)] with K hKge
    have hK1 : (1 : ℝ) ≤ K := by
      have : (1 : ℕ) ≤ K := by omega
      exact_mod_cast this
    have hKpos : (0 : ℝ) < K := by linarith
    refine ⟨hK1, ?_⟩
    have ha := abs_sub_floor_div_le a K hKpos
    have hb : |b - (⌊b * (K : ℝ) ^ 2⌋ : ℝ) / (K : ℝ) ^ 2| ≤ 1 / K := by
      refine (abs_sub_floor_div_le b ((K : ℝ) ^ 2) (by positivity)).trans ?_
      exact one_div_le_one_div_of_le hKpos (by nlinarith)
    have hS : |a - (⌊a * (K : ℝ)⌋ : ℝ) / K| * (s : ℝ) +
        |b - (⌊b * (K : ℝ) ^ 2⌋ : ℝ) / (K : ℝ) ^ 2| * (s : ℝ) ^ 2 ≤
        (1 / K) * (s : ℝ) + (1 / K) * (s : ℝ) ^ 2 :=
      add_le_add (mul_le_mul_of_nonneg_right ha (Nat.cast_nonneg _))
        (mul_le_mul_of_nonneg_right hb (by positivity))
    have hceil : 3 * C / η ≤ K := by
      have h1 : (⌈3 * C / η⌉₊ : ℝ) + 1 ≤ K := by exact_mod_cast hKge
      linarith [Nat.le_ceil (3 * C / η)]
    have hCK : C ≤ η / 3 * K := by
      rw [div_le_iff₀ hη] at hceil
      linarith
    calc (s : ℝ) * W ^ r * (4 * Real.pi * (|a - (⌊a * (K : ℝ)⌋ : ℝ) / K| * (s : ℝ) +
          |b - (⌊b * (K : ℝ) ^ 2⌋ : ℝ) / (K : ℝ) ^ 2| * (s : ℝ) ^ 2))
        ≤ (s : ℝ) * W ^ r * (4 * Real.pi * ((1 / K) * (s : ℝ) + (1 / K) * (s : ℝ) ^ 2)) := by
          gcongr
      _ = C / K := by rw [hC]; field_simp
      _ ≤ η / 3 := by rw [div_le_iff₀ hKpos]; exact hCK
  -- Term 3: precision in `e`.
  have hE : ∀ (D K : ℕ), ∀ᶠ e in atTop,
      (∑ m ∈ range (r * D + 1), ‖((polePoly K D τ k₀) ^ r).coeff m‖) * (1 / 2 : ℝ) ^ e ≤ η / 3 := by
    intro D K
    have h0 : Tendsto (fun e : ℕ => (∑ m ∈ range (r * D + 1), ‖((polePoly K D τ k₀) ^ r).coeff m‖) *
        (1 / 2 : ℝ) ^ e) atTop (nhds 0) := by
      simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0 : ℝ) ≤ 1 / 2)
        (by norm_num : (1 / 2 : ℝ) < 1)).const_mul
          (∑ m ∈ range (r * D + 1), ‖((polePoly K D τ k₀) ^ r).coeff m‖)
    exact (h0.eventually (Iio_mem_nhds (by positivity : (0 : ℝ) < η / 3))).mono fun e he => he.le
  filter_upwards [hD] with D hD'
  filter_upwards [hK] with K hK'
  filter_upwards [hE D K] with e hE'
  unfold poleBound
  linarith [hK'.2]

/-- **Far budget is eventually small** (nested in `D`, then `K`, then `e`). -/
theorem far_budget_eventually_small (s l : ℕ) (ρ W : ℝ) (hρ0 : 0 ≤ ρ) (hρ : ρ < 1)
    (hW0 : 0 ≤ W) (a b t w z : ℝ) (k₀ : ℂ) (η : ℝ) (hη : 0 < η) :
    ∀ᶠ D in atTop, ∀ᶠ K in atTop, ∀ᶠ e in atTop,
      farBudget K s D e l ρ W a b t w z k₀ ⌊(a - z) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
        ⌊(a - w) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤ η := by
  classical
  set c : ℝ := ∑ i ∈ range (l + 1), ‖farCoeff l i‖ * (|z| ^ i + |w| ^ i) with hc
  have hc0 : 0 ≤ c := Finset.sum_nonneg fun i _ => by positivity
  set η' : ℝ := η / (1 + c) with hη'
  have hη'pos : 0 < η' := by positivity
  let S : Finset (ℕ × ℝ) := (range (l + 1)) ×ˢ ({z, w} : Finset ℝ)
  have hn := eventually_all_finset_nested S
    (fun p D K e => poleBound K s D e (l - p.1 + 1) ρ W (t : ℂ) k₀ (a - p.2) b
      ⌊(a - p.2) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤ η')
    (fun p _ => poleBound_eventually_small s (l - p.1 + 1) ρ W hρ0 hρ hW0 (t : ℂ) k₀ (a - p.2) b
      η' hη'pos)
  filter_upwards [hn] with D hD
  filter_upwards [hD] with K hK
  filter_upwards [hK] with e he
  have hz : ∀ i ∈ range (l + 1), poleBound K s D e (l - i + 1) ρ W (t : ℂ) k₀ (a - z) b
      ⌊(a - z) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤ η' := fun i hi =>
    he (i, z) (Finset.mem_product.2 ⟨hi, by simp⟩)
  have hw : ∀ i ∈ range (l + 1), poleBound K s D e (l - i + 1) ρ W (t : ℂ) k₀ (a - w) b
      ⌊(a - w) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤ η' := fun i hi =>
    he (i, w) (Finset.mem_product.2 ⟨hi, by simp⟩)
  unfold farBudget
  calc ∑ i ∈ range (l + 1), ‖farCoeff l i‖ *
        (|z| ^ i * poleBound K s D e (l - i + 1) ρ W (t : ℂ) k₀ (a - z) b
            ⌊(a - z) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ +
          |w| ^ i * poleBound K s D e (l - i + 1) ρ W (t : ℂ) k₀ (a - w) b
            ⌊(a - w) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋)
      ≤ ∑ i ∈ range (l + 1), ‖farCoeff l i‖ * (|z| ^ i * η' + |w| ^ i * η') := by
        refine Finset.sum_le_sum fun i hi => ?_
        refine mul_le_mul_of_nonneg_left (add_le_add ?_ ?_) (norm_nonneg _)
        · exact mul_le_mul_of_nonneg_left (hz i hi) (by positivity)
        · exact mul_le_mul_of_nonneg_left (hw i hi) (by positivity)
    _ = η' * c := by
        rw [hc, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_
        ring
    _ ≤ η := by
        rw [hη', div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
        nlinarith [hc0, hη]

/-- **Far budget is arbitrarily small for a suitable choice of parameters.**  For every `η > 0`
there are an evaluator scale `K ≥ s`, truncation order `D` and precision `e` (with floor-rounded
frequency indices) such that the far-part budget is at most `η`. -/
theorem far_budget_small (s l : ℕ) (ρ W : ℝ) (hρ0 : 0 ≤ ρ) (hρ : ρ < 1) (hW0 : 0 ≤ W)
    (a b t w z : ℝ) (k₀ : ℂ) (η : ℝ) (hη : 0 < η) :
    ∃ K D e : ℕ, 0 < K ∧ s ≤ K ∧
      farBudget K s D e l ρ W a b t w z k₀ ⌊(a - z) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
        ⌊(a - w) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤ η := by
  have hn := far_budget_eventually_small s l ρ W hρ0 hρ hW0 a b t w z k₀ η hη
  obtain ⟨D, hD⟩ := hn.exists
  obtain ⟨K, hK, hKs⟩ := (hD.and (eventually_ge_atTop (s + 1))).exists
  obtain ⟨e, he⟩ := hK.exists
  exact ⟨K, D, e, by omega, by omega, he⟩

/-- **Common parameters for a finite family of far evaluations** (used for the pieces of a
partition): one `(K, D, e)` makes all budgets small simultaneously. -/
theorem far_budget_family_small {ι : Type*} (G : Finset ι) (L : ι → ℕ) (Wp Zp : ι → ℝ)
    (s : ℕ) (ρ W : ℝ) (hρ0 : 0 ≤ ρ) (hρ : ρ < 1) (hW0 : 0 ≤ W)
    (a b t : ℝ) (k₀ : ℂ) (η : ℝ) (hη : 0 < η) :
    ∃ K D e : ℕ, 0 < K ∧ s ≤ K ∧ ∀ g ∈ G,
      farBudget K s D e (L g) ρ W a b t (Wp g) (Zp g) k₀ ⌊(a - Zp g) * (K : ℝ)⌋
        ⌊b * (K : ℝ) ^ 2⌋ ⌊(a - Wp g) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤ η := by
  have hn := eventually_all_finset_nested G
    (fun g D K e => farBudget K s D e (L g) ρ W a b t (Wp g) (Zp g) k₀ ⌊(a - Zp g) * (K : ℝ)⌋
        ⌊b * (K : ℝ) ^ 2⌋ ⌊(a - Wp g) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤ η)
    (fun g _ => far_budget_eventually_small s (L g) ρ W hρ0 hρ hW0 a b t (Wp g) (Zp g) k₀ η hη)
  obtain ⟨D, hD⟩ := hn.exists
  obtain ⟨K, hK, hKs⟩ := (hD.and (eventually_ge_atTop (s + 1))).exists
  obtain ⟨e, he⟩ := hK.exists
  exact ⟨K, D, e, by omega, by omega, he⟩

/-- The zero-frequency budget is a far budget at `t = -1` with `a ↦ a + 2b`. -/
theorem zfBound_eq_farBudget (K s D e l : ℕ) (ρ W a b w z : ℝ) (k₀ : ℂ) (qz₁ qz₂ qw₁ qw₂ : ℤ) :
    zfBound K s D e l ρ W a b w z k₀ qz₁ qz₂ qw₁ qw₂ =
      farBudget K s D e l ρ W (a + 2 * b) b (-1) w z k₀ qz₁ qz₂ qw₁ qw₂ := rfl

/-- With Taylor degree `T = 1` the near budget is the Taylor term plus one zero-frequency budget. -/
theorem nearBudget_T_one (K s D e l : ℕ) (ρ W a b t x₀ w z h R : ℝ) (k₀ : ℂ)
    (qz₁ qz₂ qw₁ qw₂ : ℤ) :
    nearBudget K s D e l 1 ρ W a b t x₀ w z h R k₀ qz₁ qz₂ qw₁ qw₂ =
      ((s + 1 : ℕ) : ℝ) * R ^ l * (2 * (2 * Real.pi * |t| * h)) * |z - w| +
        zfBound K s D e l ρ W a b w z k₀ qz₁ qz₂ qw₁ qw₂ := by
  unfold nearBudget
  simp [Finset.sum_range_one]

/-- **Near partition accuracy.**  For every `η > 0` there are a number of pieces `N`, an evaluator
scale `K ≥ s`, truncation order `D` and precision `e` such that the near evaluation of
`∫_w^z F x^l e(t x)` on `N` equal pieces (Taylor degree `1`, i.e. a midpoint rule on each piece) is
within `η`. -/
theorem near_partition_accuracy (s l : ℕ) (hs1 : 1 ≤ s) (a b t w z R : ℝ) (hwz : w ≤ z)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (η : ℝ) (hη : 0 < η) :
    ∃ N K D e : ℕ, 0 < N ∧ 0 < K ∧ s ≤ K ∧
      ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        ∑ i ∈ range N, nearEval K s D e l 1 a b t (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
          (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N))
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
          ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
          ⌊(a + 2 * b - (w + (i : ℝ) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖ ≤ η := by
  classical
  have hR0 : 0 ≤ R := (abs_nonneg w).trans (hR w ⟨le_rfl, hwz⟩)
  set A : ℝ := ((s + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t|) * (z - w) ^ 2 with hA
  have hA0 : 0 ≤ A := by
    have : 0 ≤ z - w := sub_nonneg.2 hwz
    positivity
  obtain ⟨N, hNge⟩ : ∃ N : ℕ, ⌈Real.pi * |t| * (z - w)⌉₊ + ⌈2 * A / η⌉₊ + 1 ≤ N :=
    ⟨_, le_rfl⟩
  have hN : 0 < N := by omega
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  set d : ℝ := (z - w) / N with hd
  have hd0 : 0 ≤ d := div_nonneg (sub_nonneg.2 hwz) hNpos.le
  have hNd : (N : ℝ) * d = z - w := by rw [hd]; field_simp
  have hN1 : Real.pi * |t| * (z - w) ≤ N := by
    have h1 : (⌈Real.pi * |t| * (z - w)⌉₊ : ℝ) + (⌈2 * A / η⌉₊ : ℝ) + 1 ≤ N := by
      exact_mod_cast hNge
    have h2 := Nat.le_ceil (Real.pi * |t| * (z - w))
    have h3 : (0 : ℝ) ≤ (⌈2 * A / η⌉₊ : ℝ) := Nat.cast_nonneg _
    linarith
  have hN2 : 2 * A / η ≤ N := by
    have h1 : (⌈Real.pi * |t| * (z - w)⌉₊ : ℝ) + (⌈2 * A / η⌉₊ : ℝ) + 1 ≤ N := by
      exact_mod_cast hNge
    have h2 := Nat.le_ceil (2 * A / η)
    have h3 : (0 : ℝ) ≤ (⌈Real.pi * |t| * (z - w)⌉₊ : ℝ) := Nat.cast_nonneg _
    linarith
  -- Taylor-degree hypothesis for `T = 1`.
  have hT : 2 * Real.pi * |t| * (d / 2) / (((1 : ℕ) : ℝ) + 1) ≤ 1 / 2 := by
    have : Real.pi * |t| * d ≤ 1 := by
      have h5 : Real.pi * |t| * d * N ≤ N := by
        calc Real.pi * |t| * d * N = Real.pi * |t| * (N * d) := by ring
          _ = Real.pi * |t| * (z - w) := by rw [hNd]
          _ ≤ N := hN1
      nlinarith
    norm_num
    nlinarith
  -- Zero-frequency parameters, common to all pieces.
  obtain ⟨hρ0, hρ1, -, -, -⟩ := neg_one_pole_data s hs1
  have hη2 : 0 < η / (2 * N) := by positivity
  obtain ⟨K, D, e, hKpos, hsK, hfam⟩ := far_budget_family_small (range N) (fun _ => l)
    (fun i => w + (i : ℝ) * d) (fun i => w + ((i : ℝ) + 1) * d) s
    (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 hρ0 hρ1 zero_le_one (a + 2 * b) b (-1)
    ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) (η / (2 * N)) hη2
  refine ⟨N, K, D, e, hN, hKpos, hsK, ?_⟩
  have hmain := near_partition_eval_error_canonical K s D e l 1 N hKpos hsK hs1 hN a b t w z R hwz hR
    (by simpa [hd] using hT)
    (fun i => ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * d)) * (K : ℝ)⌋) (fun _ => ⌊b * (K : ℝ) ^ 2⌋)
    (fun i => ⌊(a + 2 * b - (w + (i : ℝ) * d)) * (K : ℝ)⌋) (fun _ => ⌊b * (K : ℝ) ^ 2⌋)
  refine hmain.trans ?_
  have hterm : ∀ i ∈ range N,
      nearBudget K s D e l 1 (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 a b t
          (w + ((i : ℝ) + 1 / 2) * d) (w + (i : ℝ) * d) (w + ((i : ℝ) + 1) * d) (d / 2) R
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * d)) * (K : ℝ)⌋
          ⌊b * (K : ℝ) ^ 2⌋ ⌊(a + 2 * b - (w + (i : ℝ) * d)) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤
        ((s + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t|) * d ^ 2 + η / (2 * N) := by
    intro i hi
    rw [nearBudget_T_one]
    have hw : |(w + ((i : ℝ) + 1) * d) - (w + (i : ℝ) * d)| = d := by
      rw [show (w + ((i : ℝ) + 1) * d) - (w + (i : ℝ) * d) = d by ring, abs_of_nonneg hd0]
    rw [hw]
    have hzf := hfam i hi
    rw [← zfBound_eq_farBudget] at hzf
    have e1 : ((s + 1 : ℕ) : ℝ) * R ^ l * (2 * (2 * Real.pi * |t| * (d / 2))) * d =
        ((s + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t|) * d ^ 2 := by ring
    rw [e1]
    linarith
  calc ∑ i ∈ range N, nearBudget K s D e l 1 (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 a b t
          (w + ((i : ℝ) + 1 / 2) * d) (w + (i : ℝ) * d) (w + ((i : ℝ) + 1) * d) (d / 2) R
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * d)) * (K : ℝ)⌋
          ⌊b * (K : ℝ) ^ 2⌋ ⌊(a + 2 * b - (w + (i : ℝ) * d)) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
      ≤ ∑ _i ∈ range N, (((s + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t|) * d ^ 2 +
          η / (2 * N)) := Finset.sum_le_sum hterm
    _ = N * (((s + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t|) * d ^ 2) + η / 2 := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_add]
        congr 1
        field_simp
    _ ≤ η := by
        have hTay : (N : ℝ) * (((s + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t|) * d ^ 2) =
            A / N := by
          rw [hA]
          have : (N : ℝ) * d ^ 2 = (z - w) ^ 2 / N := by
            rw [hd]; field_simp
          calc (N : ℝ) * (((s + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t|) * d ^ 2)
              = ((s + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t|) * ((N : ℝ) * d ^ 2) := by ring
            _ = _ := by rw [this]; ring
        have hAN : A / N ≤ η / 2 := by
          rw [div_le_iff₀ hNpos]
          rw [div_le_iff₀ hη] at hN2
          linarith
        linarith

end ThreeTen
end DirichletDivisor
