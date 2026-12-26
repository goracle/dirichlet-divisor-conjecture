module

public import DirichletDivisor.FrequencyLocalized.CubicParamExplicit
public import DirichletDivisor.FrequencyLocalized.CubicParamChoice
public import DirichletDivisor.FrequencyLocalized.CubicLemma53Cost

@[expose] public section

set_option linter.style.whitespace false

/-!
# WP4: explicit near partition (no `s ≤ l` restriction)

`near_partition_accuracy` hides `N, K, D, e` behind existentials.  Here `N` is the explicit
`⌈π|t|(z-w)⌉ + ⌈2A/η⌉ + 1` and `(K, D, e)` are any triple satisfying `ExplicitParams`
(`far_budget_explicit`) on every piece, so the Phase 1 endpoint table cost is `N` pieces of
`zfEval` at `(K, D, e)` with explicit sizes.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem near_partition_pieces (s l : ℕ) (hs1 : 1 ≤ s) (a b t w z R : ℝ) (hwz : w ≤ z)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (η : ℝ) (hη : 0 < η) (m K D e : ℕ)
    (hm : (((s : ℝ) - 1) / ((s : ℝ) + 1)) ^ m ≤ 1 / 2) (hsK : s ≤ K) (hKpos : 0 < K)
    (N : ℕ) (hNge : ⌈Real.pi * |t| * (z - w)⌉₊ +
      ⌈2 * (((s + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t|) * (z - w) ^ 2) / η⌉₊ + 1 ≤ N)
    (hP : ∀ i ∈ range N, ∀ j ∈ range (l + 1),
      ExplicitParams s (l - j + 1) (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 (((-1 : ℝ)) : ℂ)
        ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
        ((η / (2 * N)) / (1 + farWeightSum l (w + (i : ℝ) * ((z - w) / N))
          (w + ((i : ℝ) + 1) * ((z - w) / N)))) K D e m) :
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
  obtain ⟨hρ0, hρ1, hneg, -, -⟩ := neg_one_pole_data s hs1
  have hη2 : 0 < η / (2 * N) := by positivity
  have hfam : ∀ i ∈ range N, farBudget K s D e l (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 (a + 2 * b) b (-1)
      (w + (i : ℝ) * d) (w + ((i : ℝ) + 1) * d) ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
      ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * d)) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
      ⌊(a + 2 * b - (w + (i : ℝ) * d)) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤ η / (2 * N) := by
    intro i hi
    have hc0 : 0 ≤ farWeightSum l (w + (i : ℝ) * d) (w + ((i : ℝ) + 1) * d) :=
      Finset.sum_nonneg fun j _ => by positivity
    exact far_budget_explicit s l _ 1 hρ0 hρ1 m hm zero_le_one (a + 2 * b) b (-1) _ _
      ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) (by exact_mod_cast hneg) (η / (2 * N)) hη2 K D e (hP i hi)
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

namespace DirichletDivisor
namespace ThreeTen

theorem tailTarget_mono (s r : ℕ) (W : ℝ) (hW0 : 0 ≤ W) {η η' : ℝ} (hη : 0 < η) (h : η ≤ η') :
    tailTarget s r W η ≤ tailTarget s r W η' := by
  unfold tailTarget
  apply min_le_min le_rfl
  have hp : 0 < 3 * (1 + (s : ℝ) * (r : ℝ) * (W + 1) ^ (r - 1)) := by positivity
  exact div_le_div_of_nonneg_right h hp.le

/-- `ExplicitParams` is monotone in the target: parameters good for `η` are good for any `η' ≥ η`. -/
theorem ExplicitParams.mono {s r : ℕ} {ρ W : ℝ} {τ k₀ : ℂ} {η η' : ℝ} {K D e m : ℕ}
    (hρ : ρ < 1) (hW0 : 0 ≤ W) (hτ : τ ≠ k₀) (hη : 0 < η) (h : η ≤ η')
    (hP : ExplicitParams s r ρ W τ k₀ η K D e m) : ExplicitParams s r ρ W τ k₀ η' K D e m := by
  obtain ⟨h1, h2, h3⟩ := hP
  have hn : 0 < ‖τ - k₀‖ := norm_pos_iff.2 (sub_ne_zero.2 hτ)
  have h1ρ : 0 < 1 - ρ := by linarith
  have ht := tailTarget_pos s r W η hW0 hη
  have ht' := tailTarget_mono s r W hW0 hη h
  refine ⟨?_, ?_, ?_⟩
  · refine le_trans (Nat.mul_le_mul_left _ (Nat.clog_mono_right 2 (Nat.ceil_mono ?_))) h1
    apply one_div_le_one_div_of_le (by positivity)
    gcongr
  · refine le_trans (Nat.succ_le_succ (Nat.ceil_mono ?_)) h2
    exact div_le_div_of_nonneg_left (by unfold roundConst; positivity) hη h
  · refine le_trans (Nat.clog_mono_right 2 (Nat.ceil_mono ?_)) h3
    exact div_le_div_of_nonneg_left (by unfold polePolyL1; positivity) hη h

/-- **Uniform explicit near partition**: one worst-case weight `c0 ≥ farWeightSum` on all pieces
(e.g. `Σ_i ‖farCoeff l i‖ 2R^i` when `|w|,|z| ≤ R`) and one `(K, D, e)` at target
`η/(2N(1+c0))`. -/
theorem near_partition_pieces_uniform (s l : ℕ) (hs1 : 1 ≤ s) (a b t w z R : ℝ) (hwz : w ≤ z)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (η : ℝ) (hη : 0 < η) (m K D e : ℕ)
    (hm : (((s : ℝ) - 1) / ((s : ℝ) + 1)) ^ m ≤ 1 / 2) (hsK : s ≤ K) (hKpos : 0 < K)
    (N : ℕ) (hNge : ⌈Real.pi * |t| * (z - w)⌉₊ +
      ⌈2 * (((s + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t|) * (z - w) ^ 2) / η⌉₊ + 1 ≤ N)
    (c0 : ℝ)
    (hc : ∀ i ∈ range N, farWeightSum l (w + (i : ℝ) * ((z - w) / N))
          (w + ((i : ℝ) + 1) * ((z - w) / N)) ≤ c0)
    (hP : ∀ j ∈ range (l + 1),
      ExplicitParams s (l - j + 1) (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 (((-1 : ℝ)) : ℂ)
        ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) ((η / (2 * N)) / (1 + c0)) K D e m) :
      ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        ∑ i ∈ range N, nearEval K s D e l 1 a b t (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
          (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N))
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
          ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
          ⌊(a + 2 * b - (w + (i : ℝ) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖ ≤ η := by
  obtain ⟨hρ0, hρ1, hneg, -, -⟩ := neg_one_pole_data s hs1
  have hN : 0 < N := by omega
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  refine near_partition_pieces s l hs1 a b t w z R hwz hR η hη m K D e hm hsK hKpos N hNge ?_
  intro i hi j hj
  have hc0 : 0 ≤ farWeightSum l (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N)) :=
    Finset.sum_nonneg fun j _ => by positivity
  have hcc := hc i hi
  have hpos : 0 < (η / (2 * N)) / (1 + c0) := by
    have : 0 ≤ c0 := hc0.trans hcc
    positivity
  refine ExplicitParams.mono hρ1 zero_le_one (by exact_mod_cast hneg) hpos ?_ (hP j hj)
  apply div_le_div_of_nonneg_left (by positivity) (by positivity)
  linarith

/-- **The explicit parameters exist, with explicit formulas** (sums over the pole orders). -/
theorem explicitParams_exists (s l : ℕ) (ρ W : ℝ) (τ k₀ : ℂ) (η : ℝ) (m : ℕ) :
    ∃ K D e : ℕ, s ≤ K ∧ 0 < K ∧
      K = s + 1 + ∑ j ∈ range (l + 1), (⌈3 * roundConst s (l - j + 1) W / η⌉₊ + 1) ∧
      D = ∑ j ∈ range (l + 1),
        m * Nat.clog 2 ⌈1 / (tailTarget s (l - j + 1) W η * (1 - ρ) * ‖τ - k₀‖)⌉₊ ∧
      e = ∑ j ∈ range (l + 1), Nat.clog 2 ⌈3 * polePolyL1 K D (l - j + 1) τ k₀ / η⌉₊ ∧
      ∀ j ∈ range (l + 1), ExplicitParams s (l - j + 1) ρ W τ k₀ η K D e m := by
  set K : ℕ := s + 1 + ∑ j ∈ range (l + 1), (⌈3 * roundConst s (l - j + 1) W / η⌉₊ + 1) with hK
  set D : ℕ := ∑ j ∈ range (l + 1),
    m * Nat.clog 2 ⌈1 / (tailTarget s (l - j + 1) W η * (1 - ρ) * ‖τ - k₀‖)⌉₊ with hD
  set e : ℕ := ∑ j ∈ range (l + 1),
    Nat.clog 2 ⌈3 * polePolyL1 K D (l - j + 1) τ k₀ / η⌉₊ with he
  refine ⟨K, D, e, by omega, by omega, rfl, rfl, rfl, fun j hj => ⟨?_, ?_, ?_⟩⟩
  · exact Finset.single_le_sum (f := fun j => m * Nat.clog 2
      ⌈1 / (tailTarget s (l - j + 1) W η * (1 - ρ) * ‖τ - k₀‖)⌉₊) (fun _ _ => Nat.zero_le _) hj
  · have := Finset.single_le_sum (f := fun j => ⌈3 * roundConst s (l - j + 1) W / η⌉₊ + 1)
      (fun _ _ => Nat.zero_le _) hj
    omega
  · exact Finset.single_le_sum (f := fun j => Nat.clog 2
      ⌈3 * polePolyL1 K D (l - j + 1) τ k₀ / η⌉₊) (fun _ _ => Nat.zero_le _) hj

/-- Explicit halving time: `m = s + 1` works for the pole ratio `ρ = (s-1)/(s+1)`. -/
theorem pole_ratio_halving (s : ℕ) (hs1 : 1 ≤ s) :
    (((s : ℝ) - 1) / ((s : ℝ) + 1)) ^ (s + 1) ≤ 1 / 2 := by
  have hs : (1 : ℝ) ≤ s := by exact_mod_cast hs1
  have hpos : (0 : ℝ) < (s : ℝ) + 1 := by linarith
  have h0 : 0 ≤ ((s : ℝ) - 1) / ((s : ℝ) + 1) := div_nonneg (by linarith) hpos.le
  have h1 : ((s : ℝ) - 1) / ((s : ℝ) + 1) ≤ Real.exp (-(2 / ((s : ℝ) + 1))) := by
    have : ((s : ℝ) - 1) / ((s : ℝ) + 1) = 1 - 2 / ((s : ℝ) + 1) := by field_simp; ring
    rw [this]
    have := Real.add_one_le_exp (-(2 / ((s : ℝ) + 1)))
    linarith
  calc (((s : ℝ) - 1) / ((s : ℝ) + 1)) ^ (s + 1)
      ≤ (Real.exp (-(2 / ((s : ℝ) + 1)))) ^ (s + 1) := pow_le_pow_left₀ h0 h1 _
    _ = Real.exp (-2) := by
        rw [← Real.exp_nat_mul]
        congr 1
        push_cast
        field_simp
    _ ≤ 1 / 2 := by
        rw [Real.exp_neg, inv_le_comm₀ (Real.exp_pos 2) (by norm_num)]
        have := Real.add_one_le_exp (2 : ℝ)
        have h2 : Real.exp 2 = Real.exp 1 * Real.exp 1 := by rw [← Real.exp_add]; norm_num
        have := Real.exp_one_gt_d9
        nlinarith

/-- The pole distance is `(s+1)/2`, so `(1-ρ)·‖τ-k₀‖ = 1` and the truncation order is
`m · clog₂ ⌈1/δ⌉`. -/
theorem pole_gap_one (s : ℕ) (hs1 : 1 ≤ s) :
    (1 - ((s : ℝ) - 1) / ((s : ℝ) + 1)) *
      ‖(((-1 : ℝ)) : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖ = 1 := by
  have hs : (1 : ℝ) ≤ s := by exact_mod_cast hs1
  have h : ‖(((-1 : ℝ)) : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖ = ((s : ℝ) + 1) / 2 := by
    rw [← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs,
      show (-1 : ℝ) - ((s : ℝ) - 1) / 2 = -(((s : ℝ) + 1) / 2) by ring, abs_neg,
      abs_of_pos (by linarith)]
  rw [h]
  field_simp
  ring

/-- **Lemma 5.3, near regime, with every parameter explicit** (for `1 ≤ s`, any `l`):
`N` pieces, and a triple `(K, D, e)` given by `explicitParams_exists` at target
`η/(2N(1+c0))`, `c0 = Σ_i ‖farCoeff l i‖ · 2R^i`. -/
theorem lemma53_near_explicit (s l : ℕ) (hs1 : 1 ≤ s) (a b t w z R : ℝ) (hwz : w ≤ z)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (η : ℝ) (hη : 0 < η) :
    ∃ N K D e : ℕ,
      e = ∑ j ∈ range (l + 1), Nat.clog 2
        ⌈3 * polePolyL1 K D (l - j + 1) (((-1 : ℝ)) : ℂ) ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) /
          ((η / (2 * N)) / (1 + ∑ i ∈ range (l + 1), ‖farCoeff l i‖ * (2 * R ^ i)))⌉₊ ∧
      K = s + 1 + ∑ j ∈ range (l + 1),
        (⌈3 * roundConst s (l - j + 1) 1 / ((η / (2 * N)) / (1 + ∑ i ∈ range (l + 1), ‖farCoeff l i‖ * (2 * R ^ i)))⌉₊ + 1) ∧
      D = ∑ j ∈ range (l + 1), (s + 1) * Nat.clog 2 ⌈1 / (tailTarget s (l - j + 1) 1
        ((η / (2 * N)) / (1 + ∑ i ∈ range (l + 1), ‖farCoeff l i‖ * (2 * R ^ i))))⌉₊ ∧ N = ⌈Real.pi * |t| * (z - w)⌉₊ +
      ⌈2 * (((s + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t|) * (z - w) ^ 2) / η⌉₊ + 1 ∧
      0 < K ∧ s ≤ K ∧
      ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        ∑ i ∈ range N, nearEval K s D e l 1 a b t (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
          (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N))
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
          ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
          ⌊(a + 2 * b - (w + (i : ℝ) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖ ≤ η := by
  obtain ⟨hρ0, hρ1, hneg, -, -⟩ := neg_one_pole_data s hs1
  have hm := pole_ratio_halving s hs1
  set N : ℕ := ⌈Real.pi * |t| * (z - w)⌉₊ +
      ⌈2 * (((s + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t|) * (z - w) ^ 2) / η⌉₊ + 1 with hN
  have hNpos : (0 : ℝ) < N := by rw [hN]; positivity
  set c0 : ℝ := ∑ i ∈ range (l + 1), ‖farCoeff l i‖ * (2 * R ^ i) with hc0
  have hR0 : 0 ≤ R := (abs_nonneg w).trans (hR w ⟨le_rfl, hwz⟩)
  have hc0nn : 0 ≤ c0 := Finset.sum_nonneg fun i _ => by positivity
  obtain ⟨K, D, e, hsK, hKpos, hKf, hDf, hef, hP⟩ := explicitParams_exists s l (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1
    (((-1 : ℝ)) : ℂ) ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) ((η / (2 * N)) / (1 + c0)) (s + 1)
  refine ⟨N, K, D, e, hef, hKf, ?_, rfl, hKpos, hsK, ?_⟩
  · rw [hDf]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [mul_assoc (tailTarget _ _ _ _), pole_gap_one s hs1, mul_one]
  refine near_partition_pieces_uniform s l hs1 a b t w z R hwz hR η hη (s + 1) K D e hm hsK hKpos N
    le_rfl c0 ?_ hP
  intro i hi
  have hi' := mem_range.mp hi
  have hd : 0 ≤ (z - w) / N := div_nonneg (sub_nonneg.2 hwz) hNpos.le
  have hNd : (N : ℝ) * ((z - w) / N) = z - w := by field_simp
  have h1 : w + (i : ℝ) * ((z - w) / N) ∈ Set.Icc w z := by
    refine ⟨by nlinarith [Nat.cast_nonneg (α := ℝ) i], ?_⟩
    have : (i : ℝ) ≤ N := by exact_mod_cast hi'.le
    nlinarith
  have h2 : w + ((i : ℝ) + 1) * ((z - w) / N) ∈ Set.Icc w z := by
    refine ⟨by nlinarith [Nat.cast_nonneg (α := ℝ) i], ?_⟩
    have : (i : ℝ) + 1 ≤ N := by exact_mod_cast hi'
    nlinarith
  unfold farWeightSum
  refine Finset.sum_le_sum fun j _ => ?_
  have a1 := hR _ h1
  have a2 := hR _ h2
  have p1 : |w + (i : ℝ) * ((z - w) / N)| ^ j ≤ R ^ j := pow_le_pow_left₀ (abs_nonneg _) a1 j
  have p2 : |w + ((i : ℝ) + 1) * ((z - w) / N)| ^ j ≤ R ^ j := pow_le_pow_left₀ (abs_nonneg _) a2 j
  rw [mul_comm (2 : ℝ)]
  nlinarith [norm_nonneg (farCoeff l j)]

/-- `K = O((l+1) s³ / η')`: with `W = 1` the rounding constant does not depend on the pole order. -/
theorem explicit_K_le (s l : ℕ) (η : ℝ) (hη : 0 < η) :
    s + 1 + ∑ j ∈ range (l + 1), (⌈3 * roundConst s (l - j + 1) 1 / η⌉₊ + 1) ≤
      s + 1 + (l + 1) * (⌈3 * (s * (4 * Real.pi) * ((s : ℝ) + (s : ℝ) ^ 2)) / η⌉₊ + 1) := by
  have : ∀ j ∈ range (l + 1), ⌈3 * roundConst s (l - j + 1) 1 / η⌉₊ + 1 =
      ⌈3 * (s * (4 * Real.pi) * ((s : ℝ) + (s : ℝ) ^ 2)) / η⌉₊ + 1 := by
    intro j _
    unfold roundConst
    rw [one_pow, mul_one]
  rw [Finset.sum_congr rfl this]
  simp

/-- Size of the pole polynomial: `L ≤ ((D+1)(K+s)^D)^r` once `‖τ-k₀‖ ≥ 1`, `‖k₀‖ ≤ s`.
So `e = O(r (D log (K+s) + log D) + log(1/η))`. -/
theorem polePolyL1_le (K D r s : ℕ) (τ k₀ : ℂ) (hg : 1 ≤ ‖τ - k₀‖) (hk : ‖k₀‖ ≤ s) (hK1 : 1 ≤ K) :
    polePolyL1 K D r τ k₀ ≤ (((D : ℝ) + 1) * ((K : ℝ) + s) ^ D) ^ r := by
  unfold polePolyL1
  apply pow_le_pow_left₀ (Finset.sum_nonneg fun j _ => by positivity)
  have : ∀ j ∈ range (D + 1), ((K : ℝ) + ‖k₀‖) ^ j / ‖τ - k₀‖ ^ (j + 1) ≤ ((K : ℝ) + s) ^ D := by
    intro j hj
    have hj' := mem_range.mp hj
    have h1 : ((K : ℝ) + ‖k₀‖) ^ j ≤ ((K : ℝ) + s) ^ j := by
      apply pow_le_pow_left₀ (by positivity); linarith
    have h2 : ((K : ℝ) + s) ^ j ≤ ((K : ℝ) + s) ^ D :=
      pow_le_pow_right₀ (by have : (1 : ℝ) ≤ K := by exact_mod_cast hK1
                            linarith [(Nat.cast_nonneg s : (0 : ℝ) ≤ s)]) (by omega)
    have h3 : (1 : ℝ) ≤ ‖τ - k₀‖ ^ (j + 1) := one_le_pow₀ hg
    calc _ ≤ ((K : ℝ) + ‖k₀‖) ^ j := div_le_self (by positivity) h3
      _ ≤ _ := h1.trans h2
  calc _ ≤ ∑ j ∈ range (D + 1), ((K : ℝ) + s) ^ D := Finset.sum_le_sum this
    _ = _ := by simp [mul_comm]

/-- **Operation count of the explicit near evaluation** (Taylor degree `T = 1`): `N` pieces, far
evaluations of order `l + 1` with truncation `D`, `c` the cost of one moment call. -/
theorem lemma53_near_explicit_ops (s l c N D : ℕ) :
    nearPartitionTOps N 1 (l + 1) D c ≤ nearCostEnvelope (N + 1 + (l + 1) + D + c) :=
  nearPartitionTOps_le_envelope _ _ _ _ _ _ (by omega) (by omega) (by omega) (by omega) (by omega)

theorem tailTarget_inv_le (s r : ℕ) (η : ℝ) (hη : 0 < η) (hr : 1 ≤ r) :
    1 / tailTarget s r 1 η ≤ 1 + 3 * (1 + (s : ℝ) * r * 2 ^ (r - 1)) / η := by
  have hpos := tailTarget_pos s r 1 η zero_le_one hη
  unfold tailTarget at *
  have hc : 0 < 1 + (s : ℝ) * r * (1 + 1) ^ (r - 1) := by positivity
  rw [one_div, ← one_div]
  rcases le_total 1 (η / (3 * (1 + (s : ℝ) * (r : ℝ) * (1 + 1) ^ (r - 1)))) with h | h
  · rw [min_eq_left h]; norm_num
    have : 0 ≤ 3 * (1 + (s : ℝ) * r * 2 ^ (r - 1)) / η := by positivity
    linarith
  · rw [min_eq_right h, one_div_div]
    norm_num
    try linarith

/-- **`D = O(l s log(l s 2^l / η'))`**: each pole order contributes `(s+1) clog₂ ⌈1/δ⌉`. -/
theorem explicit_D_le (s l : ℕ) (η : ℝ) (hη : 0 < η) :
    ∑ j ∈ range (l + 1), (s + 1) * Nat.clog 2 ⌈1 / (tailTarget s (l - j + 1) 1 η)⌉₊ ≤
      (l + 1) * ((s + 1) * Nat.clog 2 ⌈1 + 3 * (1 + (s : ℝ) * (l + 1) * 2 ^ l) / η⌉₊) := by
  have : ∀ j ∈ range (l + 1), (s + 1) * Nat.clog 2 ⌈1 / (tailTarget s (l - j + 1) 1 η)⌉₊ ≤
      (s + 1) * Nat.clog 2 ⌈1 + 3 * (1 + (s : ℝ) * (l + 1) * 2 ^ l) / η⌉₊ := by
    intro j hj
    have hj' := mem_range.mp hj
    refine Nat.mul_le_mul_left _ (Nat.clog_mono_right 2 (Nat.ceil_mono ?_))
    refine (tailTarget_inv_le s (l - j + 1) η hη (by omega)).trans ?_
    have h1 : ((l - j + 1 : ℕ) : ℝ) ≤ (l : ℝ) + 1 := by
      have : l - j + 1 ≤ l + 1 := by omega
      exact_mod_cast this
    have h2 : (2 : ℝ) ^ (l - j + 1 - 1) ≤ 2 ^ l :=
      pow_le_pow_right₀ (by norm_num) (by omega)
    have : (s : ℝ) * ((l - j + 1 : ℕ) : ℝ) * 2 ^ (l - j + 1 - 1) ≤ (s : ℝ) * (l + 1) * 2 ^ l := by
      gcongr
    have h3 : 3 * (1 + (s : ℝ) * ((l - j + 1 : ℕ) : ℝ) * 2 ^ (l - j + 1 - 1)) / η ≤
        3 * (1 + (s : ℝ) * (l + 1) * 2 ^ l) / η := by
      gcongr
    linarith
  calc _ ≤ ∑ j ∈ range (l + 1), (s + 1) * Nat.clog 2 ⌈1 + 3 * (1 + (s : ℝ) * (l + 1) * 2 ^ l) / η⌉₊ :=
        Finset.sum_le_sum this
    _ = _ := by simp

theorem clog_ceil_mul_pow_le (B A : ℝ) (r : ℕ) (hB : 0 ≤ B) (hA : 0 ≤ A) :
    Nat.clog 2 ⌈B * A ^ r⌉₊ ≤ r * Nat.clog 2 ⌈A⌉₊ + Nat.clog 2 ⌈B⌉₊ := by
  apply Nat.clog_le_of_le_pow
  have hA' : A ≤ (2 : ℝ) ^ Nat.clog 2 ⌈A⌉₊ := by
    have := Nat.le_pow_clog (b := 2) (by norm_num) ⌈A⌉₊
    have h2 : ((⌈A⌉₊ : ℕ) : ℝ) ≤ (2 : ℝ) ^ Nat.clog 2 ⌈A⌉₊ := by exact_mod_cast this
    exact (Nat.le_ceil A).trans h2
  have hB' : B ≤ (2 : ℝ) ^ Nat.clog 2 ⌈B⌉₊ := by
    have := Nat.le_pow_clog (b := 2) (by norm_num) ⌈B⌉₊
    have h2 : ((⌈B⌉₊ : ℕ) : ℝ) ≤ (2 : ℝ) ^ Nat.clog 2 ⌈B⌉₊ := by exact_mod_cast this
    exact (Nat.le_ceil B).trans h2
  have : B * A ^ r ≤ ((2 ^ (r * Nat.clog 2 ⌈A⌉₊ + Nat.clog 2 ⌈B⌉₊) : ℕ) : ℝ) := by
    push_cast
    have h1 := pow_le_pow_left₀ hA hA' r
    calc B * A ^ r ≤ (2 : ℝ) ^ Nat.clog 2 ⌈B⌉₊ * ((2 : ℝ) ^ Nat.clog 2 ⌈A⌉₊) ^ r :=
          mul_le_mul hB' h1 (by positivity) (by positivity)
      _ = _ := by rw [pow_add, pow_mul', mul_comm]
  exact Nat.ceil_le.mpr this

/-- **`e = O(l² D log(K+s) + l log(1/η'))`** for the near-evaluation precision. -/
theorem explicit_e_le (s l K D : ℕ) (hs1 : 1 ≤ s) (hK1 : 1 ≤ K) (η : ℝ) (hη : 0 < η) :
    ∑ j ∈ range (l + 1), Nat.clog 2
        ⌈3 * polePolyL1 K D (l - j + 1) (((-1 : ℝ)) : ℂ) ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) / η⌉₊ ≤
      (l + 1) * ((l + 1) * Nat.clog 2 ⌈((D : ℝ) + 1) * ((K : ℝ) + s) ^ D⌉₊ +
        Nat.clog 2 ⌈3 / η⌉₊) := by
  have hs : (1 : ℝ) ≤ s := by exact_mod_cast hs1
  have hgap : 1 ≤ ‖(((-1 : ℝ)) : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖ := by
    have := pole_gap_one s hs1
    have hρ : 1 - ((s : ℝ) - 1) / ((s : ℝ) + 1) ≤ 1 := by
      have : 0 ≤ ((s : ℝ) - 1) / ((s : ℝ) + 1) := div_nonneg (by linarith) (by linarith)
      linarith
    have hn : 0 ≤ ‖(((-1 : ℝ)) : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖ := norm_nonneg _
    nlinarith
  have hk0 : ‖((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖ ≤ s := by
    rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (by linarith)]
    linarith
  have : ∀ j ∈ range (l + 1), Nat.clog 2
        ⌈3 * polePolyL1 K D (l - j + 1) (((-1 : ℝ)) : ℂ) ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) / η⌉₊ ≤
      (l + 1) * Nat.clog 2 ⌈((D : ℝ) + 1) * ((K : ℝ) + s) ^ D⌉₊ + Nat.clog 2 ⌈3 / η⌉₊ := by
    intro j hj
    have hj' := mem_range.mp hj
    have hL := polePolyL1_le K D (l - j + 1) s _ _ hgap hk0 hK1
    have hA : 0 ≤ ((D : ℝ) + 1) * ((K : ℝ) + s) ^ D := by positivity
    refine (Nat.clog_mono_right 2 (Nat.ceil_mono ?_)).trans
      ((clog_ceil_mul_pow_le (3 / η) _ (l - j + 1) (by positivity) hA).trans ?_)
    · rw [mul_div_right_comm]
      gcongr
    · have : (l - j + 1) ≤ l + 1 := by omega
      exact add_le_add (Nat.mul_le_mul_right _ this) le_rfl
  calc _ ≤ ∑ j ∈ range (l + 1), ((l + 1) * Nat.clog 2 ⌈((D : ℝ) + 1) * ((K : ℝ) + s) ^ D⌉₊ +
        Nat.clog 2 ⌈3 / η⌉₊) := Finset.sum_le_sum this
    _ = _ := by simp

/-- **Lemma 5.3 near evaluation: accuracy `η` with every size and the operation count explicit.**
With `η' = η/(2N(1+c0))`: `K, D, e` obey the polylog bounds of `explicit_K_le`, `explicit_D_le`,
`explicit_e_le`, and the `T = 1` operation ledger is at most `nearCostEnvelope` of their sum
(`c` is the cost of one moment call). -/
theorem lemma53_near_explicit_cost (s l : ℕ) (hs1 : 1 ≤ s) (a b t w z R : ℝ) (hwz : w ≤ z)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (η : ℝ) (hη : 0 < η) (c : ℕ) :
    ∃ N K D e : ℕ, N = ⌈Real.pi * |t| * (z - w)⌉₊ +
      ⌈2 * (((s + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t|) * (z - w) ^ 2) / η⌉₊ + 1 ∧
      0 < K ∧ s ≤ K ∧
      (∀ η' : ℝ, η' = (η / (2 * N)) / (1 + ∑ i ∈ range (l + 1), ‖farCoeff l i‖ * (2 * R ^ i)) →
        K ≤ s + 1 + (l + 1) * (⌈3 * (s * (4 * Real.pi) * ((s : ℝ) + (s : ℝ) ^ 2)) / η'⌉₊ + 1) ∧
        D ≤ (l + 1) * ((s + 1) * Nat.clog 2 ⌈1 + 3 * (1 + (s : ℝ) * (l + 1) * 2 ^ l) / η'⌉₊) ∧
        e ≤ (l + 1) * ((l + 1) * Nat.clog 2 ⌈((D : ℝ) + 1) * ((K : ℝ) + s) ^ D⌉₊ +
          Nat.clog 2 ⌈3 / η'⌉₊) ∧
        nearPartitionTOps N 1 (l + 1) D c ≤ nearCostEnvelope (N + 1 + (l + 1) +
          (l + 1) * ((s + 1) * Nat.clog 2 ⌈1 + 3 * (1 + (s : ℝ) * (l + 1) * 2 ^ l) / η'⌉₊) + c)) ∧
      ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        ∑ i ∈ range N, nearEval K s D e l 1 a b t (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
          (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N))
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
          ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
          ⌊(a + 2 * b - (w + (i : ℝ) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖ ≤ η := by
  obtain ⟨N, K, D, e, hef, hKf, hDf, hN, hKpos, hsK, hacc⟩ :=
    lemma53_near_explicit s l hs1 a b t w z R hwz hR η hη
  refine ⟨N, K, D, e, hN, hKpos, hsK, ?_, hacc⟩
  intro η' hη'
  subst hη'
  have hNpos : (0 : ℝ) < N := by rw [hN]; positivity
  have hR0 : 0 ≤ R := (abs_nonneg w).trans (hR w ⟨le_rfl, hwz⟩)
  have hc0 : 0 ≤ ∑ i ∈ range (l + 1), ‖farCoeff l i‖ * (2 * R ^ i) :=
    Finset.sum_nonneg fun i _ => by positivity
  have hpos : 0 < (η / (2 * N)) / (1 + ∑ i ∈ range (l + 1), ‖farCoeff l i‖ * (2 * R ^ i)) := by
    positivity
  have hD : D ≤ (l + 1) * ((s + 1) * Nat.clog 2 ⌈1 + 3 * (1 + (s : ℝ) * (l + 1) * 2 ^ l) /
      ((η / (2 * N)) / (1 + ∑ i ∈ range (l + 1), ‖farCoeff l i‖ * (2 * R ^ i)))⌉₊) :=
    hDf.le.trans (explicit_D_le s l _ hpos)
  refine ⟨hKf.le.trans (explicit_K_le s l _ hpos), hD, ?_, ?_⟩
  · rw [hef]
    exact explicit_e_le s l K D hs1 hKpos _ hpos
  · exact (lemma53_near_explicit_ops s l c N D).trans
      (nearCostEnvelope_mono (by omega))

end ThreeTen
end DirichletDivisor
