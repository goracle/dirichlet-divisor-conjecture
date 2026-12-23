module

public import DirichletDivisor.FrequencyLocalized.CubicParamChoice
public import DirichletDivisor.FrequencyLocalized.CubicPolyPowCoeff

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit parameters for the far evaluator (Hiary Lemma 5.3, WP C7)

`CubicParamChoice` proves `∀ η > 0, ∃ K D e, farBudget ≤ η` through nested `eventually`
statements, which hides how large `K`, `D`, `e` must be.  Here the three sufficient conditions are
explicit.  The ratio `ρ < 1` enters through a *halving time* `m` with `ρ^m ≤ 1/2`:

* truncation order  `m · clog₂ ⌈1/(δ (1-ρ) ‖τ-k₀‖)⌉ ≤ D`, `δ = min 1 (η/(3(1+M)))`
  (`D = O(m log 1/η)` for fixed other data);
* scale  `⌈3C/η⌉ + 1 ≤ K`, `C = s W^r 4π (s+s²)` (`K = O(1/η)`);
* precision  `clog₂ ⌈3 L/η⌉ ≤ e`, `L = (∑_{j≤D} (K+‖k₀‖)^j/‖τ-k₀‖^{j+1})^r`
  (`e = O(r D log K + log 1/η)`).

`poleBound_explicit` is the single pole sum; `far_budget_explicit` the full far budget, with the
condition imposed for every `r = l-i+1`, `i ≤ l`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- The tail target `δ`. -/
noncomputable def tailTarget (s r : ℕ) (W η : ℝ) : ℝ :=
  min 1 (η / (3 * (1 + (s : ℝ) * (r : ℝ) * (W + 1) ^ (r - 1))))

/-- The rounding constant `C`. -/
noncomputable def roundConst (s r : ℕ) (W : ℝ) : ℝ :=
  (s : ℝ) * W ^ r * (4 * Real.pi) * ((s : ℝ) + (s : ℝ) ^ 2)

/-- The `ℓ¹` size bound `L` of `polePoly^r`. -/
noncomputable def polePolyL1 (K D r : ℕ) (τ k₀ : ℂ) : ℝ :=
  (∑ j ∈ range (D + 1), ((K : ℝ) + ‖k₀‖) ^ j / ‖τ - k₀‖ ^ (j + 1)) ^ r

/-- The three explicit size conditions on `(K, D, e)`. -/
def ExplicitParams (s r : ℕ) (ρ W : ℝ) (τ k₀ : ℂ) (η : ℝ) (K D e m : ℕ) : Prop :=
  m * Nat.clog 2 ⌈1 / (tailTarget s r W η * (1 - ρ) * ‖τ - k₀‖)⌉₊ ≤ D ∧
  ⌈3 * roundConst s r W / η⌉₊ + 1 ≤ K ∧
  Nat.clog 2 ⌈3 * polePolyL1 K D r τ k₀ / η⌉₊ ≤ e

theorem tailTarget_pos (s r : ℕ) (W η : ℝ) (hW0 : 0 ≤ W) (hη : 0 < η) :
    0 < tailTarget s r W η := by
  unfold tailTarget
  exact lt_min one_pos (by positivity)

/-- Truncation: `D` large enough makes the pole tail at most `δ`. -/
theorem poleTail_le_of_clog (ρ δ : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (m : ℕ)
    (hm : ρ ^ m ≤ 1 / 2) (hδ : 0 < δ)
    (τ k₀ : ℂ) (hτ : τ ≠ k₀) (D : ℕ)
    (hD : m * Nat.clog 2 ⌈1 / (δ * (1 - ρ) * ‖τ - k₀‖)⌉₊ ≤ D) :
    poleTail ρ D τ k₀ ≤ δ := by
  have hn : 0 < ‖τ - k₀‖ := norm_pos_iff.2 (sub_ne_zero.2 hτ)
  have h1ρ : 0 < 1 - ρ := by linarith
  set c : ℝ := δ * (1 - ρ) * ‖τ - k₀‖ with hc
  have hcpos : 0 < c := by positivity
  set j : ℕ := Nat.clog 2 ⌈1 / c⌉₊ with hj
  have hceil : 1 / c ≤ ((⌈1 / c⌉₊ : ℕ) : ℝ) := Nat.le_ceil _
  have hpow : ⌈1 / c⌉₊ ≤ 2 ^ j := Nat.le_pow_clog (by norm_num) _
  have hpowR : ((⌈1 / c⌉₊ : ℕ) : ℝ) ≤ (2 : ℝ) ^ j := by exact_mod_cast hpow
  have h2D : 1 ≤ c * (2 : ℝ) ^ j := by
    have : 1 / c ≤ (2 : ℝ) ^ j := hceil.trans hpowR
    rw [div_le_iff₀ hcpos] at this
    linarith
  have hρD : ρ ^ (D + 1) ≤ (1 / 2 : ℝ) ^ j := by
    calc ρ ^ (D + 1) ≤ ρ ^ D := pow_le_pow_of_le_one hρ0 hρ1.le (Nat.le_succ D)
      _ ≤ ρ ^ (m * j) := pow_le_pow_of_le_one hρ0 hρ1.le hD
      _ = (ρ ^ m) ^ j := pow_mul ρ m j
      _ ≤ (1 / 2 : ℝ) ^ j := pow_le_pow_left₀ (pow_nonneg hρ0 _) hm j
  have hhalf : (1 / 2 : ℝ) ^ j ≤ c := by
    rw [one_div, inv_pow]
    have h2pos : (0 : ℝ) < 2 ^ j := by positivity
    rw [inv_le_comm₀ h2pos hcpos]
    rw [inv_eq_one_div, div_le_iff₀ hcpos]
    linarith
  unfold poleTail
  rw [div_le_iff₀ (by positivity)]
  calc ρ ^ (D + 1) ≤ c := hρD.trans hhalf
    _ = δ * ((1 - ρ) * ‖τ - k₀‖) := by rw [hc]; ring

/-- Rounding term: `K` large makes the frequency-rounding term at most `η/3`. -/
theorem rounding_term_le (s r : ℕ) (W : ℝ) (hW0 : 0 ≤ W) (a b η : ℝ) (hη : 0 < η) (K : ℕ)
    (hK : ⌈3 * roundConst s r W / η⌉₊ + 1 ≤ K) :
    (s : ℝ) * W ^ r * (4 * Real.pi * (|a - (⌊a * (K : ℝ)⌋ : ℝ) / K| * (s : ℝ) +
      |b - (⌊b * (K : ℝ) ^ 2⌋ : ℝ) / (K : ℝ) ^ 2| * (s : ℝ) ^ 2)) ≤ η / 3 := by
  set C : ℝ := roundConst s r W with hC
  have hC0 : 0 ≤ C := by rw [hC]; unfold roundConst; positivity
  have hK1 : (1 : ℝ) ≤ K := by
    have : (1 : ℕ) ≤ K := by omega
    exact_mod_cast this
  have hKpos : (0 : ℝ) < K := by linarith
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
    have h1 : (⌈3 * C / η⌉₊ : ℝ) + 1 ≤ K := by exact_mod_cast hK
    linarith [Nat.le_ceil (3 * C / η)]
  have hCK : C ≤ η / 3 * K := by
    rw [div_le_iff₀ hη] at hceil
    linarith
  calc (s : ℝ) * W ^ r * (4 * Real.pi * (|a - (⌊a * (K : ℝ)⌋ : ℝ) / K| * (s : ℝ) +
        |b - (⌊b * (K : ℝ) ^ 2⌋ : ℝ) / (K : ℝ) ^ 2| * (s : ℝ) ^ 2))
      ≤ (s : ℝ) * W ^ r * (4 * Real.pi * ((1 / K) * (s : ℝ) + (1 / K) * (s : ℝ) ^ 2)) := by
        gcongr
    _ = C / K := by rw [hC]; unfold roundConst; field_simp
    _ ≤ η / 3 := by rw [div_le_iff₀ hKpos]; exact hCK

/-- Tail term: a tail at most `tailTarget` makes the first-order term at most `η/3`. -/
theorem tail_term_le (s r : ℕ) (ρ W : ℝ) (hρ0 : 0 ≤ ρ) (hρ : ρ < 1) (hW0 : 0 ≤ W)
    (τ k₀ : ℂ) (D : ℕ) (η : ℝ) (hη : 0 < η)
    (htail : poleTail ρ D τ k₀ ≤ tailTarget s r W η) :
    (s : ℝ) * ((r : ℝ) * (W + poleTail ρ D τ k₀) ^ (r - 1) * poleTail ρ D τ k₀) ≤ η / 3 := by
  set M : ℝ := (s : ℝ) * (r : ℝ) * (W + 1) ^ (r - 1) with hM
  have hM0 : 0 ≤ M := by positivity
  have ht0 : 0 ≤ poleTail ρ D τ k₀ := by
    unfold poleTail
    have : 0 < 1 - ρ := by linarith
    positivity
  have ht1 : poleTail ρ D τ k₀ ≤ 1 := htail.trans (min_le_left _ _)
  have ht2 : poleTail ρ D τ k₀ ≤ η / (3 * (1 + M)) := htail.trans (min_le_right _ _)
  have hpow : (W + poleTail ρ D τ k₀) ^ (r - 1) ≤ (W + 1) ^ (r - 1) :=
    pow_le_pow_left₀ (by linarith) (by linarith) _
  calc (s : ℝ) * ((r : ℝ) * (W + poleTail ρ D τ k₀) ^ (r - 1) * poleTail ρ D τ k₀)
      ≤ (s : ℝ) * ((r : ℝ) * (W + 1) ^ (r - 1) * poleTail ρ D τ k₀) := by gcongr
    _ = M * poleTail ρ D τ k₀ := by rw [hM]; ring
    _ ≤ M * (η / (3 * (1 + M))) := by gcongr
    _ ≤ η / 3 := by
        rw [← mul_div_assoc, div_le_div_iff₀ (by positivity) (by positivity)]
        nlinarith [hη, hM0]

/-- Precision term: `e` large makes `L · 2^{-e} ≤ η/3`. -/
theorem precision_term_le (x η : ℝ) (hx : 0 ≤ x) (hη : 0 < η) (e : ℕ)
    (he : Nat.clog 2 ⌈3 * x / η⌉₊ ≤ e) : x * (1 / 2 : ℝ) ^ e ≤ η / 3 := by
  have hn : ⌈3 * x / η⌉₊ ≤ 2 ^ e :=
    (Nat.le_pow_clog (by norm_num) _).trans (Nat.pow_le_pow_right (by norm_num) he)
  have hnR : ((⌈3 * x / η⌉₊ : ℕ) : ℝ) ≤ (2 : ℝ) ^ e := by exact_mod_cast hn
  have h1 : 3 * x / η ≤ (2 : ℝ) ^ e := (Nat.le_ceil _).trans hnR
  rw [div_le_iff₀ hη] at h1
  have h2pos : (0 : ℝ) < 2 ^ e := by positivity
  rw [one_div, inv_pow, ← div_eq_mul_inv, div_le_iff₀ h2pos]
  linarith

/-- **Explicit single pole-sum budget.** -/
theorem poleBound_explicit (s r : ℕ) (ρ W : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (m : ℕ)
    (hm : ρ ^ m ≤ 1 / 2) (hW0 : 0 ≤ W)
    (τ k₀ : ℂ) (hτ : τ ≠ k₀) (a b η : ℝ) (hη : 0 < η) (K D e : ℕ)
    (hP : ExplicitParams s r ρ W τ k₀ η K D e m) :
    poleBound K s D e r ρ W τ k₀ a b ⌊a * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤ η := by
  obtain ⟨hD, hK, he⟩ := hP
  have htail := poleTail_le_of_clog ρ _ hρ0 hρ1 m hm (tailTarget_pos s r W η hW0 hη) τ k₀ hτ D hD
  have h1 := rounding_term_le s r W hW0 a b η hη K hK
  have h2 := tail_term_le s r ρ W hρ0 hρ1 hW0 τ k₀ D η hη htail
  have hL0 : 0 ≤ polePolyL1 K D r τ k₀ := by
    unfold polePolyL1
    exact pow_nonneg (Finset.sum_nonneg fun _ _ => by positivity) _
  have h3' := precision_term_le _ η hL0 hη e he
  have h3 : (∑ m ∈ range (r * D + 1), ‖((polePoly K D τ k₀) ^ r).coeff m‖) * (1 / 2 : ℝ) ^ e ≤
      η / 3 :=
    (mul_le_mul_of_nonneg_right (polePoly_pow_l1_le K D r τ k₀) (by positivity)).trans h3'
  unfold poleBound
  linarith

/-- The weight `c = ∑_i ‖farCoeff l i‖ (|z|^i + |w|^i)` of the far budget. -/
noncomputable def farWeightSum (l : ℕ) (w z : ℝ) : ℝ :=
  ∑ i ∈ range (l + 1), ‖farCoeff l i‖ * (|z| ^ i + |w| ^ i)

/-- **Explicit far budget.**  If `(K, D, e)` meets the explicit conditions at target
`η/(1+c)` for every pole order `r = l-i+1`, `i ≤ l`, the far budget is at most `η`. -/
theorem far_budget_explicit (s l : ℕ) (ρ W : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (m : ℕ)
    (hm : ρ ^ m ≤ 1 / 2) (hW0 : 0 ≤ W)
    (a b t w z : ℝ) (k₀ : ℂ) (hτ : (t : ℂ) ≠ k₀) (η : ℝ) (hη : 0 < η) (K D e : ℕ)
    (hP : ∀ i ∈ range (l + 1),
      ExplicitParams s (l - i + 1) ρ W (t : ℂ) k₀ (η / (1 + farWeightSum l w z)) K D e m) :
    farBudget K s D e l ρ W a b t w z k₀ ⌊(a - z) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
        ⌊(a - w) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤ η := by
  classical
  set c : ℝ := farWeightSum l w z with hc
  have hc0 : 0 ≤ c := Finset.sum_nonneg fun i _ => by positivity
  set η' : ℝ := η / (1 + c) with hη'
  have hη'pos : 0 < η' := by positivity
  have hz : ∀ i ∈ range (l + 1), poleBound K s D e (l - i + 1) ρ W (t : ℂ) k₀ (a - z) b
      ⌊(a - z) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤ η' := fun i hi =>
    poleBound_explicit s (l - i + 1) ρ W hρ0 hρ1 m hm hW0 (t : ℂ) k₀ hτ (a - z) b η' hη'pos K D e (hP i hi)
  have hw : ∀ i ∈ range (l + 1), poleBound K s D e (l - i + 1) ρ W (t : ℂ) k₀ (a - w) b
      ⌊(a - w) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤ η' := fun i hi =>
    poleBound_explicit s (l - i + 1) ρ W hρ0 hρ1 m hm hW0 (t : ℂ) k₀ hτ (a - w) b η' hη'pos K D e (hP i hi)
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
        rw [hc, farWeightSum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_
        ring
    _ ≤ η := by
        rw [hη', div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
        nlinarith [hc0, hη]

end ThreeTen
end DirichletDivisor
