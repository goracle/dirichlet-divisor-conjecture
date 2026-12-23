module

public import DirichletDivisor.FrequencyLocalized.CubicParamExplicit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit near-partition parameters (Hiary Lemma 5.3, near part; WP C7)

`near_partition_accuracy` in `CubicParamChoice` produces `N, K, D, e` by existential choice.
Here the number of pieces is explicit,

  `N ≥ ⌈π|t|(z-w)⌉ + ⌈2A/η⌉ + 1`,  `A = (s+1) R^l 2π|t| (z-w)²`  (so `N = O(1/η)`),

and `(K, D, e)` is any triple meeting `ExplicitParams` for the zero-frequency far budgets of the
`N` pieces at target `η/(2N)`, with the halving time `m = s` of the pole ratio
`ρ = (s-1)/(s+1)` (`neg_one_halving`).
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- The pole ratio `(s-1)/(s+1)` halves in `s` steps. -/
theorem neg_one_halving (s : ℕ) (hs1 : 1 ≤ s) :
    (((s : ℝ) - 1) / ((s : ℝ) + 1)) ^ s ≤ 1 / 2 := by
  have hs : (1 : ℝ) ≤ s := by exact_mod_cast hs1
  have hpos : (0 : ℝ) < (s : ℝ) + 1 := by linarith
  have hρ0 : 0 ≤ ((s : ℝ) - 1) / ((s : ℝ) + 1) := div_nonneg (by linarith) hpos.le
  have hρexp : ((s : ℝ) - 1) / ((s : ℝ) + 1) ≤ Real.exp (-(2 / ((s : ℝ) + 1))) := by
    have h := Real.add_one_le_exp (-(2 / ((s : ℝ) + 1)))
    have e : ((s : ℝ) - 1) / ((s : ℝ) + 1) = -(2 / ((s : ℝ) + 1)) + 1 := by
      field_simp <;> ring
    linarith
  have h1 : (((s : ℝ) - 1) / ((s : ℝ) + 1)) ^ s ≤ Real.exp (-(2 / ((s : ℝ) + 1))) ^ s :=
    pow_le_pow_left₀ hρ0 hρexp s
  have h2 : Real.exp (-(2 / ((s : ℝ) + 1))) ^ s =
      Real.exp ((s : ℝ) * (-(2 / ((s : ℝ) + 1)))) := (Real.exp_nat_mul _ _).symm
  have h3 : (s : ℝ) * (-(2 / ((s : ℝ) + 1))) ≤ -1 := by
    have : (1 : ℝ) ≤ (s : ℝ) * (2 / ((s : ℝ) + 1)) := by
      rw [← mul_div_assoc, le_div_iff₀ hpos]
      linarith
    linarith
  have h4 : Real.exp ((s : ℝ) * (-(2 / ((s : ℝ) + 1)))) ≤ Real.exp (-1) :=
    Real.exp_le_exp.2 h3
  have h5 : Real.exp (-1) ≤ 1 / 2 := by
    have h := Real.add_one_le_exp (1 : ℝ)
    have hpos1 : 0 < Real.exp 1 := Real.exp_pos 1
    rw [Real.exp_neg, inv_eq_one_div, div_le_div_iff₀ hpos1 (by norm_num)]
    linarith
  calc (((s : ℝ) - 1) / ((s : ℝ) + 1)) ^ s
      ≤ Real.exp (-(2 / ((s : ℝ) + 1))) ^ s := h1
    _ = Real.exp ((s : ℝ) * (-(2 / ((s : ℝ) + 1)))) := h2
    _ ≤ Real.exp (-1) := h4
    _ ≤ 1 / 2 := h5

/-- **Explicit near partition.**  With `N` pieces as above and `(K, D, e)` meeting the explicit
zero-frequency conditions of every piece, the near evaluation is within `η`. -/
theorem near_partition_explicit (s l : ℕ) (hs1 : 1 ≤ s) (a b t w z R : ℝ) (hwz : w ≤ z)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (η : ℝ) (hη : 0 < η) (N K D e : ℕ)
    (hNge : ⌈Real.pi * |t| * (z - w)⌉₊ +
      ⌈2 * (((s + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t|) * (z - w) ^ 2) / η⌉₊ + 1 ≤ N)
    (hKpos : 0 < K) (hsK : s ≤ K)
    (hP : ∀ i ∈ range N, ∀ j ∈ range (l + 1),
      ExplicitParams s (l - j + 1) (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 (((-1 : ℝ)) : ℂ)
        ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
        (η / (2 * N) / (1 + farWeightSum l (w + (i : ℝ) * ((z - w) / N))
          (w + ((i : ℝ) + 1) * ((z - w) / N)))) K D e s) :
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
  have hT : 2 * Real.pi * |t| * (d / 2) / (((1 : ℕ) : ℝ) + 1) ≤ 1 / 2 := by
    have : Real.pi * |t| * d ≤ 1 := by
      have h5 : Real.pi * |t| * d * N ≤ N := by
        calc Real.pi * |t| * d * N = Real.pi * |t| * (N * d) := by ring
          _ = Real.pi * |t| * (z - w) := by rw [hNd]
          _ ≤ N := hN1
      nlinarith
    norm_num
    nlinarith
  obtain ⟨hρ0, hρ1, hτ, -, -⟩ := neg_one_pole_data s hs1
  have hη2 : 0 < η / (2 * N) := by positivity
  have hm := neg_one_halving s hs1
  have hfam : ∀ i ∈ range N,
      farBudget K s D e l (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 (a + 2 * b) b (-1)
        (w + (i : ℝ) * d) (w + ((i : ℝ) + 1) * d) ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
        ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * d)) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
        ⌊(a + 2 * b - (w + (i : ℝ) * d)) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤ η / (2 * N) := by
    intro i hi
    exact far_budget_explicit s l _ 1 hρ0 hρ1 s hm zero_le_one (a + 2 * b) b (-1)
      (w + (i : ℝ) * d) (w + ((i : ℝ) + 1) * d) _ hτ (η / (2 * N)) hη2 K D e (hP i hi)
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
