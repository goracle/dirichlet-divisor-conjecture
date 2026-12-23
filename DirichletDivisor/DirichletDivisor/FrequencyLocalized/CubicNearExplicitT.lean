module

public import DirichletDivisor.FrequencyLocalized.CubicNearExplicit
public import DirichletDivisor.FrequencyLocalized.CubicQueryCoeffRecurrence

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit near partition with Taylor degree `T` (Hiary Lemma 5.3; WP C7, cost-relevant form)

`near_partition_explicit` uses Taylor degree `1` (a midpoint rule), so it needs `N = O(1/η)` pieces:
fine for accuracy, useless for cost when `η` is polynomially small in the scale.  With a general
Taylor degree `T` the Taylor term of a piece of half-width `h` is
`2 (2π|t|h)^T / T!`, which is `2^{-T}` once `2π|t|h ≤ T/2`, so `T = O(log 1/η)` and a number of
pieces independent of `η`.  The price is the zero-frequency budgets at `l, …, l+T-1`, weighted by
`∑_{r<T} (2π|t|)^r (|x₀|+1)^r / r! ≤ exp(2π|t|(R+1))`; that is, the precision `e` grows by the
linear amount `2π|t|(R+1)/log 2`.

* `nearBudget_le`: the per-piece budget in terms of a uniform zero-frequency bound `ζ`;
* `near_partition_explicit_T`: the partition statement, explicit in `N, T, K, D, e`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem norm_twoPiI_t (t : ℝ) :
    ‖(2 * (Real.pi : ℂ) * Complex.I * (t : ℂ))‖ = 2 * Real.pi * |t| := by
  rw [norm_mul, norm_two_pi_I, Complex.norm_real, Real.norm_eq_abs]

/-- **Per-piece near budget** in terms of a uniform zero-frequency bound `ζ`. -/
theorem nearBudget_le (K s D e l T : ℕ) (ρ W a b t x₀ w z h R : ℝ) (k₀ : ℂ)
    (qz₁ qz₂ qw₁ qw₂ : ℤ) (hx₀ : |x₀| ≤ R) (ζ : ℝ) (hζ0 : 0 ≤ ζ)
    (hζ : ∀ i < T, zfBound K s D e (l + i) ρ W a b w z k₀ qz₁ qz₂ qw₁ qw₂ ≤ ζ) :
    nearBudget K s D e l T ρ W a b t x₀ w z h R k₀ qz₁ qz₂ qw₁ qw₂ ≤
      ((s + 1 : ℕ) : ℝ) * R ^ l *
          (2 * (2 * Real.pi * |t| * h) ^ T / (T.factorial : ℝ)) * |z - w| +
        ζ * Real.exp (2 * Real.pi * |t| * (R + 1)) := by
  unfold nearBudget
  refine add_le_add le_rfl ?_
  have hbin : ∀ r : ℕ, ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i) =
      (|x₀| + 1) ^ r := by
    intro r
    rw [show |x₀| + 1 = 1 + |x₀| from add_comm _ _, add_pow]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [one_pow, one_mul, mul_comm]
  have hcoef : ∀ r : ℕ, ‖(2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)‖ =
      (2 * Real.pi * |t|) ^ r / (r.factorial : ℝ) := by
    intro r
    rw [norm_div, norm_pow, norm_twoPiI_t, Complex.norm_natCast]
  calc ∑ r ∈ range T,
        ‖(2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)‖ *
          ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i) *
            zfBound K s D e (l + i) ρ W a b w z k₀ qz₁ qz₂ qw₁ qw₂
      ≤ ∑ r ∈ range T, (2 * Real.pi * |t|) ^ r / (r.factorial : ℝ) * ((|x₀| + 1) ^ r * ζ) := by
        refine Finset.sum_le_sum fun r hr => ?_
        rw [hcoef]
        refine mul_le_mul_of_nonneg_left ?_ (by positivity)
        have hr' : r < T := Finset.mem_range.1 hr
        calc ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i) *
              zfBound K s D e (l + i) ρ W a b w z k₀ qz₁ qz₂ qw₁ qw₂
            ≤ ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i) * ζ := by
              refine Finset.sum_le_sum fun i hi => ?_
              have hi' : i < r + 1 := Finset.mem_range.1 hi
              exact mul_le_mul_of_nonneg_left (hζ i (by omega)) (by positivity)
          _ = (∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i)) * ζ := by
              rw [Finset.sum_mul]
          _ = (|x₀| + 1) ^ r * ζ := by rw [hbin r]
    _ = ζ * ∑ r ∈ range T, (2 * Real.pi * |t| * (|x₀| + 1)) ^ r / (r.factorial : ℝ) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun r _ => ?_
        have hmp : (2 * Real.pi * |t| * (|x₀| + 1)) ^ r =
            (2 * Real.pi * |t|) ^ r * (|x₀| + 1) ^ r := mul_pow _ _ _
        rw [hmp]
        ring
    _ ≤ ζ * Real.exp (2 * Real.pi * |t| * (|x₀| + 1)) :=
        mul_le_mul_of_nonneg_left
          (Real.sum_le_exp_of_nonneg (by positivity) T) hζ0
    _ ≤ ζ * Real.exp (2 * Real.pi * |t| * (R + 1)) := by
        refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) hζ0
        have : 0 ≤ 2 * Real.pi * |t| := by positivity
        nlinarith

/-- **Explicit near partition with Taylor degree `T`.** -/
theorem near_partition_explicit_T (s l T : ℕ) (hs1 : 1 ≤ s) (a b t w z R : ℝ) (hwz : w ≤ z)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (η : ℝ) (hη : 0 < η) (N K D e : ℕ) (hN : 0 < N)
    (hKpos : 0 < K) (hsK : s ≤ K)
    (hT : 2 * Real.pi * |t| * (((z - w) / N) / 2) / ((T : ℝ) + 1) ≤ 1 / 2)
    (hTay : ((s + 1 : ℕ) : ℝ) * R ^ l *
        (2 * (2 * Real.pi * |t| * (((z - w) / N) / 2)) ^ T / (T.factorial : ℝ)) *
          ((z - w) / N) ≤ η / (2 * N))
    (hP : ∀ k ∈ range N, ∀ i ∈ range T, ∀ j ∈ range (l + i + 1),
      ExplicitParams s ((l + i) - j + 1) (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 (((-1 : ℝ)) : ℂ)
        ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
        (η / (2 * N) / Real.exp (2 * Real.pi * |t| * (R + 1)) /
          (1 + farWeightSum (l + i) (w + (k : ℝ) * ((z - w) / N))
            (w + ((k : ℝ) + 1) * ((z - w) / N)))) K D e s) :
    ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
      ∑ i ∈ range N, nearEval K s D e l T a b t (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
        (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N))
        ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
        ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
        ⌊(a + 2 * b - (w + (i : ℝ) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖ ≤ η := by
  classical
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  set d : ℝ := (z - w) / N with hd
  have hd0 : 0 ≤ d := div_nonneg (sub_nonneg.2 hwz) hNpos.le
  have hNd : (N : ℝ) * d = z - w := by rw [hd]; field_simp
  obtain ⟨hρ0, hρ1, hτ, -, -⟩ := neg_one_pole_data s hs1
  have hm := neg_one_halving s hs1
  have hEexp : 0 < Real.exp (2 * Real.pi * |t| * (R + 1)) := Real.exp_pos _
  set ζ : ℝ := η / (2 * N) / Real.exp (2 * Real.pi * |t| * (R + 1)) with hζdef
  have hζpos : 0 < ζ := by positivity
  have hmain := near_partition_eval_error_canonical K s D e l T N hKpos hsK hs1 hN a b t w z R hwz hR
    (by simpa [hd] using hT)
    (fun i => ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * d)) * (K : ℝ)⌋) (fun _ => ⌊b * (K : ℝ) ^ 2⌋)
    (fun i => ⌊(a + 2 * b - (w + (i : ℝ) * d)) * (K : ℝ)⌋) (fun _ => ⌊b * (K : ℝ) ^ 2⌋)
  refine hmain.trans ?_
  have hterm : ∀ k ∈ range N,
      nearBudget K s D e l T (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 a b t
          (w + ((k : ℝ) + 1 / 2) * d) (w + (k : ℝ) * d) (w + ((k : ℝ) + 1) * d) (d / 2) R
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) ⌊(a + 2 * b - (w + ((k : ℝ) + 1) * d)) * (K : ℝ)⌋
          ⌊b * (K : ℝ) ^ 2⌋ ⌊(a + 2 * b - (w + (k : ℝ) * d)) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤
        η / N := by
    intro k hk
    have hk' : k < N := Finset.mem_range.1 hk
    have hkR : (k : ℝ) + 1 ≤ N := by exact_mod_cast hk'
    have hx0mem : w + ((k : ℝ) + 1 / 2) * d ∈ Set.Icc w z := by
      constructor
      · have : 0 ≤ ((k : ℝ) + 1 / 2) * d := by positivity
        linarith
      · have h1 : ((k : ℝ) + 1 / 2) * d ≤ (N : ℝ) * d :=
          mul_le_mul_of_nonneg_right (by linarith) hd0
        linarith
    have hfam : ∀ i < T,
        zfBound K s D e (l + i) (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 a b
          (w + (k : ℝ) * d) (w + ((k : ℝ) + 1) * d) ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
          ⌊(a + 2 * b - (w + ((k : ℝ) + 1) * d)) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
          ⌊(a + 2 * b - (w + (k : ℝ) * d)) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤ ζ := by
      intro i hi
      rw [zfBound_eq_farBudget]
      exact far_budget_explicit s (l + i) _ 1 hρ0 hρ1 s hm zero_le_one (a + 2 * b) b (-1)
        (w + (k : ℝ) * d) (w + ((k : ℝ) + 1) * d) _ hτ ζ hζpos K D e
        (fun j hj => hP k hk i (Finset.mem_range.2 hi) j hj)
    have hb := nearBudget_le K s D e l T (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 a b t
      (w + ((k : ℝ) + 1 / 2) * d) (w + (k : ℝ) * d) (w + ((k : ℝ) + 1) * d) (d / 2) R
      ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) _ _ _ _ (hR _ hx0mem) ζ hζpos.le hfam
    have hw : |(w + ((k : ℝ) + 1) * d) - (w + (k : ℝ) * d)| = d := by
      rw [show (w + ((k : ℝ) + 1) * d) - (w + (k : ℝ) * d) = d by ring, abs_of_nonneg hd0]
    rw [hw] at hb
    have hζE : ζ * Real.exp (2 * Real.pi * |t| * (R + 1)) = η / (2 * N) := by
      rw [hζdef]; field_simp
    have hTay' : ((s + 1 : ℕ) : ℝ) * R ^ l *
        (2 * (2 * Real.pi * |t| * (d / 2)) ^ T / (T.factorial : ℝ)) * d ≤ η / (2 * N) := hTay
    have hsplit : η / N = η / (2 * N) + η / (2 * N) := by
      field_simp
      ring
    rw [hsplit]
    linarith
  calc ∑ k ∈ range N, nearBudget K s D e l T (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 a b t
          (w + ((k : ℝ) + 1 / 2) * d) (w + (k : ℝ) * d) (w + ((k : ℝ) + 1) * d) (d / 2) R
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) ⌊(a + 2 * b - (w + ((k : ℝ) + 1) * d)) * (K : ℝ)⌋
          ⌊b * (K : ℝ) ^ 2⌋ ⌊(a + 2 * b - (w + (k : ℝ) * d)) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
      ≤ ∑ _k ∈ range N, η / N := Finset.sum_le_sum hterm
    _ = η := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        field_simp

end ThreeTen
end DirichletDivisor
