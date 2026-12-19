module

public import DirichletDivisor.FrequencyLocalized.CubicNearEval
public import DirichletDivisor.FrequencyLocalized.CubicFarEval
public import DirichletDivisor.FrequencyLocalized.CubicPoleDist

@[expose] public section

set_option linter.style.whitespace false

/-!
# Interval assembly for Lemma 5.3 (WP C5)

Pieces:

* `integral_partition_eval_error`: for a continuous integrand, a partition `x₀ ≤ … ≤ x_N` and
  per-piece approximations (value `E i`, budget `B i`), the whole integral is approximated by the sum
  of the values with the sum of the budgets.  Pieces may be of different kinds (near or far).
* `nearEval`/`nearBudget`: the near-part evaluator and budget of `near_integral_eval_error` as
  named definitions.
* `near_partition_eval_error`: the uniform partition of `[w, z]` into `N` equal pieces, each handled
  by the near evaluator.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- **Partition step.**  Piecewise evaluator errors add up. -/
theorem integral_partition_eval_error (f : ℝ → ℂ) (hf : Continuous f) (x : ℕ → ℝ) (N : ℕ)
    (E : ℕ → ℂ) (B : ℕ → ℝ)
    (h : ∀ i < N, ‖(∫ y in x i..x (i + 1), f y) - E i‖ ≤ B i) :
    ‖(∫ y in x 0..x N, f y) - ∑ i ∈ range N, E i‖ ≤ ∑ i ∈ range N, B i := by
  rw [← intervalIntegral.sum_integral_adjacent_intervals
    (fun k _ => hf.intervalIntegrable (x k) (x (k + 1))), ← Finset.sum_sub_distrib]
  exact (norm_sum_le _ _).trans (Finset.sum_le_sum fun i hi => h i (Finset.mem_range.1 hi))

/-- The near-part evaluator value of `near_integral_eval_error`. -/
noncomputable def nearEval (K s D e l T : ℕ) (a b t x₀ w z : ℝ) (k₀ : ℂ)
    (qz₁ qz₂ qw₁ qw₂ : ℤ) : ℂ :=
  unitPhase (t * x₀) * ∑ r ∈ range T,
    ((2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)) *
      ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℂ) * (-(x₀ : ℂ)) ^ (r - i) *
        zfEval K s D e (l + i) a b w z k₀ qz₁ qz₂ qw₁ qw₂

/-- The near-part error budget of `near_integral_eval_error`. -/
noncomputable def nearBudget (K s D e l T : ℕ) (ρ W : ℝ) (a b t x₀ w z h R : ℝ) (k₀ : ℂ)
    (qz₁ qz₂ qw₁ qw₂ : ℤ) : ℝ :=
  ((s + 1 : ℕ) : ℝ) * R ^ l * (2 * (2 * Real.pi * |t| * h) ^ T / (T.factorial : ℝ)) * |z - w| +
    ∑ r ∈ range T,
      ‖(2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)‖ *
        ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i) *
          zfBound K s D e (l + i) ρ W a b w z k₀ qz₁ qz₂ qw₁ qw₂

/-- The near evaluator on one short piece, in terms of the named evaluator and budget. -/
theorem near_piece_eval_error (K s D e l T : ℕ) (hK : 0 < K) (hs : s ≤ K)
    (a b t w z x₀ h R : ℝ) (hwz : w ≤ z)
    (hw : x₀ - h ≤ w) (hz : z ≤ x₀ + h) (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R)
    (hT : 2 * Real.pi * |t| * h / ((T : ℝ) + 1) ≤ 1 / 2)
    (k₀ : ℂ) (hτ : (((-1 : ℝ)) : ℂ) ≠ k₀)
    {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ : ρ < 1)
    (hk : ∀ k < s, ‖((k : ℂ) - k₀) / (((-1 : ℝ) : ℂ) - k₀)‖ ≤ ρ)
    (W : ℝ) (hW0 : 0 ≤ W) (hW : ∀ k < s, ‖1 / (((-1 : ℝ) : ℂ) - (k : ℂ))‖ ≤ W)
    (qz₁ qz₂ qw₁ qw₂ : ℤ) :
    ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        nearEval K s D e l T a b t x₀ w z k₀ qz₁ qz₂ qw₁ qw₂‖ ≤
      nearBudget K s D e l T ρ W a b t x₀ w z h R k₀ qz₁ qz₂ qw₁ qw₂ :=
  near_integral_eval_error K s D e l T hK hs a b t w z x₀ h R hwz hw hz hR hT k₀ hτ hρ0 hρ hk
    W hW0 hW qz₁ qz₂ qw₁ qw₂

/-- **Uniform near partition.**  `[w, z]` is cut into `N` equal pieces of length `d = (z-w)/N`;
each piece (centre `w + (i + 1/2) d`, half-width `d/2`) is handled by the near evaluator with its
own frequency indices.  The Taylor-degree hypothesis is the per-piece one, `2π|t|(d/2)/(T+1) ≤ 1/2`. -/
theorem near_partition_eval_error (K s D e l T N : ℕ) (hK : 0 < K) (hs : s ≤ K) (hN : 0 < N)
    (a b t w z R : ℝ) (hwz : w ≤ z) (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R)
    (hT : 2 * Real.pi * |t| * (((z - w) / N) / 2) / ((T : ℝ) + 1) ≤ 1 / 2)
    (k₀ : ℂ) (hτ : (((-1 : ℝ)) : ℂ) ≠ k₀)
    {ρ : ℝ} (hρ0 : 0 ≤ ρ) (hρ : ρ < 1)
    (hk : ∀ k < s, ‖((k : ℂ) - k₀) / (((-1 : ℝ) : ℂ) - k₀)‖ ≤ ρ)
    (W : ℝ) (hW0 : 0 ≤ W) (hW : ∀ k < s, ‖1 / (((-1 : ℝ) : ℂ) - (k : ℂ))‖ ≤ W)
    (qz₁ qz₂ qw₁ qw₂ : ℕ → ℤ) :
    ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        ∑ i ∈ range N, nearEval K s D e l T a b t (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
          (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N)) k₀
          (qz₁ i) (qz₂ i) (qw₁ i) (qw₂ i)‖ ≤
      ∑ i ∈ range N, nearBudget K s D e l T ρ W a b t (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
          (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N))
          (((z - w) / N) / 2) R k₀ (qz₁ i) (qz₂ i) (qw₁ i) (qw₂ i) := by
  set d : ℝ := (z - w) / N with hd
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hd0 : 0 ≤ d := div_nonneg (sub_nonneg.2 hwz) hNpos.le
  have hNd : (N : ℝ) * d = z - w := by
    rw [hd]; field_simp
  have hF := quadSumF_continuous (s + 1) a b
  have hp : Continuous fun x : ℝ => ((x : ℂ)) ^ l := by fun_prop
  have hf : Continuous fun x : ℝ =>
      quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x)) :=
    hF.mul (hp.mul (unitPhase_continuous.comp (continuous_const.mul continuous_id)))
  have hmain := integral_partition_eval_error
    (fun x : ℝ => quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) hf
    (fun i : ℕ => w + (i : ℝ) * d) N
    (fun i => nearEval K s D e l T a b t (w + ((i : ℝ) + 1 / 2) * d)
      (w + (i : ℝ) * d) (w + ((i : ℝ) + 1) * d) k₀ (qz₁ i) (qz₂ i) (qw₁ i) (qw₂ i))
    (fun i => nearBudget K s D e l T ρ W a b t (w + ((i : ℝ) + 1 / 2) * d)
      (w + (i : ℝ) * d) (w + ((i : ℝ) + 1) * d) (d / 2) R k₀ (qz₁ i) (qz₂ i) (qw₁ i) (qw₂ i))
    (by
      intro i hi
      have hiN : (i : ℝ) + 1 ≤ N := by exact_mod_cast hi
      have hx : ((i + 1 : ℕ) : ℝ) = (i : ℝ) + 1 := by push_cast; ring
      have hi0 : (0 : ℝ) ≤ i := Nat.cast_nonneg i
      show ‖(∫ y in (w + (i : ℝ) * d)..(w + ((i + 1 : ℕ) : ℝ) * d),
          quadSumF (s + 1) a b y * (((y : ℂ)) ^ l * unitPhase (t * y))) - _‖ ≤ _
      rw [hx]
      refine near_piece_eval_error K s D e l T hK hs a b t (w + (i : ℝ) * d)
        (w + ((i : ℝ) + 1) * d) (w + ((i : ℝ) + 1 / 2) * d) (d / 2) R ?_ (le_of_eq (by ring))
        (le_of_eq (by ring)) ?_ hT k₀ hτ hρ0 hρ hk W hW0 hW (qz₁ i) (qz₂ i) (qw₁ i) (qw₂ i)
      · nlinarith
      · intro y hy
        refine hR y ⟨?_, ?_⟩
        · nlinarith [hy.1]
        · nlinarith [hy.2])
  have h0 : w + ((0 : ℕ) : ℝ) * d = w := by simp
  have hN' : w + (N : ℝ) * d = z := by rw [hNd]; ring
  simp only [h0, hN'] at hmain
  exact hmain

end ThreeTen
end DirichletDivisor
