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

/-! ### Canonical pole data at `t = -1` (removes `hk`, `hW` from the near evaluator) -/

/-- For `1 ≤ s`, the poles `k < s` are within `(s-1)/2` of the centre `(s-1)/2`, the point `-1`
is at distance `(s+1)/2` from it, and every pole is at distance `≥ 1` from `-1`. -/
theorem neg_one_pole_data (s : ℕ) (hs : 1 ≤ s) :
    0 ≤ ((s : ℝ) - 1) / ((s : ℝ) + 1) ∧ ((s : ℝ) - 1) / ((s : ℝ) + 1) < 1 ∧
      (((-1 : ℝ)) : ℂ) ≠ ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) ∧
      (∀ k < s, ‖((k : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)) /
          (((-1 : ℝ) : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ))‖ ≤ ((s : ℝ) - 1) / ((s : ℝ) + 1)) ∧
      (∀ k < s, ‖1 / (((-1 : ℝ) : ℂ) - (k : ℂ))‖ ≤ 1) := by
  have hs1 : (1 : ℝ) ≤ s := by exact_mod_cast hs
  have hpos : (0 : ℝ) < (s : ℝ) + 1 := by linarith
  have habs : |(-1 : ℝ) - ((s : ℝ) - 1) / 2| = ((s : ℝ) + 1) / 2 := by
    rw [show (-1 : ℝ) - ((s : ℝ) - 1) / 2 = -(((s : ℝ) + 1) / 2) by ring, abs_neg,
      abs_of_pos (by positivity)]
  have key : (((s : ℝ) - 1) / 2) / |(-1 : ℝ) - ((s : ℝ) - 1) / 2| =
      ((s : ℝ) - 1) / ((s : ℝ) + 1) := by
    rw [habs]; field_simp
  have hR0 : (0 : ℝ) ≤ ((s : ℝ) - 1) / 2 := by linarith
  have hR : ∀ k : ℕ, k < s → |(k : ℝ) - ((s : ℝ) - 1) / 2| ≤ ((s : ℝ) - 1) / 2 := by
    intro k hk
    have hk' : (k : ℝ) + 1 ≤ s := by exact_mod_cast Nat.succ_le_of_lt hk
    have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
    rw [abs_le]; constructor <;> linarith
  have hd : ((s : ℝ) - 1) / 2 < |(-1 : ℝ) - ((s : ℝ) - 1) / 2| := by
    rw [habs]; linarith
  obtain ⟨h0, h1, h2⟩ := pole_ratio_bound s (-1) (((s : ℝ) - 1) / 2) (((s : ℝ) - 1) / 2)
    hR0 hR hd
  rw [key] at h0 h1 h2
  refine ⟨h0, h1, pole_tau_ne (-1) (((s : ℝ) - 1) / 2) (((s : ℝ) - 1) / 2) hR0 hd, h2, ?_⟩
  have hδ : ∀ k : ℕ, k < s → (1 : ℝ) ≤ |(-1 : ℝ) - (k : ℝ)| := by
    intro k _
    have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
    rw [show (-1 : ℝ) - (k : ℝ) = -((k : ℝ) + 1) by ring, abs_neg, abs_of_pos (by linarith)]
    linarith
  intro k hk
  have := pole_inv_bound s (-1) 1 one_pos hδ k hk
  simpa using this

/-- **Canonical near partition.**  The near partition theorem with the pole hypotheses at
`t = -1` discharged: centre `(s-1)/2`, contraction `(s-1)/(s+1)`, inverse bound `W = 1`. -/
theorem near_partition_eval_error_canonical (K s D e l T N : ℕ) (hK : 0 < K) (hs : s ≤ K)
    (hs1 : 1 ≤ s) (hN : 0 < N)
    (a b t w z R : ℝ) (hwz : w ≤ z) (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R)
    (hT : 2 * Real.pi * |t| * (((z - w) / N) / 2) / ((T : ℝ) + 1) ≤ 1 / 2)
    (qz₁ qz₂ qw₁ qw₂ : ℕ → ℤ) :
    ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        ∑ i ∈ range N, nearEval K s D e l T a b t (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
          (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N))
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) (qz₁ i) (qz₂ i) (qw₁ i) (qw₂ i)‖ ≤
      ∑ i ∈ range N, nearBudget K s D e l T (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 a b t
          (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
          (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N))
          (((z - w) / N) / 2) R ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
          (qz₁ i) (qz₂ i) (qw₁ i) (qw₂ i) := by
  obtain ⟨h0, h1, hτ, hk, hW⟩ := neg_one_pole_data s hs1
  exact near_partition_eval_error K s D e l T N hK hs hN a b t w z R hwz hR hT _ hτ h0 h1 hk 1
    zero_le_one hW qz₁ qz₂ qw₁ qw₂

/-! ### Far piece, with the pole hypotheses expressed through distances -/

/-- The far-part evaluator value of `far_integral_eval_error`. -/
noncomputable def farEval (K s D e l : ℕ) (t w z : ℝ) (k₀ : ℂ) (qz₁ qz₂ qw₁ qw₂ : ℤ) : ℂ :=
  ∑ i ∈ range (l + 1), farCoeff l i *
    ((z : ℂ) ^ i * unitPhase (t * z) * poleEval K s D e (l - i + 1) (t : ℂ) k₀ qz₁ qz₂ -
      (w : ℂ) ^ i * unitPhase (t * w) * poleEval K s D e (l - i + 1) (t : ℂ) k₀ qw₁ qw₂)

/-- The far-part error budget of `far_integral_eval_error`. -/
noncomputable def farBudget (K s D e l : ℕ) (ρ W a b t w z : ℝ) (k₀ : ℂ)
    (qz₁ qz₂ qw₁ qw₂ : ℤ) : ℝ :=
  ∑ i ∈ range (l + 1), ‖farCoeff l i‖ *
    (|z| ^ i * poleBound K s D e (l - i + 1) ρ W (t : ℂ) k₀ (a - z) b qz₁ qz₂ +
      |w| ^ i * poleBound K s D e (l - i + 1) ρ W (t : ℂ) k₀ (a - w) b qw₁ qw₂)

/-- **Far evaluator from distances.**  If every pole `k < s` is within `R` of the real centre `k₀`
(with `R < |t - k₀|`) and at distance `≥ δ > 0` from `t`, then the far integral is evaluated with
`ρ = R / |t - k₀|` and `W = 1 / δ`. -/
theorem far_piece_eval_error_of_dist (K s D e l : ℕ) (hK : 0 < K) (hs : s ≤ K)
    (a b t w z k₀ R δ : ℝ) (hR0 : 0 ≤ R) (hR : ∀ k : ℕ, k < s → |(k : ℝ) - k₀| ≤ R)
    (hd : R < |t - k₀|) (hδ0 : 0 < δ) (hδ : ∀ k : ℕ, k < s → δ ≤ |t - (k : ℝ)|)
    (qz₁ qz₂ qw₁ qw₂ : ℤ) :
    ‖(∫ x in w..z, quadSumF s a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        farEval K s D e l t w z (k₀ : ℂ) qz₁ qz₂ qw₁ qw₂‖ ≤
      farBudget K s D e l (R / |t - k₀|) (1 / δ) a b t w z (k₀ : ℂ) qz₁ qz₂ qw₁ qw₂ := by
  obtain ⟨h0, h1, hk⟩ := pole_ratio_bound s t k₀ R hR0 hR hd
  exact far_integral_eval_error K s D e l hK hs a b t w z (k₀ : ℂ)
    (pole_ne_of_dist s t δ hδ0 hδ) (pole_tau_ne t k₀ R hR0 hd) h0 h1 hk (1 / δ)
    (by positivity) (pole_inv_bound s t δ hδ0 hδ) qz₁ qz₂ qw₁ qw₂

end ThreeTen
end DirichletDivisor
