module

public import DirichletDivisor.FrequencyLocalized.CubicSumEM

@[expose] public section

set_option linter.style.whitespace false

/-!
# The x-split of the decoupled cubic sum and the integrated Euler–Maclaurin step
(Hiary §4.1, WP C4 remainder)

`CubicDecouple` writes the cubic sum as an integral over `x ∈ [-1/2, 1/2]` of a quadratic sum
`F(n; a - x, b)` against a cubic sum `Q(n, j; x, c)`.  Hiary splits the `x`-range into
`I₁ = [-1/2, -1/4]`, `I₂ = [-1/4, 1/4]`, `I₃ = [1/4, 1/2]`.  This file proves, with no analytic
input beyond continuity:

* `cubic_decouple_split`: the exact three-piece identity
  `∑ k^j e(ak + bk² + ck³) = ∫_{I₁} + ∫_{I₂} + ∫_{I₃}` of the decoupled integrand;
* `quadSumF_norm_le`: the trivial bound `‖F(n; a - x, b)‖ ≤ n`;
* `cubic_integral_EM_error`: on any interval `[u, v]` with `|u|, |v| ≤ 3/4`, replacing
  `K^{-j} Q` by its Euler–Maclaurin main part `cubicEMMain` changes the `F`-weighted integral by at
  most `(K + 1) ε |v - u|` (this is the pointwise `cubicSumW_eulerMaclaurin_approx` integrated);
* `cubic_integral_EM_split`: the same statement as a comparison of two integrals, with the
  integrability of `F · cubicEMMain` as an explicit hypothesis.

What is *not* here: the integrals of the Bernoulli boundary terms against `F` (Hiary Lemma 5.3),
which is the next work package (C5).  No claim is made that `F · cubicEMMain` is integrable in `x`;
that is exactly the hypothesis `hEMint`, and it will be discharged by the C5 reduction.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset Set intervalIntegral
open scoped Nat

/-- The quadratic sum `F(n; a - x, b) = ∑_{m<n} e((a - x) m + b m²)` as a function of `x`. -/
noncomputable def quadSumF (n : ℕ) (a b x : ℝ) : ℂ :=
  ∑ m ∈ range n, unitPhase ((a - x) * (m : ℝ) + b * (m : ℝ) ^ 2)

/-- The weighted cubic sum `Q(n, j; x, c) = ∑_{k<n} k^j e(x k + c k³)` as a function of `x`. -/
noncomputable def cubicQ (n j : ℕ) (c x : ℝ) : ℂ :=
  ∑ k ∈ range n, ((k : ℕ) : ℂ) ^ j * unitPhase (x * (k : ℝ) + c * (k : ℝ) ^ 3)

/-- The decoupled integrand `F(n; a - x, b) · Q(n, j; x, c)`. -/
noncomputable def decoupleIntegrand (n j : ℕ) (a b c x : ℝ) : ℂ :=
  quadSumF n a b x * cubicQ n j c x

/-- Euler–Maclaurin main part of `K^{-j} ∑_{k ≤ K} k^j e(x k + c k³)` (order `2M`). -/
noncomputable def cubicEMMain (K j M : ℕ) (x c : ℝ) : ℂ :=
  (∫ y in (0 : ℝ)..(K : ℝ), cubicIntegrand K j x c y) +
    (2 : ℝ)⁻¹ • cubicIntegrand K j x c 0 +
    (2 : ℝ)⁻¹ • cubicIntegrand K j x c (K : ℝ) +
  ∑ s ∈ Ico 1 M, (bernoulli (2 * s) / (2 * s)! : ℝ) •
    (iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Icc (0 : ℝ) K) (K : ℝ) -
      iteratedDerivWithin (2 * s - 1) (cubicIntegrand K j x c) (Icc (0 : ℝ) K) 0)

/-- Continuity of a finite sum of continuous complex-valued functions of a real variable. -/
theorem continuous_finite_sum_aux {ι : Type*} (s : Finset ι) (f : ι → ℝ → ℂ)
    (h : ∀ i ∈ s, Continuous (f i)) : Continuous fun x : ℝ => ∑ i ∈ s, f i x := by
  first
    | exact continuous_finset_sum s h
    | exact continuous_finsetSum s h
    | exact continuous_finsetSum _ h
    | exact Continuous.finsetSum h
    | exact Continuous.finset_sum _ h

theorem quadSumF_continuous (n : ℕ) (a b : ℝ) : Continuous fun x : ℝ => quadSumF n a b x := by
  unfold quadSumF
  refine continuous_finite_sum_aux _ _ fun m _ => ?_
  exact unitPhase_continuous.comp
    (((continuous_const.sub continuous_id).mul continuous_const).add continuous_const)

theorem cubicQ_continuous (n j : ℕ) (c : ℝ) : Continuous fun x : ℝ => cubicQ n j c x := by
  unfold cubicQ
  refine continuous_finite_sum_aux _ _ fun k _ => ?_
  exact continuous_const.mul (unitPhase_continuous.comp
    (((continuous_id.mul continuous_const).add continuous_const)))

theorem decoupleIntegrand_continuous (n j : ℕ) (a b c : ℝ) :
    Continuous fun x : ℝ => decoupleIntegrand n j a b c x :=
  (quadSumF_continuous n a b).mul (cubicQ_continuous n j c)

/-- The `b = 0` weighted cubic sum in Hiary's `x`-variable is `cubicSumW n j x 0 c`. -/
theorem cubicQ_eq_cubicSumW (n j : ℕ) (c x : ℝ) : cubicQ n j c x = cubicSumW n j x 0 c := by
  unfold cubicQ cubicSumW
  simp

theorem cubicSumW_continuous (n j : ℕ) (c : ℝ) :
    Continuous fun x : ℝ => cubicSumW n j x 0 c := by
  have h : (fun x : ℝ => cubicSumW n j x 0 c) = fun x : ℝ => cubicQ n j c x := by
    funext x
    exact (cubicQ_eq_cubicSumW n j c x).symm
  rw [h]
  exact cubicQ_continuous n j c

/-- The trivial bound `‖F(n; a - x, b)‖ ≤ n`. -/
theorem quadSumF_norm_le (n : ℕ) (a b x : ℝ) : ‖quadSumF n a b x‖ ≤ (n : ℝ) := by
  unfold quadSumF
  calc ‖∑ m ∈ range n, unitPhase ((a - x) * (m : ℝ) + b * (m : ℝ) ^ 2)‖
      ≤ ∑ m ∈ range n, ‖unitPhase ((a - x) * (m : ℝ) + b * (m : ℝ) ^ 2)‖ := norm_sum_le _ _
    _ = (n : ℝ) := by simp [unitPhase_norm]

/-- The decoupling identity in terms of `decoupleIntegrand`. -/
theorem decoupleIntegrand_integral (n j : ℕ) (a b c : ℝ) :
    ∫ x in (-(1 / 2) : ℝ)..(1 / 2), decoupleIntegrand n j a b c x = cubicSumW n j a b c :=
  cubic_decouple n j a b c

/-- **Hiary's three-way `x`-split of the decoupled cubic sum** (`I₁ = [-1/2,-1/4]`,
`I₂ = [-1/4,1/4]`, `I₃ = [1/4,1/2]`). -/
theorem cubic_decouple_split (n j : ℕ) (a b c : ℝ) :
    cubicSumW n j a b c =
      (∫ x in (-(1 / 2) : ℝ)..(-(1 / 4) : ℝ), decoupleIntegrand n j a b c x) +
      (∫ x in (-(1 / 4) : ℝ)..(1 / 4 : ℝ), decoupleIntegrand n j a b c x) +
      (∫ x in (1 / 4 : ℝ)..(1 / 2 : ℝ), decoupleIntegrand n j a b c x) := by
  have hg := decoupleIntegrand_continuous n j a b c
  have h1 := intervalIntegral.integral_add_adjacent_intervals
    (hg.intervalIntegrable (μ := MeasureTheory.volume) (-(1 / 2) : ℝ) (-(1 / 4) : ℝ))
    (hg.intervalIntegrable (μ := MeasureTheory.volume) (-(1 / 4) : ℝ) (1 / 4 : ℝ))
  have h2 := intervalIntegral.integral_add_adjacent_intervals
    (hg.intervalIntegrable (μ := MeasureTheory.volume) (-(1 / 2) : ℝ) (1 / 4 : ℝ))
    (hg.intervalIntegrable (μ := MeasureTheory.volume) (1 / 4 : ℝ) (1 / 2 : ℝ))
  rw [← decoupleIntegrand_integral n j a b c, ← h2, ← h1]

/-- The Euler–Maclaurin approximation of `K^{-j} Q`, stated with `cubicEMMain`. -/
theorem cubicSumW_EM_approx (K j : ℕ) (hK : 4 ≤ K) (x c : ℝ) (hx : |x| ≤ 3 / 4)
    (hc : |c| * (K : ℝ) ^ 2 ≤ 1 / 48) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    {M : ℕ} (hM1 : 1 ≤ M) (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ))
    (hΛ : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4) :
    ‖((K : ℂ) ^ j)⁻¹ * cubicSumW (K + 1) j x 0 c - cubicEMMain K j M x c‖ < ε := by
  unfold cubicEMMain
  exact cubicSumW_eulerMaclaurin_approx K j hK x c hx hc hε0 hε1 hM1 hM hΛ

/-- **Integrated Euler–Maclaurin step.**  On `[u, v] ⊆ [-3/4, 3/4]` the `F`-weighted integral of
`K^{-j} Q - cubicEMMain` is at most `(K + 1) ε |v - u|` in norm.  No integrability of
`cubicEMMain` is needed for this form of the statement. -/
theorem cubic_integral_EM_error (K j : ℕ) (hK : 4 ≤ K) (a b c : ℝ)
    (hc : |c| * (K : ℝ) ^ 2 ≤ 1 / 48) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    {M : ℕ} (hM1 : 1 ≤ M) (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ))
    (hΛ : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4) {u v : ℝ} (hu : |u| ≤ 3 / 4) (hv : |v| ≤ 3 / 4) :
    ‖∫ x in u..v, quadSumF (K + 1) a b x *
        (((K : ℂ) ^ j)⁻¹ * cubicSumW (K + 1) j x 0 c - cubicEMMain K j M x c)‖ ≤
      ((K : ℝ) + 1) * ε * |v - u| := by
  refine intervalIntegral.norm_integral_le_of_norm_le_const (fun x hx' => ?_)
  have hxabs : |x| ≤ 3 / 4 := by
    obtain ⟨hu1, hu2⟩ := abs_le.mp hu
    obtain ⟨hv1, hv2⟩ := abs_le.mp hv
    rw [Set.mem_uIoc] at hx'
    rw [abs_le]
    rcases hx' with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> constructor <;> linarith
  have hF : ‖quadSumF (K + 1) a b x‖ ≤ (K : ℝ) + 1 := by
    have h := quadSumF_norm_le (K + 1) a b x
    push_cast at h
    exact h
  have hD := cubicSumW_EM_approx K j hK x c hxabs hc hε0 hε1 hM1 hM hΛ
  show ‖quadSumF (K + 1) a b x *
      (((K : ℂ) ^ j)⁻¹ * cubicSumW (K + 1) j x 0 c - cubicEMMain K j M x c)‖ ≤ _
  rw [norm_mul]
  exact mul_le_mul hF hD.le (norm_nonneg _) (by positivity)

/-- **Integrated Euler–Maclaurin step, as a comparison of two integrals.**  Needs integrability of
`F · cubicEMMain` on `[u, v]` (to be supplied by the boundary-term reduction, Hiary Lemma 5.3). -/
theorem cubic_integral_EM_split (K j : ℕ) (hK : 4 ≤ K) (a b c : ℝ)
    (hc : |c| * (K : ℝ) ^ 2 ≤ 1 / 48) {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < Real.exp (-1))
    {M : ℕ} (hM1 : 1 ≤ M) (hM : 8 * Real.log ((K : ℝ) / ε) ≤ (M : ℝ))
    (hΛ : 4 * (M : ℝ) + j ≤ (K : ℝ) / 4) {u v : ℝ} (hu : |u| ≤ 3 / 4) (hv : |v| ≤ 3 / 4)
    (hEMint : IntervalIntegrable
      (fun x : ℝ => quadSumF (K + 1) a b x * cubicEMMain K j M x c) MeasureTheory.volume u v) :
    ‖((K : ℂ) ^ j)⁻¹ * (∫ x in u..v, quadSumF (K + 1) a b x * cubicSumW (K + 1) j x 0 c) -
        ∫ x in u..v, quadSumF (K + 1) a b x * cubicEMMain K j M x c‖ ≤
      ((K : ℝ) + 1) * ε * |v - u| := by
  have hmain := cubic_integral_EM_error K j hK a b c hc hε0 hε1 hM1 hM hΛ hu hv
  have hint1 : IntervalIntegrable
      (fun x : ℝ => ((K : ℂ) ^ j)⁻¹ * (quadSumF (K + 1) a b x * cubicSumW (K + 1) j x 0 c))
      MeasureTheory.volume u v :=
    (continuous_const.mul
      ((quadSumF_continuous (K + 1) a b).mul (cubicSumW_continuous (K + 1) j c))).intervalIntegrable
      _ _
  have e : ∀ x : ℝ, quadSumF (K + 1) a b x *
        (((K : ℂ) ^ j)⁻¹ * cubicSumW (K + 1) j x 0 c - cubicEMMain K j M x c) =
      ((K : ℂ) ^ j)⁻¹ * (quadSumF (K + 1) a b x * cubicSumW (K + 1) j x 0 c) -
        quadSumF (K + 1) a b x * cubicEMMain K j M x c := fun x => by ring
  have heq : (∫ x in u..v, quadSumF (K + 1) a b x *
        (((K : ℂ) ^ j)⁻¹ * cubicSumW (K + 1) j x 0 c - cubicEMMain K j M x c)) =
      ((K : ℂ) ^ j)⁻¹ * (∫ x in u..v, quadSumF (K + 1) a b x * cubicSumW (K + 1) j x 0 c) -
        ∫ x in u..v, quadSumF (K + 1) a b x * cubicEMMain K j M x c := by
    simp only [e]
    rw [intervalIntegral.integral_sub hint1 hEMint, intervalIntegral.integral_const_mul]
  rw [← heq]
  exact hmain

end ThreeTen
end DirichletDivisor
