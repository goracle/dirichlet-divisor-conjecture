module

public import DirichletDivisor.FrequencyLocalized.CubicEndpointL53

@[expose] public section

set_option linter.style.whitespace false

/-!
# Error propagation for the Euler–Maclaurin endpoint terms (WP C9, part 3)

`quadSumF_mul_cubicEMMain_integral_eq` writes every endpoint contribution of `∫ F · cubicEMMain`
through the Lemma 5.3 integrals `l53Obj n l a b y w z`.  `lemma53_closed` evaluates each of those to
within `η`.  This file is the bookkeeping that turns "each `l53Obj` is `η`-accurate" into "the whole
endpoint part is accurate to `η · W`", with the weight `W` an explicit finite sum of norms of the
polynomial coefficients.

Main results:
* `emEndpointApprox` — `emEndpointL53` with `l53Obj` replaced by an arbitrary table `G`;
* `emEndpointApprox_error` — error `η · ∑_l ‖P_{m,l}(y)‖`;
* `cubicEndpointsApprox`, `cubicEndpointsApprox_error` — the whole endpoint part of the join.
-/

namespace DirichletDivisor
namespace ThreeTen

open Polynomial Finset
open scoped Nat

/-- `emEndpointL53` with each `l53Obj n l a b y w z` replaced by the table value `G l`. -/
noncomputable def emEndpointApprox (K j m : ℕ) (c : ℝ) (y : ℝ) (G : ℕ → ℂ) : ℂ :=
  unitPhase (c * y ^ 3) *
    ∑ l ∈ range (m + 1), (cubicPX K j c m l).eval ((y : ℂ)) * G l

/-- The coefficient weight `∑_l ‖P_{m,l}(y)‖` of one endpoint. -/
noncomputable def emEndpointWeight (K j m : ℕ) (c : ℝ) (y : ℝ) : ℝ :=
  ∑ l ∈ range (m + 1), ‖(cubicPX K j c m l).eval ((y : ℂ))‖

theorem emEndpointWeight_nonneg (K j m : ℕ) (c y : ℝ) : 0 ≤ emEndpointWeight K j m c y :=
  Finset.sum_nonneg fun _ _ => norm_nonneg _

/-- **One endpoint.**  If every table entry `G l` (`l ≤ m`) is within `η` of `l53Obj n l a b y w z`,
the endpoint contribution is within `η · ∑_l ‖P_{m,l}(y)‖`. -/
theorem emEndpointApprox_error (K j n m : ℕ) (a b c y w z η : ℝ) (G : ℕ → ℂ)
    (hG : ∀ l ≤ m, ‖G l - l53Obj n l a b y w z‖ ≤ η) :
    ‖emEndpointApprox K j m c y G - emEndpointL53 K j n m a b c y w z‖
      ≤ η * emEndpointWeight K j m c y := by
  unfold emEndpointApprox emEndpointL53 emEndpointWeight
  rw [← mul_sub, norm_mul, unitPhase_norm, one_mul, ← Finset.sum_sub_distrib, Finset.mul_sum]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun l hl => ?_)
  have hl' : l ≤ m := Nat.lt_succ_iff.mp (Finset.mem_range.mp hl)
  rw [← mul_sub, norm_mul, mul_comm η]
  exact mul_le_mul_of_nonneg_left (hG l hl') (norm_nonneg _)

/-- The endpoint part of `quadSumF_mul_cubicEMMain_integral_eq`, with the table `G y l` standing for
`l53Obj n l a b y w z` (`y ∈ {0, K}`). -/
noncomputable def cubicEndpointsApprox (K j M : ℕ) (c : ℝ) (G : ℝ → ℕ → ℂ) : ℂ :=
  (2 : ℝ)⁻¹ • (((0 : ℂ)) ^ j * G 0 0)
    + (2 : ℝ)⁻¹ • (unitPhase (c * (K : ℝ) ^ 3) * G (K : ℝ) 0)
    + ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
        (emEndpointApprox K j (2 * s - 1) c (K : ℝ) (G (K : ℝ))
          - emEndpointApprox K j (2 * s - 1) c 0 (G 0))

/-- The total weight multiplying `η` in `cubicEndpointsApprox_error`. -/
noncomputable def cubicEndpointsWeight (K j M : ℕ) (c : ℝ) : ℝ :=
  (2 : ℝ)⁻¹ * ‖((0 : ℂ)) ^ j‖ + (2 : ℝ)⁻¹
    + ∑ s ∈ Ico 1 M, |(_root_.bernoulli (2 * s) / (2 * s)! : ℝ)| *
        (emEndpointWeight K j (2 * s - 1) c (K : ℝ) + emEndpointWeight K j (2 * s - 1) c 0)

theorem cubicEndpointsWeight_nonneg (K j M : ℕ) (c : ℝ) : 0 ≤ cubicEndpointsWeight K j M c := by
  unfold cubicEndpointsWeight
  refine add_nonneg (add_nonneg (by positivity) (by norm_num)) (Finset.sum_nonneg fun s _ => ?_)
  exact mul_nonneg (abs_nonneg _)
    (add_nonneg (emEndpointWeight_nonneg _ _ _ _ _) (emEndpointWeight_nonneg _ _ _ _ _))

/-- **The whole endpoint part.**  If the table `G` is `η`-accurate for every `l53Obj` the join needs
(`l ≤ 2M`, at `y = 0` and `y = K`), then the endpoint part of `∫ F · cubicEMMain` is computed to
within `η · cubicEndpointsWeight K j M c`. -/
theorem cubicEndpointsApprox_error (K j M n : ℕ) (a b c w z η : ℝ) (G : ℝ → ℕ → ℂ)
    (hG0 : ∀ l ≤ 2 * M, ‖G 0 l - l53Obj n l a b 0 w z‖ ≤ η)
    (hGK : ∀ l ≤ 2 * M, ‖G (K : ℝ) l - l53Obj n l a b (K : ℝ) w z‖ ≤ η) :
    ‖cubicEndpointsApprox K j M c G
        - ((2 : ℝ)⁻¹ • (((0 : ℂ)) ^ j * l53Obj n 0 a b 0 w z)
          + (2 : ℝ)⁻¹ • (unitPhase (c * (K : ℝ) ^ 3) * l53Obj n 0 a b (K : ℝ) w z)
          + ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
              (emEndpointL53 K j n (2 * s - 1) a b c (K : ℝ) w z
                - emEndpointL53 K j n (2 * s - 1) a b c 0 w z))‖
      ≤ η * cubicEndpointsWeight K j M c := by
  have h0 : ‖(2 : ℝ)⁻¹ • (((0 : ℂ)) ^ j * G 0 0)
      - (2 : ℝ)⁻¹ • (((0 : ℂ)) ^ j * l53Obj n 0 a b 0 w z)‖
        ≤ η * ((2 : ℝ)⁻¹ * ‖((0 : ℂ)) ^ j‖) := by
    rw [← smul_sub, ← mul_sub, norm_smul, norm_mul, Real.norm_of_nonneg (by norm_num)]
    have := hG0 0 (Nat.zero_le _)
    calc (2 : ℝ)⁻¹ * (‖((0 : ℂ)) ^ j‖ * ‖G 0 0 - l53Obj n 0 a b 0 w z‖)
        ≤ (2 : ℝ)⁻¹ * (‖((0 : ℂ)) ^ j‖ * η) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left this (norm_nonneg _)) (by norm_num)
      _ = η * ((2 : ℝ)⁻¹ * ‖((0 : ℂ)) ^ j‖) := by ring
  have hK : ‖(2 : ℝ)⁻¹ • (unitPhase (c * (K : ℝ) ^ 3) * G (K : ℝ) 0)
      - (2 : ℝ)⁻¹ • (unitPhase (c * (K : ℝ) ^ 3) * l53Obj n 0 a b (K : ℝ) w z)‖
        ≤ η * (2 : ℝ)⁻¹ := by
    rw [← smul_sub, ← mul_sub, norm_smul, norm_mul, unitPhase_norm, one_mul,
      Real.norm_of_nonneg (by norm_num)]
    have := hGK 0 (Nat.zero_le _)
    nlinarith
  have hS : ‖∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
        (emEndpointApprox K j (2 * s - 1) c (K : ℝ) (G (K : ℝ))
          - emEndpointApprox K j (2 * s - 1) c 0 (G 0))
      - ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
          (emEndpointL53 K j n (2 * s - 1) a b c (K : ℝ) w z
            - emEndpointL53 K j n (2 * s - 1) a b c 0 w z)‖
        ≤ η * ∑ s ∈ Ico 1 M, |(_root_.bernoulli (2 * s) / (2 * s)! : ℝ)| *
            (emEndpointWeight K j (2 * s - 1) c (K : ℝ) + emEndpointWeight K j (2 * s - 1) c 0) := by
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun s hs => ?_)
    have hs2 : 2 * s - 1 ≤ 2 * M := by
      have := (Finset.mem_Ico.mp hs).2
      omega
    have eK := emEndpointApprox_error K j n (2 * s - 1) a b c (K : ℝ) w z η (G (K : ℝ))
      fun l hl => hGK l (hl.trans hs2)
    have e0 := emEndpointApprox_error K j n (2 * s - 1) a b c 0 w z η (G 0)
      fun l hl => hG0 l (hl.trans hs2)
    rw [← smul_sub, norm_smul, Real.norm_eq_abs]
    have hsub : ‖(emEndpointApprox K j (2 * s - 1) c (K : ℝ) (G (K : ℝ))
          - emEndpointApprox K j (2 * s - 1) c 0 (G 0))
        - (emEndpointL53 K j n (2 * s - 1) a b c (K : ℝ) w z
          - emEndpointL53 K j n (2 * s - 1) a b c 0 w z)‖
        ≤ η * (emEndpointWeight K j (2 * s - 1) c (K : ℝ) + emEndpointWeight K j (2 * s - 1) c 0) := by
      have : (emEndpointApprox K j (2 * s - 1) c (K : ℝ) (G (K : ℝ))
          - emEndpointApprox K j (2 * s - 1) c 0 (G 0))
        - (emEndpointL53 K j n (2 * s - 1) a b c (K : ℝ) w z
          - emEndpointL53 K j n (2 * s - 1) a b c 0 w z)
        = (emEndpointApprox K j (2 * s - 1) c (K : ℝ) (G (K : ℝ))
            - emEndpointL53 K j n (2 * s - 1) a b c (K : ℝ) w z)
          - (emEndpointApprox K j (2 * s - 1) c 0 (G 0)
            - emEndpointL53 K j n (2 * s - 1) a b c 0 w z) := by ring
      rw [this]
      calc _ ≤ ‖emEndpointApprox K j (2 * s - 1) c (K : ℝ) (G (K : ℝ))
            - emEndpointL53 K j n (2 * s - 1) a b c (K : ℝ) w z‖
          + ‖emEndpointApprox K j (2 * s - 1) c 0 (G 0)
            - emEndpointL53 K j n (2 * s - 1) a b c 0 w z‖ := norm_sub_le _ _
        _ ≤ _ := by linarith
    calc |(_root_.bernoulli (2 * s) / (2 * s)! : ℝ)| * ‖_‖
        ≤ |(_root_.bernoulli (2 * s) / (2 * s)! : ℝ)| * (η * (emEndpointWeight K j (2 * s - 1) c (K : ℝ)
            + emEndpointWeight K j (2 * s - 1) c 0)) :=
          mul_le_mul_of_nonneg_left hsub (abs_nonneg _)
      _ = _ := by ring
  unfold cubicEndpointsApprox cubicEndpointsWeight
  set A0 := (2 : ℝ)⁻¹ • (((0 : ℂ)) ^ j * G 0 0)
  set AK := (2 : ℝ)⁻¹ • (unitPhase (c * (K : ℝ) ^ 3) * G (K : ℝ) 0)
  set B0 := (2 : ℝ)⁻¹ • (((0 : ℂ)) ^ j * l53Obj n 0 a b 0 w z)
  set BK := (2 : ℝ)⁻¹ • (unitPhase (c * (K : ℝ) ^ 3) * l53Obj n 0 a b (K : ℝ) w z)
  set SA := ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
        (emEndpointApprox K j (2 * s - 1) c (K : ℝ) (G (K : ℝ))
          - emEndpointApprox K j (2 * s - 1) c 0 (G 0))
  set SB := ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
          (emEndpointL53 K j n (2 * s - 1) a b c (K : ℝ) w z
            - emEndpointL53 K j n (2 * s - 1) a b c 0 w z)
  have hsplit : A0 + AK + SA - (B0 + BK + SB) = (A0 - B0) + (AK - BK) + (SA - SB) := by ring
  rw [hsplit]
  calc _ ≤ ‖A0 - B0‖ + ‖AK - BK‖ + ‖SA - SB‖ := by
        refine (norm_add_le _ _).trans ?_
        gcongr
        exact norm_add_le _ _
    _ ≤ _ := by linarith

end ThreeTen
end DirichletDivisor
