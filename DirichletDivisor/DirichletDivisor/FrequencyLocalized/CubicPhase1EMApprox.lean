module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1EMEndpoints
public import DirichletDivisor.FrequencyLocalized.CubicEndpointL53Approx

@[expose] public section

set_option linter.style.whitespace false

/-!
# Error propagation for the endpoint terms with an arbitrary continuous factor `Gf`

The generic-`G` twin of `CubicEndpointL53Approx`: if a table `T` is `η`-accurate for the
`l53G Gf l y w z` the join needs, the endpoint part of `∫ Gf · cubicEMMain` is computed to within
`η · cubicEndpointsWeight K j M c`.  (`emEndpointApprox`, the weights and `cubicEndpointsApprox`
do not mention the quadratic factor and are reused.)
-/

namespace DirichletDivisor
namespace ThreeTen

open Polynomial Finset
open scoped Nat

/-- **One endpoint.**  If every table entry `T l` (`l ≤ m`) is within `η` of `l53G Gf l y w z`,
the endpoint contribution is within `η · ∑_l ‖P_{m,l}(y)‖`. -/
theorem emEndpointApproxG_error (Gf : ℝ → ℂ) (K j m : ℕ) (c y w z η : ℝ) (T : ℕ → ℂ)
    (hG : ∀ l ≤ m, ‖T l - l53G Gf l y w z‖ ≤ η) :
    ‖emEndpointApprox K j m c y T - emEndpointG Gf K j m c y w z‖
      ≤ η * emEndpointWeight K j m c y := by
  unfold emEndpointApprox emEndpointG emEndpointWeight
  rw [← mul_sub, norm_mul, unitPhase_norm, one_mul, ← Finset.sum_sub_distrib, Finset.mul_sum]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun l hl => ?_)
  have hl' : l ≤ m := Nat.lt_succ_iff.mp (Finset.mem_range.mp hl)
  rw [← mul_sub, norm_mul, mul_comm η]
  exact mul_le_mul_of_nonneg_left (hG l hl') (norm_nonneg _)

/-- **The whole endpoint part.**  If the table `T` is `η`-accurate for every `l53Obj` the join needs
(`l ≤ 2M`, at `y = 0` and `y = K`), then the endpoint part of `∫ F · cubicEMMain` is computed to
within `η · cubicEndpointsWeight K j M c`. -/
theorem cubicEndpointsApproxG_error (Gf : ℝ → ℂ) (K j M : ℕ) (c w z η : ℝ) (T : ℝ → ℕ → ℂ)
    (hG0 : ∀ l ≤ 2 * M, ‖T 0 l - l53G Gf l 0 w z‖ ≤ η)
    (hGK : ∀ l ≤ 2 * M, ‖T (K : ℝ) l - l53G Gf l (K : ℝ) w z‖ ≤ η) :
    ‖cubicEndpointsApprox K j M c T
        - ((2 : ℝ)⁻¹ • (((0 : ℂ)) ^ j * l53G Gf 0 0 w z)
          + (2 : ℝ)⁻¹ • (unitPhase (c * (K : ℝ) ^ 3) * l53G Gf 0 (K : ℝ) w z)
          + ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
              (emEndpointG Gf K j (2 * s - 1) c (K : ℝ) w z
                - emEndpointG Gf K j (2 * s - 1) c 0 w z))‖
      ≤ η * cubicEndpointsWeight K j M c := by
  have h0 : ‖(2 : ℝ)⁻¹ • (((0 : ℂ)) ^ j * T 0 0)
      - (2 : ℝ)⁻¹ • (((0 : ℂ)) ^ j * l53G Gf 0 0 w z)‖
        ≤ η * ((2 : ℝ)⁻¹ * ‖((0 : ℂ)) ^ j‖) := by
    rw [← smul_sub, ← mul_sub, norm_smul, norm_mul, Real.norm_of_nonneg (by norm_num)]
    have := hG0 0 (Nat.zero_le _)
    calc (2 : ℝ)⁻¹ * (‖((0 : ℂ)) ^ j‖ * ‖T 0 0 - l53G Gf 0 0 w z‖)
        ≤ (2 : ℝ)⁻¹ * (‖((0 : ℂ)) ^ j‖ * η) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left this (norm_nonneg _)) (by norm_num)
      _ = η * ((2 : ℝ)⁻¹ * ‖((0 : ℂ)) ^ j‖) := by ring
  have hK : ‖(2 : ℝ)⁻¹ • (unitPhase (c * (K : ℝ) ^ 3) * T (K : ℝ) 0)
      - (2 : ℝ)⁻¹ • (unitPhase (c * (K : ℝ) ^ 3) * l53G Gf 0 (K : ℝ) w z)‖
        ≤ η * (2 : ℝ)⁻¹ := by
    rw [← smul_sub, ← mul_sub, norm_smul, norm_mul, unitPhase_norm, one_mul,
      Real.norm_of_nonneg (by norm_num)]
    have := hGK 0 (Nat.zero_le _)
    nlinarith
  have hS : ‖∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
        (emEndpointApprox K j (2 * s - 1) c (K : ℝ) (T (K : ℝ))
          - emEndpointApprox K j (2 * s - 1) c 0 (T 0))
      - ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
          (emEndpointG Gf K j (2 * s - 1) c (K : ℝ) w z
            - emEndpointG Gf K j (2 * s - 1) c 0 w z)‖
        ≤ η * ∑ s ∈ Ico 1 M, |(_root_.bernoulli (2 * s) / (2 * s)! : ℝ)| *
            (emEndpointWeight K j (2 * s - 1) c (K : ℝ) + emEndpointWeight K j (2 * s - 1) c 0) := by
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun s hs => ?_)
    have hs2 : 2 * s - 1 ≤ 2 * M := by
      have := (Finset.mem_Ico.mp hs).2
      omega
    have eK := emEndpointApproxG_error Gf K j (2 * s - 1) c (K : ℝ) w z η (T (K : ℝ))
      fun l hl => hGK l (hl.trans hs2)
    have e0 := emEndpointApproxG_error Gf K j (2 * s - 1) c 0 w z η (T 0)
      fun l hl => hG0 l (hl.trans hs2)
    rw [← smul_sub, norm_smul, Real.norm_eq_abs]
    have hsub : ‖(emEndpointApprox K j (2 * s - 1) c (K : ℝ) (T (K : ℝ))
          - emEndpointApprox K j (2 * s - 1) c 0 (T 0))
        - (emEndpointG Gf K j (2 * s - 1) c (K : ℝ) w z
          - emEndpointG Gf K j (2 * s - 1) c 0 w z)‖
        ≤ η * (emEndpointWeight K j (2 * s - 1) c (K : ℝ) + emEndpointWeight K j (2 * s - 1) c 0) := by
      have : (emEndpointApprox K j (2 * s - 1) c (K : ℝ) (T (K : ℝ))
          - emEndpointApprox K j (2 * s - 1) c 0 (T 0))
        - (emEndpointG Gf K j (2 * s - 1) c (K : ℝ) w z
          - emEndpointG Gf K j (2 * s - 1) c 0 w z)
        = (emEndpointApprox K j (2 * s - 1) c (K : ℝ) (T (K : ℝ))
            - emEndpointG Gf K j (2 * s - 1) c (K : ℝ) w z)
          - (emEndpointApprox K j (2 * s - 1) c 0 (T 0)
            - emEndpointG Gf K j (2 * s - 1) c 0 w z) := by ring
      rw [this]
      calc _ ≤ ‖emEndpointApprox K j (2 * s - 1) c (K : ℝ) (T (K : ℝ))
            - emEndpointG Gf K j (2 * s - 1) c (K : ℝ) w z‖
          + ‖emEndpointApprox K j (2 * s - 1) c 0 (T 0)
            - emEndpointG Gf K j (2 * s - 1) c 0 w z‖ := norm_sub_le _ _
        _ ≤ _ := by linarith
    calc |(_root_.bernoulli (2 * s) / (2 * s)! : ℝ)| * ‖_‖
        ≤ |(_root_.bernoulli (2 * s) / (2 * s)! : ℝ)| * (η * (emEndpointWeight K j (2 * s - 1) c (K : ℝ)
            + emEndpointWeight K j (2 * s - 1) c 0)) :=
          mul_le_mul_of_nonneg_left hsub (abs_nonneg _)
      _ = _ := by ring
  unfold cubicEndpointsApprox cubicEndpointsWeight
  set A0 := (2 : ℝ)⁻¹ • (((0 : ℂ)) ^ j * T 0 0)
  set AK := (2 : ℝ)⁻¹ • (unitPhase (c * (K : ℝ) ^ 3) * T (K : ℝ) 0)
  set B0 := (2 : ℝ)⁻¹ • (((0 : ℂ)) ^ j * l53G Gf 0 0 w z)
  set BK := (2 : ℝ)⁻¹ • (unitPhase (c * (K : ℝ) ^ 3) * l53G Gf 0 (K : ℝ) w z)
  set SA := ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
        (emEndpointApprox K j (2 * s - 1) c (K : ℝ) (T (K : ℝ))
          - emEndpointApprox K j (2 * s - 1) c 0 (T 0))
  set SB := ∑ s ∈ Ico 1 M, (_root_.bernoulli (2 * s) / (2 * s)! : ℝ) •
          (emEndpointG Gf K j (2 * s - 1) c (K : ℝ) w z
            - emEndpointG Gf K j (2 * s - 1) c 0 w z)
  have hsplit : A0 + AK + SA - (B0 + BK + SB) = (A0 - B0) + (AK - BK) + (SA - SB) := by ring
  rw [hsplit]
  calc _ ≤ ‖A0 - B0‖ + ‖AK - BK‖ + ‖SA - SB‖ := by
        refine (norm_add_le _ _).trans ?_
        gcongr
        exact norm_add_le _ _
    _ ≤ _ := by linarith

end ThreeTen
end DirichletDivisor
