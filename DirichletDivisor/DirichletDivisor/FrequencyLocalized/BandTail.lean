module

public import DirichletDivisor.FrequencyLocalized.BandWeight
public import Mathlib.Analysis.PSeries
public import Mathlib.Logic.Equiv.Nat

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- A square-root exponential sequence is summable.  The comparison with n⁻²
uses the already-proved exp_neg_div_pow_le_linear estimate. -/
theorem highBand_sqrt_exp_summable (c : ℝ) (hc : 0 < c) :
    Summable (fun n : ℕ => Real.exp (-(c * Real.sqrt (n : ℝ)))) := by
  have hp : Summable (fun n : ℕ => ((n : ℝ) ^ 2)⁻¹) :=
    Real.summable_nat_pow_inv.mpr (by norm_num : (1 : ℕ) < 2)
  refine Summable.of_norm_bounded_eventually_nat
    (hp.mul_left (24 / c ^ 4)) ?_
  filter_upwards [Filter.eventually_gt_atTop 0] with n hn
  have hn0 : 0 < (n : ℝ) := by exact_mod_cast hn
  let d : ℝ := (Real.sqrt (n : ℝ))⁻¹
  have hd : 0 < d := by
    dsimp [d]
    positivity
  have h := exp_neg_div_pow_le_linear c d hc hd 3
  have hmul : Real.exp (-(c / d)) ≤ (24 / c ^ 4) * d ^ 4 := by
    rw [div_le_iff₀ (pow_pos hd 3)] at h
    calc
      Real.exp (-(c / d)) ≤
          ((((3 + 1).factorial : ℕ) : ℝ) / c ^ (3 + 1) * d) * d ^ 3 := h
      _ = (24 / c ^ 4) * d ^ 4 := by norm_num; ring
  have hfreq : c / d = c * Real.sqrt (n : ℝ) := by
    simp [d, div_eq_mul_inv]
  have hd4 : d ^ 4 = ((n : ℝ) ^ 2)⁻¹ := by
    simp only [d, inv_pow]
    have hsqrt4 : Real.sqrt (n : ℝ) ^ 4 = (n : ℝ) ^ 2 := by
      calc
        Real.sqrt (n : ℝ) ^ 4 = (Real.sqrt (n : ℝ) ^ 2) ^ 2 := by ring
        _ = (n : ℝ) ^ 2 := by rw [Real.sq_sqrt hn0.le]
    rw [hsqrt4]
  have hbound : Real.exp (-(c * Real.sqrt (n : ℝ))) ≤
      (24 / c ^ 4) * ((n : ℝ) ^ 2)⁻¹ := by
    simpa only [← hfreq, ← hd4] using hmul
  rw [Real.norm_of_nonneg (Real.exp_nonneg _)]
  exact hbound

/-- The finite constant controlling a square-root exponential tail. -/
noncomputable def highBandSqrtExpConstant (c : ℝ) : ℝ :=
  ∑' n : ℕ, Real.exp (-((c / Real.sqrt 2) * Real.sqrt (n : ℝ)))

theorem highBandSqrtExpConstant_summable (c : ℝ) (hc : 0 < c) :
    Summable (fun n : ℕ =>
      Real.exp (-((c / Real.sqrt 2) * Real.sqrt (n : ℝ)))) :=
  highBand_sqrt_exp_summable (c / Real.sqrt 2) (div_pos hc (by positivity))

/-- One-sided stretched-exponential tail model.  If the first omitted point is at
least U in the scaled coordinate and successive points are separated by T,
then the entire tail is bounded by a constant times exp (-c * sqrt (U / 2)).
The factor 1 / sqrt 2 in the residual sequence is absorbed into the constant. -/
theorem highBand_model_tail_le (c U T : ℝ) (hc : 0 < c) (hU : 0 ≤ U)
    (hT : 1 ≤ T) :
    (∑' n : ℕ, Real.exp (-(c * Real.sqrt (U + T * (n : ℝ))))) ≤
      Real.exp (-(c * Real.sqrt (U / 2))) * highBandSqrtExpConstant c := by
  let d : ℝ := c / Real.sqrt 2
  have hconst : Summable (fun n : ℕ =>
      Real.exp (-((c / Real.sqrt 2) * Real.sqrt (n : ℝ)))) :=
    highBandSqrtExpConstant_summable c hc
  have hpoint (n : ℕ) :
      Real.exp (-(c * Real.sqrt (U + T * (n : ℝ)))) ≤
        Real.exp (-(c * Real.sqrt (U / 2))) *
          Real.exp (-(d * Real.sqrt (n : ℝ))) := by
    have hA : (Real.sqrt (U / 2)) ^ 2 = U / 2 :=
      Real.sq_sqrt (by positivity)
    have hB : (Real.sqrt (T * (n : ℝ) / 2)) ^ 2 = T * (n : ℝ) / 2 :=
      Real.sq_sqrt (by positivity)
    have hsplitSq :
        (Real.sqrt (U / 2) + Real.sqrt (T * (n : ℝ) / 2)) ^ 2 ≤
          (Real.sqrt (U + T * (n : ℝ))) ^ 2 := by
      rw [Real.sq_sqrt (by positivity)]
      nlinarith [sq_nonneg (Real.sqrt (U / 2) - Real.sqrt (T * (n : ℝ) / 2))]
    have hsum_nonneg :
        0 ≤ Real.sqrt (U / 2) + Real.sqrt (T * (n : ℝ) / 2) :=
      add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    have hsplitSq' :
        (Real.sqrt (U / 2) + Real.sqrt (T * (n : ℝ) / 2)) ^ 2 ≤
          U + T * (n : ℝ) := by
      calc
        _ ≤ (Real.sqrt (U + T * (n : ℝ))) ^ 2 := hsplitSq
        _ = U + T * (n : ℝ) := Real.sq_sqrt (by positivity)
    have hsplit :
        Real.sqrt (U / 2) + Real.sqrt (T * (n : ℝ) / 2) ≤
          Real.sqrt (U + T * (n : ℝ)) :=
      (Real.le_sqrt hsum_nonneg (by positivity)).2 hsplitSq'
    have hTminus : 0 ≤ T - 1 := by linarith
    have hTn0 : 0 ≤ (T - 1) * (n : ℝ) :=
      mul_nonneg hTminus (Nat.cast_nonneg n)
    have hTn : (n : ℝ) / 2 ≤ T * (n : ℝ) / 2 := by
      nlinarith
    have hrootT : Real.sqrt ((n : ℝ) / 2) ≤
        Real.sqrt (T * (n : ℝ) / 2) :=
      Real.sqrt_le_sqrt hTn
    have hrootDiv : Real.sqrt ((n : ℝ) / 2) =
        Real.sqrt (n : ℝ) / Real.sqrt 2 :=
      Real.sqrt_div (Nat.cast_nonneg n) 2
    have hroot :
        c * Real.sqrt (U / 2) + d * Real.sqrt (n : ℝ) ≤
          c * Real.sqrt (U + T * (n : ℝ)) := by
      calc
        c * Real.sqrt (U / 2) + d * Real.sqrt (n : ℝ) =
            c * (Real.sqrt (U / 2) + Real.sqrt ((n : ℝ) / 2)) := by
              dsimp [d]
              rw [hrootDiv]
              ring
        _ ≤ c * (Real.sqrt (U / 2) + Real.sqrt (T * (n : ℝ) / 2)) := by
              exact mul_le_mul_of_nonneg_left
                (add_le_add_right hrootT _) hc.le
        _ ≤ c * Real.sqrt (U + T * (n : ℝ)) :=
              mul_le_mul_of_nonneg_left hsplit hc.le
    calc
      Real.exp (-(c * Real.sqrt (U + T * (n : ℝ)))) ≤
          Real.exp (-(c * Real.sqrt (U / 2) + d * Real.sqrt (n : ℝ))) := by
            apply Real.exp_le_exp.mpr
            linarith
      _ = Real.exp (-(c * Real.sqrt (U / 2))) *
          Real.exp (-(d * Real.sqrt (n : ℝ))) := by
            rw [neg_add, Real.exp_add]
  have hmajorant : Summable (fun n : ℕ =>
      Real.exp (-(c * Real.sqrt (U / 2))) *
        Real.exp (-(d * Real.sqrt (n : ℝ)))) :=
    hconst.mul_left _
  have hleft : Summable (fun n : ℕ =>
      Real.exp (-(c * Real.sqrt (U + T * (n : ℝ))))) :=
    Summable.of_nonneg_of_le (fun _ => by positivity) hpoint hmajorant
  calc
    (∑' n : ℕ, Real.exp (-(c * Real.sqrt (U + T * (n : ℝ)))))
        ≤ ∑' n : ℕ,
            Real.exp (-(c * Real.sqrt (U / 2))) *
              Real.exp (-(d * Real.sqrt (n : ℝ))) :=
          Summable.tsum_le_tsum hpoint hleft hmajorant
    _ = Real.exp (-(c * Real.sqrt (U / 2))) *
          highBandSqrtExpConstant c := by
          rw [tsum_mul_left]
          rfl



/-- Reindex the integers by their position relative to a fixed integer:
the left ray is z - n and the right ray is z + 1 + n. -/
def highBandCenteredIntEquiv (z : ℤ) : ℕ ⊕ ℕ ≃ ℤ where
  toFun s := z - Equiv.intEquivNatSumNat.symm s
  invFun b := Equiv.intEquivNatSumNat (z - b)
  left_inv s := by simp
  right_inv b := by simp

@[simp] theorem highBandCenteredIntEquiv_inl (z : ℤ) (n : ℕ) :
    highBandCenteredIntEquiv z (Sum.inl n) = z - (n : ℤ) := by
  simp [highBandCenteredIntEquiv, Equiv.intEquivNatSumNat]

@[simp] theorem highBandCenteredIntEquiv_inr (z : ℤ) (n : ℕ) :
    highBandCenteredIntEquiv z (Sum.inr n) = z + 1 + (n : ℤ) := by
  simp [highBandCenteredIntEquiv, Equiv.intEquivNatSumNat, Int.negSucc_eq]
  ring

/-- Reindex a natural-number series supported on the ray n ≥ n₀ by shifting
its index to start at zero. -/
theorem tsum_nat_tail_shift (n₀ : ℕ) (f : ℕ → ℝ) :
    (∑' n : ℕ, if n₀ ≤ n then f n else 0) =
      ∑' n : ℕ, f (n₀ + n) := by
  let g : ℕ → ℕ := fun n => n₀ + n
  let F : ℕ → ℝ := fun n => if n₀ ≤ n then f n else 0
  have hinj : Function.Injective g := by
    intro m n h
    dsimp [g] at h
    omega
  have hsupport : Function.support F ⊆ Set.range g := by
    intro n hn
    change F n ≠ 0 at hn
    have hcut : n₀ ≤ n := by
      by_contra h
      simp [F, h] at hn
    refine ⟨n - n₀, ?_⟩
    dsimp [g]
    omega
  have hsum := Function.Injective.tsum_eq hinj hsupport
  have hleft : ∀ n : ℕ, F (g n) = f (n₀ + n) := by
    intro n
    simp [F, g]
  calc
    (∑' n : ℕ, if n₀ ≤ n then f n else 0) = ∑' n : ℕ, F n := rfl
    _ = ∑' n : ℕ, f (n₀ + n) := by
      symm
      calc
        (∑' n : ℕ, f (n₀ + n)) = ∑' n : ℕ, F (g n) := by
          congr 1
          funext n
          exact (hleft n).symm
        _ = ∑' n : ℕ, F n := hsum

/-- The shifted square-root exponential sequence is summable. -/
theorem highBand_shifted_exp_summable (c V T : ℝ)
    (hc : 0 < c) (hV : 0 ≤ V) (hT : 1 ≤ T) :
    Summable (fun n : ℕ =>
      Real.exp (-(c * Real.sqrt (V + T * (n : ℝ))))) := by
  have hpoint (n : ℕ) :
      Real.exp (-(c * Real.sqrt (V + T * (n : ℝ)))) ≤
        Real.exp (-(c * Real.sqrt (n : ℝ))) := by
    have harg : (n : ℝ) ≤ V + T * (n : ℝ) := by
      have hn : 0 ≤ (n : ℝ) := Nat.cast_nonneg n
      nlinarith
    have hsqrt := Real.sqrt_le_sqrt harg
    apply Real.exp_le_exp.mpr
    nlinarith
  exact Summable.of_nonneg_of_le
    (fun n => by positivity) hpoint (highBand_sqrt_exp_summable c hc)

/-- A shifted one-sided tail is controlled by the same model constant.
The initial scaled distance may be any V ≥ U; this is the form needed after
rounding the real center N/a to the first integer outside the spatial window. -/
theorem highBand_model_tail_shift_le (c U V T : ℝ) (hc : 0 < c)
    (hU : 0 ≤ U) (hUV : U ≤ V) (hT : 1 ≤ T) :
    (∑' n : ℕ, Real.exp (-(c * Real.sqrt (V + T * (n : ℝ))))) ≤
      Real.exp (-(c * Real.sqrt (U / 2))) * highBandSqrtExpConstant c := by
  have hV : 0 ≤ V := le_trans hU hUV
  have hmodel := highBand_model_tail_le c V T hc hV hT
  have hroot : Real.sqrt (U / 2) ≤ Real.sqrt (V / 2) :=
    Real.sqrt_le_sqrt (by linarith)
  have hexp :
      Real.exp (-(c * Real.sqrt (V / 2))) ≤
        Real.exp (-(c * Real.sqrt (U / 2))) := by
    apply Real.exp_le_exp.mpr
    have hmul := mul_le_mul_of_nonpos_left hroot (by linarith : -c ≤ 0)
    nlinarith
  have hC : 0 ≤ highBandSqrtExpConstant c := by
    unfold highBandSqrtExpConstant
    exact tsum_nonneg (fun n => Real.exp_nonneg _)
  calc
    (∑' n : ℕ, Real.exp (-(c * Real.sqrt (V + T * (n : ℝ))))) ≤
        Real.exp (-(c * Real.sqrt (V / 2))) * highBandSqrtExpConstant c :=
      hmodel
    _ ≤ Real.exp (-(c * Real.sqrt (U / 2))) * highBandSqrtExpConstant c :=
      mul_le_mul_of_nonneg_right hexp hC

/-- Two tails, one on each side of a real center, are bounded by two copies
of the shifted model. Each side may begin at a different offset V ≥ U. -/
theorem highBand_two_sided_model_tail_le (c U V₁ V₂ T : ℝ)
    (hc : 0 < c) (hU : 0 ≤ U) (hV₁ : U ≤ V₁) (hV₂ : U ≤ V₂)
    (hT : 1 ≤ T) :
    (∑' n : ℕ, Real.exp (-(c * Real.sqrt (V₁ + T * (n : ℝ))))) +
      (∑' n : ℕ, Real.exp (-(c * Real.sqrt (V₂ + T * (n : ℝ))))) ≤
      2 * Real.exp (-(c * Real.sqrt (U / 2))) *
        highBandSqrtExpConstant c := by
  have h₁ := highBand_model_tail_shift_le c U V₁ T hc hU hV₁ hT
  have h₂ := highBand_model_tail_shift_le c U V₂ T hc hU hV₂ hT
  linarith

/-- The two-sided tail estimate with the exact a/T prefactor occurring
in the per-band Poisson formula. -/
theorem highBand_weighted_two_sided_model_tail_le
    (a c U V₁ V₂ T : ℝ) (ha : 0 ≤ a) (hc : 0 < c)
    (hU : 0 ≤ U) (hV₁ : U ≤ V₁) (hV₂ : U ≤ V₂)
    (hT : 1 ≤ T) :
    (a / T) *
      ((∑' n : ℕ, Real.exp (-(c * Real.sqrt (V₁ + T * (n : ℝ))))) +
       (∑' n : ℕ, Real.exp (-(c * Real.sqrt (V₂ + T * (n : ℝ)))))) ≤
      (2 * (a / T)) * Real.exp (-(c * Real.sqrt (U / 2))) *
        highBandSqrtExpConstant c := by
  have hTpos : 0 < T := lt_of_lt_of_le (by norm_num) hT
  have hpref : 0 ≤ a / T := div_nonneg ha hTpos.le
  have h := highBand_two_sided_model_tail_le c U V₁ V₂ T hc hU hV₁ hV₂ hT
  calc
    (a / T) *
        ((∑' n : ℕ, Real.exp (-(c * Real.sqrt (V₁ + T * (n : ℝ))))) +
         (∑' n : ℕ, Real.exp (-(c * Real.sqrt (V₂ + T * (n : ℝ)))))) ≤
        (a / T) *
          (2 * Real.exp (-(c * Real.sqrt (U / 2))) *
            highBandSqrtExpConstant c) :=
      mul_le_mul_of_nonneg_left h hpref
    _ = (2 * (a / T)) * Real.exp (-(c * Real.sqrt (U / 2))) *
          highBandSqrtExpConstant c := by ring

end ThreeTen
end DirichletDivisor
