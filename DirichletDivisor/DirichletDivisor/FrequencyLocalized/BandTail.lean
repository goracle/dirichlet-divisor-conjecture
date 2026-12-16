module

public import DirichletDivisor.FrequencyLocalized.BandWeight
public import DirichletDivisor.FrequencyLocalized.CorrWindow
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

/-- Split a natural series into its finite initial segment and the shifted
tail. This is the exact finite/interior versus omitted-tail decomposition
used for each floor-centered lattice ray. -/
theorem highBand_tsum_nat_split_at (n₀ : ℕ) (f : ℕ → ℝ)
    (hf : Summable f) :
    (∑' n : ℕ, f n) =
      (∑ n ∈ Finset.range n₀, f n) +
        ∑' n : ℕ, f (n₀ + n) := by
  calc
    (∑' n : ℕ, f n) =
        (∑ n ∈ Finset.range n₀, f n) +
          ∑' n : ℕ, f (n + n₀) :=
      (hf.sum_add_tsum_nat_add n₀).symm
    _ = (∑ n ∈ Finset.range n₀, f n) +
          ∑' n : ℕ, f (n₀ + n) := by
      congr 1
      apply tsum_congr
      intro n
      rw [Nat.add_comm]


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


/-- The real cutoff on a floor-centered ray is exactly the natural ceiling
index at which the omitted tail begins. -/
theorem highBand_lattice_ray_cutoff_iff
    (U T alpha : ℝ) (hT : 0 < T) (n : ℕ) :
    U ≤ T * (alpha + (n : ℝ)) ↔
      ⌈U / T - alpha⌉₊ ≤ n := by
  let n₀ : ℕ := ⌈U / T - alpha⌉₊
  have hn₀ : U / T - alpha ≤ (n₀ : ℝ) := Nat.le_ceil _
  constructor
  · intro h
    have hdiv : U / T ≤ alpha + (n : ℝ) := by
      rw [div_le_iff₀ hT]
      nlinarith [h]
    have hreal : U / T - alpha ≤ (n : ℝ) := by linarith
    exact Nat.ceil_le.mpr hreal
  · intro h
    have hnat : (n₀ : ℝ) ≤ (n : ℝ) := by exact_mod_cast h
    have hreal : U / T ≤ alpha + (n : ℝ) := by
      calc
        U / T ≤ alpha + (n₀ : ℝ) := by linarith
        _ ≤ alpha + (n : ℝ) := by nlinarith
    calc
      U = T * (U / T) := by field_simp [ne_of_gt hT]
      _ ≤ T * (alpha + (n : ℝ)) :=
        mul_le_mul_of_nonneg_left hreal hT.le


/-- Exact one-sided lattice tail. The cutoff is the natural ceiling of
U/T - alpha, so the retained progression begins at a scaled distance V ≥ U
and has exact spacing T. -/
theorem highBand_lattice_ray_tail_le (c U T alpha : ℝ)
    (hc : 0 < c) (hU : 0 ≤ U) (hT : 1 ≤ T) :
    (∑' n : ℕ,
      if U ≤ T * (alpha + (n : ℝ)) then
        Real.exp (-(c * Real.sqrt (T * (alpha + (n : ℝ)))))
      else 0) ≤
      Real.exp (-(c * Real.sqrt (U / 2))) * highBandSqrtExpConstant c := by
  have hTpos : 0 < T := lt_of_lt_of_le (by norm_num) hT
  let n₀ : ℕ := ⌈U / T - alpha⌉₊
  have hn₀ : U / T - alpha ≤ (n₀ : ℝ) := Nat.le_ceil _
  let f : ℕ → ℝ := fun n =>
    Real.exp (-(c * Real.sqrt (T * (alpha + (n : ℝ)))))
  have hcut (n : ℕ) :
      (U ≤ T * (alpha + (n : ℝ))) ↔ n₀ ≤ n := by
    constructor
    · intro hn
      have hreal : U / T - alpha ≤ (n : ℝ) := by
        have hdiv : U / T ≤ alpha + (n : ℝ) := by
          rw [div_le_iff₀ hTpos]
          nlinarith [hn]
        linarith
      exact Nat.ceil_le.mpr hreal
    · intro hn
      have hnat : (n₀ : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
      have hreal : U / T ≤ alpha + (n : ℝ) := by
        calc
          U / T ≤ alpha + (n₀ : ℝ) := by linarith
          _ ≤ alpha + (n : ℝ) := by nlinarith
      calc
        U = T * (U / T) := by field_simp [ne_of_gt hTpos]
        _ ≤ T * (alpha + (n : ℝ)) :=
          mul_le_mul_of_nonneg_left hreal hTpos.le
  have hfilter :
      (∑' n : ℕ,
        if U ≤ T * (alpha + (n : ℝ)) then f n else 0) =
      ∑' n : ℕ, if n₀ ≤ n then f n else 0 := by
    congr 1
    funext n
    by_cases hn : U ≤ T * (alpha + (n : ℝ))
    · have hn₀ : n₀ ≤ n := (hcut n).mp hn
      simp [hn, hn₀]
    · have hn₀ : ¬ n₀ ≤ n := by
        intro h
        exact hn ((hcut n).mpr h)
      simp [hn, hn₀]
  let V : ℝ := T * (alpha + (n₀ : ℝ))
  have hV : U ≤ V := by
    dsimp [V]
    calc
      U = T * (U / T) := by field_simp [ne_of_gt hTpos]
      _ ≤ T * (alpha + (n₀ : ℝ)) :=
        mul_le_mul_of_nonneg_left (by linarith) hTpos.le
  have hseries :
      (∑' n : ℕ, f (n₀ + n)) =
        ∑' n : ℕ, Real.exp (-(c * Real.sqrt (V + T * (n : ℝ)))) := by
    congr 1
    funext n
    simp only [f]
    have harg : T * (alpha + ((n₀ + n : ℕ) : ℝ)) =
        V + T * (n : ℝ) := by
      dsimp [V]
      push_cast
      ring
    rw [harg]
  calc
    (∑' n : ℕ,
      if U ≤ T * (alpha + (n : ℝ)) then f n else 0) =
        ∑' n : ℕ, if n₀ ≤ n then f n else 0 := hfilter
    _ = ∑' n : ℕ, f (n₀ + n) := tsum_nat_tail_shift n₀ f
    _ = ∑' n : ℕ,
        Real.exp (-(c * Real.sqrt (V + T * (n : ℝ)))) := hseries
    _ ≤ Real.exp (-(c * Real.sqrt (U / 2))) *
        highBandSqrtExpConstant c :=
      highBand_model_tail_shift_le c U V T hc hU hV hT

/-- Bilateral lattice tail after centering at an integer. If the real center
is z + alpha with alpha in [0,1], the two integer rays have offsets alpha
and 1-alpha. The central point is included on the left ray when alpha = 0;
for U > 0 it is excluded by the tail condition. -/
theorem highBand_two_sided_lattice_tail_le (c U T alpha : ℝ)
    (hc : 0 < c) (hU : 0 ≤ U) (hT : 1 ≤ T)
    (_hα0 : 0 ≤ alpha) (_hα1 : alpha ≤ 1) :
    (∑' n : ℕ,
      if U ≤ T * (alpha + (n : ℝ)) then
        Real.exp (-(c * Real.sqrt (T * (alpha + (n : ℝ)))))
      else 0) +
    (∑' n : ℕ,
      if U ≤ T * (1 - alpha + (n : ℝ)) then
        Real.exp (-(c * Real.sqrt (T * (1 - alpha + (n : ℝ)))))
      else 0) ≤
      2 * Real.exp (-(c * Real.sqrt (U / 2))) *
        highBandSqrtExpConstant c := by
  have hleft := highBand_lattice_ray_tail_le c U T alpha hc hU hT
  have hright := highBand_lattice_ray_tail_le c U T (1 - alpha) hc hU hT
  linarith


/-- The actual active-kernel lattice tail on one ray. The Fourier decay
constant is inserted here, so this is no longer merely a model-series bound. -/
theorem highBand_kernel_lattice_ray_tail_le (U T alpha : ℝ)
    (hU : 0 ≤ U) (hT : 1 ≤ T) :
    (∑' n : ℕ,
      if U ≤ T * (alpha + (n : ℝ)) then
        |highBandKernel (T * (alpha + (n : ℝ)))|
      else 0) ≤
      ((3 / 5) * 2 ^ 20) *
        Real.exp (-((2 / Real.sqrt 6) * Real.sqrt (U / 2))) *
        highBandSqrtExpConstant (2 / Real.sqrt 6) := by
  let c : ℝ := 2 / Real.sqrt 6
  let C : ℝ := (3 / 5) * 2 ^ 20
  have hc : 0 < c := by positivity
  have hTpos : 0 < T := lt_of_lt_of_le (by norm_num) hT
  let n₀ : ℕ := ⌈U / T - alpha⌉₊
  have hn₀ : U / T - alpha ≤ (n₀ : ℝ) := Nat.le_ceil _
  let f : ℕ → ℝ := fun n => |highBandKernel (T * (alpha + (n : ℝ)))|
  have hcut (n : ℕ) :
      (U ≤ T * (alpha + (n : ℝ))) ↔ n₀ ≤ n := by
    constructor
    · intro hn
      have hreal : U / T - alpha ≤ (n : ℝ) := by
        have hdiv : U / T ≤ alpha + (n : ℝ) := by
          rw [div_le_iff₀ hTpos]
          nlinarith [hn]
        linarith
      exact Nat.ceil_le.mpr hreal
    · intro hn
      have hnat : (n₀ : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
      have hreal : U / T ≤ alpha + (n : ℝ) := by
        calc
          U / T ≤ alpha + (n₀ : ℝ) := by linarith
          _ ≤ alpha + (n : ℝ) := by nlinarith
      calc
        U = T * (U / T) := by field_simp [ne_of_gt hTpos]
        _ ≤ T * (alpha + (n : ℝ)) :=
          mul_le_mul_of_nonneg_left hreal hTpos.le
  have hfilter :
      (∑' n : ℕ,
        if U ≤ T * (alpha + (n : ℝ)) then f n else 0) =
      ∑' n : ℕ, if n₀ ≤ n then f n else 0 := by
    congr 1
    funext n
    by_cases hn : U ≤ T * (alpha + (n : ℝ))
    · have hn₀ : n₀ ≤ n := (hcut n).mp hn
      simp [hn, hn₀]
    · have hn₀ : ¬ n₀ ≤ n := by
        intro h
        exact hn ((hcut n).mpr h)
      simp [hn, hn₀]
  let V : ℝ := T * (alpha + (n₀ : ℝ))
  have hV : U ≤ V := by
    dsimp [V]
    calc
      U = T * (U / T) := by field_simp [ne_of_gt hTpos]
      _ ≤ T * (alpha + (n₀ : ℝ)) :=
        mul_le_mul_of_nonneg_left (by linarith) hTpos.le
  have hseries :
      (∑' n : ℕ, f (n₀ + n)) =
        ∑' n : ℕ, |highBandKernel (V + T * (n : ℝ))| := by
    congr 1
    funext n
    dsimp [f]
    have harg : T * (alpha + ((n₀ + n : ℕ) : ℝ)) =
        V + T * (n : ℝ) := by
      dsimp [V]
      push_cast
      ring
    rw [harg]
  have hV0 : 0 ≤ V := le_trans hU hV
  have hmodelSumm : Summable (fun n : ℕ =>
      Real.exp (-(c * Real.sqrt (V + T * (n : ℝ))))) :=
    highBand_shifted_exp_summable c V T hc hV0 hT
  have hC : 0 ≤ C := by positivity
  have hmajorant : Summable (fun n : ℕ =>
      C * Real.exp (-(c * Real.sqrt (V + T * (n : ℝ))))) :=
    hmodelSumm.mul_left C
  have hpoint (n : ℕ) :
      |highBandKernel (V + T * (n : ℝ))| ≤
        C * Real.exp (-(c * Real.sqrt (V + T * (n : ℝ)))) := by
    have hV0 : 0 ≤ V := le_trans hU hV
    have harg : 0 ≤ V + T * (n : ℝ) :=
      add_nonneg hV0 (mul_nonneg hTpos.le (Nat.cast_nonneg n))
    have hk := highBandKernel_abs_le_exp (V + T * (n : ℝ))
    rw [abs_of_nonneg harg] at hk
    simpa [c, C] using hk
  have hleft : Summable (fun n : ℕ => |highBandKernel (V + T * (n : ℝ))|) :=
    Summable.of_nonneg_of_le (fun _ => abs_nonneg _ ) hpoint hmajorant
  have hsum :
      (∑' n : ℕ, |highBandKernel (V + T * (n : ℝ))|) ≤
        C * (∑' n : ℕ, Real.exp (-(c * Real.sqrt (V + T * (n : ℝ))))) := by
    calc
      (∑' n : ℕ, |highBandKernel (V + T * (n : ℝ))|) ≤
          ∑' n : ℕ, C * Real.exp (-(c * Real.sqrt (V + T * (n : ℝ)))) :=
        Summable.tsum_le_tsum hpoint hleft hmajorant
      _ = C * (∑' n : ℕ, Real.exp (-(c * Real.sqrt (V + T * (n : ℝ))))) := by
        rw [tsum_mul_left]
  have hmodel := highBand_model_tail_shift_le c U V T hc hU hV hT
  calc
    (∑' n : ℕ,
      if U ≤ T * (alpha + (n : ℝ)) then f n else 0) =
        ∑' n : ℕ, if n₀ ≤ n then f n else 0 := hfilter
    _ = ∑' n : ℕ, f (n₀ + n) := tsum_nat_tail_shift n₀ f
    _ = ∑' n : ℕ, |highBandKernel (V + T * (n : ℝ))| := hseries
    _ ≤ C * (∑' n : ℕ, Real.exp (-(c * Real.sqrt (V + T * (n : ℝ))))) := hsum
    _ ≤ C * (Real.exp (-(c * Real.sqrt (U / 2))) *
        highBandSqrtExpConstant c) :=
      mul_le_mul_of_nonneg_left hmodel hC
    _ = C * Real.exp (-(c * Real.sqrt (U / 2))) *
        highBandSqrtExpConstant c := by ring



/-- The active Fourier kernel is even. -/
theorem highBandKernel_neg (ξ : ℝ) :
    highBandKernel (-ξ) = highBandKernel ξ := by
  unfold highBandKernel
  apply intervalIntegral.integral_congr
  intro v hv
  change highThetaBand v * v ^ (-2 : ℝ) *
      Real.cos (2 * Real.pi * (-ξ) * v) =
    highThetaBand v * v ^ (-2 : ℝ) *
      Real.cos (2 * Real.pi * ξ * v)
  apply congrArg (fun r : ℝ =>
    highThetaBand v * v ^ (-2 : ℝ) * r)
  rw [show 2 * Real.pi * (-ξ) * v =
      -(2 * Real.pi * ξ * v) by ring, Real.cos_neg]

/-- The left ray of the integer lattice, centered at z, has scaled
distance alpha+n when x=z+alpha. -/
theorem highBand_kernel_centered_left (T x alpha : ℝ) (z : ℤ) (n : ℕ)
    (hx : x = (z : ℝ) + alpha) :
    highBandKernel
      (T * (x - ((highBandCenteredIntEquiv z (Sum.inl n) : ℤ) : ℝ))) =
    highBandKernel (T * (alpha + (n : ℝ))) := by
  have harg :
      T * (x - ((highBandCenteredIntEquiv z (Sum.inl n) : ℤ) : ℝ)) =
        T * (alpha + (n : ℝ)) := by
    rw [highBandCenteredIntEquiv_inl, hx]
    push_cast
    ring
  exact congrArg highBandKernel harg

/-- The right ray of the integer lattice, centered at z, has scaled
distance -(1-alpha+n); evenness converts it to the positive offset. -/
theorem highBand_kernel_centered_right (T x alpha : ℝ) (z : ℤ) (n : ℕ)
    (hx : x = (z : ℝ) + alpha) :
    highBandKernel
      (T * (x - ((highBandCenteredIntEquiv z (Sum.inr n) : ℤ) : ℝ))) =
    highBandKernel (T * (1 - alpha + (n : ℝ))) := by
  have harg :
      T * (x - ((highBandCenteredIntEquiv z (Sum.inr n) : ℤ) : ℝ)) =
        -(T * (1 - alpha + (n : ℝ))) := by
    rw [highBandCenteredIntEquiv_inr, hx]
    push_cast
    ring
  rw [harg, highBandKernel_neg]

/-- Bilateral active-kernel tail: both rays from the real center are retained,
with the central point excluded whenever U > 0. -/
theorem highBand_kernel_two_sided_lattice_tail_le (U T alpha : ℝ)
    (hU : 0 ≤ U) (hT : 1 ≤ T) (_hα0 : 0 ≤ alpha) (_hα1 : alpha ≤ 1) :
    (∑' n : ℕ,
      if U ≤ T * (alpha + (n : ℝ)) then
        |highBandKernel (T * (alpha + (n : ℝ)))|
      else 0) +
    (∑' n : ℕ,
      if U ≤ T * (1 - alpha + (n : ℝ)) then
        |highBandKernel (T * (1 - alpha + (n : ℝ)))|
      else 0) ≤
      2 * ((3 / 5) * 2 ^ 20) *
        Real.exp (-((2 / Real.sqrt 6) * Real.sqrt (U / 2))) *
        highBandSqrtExpConstant (2 / Real.sqrt 6) := by
  have hleft := highBand_kernel_lattice_ray_tail_le U T alpha hU hT
  have hright := highBand_kernel_lattice_ray_tail_le U T (1 - alpha) hU hT
  linarith


/-- The active-kernel bilateral tail with the exact a/T prefactor from
the per-band Poisson identity. -/
theorem highBand_kernel_weighted_two_sided_lattice_tail_le
    (a U T alpha : ℝ) (ha : 0 ≤ a) (hU : 0 ≤ U) (hT : 1 ≤ T)
    (hα0 : 0 ≤ alpha) (hα1 : alpha ≤ 1) :
    (a / T) *
      ((∑' n : ℕ,
        if U ≤ T * (alpha + (n : ℝ)) then
          |highBandKernel (T * (alpha + (n : ℝ)))|
        else 0) +
       (∑' n : ℕ,
        if U ≤ T * (1 - alpha + (n : ℝ)) then
          |highBandKernel (T * (1 - alpha + (n : ℝ)))|
        else 0)) ≤
      (a / T) *
        (2 * ((3 / 5) * 2 ^ 20) *
          Real.exp (-((2 / Real.sqrt 6) * Real.sqrt (U / 2))) *
          highBandSqrtExpConstant (2 / Real.sqrt 6)) := by
  have hTpos : 0 < T := lt_of_lt_of_le (by norm_num) hT
  have hpref : 0 ≤ a / T := div_nonneg ha hTpos.le
  have htail := highBand_kernel_two_sided_lattice_tail_le U T alpha hU hT hα0 hα1
  exact mul_le_mul_of_nonneg_left htail hpref


/-- Sum the weighted active-kernel tail over all columns 1 ≤ a ≤ Y
for a fixed band T. The fractional part of N/a is kept as an explicit
function alpha a, so the estimate is uniform in the real centers. -/
theorem highBand_kernel_column_sum_tail_le
    (Y : ℕ) (U T : ℝ) (alpha : ℕ → ℝ)
    (hU : 0 ≤ U) (hT : 1 ≤ T)
    (hα0 : ∀ a ∈ Finset.Icc 1 Y, 0 ≤ alpha a)
    (hα1 : ∀ a ∈ Finset.Icc 1 Y, alpha a ≤ 1) :
    (∑ a ∈ Finset.Icc 1 Y,
      ((a : ℝ) / T) *
        ((∑' n : ℕ,
          if U ≤ T * (alpha a + (n : ℝ)) then
            |highBandKernel (T * (alpha a + (n : ℝ)))|
          else 0) +
         (∑' n : ℕ,
          if U ≤ T * (1 - alpha a + (n : ℝ)) then
            |highBandKernel (T * (1 - alpha a + (n : ℝ)))|
          else 0))) ≤
    (∑ a ∈ Finset.Icc 1 Y,
      ((a : ℝ) / T) *
        (2 * ((3 / 5) * 2 ^ 20) *
          Real.exp (-((2 / Real.sqrt 6) * Real.sqrt (U / 2))) *
          highBandSqrtExpConstant (2 / Real.sqrt 6))) := by
  apply Finset.sum_le_sum
  intro a ha
  exact highBand_kernel_weighted_two_sided_lattice_tail_le
    (a : ℝ) U T (alpha a) (Nat.cast_nonneg a) hU hT
    (hα0 a ha) (hα1 a ha)




/-- The column prefactors have total mass at most Y^2/T. -/
theorem highBand_nat_Icc_sum_div_le (Y : ℕ) (T : ℝ)
    (hY : 1 ≤ Y) (hT : 0 < T) :
    (∑ a ∈ Finset.Icc 1 Y, (a : ℝ) / T) ≤ (Y : ℝ) ^ 2 / T := by
  have hsum_nat : ∀ n : ℕ,
      (∑ a ∈ Finset.Icc 1 n, (a : ℝ)) ≤ (n : ℝ) ^ 2 := by
    intro n
    induction n with
    | zero =>
        simp
    | succ n ih =>
        have hIcc : Finset.Icc 1 (n + 1) =
            insert (n + 1) (Finset.Icc 1 n) := by
          ext a
          simp only [Finset.mem_Icc, Finset.mem_insert]
          omega
        have hnot : n + 1 ∉ Finset.Icc 1 n := by
          simp only [Finset.mem_Icc]
          omega
        rw [hIcc, Finset.sum_insert hnot]
        push_cast
        nlinarith [ih]
  have hsum := hsum_nat Y
  rw [← Finset.sum_div]
  exact (div_le_div_iff_of_pos_right hT).2 hsum

/-- Sum a uniform per-column tail bound over all columns 1 <= a <= Y,
exposing the Y^2/T cost factor. -/
theorem highBand_column_prefactor_sum_le
    (Y : ℕ) (T C : ℝ) (hY : 1 ≤ Y) (hT : 0 < T) (hC : 0 ≤ C) :
    (∑ a ∈ Finset.Icc 1 Y, ((a : ℝ) / T) * C) ≤
      ((Y : ℝ) ^ 2 / T) * C := by
  calc
    (∑ a ∈ Finset.Icc 1 Y, ((a : ℝ) / T) * C) =
        (∑ a ∈ Finset.Icc 1 Y, (a : ℝ) / T) * C := by
          rw [Finset.sum_mul]
    _ ≤ ((Y : ℝ) ^ 2 / T) * C :=
      mul_le_mul_of_nonneg_right
        (highBand_nat_Icc_sum_div_le Y T hY hT) hC

/-- Finite geometric sum for the dyadic band reciprocals. -/
theorem highBand_half_pow_sum_le_two (J : ℕ) :
    (∑ j ∈ Finset.range J, (1 / 2 : ℝ) ^ j) ≤ 2 := by
  have hformula : ∀ J : ℕ,
      (∑ j ∈ Finset.range J, (1 / 2 : ℝ) ^ j) =
        2 - 2 * (1 / 2 : ℝ) ^ J := by
    intro J
    induction J with
    | zero =>
        simp
    | succ J ih =>
        rw [Finset.sum_range_succ, ih, pow_succ]
        ring
  rw [hformula J]
  have hpow : 0 ≤ (1 / 2 : ℝ) ^ J := by positivity
  linarith

/-- Sum of reciprocal dyadic scales H * 2^j. -/
theorem highBand_dyadic_inverse_sum_le (H : ℝ) (hH : 0 < H) (J : ℕ) :
    (∑ j ∈ Finset.range J, (H * 2 ^ j)⁻¹) ≤ 2 / H := by
  have hgeom := highBand_half_pow_sum_le_two J
  have hterm (j : ℕ) :
      (H * 2 ^ j)⁻¹ = H⁻¹ * (1 / 2 : ℝ) ^ j := by
    calc
      (H * 2 ^ j)⁻¹ = (2 ^ j)⁻¹ * H⁻¹ := by rw [mul_inv_rev]
      _ = (2⁻¹ : ℝ) ^ j * H⁻¹ := by rw [← inv_pow]
      _ = H⁻¹ * (1 / 2 : ℝ) ^ j := by
        rw [mul_comm]
        congr 1
        norm_num [one_div]
  calc
    (∑ j ∈ Finset.range J, (H * 2 ^ j)⁻¹) =
        ∑ j ∈ Finset.range J, H⁻¹ * (1 / 2 : ℝ) ^ j := by
      apply Finset.sum_congr rfl
      intro j hj
      exact hterm j
    _ = H⁻¹ * (∑ j ∈ Finset.range J, (1 / 2 : ℝ) ^ j) := by
      rw [Finset.mul_sum]
    _ ≤ H⁻¹ * 2 := by
      exact mul_le_mul_of_nonneg_left hgeom (inv_nonneg.mpr hH.le)
    _ = 2 / H := by
      simp [div_eq_mul_inv, mul_comm]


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


/-- The uniform stretched-exponential constant in the active-kernel
lattice-tail estimate. -/
noncomputable def highBandKernelTailFactor (U : ℝ) : ℝ :=
  2 * ((3 / 5) * 2 ^ 20) *
    Real.exp (-((2 / Real.sqrt 6) * Real.sqrt (U / 2))) *
    highBandSqrtExpConstant (2 / Real.sqrt 6)

/-- For one fixed band, sum the active-kernel tails over all columns and
replace the sum of the Poisson prefactors by Y²/T. -/
theorem highBand_kernel_column_sum_tail_prefactor_le
    (Y : ℕ) (U T : ℝ) (alpha : ℕ → ℝ)
    (hY : 1 ≤ Y) (hU : 0 ≤ U) (hT : 1 ≤ T)
    (hα0 : ∀ a ∈ Finset.Icc 1 Y, 0 ≤ alpha a)
    (hα1 : ∀ a ∈ Finset.Icc 1 Y, alpha a ≤ 1) :
    (∑ a ∈ Finset.Icc 1 Y,
      ((a : ℝ) / T) *
        ((∑' n : ℕ,
          if U ≤ T * (alpha a + (n : ℝ)) then
            |highBandKernel (T * (alpha a + (n : ℝ)))|
          else 0) +
         (∑' n : ℕ,
          if U ≤ T * (1 - alpha a + (n : ℝ)) then
            |highBandKernel (T * (1 - alpha a + (n : ℝ)))|
          else 0))) ≤
      ((Y : ℝ) ^ 2 / T) * highBandKernelTailFactor U := by
  have hTpos : 0 < T := lt_of_lt_of_le (by norm_num) hT
  have hseries := highBand_kernel_column_sum_tail_le
    Y U T alpha hU hT hα0 hα1
  have hconst : 0 ≤ highBandSqrtExpConstant (2 / Real.sqrt 6) := by
    unfold highBandSqrtExpConstant
    exact tsum_nonneg (fun n => Real.exp_nonneg _)
  have hfactor : 0 ≤ highBandKernelTailFactor U := by
    unfold highBandKernelTailFactor
    positivity
  calc
    (∑ a ∈ Finset.Icc 1 Y,
      ((a : ℝ) / T) *
        ((∑' n : ℕ,
          if U ≤ T * (alpha a + (n : ℝ)) then
            |highBandKernel (T * (alpha a + (n : ℝ)))|
          else 0) +
         (∑' n : ℕ,
          if U ≤ T * (1 - alpha a + (n : ℝ)) then
            |highBandKernel (T * (1 - alpha a + (n : ℝ)))|
          else 0))) ≤
        ∑ a ∈ Finset.Icc 1 Y,
          ((a : ℝ) / T) * highBandKernelTailFactor U := by
      simpa [highBandKernelTailFactor] using hseries
    _ ≤ ((Y : ℝ) ^ 2 / T) * highBandKernelTailFactor U :=
      highBand_column_prefactor_sum_le Y T (highBandKernelTailFactor U)
        hY hTpos hfactor

/-- Finite dyadic aggregation of the active-kernel spatial tails. This
isolates the complete Y²/H prefactor; the remaining lattice step is to
identify the actual Poisson translates with these two centered rays. -/
theorem highBand_kernel_dyadic_column_sum_tail_le
    (Y J : ℕ) (U H : ℝ) (alpha : ℕ → ℝ)
    (hY : 1 ≤ Y) (hU : 0 ≤ U) (hH : 1 ≤ H)
    (hα0 : ∀ a ∈ Finset.Icc 1 Y, 0 ≤ alpha a)
    (hα1 : ∀ a ∈ Finset.Icc 1 Y, alpha a ≤ 1) :
    (∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc 1 Y,
        ((a : ℝ) / (H * 2 ^ j)) *
          ((∑' n : ℕ,
            if U ≤ (H * 2 ^ j) * (alpha a + (n : ℝ)) then
              |highBandKernel ((H * 2 ^ j) * (alpha a + (n : ℝ)))|
            else 0) +
           (∑' n : ℕ,
            if U ≤ (H * 2 ^ j) * (1 - alpha a + (n : ℝ)) then
              |highBandKernel ((H * 2 ^ j) * (1 - alpha a + (n : ℝ)))|
            else 0))) ≤
      (2 * ((Y : ℝ) ^ 2 / H)) * highBandKernelTailFactor U := by
  let bandTail : ℕ → ℝ := fun j =>
    ∑ a ∈ Finset.Icc 1 Y,
      ((a : ℝ) / (H * 2 ^ j)) *
        ((∑' n : ℕ,
          if U ≤ (H * 2 ^ j) * (alpha a + (n : ℝ)) then
            |highBandKernel ((H * 2 ^ j) * (alpha a + (n : ℝ)))|
          else 0) +
         (∑' n : ℕ,
          if U ≤ (H * 2 ^ j) * (1 - alpha a + (n : ℝ)) then
            |highBandKernel ((H * 2 ^ j) * (1 - alpha a + (n : ℝ)))|
          else 0))
  have hHpos : 0 < H := lt_of_lt_of_le (by norm_num) hH
  have hpow (j : ℕ) : 1 ≤ (2 : ℝ) ^ j := by
    induction j with
    | zero => norm_num
    | succ j ih =>
        rw [pow_succ]
        nlinarith
  have hT (j : ℕ) : 1 ≤ H * (2 : ℝ) ^ j := by
    calc
      1 ≤ (2 : ℝ) ^ j := hpow j
      _ = 1 * (2 : ℝ) ^ j := by ring
      _ ≤ H * (2 : ℝ) ^ j :=
        mul_le_mul_of_nonneg_right hH (by positivity)
  have hband (j : ℕ) :
      bandTail j ≤
        ((Y : ℝ) ^ 2 / (H * 2 ^ j)) * highBandKernelTailFactor U := by
    dsimp [bandTail]
    exact highBand_kernel_column_sum_tail_prefactor_le
      Y U (H * 2 ^ j) alpha hY hU (hT j) hα0 hα1
  have hfactor : 0 ≤ highBandKernelTailFactor U := by
    have hconst : 0 ≤ highBandSqrtExpConstant (2 / Real.sqrt 6) := by
      unfold highBandSqrtExpConstant
      exact tsum_nonneg (fun n => Real.exp_nonneg _)
    unfold highBandKernelTailFactor
    positivity
  have hterm (j : ℕ) :
      ((Y : ℝ) ^ 2 / (H * 2 ^ j)) * highBandKernelTailFactor U =
        ((Y : ℝ) ^ 2 * highBandKernelTailFactor U) *
          (H * 2 ^ j)⁻¹ := by
    have hTpos : 0 < H * (2 : ℝ) ^ j :=
      lt_of_lt_of_le (by norm_num) (hT j)
    field_simp [ne_of_gt hTpos]

  calc
    (∑ j ∈ Finset.range J, bandTail j) ≤
        ∑ j ∈ Finset.range J,
          ((Y : ℝ) ^ 2 / (H * 2 ^ j)) * highBandKernelTailFactor U := by
      apply Finset.sum_le_sum
      intro j hj
      exact hband j
    _ = ∑ j ∈ Finset.range J,
          ((Y : ℝ) ^ 2 * highBandKernelTailFactor U) *
            (H * 2 ^ j)⁻¹ := by
      apply Finset.sum_congr rfl
      intro j hj
      exact hterm j
    _ = ((Y : ℝ) ^ 2 * highBandKernelTailFactor U) *
          (∑ j ∈ Finset.range J, (H * 2 ^ j)⁻¹) := by
      rw [Finset.mul_sum]
    _ ≤ ((Y : ℝ) ^ 2 * highBandKernelTailFactor U) * (2 / H) := by
      exact mul_le_mul_of_nonneg_left
        (highBand_dyadic_inverse_sum_le H hHpos J)
        (mul_nonneg (sq_nonneg (Y : ℝ)) hfactor)
    _ = (2 * ((Y : ℝ) ^ 2 / H)) * highBandKernelTailFactor U := by
      field_simp [ne_of_gt hHpos]



/-- Fractional part relative to the integer floor. -/
noncomputable def highBandFloorFraction (x : ℝ) : ℝ :=
  x - (⌊x⌋ : ℝ)

/-- Exact decomposition of a real number into its integer floor and
fractional part. -/
theorem highBand_floor_fraction_decomp (x : ℝ) :
    x = (⌊x⌋ : ℝ) + highBandFloorFraction x := by
  unfold highBandFloorFraction
  ring

/-- The floor fractional part lies in [0,1). -/
theorem highBand_floor_fraction_bounds (x : ℝ) :
    0 ≤ highBandFloorFraction x ∧ highBandFloorFraction x < 1 := by
  constructor
  · unfold highBandFloorFraction
    exact sub_nonneg.mpr (Int.floor_le x)
  · unfold highBandFloorFraction
    have hx : x < (⌊x⌋ : ℝ) + 1 := by
      exact (Int.floor_le_iff).mp
        (le_rfl : (⌊x⌋ : ℤ) ≤ ⌊x⌋)
    linarith

/-- The floor-centered left ray is exactly the alpha+n ray for
alpha = x - floor(x). -/
theorem highBand_kernel_floor_centered_left (T x : ℝ) (n : ℕ) :
    highBandKernel
      (T * (x -
        ((highBandCenteredIntEquiv (⌊x⌋) (Sum.inl n) : ℤ) : ℝ))) =
    highBandKernel (T * (highBandFloorFraction x + (n : ℝ))) :=
  highBand_kernel_centered_left T x (highBandFloorFraction x)
    (⌊x⌋) n (highBand_floor_fraction_decomp x)

/-- The floor-centered right ray is exactly the 1-alpha+n ray after
using evenness of the active kernel. -/
theorem highBand_kernel_floor_centered_right (T x : ℝ) (n : ℕ) :
    highBandKernel
      (T * (x -
        ((highBandCenteredIntEquiv (⌊x⌋) (Sum.inr n) : ℤ) : ℝ))) =
    highBandKernel (T * (1 - highBandFloorFraction x + (n : ℝ))) :=
  highBand_kernel_centered_right T x (highBandFloorFraction x)
    (⌊x⌋) n (highBand_floor_fraction_decomp x)

/-- The two-sided active-kernel tail estimate specialized to the actual
floor decomposition of an arbitrary real center x. -/
theorem highBand_kernel_floor_lattice_tail_le (U T x : ℝ)
    (hU : 0 ≤ U) (hT : 1 ≤ T) :
    (∑' n : ℕ,
      if U ≤ T * (highBandFloorFraction x + (n : ℝ)) then
        |highBandKernel (T * (highBandFloorFraction x + (n : ℝ)))|
      else 0) +
    (∑' n : ℕ,
      if U ≤ T * (1 - highBandFloorFraction x + (n : ℝ)) then
        |highBandKernel (T * (1 - highBandFloorFraction x + (n : ℝ)))|
      else 0) ≤
      2 * ((3 / 5) * 2 ^ 20) *
        Real.exp (-((2 / Real.sqrt 6) * Real.sqrt (U / 2))) *
        highBandSqrtExpConstant (2 / Real.sqrt 6) := by
  obtain ⟨hα0, hα1⟩ := highBand_floor_fraction_bounds x
  exact highBand_kernel_two_sided_lattice_tail_le U T
    (highBandFloorFraction x) hU hT hα0 (le_of_lt hα1)



/-- Absolute convergence of an active-kernel ray whose unscaled offset
is nonnegative. This supplies the unconditional summability needed for
the later changes of integer-lattice indexing. -/
theorem highBand_kernel_nonneg_ray_summable (T beta : ℝ)
    (hT : 1 ≤ T) (hbeta : 0 ≤ beta) :
    Summable (fun n : ℕ =>
      highBandKernel (T * (beta + (n : ℝ)))) := by
  let c : ℝ := 2 / Real.sqrt 6
  let C : ℝ := (3 / 5) * 2 ^ 20
  have hc : 0 < c := by positivity
  have hV : 0 ≤ T * beta := mul_nonneg (le_trans (by norm_num) hT) hbeta
  have hmodel : Summable (fun n : ℕ =>
      Real.exp (-(c * Real.sqrt (T * beta + T * (n : ℝ))))) :=
    highBand_shifted_exp_summable c (T * beta) T hc hV hT
  have hmajorant : Summable (fun n : ℕ =>
      C * Real.exp (-(c * Real.sqrt (T * beta + T * (n : ℝ))))) :=
    hmodel.mul_left C
  apply Summable.of_norm_bounded hmajorant
  intro n
  rw [Real.norm_eq_abs]
  have harg : 0 ≤ T * (beta + (n : ℝ)) :=
    mul_nonneg (le_trans (by norm_num) hT)
      (add_nonneg hbeta (Nat.cast_nonneg n))
  have hargEq :
      T * (beta + (n : ℝ)) = T * beta + T * (n : ℝ) := by ring
  have hk := highBandKernel_abs_le_exp (T * (beta + (n : ℝ)))
  rw [abs_of_nonneg harg] at hk
  simpa [c, C, hargEq] using hk

/-- Both floor-centered rays are absolutely summable. -/
theorem highBand_kernel_floor_centered_rays_summable (T x : ℝ)
    (hT : 1 ≤ T) :
    Summable (fun n : ℕ =>
      highBandKernel (T * (highBandFloorFraction x + (n : ℝ)))) ∧
    Summable (fun n : ℕ =>
      highBandKernel (T * (1 - highBandFloorFraction x + (n : ℝ)))) := by
  obtain ⟨hα0, hα1⟩ := highBand_floor_fraction_bounds x
  constructor
  · exact highBand_kernel_nonneg_ray_summable T
      (highBandFloorFraction x) hT hα0
  · exact highBand_kernel_nonneg_ray_summable T
      (1 - highBandFloorFraction x) hT (by linarith)



/-- The full integer-lattice kernel series is the sum of the two
floor-centered rays. Absolute summability of the rays makes this an
unconditional reindexing over all integers. -/
theorem highBand_kernel_floor_lattice_hasSum (T x : ℝ)
    (hT : 1 ≤ T) :
    HasSum
      (fun b : ℤ => highBandKernel (T * (x - (b : ℝ))))
      ((∑' n : ℕ,
          highBandKernel (T * (highBandFloorFraction x + (n : ℝ)))) +
       (∑' n : ℕ,
          highBandKernel (T * (1 - highBandFloorFraction x + (n : ℝ))))) := by
  obtain ⟨hα0, hα1⟩ := highBand_floor_fraction_bounds x
  have hleft := highBand_kernel_nonneg_ray_summable T
    (highBandFloorFraction x) hT hα0
  have hright := highBand_kernel_nonneg_ray_summable T
    (1 - highBandFloorFraction x) hT (by linarith)
  let E := highBandCenteredIntEquiv (⌊x⌋)
  let F : ℤ → ℝ := fun b => highBandKernel (T * (x - (b : ℝ)))
  let gL : ℕ → ℝ := fun n =>
    highBandKernel (T * (highBandFloorFraction x + (n : ℝ)))
  let gR : ℕ → ℝ := fun n =>
    highBandKernel (T * (1 - highBandFloorFraction x + (n : ℝ)))
  have hpair : HasSum (Sum.elim gL gR) ((∑' n, gL n) + (∑' n, gR n)) :=
    hleft.hasSum.sum hright.hasSum
  have hcomp : F ∘ E = Sum.elim gL gR := by
    funext s
    cases s with
    | inl n =>
        dsimp [F, E, gL, Function.comp_def]
        exact highBand_kernel_floor_centered_left T x n
    | inr n =>
        dsimp [F, E, gR, Function.comp_def]
        exact highBand_kernel_floor_centered_right T x n
  have hfull : HasSum F ((∑' n, gL n) + (∑' n, gR n)) := by
    apply E.hasSum_iff.mp
    rw [hcomp]
    exact hpair
  simpa [F, gL, gR] using hfull



/-- The nonzero integer translates in the Poisson formula are the two
origin-centered rays. The full-lattice HasSum supplies the summability needed
to remove the zero translate and reindex the remaining terms. -/
theorem highBand_kernel_poisson_pair_hasSum (T x : ℝ) (hT : 1 ≤ T) :
    HasSum
      (fun k : ℕ =>
        highBandKernel (T * (x + ((k : ℝ) + 1))) +
        highBandKernel (T * (x - ((k : ℝ) + 1))))
      ((∑' b : ℤ, highBandKernel (T * (x - (b : ℝ)))) -
        highBandKernel (T * x)) := by
  let F : ℤ → ℝ := fun b => highBandKernel (T * (x - (b : ℝ)))
  let E0 := highBandCenteredIntEquiv (0 : ℤ)
  let gL0 : ℕ → ℝ := fun n => F (-(n : ℤ))
  let gR0 : ℕ → ℝ := fun n => F ((n : ℤ) + 1)
  let gneg : ℕ → ℝ := fun n => F (-((n : ℤ) + 1))
  let gpos : ℕ → ℝ := fun n => F ((n : ℤ) + 1)
  let latticeSum : ℝ := ∑' b : ℤ, F b
  have hF : Summable F :=
    (highBand_kernel_floor_lattice_hasSum T x hT).summable
  have hfull : HasSum F latticeSum := hF.hasSum
  have hleft0 : Summable gL0 := by
    change Summable (F ∘ fun n : ℕ => -(n : ℤ))
    apply hF.comp_injective
    intro m n hmn
    have hmn' : -(m : ℤ) = -(n : ℤ) := hmn
    have hcast : (m : ℤ) = (n : ℤ) := by omega
    exact_mod_cast hcast
  have hright0 : Summable gR0 := by
    change Summable (F ∘ fun n : ℕ => (n : ℤ) + 1)
    apply hF.comp_injective
    intro m n hmn
    have hmn' : (m : ℤ) + 1 = (n : ℤ) + 1 := hmn
    have hcast : (m : ℤ) = (n : ℤ) := by omega
    exact_mod_cast hcast
  have hE0left (n : ℕ) : E0 (Sum.inl n) = -(n : ℤ) := by
    show highBandCenteredIntEquiv (0 : ℤ) (Sum.inl n) = -(n : ℤ)
    rw [highBandCenteredIntEquiv_inl] <;> ring
  have hE0right (n : ℕ) : E0 (Sum.inr n) = (n : ℤ) + 1 := by
    show highBandCenteredIntEquiv (0 : ℤ) (Sum.inr n) = (n : ℤ) + 1
    rw [highBandCenteredIntEquiv_inr] <;> ring
  have hcomp : F ∘ E0 = Sum.elim gL0 gR0 := by
    funext s
    cases s with
    | inl n =>
        change F (E0 (Sum.inl n)) = gL0 n
        rw [hE0left]
    | inr n =>
        change F (E0 (Sum.inr n)) = gR0 n
        rw [hE0right]
  have hfull0 : HasSum (Sum.elim gL0 gR0) latticeSum := by
    have h : HasSum (F ∘ E0) latticeSum := E0.hasSum_iff.mpr hfull
    rw [hcomp] at h
    exact h
  have hparts : latticeSum =
      (∑' n : ℕ, gL0 n) + (∑' n : ℕ, gR0 n) :=
    hfull0.unique (hleft0.hasSum.sum hright0.hasSum)
  have hleftSplit := hleft0.tsum_eq_add_tsum_ite 0
  have hleftTail :
      (∑' n : ℕ, ite (n = 0) 0 (gL0 n)) =
        ∑' n : ℕ, F (-((n : ℤ) + 1)) := by
    calc
      (∑' n : ℕ, ite (n = 0) 0 (gL0 n)) =
          ∑' n : ℕ, if 1 ≤ n then gL0 n else 0 := by
        congr 1
        funext n
        by_cases hn : n = 0
        · simp [hn]
        · have hpos : 1 ≤ n := by omega
          simp [hn, hpos]
      _ = ∑' n : ℕ, gL0 (1 + n) :=
        tsum_nat_tail_shift 1 gL0
      _ = ∑' n : ℕ, F (-((n : ℤ) + 1)) := by
        congr 1
        funext n
        simp only [gL0]
        congr 1
        push_cast
        ring
  have hvalue :
      latticeSum = F 0 +
        ((∑' n : ℕ, F (-((n : ℤ) + 1))) +
         (∑' n : ℕ, F ((n : ℤ) + 1))) := by
    calc
      latticeSum =
          (∑' n : ℕ, gL0 n) + (∑' n : ℕ, gR0 n) := hparts
      _ = (F 0 + ∑' n : ℕ, F (-((n : ℤ) + 1))) +
            ∑' n : ℕ, F ((n : ℤ) + 1) := by
        rw [hleftSplit, hleftTail]
        simp [gL0, gR0]
      _ = F 0 +
        ((∑' n : ℕ, F (-((n : ℤ) + 1))) +
         (∑' n : ℕ, F ((n : ℤ) + 1))) := add_assoc _ _ _
  have hneg : Summable gneg := by
    change Summable (F ∘ fun n : ℕ => -((n : ℤ) + 1))
    apply hF.comp_injective
    intro m n hmn
    have hmn' : -((m : ℤ) + 1) = -((n : ℤ) + 1) := hmn
    have hcast : (m : ℤ) = (n : ℤ) := by omega
    exact_mod_cast hcast
  have hpos : Summable gpos := by
    change Summable (F ∘ fun n : ℕ => (n : ℤ) + 1)
    apply hF.comp_injective
    intro m n hmn
    have hmn' : (m : ℤ) + 1 = (n : ℤ) + 1 := hmn
    have hcast : (m : ℤ) = (n : ℤ) := by omega
    exact_mod_cast hcast
  have hpairValue :
      latticeSum - F 0 =
        (∑' n : ℕ, gneg n) + (∑' n : ℕ, gpos n) := by
    dsimp [gneg, gpos]
    linarith [hvalue]
  have hpair : HasSum (fun n : ℕ => gneg n + gpos n)
      ((∑' n : ℕ, gneg n) + (∑' n : ℕ, gpos n)) :=
    hneg.hasSum.add hpos.hasSum
  have hpair' : HasSum (fun n : ℕ => gneg n + gpos n)
      (latticeSum - F 0) := by
    rw [hpairValue]
    exact hpair
  have hfun :
      (fun n : ℕ => gneg n + gpos n) =
        (fun k : ℕ =>
          highBandKernel (T * (x + ((k : ℝ) + 1))) +
          highBandKernel (T * (x - ((k : ℝ) + 1)))) := by
    funext n
    have e1 : x - (((-((n : ℤ) + 1) : ℤ)) : ℝ) = x + ((n : ℝ) + 1) := by
      push_cast; ring
    have e2 : x - ((((n : ℤ) + 1 : ℤ)) : ℝ) = x - ((n : ℝ) + 1) := by
      push_cast; ring
    simp only [gneg, gpos, F]
    rw [e1, e2]
  have hF0 : F 0 = highBandKernel (T * x) := by
    simp [F]
  rw [hfun, hF0] at hpair'
  exact hpair'


/-- The actual active-band Poisson identity rewritten as a bilateral
integer-lattice sum. The lattice includes the zero-argument translate, so
the diagonal term is retained exactly once. -/
theorem poisson_highBandWeight_integer_lattice
    (T : ℝ) (hT : 1 ≤ T) (m M : ℕ)
    (hm1 : 1 ≤ m) (hmT : (m : ℝ) ≤ 2 * T / 3)
    (hMT : 2 * T ≤ (M : ℝ)) (x : ℝ) :
    (∑ n ∈ Finset.Ioc m M,
      highBandWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)) =
      T⁻¹ * (∑' b : ℤ, highBandKernel (T * (x - (b : ℝ)))) := by
  have hTpos : 0 < T := lt_of_lt_of_le (by norm_num) hT
  have hP := poisson_highBandWeight T hTpos m M hm1 hmT hMT x
  have hL := highBand_kernel_poisson_pair_hasSum T x hT
  have hL' := hL.mul_left T⁻¹
  have hfun :
      (fun k : ℕ =>
        T⁻¹ *
            (highBandKernel (T * (x + ((k : ℝ) + 1))) +
              highBandKernel (T * (x - ((k : ℝ) + 1))))) =
        (fun k : ℕ =>
          T⁻¹ * highBandKernel (T * (x + ((k : ℝ) + 1))) +
          T⁻¹ * highBandKernel (T * (x - ((k : ℝ) + 1)))) := by
    funext k
    ring
  rw [hfun] at hL'
  have hEq := hP.unique hL'
  calc
    (∑ n ∈ Finset.Ioc m M,
      highBandWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)) =
        ((∑ n ∈ Finset.Ioc m M,
          highBandWeight T (n : ℝ) * Real.cos (2 * Real.pi * (n : ℝ) * x)) -
          T⁻¹ * highBandKernel (T * x)) +
          T⁻¹ * highBandKernel (T * x) := by ring
    _ = T⁻¹ * (∑' b : ℤ,
          highBandKernel (T * (x - (b : ℝ)))) := by
      rw [hEq]
      ring



/-- Reindex the finite high-band tail from the actual scale sequence
T_j = H·2^(j+1), so the first band is j=0 at scale 2H. This removes
the extraneous j=0, T=H band from the generic geometric-series estimate. -/
theorem highBand_kernel_dyadic_column_sum_tail_from_one_le
    (Y J : ℕ) (U H : ℝ) (alpha : ℕ → ℝ)
    (hY : 1 ≤ Y) (hU : 0 ≤ U) (hH : 1 ≤ H)
    (hα0 : ∀ a ∈ Finset.Icc 1 Y, 0 ≤ alpha a)
    (hα1 : ∀ a ∈ Finset.Icc 1 Y, alpha a ≤ 1) :
    (∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc 1 Y,
        ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
          ((∑' n : ℕ,
            if U ≤ (H * (2 : ℝ) ^ (j + 1)) * (alpha a + (n : ℝ)) then
              |highBandKernel ((H * (2 : ℝ) ^ (j + 1)) * (alpha a + (n : ℝ)))|
            else 0) +
           (∑' n : ℕ,
            if U ≤ (H * (2 : ℝ) ^ (j + 1)) * (1 - alpha a + (n : ℝ)) then
              |highBandKernel ((H * (2 : ℝ) ^ (j + 1)) * (1 - alpha a + (n : ℝ)))|
            else 0))) ≤
      (((Y : ℝ) ^ 2 / H) * highBandKernelTailFactor U) := by
  have h := highBand_kernel_dyadic_column_sum_tail_le
    Y J U (2 * H) alpha hY hU (by nlinarith) hα0 hα1
  have hrewrite :
      (∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 Y,
          ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
            ((∑' n : ℕ,
              if U ≤ (H * (2 : ℝ) ^ (j + 1)) * (alpha a + (n : ℝ)) then
                |highBandKernel ((H * (2 : ℝ) ^ (j + 1)) * (alpha a + (n : ℝ)))|
              else 0) +
             (∑' n : ℕ,
              if U ≤ (H * (2 : ℝ) ^ (j + 1)) * (1 - alpha a + (n : ℝ)) then
                |highBandKernel ((H * (2 : ℝ) ^ (j + 1)) * (1 - alpha a + (n : ℝ)))|
              else 0))) =
      (∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 Y,
          ((a : ℝ) / ((2 * H) * (2 : ℝ) ^ j)) *
            ((∑' n : ℕ,
              if U ≤ ((2 * H) * (2 : ℝ) ^ j) * (alpha a + (n : ℝ)) then
                |highBandKernel (((2 * H) * (2 : ℝ) ^ j) * (alpha a + (n : ℝ)))|
              else 0) +
             (∑' n : ℕ,
              if U ≤ ((2 * H) * (2 : ℝ) ^ j) * (1 - alpha a + (n : ℝ)) then
                |highBandKernel (((2 * H) * (2 : ℝ) ^ j) * (1 - alpha a + (n : ℝ)))|
              else 0))) := by
    apply Finset.sum_congr rfl
    intro j hj
    apply Finset.sum_congr rfl
    intro a ha
    have hscale : H * (2 : ℝ) ^ (j + 1) =
        (2 * H) * (2 : ℝ) ^ j := by
      rw [pow_succ]
      ring
    rw [hscale]
  rw [hrewrite]
  calc
    (∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc 1 Y,
        ((a : ℝ) / ((2 * H) * (2 : ℝ) ^ j)) *
          ((∑' n : ℕ,
            if U ≤ ((2 * H) * (2 : ℝ) ^ j) * (alpha a + (n : ℝ)) then
              |highBandKernel (((2 * H) * (2 : ℝ) ^ j) * (alpha a + (n : ℝ)))|
            else 0) +
           (∑' n : ℕ,
            if U ≤ ((2 * H) * (2 : ℝ) ^ j) * (1 - alpha a + (n : ℝ)) then
              |highBandKernel (((2 * H) * (2 : ℝ) ^ j) * (1 - alpha a + (n : ℝ)))|
            else 0))) ≤
        (2 * ((Y : ℝ) ^ 2 / (2 * H))) * highBandKernelTailFactor U := h
    _ = ((Y : ℝ) ^ 2 / H) * highBandKernelTailFactor U := by
      have hHpos : 0 < H := lt_of_lt_of_le (by norm_num) hH
      field_simp [ne_of_gt hHpos]

/-- Fractional part of the actual spatial center N/a for a positive
integer column a. -/
noncomputable def highBandColumnFraction (N a : ℕ) : ℝ :=
  highBandFloorFraction ((N : ℝ) / (a : ℝ))

/-- The actual column fractional parts satisfy the uniform hypotheses
of the dyadic lattice-tail envelope. -/
theorem highBand_column_fraction_bounds (N Y : ℕ) :
    (∀ a ∈ Finset.Icc 1 Y, 0 ≤ highBandColumnFraction N a) ∧
    (∀ a ∈ Finset.Icc 1 Y, highBandColumnFraction N a ≤ 1) := by
  constructor
  · intro a ha
    exact (highBand_floor_fraction_bounds ((N : ℝ) / (a : ℝ))).1
  · intro a ha
    exact le_of_lt
      (highBand_floor_fraction_bounds ((N : ℝ) / (a : ℝ))).2

/-- The dyadic active-kernel tail envelope for the actual divisor columns
x=N/a, with bands T_j=H·2^(j+1). -/
theorem highBand_kernel_actual_columns_dyadic_tail_le
    (N Y J : ℕ) (U H : ℝ)
    (hY : 1 ≤ Y) (hU : 0 ≤ U) (hH : 1 ≤ H) :
    (∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc 1 Y,
        ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
          ((∑' n : ℕ,
            if U ≤ (H * (2 : ℝ) ^ (j + 1)) *
                (highBandColumnFraction N a + (n : ℝ)) then
              |highBandKernel ((H * (2 : ℝ) ^ (j + 1)) *
                (highBandColumnFraction N a + (n : ℝ)))|
            else 0) +
           (∑' n : ℕ,
            if U ≤ (H * (2 : ℝ) ^ (j + 1)) *
                (1 - highBandColumnFraction N a + (n : ℝ)) then
              |highBandKernel ((H * (2 : ℝ) ^ (j + 1)) *
                (1 - highBandColumnFraction N a + (n : ℝ)))|
            else 0))) ≤
      (((Y : ℝ) ^ 2 / H) * highBandKernelTailFactor U) := by
  obtain ⟨hα0, hα1⟩ := highBand_column_fraction_bounds N Y
  exact highBand_kernel_dyadic_column_sum_tail_from_one_le
    Y J U H (highBandColumnFraction N) hY hU hH hα0 hα1

/-- Exact real-coordinate conversion between the Poisson lattice
argument and the arithmetic displacement N-a*b. -/
theorem highBand_kernel_column_argument_eq
    (N a : ℕ) (b : ℤ) (T : ℝ) (ha : 1 ≤ a) :
    T * ((N : ℝ) / (a : ℝ) - (b : ℝ)) =
      (T / (a : ℝ)) * ((N : ℝ) - (a : ℝ) * (b : ℝ)) := by
  have ha0 : (0 : ℝ) < (a : ℝ) := by
    exact_mod_cast (Nat.lt_of_lt_of_le (by decide : 0 < 1) ha)
  field_simp [ne_of_gt ha0]

/-- The high-band Poisson identity in the arithmetic column coordinates:
the integer translate b corresponds exactly to the displacement N-a*b. -/
theorem highBand_kernel_column_poisson_identity
    (N a : ℕ) (T : ℝ) (hT : 1 ≤ T)
    (m M : ℕ) (hm1 : 1 ≤ m) (hmT : (m : ℝ) ≤ 2 * T / 3)
    (hMT : 2 * T ≤ (M : ℝ)) (ha : 1 ≤ a) :
    (a : ℝ) *
        (∑ n ∈ Finset.Ioc m M,
          highBandWeight T (n : ℝ) *
            Real.cos (2 * Real.pi * (n : ℝ) *
              ((N : ℝ) / (a : ℝ)))) =
      ((a : ℝ) / T) *
        (∑' b : ℤ,
          highBandKernel
            ((T / (a : ℝ)) * ((N : ℝ) - (a : ℝ) * (b : ℝ)))) := by
  have hP := poisson_highBandWeight_integer_lattice
    T hT m M hm1 hmT hMT ((N : ℝ) / (a : ℝ))
  have hcolumn := congrArg (fun z : ℝ => (a : ℝ) * z) hP
  have hkernel :
      (∑' b : ℤ,
        highBandKernel (T * ((N : ℝ) / (a : ℝ) - (b : ℝ)))) =
      (∑' b : ℤ,
        highBandKernel
          ((T / (a : ℝ)) * ((N : ℝ) - (a : ℝ) * (b : ℝ)))) := by
    apply tsum_congr
    intro b
    rw [highBand_kernel_column_argument_eq N a b T ha]
  rw [hkernel] at hcolumn
  calc
    (a : ℝ) *
        (∑ n ∈ Finset.Ioc m M,
          highBandWeight T (n : ℝ) *
            Real.cos (2 * Real.pi * (n : ℝ) *
              ((N : ℝ) / (a : ℝ)))) =
        (a : ℝ) *
          (T⁻¹ *
            ∑' b : ℤ,
              highBandKernel
                ((T / (a : ℝ)) * ((N : ℝ) - (a : ℝ) * (b : ℝ)))) := hcolumn
    _ = ((a : ℝ) / T) *
          ∑' b : ℤ,
            highBandKernel
              ((T / (a : ℝ)) * ((N : ℝ) - (a : ℝ) * (b : ℝ))) := by
      ring

/-- The cutoff U≤T|N/a-b| is exactly the arithmetic tail condition
aU/T≤|N-a*b| for a positive column a and positive band scale T. -/
theorem highBand_column_cutoff_iff
    (N a : ℕ) (b : ℤ) (U T : ℝ)
    (ha : 1 ≤ a) (hT : 0 < T) :
    U ≤ T * |(N : ℝ) / (a : ℝ) - (b : ℝ)| ↔
      (a : ℝ) * U / T ≤ |(N : ℝ) - (a : ℝ) * (b : ℝ)| := by
  have ha0 : (0 : ℝ) < (a : ℝ) := by
    exact_mod_cast (Nat.lt_of_lt_of_le (by decide : 0 < 1) ha
  )
  have hdist :
      |(N : ℝ) / (a : ℝ) - (b : ℝ)| =
        |(N : ℝ) - (a : ℝ) * (b : ℝ)| / (a : ℝ) := by
    rw [show (N : ℝ) / (a : ℝ) - (b : ℝ) =
      ((N : ℝ) - (a : ℝ) * (b : ℝ)) / (a : ℝ) by
        field_simp [ne_of_gt ha0]]
    rw [abs_div, abs_of_pos ha0]
  let d : ℝ := |(N : ℝ) - (a : ℝ) * (b : ℝ)|
  have hiff :
      U ≤ T * (d / (a : ℝ)) ↔ (a : ℝ) * U / T ≤ d := by
    have h1 : U ≤ T * (d / (a : ℝ)) ↔ U / T ≤ d / (a : ℝ) := by
      constructor
      · intro h
        apply (div_le_iff₀ hT).2
        simpa [mul_comm] using h
      · intro h
        have h' := (div_le_iff₀ hT).1 h
        simpa [mul_comm] using h'
    have h2 : U / T ≤ d / (a : ℝ) ↔ (U / T) * (a : ℝ) ≤ d := by
      exact le_div_iff₀ ha0
    have h3 : (U / T) * (a : ℝ) = (a : ℝ) * U / T := by
      field_simp [ne_of_gt hT]
    calc
      U ≤ T * (d / (a : ℝ)) ↔ U / T ≤ d / (a : ℝ) := h1
      _ ↔ (U / T) * (a : ℝ) ≤ d := h2
      _ ↔ (a : ℝ) * U / T ≤ d := by rw [h3]
  rw [hdist]
  simpa [d] using hiff



/-- On the left floor-centered ray, the signed distance from N/a to its
integer translate is exactly α+n. -/
theorem highBand_column_floor_left_distance
    (N a n : ℕ) :
    (N : ℝ) / (a : ℝ) -
        ((highBandCenteredIntEquiv
          (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ) =
      highBandColumnFraction N a + (n : ℝ) := by
  rw [highBandCenteredIntEquiv_inl]
  dsimp [highBandColumnFraction]
  push_cast
  linarith [highBand_floor_fraction_decomp ((N : ℝ) / (a : ℝ))]

/-- On the right floor-centered ray, the signed distance is the negative
of 1-α+n. -/
theorem highBand_column_floor_right_distance
    (N a n : ℕ) :
    (N : ℝ) / (a : ℝ) -
        ((highBandCenteredIntEquiv
          (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ) =
      -(1 - highBandColumnFraction N a + (n : ℝ)) := by
  rw [highBandCenteredIntEquiv_inr]
  dsimp [highBandColumnFraction]
  push_cast
  linarith [highBand_floor_fraction_decomp ((N : ℝ) / (a : ℝ))]

/-- Absolute distances on the two floor-centered rays are precisely the
two nonnegative offsets used by the spatial-tail estimate. -/
theorem highBand_column_floor_left_abs_distance
    (N a n : ℕ) :
    |(N : ℝ) / (a : ℝ) -
        ((highBandCenteredIntEquiv
          (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| =
      highBandColumnFraction N a + (n : ℝ) := by
  rw [highBand_column_floor_left_distance]
  exact abs_of_nonneg
    (add_nonneg
      (highBand_floor_fraction_bounds ((N : ℝ) / (a : ℝ))).1
      (Nat.cast_nonneg n))

theorem highBand_column_floor_right_abs_distance
    (N a n : ℕ) :
    |(N : ℝ) / (a : ℝ) -
        ((highBandCenteredIntEquiv
          (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| =
      1 - highBandColumnFraction N a + (n : ℝ) := by
  rw [highBand_column_floor_right_distance, abs_neg]
  exact abs_of_nonneg
    (add_nonneg
      (sub_nonneg.mpr
        (le_of_lt (highBand_floor_fraction_bounds
          ((N : ℝ) / (a : ℝ))).2))
      (Nat.cast_nonneg n))

/-- The left-ray cutoff condition is exactly the arithmetic displacement
condition aU/T ≤ |N-a*b| for its corresponding integer translate. -/
theorem highBand_column_floor_left_cutoff_iff
    (N a n : ℕ) (U T : ℝ) (ha : 1 ≤ a) (hT : 0 < T) :
    U ≤ T * (highBandColumnFraction N a + (n : ℝ)) ↔
      (a : ℝ) * U / T ≤
        |(N : ℝ) -
          (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| := by
  rw [← highBand_column_floor_left_abs_distance]
  exact highBand_column_cutoff_iff N a
    (highBandCenteredIntEquiv
      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n)) U T ha hT

/-- The right-ray cutoff condition has the same arithmetic interpretation. -/
theorem highBand_column_floor_right_cutoff_iff
    (N a n : ℕ) (U T : ℝ) (ha : 1 ≤ a) (hT : 0 < T) :
    U ≤ T * (1 - highBandColumnFraction N a + (n : ℝ)) ↔
      (a : ℝ) * U / T ≤
        |(N : ℝ) -
          (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| := by
  rw [← highBand_column_floor_right_abs_distance]
  exact highBand_column_cutoff_iff N a
    (highBandCenteredIntEquiv
      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n)) U T ha hT

/-- The active-kernel values on the two centered rays are the actual
arithmetic kernel values κ((T/a)(N-a*b)). -/
theorem highBand_column_floor_left_kernel_eq
    (N a n : ℕ) (T : ℝ) (ha : 1 ≤ a) :
    highBandKernel
        (T * (highBandColumnFraction N a + (n : ℝ))) =
      highBandKernel
        ((T / (a : ℝ)) *
          ((N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ))) := by
  calc
    highBandKernel (T * (highBandColumnFraction N a + (n : ℝ))) =
        highBandKernel
          (T * ((N : ℝ) / (a : ℝ) -
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ))) := by
          rw [highBand_column_floor_left_distance]
    _ = highBandKernel
          ((T / (a : ℝ)) *
            ((N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ))) := by
          rw [highBand_kernel_column_argument_eq N a
            (highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n)) T ha]

theorem highBand_column_floor_right_kernel_eq
    (N a n : ℕ) (T : ℝ) (ha : 1 ≤ a) :
    highBandKernel
        (T * (1 - highBandColumnFraction N a + (n : ℝ))) =
      highBandKernel
        ((T / (a : ℝ)) *
          ((N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ))) := by
  calc
    highBandKernel (T * (1 - highBandColumnFraction N a + (n : ℝ))) =
        highBandKernel
          (T * ((N : ℝ) / (a : ℝ) -
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ))) := by
          rw [highBand_column_floor_right_distance]
          rw [mul_neg, highBandKernel_neg]
    _ = highBandKernel
          ((T / (a : ℝ)) *
            ((N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ))) := by
          rw [highBand_kernel_column_argument_eq N a
            (highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n)) T ha]


/-- A left floor-ray summand is exactly its arithmetic displacement
summand, including the cutoff indicator. The case split keeps the
proposition-dependent Decidable instances stable. -/
theorem highBand_column_floor_left_tail_term_eq
    (N a n : ℕ) (U T : ℝ) (ha : 1 ≤ a) (hT : 0 < T) :
    (if U ≤ T * (highBandColumnFraction N a + (n : ℝ)) then
      |highBandKernel (T * (highBandColumnFraction N a + (n : ℝ)))| else 0) =
    (if (a : ℝ) * U / T ≤
        |(N : ℝ) - (a : ℝ) *
          ((highBandCenteredIntEquiv
            (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
      |highBandKernel
        ((T / (a : ℝ)) *
          ((N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))| else 0) := by
  by_cases hcut : U ≤ T * (highBandColumnFraction N a + (n : ℝ))
  · have hcut' :=
      (highBand_column_floor_left_cutoff_iff N a n U T ha hT).mp hcut
    simp only [if_pos hcut, if_pos hcut',
      highBand_column_floor_left_kernel_eq N a n T ha]
  · have hcut' :
        ¬ ((a : ℝ) * U / T ≤
          |(N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)|) := by
      intro hh
      exact hcut
        ((highBand_column_floor_left_cutoff_iff N a n U T ha hT).mpr hh)
    simp only [if_neg hcut, if_neg hcut']

/-- The right floor-ray summand is exactly its arithmetic displacement
summand, including the cutoff indicator. -/
theorem highBand_column_floor_right_tail_term_eq
    (N a n : ℕ) (U T : ℝ) (ha : 1 ≤ a) (hT : 0 < T) :
    (if U ≤ T * (1 - highBandColumnFraction N a + (n : ℝ)) then
      |highBandKernel (T * (1 - highBandColumnFraction N a + (n : ℝ)))| else 0) =
    (if (a : ℝ) * U / T ≤
        |(N : ℝ) - (a : ℝ) *
          ((highBandCenteredIntEquiv
            (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
      |highBandKernel
        ((T / (a : ℝ)) *
          ((N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))| else 0) := by
  by_cases hcut : U ≤ T * (1 - highBandColumnFraction N a + (n : ℝ))
  · have hcut' :=
      (highBand_column_floor_right_cutoff_iff N a n U T ha hT).mp hcut
    simp only [if_pos hcut, if_pos hcut',
      highBand_column_floor_right_kernel_eq N a n T ha]
  · have hcut' :
        ¬ ((a : ℝ) * U / T ≤
          |(N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)|) := by
      intro hh
      exact hcut
        ((highBand_column_floor_right_cutoff_iff N a n U T ha hT).mpr hh)
    simp only [if_neg hcut, if_neg hcut']



/-- For every high band T≥H and column a≤Y, the local divisor-space
cutoff aU/T is bounded by the common spatial radius YU/H. -/
theorem highBand_column_common_radius_le
    (a Y : ℕ) (U H T : ℝ)
    (haY : a ≤ Y) (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T) :
    (a : ℝ) * U / T ≤ (Y : ℝ) * U / H := by
  have haR : (a : ℝ) ≤ (Y : ℝ) := by exact_mod_cast haY
  have hAU : (a : ℝ) * U ≤ (Y : ℝ) * U :=
    mul_le_mul_of_nonneg_right haR hU
  have hYU : 0 ≤ (Y : ℝ) * U :=
    mul_nonneg (Nat.cast_nonneg Y) hU
  have hmul : (Y : ℝ) * U ≤ ((Y : ℝ) * U * T) / H := by
    apply (le_div_iff₀ hH).2
    exact mul_le_mul_of_nonneg_left hHT hYU
  have hbound : (a : ℝ) * U ≤ ((Y : ℝ) * U * T) / H :=
    hAU.trans hmul
  have hratio : ((Y : ℝ) * U * T) / H =
      ((Y : ℝ) * U / H) * T := by
    field_simp [ne_of_gt hH]
  have hbound' : (a : ℝ) * U ≤ ((Y : ℝ) * U / H) * T := by
    rw [← hratio]
    exact hbound
  exact (div_le_iff₀ (by linarith : 0 < T)).2 hbound'

/-- Every retained interior translate for a column a≤Y lies in the
common real window |N-ab|<YU/H, uniformly over all high bands T≥H. -/
theorem highBand_column_interior_common_window_bound
    (N a Y : ℕ) (b : ℤ) (U H T : ℝ)
    (haY : a ≤ Y) (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hinterior :
      |(N : ℝ) - (a : ℝ) * (b : ℝ)| < (a : ℝ) * U / T) :
    |(N : ℝ) - (a : ℝ) * (b : ℝ)| < (Y : ℝ) * U / H := by
  exact lt_of_lt_of_le hinterior
    (highBand_column_common_radius_le a Y U H T haY hU hH hHT)

/-- If the common window radius is smaller than N, an interior translate
must have b>0. This is the positivity step needed before factoring m=a*b. -/
theorem highBand_column_interior_translate_pos
    (N a Y : ℕ) (b : ℤ) (U H T : ℝ)
    (haY : a ≤ Y) (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ))
    (hinterior :
      |(N : ℝ) - (a : ℝ) * (b : ℝ)| < (a : ℝ) * U / T) :
    0 < b := by
  by_contra hb
  have hb0 : (b : ℝ) ≤ 0 := by exact_mod_cast (le_of_not_gt hb)
  have hprod : (a : ℝ) * (b : ℝ) ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg a) hb0
  have hdiff : 0 ≤ (N : ℝ) - (a : ℝ) * (b : ℝ) := by
    have hN : 0 ≤ (N : ℝ) := Nat.cast_nonneg N
    linarith
  have hNabs :
      (N : ℝ) ≤ |(N : ℝ) - (a : ℝ) * (b : ℝ)| := by
    rw [abs_of_nonneg hdiff]
    linarith
  have hcommon := highBand_column_interior_common_window_bound
    N a Y b U H T haY hU hH hHT hinterior
  linarith



/-- Every high-band interior divisor translate with b>0 is an ordinary
positive product in the existing finite CorrWindow. -/
theorem highBand_column_interior_mem_corrWindow
    (N a Y : ℕ) (b : ℤ) (U H T : ℝ)
    (ha : 1 ≤ a) (haY : a ≤ Y)
    (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ))
    (hinterior :
      |(N : ℝ) - (a : ℝ) * (b : ℝ)| < (a : ℝ) * U / T) :
    a * b.toNat ∈ window (N : ℝ) ((Y : ℝ) * U / H) := by
  have hbpos := highBand_column_interior_translate_pos
    N a Y b U H T haY hU hH hHT hwindow hinterior
  have hbcast : (b.toNat : ℤ) = b :=
    Int.toNat_of_nonneg (le_of_lt hbpos)
  have hbNatPos : 0 < b.toNat := by
    have h : (0 : ℤ) < (b.toNat : ℤ) := hbcast ▸ hbpos
    exact_mod_cast h
  have hcast : ((a * b.toNat : ℕ) : ℝ) =
      (a : ℝ) * (b : ℝ) := by
    rw [Nat.cast_mul]
    exact congrArg (fun z : ℝ => (a : ℝ) * z)
      (by exact_mod_cast hbcast)
  have hcommon := highBand_column_interior_common_window_bound
    N a Y b U H T haY hU hH hHT hinterior
  have hnearNat :
      |(N : ℝ) - ((a * b.toNat : ℕ) : ℝ)| <
        (Y : ℝ) * U / H := by
    simpa [hcast] using hcommon
  have hbase :
      (a, b.toNat) ∈
        Finset.Icc 1 Y ×ˢ Finset.Icc 1 b.toNat := by
    rw [Finset.mem_product]
    constructor
    · exact Finset.mem_Icc.mpr ⟨ha, haY⟩
    · exact Finset.mem_Icc.mpr ⟨by omega, le_rfl⟩
  have hpair :
      (a, b.toNat) ∈
        (Finset.Icc 1 Y ×ˢ Finset.Icc 1 b.toNat).filter
          (fun p =>
            |(N : ℝ) - ((p.1 * p.2 : ℕ) : ℝ)| <
              (Y : ℝ) * U / H) := by
    rw [Finset.mem_filter]
    exact ⟨hbase, by simpa using hnearNat⟩
  exact prod_mem_window (N : ℝ) ((Y : ℝ) * U / H)
    Y b.toNat (a, b.toNat) hpair



/-- The common high-band factorization call set: one natural integer per
product-window location, independent of the number of divisor pairs or bands. -/
noncomputable def highBandFactorizationCalls
    (N Y : ℕ) (U H : ℝ) : Finset ℕ :=
  window (N : ℝ) ((Y : ℝ) * U / H)

/-- The exact high-band pair set used by the once-per-product factorization
scheme, with a finite row range large enough to contain every interior b. -/
noncomputable def highBandFactorizationPairSet
    (N Y : ℕ) (U H : ℝ) : Finset (ℕ × ℕ) :=
  windowPairSet (N : ℝ) ((Y : ℝ) * U / H) Y
    (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1)

/-- Every high-band interior pair, from any band T≥H, is represented in the
finite pair set whose products are grouped by CorrWindow. -/
theorem highBand_column_interior_mem_factorizationPairSet
    (N a Y : ℕ) (b : ℤ) (U H T : ℝ)
    (ha : 1 ≤ a) (haY : a ≤ Y)
    (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ))
    (hinterior :
      |(N : ℝ) - (a : ℝ) * (b : ℝ)| < (a : ℝ) * U / T) :
    (a, b.toNat) ∈ highBandFactorizationPairSet N Y U H := by
  have hbpos := highBand_column_interior_translate_pos
    N a Y b U H T haY hU hH hHT hwindow hinterior
  have hbcast : (b.toNat : ℤ) = b :=
    Int.toNat_of_nonneg (le_of_lt hbpos)
  have hbNatPos : 0 < b.toNat := by
    have h : (0 : ℤ) < (b.toNat : ℤ) := hbcast ▸ hbpos
    exact_mod_cast h
  have hprodMem : a * b.toNat ∈ highBandFactorizationCalls N Y U H :=
    highBand_column_interior_mem_corrWindow N a Y b U H T
      ha haY hU hH hHT hwindow hinterior
  have hprodRange :
      a * b.toNat <
        ⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1 := by
    have h := hprodMem
    unfold highBandFactorizationCalls window at h
    rcases Finset.mem_filter.mp h with ⟨hrange, _⟩
    exact Finset.mem_range.mp hrange
  have hbLeProd : b.toNat ≤ a * b.toNat :=
    Nat.le_mul_of_pos_left _ (by omega : 0 < a)
  have hbUpper :
      b.toNat ≤ ⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1 := by
    omega
  have hbase :
      (a, b.toNat) ∈
        Finset.Icc 1 Y ×ˢ
          Finset.Icc 1 (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1) := by
    rw [Finset.mem_product]
    exact ⟨Finset.mem_Icc.mpr ⟨ha, haY⟩,
      Finset.mem_Icc.mpr ⟨hbNatPos, hbUpper⟩⟩
  have hnear := mem_window hprodMem
  unfold highBandFactorizationPairSet windowPairSet
  rw [Finset.mem_filter]
  exact ⟨hbase, by simpa using hnear⟩


/-- Every term in the finite left-ray prefix lies in the common
once-per-product factorization pair set. -/
theorem highBand_column_floor_left_prefix_mem_factorizationPairSet
    (N a Y n : ℕ) (U H T : ℝ)
    (ha : 1 ≤ a) (haY : a ≤ Y)
    (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ))
    (hn : n < ⌈U / T - highBandColumnFraction N a⌉₊) :
    (a, (highBandCenteredIntEquiv
      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n)).toNat) ∈
        highBandFactorizationPairSet N Y U H := by
  have hTpos : 0 < T := lt_of_lt_of_le hH hHT
  have hnotcut :
      ¬ U ≤ T * (highBandColumnFraction N a + (n : ℝ)) := by
    intro hcut
    have hn0 := (highBand_lattice_ray_cutoff_iff U T
      (highBandColumnFraction N a) hTpos n).mp hcut
    omega
  have hlocal :
      |(N : ℝ) - (a : ℝ) *
          ((highBandCenteredIntEquiv
            (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| <
        (a : ℝ) * U / T := by
    have hnot :
        ¬ (a : ℝ) * U / T ≤
          |(N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| := by
      intro hle
      exact hnotcut
        ((highBand_column_floor_left_cutoff_iff
          N a n U T ha hTpos).2 hle)
    exact lt_of_not_ge hnot
  exact highBand_column_interior_mem_factorizationPairSet
    N a Y
    (highBandCenteredIntEquiv
      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n))
    U H T ha haY hU hH hHT hwindow hlocal

/-- Every term in the finite right-ray prefix lies in the common
once-per-product factorization pair set. -/
theorem highBand_column_floor_right_prefix_mem_factorizationPairSet
    (N a Y n : ℕ) (U H T : ℝ)
    (ha : 1 ≤ a) (haY : a ≤ Y)
    (hU : 0 ≤ U) (hH : 0 < H) (hHT : H ≤ T)
    (hwindow : (Y : ℝ) * U / H < (N : ℝ))
    (hn : n < ⌈U / T - (1 - highBandColumnFraction N a)⌉₊) :
    (a, (highBandCenteredIntEquiv
      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n)).toNat) ∈
        highBandFactorizationPairSet N Y U H := by
  have hTpos : 0 < T := lt_of_lt_of_le hH hHT
  have hnotcut :
      ¬ U ≤ T * (1 - highBandColumnFraction N a + (n : ℝ)) := by
    intro hcut
    have hn0 := (highBand_lattice_ray_cutoff_iff U T
      (1 - highBandColumnFraction N a) hTpos n).mp hcut
    omega
  have hlocal :
      |(N : ℝ) - (a : ℝ) *
          ((highBandCenteredIntEquiv
            (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| <
        (a : ℝ) * U / T := by
    have hnot :
        ¬ (a : ℝ) * U / T ≤
          |(N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| := by
      intro hle
      exact hnotcut
        ((highBand_column_floor_right_cutoff_iff
          N a n U T ha hTpos).2 hle)
    exact lt_of_not_ge hnot
  exact highBand_column_interior_mem_factorizationPairSet
    N a Y
    (highBandCenteredIntEquiv
      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n))
    U H T ha haY hU hH hHT hwindow hlocal

/-- The distinct high-band interior products are a subset of the once-per-
product factorization call set. -/
theorem highBandFactorizationPairSet_products_subset_calls
    (N Y : ℕ) (U H : ℝ) :
    (windowProductSet (N : ℝ) ((Y : ℝ) * U / H) Y
      (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1)) ⊆
      highBandFactorizationCalls N Y U H := by
  unfold highBandFactorizationCalls
  exact windowProductSet_subset _ _ _ _

/-- The factorization call count is bounded by the number of integers in
the common window, hence by 2YU/H+1. -/
theorem highBandFactorizationCalls_card_le
    (N Y : ℕ) (U H : ℝ) (hU : 0 ≤ U) (hH : 0 < H) :
    ((highBandFactorizationCalls N Y U H).card : ℝ) ≤
      2 * ((Y : ℝ) * U / H) + 1 := by
  unfold highBandFactorizationCalls
  exact factorization_window_card_le (N : ℝ) ((Y : ℝ) * U / H)
    (Nat.cast_nonneg N) (div_nonneg (mul_nonneg (Nat.cast_nonneg Y) hU) hH.le)

/-- The number of distinct products represented by the high-band interior
pair set has the same O(YU/H) factorization-call bound. -/
theorem highBandFactorizationProducts_card_le
    (N Y : ℕ) (U H : ℝ) (hU : 0 ≤ U) (hH : 0 < H) :
    ((windowProductSet (N : ℝ) ((Y : ℝ) * U / H) Y
      (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1)).card : ℝ) ≤
      2 * ((Y : ℝ) * U / H) + 1 := by
  exact (Nat.cast_le.mpr
    (windowProductSet_card_le (N : ℝ) ((Y : ℝ) * U / H) Y
      (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1))).trans
    (factorization_window_card_le (N : ℝ) ((Y : ℝ) * U / H)
      (Nat.cast_nonneg N)
      (div_nonneg (mul_nonneg (Nat.cast_nonneg Y) hU) hH.le))


/-- The high-band factorization pair set is grouped by product with exact
fiber size dYX, so after one factorization of each window integer all
eligible (a,b) pairs are recovered by divisor enumeration. -/
theorem highBandFactorizationPairSet_card_eq_sum_dYX
    (N Y : ℕ) (U H : ℝ) :
    (highBandFactorizationPairSet N Y U H).card =
      ∑ m ∈ highBandFactorizationCalls N Y U H,
        dYX Y
          (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1) m := by
  unfold highBandFactorizationPairSet highBandFactorizationCalls
  exact windowPairSet_card_eq_sum_dYX (N : ℝ) ((Y : ℝ) * U / H) Y
    (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1)

/-- The high-band factorization call set has the standard exact 2L+1
window cardinality bound. -/
theorem highBandFactorizationCalls_card_le_radius
    (N Y : ℕ) (U H : ℝ) (hU : 0 ≤ U) (hH : 0 < H) :
    ((highBandFactorizationCalls N Y U H).card : ℝ) ≤
      2 * ((Y : ℝ) * U / H) + 1 :=
  highBandFactorizationCalls_card_le N Y U H hU hH



/-- The central integer m=N belongs to the common high-band
factorization window whenever the spatial radius is positive. Since the
call set is a Finset, this central contribution is requested exactly once. -/
theorem highBand_central_integer_mem_factorizationCalls
    (N Y : ℕ) (U H : ℝ)
    (hL : 0 < (Y : ℝ) * U / H) :
    N ∈ highBandFactorizationCalls N Y U H := by
  have hNfloor :
      N ≤ ⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ :=
    Nat.le_floor (by linarith)
  unfold highBandFactorizationCalls window
  rw [Finset.mem_filter, Finset.mem_range]
  constructor
  · exact Nat.lt_succ_of_le hNfloor
  · simpa using hL



/-- Every positive divisor pair (a,b) with ab=N and a≤Y belongs to the
same high-band factorization pair set. Thus the central diagonal is in the
N-fiber of dYX and is not a separate factorization pass. -/
theorem highBand_central_divisor_pair_mem_factorizationPairSet
    (N Y a b : ℕ) (U H : ℝ)
    (ha : 1 ≤ a) (haY : a ≤ Y) (hb : 1 ≤ b)
    (hab : a * b = N) (hL : 0 < (Y : ℝ) * U / H) :
    (a, b) ∈ highBandFactorizationPairSet N Y U H := by
  have hbLe : b ≤ N := by
    rw [← hab]
    exact Nat.le_mul_of_pos_left b (by omega : 0 < a)
  have hNfloor :
      N ≤ ⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ :=
    Nat.le_floor (by linarith)
  have hbUpper :
      b ≤ ⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1 :=
    le_trans hbLe (by omega)
  have hbase :
      (a, b) ∈
        Finset.Icc 1 Y ×ˢ
          Finset.Icc 1 (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1) := by
    rw [Finset.mem_product]
    exact ⟨Finset.mem_Icc.mpr ⟨ha, haY⟩,
      Finset.mem_Icc.mpr ⟨hb, hbUpper⟩⟩
  unfold highBandFactorizationPairSet windowPairSet
  rw [Finset.mem_filter]
  exact ⟨hbase, by simp [hab, hL]⟩

/-- The central product N is in the distinct-product image of the high-band
factorization pair set whenever it has a positive divisor pair with a≤Y. -/
theorem highBand_central_product_mem_windowProductSet
    (N Y a b : ℕ) (U H : ℝ)
    (ha : 1 ≤ a) (haY : a ≤ Y) (hb : 1 ≤ b)
    (hab : a * b = N) (hL : 0 < (Y : ℝ) * U / H) :
    N ∈ windowProductSet (N : ℝ) ((Y : ℝ) * U / H) Y
      (⌊(N : ℝ) + (Y : ℝ) * U / H⌋₊ + 1) := by
  refine Finset.mem_image.mpr ⟨(a, b),
    highBand_central_divisor_pair_mem_factorizationPairSet
      N Y a b U H ha haY hb hab hL, ?_⟩
  exact hab



/-- Arithmetic-coordinate form of the two-sided spatial tail for the
actual column x=N/a. The two rays are indexed by their exact integer
translates, and both the cutoff and kernel arguments are expressed using
the same displacement N-a*b as the interior factorization window. -/
theorem highBand_column_arithmetic_lattice_tail_le
    (N a : ℕ) (U T : ℝ) (ha : 1 ≤ a)
    (hU : 0 ≤ U) (hT : 1 ≤ T) :
    (∑' n : ℕ,
      if (a : ℝ) * U / T ≤
          |(N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
        |highBandKernel
          ((T / (a : ℝ)) *
            ((N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))|
      else 0) +
    (∑' n : ℕ,
      if (a : ℝ) * U / T ≤
          |(N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
        |highBandKernel
          ((T / (a : ℝ)) *
            ((N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))|
      else 0) ≤
      2 * ((3 / 5) * 2 ^ 20) *
        Real.exp (-((2 / Real.sqrt 6) * Real.sqrt (U / 2))) *
        highBandSqrtExpConstant (2 / Real.sqrt 6) := by
  have hTpos : 0 < T := lt_of_lt_of_le (by norm_num) hT
  have htail := highBand_kernel_floor_lattice_tail_le
    U T ((N : ℝ) / (a : ℝ)) hU hT
  have hleft :
      (∑' n : ℕ,
        if U ≤ T * (highBandColumnFraction N a + (n : ℝ)) then
          |highBandKernel (T * (highBandColumnFraction N a + (n : ℝ)))|
        else 0) =
      (∑' n : ℕ,
        if (a : ℝ) * U / T ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
          |highBandKernel
            ((T / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))|
        else 0) := by
    apply tsum_congr
    intro n
    exact highBand_column_floor_left_tail_term_eq N a n U T ha hTpos
  have hright :
      (∑' n : ℕ,
        if U ≤ T * (1 - highBandColumnFraction N a + (n : ℝ)) then
          |highBandKernel (T * (1 - highBandColumnFraction N a + (n : ℝ)))|
        else 0) =
      (∑' n : ℕ,
        if (a : ℝ) * U / T ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
          |highBandKernel
            ((T / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))|
        else 0) := by
    apply tsum_congr
    intro n
    exact highBand_column_floor_right_tail_term_eq N a n U T ha hTpos
  have htail' :
      (∑' n : ℕ,
        if U ≤ T * (highBandColumnFraction N a + (n : ℝ)) then
          |highBandKernel (T * (highBandColumnFraction N a + (n : ℝ)))|
        else 0) +
      (∑' n : ℕ,
        if U ≤ T * (1 - highBandColumnFraction N a + (n : ℝ)) then
          |highBandKernel (T * (1 - highBandColumnFraction N a + (n : ℝ)))|
        else 0) ≤
      2 * ((3 / 5) * 2 ^ 20) *
        Real.exp (-((2 / Real.sqrt 6) * Real.sqrt (U / 2))) *
        highBandSqrtExpConstant (2 / Real.sqrt 6) := by
    exact highBand_kernel_two_sided_lattice_tail_le U T
      (highBandColumnFraction N a) hU hT
      (highBand_floor_fraction_bounds ((N : ℝ) / (a : ℝ))).1
      (le_of_lt
        (highBand_floor_fraction_bounds ((N : ℝ) / (a : ℝ))).2)
  rw [hleft, hright] at htail'
  exact htail'



/-- Equality of the left floor-centered tail ray with its arithmetic
integer-translate series. -/
theorem highBand_column_floor_left_tail_tsum_eq
    (N a : ℕ) (U T : ℝ) (ha : 1 ≤ a) (hT : 0 < T) :
    (∑' n : ℕ,
      if U ≤ T * (highBandColumnFraction N a + (n : ℝ)) then
        |highBandKernel (T * (highBandColumnFraction N a + (n : ℝ)))|
      else 0) =
    (∑' n : ℕ,
      if (a : ℝ) * U / T ≤
          |(N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
        |highBandKernel
          ((T / (a : ℝ)) *
            ((N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))|
      else 0) := by
  apply tsum_congr
  intro n
  exact highBand_column_floor_left_tail_term_eq N a n U T ha hT

/-- Equality of the right floor-centered tail ray with its arithmetic
integer-translate series. -/
theorem highBand_column_floor_right_tail_tsum_eq
    (N a : ℕ) (U T : ℝ) (ha : 1 ≤ a) (hT : 0 < T) :
    (∑' n : ℕ,
      if U ≤ T * (1 - highBandColumnFraction N a + (n : ℝ)) then
        |highBandKernel (T * (1 - highBandColumnFraction N a + (n : ℝ)))|
      else 0) =
    (∑' n : ℕ,
      if (a : ℝ) * U / T ≤
          |(N : ℝ) - (a : ℝ) *
            ((highBandCenteredIntEquiv
              (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
        |highBandKernel
          ((T / (a : ℝ)) *
            ((N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))|
      else 0) := by
  apply tsum_congr
  intro n
  exact highBand_column_floor_right_tail_term_eq N a n U T ha hT

/-- Exact bilateral lattice decomposition into the finite interior
prefixes on the two floor-centered rays and the two omitted tails. The
interior cutoff is strict, so equality at the spatial boundary belongs to
the tail. -/
theorem highBand_kernel_floor_lattice_finite_prefix_decomp
    (T x U : ℝ) (hT : 1 ≤ T) (hU : 0 ≤ U) :
    (∑' b : ℤ, highBandKernel (T * (x - (b : ℝ)))) =
      (∑ n ∈ Finset.range
          ⌈U / T - highBandFloorFraction x⌉₊,
          highBandKernel (T * (highBandFloorFraction x + (n : ℝ)))) +
      (∑ n ∈ Finset.range
          ⌈U / T - (1 - highBandFloorFraction x)⌉₊,
          highBandKernel (T * (1 - highBandFloorFraction x + (n : ℝ)))) +
      (∑' n : ℕ,
        if U ≤ T * (highBandFloorFraction x + (n : ℝ)) then
          highBandKernel (T * (highBandFloorFraction x + (n : ℝ)))
        else 0) +
      (∑' n : ℕ,
        if U ≤ T * (1 - highBandFloorFraction x + (n : ℝ)) then
          highBandKernel (T * (1 - highBandFloorFraction x + (n : ℝ)))
        else 0) := by
  let alpha : ℝ := highBandFloorFraction x
  let nL : ℕ := ⌈U / T - alpha⌉₊
  let nR : ℕ := ⌈U / T - (1 - alpha)⌉₊
  let fL : ℕ → ℝ := fun n => highBandKernel (T * (alpha + (n : ℝ)))
  let fR : ℕ → ℝ := fun n => highBandKernel (T * (1 - alpha + (n : ℝ)))
  change (∑' b : ℤ, highBandKernel (T * (x - (b : ℝ)))) =
    (∑ n ∈ Finset.range nL, fL n) +
      (∑ n ∈ Finset.range nR, fR n) +
      (∑' n : ℕ, if U ≤ T * (alpha + (n : ℝ)) then fL n else 0) +
      (∑' n : ℕ, if U ≤ T * (1 - alpha + (n : ℝ)) then fR n else 0)
  have hTpos : 0 < T := lt_of_lt_of_le (by norm_num) hT
  have hα := highBand_floor_fraction_bounds x
  have hLsum : Summable fL := by
    dsimp [fL, alpha]
    exact highBand_kernel_nonneg_ray_summable T
      (highBandFloorFraction x) hT hα.1
  have hRsum : Summable fR := by
    dsimp [fR, alpha]
    exact highBand_kernel_nonneg_ray_summable T
      (1 - highBandFloorFraction x) hT (by linarith)
  have hcutL (n : ℕ) :
      U ≤ T * (alpha + (n : ℝ)) ↔ nL ≤ n := by
    simpa [nL] using
      (highBand_lattice_ray_cutoff_iff U T alpha hTpos n)
  have hcutR (n : ℕ) :
      U ≤ T * (1 - alpha + (n : ℝ)) ↔ nR ≤ n := by
    simpa [nR] using
      (highBand_lattice_ray_cutoff_iff U T (1 - alpha) hTpos n)
  have hLtail :
      (∑' n : ℕ, fL (nL + n)) =
        ∑' n : ℕ, if U ≤ T * (alpha + (n : ℝ)) then fL n else 0 := by
    rw [← tsum_nat_tail_shift nL fL]
    apply tsum_congr
    intro n
    by_cases hn : nL ≤ n
    · have hcut := (hcutL n).mpr hn
      simp [hcut, hn]
    · have hcut : ¬ U ≤ T * (alpha + (n : ℝ)) := by
        intro hc
        exact hn ((hcutL n).mp hc)
      simp [hcut, hn]
  have hRtail :
      (∑' n : ℕ, fR (nR + n)) =
        ∑' n : ℕ, if U ≤ T * (1 - alpha + (n : ℝ)) then fR n else 0 := by
    rw [← tsum_nat_tail_shift nR fR]
    apply tsum_congr
    intro n
    by_cases hn : nR ≤ n
    · have hcut := (hcutR n).mpr hn
      simp [hcut, hn]
    · have hcut : ¬ U ≤ T * (1 - alpha + (n : ℝ)) := by
        intro hc
        exact hn ((hcutR n).mp hc)
      simp [hcut, hn]
  have hLsplit :
      (∑' n : ℕ, fL n) =
        (∑ n ∈ Finset.range nL, fL n) +
          (∑' n : ℕ,
            if U ≤ T * (alpha + (n : ℝ)) then fL n else 0) := by
    calc
      (∑' n : ℕ, fL n) =
          (∑ n ∈ Finset.range nL, fL n) +
            ∑' n : ℕ, fL (nL + n) :=
        highBand_tsum_nat_split_at nL fL hLsum
      _ = _ := by rw [hLtail]
  have hRsplit :
      (∑' n : ℕ, fR n) =
        (∑ n ∈ Finset.range nR, fR n) +
          (∑' n : ℕ,
            if U ≤ T * (1 - alpha + (n : ℝ)) then fR n else 0) := by
    calc
      (∑' n : ℕ, fR n) =
          (∑ n ∈ Finset.range nR, fR n) +
            ∑' n : ℕ, fR (nR + n) :=
        highBand_tsum_nat_split_at nR fR hRsum
      _ = _ := by rw [hRtail]
  have hfull :=
    highBand_kernel_floor_lattice_hasSum T x hT
  calc
    (∑' b : ℤ, highBandKernel (T * (x - (b : ℝ)))) =
        (∑' n : ℕ, fL n) + (∑' n : ℕ, fR n) := hfull.tsum_eq
    _ = (∑ n ∈ Finset.range nL, fL n) +
          (∑ n ∈ Finset.range nR, fR n) +
          (∑' n : ℕ,
            if U ≤ T * (alpha + (n : ℝ)) then fL n else 0) +
          (∑' n : ℕ,
            if U ≤ T * (1 - alpha + (n : ℝ)) then fR n else 0) := by
      rw [hLsplit, hRsplit]
      ring

/-- The finite-prefix decomposition in actual divisor coordinates.
Each retained lattice point is written as the positive integer pair (a,b),
and every summand is evaluated at the arithmetic displacement N-a*b. -/
theorem highBand_column_arithmetic_lattice_finite_prefix_decomp
    (N a : ℕ) (U T : ℝ) (ha : 1 ≤ a)
    (hU : 0 ≤ U) (hT : 1 ≤ T) :
    (∑' b : ℤ,
      highBandKernel
        ((T / (a : ℝ)) * ((N : ℝ) - (a : ℝ) * (b : ℝ)))) =
      (∑ n ∈ Finset.range
          ⌈U / T - highBandColumnFraction N a⌉₊,
          highBandKernel
            ((T / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))) +
      (∑ n ∈ Finset.range
          ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
          highBandKernel
            ((T / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))) +
      (∑' n : ℕ,
        if (a : ℝ) * U / T ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
          highBandKernel
            ((T / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))
        else 0) +
      (∑' n : ℕ,
        if (a : ℝ) * U / T ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
          highBandKernel
            ((T / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))
        else 0) := by
  let x : ℝ := (N : ℝ) / (a : ℝ)
  let alpha : ℝ := highBandColumnFraction N a
  have hTpos : 0 < T := lt_of_lt_of_le (by norm_num) hT
  have hgeneric :=
    highBand_kernel_floor_lattice_finite_prefix_decomp T x U hT hU
  have hfull :
      (∑' b : ℤ,
        highBandKernel
          ((T / (a : ℝ)) * ((N : ℝ) - (a : ℝ) * (b : ℝ)))) =
      ∑' b : ℤ, highBandKernel (T * (x - (b : ℝ))) := by
    apply tsum_congr
    intro b
    rw [highBand_kernel_column_argument_eq N a b T ha]
  have hLfin :
      (∑ n ∈ Finset.range
          ⌈U / T - highBandColumnFraction N a⌉₊,
          highBandKernel
            (T * (alpha + (n : ℝ)))) =
      (∑ n ∈ Finset.range
          ⌈U / T - highBandColumnFraction N a⌉₊,
          highBandKernel
            ((T / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))) := by
    apply Finset.sum_congr rfl
    intro n hn
    exact highBand_column_floor_left_kernel_eq N a n T ha
  have hRfin :
      (∑ n ∈ Finset.range
          ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
          highBandKernel
            (T * (1 - alpha + (n : ℝ)))) =
      (∑ n ∈ Finset.range
          ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
          highBandKernel
            ((T / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))) := by
    apply Finset.sum_congr rfl
    intro n hn
    exact highBand_column_floor_right_kernel_eq N a n T ha
  have hLtail :
      (∑' n : ℕ,
        if U ≤ T * (alpha + (n : ℝ)) then
          highBandKernel (T * (alpha + (n : ℝ))) else 0) =
      (∑' n : ℕ,
        if (a : ℝ) * U / T ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
          highBandKernel
            ((T / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))
        else 0) := by
    apply tsum_congr
    intro n
    by_cases hc : U ≤ T * (alpha + (n : ℝ))
    · have hc' :=
        (highBand_column_floor_left_cutoff_iff N a n U T ha hTpos).mp hc
      rw [if_pos hc, if_pos hc']
      change highBandKernel
        (T * (highBandColumnFraction N a + (n : ℝ))) = _
      exact highBand_column_floor_left_kernel_eq N a n T ha
    · have hc' :
          ¬ (a : ℝ) * U / T ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| := by
        intro hh
        exact hc
          ((highBand_column_floor_left_cutoff_iff N a n U T ha hTpos).mpr hh)
      simp only [if_neg hc, if_neg hc']
  have hRtail :
      (∑' n : ℕ,
        if U ≤ T * (1 - alpha + (n : ℝ)) then
          highBandKernel (T * (1 - alpha + (n : ℝ))) else 0) =
      (∑' n : ℕ,
        if (a : ℝ) * U / T ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
          highBandKernel
            ((T / (a : ℝ)) *
              ((N : ℝ) - (a : ℝ) *
                ((highBandCenteredIntEquiv
                  (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))
        else 0) := by
    apply tsum_congr
    intro n
    by_cases hc : U ≤ T * (1 - alpha + (n : ℝ))
    · have hc' :=
        (highBand_column_floor_right_cutoff_iff N a n U T ha hTpos).mp hc
      rw [if_pos hc, if_pos hc']
      change highBandKernel
        (T * (1 - highBandColumnFraction N a + (n : ℝ))) = _
      exact highBand_column_floor_right_kernel_eq N a n T ha
    · have hc' :
          ¬ (a : ℝ) * U / T ≤
            |(N : ℝ) - (a : ℝ) *
              ((highBandCenteredIntEquiv
                (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| := by
        intro hh
        exact hc
          ((highBand_column_floor_right_cutoff_iff N a n U T ha hTpos).mpr hh)
      simp only [if_neg hc, if_neg hc']
  calc
    (∑' b : ℤ,
        highBandKernel
          ((T / (a : ℝ)) * ((N : ℝ) - (a : ℝ) * (b : ℝ)))) =
        ∑' b : ℤ, highBandKernel (T * (x - (b : ℝ))) := hfull
    _ = (∑ n ∈ Finset.range
          ⌈U / T - highBandColumnFraction N a⌉₊,
          highBandKernel (T * (alpha + (n : ℝ)))) +
        (∑ n ∈ Finset.range
          ⌈U / T - (1 - highBandColumnFraction N a)⌉₊,
          highBandKernel (T * (1 - alpha + (n : ℝ)))) +
        (∑' n : ℕ,
          if U ≤ T * (alpha + (n : ℝ)) then
            highBandKernel (T * (alpha + (n : ℝ))) else 0) +
        (∑' n : ℕ,
          if U ≤ T * (1 - alpha + (n : ℝ)) then
            highBandKernel (T * (1 - alpha + (n : ℝ))) else 0) := by
        simpa [x, alpha, highBandColumnFraction] using hgeneric
    _ = _ := by rw [hLfin, hRfin, hLtail, hRtail]

/-- Finite dyadic aggregation of the arithmetic-coordinate omitted tails
for the actual divisor columns N/a. This is exactly the same tail envelope
as the floor-ray estimate, now indexed by the integer products N-a*b. -/
theorem highBand_arithmetic_actual_columns_dyadic_tail_le
    (N Y J : ℕ) (U H : ℝ)
    (hY : 1 ≤ Y) (hU : 0 ≤ U) (hH : 1 ≤ H) :
    (∑ j ∈ Finset.range J,
      ∑ a ∈ Finset.Icc 1 Y,
        ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
          ((∑' n : ℕ,
            if (a : ℝ) * U / (H * (2 : ℝ) ^ (j + 1)) ≤
                |(N : ℝ) - (a : ℝ) *
                  ((highBandCenteredIntEquiv
                    (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
              |highBandKernel
                (((H * (2 : ℝ) ^ (j + 1)) / (a : ℝ)) *
                  ((N : ℝ) - (a : ℝ) *
                    ((highBandCenteredIntEquiv
                      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))|
            else 0) +
           (∑' n : ℕ,
            if (a : ℝ) * U / (H * (2 : ℝ) ^ (j + 1)) ≤
                |(N : ℝ) - (a : ℝ) *
                  ((highBandCenteredIntEquiv
                    (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
              |highBandKernel
                (((H * (2 : ℝ) ^ (j + 1)) / (a : ℝ)) *
                  ((N : ℝ) - (a : ℝ) *
                    ((highBandCenteredIntEquiv
                      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))|
            else 0))) ≤
      ((Y : ℝ) ^ 2 / H) * highBandKernelTailFactor U := by
  have hrewrite :
      (∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 Y,
          ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
            ((∑' n : ℕ,
              if (a : ℝ) * U / (H * (2 : ℝ) ^ (j + 1)) ≤
                  |(N : ℝ) - (a : ℝ) *
                    ((highBandCenteredIntEquiv
                      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)| then
                |highBandKernel
                  (((H * (2 : ℝ) ^ (j + 1)) / (a : ℝ)) *
                    ((N : ℝ) - (a : ℝ) *
                      ((highBandCenteredIntEquiv
                        (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inl n) : ℤ) : ℝ)))|
              else 0) +
             (∑' n : ℕ,
              if (a : ℝ) * U / (H * (2 : ℝ) ^ (j + 1)) ≤
                  |(N : ℝ) - (a : ℝ) *
                    ((highBandCenteredIntEquiv
                      (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)| then
                |highBandKernel
                  (((H * (2 : ℝ) ^ (j + 1)) / (a : ℝ)) *
                    ((N : ℝ) - (a : ℝ) *
                      ((highBandCenteredIntEquiv
                        (⌊(N : ℝ) / (a : ℝ)⌋) (Sum.inr n) : ℤ) : ℝ)))|
              else 0))) =
      (∑ j ∈ Finset.range J,
        ∑ a ∈ Finset.Icc 1 Y,
          ((a : ℝ) / (H * (2 : ℝ) ^ (j + 1))) *
            ((∑' n : ℕ,
              if U ≤ (H * (2 : ℝ) ^ (j + 1)) *
                  (highBandColumnFraction N a + (n : ℝ)) then
                |highBandKernel ((H * (2 : ℝ) ^ (j + 1)) *
                  (highBandColumnFraction N a + (n : ℝ)))|
              else 0) +
             (∑' n : ℕ,
              if U ≤ (H * (2 : ℝ) ^ (j + 1)) *
                  (1 - highBandColumnFraction N a + (n : ℝ)) then
                |highBandKernel ((H * (2 : ℝ) ^ (j + 1)) *
                  (1 - highBandColumnFraction N a + (n : ℝ)))|
              else 0))) := by
    apply Finset.sum_congr rfl
    intro j hj
    apply Finset.sum_congr rfl
    intro a ha
    have hTpos : 0 < H * (2 : ℝ) ^ (j + 1) := by positivity
    rw [← highBand_column_floor_left_tail_tsum_eq N a U
        (H * (2 : ℝ) ^ (j + 1)) (Finset.mem_Icc.mp ha).1 hTpos,
      ← highBand_column_floor_right_tail_tsum_eq N a U
        (H * (2 : ℝ) ^ (j + 1)) (Finset.mem_Icc.mp ha).1 hTpos]
  rw [hrewrite]
  exact highBand_kernel_actual_columns_dyadic_tail_le N Y J U H hY hU hH


end ThreeTen
end DirichletDivisor
